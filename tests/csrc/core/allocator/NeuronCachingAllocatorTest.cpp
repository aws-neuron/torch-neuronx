#include <c10/core/CachingDeviceAllocator.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tests/csrc/mocks/MockKernelExecution.h"
#include "tests/csrc/mocks/MockNRT.h"
#include "tests/csrc/mocks/MockNeuronBindings.h"
#include "tests/csrc/mocks/MockNeuronDevice.h"
#include "tests/csrc/mocks/MockOperationExecutionEngine.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/allocator/NeuronCachingAllocator.h"
#include "torch_neuronx/csrc/core/allocator/NeuronSegmentAllocator.h"
#include "torch_neuronx/csrc/core/allocator/ScalarDeviceMemoryCache.h"
#include "torch_neuronx/csrc/core/allocator/ShelvesCleanup.h"
#include "torch_neuronx/csrc/core/compilation/CompilationCache.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMemorySnapshot.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
#include "torch_neuronx/csrc/core/runtime/ModelHandleCache.h"
#include "torch_neuronx/csrc/core/utils/NeuronExceptions.h"
#include "torch_neuronx/csrc/core/utils/NeuronResourceManager.h"

using namespace c10_neuron;
using namespace torch_neuronx::testing;
using ::testing::_;
using ::testing::AnyNumber;
using ::testing::AtLeast;
using ::testing::DoAll;
using ::testing::HasSubstr;
using ::testing::Invoke;
using ::testing::Return;
using ::testing::SetArgPointee;

namespace {
std::atomic<bool> g_vnc_stats_available{false};
std::atomic<uint64_t> g_vnc_bytes_used{0};
std::atomic<uint64_t> g_vnc_bytes_limit{0};
}  // namespace

// NRT memory stats for getMemoryInfo(): fails unless a test sets them.
extern "C" __attribute__((visibility("default"))) NRT_STATUS nrt_get_vnc_memory_stats(
    uint32_t, nrt_vnc_memory_stats_t* stats, size_t stats_size, size_t* stats_size_out) {
  if (!g_vnc_stats_available.load() || stats == nullptr || stats_size < sizeof(*stats) ||
      stats_size_out == nullptr) {
    return NRT_FAILURE;
  }
  *stats = {};
  stats->bytes_used = g_vnc_bytes_used.load();
  stats->bytes_limit = g_vnc_bytes_limit.load();
  *stats_size_out = sizeof(*stats);
  return NRT_SUCCESS;
}

class NeuronCachingAllocatorTest : public ::testing::Test {
 protected:
  static bool streams_initialized_;

  void SetUp() override {
    c10_neuron::set_compile_only(false);
    mock_session_ = std::make_unique<MockNRTSession>();
    next_addr_ = 0x10000;

    // Mock device count: 1 fake Neuron device for testing
    c10_neuron::testing::SetMockDeviceCount(1);

    // Mock nrt_get_visible_vnc_count so stream pool init discovers 1 device
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_get_visible_vnc_count(_))
        .Times(AnyNumber())
        .WillRepeatedly(DoAll(SetArgPointee<0>(1u), Return(NRT_SUCCESS)));

    // Initialize stream pools once (needed for NeuronEvent::record in neuron_deleter)
    if (!streams_initialized_) {
      at::neuron::InitializeStreamPools();
      streams_initialized_ = true;
    }

    // Mock NRT tensor allocation: return fake tensor pointers with unique addresses
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_allocate(_, _, _, _, _))
        .Times(AnyNumber())
        .WillRepeatedly(Invoke(
            [this](nrt_tensor_placement_t, int32_t, size_t size, const char*, nrt_tensor_t** out) {
              auto* fake = reinterpret_cast<nrt_tensor_t*>(next_addr_);
              next_addr_ += std::max(size, static_cast<size_t>(0x1000));
              *out = fake;
              return NRT_SUCCESS;
            }));

    // nrt_tensor_get_va: return address of the tensor itself (identity mapping)
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_get_va(_))
        .Times(AnyNumber())
        .WillRepeatedly(Invoke([](const nrt_tensor_t* t) {
          return const_cast<void*>(reinterpret_cast<const void*>(t));
        }));

    // nrt_tensor_allocate_slice: return base + offset as fake slice handle
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_allocate_slice(_, _, _, _, _))
        .Times(AnyNumber())
        .WillRepeatedly(Invoke(
            [](const nrt_tensor_t* base, size_t offset, size_t, const char*, nrt_tensor_t** out) {
              auto base_addr = reinterpret_cast<uintptr_t>(base);
              *out = reinterpret_cast<nrt_tensor_t*>(base_addr + offset);
              return NRT_SUCCESS;
            }));

    // nrt_tensor_free: just null out the pointer
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_free(_))
        .Times(AnyNumber())
        .WillRepeatedly(Invoke([](nrt_tensor_t** ptr) {
          if (ptr) *ptr = nullptr;
        }));

    // Mock async NRT operations so the worker thread can process kAlloc/kDealloc.
    // nrta_event_register_seq_id_completion: signal the eventfd immediately
    // so the runtime worker wakes from read(efd) and processes completions.
    EXPECT_CALL(*MockNRT::GetInstance(), nrta_event_register_seq_id_completion(_, _))
        .Times(AnyNumber())
        .WillRepeatedly(Invoke([](nrta_seq_t, int fd) -> NRT_STATUS {
          uint64_t val = 1;
          ::write(fd, &val, sizeof(val));
          return NRT_SUCCESS;
        }));

    // nrta_get_sequence: return UINT64_MAX to indicate all operations completed.
    EXPECT_CALL(*MockNRT::GetInstance(), nrta_get_sequence(_, _, _, _))
        .Times(AnyNumber())
        .WillRepeatedly(DoAll(SetArgPointee<3>(UINT64_MAX), Return(NRT_SUCCESS)));

    // nrta_tensor_write: the scalar cache miss path submits a kWrite for the
    // value. Set the async-status out-param (arg 6) to NRT_SUCCESS so the op's
    // completion status isn't the fail-closed NRT_FAILURE default, and a nonzero
    // sequence out-param (arg 7) to match how the other async NRT ops are mocked.
    EXPECT_CALL(*MockNRT::GetInstance(), nrta_tensor_write(_, _, _, _, _, _, _, _))
        .Times(AnyNumber())
        .WillRepeatedly(
            DoAll(SetArgPointee<6>(NRT_SUCCESS), SetArgPointee<7>(1u), Return(NRT_SUCCESS)));

    // Initialize the execution engine (needed for lazy alloc SubmitOperationContext)
    at::neuron::NeuronResourceManager::Instance();
  }

  void TearDown() override {
    c10_neuron::set_compile_only(false);
    // Synchronize all devices to complete pending async operations (lazy alloc kAlloc/kDealloc)
    for (int device = 0; device < c10_neuron::testing::device_count(); ++device) {
      at::neuron::synchronize(device);
    }
    // Drain segment pools back to NRT so state doesn't leak across tests.
    NeuronCachingAllocator::emptyCache();
    mock_session_.reset();
  }

  /// allocate and return the DataPtr.
  c10::DataPtr allocate(size_t size) {
    auto* allocator = NeuronCachingAllocator::get();
    return allocator->allocate(size);
  }

  /// Synchronize device 0 to wait for pending kAlloc/kDealloc to complete.
  /// Call this after allocate() for findTensors to work.
  void syncDevice() { at::neuron::synchronize(0); }

  // Register the allocator as the Python module does. Then get it through the lookup that
  // the torch.accelerator memory functions use.
  static c10::DeviceAllocator* deviceAllocator() {
    c10::SetAllocator(c10::DeviceType::PrivateUse1, NeuronCachingAllocator::get());
    return c10::getDeviceAllocator(c10::DeviceType::PrivateUse1);
  }

  static constexpr auto kAllPool = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);

  // Make the runtime allocation of the next new segment wait for `delay`, so that the worker
  // binds the block, and updates the statistics, well after allocate() returns.
  void delayNextSegmentAllocation(std::chrono::milliseconds delay) {
    EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_allocate(_, _, _, _, _))
        .WillOnce(Invoke([this, delay](nrt_tensor_placement_t, int32_t, size_t size, const char*,
                                       nrt_tensor_t** out) {
          std::this_thread::sleep_for(delay);
          *out = reinterpret_cast<nrt_tensor_t*>(next_addr_);
          next_addr_ += std::max(size, static_cast<size_t>(0x1000));
          return NRT_SUCCESS;
        }))
        .RetiresOnSaturation();
  }

  // Get a valid non-default c10::Stream for device 0.
  static c10::Stream getNonDefaultStream() {
    return c10::Stream(c10::Stream::UNSAFE, c10::Device(c10::DeviceType::PrivateUse1, 0),
                       /*stream_id=*/32);
  }

  std::unique_ptr<MockNRTSession> mock_session_;
  uintptr_t next_addr_ = 0x10000;
};

bool NeuronCachingAllocatorTest::streams_initialized_ = false;

TEST_F(NeuronCachingAllocatorTest, AllocateReturnsValidDataPtr) {
  auto data_ptr = allocate(1024);

  EXPECT_NE(data_ptr.get(), nullptr);
  EXPECT_EQ(data_ptr.device().type(), c10::DeviceType::PrivateUse1);
  EXPECT_EQ(data_ptr.device().index(), 0);
}

TEST_F(NeuronCachingAllocatorTest, AllocateZeroReturnsNull) {
  auto data_ptr = allocate(0);

  EXPECT_EQ(data_ptr.get(), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, MultipleAllocationsReturnDistinctPointers) {
  auto dp1 = allocate(1024);
  auto dp2 = allocate(2048);
  auto dp3 = allocate(512);

  EXPECT_NE(dp1.get(), nullptr);
  EXPECT_NE(dp2.get(), nullptr);
  EXPECT_NE(dp3.get(), nullptr);

  // All pointers must be distinct
  EXPECT_NE(dp1.get(), dp2.get());
  EXPECT_NE(dp1.get(), dp3.get());
  EXPECT_NE(dp2.get(), dp3.get());
}

TEST_F(NeuronCachingAllocatorTest, FindTensorReturnsNullForNullptr) {
  EXPECT_EQ(NeuronCachingAllocator::findTensor(nullptr), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, FindTensorReturnsNullForUnknownPtr) {
  void* bogus = reinterpret_cast<void*>(0xDEADBEEF);
  EXPECT_EQ(NeuronCachingAllocator::findTensor(bogus), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, FindTensorReturnsHandleForAllocatedPtr) {
  auto dp = allocate(1024);
  void* ptr = dp.get();
  ASSERT_NE(ptr, nullptr);

  syncDevice();

  nrt_tensor_t* handle = NeuronCachingAllocator::findTensor(ptr);
  EXPECT_NE(handle, nullptr);
}

TEST_F(NeuronCachingAllocatorTest, FindTensorPtrReturnsSharedPtrForAllocatedPtr) {
  auto dp = allocate(1024);
  void* ptr = dp.get();
  ASSERT_NE(ptr, nullptr);

  syncDevice();

  auto tensor_ptr = NeuronCachingAllocator::findTensorPtr(ptr);
  EXPECT_NE(tensor_ptr, nullptr);

  // The shared_ptr's deleter frees the NRT slice — should not crash
  tensor_ptr.reset();
}

TEST_F(NeuronCachingAllocatorTest, FindTensorPtrReturnsNullForUnknownPtr) {
  void* bogus = reinterpret_cast<void*>(0xDEADBEEF);
  EXPECT_EQ(NeuronCachingAllocator::findTensorPtr(bogus), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, GetTensorFromContextThrowsOnNull) {
  EXPECT_THROW(NeuronCachingAllocator::getTensorFromContext(nullptr), c10::Error);
}

TEST_F(NeuronCachingAllocatorTest, GetTensorFromContextReturnsHandleForAllocatedPtr) {
  auto dp = allocate(1024);
  void* ctx = dp.get_context();
  ASSERT_NE(ctx, nullptr);

  syncDevice();

  nrt_tensor_t* handle = NeuronCachingAllocator::getTensorFromContext(ctx);
  EXPECT_NE(handle, nullptr);

  // Should match findTensor for the same allocation
  nrt_tensor_t* find_handle = NeuronCachingAllocator::findTensor(dp.get());
  EXPECT_EQ(handle, find_handle);
}

TEST_F(NeuronCachingAllocatorTest, DeleterRemovesFromRegistryOnDestruction) {
  void* ptr = nullptr;
  {
    auto dp = allocate(1024);
    ptr = dp.get();
    ASSERT_NE(ptr, nullptr);

    syncDevice();

    // Should be findable while alive
    EXPECT_NE(NeuronCachingAllocator::findTensor(ptr), nullptr);
  }
  // DataPtr destructed, neuron_deleter called, registry entry removed
  // For lazy alloc, the deleter submits kDealloc; sync to let it complete
  syncDevice();

  EXPECT_EQ(NeuronCachingAllocator::findTensor(ptr), nullptr);
}

namespace {
// Bytes of PROT_NONE address reservations in this process.
int64_t ReservedAddressBytes() {
  std::ifstream maps("/proc/self/maps");
  int64_t total = 0;
  std::string line;
  while (std::getline(maps, line)) {
    uintptr_t start = 0;
    uintptr_t end = 0;
    char perms[5] = {};
    if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %4s", &start, &end, perms) == 3 &&
        std::string(perms) == "---p") {
      total += static_cast<int64_t>(end - start);
    }
  }
  return total;
}
}  // namespace

// A refused allocation keeps no reservation (16 x 1 GiB would otherwise stay reserved).
TEST_F(NeuronCachingAllocatorTest, RefusedAllocationKeepsNoReservation) {
  EXPECT_CALL(*MockNRT::GetInstance(), nrt_get_visible_vnc_count(_))
      .Times(AnyNumber())
      .WillRepeatedly(DoAll(SetArgPointee<0>(0u), Return(NRT_SUCCESS)));
  c10_neuron::reset_vnc_count();
  at::neuron::CompilationCache compilation_cache;
  at::neuron::ModelHandleCache model_handle_cache;
  {
    at::neuron::testing::ScopedTestEngine no_device(&compilation_cache, &model_handle_cache);
    constexpr size_t kSize = size_t{1} << 30;
    constexpr int kTries = 16;
    const int64_t before = ReservedAddressBytes();
    std::vector<c10::DataPtr> accepted;
    for (int i = 0; i < kTries; ++i) {
      try {
        accepted.push_back(allocate(kSize));
      } catch (const torch_neuronx::UnscheduledDeviceError& error) {
        EXPECT_THAT(error.what(), HasSubstr("this process has no Neuron device"));
      }
    }
    EXPECT_TRUE(accepted.empty()) << accepted.size() << " allocations were accepted";
    EXPECT_LT(ReservedAddressBytes() - before, static_cast<int64_t>(2 * kSize));
    // On a build that accepts them, drop the queued work so TearDown does not wait.
    accepted.clear();
    auto* impl = at::neuron::getCurrentNeuronStream(0).get_stream_impl();
    if (!impl->Query()) no_device->ClearRuntimeQueue(impl);
  }
  EXPECT_CALL(*MockNRT::GetInstance(), nrt_get_visible_vnc_count(_))
      .Times(AnyNumber())
      .WillRepeatedly(DoAll(SetArgPointee<0>(1u), Return(NRT_SUCCESS)));
  c10_neuron::reset_vnc_count();
}

TEST_F(NeuronCachingAllocatorTest, RecordStreamOnNullPtrDoesNotCrash) {
  c10::DataPtr empty_dp(nullptr, c10::Device(c10::DeviceType::PrivateUse1, 0));
  auto stream = getNonDefaultStream();
  EXPECT_NO_THROW(NeuronCachingAllocator::recordStream(empty_dp, stream));
}

TEST_F(NeuronCachingAllocatorTest, RecordStreamOnAllocatedPtrDoesNotCrash) {
  auto dp = allocate(1024);
  auto stream = getNonDefaultStream();
  EXPECT_NO_THROW(NeuronCachingAllocator::recordStream(dp, stream));
}

TEST_F(NeuronCachingAllocatorTest, SnapshotEmptyWhenNoActiveAllocations) {
  auto segments = NeuronCachingAllocator::getSnapshotSegments();
  EXPECT_TRUE(segments.empty());
}

TEST_F(NeuronCachingAllocatorTest, SnapshotReflectsActiveAllocations) {
  auto dp1 = allocate(1024);
  auto dp2 = allocate(2048);

  syncDevice();

  auto segments = NeuronCachingAllocator::getSnapshotSegments();
  // Should have at least one segment with active blocks
  EXPECT_GE(segments.size(), 1u);

  // Total active allocation size across all segments should account for dp1 + dp2
  size_t total_allocated = 0;
  for (const auto& seg : segments) {
    total_allocated += seg.allocated_size;
  }
  // Should be at least 1024 + 2048 = 3072 (may be rounded up by allocator)
  EXPECT_GE(total_allocated, 3072u);
}

TEST_F(NeuronCachingAllocatorTest, GetSegmentPoolReturnsSameInstanceForSameDevice) {
  auto& pool1 = c10_neuron::GetSegmentPool(0);
  auto& pool2 = c10_neuron::GetSegmentPool(0);
  EXPECT_EQ(&pool1, &pool2);
}

TEST_F(NeuronCachingAllocatorTest, EmptyCacheDoesNotCrash) {
  EXPECT_NO_THROW(NeuronCachingAllocator::emptyCache());
}

TEST_F(NeuronCachingAllocatorTest, RemoveUnknownPtrDoesNotCrash) {
  void* bogus = reinterpret_cast<void*>(0xDEADBEEF);
  EXPECT_NO_THROW(NeuronCachingAllocator::remove(bogus));
}

TEST_F(NeuronCachingAllocatorTest, FullLifecycleAllocFindRecordDestroy) {
  void* ptr = nullptr;
  nrt_tensor_t* handle = nullptr;
  {
    auto dp = allocate(2048);
    ptr = dp.get();
    ASSERT_NE(ptr, nullptr);

    syncDevice();

    // findTensor returns valid handle
    handle = NeuronCachingAllocator::findTensor(ptr);
    EXPECT_NE(handle, nullptr);

    // getTensorFromContext returns same handle
    void* ctx = dp.get_context();
    EXPECT_EQ(NeuronCachingAllocator::getTensorFromContext(ctx), handle);

    // recordStream on a non-default stream
    auto other_stream = getNonDefaultStream();
    NeuronCachingAllocator::recordStream(dp, other_stream);

    // Snapshot reflects the allocation
    auto segs = NeuronCachingAllocator::getSnapshotSegments();
    EXPECT_GE(segs.size(), 1u);
  }
  // After destruction, sync to let kDealloc complete
  syncDevice();

  // findTensor should return nullptr (removed from registry)
  EXPECT_EQ(NeuronCachingAllocator::findTensor(ptr), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, CachedScalarTensorIsResolvableByFindTensor) {
  int32_t val = 7;
  auto t =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  ASSERT_TRUE(t.has_value());
  void* ptr = t->data_ptr();
  ASSERT_NE(ptr, nullptr);

  syncDevice();

  nrt_tensor_t* handle = NeuronCachingAllocator::findTensor(ptr);
  EXPECT_NE(handle, nullptr);

  // The storage context resolves to the same handle.
  void* ctx = t->storage().data_ptr().get_context();
  EXPECT_EQ(NeuronCachingAllocator::getTensorFromContext(ctx), handle);
}

TEST_F(NeuronCachingAllocatorTest, ScalarLookupWhileTheWorkerBindsTheSlotIsOrdered) {
  // A host read such as .item() looks up the slot before it synchronizes. The worker can bind
  // the slot at the same time. The lookup sees nullptr or the bound slice. Under ThreadSanitizer,
  // the lookup and the bind must not be a data race.
  constexpr int kRounds = 200;
  for (int round = 0; round < kRounds; ++round) {
    const int32_t val = 0x53000 + round;
    auto t = NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val),
                                                              c10::ScalarType::Int, 0);
    ASSERT_TRUE(t.has_value());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    nrt_tensor_t* seen = nullptr;
    while ((seen = NeuronCachingAllocator::findTensor(t->data_ptr())) == nullptr) {
      ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "round " << round << ": no bind";
    }
    syncDevice();
    EXPECT_EQ(seen, NeuronCachingAllocator::findTensor(t->data_ptr())) << "round " << round;
  }
}

TEST_F(NeuronCachingAllocatorTest, IdenticalScalarsShareVAAndSlice) {
  int32_t val = 123;
  auto a =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  auto b =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  ASSERT_TRUE(a.has_value() && b.has_value());

  syncDevice();

  // Identical bit patterns dedup to one shared placeholder VA (the second call
  // is a cache hit that submits no new op) and resolve to the same slice.
  EXPECT_EQ(a->data_ptr(), b->data_ptr());
  EXPECT_EQ(NeuronCachingAllocator::findTensor(a->data_ptr()),
            NeuronCachingAllocator::findTensor(b->data_ptr()));
}

TEST_F(NeuronCachingAllocatorTest, ScalarEntrySurvivesTensorDestructionUntilEmptyCache) {
  int32_t val = 55;
  void* ptr = nullptr;
  {
    auto t = NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val),
                                                              c10::ScalarType::Int, 0);
    ASSERT_TRUE(t.has_value());
    ptr = t->data_ptr();
    syncDevice();
    EXPECT_NE(NeuronCachingAllocator::findTensor(ptr), nullptr);
  }
  // The scalar entry is permanent (no-op deleter, shared across tensors), so
  // destroying the tensor must not free it.
  syncDevice();
  EXPECT_NE(NeuronCachingAllocator::findTensor(ptr), nullptr);

  // Only emptyCache tears it down.
  NeuronCachingAllocator::emptyCache();
  EXPECT_EQ(NeuronCachingAllocator::findTensor(ptr), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, DistinctScalarsResolveToDistinctSlices) {
  int32_t v1 = 1, v2 = 2;
  auto a =
      NeuronCachingAllocator::createCachedScalarTensor(&v1, sizeof(v1), c10::ScalarType::Int, 0);
  auto b =
      NeuronCachingAllocator::createCachedScalarTensor(&v2, sizeof(v2), c10::ScalarType::Int, 0);
  ASSERT_TRUE(a.has_value() && b.has_value());

  syncDevice();

  EXPECT_NE(a->data_ptr(), b->data_ptr());
  EXPECT_NE(NeuronCachingAllocator::findTensor(a->data_ptr()),
            NeuronCachingAllocator::findTensor(b->data_ptr()));
}

TEST_F(NeuronCachingAllocatorTest, PredictAllocFailureIsFalseForScalar) {
  int32_t val = 5;
  auto t =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  ASSERT_TRUE(t.has_value());
  syncDevice();

  // Make NRT fail for a small segment, so that the pool predicts a failure at the scalar size.
  auto& pool = c10_neuron::GetSegmentPool(0);
  EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_allocate(_, _, _, _, _))
      .WillOnce(Return(NRT_RESOURCE))
      .RetiresOnSaturation();
  EXPECT_THROW(pool.Allocate(sizeof(val)), torch_neuronx::ExecutionRuntimeException);
  ASSERT_TRUE(pool.PredictNrtFailure(sizeof(val)));

  // A scalar binds to the scalar cache, so the pool state does not apply to it.
  EXPECT_FALSE(NeuronCachingAllocator::lazy::PredictAllocFailure(t->data_ptr(), sizeof(val),
                                                                 /*device_id=*/0));

  // A successful segment allocation clears the prediction for the next tests.
  pool.Free(pool.Allocate(sizeof(val)));
  EXPECT_FALSE(pool.PredictNrtFailure(sizeof(val)));
}

TEST_F(NeuronCachingAllocatorTest, ScalarValueUsesTheSlotOfItsBytes) {
  // The scalar overload converts the value to dtype, then uses the slot of those bytes.
  int64_t long_val = 4100;
  int32_t int_val = 4101;
  float float_val = 1.5f;
  bool bool_val = true;
  auto by_bytes = [](const auto& v, c10::ScalarType dtype) {
    return NeuronCachingAllocator::createCachedScalarTensor(&v, sizeof(v), dtype, 0);
  };
  auto a = NeuronCachingAllocator::createCachedScalarTensor(c10::Scalar(4100), c10::kLong, 0);
  auto b = NeuronCachingAllocator::createCachedScalarTensor(c10::Scalar(4101), c10::kInt, 0);
  auto c = NeuronCachingAllocator::createCachedScalarTensor(c10::Scalar(1.5), c10::kFloat, 0);
  auto d = NeuronCachingAllocator::createCachedScalarTensor(c10::Scalar(true), c10::kBool, 0);
  ASSERT_TRUE(a.has_value() && b.has_value() && c.has_value() && d.has_value());
  EXPECT_EQ(a->scalar_type(), c10::kLong);
  EXPECT_EQ(b->scalar_type(), c10::kInt);
  EXPECT_EQ(c->scalar_type(), c10::kFloat);
  EXPECT_EQ(d->scalar_type(), c10::kBool);
  EXPECT_EQ(a->dim(), 0);
  EXPECT_EQ(a->data_ptr(), by_bytes(long_val, c10::kLong)->data_ptr());
  EXPECT_EQ(b->data_ptr(), by_bytes(int_val, c10::kInt)->data_ptr());
  EXPECT_EQ(c->data_ptr(), by_bytes(float_val, c10::kFloat)->data_ptr());
  EXPECT_EQ(d->data_ptr(), by_bytes(bool_val, c10::kBool)->data_ptr());
  EXPECT_NE(a->data_ptr(), b->data_ptr());
  syncDevice();
}

TEST_F(NeuronCachingAllocatorTest, ConcurrentFirstUseOfAValueSharesOneRegisteredSlot) {
  // Threads released together by a barrier ask for the same new value. Each must get the
  // registered slot: none may find the VA before its registry entry exists.
  constexpr int kThreads = 8;
  constexpr int kRounds = 200;
  for (int round = 0; round < kRounds; ++round) {
    const int32_t val = 0x51000 + round;
    std::barrier start(kThreads);
    std::vector<std::optional<at::Tensor>> tensors(kThreads);
    std::vector<std::string> errors(kThreads);
    std::vector<std::thread> threads;
    for (int i = 0; i < kThreads; ++i) {
      threads.emplace_back([&, i] {
        start.arrive_and_wait();
        try {
          tensors[i] = NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val),
                                                                        c10::ScalarType::Int, 0);
        } catch (const std::exception& e) {
          errors[i] = e.what();
        } catch (...) {
          errors[i] = "unknown exception";
        }
      });
    }
    for (auto& thread : threads) thread.join();
    for (int i = 0; i < kThreads; ++i) {
      ASSERT_EQ(errors[i], "") << "round " << round << ", thread " << i;
      ASSERT_TRUE(tensors[i].has_value()) << "round " << round << ", thread " << i;
      ASSERT_EQ(tensors[i]->data_ptr(), tensors[0]->data_ptr()) << "round " << round;
    }
  }
  syncDevice();
  int32_t last = 0x51000 + kRounds - 1;
  auto t = NeuronCachingAllocator::createCachedScalarTensor(&last, sizeof(last),
                                                            c10::ScalarType::Int, 0);
  ASSERT_TRUE(t.has_value());
  EXPECT_NE(NeuronCachingAllocator::findTensor(t->data_ptr()), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, ScalarValueRejectsComplexDtype) {
  EXPECT_THROW(
      NeuronCachingAllocator::createCachedScalarTensor(c10::Scalar(1.0), c10::kComplexFloat, 0),
      c10::Error);
}

TEST_F(NeuronCachingAllocatorTest, OversizedScalarReturnsNullopt) {
  // Larger than kSlotSize (16 bytes) — not a real scalar; must fall back.
  char buf[32] = {};
  auto t =
      NeuronCachingAllocator::createCachedScalarTensor(buf, sizeof(buf), c10::ScalarType::Float, 0);
  EXPECT_FALSE(t.has_value());
}

TEST_F(NeuronCachingAllocatorTest, CompileOnlyDoesNotRegisterScalar) {
  // A compile-only op never runs its kAlloc or kWrite. The process-global cache
  // must not record a slot for a value that no op binds.
  int32_t val = 4242;
  const size_t live_before = GetScalarCache(0).LiveTensorCount();
  c10_neuron::set_compile_only(true);
  auto inside =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  c10_neuron::set_compile_only(false);
  EXPECT_FALSE(inside.has_value());
  EXPECT_EQ(GetScalarCache(0).LiveTensorCount(), live_before);

  // The same value outside compile-only mode binds normally: no FIFO was recorded
  // as a writer, so the first real use queues the bind and the write.
  auto outside =
      NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val), c10::ScalarType::Int, 0);
  ASSERT_TRUE(outside.has_value());
  syncDevice();
  EXPECT_NE(NeuronCachingAllocator::findTensor(outside->data_ptr()), nullptr);
}

namespace {
// Queue a host operation that runs `fn` on a host worker.
void submitHostOperation(const at::neuron::NeuronStream& stream, std::function<void()> fn) {
  auto kernel = std::make_unique<at::neuron::HostKernelExecution>(
      "test::host", std::vector<at::neuron::TensorDataRef>{},
      std::vector<at::neuron::TensorDataRef>{},
      [fn = std::move(fn)](const auto&, const auto&) { fn(); }, /*device_id=*/0);
  at::neuron::SubmitOperationContext(
      stream, std::make_unique<at::neuron::OperationContext>(std::move(kernel)));
}

// Set by the hook when synchronize() has drained the default stream of device 0.
std::atomic<std::promise<void>*> g_default_stream_drained{nullptr};

void SignalDefaultStreamDrained(c10::DeviceIndex device, c10::StreamId stream_id) {
  if (device != 0 || stream_id != at::neuron::getDefaultNeuronStream(0).id()) return;
  if (auto* drained = g_default_stream_drained.exchange(nullptr)) drained->set_value();
}
}  // namespace

TEST_F(NeuronCachingAllocatorTest, EmptyCacheKeepsASlotThatAnOperationQueuedDuringTheDrainReads) {
  // emptyCache() drains one stream at a time. While it waits on a user stream, a first use of
  // a value queues an operation that reads the slot on the default stream, which the drain has
  // passed, and drops its tensor. A queued operation keeps only the slot's address, so the
  // slot must outlive the drain.
  auto default_stream = at::neuron::getDefaultNeuronStream(0);
  auto user_stream = at::neuron::NeuronStream::createStream(0);
  if (user_stream.id() == default_stream.id()) {
    GTEST_SKIP() << "needs TORCH_NEURONX_ENABLE_STREAMS=1";
  }
  syncDevice();

  std::promise<void> user_stream_blocked, release_user_stream, drain_joined;
  auto release_user_stream_future = release_user_stream.get_future().share();
  auto drain_joined_future = drain_joined.get_future().share();
  submitHostOperation(user_stream, [&] {
    user_stream_blocked.set_value();
    release_user_stream_future.wait_for(std::chrono::seconds(10));
  });
  user_stream_blocked.get_future().wait();

  // emptyCache() takes its marks, then drains the default stream before the user stream.
  std::promise<void> default_drained;
  g_default_stream_drained = &default_drained;
  at::neuron::SetStreamSynchronizedHookForTesting(&SignalDefaultStreamDrained);
  std::atomic<bool> drain_done{false};
  std::thread drain([&] {
    NeuronCachingAllocator::emptyCache();
    drain_done = true;
  });
  const bool default_stream_drained =
      default_drained.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  const bool drain_waited = !drain_done.load();

  const int32_t val = 0x52000;
  void* va = nullptr;
  std::atomic<bool> read_after_drain{false};
  std::atomic<nrt_tensor_t*> read_slot{nullptr};
  {
    auto t = NeuronCachingAllocator::createCachedScalarTensor(&val, sizeof(val),
                                                              c10::ScalarType::Int, 0);
    if (t.has_value() && default_stream_drained) {
      va = t->data_ptr();
      // The drain has passed the default stream, so it does not wait on this operation.
      submitHostOperation(default_stream, [&] {
        drain_joined_future.wait_for(std::chrono::seconds(5));
        read_after_drain = drain_done.load();
        read_slot = NeuronCachingAllocator::findTensor(va);
      });
    }
  }
  release_user_stream.set_value();
  drain.join();
  at::neuron::SetStreamSynchronizedHookForTesting(nullptr);
  g_default_stream_drained = nullptr;
  drain_joined.set_value();
  syncDevice();

  ASSERT_TRUE(default_stream_drained) << "emptyCache() did not drain the default stream in 10 s";
  ASSERT_TRUE(drain_waited) << "emptyCache() returned while the user stream was blocked";
  ASSERT_NE(va, nullptr);
  ASSERT_TRUE(read_after_drain) << "the reader ran before emptyCache() returned";
  EXPECT_NE(read_slot.load(), nullptr) << "emptyCache() freed a slot that a queued operation reads";

  // With no use during the drain, the next emptyCache() frees the slot.
  NeuronCachingAllocator::emptyCache();
  EXPECT_EQ(NeuronCachingAllocator::findTensor(va), nullptr);
}

TEST_F(NeuronCachingAllocatorTest, RegisteredAllocatorIsDeviceAllocator) {
  EXPECT_EQ(deviceAllocator(), NeuronCachingAllocator::get());
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorInitializedFollowsRuntime) {
  auto* allocator = deviceAllocator();
  const bool was_initialized = c10_neuron::is_initialized();

  c10_neuron::set_initialized(false);
  EXPECT_FALSE(allocator->initialized());
  c10_neuron::set_initialized(true);
  EXPECT_TRUE(allocator->initialized());

  c10_neuron::set_initialized(was_initialized);
}

TEST_F(NeuronCachingAllocatorTest, DeviceStatsReportAllocatorStats) {
  constexpr int64_t kBytes = 1000;
  auto* allocator = deviceAllocator();
  const auto before = allocator->getDeviceStats(0);
  {
    auto dp = allocate(kBytes);
    syncDevice();

    const auto stats = allocator->getDeviceStats(0);
    const auto expected =
        at::neuron::metrics::DeviceMemoryStatsRegistry::Instance().GetMemoryStats(0);
    EXPECT_EQ(stats.allocated_bytes[kAllPool].current, expected.allocated_bytes.current);
    EXPECT_EQ(stats.allocated_bytes[kAllPool].peak, expected.allocated_bytes.peak);
    EXPECT_EQ(stats.reserved_bytes[kAllPool].current, expected.reserved_bytes.current);
    EXPECT_EQ(stats.active_bytes[kAllPool].current, expected.active_bytes.current);

    // requested_bytes and active_bytes count the requested size, allocated_bytes the block.
    EXPECT_EQ(stats.requested_bytes[kAllPool].current - before.requested_bytes[kAllPool].current,
              kBytes);
    EXPECT_EQ(stats.active_bytes[kAllPool].current - before.active_bytes[kAllPool].current, kBytes);
    EXPECT_GE(stats.allocated_bytes[kAllPool].current - before.allocated_bytes[kAllPool].current,
              kBytes);
    EXPECT_GE(stats.reserved_bytes[kAllPool].current, stats.allocated_bytes[kAllPool].current);
  }
  syncDevice();

  const auto after = allocator->getDeviceStats(0);
  EXPECT_EQ(after.allocated_bytes[kAllPool].current, before.allocated_bytes[kAllPool].current);
  EXPECT_EQ(after.requested_bytes[kAllPool].current, before.requested_bytes[kAllPool].current);
  EXPECT_EQ(after.requested_bytes[kAllPool].freed - before.requested_bytes[kAllPool].freed, kBytes);
}

// Like torch.neuron.memory_stats(), the hooks do not wait for queued work: here the worker
// binds the block late, and the hooks still return at once. After a synchronize, they are exact.
TEST_F(NeuronCachingAllocatorTest, DeviceStatsDoNotWaitForQueuedWork) {
  using Clock = std::chrono::steady_clock;
  constexpr int64_t kBytes = 4096;
  constexpr auto kDelay = std::chrono::milliseconds(1000);
  auto* allocator = deviceAllocator();
  g_vnc_bytes_limit = uint64_t{1} << 30;
  g_vnc_bytes_used = 0;
  g_vnc_stats_available = true;
  const auto before = allocator->getDeviceStats(0);
  {
    delayNextSegmentAllocation(kDelay);
    auto dp = allocate(kBytes);
    const auto start = Clock::now();
    allocator->getDeviceStats(0);
    allocator->resetPeakStats(0);
    allocator->resetAccumulatedStats(0);
    allocator->getMemoryInfo(0);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    EXPECT_LT(elapsed.count(), (kDelay / 2).count());

    syncDevice();
    const auto stats = allocator->getDeviceStats(0);
    EXPECT_EQ(stats.active_bytes[kAllPool].current - before.active_bytes[kAllPool].current, kBytes);
    EXPECT_GT(stats.reserved_bytes[kAllPool].current, before.reserved_bytes[kAllPool].current);
  }
  g_vnc_stats_available = false;
  syncDevice();
  EXPECT_EQ(allocator->getDeviceStats(0).active_bytes[kAllPool].current,
            before.active_bytes[kAllPool].current);
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorResetsPeakAndAccumulatedStats) {
  auto* allocator = deviceAllocator();
  {
    auto dp = allocate(4096);
    syncDevice();
  }
  syncDevice();

  allocator->resetPeakStats(0);
  auto stats = allocator->getDeviceStats(0);
  EXPECT_EQ(stats.allocated_bytes[kAllPool].peak, stats.allocated_bytes[kAllPool].current);
  EXPECT_EQ(stats.reserved_bytes[kAllPool].peak, stats.reserved_bytes[kAllPool].current);

  allocator->resetAccumulatedStats(0);
  stats = allocator->getDeviceStats(0);
  EXPECT_EQ(stats.allocated_bytes[kAllPool].allocated, 0);
  EXPECT_EQ(stats.allocated_bytes[kAllPool].freed, 0);
  EXPECT_EQ(stats.requested_bytes[kAllPool].freed, 0);
  EXPECT_EQ(stats.num_alloc_retries, 0);
  EXPECT_EQ(stats.num_ooms, 0);
}

// A statistics read does not report or clear the error of an earlier operation. The error
// stays for synchronize() to report.
TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorReadsKeepAnOperationError) {
  auto* allocator = deviceAllocator();
  g_vnc_bytes_limit = uint64_t{1} << 30;
  g_vnc_bytes_used = 0;
  g_vnc_stats_available = true;

  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(at::neuron::KernelTypeEnum::kHLO));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  ON_CALL(*kernel, ValidateImpl()).WillByDefault(Return(true));
  ON_CALL(*kernel, RequiresPrepare()).WillByDefault(Return(false));
  EXPECT_CALL(*kernel, GetKernelType()).Times(AnyNumber());
  EXPECT_CALL(*kernel, RequiresCompilation()).Times(AnyNumber());
  EXPECT_CALL(*kernel, ValidateImpl()).Times(AnyNumber());
  EXPECT_CALL(*kernel, RequiresPrepare()).Times(AnyNumber());
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .WillOnce([](NRT_STATUS*, at::neuron::nrt::SequenceId*, c10::StreamId) -> bool {
        throw std::runtime_error("The operation failed.");
      });
  at::neuron::SubmitOperationContext(
      at::neuron::getCurrentNeuronStream(0),
      std::make_unique<at::neuron::OperationContext>(std::move(kernel)));

  EXPECT_NO_THROW(allocator->getDeviceStats(0));
  EXPECT_NO_THROW(allocator->resetPeakStats(0));
  EXPECT_NO_THROW(allocator->resetAccumulatedStats(0));
  EXPECT_NO_THROW(allocator->getMemoryInfo(0));
  g_vnc_stats_available = false;

  EXPECT_THROW(at::neuron::synchronize(0), std::runtime_error);
  EXPECT_NO_THROW(at::neuron::synchronize(0));
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorEmptyCacheReturnsSegmentsToRuntime) {
  auto* allocator = deviceAllocator();
  const auto before = allocator->getDeviceStats(0);
  {
    auto dp = allocate(4096);
    syncDevice();
  }
  syncDevice();
  // The freed block stays in its cached segment.
  EXPECT_GT(allocator->getDeviceStats(0).reserved_bytes[kAllPool].current,
            before.reserved_bytes[kAllPool].current);
  ASSERT_FALSE(NeuronCachingAllocator::getSnapshotSegments().empty());

  // The runtime frees the segment. The session teardown verifies the call.
  EXPECT_CALL(*MockNRT::GetInstance(), nrt_tensor_free(_))
      .WillOnce(Invoke([](nrt_tensor_t** ptr) {
        if (ptr) *ptr = nullptr;
      }))
      .RetiresOnSaturation();
  allocator->emptyCache(c10::MempoolId_t{0, 0});

  EXPECT_TRUE(NeuronCachingAllocator::getSnapshotSegments().empty());
  EXPECT_EQ(allocator->getDeviceStats(0).reserved_bytes[kAllPool].current,
            before.reserved_bytes[kAllPool].current);
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorEmptyCacheRejectsPrivatePool) {
  const c10::MempoolId_t private_pool{1, 0};
  EXPECT_THROW(deviceAllocator()->emptyCache(private_pool), c10::NotImplementedError);
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorRejectsInvalidDeviceIndex) {
  auto* allocator = deviceAllocator();
  const auto invalid = static_cast<c10::DeviceIndex>(c10_neuron::device_count());
  // The statistics hooks take no -1. getMemoryInfo() takes -1 as the current device.
  EXPECT_THROW(allocator->getDeviceStats(invalid), c10::Error);
  EXPECT_THROW(allocator->getDeviceStats(-1), c10::Error);
  EXPECT_THROW(allocator->resetPeakStats(-1), c10::Error);
  EXPECT_THROW(allocator->resetAccumulatedStats(invalid), c10::Error);
  EXPECT_THROW(allocator->getMemoryInfo(invalid), c10::Error);
  EXPECT_THROW(allocator->getMemoryInfo(-2), c10::Error);
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorGetMemoryInfoReportsRuntimeStats) {
  constexpr uint64_t kGiB = uint64_t{1} << 30;
  g_vnc_bytes_limit = 16 * kGiB;
  g_vnc_bytes_used = 6 * kGiB;
  g_vnc_stats_available = true;
  const auto [free_bytes, total_bytes] = deviceAllocator()->getMemoryInfo(0);
  const auto current_device_info = deviceAllocator()->getMemoryInfo(-1);
  g_vnc_stats_available = false;

  EXPECT_EQ(free_bytes, 10 * kGiB);
  EXPECT_EQ(total_bytes, 16 * kGiB);
  EXPECT_EQ(current_device_info, std::make_pair(free_bytes, total_bytes));
}

TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorGetMemoryInfoFailsWithoutRuntimeStats) {
  auto* allocator = deviceAllocator();
  EXPECT_THROW(allocator->getMemoryInfo(0), c10::Error);
}

// The runtime returns no statistics before nrt_init(), and torch.accelerator does not start it.
// Only getMemoryInfo() starts it: a statistics query must not start the runtime before the
// process group does.
TEST_F(NeuronCachingAllocatorTest, DeviceAllocatorOnlyGetMemoryInfoStartsTheRuntime) {
  torch_neuronx::testing::MockNeuronBindingsSession bindings_session;
  auto* bindings = torch_neuronx::testing::MockNeuronBindings::GetInstance();
  auto* allocator = deviceAllocator();

  EXPECT_CALL(*bindings, maybe_lazy_init()).Times(0);
  allocator->initialized();
  allocator->getDeviceStats(0);
  allocator->resetPeakStats(0);
  allocator->resetAccumulatedStats(0);
  ::testing::Mock::VerifyAndClearExpectations(bindings);

  g_vnc_bytes_limit = uint64_t{1} << 30;
  g_vnc_bytes_used = 0;
  g_vnc_stats_available = true;
  EXPECT_CALL(*bindings, maybe_lazy_init()).Times(AtLeast(1));
  allocator->getMemoryInfo(0);
  g_vnc_stats_available = false;
}
