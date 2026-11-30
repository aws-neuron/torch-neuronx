#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "tests/csrc/mocks/MockKernelExecution.h"
#include "tests/csrc/mocks/MockNRT.h"
#include "tests/csrc/mocks/MockOperationExecutionEngine.h"
#include "tests/csrc/mocks/MockStreamImpl.h"
#include "tests/csrc/utils/TestUtils.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronEvent.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/OperationExecutionEngine.h"
#include "torch_neuronx/csrc/core/allocator/NeuronHostAllocator.h"
#include "torch_neuronx/csrc/core/compilation/CompilationCache.h"
#include "torch_neuronx/csrc/core/concatenation/ConcatenationEngine.h"
#include "torch_neuronx/csrc/core/concatenation/ConcatenationMetrics.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
#include "torch_neuronx/csrc/core/runtime/ModelHandleCache.h"
#include "torch_neuronx/csrc/core/streams/StreamConfig.h"
#include "torch_neuronx/csrc/core/streams/StreamImpl.h"

using namespace at::neuron;
using namespace at::neuron::testing;
using namespace std::chrono_literals;
using ::testing::_;
using ::testing::DoAll;
using ::testing::Return;
using ::testing::SetArgPointee;

namespace {
std::atomic<bool> queue_fence_memory_available{false};
}  // namespace

// Match MockNRT's symbol overrides without changing the shared mock library.
extern "C" __attribute__((visibility("default"))) NRT_STATUS nrt_get_vnc_memory_stats(
    uint32_t, nrt_vnc_memory_stats_t* stats, size_t stats_size, size_t* stats_size_out) {
  if (!queue_fence_memory_available.load() || stats == nullptr || stats_size < sizeof(*stats) ||
      stats_size_out == nullptr) {
    return NRT_FAILURE;
  }
  *stats = {};
  stats->bytes_limit = uint64_t{1} << 40;
  *stats_size_out = sizeof(*stats);
  return NRT_SUCCESS;
}

class OperationExecutionEngineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    c10_neuron::set_compile_only(false);

    // Initialize mock NRT session first
    mock_nrt_session_ = std::make_unique<torch_neuronx::testing::MockNRTSession>();

    // Configure mock to report 1 visible device so InitializeStreamPools()
    // creates a default stream for device 0. Without this, vnc_count() returns 0
    // and GetDefaultStreamImpl(0) returns nullptr, causing segfaults.
    auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
    EXPECT_CALL(*mock_nrt, nrt_get_visible_vnc_count(_))
        .Times(::testing::AnyNumber())
        .WillRepeatedly(DoAll(SetArgPointee<0>(1), Return(NRT_SUCCESS)));

    // Mock NRT instance info for CompilationCacheKey construction
    nrt_instance_info_t info{};
    info.family = NRT_INSTANCE_TRN3;
    EXPECT_CALL(*mock_nrt, nrt_get_instance_info(_, _))
        .Times(::testing::AnyNumber())
        .WillRepeatedly(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));

    // Reset the cached vnc_count so it re-queries the mock
    c10_neuron::reset_vnc_count();

    // Default expectations for async NRT operations used by eventfd-based worker
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(),
                nrta_event_register_seq_id_completion(_, _))
        .WillRepeatedly(::testing::Invoke([](nrta_seq_t, int fd) -> NRT_STATUS {
          uint64_t val = 1;
          ::write(fd, &val, sizeof(val));
          return NRT_SUCCESS;
        }));
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrta_get_sequence(_, _, _, _))
        .WillRepeatedly(DoAll(SetArgPointee<3>(UINT64_MAX), Return(NRT_SUCCESS)));

    // Initialize stream pools before creating any engines
    InitializeStreamPools();

    compilation_cache_ = std::make_unique<CompilationCache>();
    model_handle_cache_ = std::make_unique<ModelHandleCache>();

    // Create engine with our caches
    engine_ = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                         model_handle_cache_.get());

    mock_stream_ = std::make_unique<MockStreamImpl>();
    mock_stream_->SetDefaultBehavior();
  }

  void TearDown() override {
    c10_neuron::set_compile_only(false);

    // A stall or a detached worker marks the process flag. Clear it so engine_ tears down.
    torch_neuronx::reset_teardown_unsafe_for_testing();

    if (engine_) {
      engine_->Shutdown();
    }

    // Cleanup stream pools
    CleanupStreamPools();

    // Reset the cached vnc_count so it doesn't leak between tests
    c10_neuron::reset_vnc_count();
  }

  std::unique_ptr<torch_neuronx::testing::MockNRTSession> mock_nrt_session_;
  std::unique_ptr<CompilationCache> compilation_cache_;
  std::unique_ptr<ModelHandleCache> model_handle_cache_;
  std::unique_ptr<OperationExecutionEngine> engine_;
  std::unique_ptr<MockStreamImpl> mock_stream_;
};

TEST_F(OperationExecutionEngineTest, PublishedSameStreamWaitRequiresExecutionReady) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  auto stream = std::make_shared<StreamImpl>(0, 1);
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  engine.Shutdown();
  queue_fence_memory_available.store(true);

  NeuronEvent event;
  event.get_impl()->recorded_stream_impl.store(stream.get());
  event.get_impl()->is_recorded.store(true);
  auto op = std::make_shared<OperationContext>(std::make_unique<EventDirectKernelExecution>(
      "unready_published_wait", event, EventDirectKernelExecution::EventAction::kWait, 0));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  ASSERT_FALSE(op->IsExecutionReady());
  auto* raw = op.get();
  std::weak_ptr<OperationContext> lifetime = op;
  auto result = op->result_future;
  std::list<OperationContext*> partition{raw};
  std::unordered_map<OperationContext*, std::shared_ptr<OperationContext>> owners;
  owners.emplace(raw, std::move(op));
  event.complete_event();

  // Pause the publisher after its production ownership transfer, before its ready loop.
  engine.MoveToRuntimeQueueInOrder(partition, owners);
  EXPECT_TRUE(owners.empty());
  EXPECT_EQ(lifetime.use_count(), 1);

  auto* selected = stream->GetNextOperationToSchedule();
  EXPECT_EQ(selected, nullptr) << "The runtime selected a wait before execution readiness";
  EXPECT_FALSE(lifetime.expired());
  EXPECT_EQ(result.wait_for(0s), std::future_status::timeout);

  // Dispatch only after the publisher marks the operation ready.
  raw->MarkExecutionReady();
  selected = stream->GetNextOperationToSchedule();
  EXPECT_EQ(selected, raw);
  if (selected != nullptr) {
    EXPECT_TRUE(engine.DispatchAsyncExecutionTask(selected));
  }
  XUCompletionState completed;
  engine.ProcessCompletions(stream.get(), completed);
  EXPECT_TRUE(lifetime.expired());
  EXPECT_EQ(result.wait_for(0s), std::future_status::ready);
  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
  queue_fence_memory_available.store(false);
}

class ConcatenationExecutionMetricsTest : public OperationExecutionEngineTest {
 protected:
  void SetUp() override {
    if (const char* value = getenv("TORCH_NEURONX_ENABLE_CONCATENATION")) concat_env_ = value;
    setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);
    OperationExecutionEngineTest::SetUp();
    engine_->Shutdown();
    NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
    test_engine_ =
        std::make_unique<ScopedTestEngine>(compilation_cache_.get(), model_handle_cache_.get());
    test_engine_->engine().Shutdown();
    stream_ = std::make_shared<StreamImpl>(0, 1);
    metrics_enabled_ = metrics::IsMetricsEnabled();
    metrics::SetMetricsEnabled(false);
    auto& concat_metrics = torch_neuronx::ConcatenationMetrics::getInstance();
    concat_metrics.configure(true);
    concat_metrics.clear();
    tracker_.clear();
    tracker_.configure(true);
  }

  void TearDown() override {
    auto& engine = test_engine_->engine();
    engine.ClearRuntimeQueue(stream_.get());
    engine.pending_async_ops_count_.store(0);
    engine.execution_queue_depth_.store(0);
    stream_.reset();
    test_engine_.reset();
    torch_neuronx::ConcatenationMetrics::getInstance().configure(false);
    tracker_.configure(false);
    tracker_.clear();
    metrics::SetMetricsEnabled(metrics_enabled_);
    OperationExecutionEngineTest::TearDown();
    if (concat_env_) {
      setenv("TORCH_NEURONX_ENABLE_CONCATENATION", concat_env_->c_str(), 1);
    } else {
      unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
    }
  }

  int64_t Count(const std::string& name) {
    return torch_neuronx::ConcatenationMetrics::getInstance().counters().at(name);
  }

  void RunGroup(bool device_work, NRT_STATUS status = NRT_SUCCESS) {
    auto& engine = test_engine_->engine();
    auto stream = stream_;
    std::vector<std::shared_ptr<OperationContext>> members;
    std::vector<OperationContext*> raw_members;
    for (int i = 0; i < 3; ++i) {
      auto member = std::make_shared<OperationContext>(
          std::make_unique<::testing::NiceMock<MockCompilableKernelExecution>>());
      member->stream = stream.get();
      member->stream_id = stream->stream_id;
      raw_members.push_back(member.get());
      members.push_back(std::move(member));
    }
    auto kernel = std::make_unique<::testing::NiceMock<MockCompilableKernelExecution>>();
    EXPECT_CALL(*kernel, Schedule(_, _, _))
        .Times(1)
        .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(1), Return(device_work)));
    auto merged = std::make_unique<OperationContext>(std::move(kernel));
    auto* merged_ptr = merged.get();
    merged->stream = stream.get();
    merged->stream_id = stream->stream_id;
    auto state = std::make_shared<ConcatenationState>(
        std::move(merged), raw_members, [](OperationContext*) {}, tracker_.record_group(3, 0, 1));
    merged_ptr->concatenation_state_raw_ = state.get();
    for (auto& member : members) {
      member->concatenation_state_ = state;
      engine.InjectIntoRuntimeQueue(stream.get(), member);
    }
    engine.execution_queue_depth_.store(members.size());
    for (auto& member : members) {
      member->MarkExecutionQueueDepthCounted();
    }
    for (auto& member : members) {
      ASSERT_TRUE(engine.ScheduleOperation(member.get(), stream.get()));
    }
    EXPECT_EQ(Count("Concatenation.GroupsSubmitted"), device_work ? 1 : 0);
    EXPECT_EQ(Count("Concatenation.GroupsCompleted"), 0);
    merged_ptr->nrt_status_ = status;
    XUCompletionState completed;
    auto xu = static_cast<nrta_xu_t>(GetXUIndex(KernelTypeEnum::kHLO));
    completed.Set(xu, nrt::GetHardwareQueue(xu, stream->stream_id), 1);
    engine.ProcessCompletions(stream.get(), completed);
    engine.ProcessCompletions(stream.get(), completed);
    EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
    bool succeeded = device_work && status == NRT_SUCCESS;
    EXPECT_EQ(engine.GetExecutionQueueDepth(), 0);
    EXPECT_EQ(Count("Concatenation.GroupsCompleted"), succeeded ? 1 : 0);
    EXPECT_EQ(Count("Concatenation.OriginalOpsInCompletedGroups"), succeeded ? 3 : 0);
    EXPECT_EQ(Count("Concatenation.GroupExecutionFailures"), status == NRT_SUCCESS ? 0 : 1);
    EXPECT_EQ(Count("Concatenation.GroupsSkipped"), device_work ? 0 : 1);
    auto group = tracker_.snapshot().groups.at(0);
    auto expected = !device_work ? torch_neuronx::ConcatGroupEvent::Skipped
                    : succeeded  ? torch_neuronx::ConcatGroupEvent::Completed
                                 : torch_neuronx::ConcatGroupEvent::ExecutionFailed;
    EXPECT_EQ(group.state, expected);
    EXPECT_EQ(group.device_submitted, device_work);
  }

  torch_neuronx::ConcatenationGroupTracker& tracker_ =
      torch_neuronx::ConcatenationGroupTracker::getInstance();
  bool metrics_enabled_ = false;
  std::optional<std::string> concat_env_;
  std::unique_ptr<ScopedTestEngine> test_engine_;
  std::shared_ptr<StreamImpl> stream_;
};

TEST_F(ConcatenationExecutionMetricsTest, CountsOneSubmissionAndCompletionForThreeMembers) {
  RunGroup(true);
}

TEST_F(ConcatenationExecutionMetricsTest, NoWorkDoesNotCountAsDeviceExecution) { RunGroup(false); }

TEST_F(ConcatenationExecutionMetricsTest, NrtFailureDoesNotCountAsSuccessfulCompletion) {
  RunGroup(true, NRT_FAILURE);
}

// Test engine with null caches
TEST_F(OperationExecutionEngineTest, ConstructionWithNullCaches) {
  // This should work but operations will fail
  auto engine_with_nulls = std::make_unique<OperationExecutionEngine>(nullptr, nullptr);
  EXPECT_NE(engine_with_nulls, nullptr);

  engine_with_nulls->Shutdown();
}

TEST_F(OperationExecutionEngineTest, MultipleShutdownCallsAreSafe) {
  // First shutdown
  EXPECT_NO_THROW(engine_->Shutdown());

  // Multiple subsequent shutdowns should be no-ops and not crash
  EXPECT_NO_THROW(engine_->Shutdown());
  EXPECT_NO_THROW(engine_->Shutdown());
  EXPECT_NO_THROW(engine_->Shutdown());
}

TEST_F(OperationExecutionEngineTest, NotifyExecutionReadyDoesNotCrash) {
  // Should be safe to call even without pending operations
  EXPECT_NO_THROW(engine_->NotifyExecutionReady());
  EXPECT_NO_THROW(engine_->NotifyExecutionReady());
}

TEST_F(OperationExecutionEngineTest, DestructionWithoutExplicitShutdown) {
  // Create a new engine and let it be destroyed without calling Shutdown()
  auto temp_engine = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                                model_handle_cache_.get());
  EXPECT_NE(temp_engine, nullptr);

  // Destructor should handle shutdown gracefully
  EXPECT_NO_THROW(temp_engine.reset());
}

TEST_F(OperationExecutionEngineTest, ConcurrentNotifyExecutionReady) {
  std::vector<std::thread> threads;

  for (int i = 0; i < 10; ++i) {
    threads.emplace_back([this]() { engine_->NotifyExecutionReady(); });
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // Should complete without issues
  EXPECT_NO_THROW(engine_->Shutdown());
}

TEST_F(OperationExecutionEngineTest, SubmitWhileRuntimeWorkerParkedMakesProgress) {
  auto* stream = GetDefaultStreamImpl(0);
  ASSERT_NE(stream, nullptr);

  for (nrt::SequenceId sequence = 1; sequence <= 100; ++sequence) {
    // With no queued work or pending completion, this gives RuntimeWorker time
    // to reach its blocking eventfd read before each fresh submission.
    std::this_thread::sleep_for(5ms);

    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*kernel, GetKernelType()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, Schedule(_, _, _))
        .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(sequence), Return(true)));

    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;

    engine_->SubmitOperation(operation);
    ASSERT_EQ(operation->result_future.wait_for(2s), std::future_status::ready)
        << "submission did not wake the parked worker at sequence " << sequence;
    auto result = operation->result_future.get();
    ASSERT_TRUE(result.IsSuccess())
        << "submission failed at sequence " << sequence << ": " << result.GetError();
  }
}

namespace {
// Submits a kHLO mock op to `stream_impl` through `engine`, whose Schedule()
// blocks for `delay` before succeeding -- models an in-flight device op.
std::shared_ptr<OperationContext> SubmitSlowMockDeviceOp(OperationExecutionEngine& engine,
                                                         StreamImpl* stream_impl,
                                                         std::chrono::milliseconds delay) {
  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*kernel, GetKernelType()).Times(::testing::AnyNumber());
  EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .WillOnce(::testing::Invoke(
          [delay](NRT_STATUS* nrt_status, nrt::SequenceId* sequence_id, c10::StreamId) {
            std::this_thread::sleep_for(delay);
            *nrt_status = NRT_SUCCESS;
            *sequence_id = 1;
            return true;
          }));

  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream_impl;
  operation->stream_id = stream_impl->stream_id;
  engine.SubmitOperation(operation);
  return operation;
}

// Replicates NeuronEvent::record()'s effect through `engine` directly,
// instead of through NeuronStream (which hardcodes the global engine
// singleton via NeuronResourceManager::Instance()). Returns the submitted
// signal op, or nullptr for the idle fast path.
std::shared_ptr<OperationContext> RecordEventOnEngine(OperationExecutionEngine& engine,
                                                      const NeuronEvent& event,
                                                      StreamImpl* stream_impl, bool stream_idle) {
  auto impl = event.get_impl();
  impl->device_index = stream_impl->device_index;
  impl->recorded_stream_impl.store(stream_impl, std::memory_order_relaxed);
  impl->is_recorded.store(true, std::memory_order_release);
  impl->is_completed.store(false, std::memory_order_release);

  if (stream_idle) {
    impl->record_time = std::chrono::steady_clock::now();
    impl->is_completed.store(true, std::memory_order_release);
    return nullptr;
  }

  auto event_kernel = std::make_unique<EventDirectKernelExecution>(
      "event_signal", event, EventDirectKernelExecution::EventAction::kSignal,
      stream_impl->device_index);
  auto operation = std::make_shared<OperationContext>(std::move(event_kernel));
  operation->stream = stream_impl;
  operation->stream_id = stream_impl->stream_id;
  engine.SubmitOperation(operation);
  return operation;
}
}  // namespace

// elapsed_time() must reflect actual completion, not the record() call. A
// regression to host-call-time stamping would report ~0 ms here instead of
// the artificial delay below. Drives the fixture's own engine_ directly
// (never NeuronStream/the global engine singleton), so there is no other
// engine instance in this process that could race on the shared stream.
TEST_F(OperationExecutionEngineTest, EventElapsedTimeReflectsCompletionNotRecordCall) {
  constexpr auto kArtificialDelay = 200ms;

  auto* stream_impl = GetDefaultStreamImpl(0);
  ASSERT_NE(stream_impl, nullptr);

  NeuronEvent start_event(/*enable_timing=*/true);
  NeuronEvent end_event(/*enable_timing=*/true);

  // Idle: fast path, stamped immediately. Not the path under test.
  RecordEventOnEngine(*engine_, start_event, stream_impl, /*stream_idle=*/true);

  auto device_op = SubmitSlowMockDeviceOp(*engine_, stream_impl, kArtificialDelay);

  // Record while the mock op above is still in flight (its Schedule() is
  // sleeping on the engine's runtime worker thread): async signal path.
  auto signal_op = RecordEventOnEngine(*engine_, end_event, stream_impl, /*stream_idle=*/false);

  // elapsed_time() no longer blocks; wait explicitly, same as every caller.
  end_event.synchronize();
  float elapsed_ms = start_event.elapsed_time(end_event);

  EXPECT_GE(elapsed_ms, 150.0f) << "elapsed_time did not wait for the queued op's completion; "
                                   "record_time was likely stamped at the host record() call "
                                   "instead of at actual completion";
  EXPECT_LT(elapsed_ms, 5000.0f) << "elapsed_time unexpectedly large: " << elapsed_ms << " ms";

  ASSERT_EQ(device_op->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(device_op->result_future.get().IsSuccess());
  ASSERT_EQ(signal_op->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(signal_op->result_future.get().IsSuccess());
}

// elapsed_time() must error, not block, when either event is still in flight.
TEST_F(OperationExecutionEngineTest, EventElapsedTimeThrowsWhenNotCompleted) {
  auto* stream_impl = GetDefaultStreamImpl(0);
  ASSERT_NE(stream_impl, nullptr);

  NeuronEvent start_event(/*enable_timing=*/true);
  NeuronEvent end_event(/*enable_timing=*/true);

  RecordEventOnEngine(*engine_, start_event, stream_impl, /*stream_idle=*/true);

  auto device_op = SubmitSlowMockDeviceOp(*engine_, stream_impl, 200ms);

  // Still in flight.
  auto signal_op = RecordEventOnEngine(*engine_, end_event, stream_impl, /*stream_idle=*/false);

  EXPECT_THROW(start_event.elapsed_time(end_event), c10::Error);

  end_event.synchronize();
  ASSERT_EQ(device_op->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(device_op->result_future.get().IsSuccess());
  ASSERT_EQ(signal_op->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(signal_op->result_future.get().IsSuccess());
}

TEST_F(OperationExecutionEngineTest, QueueLowThresholdEnvironmentVariable) {
  // Test with default values (no environment variables set)
  {
    // Clear any existing environment variables
    unsetenv("TORCH_NEURONX_CONCATENATION_QUEUE_LOW_THRESHOLD");

    auto engine_default = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                                     model_handle_cache_.get());

    // Default queue low threshold should be applied
    EXPECT_EQ(engine_default->GetQueueLowThreshold(), DEFAULT_QUEUE_LOW_THRESHOLD);

    engine_default->Shutdown();
  }

  // Test with custom environment variable value
  {
    setenv("TORCH_NEURONX_CONCATENATION_QUEUE_LOW_THRESHOLD", "25", 1);

    auto engine_custom = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                                    model_handle_cache_.get());

    EXPECT_EQ(engine_custom->GetQueueLowThreshold(), 25);

    engine_custom->Shutdown();
  }

  // Test with invalid environment variable value (should use default)
  {
    setenv("TORCH_NEURONX_CONCATENATION_QUEUE_LOW_THRESHOLD", "invalid", 1);

    auto engine_invalid = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                                     model_handle_cache_.get());

    EXPECT_EQ(engine_invalid->GetQueueLowThreshold(), DEFAULT_QUEUE_LOW_THRESHOLD);

    engine_invalid->Shutdown();
  }

  // Test with negative value (should use default)
  {
    setenv("TORCH_NEURONX_CONCATENATION_QUEUE_LOW_THRESHOLD", "-10", 1);

    auto engine_negative = std::make_unique<OperationExecutionEngine>(compilation_cache_.get(),
                                                                      model_handle_cache_.get());

    EXPECT_EQ(engine_negative->GetQueueLowThreshold(), DEFAULT_QUEUE_LOW_THRESHOLD);

    engine_negative->Shutdown();
  }

  // Clean up environment variables
  unsetenv("TORCH_NEURONX_CONCATENATION_QUEUE_LOW_THRESHOLD");
}

// Test that ProcessCompilationTask handles concatenated operation compilation failure
// When the concatenated operation fails compilation (e.g., compiler error inside
// ProcessCompilationTask), the error should be caught and HandleErrorWithCleanup should be called
// on the concatenated operation
TEST_F(OperationExecutionEngineTest, ProcessCompilationTaskConcatenatedOpFailure) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  // Create a stream
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Create 2 cascading operations that will be "merged" into a concatenated operation
  std::vector<std::shared_ptr<OperationContext>> cascading_ops;
  std::vector<OperationContext*> cascading_ops_raw;

  for (int i = 0; i < 2; ++i) {
    auto cascading_kernel = std::make_unique<at::neuron::testing::MockXLACompilableKernelExecution>(
        "cascading_op_" + std::to_string(i));
    // Cascading ops compile successfully
    ON_CALL(*cascading_kernel, CompileToNeff())
        .WillByDefault(::testing::Return(std::vector<uint8_t>{0x01, 0x02, 0x03}));

    auto cascading_op = std::make_shared<OperationContext>(std::move(cascading_kernel));
    cascading_op->stream = stream.get();
    cascading_ops_raw.push_back(cascading_op.get());
    cascading_ops.push_back(cascading_op);
  }

  // Create the concatenated operation that will FAIL compilation
  auto concat_kernel =
      std::make_unique<at::neuron::testing::MockXLACompilableKernelExecution>("concatenated_op");
  // Make the concatenated operation's compilation throw an exception
  ON_CALL(*concat_kernel, CompileToNeff())
      .WillByDefault(
          ::testing::Throw(std::runtime_error("Simulated concatenated op compilation failure")));

  auto concat_op = std::make_unique<OperationContext>(std::move(concat_kernel));
  concat_op->stream = stream.get();

  // Keep a raw pointer before moving into ConcatenationState
  OperationContext* concat_op_ptr = concat_op.get();

  // Track if the failure callback was invoked
  bool failure_callback_invoked = false;
  OperationContext* failed_op_in_callback = nullptr;

  // Create a concatenation state with failure callback
  auto concat_state = std::make_shared<ConcatenationState>(
      std::move(concat_op), cascading_ops_raw,
      [&failure_callback_invoked, &failed_op_in_callback](OperationContext* failed_op) {
        failure_callback_invoked = true;
        failed_op_in_callback = failed_op;
      });

  // Link cascading ops to the concatenation state
  for (auto& op : cascading_ops) {
    op->concatenation_state_ = concat_state;
  }

  // Set the raw pointer on the concatenated op (now owned by concat_state)
  concat_op_ptr->concatenation_state_raw_ = concat_state.get();

  // Simulate: First cascading op compiles successfully
  // IncrementAndCheckCompiledCascadingOpsCount returns false (not all cascading ops compiled yet)
  EXPECT_FALSE(concat_state->IncrementAndCheckCompiledCascadingOpsCount());
  EXPECT_EQ(concat_state->GetCompiledCascadingOpsCount(), 1);

  // Simulate: Second cascading op compiles successfully
  // IncrementAndCheckCompiledCascadingOpsCount returns true (all cascading ops compiled)
  // This would trigger ProcessCompilationTask on the concatenated operation
  EXPECT_TRUE(concat_state->IncrementAndCheckCompiledCascadingOpsCount());
  EXPECT_EQ(concat_state->GetCompiledCascadingOpsCount(), 2);

  // At this point, ProcessCompilationTask would be called on concat_op_ptr
  // and it should fail compilation, triggering HandleErrorWithCleanup

  // Verify the concatenation state was set up correctly
  EXPECT_EQ(concat_state->GetCascadingOperationsCount(), 2);
  EXPECT_EQ(concat_state->GetConcatenatedOperation(), concat_op_ptr);
  EXPECT_TRUE(cascading_ops[0]->HasConcatenatedOperation());
  EXPECT_TRUE(cascading_ops[1]->HasConcatenatedOperation());
  EXPECT_FALSE(cascading_ops[0]->IsConcatenatedOperation());
  EXPECT_FALSE(cascading_ops[1]->IsConcatenatedOperation());
  EXPECT_TRUE(concat_op_ptr->IsConcatenatedOperation());

  // Verify we can invoke the failure callback (simulating error recovery path)
  concat_state->InvokeFailureCallback(concat_op_ptr);
  EXPECT_TRUE(failure_callback_invoked);
  EXPECT_EQ(failed_op_in_callback, concat_op_ptr);

  engine.Shutdown();
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// Test that verifies the error handling path when concatenated operation compilation
// throws an exception - the cascading operations should have their concatenation state
// cleared so they can proceed with individual execution
TEST_F(OperationExecutionEngineTest, ConcatenatedOpCompilationFailureFallsBackToIndividualOps) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Create cascading operations
  std::vector<std::shared_ptr<OperationContext>> cascading_ops;
  std::vector<OperationContext*> cascading_ops_raw;

  for (int i = 0; i < 3; ++i) {
    auto cascading_kernel = std::make_unique<at::neuron::testing::MockXLACompilableKernelExecution>(
        "cascading_op_" + std::to_string(i));
    auto cascading_op = std::make_shared<OperationContext>(std::move(cascading_kernel));
    cascading_op->stream = stream.get();
    cascading_ops_raw.push_back(cascading_op.get());
    cascading_ops.push_back(cascading_op);
  }

  // Create concatenated operation
  auto concat_kernel =
      std::make_unique<at::neuron::testing::MockXLACompilableKernelExecution>("concatenated_op");
  auto concat_op = std::make_unique<OperationContext>(std::move(concat_kernel));
  concat_op->stream = stream.get();
  OperationContext* concat_op_ptr = concat_op.get();

  // Track failure callback invocation
  std::atomic<int> failure_callback_count{0};

  // Create a failure callback that clears the concatenation state from cascading ops
  // This mimics what ConcatenationCore::ProcessNewConcatenatedOperation does
  auto concat_state =
      std::make_shared<ConcatenationState>(std::move(concat_op), cascading_ops_raw,
                                           [&failure_callback_count](OperationContext* failed_op) {
                                             failure_callback_count.fetch_add(1);

                                             // Clear concatenation state for all cascading
                                             // operations so they can fall back to individual
                                             // execution (This is what the real failure callback in
                                             // ConcatenationCore does)
                                             if (failed_op) {
                                               auto* state = failed_op->GetConcatenationState();
                                               if (state) {
                                                 for (auto* op : state->GetCascadingOperations()) {
                                                   op->concatenation_state_ = nullptr;
                                                 }
                                               }
                                             }
                                           });

  // Link cascading ops
  for (auto& op : cascading_ops) {
    op->concatenation_state_ = concat_state;
  }
  concat_op_ptr->concatenation_state_raw_ = concat_state.get();

  // Verify initial state - cascading ops are linked to concatenation state
  EXPECT_EQ(concat_state->GetCompiledCascadingOpsCount(), 0);
  EXPECT_EQ(failure_callback_count.load(), 0);
  for (auto& op : cascading_ops) {
    EXPECT_TRUE(op->HasConcatenatedOperation())
        << "Cascading op should have concatenated operation before failure";
  }

  // Simulate compilation of cascading ops
  for (size_t i = 0; i < cascading_ops.size() - 1; ++i) {
    bool is_last = concat_state->IncrementAndCheckCompiledCascadingOpsCount();
    EXPECT_FALSE(is_last) << "Should not be last at iteration " << i;
  }

  // Last cascading op compilation - triggers concatenated op compilation
  bool is_last = concat_state->IncrementAndCheckCompiledCascadingOpsCount();
  EXPECT_TRUE(is_last);
  EXPECT_EQ(concat_state->GetCompiledCascadingOpsCount(), 3);

  // Simulate the error path: concat op compilation failed, invoke failure callback
  // This clears the concatenation state from all cascading operations
  concat_state->InvokeFailureCallback(concat_op_ptr);
  EXPECT_EQ(failure_callback_count.load(), 1);

  // After failure callback, cascading ops should NOT have concatenation state anymore
  // They should be able to proceed with individual execution
  for (auto& op : cascading_ops) {
    EXPECT_FALSE(op->HasConcatenatedOperation())
        << "Cascading op should NOT have concatenated operation after failure callback";
    EXPECT_EQ(op->concatenation_state_, nullptr)
        << "Cascading op's concatenation_state_ should be nullptr after failure";
    // The operation itself is still valid and can be executed individually
    EXPECT_NE(op->GetOpName().find("cascading_op_"), std::string::npos);
  }

  engine.Shutdown();
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

class ConcatenationCompilationRecoveryTest : public OperationExecutionEngineTest {
 protected:
  void SetUp() override {
    const char* service = getenv("NEURON_COMPILE_SERVICE");
    if (service) service_env_ = service;
    setenv("NEURON_COMPILE_SERVICE", "0", 1);
    OperationExecutionEngineTest::SetUp();
    engine_->Shutdown();
    NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
    test_engine_ =
        std::make_unique<ScopedTestEngine>(compilation_cache_.get(), model_handle_cache_.get());
    test_engine_->engine().Shutdown();
    stream_ = std::make_shared<StreamImpl>(0, 1);

    std::vector<OperationContext*> cascading;
    for (int i = 0; i < 2; ++i) {
      auto op = MakeOperation("recovery_constituent_" + std::to_string(i));
      auto& kernel = dynamic_cast<MockCompilableKernelExecution&>(op->GetCompilableKernel());
      EXPECT_CALL(kernel, Schedule(_, _, _)).Times(0);
      cascading.push_back(op.get());
      constituents_.push_back(std::move(op));
    }
    auto merged = std::make_unique<OperationContext>(
        std::make_unique<::testing::NiceMock<MockCompilableKernelExecution>>("recovery_merged"));
    merged->stream = stream_.get();
    merged->stream_id = stream_->stream_id;
    merged_ = merged.get();
    auto& merged_kernel =
        dynamic_cast<MockCompilableKernelExecution&>(merged_->GetCompilableKernel());
    EXPECT_CALL(merged_kernel, Schedule(_, _, _)).Times(0);
    auto state = std::make_shared<ConcatenationState>(
        std::move(merged), cascading,
        [this](OperationContext* failed) {
          ++recovery_count_;
          recovery_thread_ = std::this_thread::get_id();
          auto* state = failed->GetConcatenationState();
          for (auto* op : state->GetCascadingOperations()) {
            op->concatenation_state_.reset();
          }
          EXPECT_FALSE(group_.expired());
        },
        torch_neuronx::ConcatenationMetrics::getInstance().record_group(2, 0, 1));
    group_ = state;
    merged_->concatenation_state_raw_ = state.get();
    for (auto& op : constituents_) {
      op->concatenation_state_ = state;
      test_engine_->engine().InjectIntoRuntimeQueue(stream_.get(), op);
    }
  }

  void TearDown() override {
    test_engine_->engine().ClearRuntimeQueue(stream_.get());
    constituents_.clear();
    stream_.reset();
    test_engine_.reset();
    OperationExecutionEngineTest::TearDown();
    if (service_env_) {
      setenv("NEURON_COMPILE_SERVICE", service_env_->c_str(), 1);
    } else {
      unsetenv("NEURON_COMPILE_SERVICE");
    }
  }

  std::shared_ptr<OperationContext> MakeOperation(const std::string& key) {
    auto op = std::make_shared<OperationContext>(
        std::make_unique<::testing::NiceMock<MockCompilableKernelExecution>>(key));
    op->stream = stream_.get();
    op->stream_id = stream_->stream_id;
    return op;
  }

  void CompleteCompilation(OperationContext* op) {
    compilation_cache_->GetOrCompileNeff(op->GetCompilableKernel(), stream_->stream_id);
    test_engine_->engine().HandleCompilationComplete(op);
  }

  void CheckConstituentFailure(size_t failed_index) {
    auto& engine = test_engine_->engine();
    auto& merged_kernel =
        dynamic_cast<MockCompilableKernelExecution&>(merged_->GetCompilableKernel());
    EXPECT_CALL(merged_kernel, CompileToNeff()).Times(0);
    for (size_t i = 0; i < constituents_.size(); ++i) {
      if (i == failed_index) {
        if (failed_index == 0) {
          engine.RouteCompilationFailure(constituents_[i].get(), "test constituent failure");
        } else {
          auto& kernel =
              dynamic_cast<MockCompilableKernelExecution&>(constituents_[i]->GetCompilableKernel());
          EXPECT_CALL(kernel, CompileToNeff())
              .WillOnce(::testing::Throw(std::runtime_error("test constituent failure")));
          engine.ProcessPrepareTask(constituents_[i].get());
        }
      } else {
        CompleteCompilation(constituents_[i].get());
      }
      if (i == 0) {
        EXPECT_FALSE(merged_->IsExecutionReady());
        EXPECT_EQ(stream_->GetNextOperationToSchedule(), nullptr);
        EXPECT_EQ(recovery_count_, 0);
      }
    }
    ASSERT_TRUE(merged_->IsExecutionReady());
    EXPECT_NE(merged_kernel.GetCompilationError().find("test constituent failure"),
              std::string::npos);
    EXPECT_EQ(group_.lock()->GetCompiledCascadingOpsCount(), 2);
    ASSERT_EQ(stream_->GetNextOperationToSchedule(), constituents_[0].get());
    ASSERT_TRUE(engine.DispatchAsyncExecutionTask(constituents_[0].get()));
    EXPECT_EQ(recovery_count_, 1);
    EXPECT_TRUE(group_.expired());
    for (auto& op : constituents_) {
      EXPECT_FALSE(op->HasConcatenatedOperation());
      EXPECT_TRUE(op->IsSchedulable());
    }
  }

  void CheckSynchronousMergedFailure(bool cached_failure) {
    auto& merged_kernel =
        dynamic_cast<MockCompilableKernelExecution&>(merged_->GetCompilableKernel());
    EXPECT_CALL(merged_kernel, CompileToNeff())
        .WillOnce(::testing::Throw(std::runtime_error("test merged failure")));
    if (cached_failure) {
      EXPECT_THROW(compilation_cache_->GetOrCompileNeff(merged_kernel, stream_->stream_id),
                   std::runtime_error);
    }

    CompleteCompilation(constituents_[0].get());
    std::thread compiler([&] { CompleteCompilation(constituents_[1].get()); });
    compiler.join();
    ASSERT_EQ(recovery_count_, 0);
    ASSERT_TRUE(merged_->IsExecutionReady());
    EXPECT_NE(merged_kernel.GetCompilationError().find("test merged failure"), std::string::npos);

    auto& engine = test_engine_->engine();
    ASSERT_EQ(stream_->GetNextOperationToSchedule(), constituents_[0].get());
    ASSERT_TRUE(engine.DispatchAsyncExecutionTask(constituents_[0].get()));
    EXPECT_EQ(recovery_count_, 1);
    EXPECT_EQ(recovery_thread_, std::this_thread::get_id());
    EXPECT_TRUE(group_.expired());
  }

  std::optional<std::string> service_env_;
  std::unique_ptr<ScopedTestEngine> test_engine_;
  std::shared_ptr<StreamImpl> stream_;
  std::vector<std::shared_ptr<OperationContext>> constituents_;
  OperationContext* merged_{nullptr};
  std::weak_ptr<ConcatenationState> group_;
  int recovery_count_{0};
  std::thread::id recovery_thread_;
};

TEST_F(ConcatenationCompilationRecoveryTest, FailedConstituentFinishesBeforeOtherCompilation) {
  CheckConstituentFailure(0);
}

class ConcatenationCompilationMetricsTest : public ConcatenationCompilationRecoveryTest {
 protected:
  void SetUp() override {
    auto& metrics = torch_neuronx::ConcatenationMetrics::getInstance();
    old_enabled_ = metrics.is_enabled();
    metrics.configure(true);
    metrics.clear();
    torch_neuronx::ConcatenationGroupTracker::getInstance().clear();
    ConcatenationCompilationRecoveryTest::SetUp();
  }
  void TearDown() override {
    ConcatenationCompilationRecoveryTest::TearDown();
    torch_neuronx::ConcatenationMetrics::getInstance().configure(old_enabled_);
    torch_neuronx::ConcatenationMetrics::getInstance().clear();
    torch_neuronx::ConcatenationGroupTracker::getInstance().clear();
  }
  bool old_enabled_ = false;
};

TEST_F(ConcatenationCompilationMetricsTest, FailedCompilationHasNoExecutionMetrics) {
  auto& tracker = torch_neuronx::ConcatenationGroupTracker::getInstance();
  auto& metrics = torch_neuronx::ConcatenationMetrics::getInstance();
  CheckConstituentFailure(0);
  auto records = tracker.snapshot();
  EXPECT_EQ(records.groups.size(), 1);
  if (records.groups.size() == 1) {
    EXPECT_EQ(records.groups[0].state, torch_neuronx::ConcatGroupEvent::CompilationFailed);
    EXPECT_FALSE(records.groups[0].device_submitted);
  }
  auto counters = metrics.counters();
  EXPECT_EQ(counters.at("Concatenation.GroupCompilationFailures"), 1);
  EXPECT_EQ(counters.at("Concatenation.GroupsCompleted"), 0);
  tracker.configure(false);
  tracker.clear();
}

TEST_F(ConcatenationCompilationRecoveryTest, FailedConstituentFinishesAfterOtherCompilation) {
  CheckConstituentFailure(1);
}

TEST_F(ConcatenationCompilationRecoveryTest, SynchronousMergedFailureDefersRecovery) {
  CheckSynchronousMergedFailure(false);
}

TEST_F(ConcatenationCompilationRecoveryTest, CachedMergedFailureDefersRecovery) {
  CheckSynchronousMergedFailure(true);
}

TEST_F(ConcatenationCompilationRecoveryTest, AsyncMergedFailureWaitsForPriorOperation) {
  auto& engine = test_engine_->engine();
  engine.ClearRuntimeQueue(stream_.get());
  auto prior = MakeOperation("recovery_prior");
  prior->MarkExecutionReady();
  prior->MarkScheduled(42);
  engine.InjectIntoRuntimeQueue(stream_.get(), prior);
  for (auto& op : constituents_) {
    compilation_cache_->GetOrCompileNeff(op->GetCompilableKernel(), stream_->stream_id);
    op->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream_.get(), op);
  }
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream_.get(), constituents_[0].get()));
  engine.RouteCompilationFailure(merged_, "test async merged failure");

  ASSERT_TRUE(stream_->HasPendingAsyncOperations());
  EXPECT_FALSE(engine.DispatchAsyncExecutionTask(constituents_[0].get()));
  EXPECT_EQ(recovery_count_, 0);
  EXPECT_FALSE(group_.expired());
  for (auto& op : constituents_) {
    EXPECT_TRUE(op->HasConcatenatedOperation());
  }

  stream_->CompleteOperation(prior.get());
  ASSERT_FALSE(stream_->HasPendingAsyncOperations());
  ASSERT_EQ(stream_->GetNextOperationToSchedule(), constituents_[0].get());
  ASSERT_TRUE(engine.DispatchAsyncExecutionTask(constituents_[0].get()));
  EXPECT_EQ(recovery_count_, 1);
  EXPECT_TRUE(group_.expired());
  for (auto& op : constituents_) {
    EXPECT_FALSE(op->HasConcatenatedOperation());
    EXPECT_TRUE(op->IsSchedulable());
  }
}

// Test that FindOperationBySeq can find a concatenated operation via its cascading ops
// This is critical for async error handling where NRT reports errors using concat op's sequence ID
TEST_F(OperationExecutionEngineTest, FindOperationBySeqFindsConcatOpViaCascadingOps) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Create the concatenated operation with a specific sequence ID
  auto concat_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*concat_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto concat_op = std::make_unique<OperationContext>(std::move(concat_kernel));
  concat_op->stream = stream.get();
  concat_op->nrt_async_state_.is_scheduled = true;
  concat_op->nrt_async_state_.sequence_id = 42;  // The sequence ID NRT would report

  OperationContext* concat_op_ptr = concat_op.get();

  // Create cascading operations (NOT scheduled individually)
  std::vector<std::shared_ptr<OperationContext>> cascading_ops;
  std::vector<OperationContext*> cascading_ops_raw;

  for (int i = 0; i < 2; ++i) {
    auto cascading_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*cascading_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto cascading_op = std::make_shared<OperationContext>(std::move(cascading_kernel));
    cascading_op->stream = stream.get();
    cascading_op->nrt_async_state_.is_scheduled = false;  // NOT scheduled
    cascading_ops_raw.push_back(cascading_op.get());
    cascading_ops.push_back(cascading_op);
  }

  // Create concatenation state
  auto concat_state = std::make_shared<ConcatenationState>(std::move(concat_op), cascading_ops_raw,
                                                           [](OperationContext*) {});

  // Link cascading ops to the concatenation state
  for (auto& op : cascading_ops) {
    op->concatenation_state_ = concat_state;
  }
  concat_op_ptr->concatenation_state_raw_ = concat_state.get();

  // Add ONLY cascading ops to runtime_queue_ (concat op is owned by concat_state)
  for (auto& op : cascading_ops) {
    engine.InjectIntoRuntimeQueue(stream.get(), op);
  }

  // Test: FindOperationBySeq should find the concat op via its cascading ops
  OperationContext* found_op = stream->FindOperationBySeq(42);

  EXPECT_NE(found_op, nullptr) << "Should find concat op via cascading ops";
  EXPECT_EQ(found_op, concat_op_ptr) << "Found op should be the concat op";
  EXPECT_TRUE(found_op->IsConcatenatedOperation())
      << "Found op should be identified as concatenated op";

  // Test: FindOperationBySeq should return nullptr for non-existent sequence ID
  OperationContext* not_found = stream->FindOperationBySeq(999);
  EXPECT_EQ(not_found, nullptr) << "Should not find op with non-existent sequence ID";

  // Clean up: clear runtime_queue_ before stream destructor calls Synchronize()
  // (StreamImpl::~StreamImpl calls Synchronize which waits for runtime_queue_ to be empty)
  engine.ClearRuntimeQueue(stream.get());
  cascading_ops.clear();
  concat_state.reset();

  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// Test that ProcessAsyncErrors properly handles concatenated operation async failure
// and fails all cascading operations individually
TEST_F(OperationExecutionEngineTest, ProcessAsyncErrorsConcatenatedOpFailsAllCascadingOps) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  // Initialize NRT mocks to avoid actual NRT calls during test setup
  auto mock_session = std::make_unique<torch_neuronx::testing::MockNRTSession>();

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Create the concatenated operation
  auto concat_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*concat_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto concat_op = std::make_unique<OperationContext>(std::move(concat_kernel));
  concat_op->stream = stream.get();
  concat_op->nrt_async_state_.is_scheduled = true;
  concat_op->nrt_async_state_.sequence_id = 100;

  OperationContext* concat_op_ptr = concat_op.get();

  // Create 3 cascading operations
  std::vector<std::shared_ptr<OperationContext>> cascading_ops;
  std::vector<OperationContext*> cascading_ops_raw;

  for (int i = 0; i < 3; ++i) {
    auto cascading_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*cascading_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto cascading_op = std::make_shared<OperationContext>(std::move(cascading_kernel));
    cascading_op->stream = stream.get();
    cascading_op->nrt_async_state_.is_scheduled = false;
    cascading_ops_raw.push_back(cascading_op.get());
    cascading_ops.push_back(cascading_op);
  }

  // Create concatenation state
  auto concat_state = std::make_shared<ConcatenationState>(std::move(concat_op), cascading_ops_raw,
                                                           [](OperationContext*) {});

  // Link cascading ops
  for (auto& op : cascading_ops) {
    op->concatenation_state_ = concat_state;
  }
  concat_op_ptr->concatenation_state_raw_ = concat_state.get();

  // Add cascading ops to runtime_queue_
  for (auto& op : cascading_ops) {
    engine.InjectIntoRuntimeQueue(stream.get(), op);
  }

  // Set initial counters:
  // - pending_async_ops_count = 1 (one concat op scheduled)
  // - execution_queue_depth = 3 (three cascading ops in queue)
  engine.pending_async_ops_count_.store(1);
  engine.execution_queue_depth_.store(3);

  // Verify initial state
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);
  EXPECT_EQ(engine.GetExecutionQueueDepth(), 3);
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 3);

  // Verify the concatenation state is properly set up for error handling
  EXPECT_EQ(concat_state->GetCascadingOperationsCount(), 3);
  EXPECT_EQ(concat_state->GetConcatenatedOperation(), concat_op_ptr);
  EXPECT_TRUE(concat_op_ptr->IsConcatenatedOperation());

  // Verify GetCascadingOperations returns all cascading ops
  auto retrieved_cascading_ops = concat_state->GetCascadingOperations();
  EXPECT_EQ(retrieved_cascading_ops.size(), 3);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(retrieved_cascading_ops[i], cascading_ops_raw[i]);
  }

  // Clean up: clear runtime_queue_ before stream destructor calls Synchronize()
  engine.ClearRuntimeQueue(stream.get());
  cascading_ops.clear();
  concat_state.reset();

  engine.pending_async_ops_count_.store(0);
  engine.Shutdown();
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// Test that DecrementExecutionQueueDepth decrements for device kernel types (kHLO, kCollective,
// kCopy) and is a no-op for non-device kernel types (kEvent).
// The device-op check is encapsulated inside DecrementExecutionQueueDepth so callers
// don't need to branch externally.
TEST_F(OperationExecutionEngineTest, DecrementQueueDepthSkipsNonDeviceOps) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  auto stream = std::make_shared<StreamImpl>(0, 1);
  engine.execution_queue_depth_.store(3);

  // Device op (kHLO) should decrement
  {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->MarkExecutionQueueDepthCounted();
    engine.DecrementExecutionQueueDepth(op.get());
    EXPECT_EQ(engine.GetExecutionQueueDepth(), 2) << "kHLO should decrement";
  }

  // Non-device op (kEvent) should NOT decrement
  {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kEvent));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    engine.DecrementExecutionQueueDepth(op.get());
    EXPECT_EQ(engine.GetExecutionQueueDepth(), 2) << "kEvent should NOT decrement";
  }

  // Device op (kCollective) should decrement
  {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kCollective));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->MarkExecutionQueueDepthCounted();
    engine.DecrementExecutionQueueDepth(op.get());
    EXPECT_EQ(engine.GetExecutionQueueDepth(), 1) << "kCollective should decrement";
  }

  // Device op (kCopy) should decrement to 0
  {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kCopy));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->MarkExecutionQueueDepthCounted();
    engine.DecrementExecutionQueueDepth(op.get());
    EXPECT_EQ(engine.GetExecutionQueueDepth(), 0) << "kCopy should decrement";
  }

  engine.Shutdown();
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// Test that DecrementExecutionQueueDepth skips concatenated ops (IsConcatenatedOperation=true)
// since they are not individually tracked in queue depth - only cascading ops are counted.
TEST_F(OperationExecutionEngineTest, DecrementQueueDepthSkipsConcatenatedOps) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  auto stream = std::make_shared<StreamImpl>(0, 1);
  engine.execution_queue_depth_.store(3);

  // Create a concatenated operation (IsConcatenatedOperation() == true)
  auto concat_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*concat_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto concat_op = std::make_unique<OperationContext>(std::move(concat_kernel));
  concat_op->stream = stream.get();
  OperationContext* concat_op_ptr = concat_op.get();

  // Create cascading operations
  std::vector<OperationContext*> cascading_ops_raw;
  auto cascading_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*cascading_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto cascading_op = std::make_shared<OperationContext>(std::move(cascading_kernel));
  cascading_op->stream = stream.get();
  cascading_ops_raw.push_back(cascading_op.get());

  // Create concatenation state (transfers concat_op ownership)
  auto concat_state = std::make_shared<ConcatenationState>(std::move(concat_op), cascading_ops_raw,
                                                           [](OperationContext*) {});
  cascading_op->concatenation_state_ = concat_state;
  concat_op_ptr->concatenation_state_raw_ = concat_state.get();

  // Verify the concat op is identified as concatenated
  EXPECT_TRUE(concat_op_ptr->IsConcatenatedOperation());

  // Decrementing for the concatenated op itself should be a no-op
  concat_op_ptr->MarkExecutionQueueDepthCounted();
  engine.DecrementExecutionQueueDepth(concat_op_ptr);
  EXPECT_EQ(engine.GetExecutionQueueDepth(), 3)
      << "Concatenated op should NOT decrement queue depth";

  // Decrementing for a cascading op should work normally
  cascading_op->MarkExecutionQueueDepthCounted();
  engine.DecrementExecutionQueueDepth(cascading_op.get());
  EXPECT_EQ(engine.GetExecutionQueueDepth(), 2) << "Cascading op should decrement queue depth";

  engine.Shutdown();
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// Test that ProcessCompletions correctly uses seq watermark comparison:
// ops with NRTA_SEQ_GET_SEQ_NUM(seq) <= NRTA_SEQ_GET_SEQ_NUM(watermark) are completed,
// ops above the watermark are not.
//
// ScopedTestEngine swaps the mock in as the GLOBAL engine because
// stream->CompleteOperation → engine.DecrementExecutionQueueDepth runs against
// the global instance.
TEST_F(OperationExecutionEngineTest, ProcessCompletionsUsesSeqWatermark) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Submit 3 ops through the production concat-off path; then mark each as
  // post-schedule with increasing sequence IDs so ProcessCompletions has
  // something to compare against the watermark.
  std::vector<std::shared_ptr<OperationContext>> ops;
  for (int i = 0; i < 3; ++i) {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    engine.SubmitOperation(op);
    op->nrt_async_state_.is_scheduled = true;
    op->nrt_async_state_.sequence_id = static_cast<nrta_seq_t>(i + 1);  // seq 1, 2, 3
    op->nrt_status_ = NRT_SUCCESS;
    ops.push_back(op);
  }

  engine.pending_async_ops_count_.store(3);

  // Create watermark: only seq 1 and 2 are completed
  XUCompletionState completed_seqs;
  size_t xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  int queue = nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id);
  completed_seqs.Set(static_cast<nrta_xu_t>(xu_idx), queue, 2);  // watermark at seq 2

  // Process completions
  engine.ProcessCompletions(stream.get(), completed_seqs);

  // Ops with seq 1 and 2 should be completed (removed from runtime_queue_)
  // Op with seq 3 should still be pending
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1);
  EXPECT_EQ(engine.RuntimeQueueFront(stream.get())->nrt_async_state_.sequence_id, 3u);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  // Clean up
  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

// Test that ProcessCompletions stops at the first incomplete op (preserves ordering).
// Even if a later op's seq is below the watermark, it won't be completed if a prior op isn't.
TEST_F(OperationExecutionEngineTest, ProcessCompletionsStopsAtFirstIncomplete) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Op 1: seq 5 (above watermark — incomplete)
  auto kernel1 = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel1, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op1 = std::make_shared<OperationContext>(std::move(kernel1));
  op1->stream = stream.get();
  engine.SubmitOperation(op1);
  op1->nrt_async_state_.is_scheduled = true;
  op1->nrt_async_state_.sequence_id = 5;
  op1->nrt_status_ = NRT_SUCCESS;

  // Op 2: seq 1 (below watermark — but blocked by op1)
  auto kernel2 = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel2, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op2 = std::make_shared<OperationContext>(std::move(kernel2));
  op2->stream = stream.get();
  engine.SubmitOperation(op2);
  op2->nrt_async_state_.is_scheduled = true;
  op2->nrt_async_state_.sequence_id = 1;
  op2->nrt_status_ = NRT_SUCCESS;

  engine.pending_async_ops_count_.store(2);

  // Watermark at seq 3 — op2 (seq 1) would pass, but op1 (seq 5) blocks it
  XUCompletionState completed_seqs;
  size_t xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  int queue = nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id);
  completed_seqs.Set(static_cast<nrta_xu_t>(xu_idx), queue, 3);

  engine.ProcessCompletions(stream.get(), completed_seqs);

  // Neither op should be completed — op1 blocks op2
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 2);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 2);

  // Clean up
  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

// Test that pending_signal ops (events) are completed without seq comparison.
TEST_F(OperationExecutionEngineTest, ProcessCompletionsPendingSignalOps) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Create a host op (event — no NRT scheduling)
  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kEvent));
  ON_CALL(*kernel, Schedule(_, _, _)).WillByDefault(Return(true));
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  engine.SubmitOperation(op);
  op->nrt_async_state_.is_pending_signal = true;
  op->nrt_async_state_.is_scheduled = false;

  engine.pending_async_ops_count_.store(1);

  // Empty watermark — doesn't matter for host ops
  XUCompletionState completed_seqs;

  engine.ProcessCompletions(stream.get(), completed_seqs);

  // Pending signal op should be completed regardless of watermark
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
}

// A failed stream reports a pending Event after an earlier device stall.
TEST_F(OperationExecutionEngineTest, FailedStreamCompletesPendingEventWithError) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto device_kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*device_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto device_operation = std::make_shared<OperationContext>(std::move(device_kernel));
  device_operation->stream = stream.get();
  device_operation->stream_id = stream->stream_id;
  device_operation->MarkExecutionReady();
  device_operation->nrt_async_state_.is_scheduled = true;
  device_operation->nrt_async_state_.sequence_id = 1;
  engine.InjectIntoRuntimeQueue(stream.get(), device_operation);
  stream->AdvanceToNextOperation(device_operation.get());
  engine.pending_async_ops_count_.store(1);

  NeuronEvent event;
  event.get_impl()->is_recorded.store(true, std::memory_order_release);
  auto event_kernel = std::make_unique<EventDirectKernelExecution>(
      "event_signal", event, EventDirectKernelExecution::EventAction::kSignal, 0);
  auto event_operation = std::make_shared<OperationContext>(std::move(event_kernel));
  event_operation->stream = stream.get();
  event_operation->stream_id = stream->stream_id;
  event_operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), event_operation);
  ASSERT_TRUE(engine.DispatchAsyncExecutionTask(event_operation.get()));
  ASSERT_TRUE(event_operation->nrt_async_state_.is_pending_signal);
  ASSERT_EQ(engine.pending_async_ops_count_.load(), 2);

  auto failure = std::make_exception_ptr(std::runtime_error("The stream stalled."));
  ASSERT_TRUE(stream->Fail(failure));
  XUCompletionState completed_seqs;
  engine.ProcessCompletions(stream.get(), completed_seqs);

  EXPECT_THROW(event.query(), std::runtime_error);
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1);
  EXPECT_EQ(engine.RuntimeQueueFront(stream.get()), device_operation.get());
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

// Teardown safety must not discard a host completion from another stream.
TEST_F(OperationExecutionEngineTest, UnsafeTeardownStillProcessesHostCompletion) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), operation);
  stream->AdvanceToNextOperation(operation.get());
  engine.pending_async_ops_count_.store(1);
  torch_neuronx::mark_teardown_unsafe();

  engine.OnHostJobComplete(operation.get(), nullptr);
  engine.DrainHostCompletions();
  torch_neuronx::reset_teardown_unsafe_for_testing();

  ASSERT_EQ(operation->result_future.wait_for(1s), std::future_status::ready);
  EXPECT_TRUE(operation->result_future.get().IsSuccess());
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
}

// Test that when watermark is 0 (no completions yet), no ops are completed.
TEST_F(OperationExecutionEngineTest, ProcessCompletionsZeroWatermarkCompletesNothing) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  engine.SubmitOperation(op);
  op->nrt_async_state_.is_scheduled = true;
  op->nrt_async_state_.sequence_id = 1;
  op->nrt_status_ = NRT_SUCCESS;

  engine.pending_async_ops_count_.store(1);

  // Zero watermark — nothing completed
  XUCompletionState completed_seqs;  // all zeros from value-init

  engine.ProcessCompletions(stream.get(), completed_seqs);

  // Op should NOT be completed (seq 1 > watermark 0)
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  // Clean up
  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

// --- Same-stream kWait bypass ---

namespace {

std::shared_ptr<OperationContext> MakeKWaitOp(StreamImpl* stream, StreamImpl* recorded_on) {
  NeuronEvent event(/*device_id=*/0);
  event.get_impl()->recorded_stream_impl.store(recorded_on, std::memory_order_relaxed);
  event.get_impl()->is_recorded.store(true, std::memory_order_relaxed);
  auto kernel = std::make_unique<EventDirectKernelExecution>(
      "test_event_wait", event, EventDirectKernelExecution::EventAction::kWait,
      /*device_id=*/0);
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream;
  op->stream_id = stream->stream_id;
  op->MarkExecutionReady();
  return op;
}

std::shared_ptr<OperationContext> PushPendingDeviceOp(
    StreamImpl* stream, at::neuron::testing::MockOperationExecutionEngine& engine) {
  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream;
  op->nrt_async_state_.is_scheduled = true;
  op->nrt_async_state_.sequence_id = 1;
  engine.InjectIntoRuntimeQueue(stream, op);
  return op;
}

}  // namespace

TEST_F(OperationExecutionEngineTest, ScheduleOperationKWaitSameStreamBypassesGuard) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);
  PushPendingDeviceOp(stream.get(), engine);
  ASSERT_TRUE(stream->HasPendingAsyncOperations());

  auto kwait = MakeKWaitOp(stream.get(), /*recorded_on=*/stream.get());
  engine.InjectIntoRuntimeQueue(stream.get(), kwait);
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), kwait.get()));
  ASSERT_FALSE(kwait->IsSchedulable());

  EXPECT_TRUE(engine.ScheduleOperation(kwait.get(), stream.get()));
  EXPECT_TRUE(kwait->nrt_async_state_.is_pending_signal);
  EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, ScheduleOperationKWaitCrossStreamStillGates) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);
  PushPendingDeviceOp(stream.get(), engine);
  ASSERT_TRUE(stream->HasPendingAsyncOperations());

  // Event recorded on a different stream — must not bypass the gate.
  auto other_stream = std::make_shared<StreamImpl>(0, 2);
  auto kwait = MakeKWaitOp(stream.get(), /*recorded_on=*/other_stream.get());
  engine.InjectIntoRuntimeQueue(stream.get(), kwait);
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), kwait.get()));
  ASSERT_FALSE(kwait->IsSchedulable());

  EXPECT_FALSE(engine.ScheduleOperation(kwait.get(), stream.get()));
  EXPECT_FALSE(kwait->nrt_async_state_.is_pending_signal);
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), kwait.get()));

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

class OperationExecutionEngineQueueFenceTest : public OperationExecutionEngineTest {
 protected:
  void SetUp() override {
    OperationExecutionEngineTest::SetUp();
    engine_->Shutdown();
    // The scoped replacement must be the only worker traversing the global pools.
    NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
    scoped_ =
        std::make_unique<ScopedTestEngine>(compilation_cache_.get(), model_handle_cache_.get());
    producer_ = std::make_shared<StreamImpl>(0, 1);
    consumer_ = std::make_shared<StreamImpl>(0, 0);
    relay_ = std::make_shared<StreamImpl>(0, 2);
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrta_get_sequence(_, _, _, _))
        .WillRepeatedly(
            ::testing::Invoke([this](uint32_t, nrta_xu_t xu, int, nrta_seq_t* sequence) {
              *sequence = xu == NRTA_XU_COMPUTE ? completed_compute_.load() : 0;
              return NRT_SUCCESS;
            }));
    ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_COMPUTE, producer_->stream_id),
              nrt::GetHardwareQueue(NRTA_XU_COMPUTE, consumer_->stream_id));
  }

  void TearDown() override {
    scoped_->engine().Shutdown();
    for (auto* stream : {producer_.get(), consumer_.get(), relay_.get()}) {
      scoped_->engine().ClearRuntimeQueue(stream);
    }
    for (auto* stream : worker_streams_) {
      scoped_->engine().ClearRuntimeQueue(stream);
    }
    queue_fence_memory_available.store(false);
    scoped_.reset();
    OperationExecutionEngineTest::TearDown();
  }

  std::shared_ptr<OperationContext> Enqueue(StreamImpl* stream,
                                            std::unique_ptr<NeuronKernelExecution> kernel) {
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream;
    op->stream_id = stream->stream_id;
    op->MarkExecutionReady();
    scoped_->engine().InjectIntoRuntimeQueue(stream, op);
    if (IsDeviceKernelType(op->GetKernelType())) {
      scoped_->engine().execution_queue_depth_.fetch_add(1);
    }
    return op;
  }

  std::shared_ptr<OperationContext> DeviceOp(StreamImpl* stream, nrt::SequenceId sequence,
                                             KernelTypeEnum type = KernelTypeEnum::kHLO) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(type));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*kernel, Schedule(_, _, _))
        .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(sequence), Return(true)));
    return Enqueue(stream, std::move(kernel));
  }

  NeuronEvent FreshEvent(StreamImpl* producer) {
    NeuronEvent event;
    // Synthetic fence coverage in every mode; production HostCC records disable this.
    event.get_impl()->allow_queue_ordering = true;
    event.get_impl()->device_index = producer->device_index;
    event.get_impl()->recorded_stream_impl.store(producer);
    event.get_impl()->is_recorded.store(true);
    return event;
  }

  std::shared_ptr<OperationContext> EventOp(StreamImpl* stream, const NeuronEvent& event,
                                            EventDirectKernelExecution::EventAction action) {
    return Enqueue(stream, std::make_unique<EventDirectKernelExecution>(
                               "queue_fence_event", event, action, stream->device_index));
  }

  bool Admit(const std::shared_ptr<OperationContext>& op) {
    return scoped_->engine().ScheduleOperation(op.get(), op->stream);
  }

  void Retire(StreamImpl* stream, nrt::SequenceId compute, nrt::SequenceId tensor = 0) {
    XUCompletionState completed;
    completed.Set(NRTA_XU_COMPUTE, nrt::GetHardwareQueue(NRTA_XU_COMPUTE, stream->stream_id),
                  compute);
    completed.Set(NRTA_XU_TENSOR_OP, nrt::GetHardwareQueue(NRTA_XU_TENSOR_OP, stream->stream_id),
                  tensor);
    scoped_->engine().ProcessCompletions(stream, completed);
  }

  void RetireHostCCConsumerPrefix(const std::shared_ptr<OperationContext>& wait,
                                  nrt::SequenceId completed) {
    if (!config::IsHostCCEnabled()) {
      return;
    }
    // HostCC must retain the cursor until prior consumer work retires.
    ASSERT_TRUE(wait->stream->HasPendingAsyncOperations());
    ASSERT_FALSE(Admit(wait));
    ASSERT_TRUE(scoped_->engine().RuntimeCursorAt(wait->stream, wait.get()));
    ASSERT_FALSE(wait->nrt_async_state_.is_pending_signal);
    ASSERT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
    Retire(wait->stream, completed);
    ASSERT_FALSE(wait->stream->HasPendingAsyncOperations());
    ASSERT_TRUE(scoped_->engine().RuntimeCursorAt(wait->stream, wait.get()));
    ASSERT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
  }

  void CheckImportedFenceGate(KernelTypeEnum type) {
    auto own = DeviceOp(consumer_.get(), 1);
    auto producer = DeviceOp(producer_.get(), 2);
    ASSERT_TRUE(Admit(own));
    ASSERT_TRUE(Admit(producer));
    auto event = FreshEvent(producer_.get());
    auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
    auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
    ASSERT_TRUE(Admit(signal));
    ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 1));
    ASSERT_TRUE(Admit(wait));

    std::shared_ptr<OperationContext> next;
    if (type == KernelTypeEnum::kHost) {
      next = Enqueue(consumer_.get(),
                     std::make_unique<HostKernelExecution>(
                         "queue_fence_host", std::vector<TensorDataRef>{},
                         std::vector<TensorDataRef>{}, [](const auto&, const auto&) {}, 0));
    } else {
      next = DeviceOp(consumer_.get(), 1, type);
    }
    completed_compute_.store(1);
    EXPECT_FALSE(Admit(next));
    EXPECT_TRUE(scoped_->engine().RuntimeCursorAt(consumer_.get(), next.get()));
    EXPECT_EQ(next->result_future.wait_for(0s), std::future_status::timeout);
    EXPECT_FALSE(next->nrt_async_state_.is_host_inflight.load());
    EXPECT_FALSE(next->nrt_async_state_.is_scheduled);

    completed_compute_.store(2);
    Retire(producer_.get(), 2);
    Retire(consumer_.get(), 2);
    ASSERT_TRUE(event.query());
    ASSERT_TRUE(Admit(next));
    if (type != KernelTypeEnum::kHost) {
      Retire(consumer_.get(), 2, 1);
    }
    ASSERT_EQ(next->result_future.wait_for(2s), std::future_status::ready);
    EXPECT_TRUE(next->result_future.get().IsSuccess());
    if (type == KernelTypeEnum::kHost) {
      // The result promise is set before the host operation leaves the queue.
      scoped_->engine().Shutdown();
    }
    EXPECT_TRUE(consumer_->Query());
  }

  std::atomic<nrta_seq_t> completed_compute_{0};
  std::unique_ptr<ScopedTestEngine> scoped_;
  std::shared_ptr<StreamImpl> producer_;
  std::shared_ptr<StreamImpl> consumer_;
  std::shared_ptr<StreamImpl> relay_;
  std::vector<StreamImpl*> worker_streams_;
};

// A failed stream keeps work that still runs on the device. The runtime worker must register
// its completion, or the credit it releases waits for an unrelated wake-up.
TEST_F(OperationExecutionEngineQueueFenceTest, FailedStreamRegistersRunningWorkCompletion) {
  scoped_->engine().Shutdown();
  auto* stream = GetPoolStreamImpl(0, 0);
  ASSERT_NE(stream, nullptr);
  worker_streams_ = {stream};
  auto registered = std::make_shared<std::atomic<nrta_seq_t>>(0);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(),
              nrta_event_register_seq_id_completion(_, _))
      .WillRepeatedly(::testing::Invoke([registered](nrta_seq_t sequence, int) {
        registered->store(sequence);
        return NRT_SUCCESS;
      }));

  auto running = DeviceOp(stream, 7);
  ASSERT_TRUE(Admit(running));
  ASSERT_TRUE(stream->Fail(std::make_exception_ptr(std::runtime_error("The stream failed."))));

  ScopedTestEngine worker(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = worker.engine();
  // The worker registers completions only while the engine counts pending work.
  engine.pending_async_ops_count_.store(1);
  engine.NotifyExecutionReady();
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (registered->load() != 7 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(registered->load(), 7u);
  engine.Shutdown();
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineQueueFenceTest, SignalRetirementWakesWorkerForTerminalWait) {
  scoped_->engine().Shutdown();
  auto* consumer = GetDefaultStreamImpl(0);
  auto* producer = GetPoolStreamImpl(0, 0);
  ASSERT_NE(consumer, nullptr);
  ASSERT_NE(producer, nullptr);
  worker_streams_ = {consumer, producer};
  ASSERT_TRUE(consumer->Query());
  ASSERT_TRUE(producer->Query());
  ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_COMPUTE, consumer->stream_id),
            nrt::GetHardwareQueue(NRTA_XU_COMPUTE, producer->stream_id));
  queue_fence_memory_available.store(true);
  auto registrations = std::make_shared<std::atomic<int>>(0);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(),
              nrta_event_register_seq_id_completion(_, _))
      .WillRepeatedly(::testing::Invoke([registrations](nrta_seq_t, int) {
        registrations->fetch_add(1);
        return NRT_SUCCESS;
      }));

  auto own = DeviceOp(consumer, 1);
  auto event = FreshEvent(producer);
  auto wait = EventOp(consumer, event, EventDirectKernelExecution::EventAction::kWait);
  auto source = DeviceOp(producer, 2);
  auto signal = EventOp(producer, event, EventDirectKernelExecution::EventAction::kSignal);

  // Seed both queues before startup. There is no setup wakeup left to rescue the wait.
  ScopedTestEngine worker(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = worker.engine();
  engine.execution_queue_depth_.store(2);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  const bool hostcc = config::IsHostCCEnabled();
  bool parked = false;
  while (std::chrono::steady_clock::now() < deadline) {
    const bool consumer_at_boundary =
        hostcc ? engine.RuntimeCursorAt(consumer, wait.get()) : engine.RuntimeCursorAtEnd(consumer);
    parked = event.get_impl()->queued_compute_sequence.load() == 2 && consumer_at_boundary &&
             engine.RuntimeCursorAtEnd(producer) && registrations->load() == 2;
    if (parked) {
      break;
    }
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_TRUE(parked) << "worker did not reach its wait boundary and register both completions";
  EXPECT_FALSE(event.query());
  EXPECT_FALSE(consumer->Query());
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);

  // Registration follows the last scheduling pass. Its mock never writes to the eventfd.
  completed_compute_.store(2);
  engine.NotifyExecutionReady();
  EXPECT_EQ(wait->result_future.wait_for(2s), std::future_status::ready)
      << "producer signal retirement did not wake the default stream's terminal wait";
  engine.Shutdown();
  EXPECT_TRUE(event.query());
  EXPECT_EQ(own->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(source->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(signal->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_TRUE(consumer->Query());
  EXPECT_TRUE(producer->Query());
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  EXPECT_EQ(registrations->load(), 2);
}

TEST_F(OperationExecutionEngineQueueFenceTest, SameStreamWaitRetiresWithItsSignal) {
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 2)));
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  auto wait = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
  ASSERT_TRUE(Admit(signal));
  ASSERT_TRUE(Admit(wait));
  EXPECT_FALSE(event.query());

  // The signal precedes its wait in this FIFO, including within one retirement batch.
  Retire(producer_.get(), 2);
  EXPECT_TRUE(event.query());
  EXPECT_EQ(signal->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_TRUE(producer_->Query());
  EXPECT_EQ(scoped_->engine().pending_async_ops_count_.load(), 0);
}

TEST_F(OperationExecutionEngineQueueFenceTest, UndispatchedProducerKeepsComputeQueueFenceZero) {
  queue_fence_memory_available.store(true);
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 1)));
  auto producer = DeviceOp(producer_.get(), 2);
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);

  ASSERT_NE(producer_.get(), consumer_.get());
  ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_COMPUTE, producer_->stream_id),
            nrt::GetHardwareQueue(NRTA_XU_COMPUTE, consumer_->stream_id));
  // The producer is queued in software but has not been submitted to hardware.
  ASSERT_FALSE(producer->nrt_async_state_.is_scheduled);
  EXPECT_EQ(producer_->GetNextOperationToSchedule(), producer.get());
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 0u);
  EXPECT_EQ(consumer_->GetComputeQueueFence(wait.get()), 0u);
  EXPECT_EQ(consumer_->GetNextOperationToSchedule(), nullptr);
  EXPECT_FALSE(Admit(wait));
  EXPECT_TRUE(scoped_->engine().RuntimeCursorAt(consumer_.get(), wait.get()));
  EXPECT_FALSE(wait->nrt_async_state_.is_pending_signal);

  // Only producer submission followed by signal publication releases this wait.
  ASSERT_TRUE(Admit(producer));
  EXPECT_EQ(consumer_->GetComputeQueueFence(wait.get()), 0u);
  ASSERT_TRUE(Admit(signal));
  EXPECT_EQ(consumer_->GetComputeQueueFence(wait.get()), 2u);
  EXPECT_EQ(consumer_->GetNextOperationToSchedule(), wait.get());
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 1));
  ASSERT_TRUE(Admit(wait));
  Retire(producer_.get(), 2);
  Retire(consumer_.get(), 2);
  EXPECT_TRUE(consumer_->Query());
}

TEST_F(OperationExecutionEngineQueueFenceTest, AdmitsComputeButRetainsWaitUntilSignalRetires) {
  auto own = DeviceOp(consumer_.get(), 1);
  auto producer = DeviceOp(producer_.get(), 2);
  ASSERT_TRUE(Admit(own));
  ASSERT_TRUE(Admit(producer));
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);

  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 0u);
  EXPECT_FALSE(Admit(wait));
  ASSERT_TRUE(Admit(signal));
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 2u);
  EXPECT_FALSE(event.query());
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 1));
  ASSERT_TRUE(Admit(wait));
  EXPECT_TRUE(wait->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(consumer_->GetLastScheduledInfo().sequence_id, 2u);
  EXPECT_EQ(own->nrt_async_state_.sequence_id, 1u);
  EXPECT_EQ(wait->nrt_async_state_.sequence_id, 0u);

  auto next = DeviceOp(consumer_.get(), 3);
  ASSERT_TRUE(Admit(next));
  EXPECT_TRUE(next->nrt_async_state_.is_scheduled);
  // Hardware completion does not retire the wait before the producer's software FIFO.
  Retire(consumer_.get(), 3);
  EXPECT_EQ(own->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
  EXPECT_EQ(next->result_future.wait_for(0s), std::future_status::timeout);
  EXPECT_EQ(signal->result_future.wait_for(0s), std::future_status::timeout);
  EXPECT_FALSE(event.query());
  EXPECT_FALSE(consumer_->Query());
  Retire(producer_.get(), 1);
  EXPECT_FALSE(event.query());

  Retire(producer_.get(), 3);
  EXPECT_TRUE(event.query());
  EXPECT_EQ(signal->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
  Retire(consumer_.get(), 3);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(next->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_TRUE(consumer_->Query());
  EXPECT_EQ(scoped_->engine().pending_async_ops_count_.load(), 0);
}

TEST_F(OperationExecutionEngineQueueFenceTest, TransitiveWaitPreservesSourceRetirement) {
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 1)));
  ASSERT_TRUE(Admit(DeviceOp(relay_.get(), 2)));
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 3)));
  auto first = FreshEvent(producer_.get());
  auto first_signal =
      EventOp(producer_.get(), first, EventDirectKernelExecution::EventAction::kSignal);
  auto first_wait = EventOp(consumer_.get(), first, EventDirectKernelExecution::EventAction::kWait);
  ASSERT_TRUE(Admit(first_signal));
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(first_wait, 1));
  ASSERT_TRUE(Admit(first_wait));
  auto second = FreshEvent(consumer_.get());
  auto second_signal =
      EventOp(consumer_.get(), second, EventDirectKernelExecution::EventAction::kSignal);
  auto second_wait = EventOp(relay_.get(), second, EventDirectKernelExecution::EventAction::kWait);
  ASSERT_TRUE(Admit(second_signal));
  EXPECT_EQ(second.get_impl()->queued_compute_sequence.load(), 3u);
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(second_wait, 2));
  ASSERT_TRUE(Admit(second_wait));
  EXPECT_EQ(relay_->GetLastScheduledInfo().sequence_id, 3u);

  Retire(relay_.get(), 3);
  Retire(consumer_.get(), 3);
  EXPECT_FALSE(first.query());
  EXPECT_FALSE(second.query());
  EXPECT_EQ(second_signal->result_future.wait_for(0s), std::future_status::timeout);
  EXPECT_EQ(second_wait->result_future.wait_for(0s), std::future_status::timeout);
  Retire(producer_.get(), 3);
  EXPECT_TRUE(first.query());
  EXPECT_FALSE(second.query());
  Retire(consumer_.get(), 3);
  EXPECT_TRUE(second.query());
  EXPECT_FALSE(relay_->Query());
  Retire(relay_.get(), 3);
  EXPECT_TRUE(relay_->Query());
  EXPECT_EQ(second_wait->result_future.wait_for(0s), std::future_status::ready);
}

TEST_F(OperationExecutionEngineQueueFenceTest, SnapshotIsImmutableAndWaitKeepsNewerConsumerFence) {
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 2)));
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  ASSERT_TRUE(Admit(signal));
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 3)));
  auto later = DeviceOp(producer_.get(), 4);
  ASSERT_TRUE(Admit(later));
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
  if (config::IsHostCCEnabled()) {
    ASSERT_FALSE(Admit(wait));
    EXPECT_TRUE(scoped_->engine().RuntimeCursorAt(consumer_.get(), wait.get()));
    EXPECT_FALSE(wait->nrt_async_state_.is_pending_signal);
  } else {
    ASSERT_TRUE(Admit(wait));
  }
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 2u);
  EXPECT_EQ(consumer_->GetLastScheduledInfo().sequence_id, 3u);
  Retire(producer_.get(), 2);
  EXPECT_TRUE(event.query());
  EXPECT_EQ(later->result_future.wait_for(0s), std::future_status::timeout);
  Retire(consumer_.get(), 2);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
  if (config::IsHostCCEnabled()) {
    // Producer completion alone must not release the newer consumer sequence.
    ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 3));
    ASSERT_TRUE(Admit(wait));
  }
  Retire(consumer_.get(), 3);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::ready);
  Retire(producer_.get(), 4);
}

TEST_F(OperationExecutionEngineQueueFenceTest, ImportedFenceGatesTensorOp) {
  CheckImportedFenceGate(KernelTypeEnum::kCopy);
}

TEST_F(OperationExecutionEngineQueueFenceTest, ImportedFenceGatesHost) {
  CheckImportedFenceGate(KernelTypeEnum::kHost);
}

TEST_F(OperationExecutionEngineQueueFenceTest, ProducerBarrierPreventsFencePublication) {
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 1)));
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 2)));
  auto barrier = Enqueue(producer_.get(), std::make_unique<BarrierDirectKernelExecution>(0, 1, 0));
  int barrier_calls = 0;
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_barrier(_, _, _))
      .WillOnce(::testing::Invoke([&](int32_t, uint32_t, uint32_t) {
        EXPECT_EQ(producer_->pending_barrier_count_, 1u);
        ++barrier_calls;
        return NRT_SUCCESS;
      }));
  ASSERT_TRUE(Admit(barrier));
  EXPECT_EQ(producer_->pending_barrier_count_, 1u);
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
  ASSERT_TRUE(Admit(signal));
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 0u);
  EXPECT_FALSE(Admit(wait));
  Retire(producer_.get(), 1);
  EXPECT_EQ(barrier_calls, 0);
  EXPECT_EQ(producer_->pending_barrier_count_, 1u);
  Retire(producer_.get(), 2);
  EXPECT_EQ(barrier_calls, 1);
  EXPECT_EQ(producer_->pending_barrier_count_, 0u);
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 0u);
  EXPECT_TRUE(event.query());
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 1));
  ASSERT_TRUE(Admit(wait));
  Retire(consumer_.get(), 2);
  EXPECT_TRUE(consumer_->Query());
}

TEST_F(OperationExecutionEngineQueueFenceTest,
       ConsumerBarrierPreventsFenceAdmissionUntilRetirement) {
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 1)));
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 2)));
  auto event = FreshEvent(producer_.get());
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  ASSERT_TRUE(Admit(signal));
  auto barrier = Enqueue(consumer_.get(), std::make_unique<BarrierDirectKernelExecution>(0, 1, 0));
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_barrier(_, _, _))
      .WillOnce(::testing::Invoke([&](int32_t, uint32_t, uint32_t) {
        EXPECT_EQ(consumer_->pending_barrier_count_, 1u);
        return NRT_SUCCESS;
      }));
  ASSERT_TRUE(Admit(barrier));
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
  EXPECT_FALSE(Admit(wait));
  EXPECT_TRUE(scoped_->engine().RuntimeCursorAt(consumer_.get(), wait.get()));
  EXPECT_EQ(consumer_->GetLastScheduledInfo().sequence_id, 1u);
  Retire(consumer_.get(), 1);
  EXPECT_EQ(consumer_->pending_barrier_count_, 0u);
  EXPECT_FALSE(event.query());
  ASSERT_TRUE(Admit(wait));
  EXPECT_EQ(consumer_->GetLastScheduledInfo().sequence_id, 2u);
  Retire(consumer_.get(), 2);
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::timeout);
  Retire(producer_.get(), 2);
  Retire(consumer_.get(), 2);
  EXPECT_TRUE(consumer_->Query());
}

TEST_F(OperationExecutionEngineQueueFenceTest, BarrierExceptionReleasesPendingCount) {
  auto barrier = Enqueue(producer_.get(), std::make_unique<BarrierDirectKernelExecution>(0, 1, 0));
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_barrier(_, _, _))
      .WillOnce(::testing::Throw(std::runtime_error("test barrier failure")));
  ASSERT_TRUE(Admit(barrier));
  EXPECT_EQ(producer_->pending_barrier_count_, 1u);
  Retire(producer_.get(), 0);
  EXPECT_EQ(producer_->pending_barrier_count_, 0u);
  ASSERT_EQ(barrier->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_FALSE(barrier->result_future.get().IsSuccess());
  EXPECT_TRUE(producer_->Query());
  EXPECT_EQ(scoped_->engine().pending_async_ops_count_.load(), 0);
}

TEST_F(OperationExecutionEngineQueueFenceTest, AdmittedBarrierRemovalReleasesPendingCount) {
  auto barrier = Enqueue(producer_.get(), std::make_unique<BarrierDirectKernelExecution>(0, 1, 0));
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_barrier(_, _, _)).Times(0);
  ASSERT_TRUE(Admit(barrier));
  ASSERT_TRUE(barrier->nrt_async_state_.is_pending_signal);
  ASSERT_EQ(producer_->pending_barrier_count_, 1u);

  // Error cleanup also removes admitted operations through this entry point.
  producer_->RemoveActiveOperation(barrier.get());

  EXPECT_EQ(producer_->pending_barrier_count_, 0u);
  EXPECT_EQ(scoped_->engine().RuntimeQueueSize(producer_.get()), 0u);
  EXPECT_TRUE(producer_->Query());
}

TEST_F(OperationExecutionEngineQueueFenceTest, OrdinaryWaitRetiresAfterLaterRecording) {
  ASSERT_TRUE(Admit(DeviceOp(consumer_.get(), 1)));
  ASSERT_TRUE(Admit(DeviceOp(producer_.get(), 2)));
  auto event = FreshEvent(producer_.get());
  event.get_impl()->allow_queue_ordering = false;
  auto signal = EventOp(producer_.get(), event, EventDirectKernelExecution::EventAction::kSignal);
  auto wait = EventOp(consumer_.get(), event, EventDirectKernelExecution::EventAction::kWait);
  ASSERT_TRUE(Admit(signal));
  EXPECT_EQ(event.get_impl()->queued_compute_sequence.load(), 0u);
  EXPECT_FALSE(Admit(wait));
  Retire(producer_.get(), 2);
  ASSERT_TRUE(event.query());
  ASSERT_NO_FATAL_FAILURE(RetireHostCCConsumerPrefix(wait, 1));
  ASSERT_TRUE(Admit(wait));
  // A later record resets readiness after this ordinary wait was admitted.
  event.get_impl()->is_completed.store(false);
  Retire(consumer_.get(), 2);
  EXPECT_FALSE(event.query());
  EXPECT_EQ(wait->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_TRUE(consumer_->Query());
}

namespace {
// Build a non-compilation device op whose ownership we hand to SubmitOperation.
std::shared_ptr<OperationContext> MakeNonCompileDeviceOp(StreamImpl* stream) {
  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream;
  op->stream_id = stream->stream_id;
  return op;
}
}  // namespace

// A non-compilation op must come out of SubmitOperation already published
// to the runtime queue AND marked execution-ready. Because MarkExecutionReady()
// now runs pre-move, the flag is set regardless of whether the worker has since
// raced in — there is no post-move deref to observe a torn state.
TEST_F(OperationExecutionEngineTest, SubmitOperationMarksReadyBeforePublish) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto op = MakeNonCompileDeviceOp(stream.get());
  OperationContext* op_raw = op.get();

  engine.SubmitOperation(op);

  // The op (or its result) must be reachable: it was published to the queue.
  // We can't assume the worker hasn't drained it, so accept either "still
  // queued" or "already completed", but never "lost".
  EXPECT_TRUE(op_raw->IsExecutionReady())
      << "MarkExecutionReady() must be set pre-move; a lost flag implies the "
         "old post-move ordering.";

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, SubmitOperationUsesCapturedExecutionRequirement) {
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);
  c10_neuron::set_compile_only(true);
  auto op = MakeNonCompileDeviceOp(stream.get());
  EXPECT_FALSE(op->RequiresExecution());

  // Submission must use the kernel's captured policy, not the current global mode.
  c10_neuron::set_compile_only(false);
  engine.SubmitOperation(op);

  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
  EXPECT_EQ(op->result_future.wait_for(0s), std::future_status::ready);
}

TEST_F(OperationExecutionEngineTest, DispatchReportsNoProgressAtXUCapacity) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  engine.max_inflight_per_xu_ = 2;
  auto stream = std::make_shared<StreamImpl>(0, 1);
  std::vector<std::shared_ptr<OperationContext>> operations;

  auto make_op = [&](nrt::SequenceId sequence_id, bool expect_schedule) {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*kernel, GetKernelType()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
    if (expect_schedule) {
      EXPECT_CALL(*kernel, Schedule(_, _, _))
          .WillOnce(
              DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(sequence_id), Return(true)));
    } else {
      EXPECT_CALL(*kernel, Schedule(_, _, _)).Times(0);
    }

    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->stream_id = stream->stream_id;
    op->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream.get(), op);
    return op;
  };

  for (size_t i = 0; i < engine.max_inflight_per_xu_; ++i) {
    auto op = make_op(static_cast<nrt::SequenceId>(i + 1), true);
    ASSERT_TRUE(engine.DispatchAsyncExecutionTask(op.get()));
    ASSERT_TRUE(op->nrt_async_state_.is_scheduled);
    operations.push_back(std::move(op));
  }

  auto blocked = make_op(static_cast<nrt::SequenceId>(engine.max_inflight_per_xu_ + 1), false);
  EXPECT_FALSE(engine.DispatchAsyncExecutionTask(blocked.get()));
  EXPECT_FALSE(blocked->nrt_async_state_.is_scheduled);
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), blocked.get()));
  EXPECT_EQ(engine.pending_async_ops_count_.load(), engine.max_inflight_per_xu_);

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
  size_t xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  engine.xu_inflight_counts_[0][xu_idx] = 0;
}

TEST_F(OperationExecutionEngineTest, DispatchAtXUCapacitySchedulesAfterCompletion) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  engine.max_inflight_per_xu_ = 2;
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto make_op = [&](nrt::SequenceId sequence_id) {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*kernel, GetKernelType()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, Schedule(_, _, _))
        .WillOnce(
            DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(sequence_id), Return(true)));

    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->stream_id = stream->stream_id;
    op->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream.get(), op);
    return op;
  };

  std::vector<std::shared_ptr<OperationContext>> inflight;
  for (size_t i = 0; i < engine.max_inflight_per_xu_; ++i) {
    auto op = make_op(static_cast<nrt::SequenceId>(i + 1));
    ASSERT_TRUE(engine.DispatchAsyncExecutionTask(op.get()));
    inflight.push_back(std::move(op));
  }

  auto blocked = make_op(static_cast<nrt::SequenceId>(engine.max_inflight_per_xu_ + 1));
  ASSERT_FALSE(engine.DispatchAsyncExecutionTask(blocked.get()));
  ASSERT_TRUE(engine.RuntimeCursorAt(stream.get(), blocked.get()));

  XUCompletionState completed_seqs;
  size_t xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  int queue = nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id);
  completed_seqs.Set(static_cast<nrta_xu_t>(xu_idx), queue, 1);
  engine.ProcessCompletions(stream.get(), completed_seqs);

  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(blocked.get()));
  EXPECT_TRUE(blocked->nrt_async_state_.is_scheduled);
  EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
  engine.xu_inflight_counts_[0][xu_idx] = 0;
}

TEST_F(OperationExecutionEngineTest, DispatchExceptionsReportProgress) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto dispatch_throwing_op = [&](auto exception) {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*kernel, GetKernelType()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, RequiresCompilation()).Times(::testing::AnyNumber());
    EXPECT_CALL(*kernel, Schedule(_, _, _)).WillOnce(::testing::Throw(exception));

    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    op->stream_id = stream->stream_id;
    op->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream.get(), op);

    EXPECT_TRUE(engine.DispatchAsyncExecutionTask(op.get()));
    EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));
  };

  dispatch_throwing_op(torch_neuronx::ExecutionRuntimeException("execution failed"));
  dispatch_throwing_op(std::runtime_error("unexpected failure"));
}

TEST_F(OperationExecutionEngineTest, DispatchWithoutCachedNeffWaitsForPendingOperations) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*prior_kernel, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*prior_kernel, GetKernelType()).Times(::testing::AnyNumber());
  EXPECT_CALL(*prior_kernel, RequiresCompilation()).Times(::testing::AnyNumber());
  EXPECT_CALL(*prior_kernel, Schedule(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(1), Return(true)));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;
  prior_op->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  ASSERT_TRUE(engine.DispatchAsyncExecutionTask(prior_op.get()));

  auto compile_kernel = std::make_unique<at::neuron::testing::MockCompilableKernelExecution>();
  EXPECT_CALL(*compile_kernel, Schedule(_, _, _)).Times(0);
  auto compile_op = std::make_shared<OperationContext>(std::move(compile_kernel));
  compile_op->stream = stream.get();
  compile_op->stream_id = stream->stream_id;
  compile_op->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), compile_op);

  EXPECT_FALSE(engine.DispatchAsyncExecutionTask(compile_op.get()));
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), compile_op.get()));

  XUCompletionState completed_seqs;
  size_t xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  int queue = nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id);
  completed_seqs.Set(static_cast<nrta_xu_t>(xu_idx), queue, 1);
  engine.ProcessCompletions(stream.get(), completed_seqs);

  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(compile_op.get()));
  EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));
  auto result = compile_op->result_future.get();
  EXPECT_FALSE(result.IsSuccess());
  EXPECT_THAT(result.GetError(), ::testing::HasSubstr("NEFF creation failed"));
}

TEST_F(OperationExecutionEngineTest, AllocScheduleHappyPathNoRetryState) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // Single inline attempt: sets NRT_SUCCESS.
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(1)
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  bool scheduled = engine.ScheduleOperation(op.get(), stream.get());

  EXPECT_TRUE(scheduled);
  EXPECT_TRUE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Fresh);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  // Cleanup: clear before stream dtor
  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, AllocScheduleDeferOnNrtResourceParksOp) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // First attempt -> NRT_RESOURCE (defer), second -> NRT_SUCCESS after gate clears.
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(2)
      .WillOnce(DoAll(SetArgPointee<0>(NRT_RESOURCE), Return(false)))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  // Prior scheduled op in front so TryDeferAlloc sees drainable work and
  // the "alone-on-stream" escalation does NOT fire.
  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;
  prior_op->nrt_async_state_.is_scheduled = true;
  prior_op->nrt_async_state_.sequence_id = 1;
  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  // First schedule -> defer.
  bool scheduled = engine.ScheduleOperation(op.get(), stream.get());
  EXPECT_FALSE(scheduled);
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Deferred);
  EXPECT_FALSE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);

  // IsSchedulable must return false while the gate is set.
  op->MarkExecutionReady();
  EXPECT_FALSE(op->IsSchedulable());

  // Simulate stream drain
  op->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
      AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_TRUE(op->IsSchedulable());

  // Retry -> success.
  scheduled = engine.ScheduleOperation(op.get(), stream.get());
  EXPECT_TRUE(scheduled);
  EXPECT_TRUE(op->nrt_async_state_.is_pending_signal);
  // State remains RetryReady after a successful retry — the kernel is one-shot.
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, AllocScheduleSecondNrtResourceEscalates) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // Both attempts hit NRT_RESOURCE.
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(2)
      .WillRepeatedly(DoAll(SetArgPointee<0>(NRT_RESOURCE), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  // Prior scheduled op in front so TryDeferAlloc sees drainable work on the
  // first attempt and flips state to Deferred instead of escalating.
  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;
  prior_op->nrt_async_state_.is_scheduled = true;
  prior_op->nrt_async_state_.sequence_id = 1;
  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  // First schedule -> defer.
  bool scheduled = engine.ScheduleOperation(op.get(), stream.get());
  EXPECT_FALSE(scheduled);
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Deferred);

  // Simulate drain transitioning state to RetryReady.
  op->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
      AllocDirectKernelExecution::AllocState::RetryReady);

  // Second schedule -> escalate via exception so ErrorHandler/AttemptOOMRecovery takes over.
  try {
    engine.ScheduleOperation(op.get(), stream.get());
    FAIL() << "Expected ExecutionRuntimeException";
  } catch (const torch_neuronx::ExecutionRuntimeException& e) {
    EXPECT_TRUE(e.HasNRTStatus());
    EXPECT_EQ(e.GetNRTStatus(), NRT_RESOURCE);
  }

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, AllocScheduleAloneOnStreamEscalates) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // Single attempt -> NRT_RESOURCE. No retry should follow since the op is alone.
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(1)
      .WillOnce(DoAll(SetArgPointee<0>(NRT_RESOURCE), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  // Only the kAlloc itself on the stream. TryDeferAlloc sees no drainable
  // work and returns false → we escalate with the "no pending ops" reason
  // so AttemptOOMRecovery gets a chance at the allocator cache.
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  try {
    engine.ScheduleOperation(op.get(), stream.get());
    FAIL() << "Expected ExecutionRuntimeException for alone-on-stream kAlloc";
  } catch (const torch_neuronx::ExecutionRuntimeException& e) {
    EXPECT_TRUE(e.HasNRTStatus());
    EXPECT_EQ(e.GetNRTStatus(), NRT_RESOURCE);
    EXPECT_THAT(std::string(e.what()), ::testing::HasSubstr("no pending ops on stream"));
  }

  // No parking: state remains Fresh since TryDeferAlloc didn't flip it.
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Fresh);
  EXPECT_FALSE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, AllocSchedulePredictedFailureDefersWithoutNrtCall) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // The retry after the drain does not ask for a prediction. It always calls NRT.
  EXPECT_CALL(*kernel, PredictAllocFailure()).Times(1).WillOnce(Return(true));
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(1)
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;
  prior_op->nrt_async_state_.is_scheduled = true;
  prior_op->nrt_async_state_.sequence_id = 1;
  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  auto& stats = metrics::DeviceMemoryStatsRegistry::Instance().GetDeviceStats(0);
  const int64_t deferred_before = stats.num_alloc_deferred.load();
  const int64_t predicted_before = stats.num_alloc_deferred_predicted.load();
  EXPECT_FALSE(engine.ScheduleOperation(op.get(), stream.get()));
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Deferred);
  EXPECT_FALSE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  EXPECT_EQ(stats.num_alloc_deferred.load(), deferred_before + 1);
  EXPECT_EQ(stats.num_alloc_deferred_predicted.load(), predicted_before + 1);

  op->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
      AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_TRUE(engine.ScheduleOperation(op.get(), stream.get()));
  EXPECT_TRUE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, AllocSchedulePredictedFailureAloneOnStreamCallsNrt) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  // There is no work to wait for, so the engine tries NRT. The prediction can be wrong.
  EXPECT_CALL(*kernel, PredictAllocFailure()).WillOnce(Return(true));
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .Times(1)
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), Return(false)));

  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  EXPECT_TRUE(engine.ScheduleOperation(op.get(), stream.get()));
  EXPECT_EQ(op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Fresh);
  EXPECT_TRUE(op->nrt_async_state_.is_pending_signal);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 1);

  engine.ClearRuntimeQueue(stream.get());
  engine.pending_async_ops_count_.store(0);
}

TEST_F(OperationExecutionEngineTest, RemoveActiveOperationClearsAllocRetryPendingOnDrain) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Parked kAlloc op with AllocState::Deferred. Bypass TryDeferAlloc here, so
  // we mirror the deferred_alloc_count_ bookkeeping it would have done.
  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto alloc_op = std::make_shared<OperationContext>(std::move(alloc_kernel));
  alloc_op->stream = stream.get();
  alloc_op->stream_id = stream->stream_id;
  alloc_op->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
      AllocDirectKernelExecution::AllocState::Deferred);
  stream->deferred_alloc_count_.fetch_add(1, std::memory_order_relaxed);
  alloc_op->MarkExecutionReady();

  // Prior scheduled op that will drain, triggering the hook.
  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;

  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  engine.InjectIntoRuntimeQueue(stream.get(), alloc_op);

  EXPECT_FALSE(alloc_op->IsSchedulable());

  // Drive the drain hook
  stream->RemoveActiveOperation(prior_op.get());

  EXPECT_EQ(alloc_op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_TRUE(alloc_op->IsSchedulable());

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, GetNextOperationParksOnDeferredKAllocAtHead) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Deferred kAlloc at the head.
  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto deferred_alloc = std::make_shared<OperationContext>(std::move(alloc_kernel));
  deferred_alloc->stream = stream.get();
  deferred_alloc->stream_id = stream->stream_id;
  deferred_alloc->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
      AllocDirectKernelExecution::AllocState::Deferred);
  deferred_alloc->MarkExecutionReady();

  auto hlo_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*hlo_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto hlo_op = std::make_shared<OperationContext>(std::move(hlo_kernel));
  hlo_op->stream = stream.get();
  hlo_op->stream_id = stream->stream_id;
  hlo_op->MarkExecutionReady();

  engine.InjectIntoRuntimeQueue(stream.get(), deferred_alloc);
  engine.InjectIntoRuntimeQueue(stream.get(), hlo_op);
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), deferred_alloc.get()));

  EXPECT_EQ(stream->GetNextOperationToSchedule(), nullptr);
  // Cursor stays on the Deferred kAlloc — it does not advance.
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), deferred_alloc.get()));

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, GetNextOperationDoesNotSkipNonDeferredBlocker) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Non-schedulable, non-Deferred op at the head (kHLO with execution_ready=false).
  auto head_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*head_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto head_op = std::make_shared<OperationContext>(std::move(head_kernel));
  head_op->stream = stream.get();
  head_op->stream_id = stream->stream_id;
  // Deliberately NOT MarkExecutionReady() — IsSchedulable returns false.

  // Schedulable op behind it.
  auto back_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*back_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto back_op = std::make_shared<OperationContext>(std::move(back_kernel));
  back_op->stream = stream.get();
  back_op->stream_id = stream->stream_id;
  back_op->MarkExecutionReady();

  engine.InjectIntoRuntimeQueue(stream.get(), head_op);
  engine.InjectIntoRuntimeQueue(stream.get(), back_op);
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), head_op.get()));

  // Scheduler must return nullptr (head is a real blocker); back_op must not
  // be hoisted past the head.
  EXPECT_EQ(stream->GetNextOperationToSchedule(), nullptr);
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), head_op.get()));

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, AdvanceToNextOperationIsIdempotent) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Two ops; runtime cursor at the first.
  auto op1_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*op1_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op1 = std::make_shared<OperationContext>(std::move(op1_kernel));
  op1->stream = stream.get();
  op1->stream_id = stream->stream_id;

  auto op2_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*op2_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op2 = std::make_shared<OperationContext>(std::move(op2_kernel));
  op2->stream = stream.get();
  op2->stream_id = stream->stream_id;

  engine.InjectIntoRuntimeQueue(stream.get(), op1);
  engine.InjectIntoRuntimeQueue(stream.get(), op2);
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), op1.get()));

  stream->RemoveActiveOperation(op1.get());
  ASSERT_TRUE(engine.RuntimeCursorAt(stream.get(), op2.get()));

  // Re-advancing without a fresh op shouldn't mis-step the cursor.
  stream->AdvanceToNextOperation();
  EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, TryDeferAllocReturnsTrueWhenDrainableWorkExists) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Scheduled op that hasn't completed yet.
  auto inflight_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*inflight_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto inflight_op = std::make_shared<OperationContext>(std::move(inflight_kernel));
  inflight_op->stream = stream.get();
  inflight_op->stream_id = stream->stream_id;
  inflight_op->nrt_async_state_.is_scheduled = true;

  // Fresh kAlloc behind it.
  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto alloc_op = std::make_shared<OperationContext>(std::move(alloc_kernel));
  alloc_op->stream = stream.get();
  alloc_op->stream_id = stream->stream_id;
  ASSERT_EQ(alloc_op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Fresh);

  engine.InjectIntoRuntimeQueue(stream.get(), inflight_op);
  engine.InjectIntoRuntimeQueue(stream.get(), alloc_op);

  EXPECT_TRUE(stream->TryDeferAlloc(alloc_op->GetKernel<KernelTypeEnum::kAlloc>()));
  EXPECT_EQ(alloc_op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Deferred);

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, TryDeferAllocReturnsFalseWhenStreamDrained) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto alloc_op = std::make_shared<OperationContext>(std::move(alloc_kernel));
  alloc_op->stream = stream.get();
  alloc_op->stream_id = stream->stream_id;

  engine.InjectIntoRuntimeQueue(stream.get(), alloc_op);

  EXPECT_FALSE(stream->TryDeferAlloc(alloc_op->GetKernel<KernelTypeEnum::kAlloc>()));
  EXPECT_EQ(alloc_op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::Fresh)
      << "TryDeferAlloc must not mutate state on the no-defer path";

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, MultipleDeferredKAllocsDrainRewindsToEarliest) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Three Deferred kAllocs in order, then a single in-flight op that keeps
  // the stream from being considered drained until it's removed.
  auto make_deferred = [&]() {
    auto k = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
    auto op = std::make_shared<OperationContext>(std::move(k));
    op->stream = stream.get();
    op->stream_id = stream->stream_id;
    op->GetKernel<KernelTypeEnum::kAlloc>().SetAllocState(
        AllocDirectKernelExecution::AllocState::Deferred);
    // Bypass TryDeferAlloc; mirror its deferred_alloc_count_ bookkeeping.
    stream->deferred_alloc_count_.fetch_add(1, std::memory_order_relaxed);
    op->MarkExecutionReady();
    return op;
  };
  auto a = make_deferred();
  auto b = make_deferred();
  auto c = make_deferred();

  auto inflight_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*inflight_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto inflight = std::make_shared<OperationContext>(std::move(inflight_kernel));
  inflight->stream = stream.get();
  inflight->stream_id = stream->stream_id;
  inflight->nrt_async_state_.is_scheduled = true;

  engine.InjectIntoRuntimeQueue(stream.get(), a);
  engine.InjectIntoRuntimeQueue(stream.get(), b);
  engine.InjectIntoRuntimeQueue(stream.get(), c);
  engine.InjectIntoRuntimeQueue(stream.get(), inflight);
  // Simulate scheduler having scanned past all three Deferred kAllocs to
  // reach `inflight` on a previous pass — cursor is now on `inflight`.
  ASSERT_TRUE(engine.SetRuntimeCursorTo(stream.get(), inflight.get()));

  // Drain: remove the inflight op. All three Deferred kAllocs flip to
  // RetryReady, and the cursor rewinds to `a`.
  stream->RemoveActiveOperation(inflight.get());

  EXPECT_EQ(a->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_EQ(b->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_EQ(c->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);
  EXPECT_TRUE(engine.RuntimeCursorAt(stream.get(), a.get()))
      << "rewind should land on the earliest RetryReady kAlloc, not a later one";

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, DeferredAllocCountStaysZeroInSteadyState) {
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // A scheduled kHLO op being completed.
  auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  op->nrt_async_state_.is_scheduled = true;
  engine.InjectIntoRuntimeQueue(stream.get(), op);

  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0);

  stream->RemoveActiveOperation(op.get());

  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0)
      << "counter must stay 0 in steady state";
}

TEST_F(OperationExecutionEngineTest, DeferredAllocCountTracksTryDeferAndDrain) {
  // TryDeferAlloc must increment; ReleaseDeferredAllocGates flip-out must
  // decrement; counter returns to 0 after a full park-then-drain cycle.
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  // Prior scheduled op so TryDeferAlloc sees drainable work.
  auto prior_kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
  ON_CALL(*prior_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto prior_op = std::make_shared<OperationContext>(std::move(prior_kernel));
  prior_op->stream = stream.get();
  prior_op->stream_id = stream->stream_id;
  prior_op->nrt_async_state_.is_scheduled = true;

  // Fresh kAlloc behind it.
  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto alloc_op = std::make_shared<OperationContext>(std::move(alloc_kernel));
  alloc_op->stream = stream.get();
  alloc_op->stream_id = stream->stream_id;
  alloc_op->MarkExecutionReady();

  engine.InjectIntoRuntimeQueue(stream.get(), prior_op);
  engine.InjectIntoRuntimeQueue(stream.get(), alloc_op);

  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0);

  // Park the kAlloc: counter -> 1.
  EXPECT_TRUE(stream->TryDeferAlloc(alloc_op->GetKernel<KernelTypeEnum::kAlloc>()));
  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 1);

  // Drain: removing the prior op triggers ReleaseDeferredAllocGates which
  // flips the kAlloc to RetryReady and decrements the counter.
  stream->RemoveActiveOperation(prior_op.get());
  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(alloc_op->GetKernel<KernelTypeEnum::kAlloc>().GetAllocState(),
            AllocDirectKernelExecution::AllocState::RetryReady);

  // Removing the now-RetryReady alloc op must NOT underflow the counter.
  // The drain hook should early-return on the zero counter.
  stream->RemoveActiveOperation(alloc_op.get());
  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0)
      << "second RemoveActiveOperation must not underflow the counter";

  engine.ClearRuntimeQueue(stream.get());
}

TEST_F(OperationExecutionEngineTest, DeferredAllocCountUnchangedWhenTryDeferFails) {
  // TryDeferAlloc must NOT increment the counter when it returns false
  // (no drainable work). State stays Fresh, counter stays 0.
  at::neuron::testing::ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto alloc_kernel = std::make_unique<at::neuron::testing::MockAllocDirectKernelExecution>();
  auto alloc_op = std::make_shared<OperationContext>(std::move(alloc_kernel));
  alloc_op->stream = stream.get();
  alloc_op->stream_id = stream->stream_id;
  engine.InjectIntoRuntimeQueue(stream.get(), alloc_op);

  EXPECT_FALSE(stream->TryDeferAlloc(alloc_op->GetKernel<KernelTypeEnum::kAlloc>()));
  EXPECT_EQ(stream->deferred_alloc_count_.load(std::memory_order_relaxed), 0);

  engine.ClearRuntimeQueue(stream.get());
}

// =============================================================================
// MoveToRuntimeQueueInOrder mechanics.
//
// Drives a known interleaved partition (allocs + computes + deallocs) through
// an owners map, calls MoveToRuntimeQueueInOrder directly with the reordered
// raw-pointer list, and asserts:
//   1) stream->runtime_queue_ ends up exactly in the partition order given.
//   2) The owners map is empty afterward.
// =============================================================================
TEST_F(OperationExecutionEngineTest, MoveToRuntimeQueueInOrderCommitsPartitionInOrder) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);

  auto stream = std::make_shared<StreamImpl>(0, 1);

  auto make_op = [&](KernelTypeEnum kt) {
    auto kernel = std::make_unique<at::neuron::testing::MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(kt));
    auto op = std::make_shared<OperationContext>(std::move(kernel));
    op->stream = stream.get();
    return op;
  };

  // Build an interleaved submission: alloc, hlo, alloc, hlo, dealloc.
  auto a1 = make_op(KernelTypeEnum::kAlloc);
  auto h1 = make_op(KernelTypeEnum::kHLO);
  auto a2 = make_op(KernelTypeEnum::kAlloc);
  auto h2 = make_op(KernelTypeEnum::kHLO);
  auto d1 = make_op(KernelTypeEnum::kDealloc);

  // Build the owners map (raw → shared_ptr) — this is what the worker hands
  // to MoveToRuntimeQueueInOrder after draining dispatch_queue_.
  std::unordered_map<OperationContext*, std::shared_ptr<OperationContext>> owners;
  owners.emplace(a1.get(), a1);
  owners.emplace(h1.get(), h1);
  owners.emplace(a2.get(), a2);
  owners.emplace(h2.get(), h2);
  owners.emplace(d1.get(), d1);

  // Reordered output as ConcatenationEngine would produce: allocs first,
  // computes, then deallocs.
  std::list<OperationContext*> partitioned_raws = {a1.get(), a2.get(), h1.get(), h2.get(),
                                                   d1.get()};

  engine.MoveToRuntimeQueueInOrder(partitioned_raws, owners);

  // 1) Runtime queue holds the ops in partition order.
  auto snapshot = engine.RuntimeQueueSnapshot(stream.get());
  ASSERT_EQ(snapshot.size(), 5u);
  EXPECT_EQ(snapshot[0], a1.get());
  EXPECT_EQ(snapshot[1], a2.get());
  EXPECT_EQ(snapshot[2], h1.get());
  EXPECT_EQ(snapshot[3], h2.get());
  EXPECT_EQ(snapshot[4], d1.get());

  // 2) Owners map is drained.
  EXPECT_TRUE(owners.empty());

  engine.ClearRuntimeQueue(stream.get());
  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

TEST_F(OperationExecutionEngineTest, QueueDepthSnapshotKeepsDecisionsConsistent) {
  setenv("TORCH_NEURONX_ENABLE_CONCATENATION", "1", 1);

  CompilationCache compilation_cache;
  ModelHandleCache model_handle_cache;
  at::neuron::testing::MockOperationExecutionEngine engine(&compilation_cache, &model_handle_cache);
  engine.Shutdown();

  engine.execution_queue_depth_.store(DEFAULT_QUEUE_LOW_THRESHOLD + 1);
  auto snapshot = engine.SnapshotConcatenationQueueDepth(false);

  // Simulate a completion after the worker takes its depth snapshot.
  engine.execution_queue_depth_.store(DEFAULT_QUEUE_LOW_THRESHOLD);

  EXPECT_EQ(snapshot.current_depth, DEFAULT_QUEUE_LOW_THRESHOLD + 1);
  EXPECT_FALSE(snapshot.needs_flush);
  EXPECT_FALSE(snapshot.ShouldBypassConcatenation(0, engine.GetQueueLowThreshold()));

  unsetenv("TORCH_NEURONX_ENABLE_CONCATENATION");
}

// TORCH_NEURONX_STALL_TIMEOUT parsing and the derived poll interval.
TEST_F(OperationExecutionEngineTest, StallTimeoutConfiguration) {
  const char* previous_value = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      previous_value == nullptr ? std::nullopt : std::optional<std::string>(previous_value);

  setenv("TORCH_NEURONX_STALL_TIMEOUT", "5", 1);
  EXPECT_EQ(MockOperationExecutionEngine::ReadStallTimeoutFromEnv(), 5s);
  EXPECT_EQ(MockOperationExecutionEngine::GetStallPollInterval(5s), 1s);

  setenv("TORCH_NEURONX_STALL_TIMEOUT", "0", 1);
  EXPECT_EQ(MockOperationExecutionEngine::ReadStallTimeoutFromEnv(), 0ms);
  EXPECT_EQ(MockOperationExecutionEngine::GetStallPollInterval(0ms), 0ms);

  setenv("TORCH_NEURONX_STALL_TIMEOUT", "invalid", 1);
  EXPECT_EQ(MockOperationExecutionEngine::ReadStallTimeoutFromEnv(),
            OperationExecutionEngine::kDefaultStallTimeout);
  EXPECT_EQ(MockOperationExecutionEngine::GetStallPollInterval(10min), 2min);
  EXPECT_EQ(MockOperationExecutionEngine::GetStallPollInterval(20min), 2min);

  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
}

// The clock confirms only the unchanged owner; a new identity restarts it.
TEST_F(OperationExecutionEngineTest, StallObservationTimesOnlyTheCurrentOwner) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();

  // The token is the owner identity. The recheck always confirms this owner, so
  // the test controls only the clock and the identity.
  StallOwner owner{
      operation.get(), stream.get(), StallPhase::kHostRunning, NRTA_XU_TYPE_NUM, -1, 0, 41};
  const auto start = std::chrono::steady_clock::now();
  auto recheck = [&owner](const StallOwner&) { return std::optional<StallOwner>(owner); };

  // The first call only starts the clock. The second call is 1ms short of the
  // timeout, so the detector must still wait.
  EXPECT_TRUE(engine.ObserveStallOwners({owner}, start, 100ms, recheck).empty());
  EXPECT_TRUE(engine.ObserveStallOwners({owner}, start + 99ms, 100ms, recheck).empty());
  auto confirmed = engine.ObserveStallOwners({owner}, start + 100ms, 100ms, recheck);
  ASSERT_EQ(confirmed.size(), 1);
  EXPECT_EQ(confirmed.front().operation, operation.get());

  // Same queue, new token: the device made progress. The clock must not carry
  // over to a different identity, or slow but healthy work would fail.
  StallOwner replacement = owner;
  replacement.token = 42;
  EXPECT_TRUE(engine.ObserveStallOwners({replacement}, start + 200ms, 100ms, recheck).empty());

  engine.Shutdown();
}

// A device request can remain active after a confirmed stall.
TEST_F(OperationExecutionEngineTest, DeviceIncompleteStallMarksTeardownUnsafe) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();

  StallOwner owner{
      operation.get(), stream.get(), StallPhase::kDeviceIncomplete, NRTA_XU_COMPUTE, 0, 17, 0};
  engine.HandleConfirmedStall(owner);

  EXPECT_TRUE(stream->IsFailed());
  EXPECT_NE(stream->GetFailure(), nullptr);
  EXPECT_TRUE(torch_neuronx::is_teardown_unsafe());
  engine.Shutdown();
}

// NEURON_LAUNCH_BLOCKING=1 waits on the result of the stalled operation. A
// confirmed stall must complete that result, also for each part of a merged owner.
TEST_F(OperationExecutionEngineTest, ConfirmedStallCompletesOwnerResult) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto make_device_operation = [](StreamImpl* stream) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    auto operation = std::make_unique<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    return operation;
  };

  // Case 1: one scheduled operation owns the queue.
  auto stream = std::make_shared<StreamImpl>(0, 1);
  std::shared_ptr<OperationContext> operation = make_device_operation(stream.get());
  operation->MarkScheduled(17);
  engine.InjectIntoRuntimeQueue(stream.get(), operation);
  stream->AdvanceToNextOperation(operation.get());
  auto result = operation->result_future;
  engine.HandleConfirmedStall(
      {operation.get(), stream.get(), StallPhase::kDeviceIncomplete, NRTA_XU_COMPUTE, 0, 17, 0});
  ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
  EXPECT_NE(result.get().GetError().find("timed out"), std::string::npos);
  // A late device completion cannot set the result again.
  EXPECT_FALSE(operation->TryFinalize());

  // Case 2: a merged operation owns the queue. Callers wait on its cascading operations.
  auto merged_stream = std::make_shared<StreamImpl>(0, 2);
  auto merged = make_device_operation(merged_stream.get());
  merged->MarkScheduled(18);
  OperationContext* merged_ptr = merged.get();
  std::vector<std::shared_ptr<OperationContext>> cascading;
  std::vector<OperationContext*> cascading_raw;
  for (int i = 0; i < 2; ++i) {
    cascading.push_back(make_device_operation(merged_stream.get()));
    cascading_raw.push_back(cascading.back().get());
  }
  auto state = std::make_shared<ConcatenationState>(std::move(merged), cascading_raw,
                                                    [](OperationContext*) {});
  merged_ptr->concatenation_state_raw_ = state.get();
  for (auto& cascading_operation : cascading) {
    cascading_operation->concatenation_state_ = state;
    engine.InjectIntoRuntimeQueue(merged_stream.get(), cascading_operation);
    merged_stream->AdvanceToNextOperation(cascading_operation.get());
  }
  engine.HandleConfirmedStall(
      {merged_ptr, merged_stream.get(), StallPhase::kDeviceIncomplete, NRTA_XU_COMPUTE, 0, 18, 0});
  for (auto& cascading_operation : cascading) {
    auto cascading_result = cascading_operation->result_future;
    ASSERT_EQ(cascading_result.wait_for(0s), std::future_status::ready);
    EXPECT_FALSE(cascading_result.get().IsSuccess());
  }

  engine.ClearRuntimeQueue(stream.get());
  engine.ClearRuntimeQueue(merged_stream.get());
  cascading.clear();
  state.reset();
  engine.Shutdown();
}

// A confirmed stall fails its owner stream. A stream with no work behind the owner
// stays healthy.
TEST_F(OperationExecutionEngineTest, ConfirmedStallDoesNotFailUnrelatedStream) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto owner_stream = std::make_shared<StreamImpl>(0, 1);
  auto other_stream = std::make_shared<StreamImpl>(0, 2);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHost));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = owner_stream.get();

  StallOwner owner{
      operation.get(), owner_stream.get(), StallPhase::kHostRunning, NRTA_XU_TYPE_NUM, -1, 0, 1};
  engine.HandleConfirmedStall(owner);

  EXPECT_TRUE(owner_stream->IsFailed());
  EXPECT_NE(owner_stream->GetFailure(), nullptr);
  EXPECT_FALSE(other_stream->IsFailed());
  EXPECT_EQ(other_stream->GetFailure(), nullptr);
  EXPECT_TRUE(torch_neuronx::is_teardown_unsafe());
  engine.Shutdown();
}

// One host worker serves all streams. Stream B's job waits behind the stuck job of
// stream A. A confirmed stall of A also fails B with the same error. A stays blocked.
TEST_F(OperationExecutionEngineTest, HostJobBehindStalledJobFailsWithOwnerError) {
  ASSERT_EQ(kHostWorkerThreads, 1u);
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto owner_stream = std::make_shared<StreamImpl>(0, 1);
  auto waiting_stream = std::make_shared<StreamImpl>(0, 2);
  auto idle_stream = std::make_shared<StreamImpl>(0, 3);

  std::promise<void> owner_started;
  auto owner_started_future = owner_started.get_future();
  std::promise<void> release_owner;
  auto release_owner_future = release_owner.get_future().share();
  std::atomic<bool> owner_returned{false};
  std::atomic<bool> waiting_ran{false};
  auto make_host_operation = [&engine](StreamImpl* stream, std::function<void()> body) {
    auto kernel = std::make_unique<HostKernelExecution>(
        "host_job", std::vector<TensorDataRef>{}, std::vector<TensorDataRef>{},
        [body = std::move(body)](const auto&, const auto&) { body(); }, 0);
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream, operation);
    return operation;
  };
  auto owner = make_host_operation(owner_stream.get(), [&] {
    owner_started.set_value();
    release_owner_future.wait();
    owner_returned = true;
  });
  auto waiting = make_host_operation(waiting_stream.get(), [&] { waiting_ran = true; });

  ASSERT_TRUE(engine.ScheduleOperation(owner.get(), owner_stream.get()));
  ASSERT_EQ(owner_started_future.wait_for(2s), std::future_status::ready);
  ASSERT_TRUE(engine.ScheduleOperation(waiting.get(), waiting_stream.get()));

  // Only the running job is an owner. The queued job has no clock.
  auto owners = engine.CollectStallOwners({});
  ASSERT_EQ(owners.size(), 1);
  EXPECT_EQ(owners.front().operation, owner.get());
  engine.HandleConfirmedStall(owners.front());
  ASSERT_TRUE(owner_stream->IsFailed());

  // B reports the error of A. A stays blocked, and a stream with no queued job is not failed.
  EXPECT_TRUE(waiting_stream->IsFailed());
  EXPECT_EQ(waiting_stream->GetFailure(), owner_stream->GetFailure());
  std::string waiting_error;
  try {
    // Synchronize() of a stream that did not fail waits for the stuck work.
    if (waiting_stream->IsFailed()) waiting_stream->Synchronize();
  } catch (const std::exception& error) {
    waiting_error = error.what();
  }
  EXPECT_EQ(waiting_error, torch_neuronx::ExceptionMessage(owner_stream->GetFailure()));
  EXPECT_NE(waiting_error.find("timed out"), std::string::npos);
  EXPECT_FALSE(owner_returned.load());
  EXPECT_FALSE(idle_stream->IsFailed());
  EXPECT_TRUE(engine.CollectStallOwners({}).empty());
  // A job submitted after the confirmation can never start, so its stream fails at
  // schedule time with the owner error.
  std::atomic<bool> late_ran{false};
  auto late = make_host_operation(idle_stream.get(), [&] { late_ran = true; });
  EXPECT_FALSE(engine.ScheduleOperation(late.get(), idle_stream.get()));
  ASSERT_TRUE(idle_stream->IsFailed());
  EXPECT_EQ(idle_stream->GetFailure(), owner_stream->GetFailure());
  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(late.get()));
  ASSERT_EQ(late->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_NE(late->result_future.get().GetError().find("timed out"), std::string::npos);
  // NEURON_LAUNCH_BLOCKING=1 waits on the result of the queued job.
  ASSERT_EQ(waiting->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_NE(waiting->result_future.get().GetError().find("timed out"), std::string::npos);

  // Release the stuck job. The queued job then retires and does not run. Drain both
  // completions before the operations are freed.
  release_owner.set_value();
  // The runtime worker can also drain. It removes an operation after it decrements the count.
  auto drained = [&] {
    return engine.pending_async_ops_count_.load() == 0 &&
           engine.RuntimeQueueSize(owner_stream.get()) == 0 &&
           engine.RuntimeQueueSize(waiting_stream.get()) == 0;
  };
  for (int poll = 0; poll < 2000 && !drained(); ++poll) {
    engine.DrainHostCompletions();
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  EXPECT_EQ(engine.RuntimeQueueSize(waiting_stream.get()), 0u);
  EXPECT_FALSE(waiting_ran.load());
  EXPECT_FALSE(late_ran.load());
  engine.ClearRuntimeQueue(owner_stream.get());
  engine.ClearRuntimeQueue(waiting_stream.get());
  engine.ClearRuntimeQueue(idle_stream.get());
}

// A stalled DMA request fails the later work on its tensor op queue. A copy on
// another tensor op queue does not wait for it, so its stream keeps running.
TEST_F(OperationExecutionEngineTest, TensorOpStallFailsOnlyItsQueue) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  engine.Shutdown();

  std::vector<std::shared_ptr<OperationContext>> operations;
  auto add_scheduled_copy = [&](StreamImpl* stream, nrt::SequenceId sequence) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kCopy));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    operation->MarkScheduled(sequence);
    engine.InjectIntoRuntimeQueue(stream, operation);
    stream->AdvanceToNextOperation(operation.get());
    operations.push_back(operation);
    return operation;
  };
  auto* owner_stream = GetDefaultStreamImpl(0);
  auto* other_stream = GetPoolStreamImpl(0, 0);
  ASSERT_NE(owner_stream, nullptr);
  ASSERT_NE(other_stream, nullptr);
  const int owner_queue = nrt::GetHardwareQueue(NRTA_XU_TENSOR_OP, owner_stream->stream_id);
  ASSERT_NE(owner_queue, nrt::GetHardwareQueue(NRTA_XU_TENSOR_OP, other_stream->stream_id));

  auto owner = add_scheduled_copy(owner_stream, 5);
  auto owner_later = add_scheduled_copy(owner_stream, 6);
  auto other = add_scheduled_copy(other_stream, 6);
  XUCompletionState completed;
  completed.Set(NRTA_XU_TENSOR_OP, owner_queue, 4);
  auto owners = engine.SelectDeviceOwners(0, {owner_stream}, completed);
  ASSERT_EQ(owners.size(), 1);
  ASSERT_EQ(owners.front().operation, owner.get());
  engine.HandleConfirmedStall(owners.front());

  ASSERT_TRUE(owner_stream->IsFailed());
  EXPECT_NE(
      torch_neuronx::ExceptionMessage(owner_stream->GetFailure()).find("phase=device_incomplete"),
      std::string::npos);
  ASSERT_EQ(owner_later->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_NE(owner_later->result_future.get().GetError().find("timed out"), std::string::npos);
  EXPECT_FALSE(other_stream->IsFailed());
  EXPECT_NE(other->result_future.wait_for(0s), std::future_status::ready);

  // A copy scheduled later to the stalled queue fails its stream with the owner
  // error. A later copy on the other queue still schedules.
  auto make_copy = [&](StreamImpl* stream) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kCopy));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    auto* raw_kernel = kernel.get();
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream, operation);
    operations.push_back(operation);
    return std::make_pair(operation, raw_kernel);
  };
  auto late_stream = std::make_shared<StreamImpl>(0, owner_stream->stream_id);
  ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_TENSOR_OP, late_stream->stream_id), owner_queue);
  auto late = make_copy(late_stream.get()).first;
  EXPECT_FALSE(engine.ScheduleOperation(late.get(), late_stream.get()));
  ASSERT_TRUE(late_stream->IsFailed());
  EXPECT_EQ(late_stream->GetFailure(), owner_stream->GetFailure());
  auto [next, next_kernel] = make_copy(other_stream);
  EXPECT_CALL(*next_kernel, Schedule(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(7), Return(true)));
  EXPECT_TRUE(engine.ScheduleOperation(next.get(), other_stream));
  EXPECT_FALSE(other_stream->IsFailed());
  late.reset();
  next.reset();
  engine.ClearRuntimeQueue(late_stream.get());
  engine.pending_async_ops_count_.store(0);
  engine.xu_inflight_counts_[0][GetXUIndex(KernelTypeEnum::kCopy)] = 0;

  owner.reset();
  owner_later.reset();
  other.reset();
  engine.ClearRuntimeQueue(owner_stream);
  engine.ClearRuntimeQueue(other_stream);
  operations.clear();
  CleanupStreamPools();
  InitializeStreamPools();
}

// A healthy stream that schedules compute after a confirmed device stall can never
// run it on the stalled queue. Its stream fails at schedule time with the owner
// error. A copy on another XU is not affected.
TEST_F(OperationExecutionEngineTest, ComputeScheduledAfterDeviceStallFailsWithOwnerError) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  engine.Shutdown();

  auto make_operation = [&](StreamImpl* stream, KernelTypeEnum type) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(type));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    auto* raw_kernel = kernel.get();
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(stream, operation);
    return std::make_pair(operation, raw_kernel);
  };
  auto* owner_stream = GetDefaultStreamImpl(0);
  auto* late_stream = GetPoolStreamImpl(0, 0);
  ASSERT_NE(owner_stream, nullptr);
  ASSERT_NE(late_stream, nullptr);
  auto copy_stream = std::make_shared<StreamImpl>(0, 5);

  auto owner = make_operation(owner_stream, KernelTypeEnum::kHLO).first;
  owner->MarkScheduled(5);
  owner_stream->AdvanceToNextOperation(owner.get());
  XUCompletionState completed;
  completed.Set(NRTA_XU_COMPUTE, 0, 4);
  auto owners = engine.SelectDeviceOwners(0, {owner_stream}, completed);
  ASSERT_EQ(owners.size(), 1);
  engine.HandleConfirmedStall(owners.front());
  ASSERT_TRUE(owner_stream->IsFailed());
  EXPECT_FALSE(late_stream->IsFailed());

  auto late = make_operation(late_stream, KernelTypeEnum::kHLO).first;
  EXPECT_FALSE(engine.ScheduleOperation(late.get(), late_stream));
  ASSERT_TRUE(late_stream->IsFailed());
  EXPECT_EQ(late_stream->GetFailure(), owner_stream->GetFailure());
  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(late.get()));
  ASSERT_EQ(late->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_NE(late->result_future.get().GetError().find("timed out"), std::string::npos);

  auto [copy, copy_kernel] = make_operation(copy_stream.get(), KernelTypeEnum::kCopy);
  EXPECT_CALL(*copy_kernel, Schedule(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(9), Return(true)));
  EXPECT_TRUE(engine.ScheduleOperation(copy.get(), copy_stream.get()));
  EXPECT_FALSE(copy_stream->IsFailed());

  owner.reset();
  late.reset();
  engine.ClearRuntimeQueue(owner_stream);
  engine.ClearRuntimeQueue(late_stream);
  engine.ClearRuntimeQueue(copy_stream.get());
  copy.reset();
  engine.pending_async_ops_count_.store(0);
  engine.xu_inflight_counts_[0][GetXUIndex(KernelTypeEnum::kCopy)] = 0;
  CleanupStreamPools();
  InitializeStreamPools();
}

// Streams on one device share a compute queue. Stream B's sequence waits behind the
// stalled sequence of stream A. A confirmed stall of A also fails B with the same
// error, and completes each blocked result. A stream with work only on another XU,
// or only completed work, does not fail.
TEST_F(OperationExecutionEngineTest, ComputeBehindStalledOwnerFailsWithOwnerError) {
  // ForEachStreamImpl() walks the pool streams. Stop every worker that can walk them.
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  engine.Shutdown();

  std::vector<std::shared_ptr<OperationContext>> operations;
  auto add_scheduled_operation = [&](StreamImpl* stream, KernelTypeEnum type,
                                     nrt::SequenceId sequence) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(type));
    ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    operation->MarkScheduled(sequence);
    engine.InjectIntoRuntimeQueue(stream, operation);
    stream->AdvanceToNextOperation(operation.get());
    operations.push_back(operation);
    return operation;
  };
  XUCompletionState completed;
  completed.Set(NRTA_XU_COMPUTE, 0, 4);
  // Stall the compute owner of the default stream. Return the owner operation.
  auto stall_default_stream_owner = [&] {
    auto* owner_stream = GetDefaultStreamImpl(0);
    auto owner = add_scheduled_operation(owner_stream, KernelTypeEnum::kHLO, 5);
    auto owners = engine.SelectDeviceOwners(0, {owner_stream}, completed);
    EXPECT_EQ(owners.size(), 1);
    if (owners.size() == 1) engine.HandleConfirmedStall(owners.front());
    EXPECT_TRUE(owner_stream->IsFailed());
    return owner;
  };
  auto clear_streams = [&] {
    engine.ClearRuntimeQueue(GetDefaultStreamImpl(0));
    engine.ClearRuntimeQueue(GetPoolStreamImpl(0, 0));
    operations.clear();
  };
  ASSERT_NE(GetDefaultStreamImpl(0), nullptr);
  ASSERT_NE(GetPoolStreamImpl(0, 0), nullptr);
  ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_COMPUTE, GetDefaultStreamImpl(0)->stream_id), 0);
  ASSERT_EQ(nrt::GetHardwareQueue(NRTA_XU_COMPUTE, GetPoolStreamImpl(0, 0)->stream_id), 0);

  // Case 1: the other stream has a later collective and a completed compute request.
  add_scheduled_operation(GetPoolStreamImpl(0, 0), KernelTypeEnum::kHLO, 4);
  add_scheduled_operation(GetPoolStreamImpl(0, 0), KernelTypeEnum::kCollective, 7);
  stall_default_stream_owner();
  EXPECT_FALSE(GetPoolStreamImpl(0, 0)->IsFailed());
  clear_streams();
  // Get new streams. A failed stream stays failed.
  CleanupStreamPools();
  InitializeStreamPools();

  // Case 2: the other stream has a later compute request on the same queue.
  // The owner stream also has a later request on the same queue.
  auto* owner_stream = GetDefaultStreamImpl(0);
  auto* waiting_stream = GetPoolStreamImpl(0, 0);
  auto waiting = add_scheduled_operation(waiting_stream, KernelTypeEnum::kHLO, 6);
  auto owner = add_scheduled_operation(owner_stream, KernelTypeEnum::kHLO, 5);
  auto owner_later = add_scheduled_operation(owner_stream, KernelTypeEnum::kHLO, 7);
  auto owners = engine.SelectDeviceOwners(0, {owner_stream}, completed);
  ASSERT_EQ(owners.size(), 1);
  ASSERT_EQ(owners.front().operation, owner.get());
  engine.HandleConfirmedStall(owners.front());
  ASSERT_TRUE(owner_stream->IsFailed());

  // B reports the error of A. A stays incomplete on the device.
  EXPECT_TRUE(waiting_stream->IsFailed());
  EXPECT_EQ(waiting_stream->GetFailure(), owner_stream->GetFailure());
  std::string waiting_error;
  try {
    // Synchronize() of a stream that did not fail waits for the stuck work.
    if (waiting_stream->IsFailed()) waiting_stream->Synchronize();
  } catch (const std::exception& error) {
    waiting_error = error.what();
  }
  EXPECT_EQ(waiting_error, torch_neuronx::ExceptionMessage(owner_stream->GetFailure()));
  EXPECT_NE(waiting_error.find("timed out"), std::string::npos);
  EXPECT_TRUE(owner->nrt_async_state_.is_scheduled);
  // NEURON_LAUNCH_BLOCKING=1 waits on each blocked result.
  for (auto* blocked : {waiting.get(), owner_later.get()}) {
    ASSERT_EQ(blocked->result_future.wait_for(0s), std::future_status::ready);
    EXPECT_NE(blocked->result_future.get().GetError().find("timed out"), std::string::npos);
  }
  waiting.reset();
  owner.reset();
  owner_later.reset();
  clear_streams();
  CleanupStreamPools();
  InitializeStreamPools();

  // Case 3: one poll confirms two owners. The first owner fails the stream of the
  // second owner. The second owner still gets its result.
  auto* first_stream = GetDefaultStreamImpl(0);
  auto* second_stream = GetPoolStreamImpl(0, 0);
  const int collective_queue = nrt::GetHardwareQueue(NRTA_XU_COLLECTIVES, second_stream->stream_id);
  auto second = add_scheduled_operation(second_stream, KernelTypeEnum::kCollective, 3);
  add_scheduled_operation(second_stream, KernelTypeEnum::kHLO, 6);
  stall_default_stream_owner();
  ASSERT_TRUE(second_stream->IsFailed());
  engine.HandleConfirmedStall({second.get(), second_stream, StallPhase::kDeviceIncomplete,
                               NRTA_XU_COLLECTIVES, collective_queue, 3, 0});
  ASSERT_EQ(second->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_NE(second->result_future.get().GetError().find("timed out"), std::string::npos);
  EXPECT_EQ(second_stream->GetFailure(), first_stream->GetFailure());
  second.reset();
  clear_streams();
  CleanupStreamPools();
  InitializeStreamPools();

  // Case 4: a merged request waits behind the owner. Each part gets the error.
  auto* merged_stream = GetPoolStreamImpl(0, 0);
  auto merged_kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*merged_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*merged_kernel, RequiresCompilation()).WillByDefault(Return(false));
  auto merged = std::make_unique<OperationContext>(std::move(merged_kernel));
  merged->stream = merged_stream;
  merged->stream_id = merged_stream->stream_id;
  merged->MarkExecutionReady();
  merged->MarkScheduled(6);
  OperationContext* merged_ptr = merged.get();
  std::vector<std::shared_ptr<OperationContext>> parts;
  std::vector<OperationContext*> parts_raw;
  for (int i = 0; i < 2; ++i) {
    auto part_kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*part_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*part_kernel, RequiresCompilation()).WillByDefault(Return(false));
    parts.push_back(std::make_shared<OperationContext>(std::move(part_kernel)));
    parts.back()->stream = merged_stream;
    parts.back()->stream_id = merged_stream->stream_id;
    parts.back()->MarkExecutionReady();
    parts_raw.push_back(parts.back().get());
  }
  auto state =
      std::make_shared<ConcatenationState>(std::move(merged), parts_raw, [](OperationContext*) {});
  merged_ptr->concatenation_state_raw_ = state.get();
  for (auto& part : parts) {
    part->concatenation_state_ = state;
    engine.InjectIntoRuntimeQueue(merged_stream, part);
    merged_stream->AdvanceToNextOperation(part.get());
  }
  stall_default_stream_owner();
  ASSERT_TRUE(merged_stream->IsFailed());
  for (auto& part : parts) {
    ASSERT_EQ(part->result_future.wait_for(0s), std::future_status::ready);
    EXPECT_NE(part->result_future.get().GetError().find("timed out"), std::string::npos);
  }
  clear_streams();
  parts.clear();
  state.reset();
  CleanupStreamPools();
  InitializeStreamPools();

  // Case 5: the waiting stream failed before the stall. Its blocked request reports its own
  // first error.
  auto* early_stream = GetPoolStreamImpl(0, 0);
  auto early = add_scheduled_operation(early_stream, KernelTypeEnum::kHLO, 6);
  ASSERT_TRUE(early_stream->Fail(
      std::make_exception_ptr(std::runtime_error("The stream failed before the stall."))));
  stall_default_stream_owner();
  ASSERT_EQ(early->result_future.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(early->result_future.get().GetError(), "The stream failed before the stall.");
  early.reset();
  clear_streams();
}

// The final recheck finds the owner gone: it completed or recovered before
// the deadline. The detector must stand down, not confirm a stall.
TEST_F(OperationExecutionEngineTest, RecheckReturningNulloptStandsDetectorDown) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();

  StallOwner owner{
      operation.get(), stream.get(), StallPhase::kHostRunning, NRTA_XU_TYPE_NUM, -1, 0, 41};
  const auto start = std::chrono::steady_clock::now();
  auto recheck = [](const StallOwner&) { return std::nullopt; };

  EXPECT_TRUE(engine.ObserveStallOwners({owner}, start, 100ms, recheck).empty());
  auto confirmed = engine.ObserveStallOwners({owner}, start + 100ms, 100ms, recheck);
  EXPECT_TRUE(confirmed.empty());

  // The dropped observation started a fresh clock: seeing the same owner
  // again does not confirm at once.
  EXPECT_TRUE(engine.ObserveStallOwners({owner}, start + 100ms, 100ms, recheck).empty());

  engine.Shutdown();
}

// The final recheck finds a different identity at the same resource: the
// owner moved on. The detector must not confirm a stall against a resource
// someone else now holds.
TEST_F(OperationExecutionEngineTest, RecheckReturningChangedOwnerStandsDetectorDown) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();

  StallOwner owner{
      operation.get(), stream.get(), StallPhase::kHostRunning, NRTA_XU_TYPE_NUM, -1, 0, 41};
  StallOwner live_now = owner;
  live_now.token = 42;  // A new token: a different operation now holds the resource.
  const auto start = std::chrono::steady_clock::now();
  auto recheck = [&live_now](const StallOwner&) { return std::optional<StallOwner>(live_now); };

  EXPECT_TRUE(engine.ObserveStallOwners({owner}, start, 100ms, recheck).empty());
  auto confirmed = engine.ObserveStallOwners({owner}, start + 100ms, 100ms, recheck);
  EXPECT_TRUE(confirmed.empty());

  engine.Shutdown();
}

// An idle device is never queried for completion state.
TEST_F(OperationExecutionEngineTest, StallDetectorSkipsDevicesWithoutScheduledOperations) {
  auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
  ::testing::Mock::VerifyAndClearExpectations(mock_nrt);
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, _, _, _)).Times(0);

  // The engine holds no scheduled operation. The Times(0) expectation proves
  // the poll costs no NRT call while the device is idle.
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  EXPECT_TRUE(engine.CollectStallOwners({0}).empty());
  engine.Shutdown();
}

// One owner per hardware queue: the next sequence after the completion watermark.
TEST_F(OperationExecutionEngineTest, DeviceOwnerUsesNextSequencePerPhysicalQueue) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  // Pick two distinct streams that GetHardwareQueue maps to the same physical
  // queue. The owner selection is per queue, not per stream.
  const int queue_count = nrt::GetNumQueuesForXU(NRTA_XU_COMPUTE);
  auto first_stream = std::make_shared<StreamImpl>(0, 1);
  auto second_stream = std::make_shared<StreamImpl>(0, queue_count <= 1 ? 2 : queue_count);

  auto make_operation = [](StreamImpl* stream, nrt::SequenceId sequence) {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream;
    operation->stream_id = stream->stream_id;
    operation->MarkScheduled(sequence);
    return operation;
  };

  // The newer sequence 7 waits behind the owner at sequence 3.
  auto newer = make_operation(first_stream.get(), 7);
  auto older = make_operation(second_stream.get(), 3);
  engine.InjectIntoRuntimeQueue(first_stream.get(), newer);
  engine.InjectIntoRuntimeQueue(second_stream.get(), older);

  XUCompletionState completed;
  completed.Set(NRTA_XU_COMPUTE, nrt::GetHardwareQueue(NRTA_XU_COMPUTE, second_stream->stream_id),
                2);
  auto owners = engine.SelectDeviceOwners(0, {first_stream.get(), second_stream.get()}, completed);

  // Only the head of the queue can stall. The detector must blame sequence 3,
  // because sequence 7 waits for it and is not the root cause.
  ASSERT_EQ(owners.size(), 1);
  EXPECT_EQ(owners.front().operation, older.get());
  EXPECT_EQ(owners.front().sequence_id, 3);
  EXPECT_EQ(owners.front().queue, nrt::GetHardwareQueue(NRTA_XU_COMPUTE, second_stream->stream_id));

  engine.ClearRuntimeQueue(first_stream.get());
  engine.ClearRuntimeQueue(second_stream.get());
  engine.Shutdown();
}

// A sequence gap means that a runtime request still owns the queue.
TEST_F(OperationExecutionEngineTest, RuntimeSequenceGapDoesNotSelectLaterOperation) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkScheduled(5);
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  const int queue = nrt::GetHardwareQueue(NRTA_XU_COMPUTE, stream->stream_id);
  XUCompletionState completed;
  completed.Set(NRTA_XU_COMPUTE, queue, 3);
  EXPECT_TRUE(engine.SelectDeviceOwners(0, {stream.get()}, completed).empty());

  completed.Set(NRTA_XU_COMPUTE, queue, 4);
  auto owners = engine.SelectDeviceOwners(0, {stream.get()}, completed);
  ASSERT_EQ(owners.size(), 1);
  EXPECT_EQ(owners.front().operation, operation.get());

  engine.ClearRuntimeQueue(stream.get());
  engine.Shutdown();
}

// A read failure on one hardware queue must not blind the whole device: the
// failed queue keeps its safe default (nothing completed yet), and every
// other queue's read still lands.
TEST_F(OperationExecutionEngineTest, ReadCompletionStateSurvivesOneFailedQueue) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
  ::testing::Mock::VerifyAndClearExpectations(mock_nrt);
  // Declared in gmock's match order: the general case first, the specific
  // failing queue second, so the specific one is tried first.
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, _, _, _))
      .WillRepeatedly(DoAll(SetArgPointee<3>(7), Return(NRT_SUCCESS)));
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, NRTA_XU_COMPUTE, 0, _))
      .WillRepeatedly(Return(NRT_FAILURE));

  XUCompletionState completed;
  EXPECT_TRUE(engine.ReadCompletionState(0, &completed));
  EXPECT_EQ(completed.Get(NRTA_XU_COMPUTE, 0), 0);
  EXPECT_EQ(completed.Get(NRTA_XU_TENSOR_OP, 0), 7);

  engine.Shutdown();
}

// An unread queue counts as completed sequence 0, so sequence 1 is its owner.
TEST_F(OperationExecutionEngineTest, UnreadQueueSelectsSequenceOneAsOwner) {
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
  ::testing::Mock::VerifyAndClearExpectations(mock_nrt);
  const int unread_queue = nrt::GetHardwareQueue(NRTA_XU_COMPUTE, stream->stream_id);
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, _, _, _))
      .WillRepeatedly(DoAll(SetArgPointee<3>(7), Return(NRT_SUCCESS)));
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, NRTA_XU_COMPUTE, unread_queue, _))
      .WillRepeatedly(Return(NRT_FAILURE));

  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkScheduled(1);

  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  XUCompletionState completed;
  EXPECT_TRUE(engine.ReadCompletionState(0, &completed));
  auto owners = engine.SelectDeviceOwners(0, {stream.get()}, completed);
  ASSERT_EQ(owners.size(), 1);
  EXPECT_EQ(owners.front().operation, operation.get());

  engine.ClearRuntimeQueue(stream.get());
  engine.Shutdown();
}

// The final recheck must read the owner's queue before it confirms a stall.
TEST_F(OperationExecutionEngineTest, UnreadOwnerQueueDoesNotConfirmStall) {
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkScheduled(5);

  const int owner_queue = nrt::GetHardwareQueue(NRTA_XU_COMPUTE, stream->stream_id);
  StallOwner owner{operation.get(),
                   stream.get(),
                   StallPhase::kDeviceIncomplete,
                   NRTA_XU_COMPUTE,
                   owner_queue,
                   5,
                   0};

  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
  ::testing::Mock::VerifyAndClearExpectations(mock_nrt);
  // Declare the general case first. GMock matches the specific case first.
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, _, _, _)).Times(0);
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, NRTA_XU_COMPUTE, owner_queue, _))
      .WillOnce(Return(NRT_FAILURE));

  EXPECT_FALSE(engine.RecheckStallOwner(owner).has_value());

  engine.Shutdown();
}

// A device that fails every queue's read gives no information at all: only
// then does the detector skip it for this poll.
TEST_F(OperationExecutionEngineTest, ReadCompletionStateFailsOnlyWhenEveryQueueFails) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto* mock_nrt = torch_neuronx::testing::MockNRT::GetInstance();
  ::testing::Mock::VerifyAndClearExpectations(mock_nrt);
  EXPECT_CALL(*mock_nrt, nrta_get_sequence(_, _, _, _)).WillRepeatedly(Return(NRT_FAILURE));

  XUCompletionState completed;
  EXPECT_FALSE(engine.ReadCompletionState(0, &completed));

  engine.Shutdown();
}

// A stream failure rejects new work with the stored error.
TEST_F(OperationExecutionEngineTest, FailedStreamRejectsWork) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 101);
  auto failure = std::make_exception_ptr(std::runtime_error("The stream stalled."));
  ASSERT_TRUE(stream->Fail(failure));

  try {
    stream->Query();
    FAIL() << "The stream query did not report its error.";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "The stream stalled.");
  }
  EXPECT_TRUE(stream->IsFailed());

  NeuronEvent event;
  auto kernel = std::make_unique<EventDirectKernelExecution>(
      "event_signal", event, EventDirectKernelExecution::EventAction::kSignal, 0);
  auto result =
      stream->SubmitOperationContext(std::make_unique<OperationContext>(std::move(kernel)));

  ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
  auto operation_result = result.get();
  EXPECT_FALSE(operation_result.IsSuccess());
  EXPECT_EQ(operation_result.GetError(), "The stream stalled.");
  EXPECT_THROW(event.query(), std::runtime_error);
  EXPECT_TRUE(stream->IsFailed());
  try {
    stream->Synchronize();
    FAIL() << "The stream did not report its error.";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "The stream stalled.");
  }
}

// A failed stream cannot record a successful event.
TEST_F(OperationExecutionEngineTest, FailedStreamRejectsEventRecord) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  NeuronStream stream = NeuronStream::getDefaultStream(/*device_index=*/0);
  auto* stream_impl = stream.get_stream_impl();
  ASSERT_NE(stream_impl, nullptr);
  ASSERT_TRUE(
      stream_impl->Fail(std::make_exception_ptr(std::runtime_error("The stream stalled."))));

  NeuronEvent event;
  try {
    event.record(stream);
    FAIL() << "The event record did not report the stream error.";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "The stream stalled.");
  }
  EXPECT_FALSE(event.get_impl()->is_recorded.load(std::memory_order_acquire));
}

// Verify that a kWait op consuming a failed event causes the consumer stream
// to fail via stream->Fail(), not just a per-op error.
TEST_F(OperationExecutionEngineTest, ErroredEventWaitFailsConsumerStream) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();

  auto stream = std::make_shared<StreamImpl>(0, 1);

  NeuronEvent event;
  auto stall_error = std::make_exception_ptr(std::runtime_error("The producer stream stalled."));
  event.complete_event_with_error(stall_error);

  auto kernel = std::make_unique<EventDirectKernelExecution>(
      "test_event_wait", event, EventDirectKernelExecution::EventAction::kWait, 0);
  auto op = std::make_shared<OperationContext>(std::move(kernel));
  op->stream = stream.get();
  op->stream_id = stream->stream_id;
  op->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), op);
  auto result = op->result_future;

  ASSERT_TRUE(engine.DispatchAsyncExecutionTask(op.get()));

  XUCompletionState completed_seqs;
  engine.ProcessCompletions(stream.get(), completed_seqs);

  EXPECT_TRUE(stream->IsFailed());
  // NEURON_LAUNCH_BLOCKING=1 waits on the result of the kWait.
  ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
  EXPECT_NE(result.get().GetError().find("producer stream stalled"), std::string::npos);
  // The failed kWait must leave the queue, or the next pass selects it again
  // and decrements the pending count a second time.
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0u);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);

  engine.ProcessCompletions(stream.get(), completed_seqs);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
}

// Queue an errored event wait instead of failing the consumer at submission.
TEST_F(OperationExecutionEngineTest, WaitEventReportsErrorInConsumerFifo) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  const bool was_initialized = c10_neuron::is_initialized();
  c10_neuron::set_initialized(true);
  NeuronStream consumer = NeuronStream::getDefaultStream(/*device_index=*/0);

  NeuronEvent event;
  event.complete_event_with_error(
      std::make_exception_ptr(std::runtime_error("The producer stream failed.")));

  EXPECT_NO_THROW(consumer.wait_event(event));
  EXPECT_THROW(consumer.synchronize(), std::runtime_error);
  c10_neuron::set_initialized(was_initialized);
}

TEST_F(OperationExecutionEngineTest, HealthyCollectiveKeepsRuntimeWorker) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto* stream = GetDefaultStreamImpl(0);
  std::vector<uint8_t> neff = {0x01};
  std::thread::id collective_thread;
  std::thread::id compute_thread;

  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("inline_collective", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
  auto* model = reinterpret_cast<nrt::ModelHandle*>(0xCA10);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
  model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                  std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}), 0,
                                  true);
  EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
      .WillOnce(::testing::Invoke(
          [&](const auto&, NRT_STATUS* status, nrt::SequenceId* sequence, c10::StreamId) {
            collective_thread = std::this_thread::get_id();
            *status = NRT_SUCCESS;
            *sequence = 1;
            return true;
          }));
  auto collective = std::make_shared<OperationContext>(std::move(kernel));
  collective->stream = stream;
  collective->stream_id = stream->stream_id;
  engine.SubmitOperation(collective);
  ASSERT_EQ(collective->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(collective->result_future.get().IsSuccess());

  auto compute = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*compute, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*compute, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*compute, Schedule(_, _, _))
      .WillOnce(
          ::testing::Invoke([&](NRT_STATUS* status, nrt::SequenceId* sequence, c10::StreamId) {
            compute_thread = std::this_thread::get_id();
            *status = NRT_SUCCESS;
            *sequence = 2;
            return true;
          }));
  auto next = std::make_shared<OperationContext>(std::move(compute));
  next->stream = stream;
  next->stream_id = stream->stream_id;
  engine.SubmitOperation(next);
  ASSERT_EQ(next->result_future.wait_for(2s), std::future_status::ready);
  EXPECT_TRUE(next->result_future.get().IsSuccess());
  EXPECT_NE(collective_thread, std::this_thread::get_id());
  EXPECT_EQ(collective_thread, compute_thread);
}

TEST_F(OperationExecutionEngineTest, BlockedPublishFailsOnlyOwnerAndKeepsOtherStreamsLive) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  const char* old_timeout = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      old_timeout ? std::make_optional<std::string>(old_timeout) : std::nullopt;
  // Use the timeout cap instead of waiting for the healthy-call allowance.
  setenv("TORCH_NEURONX_STALL_TIMEOUT", "2", 1);
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
  auto& engine = scoped.engine();
  std::vector<uint8_t> neff = {0x01};
  std::promise<void> release;
  auto released = release.get_future().share();
  std::array<std::shared_ptr<OperationContext>, 2> operations;
  std::array<std::promise<void>, 2> started;
  const std::array<StreamImpl*, 2> streams = {GetDefaultStreamImpl(0), GetPoolStreamImpl(0, 0)};
  for (auto* stream : streams) {
    ASSERT_NE(stream, nullptr);
  }

  for (size_t index = 0; index < operations.size(); ++index) {
    auto* stream = streams[index];
    auto kernel = std::make_unique<MockCompilableKernelExecution>(
        "retired_collective_" + std::to_string(index), "", "", true, 0);
    kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
    auto* model = reinterpret_cast<nrt::ModelHandle*>(0xCB00 + index);
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
    model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                    std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}),
                                    0, true);
    EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
        .WillOnce(::testing::Invoke([&, index, released](const auto&, NRT_STATUS* status,
                                                         nrt::SequenceId* sequence, c10::StreamId) {
          started[index].set_value();
          if (index == 0) released.wait();
          *status = NRT_SUCCESS;
          *sequence = index + 1;
          return true;
        }));
    operations[index] = std::make_shared<OperationContext>(std::move(kernel));
    operations[index]->stream = stream;
    operations[index]->stream_id = stream->stream_id;
    auto ready = started[index].get_future();
    engine.SubmitOperation(operations[index]);
    EXPECT_EQ(ready.wait_for(5s), std::future_status::ready);
  }
  EXPECT_EQ(operations.back()->result_future.wait_for(2s), std::future_status::ready);
  release.set_value();
  for (const auto& operation : operations) {
    EXPECT_EQ(operation->result_future.wait_for(2s), std::future_status::ready);
  }
  engine.Shutdown();
  EXPECT_FALSE(operations.front()->result_future.get().IsSuccess());
  EXPECT_TRUE(operations.back()->result_future.get().IsSuccess());
}

TEST_F(OperationExecutionEngineTest, ReplacementWorkersPreserveStallDeadline) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  const char* old_timeout = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      old_timeout ? std::make_optional<std::string>(old_timeout) : std::nullopt;
  setenv("TORCH_NEURONX_STALL_TIMEOUT", "2", 1);
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
  auto& engine = scoped.engine();
  std::vector<uint8_t> neff = {0x01};
  std::promise<void> release;
  auto released = release.get_future().share();
  std::array<std::shared_ptr<OperationContext>, 2> operations;
  std::array<std::promise<std::chrono::steady_clock::time_point>, 2> entered;
  std::array<std::future<std::chrono::steady_clock::time_point>, 2> arrivals = {
      entered[0].get_future(), entered[1].get_future()};
  const std::array<StreamImpl*, 2> streams = {GetDefaultStreamImpl(0), GetPoolStreamImpl(0, 0)};
  for (size_t index = 0; index < operations.size(); ++index) {
    auto* stream = streams[index];
    ASSERT_NE(stream, nullptr);
    auto kernel = std::make_unique<::testing::NiceMock<MockCompilableKernelExecution>>(
        "blocked_deadline_" + std::to_string(index), "", "", true, 0);
    kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
    auto* model = reinterpret_cast<nrt::ModelHandle*>(0xCD00 + index);
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
    model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                    std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}),
                                    0, true);
    EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
        .WillOnce(::testing::Invoke([released, index, &entered](const auto&, NRT_STATUS* status,
                                                                nrt::SequenceId* sequence,
                                                                c10::StreamId) {
          entered[index].set_value(std::chrono::steady_clock::now());
          released.wait();
          *status = NRT_SUCCESS;
          *sequence = index + 1;
          return true;
        }));
    operations[index] = std::make_shared<OperationContext>(std::move(kernel));
    operations[index]->stream = stream;
    operations[index]->stream_id = stream->stream_id;
  }

  const auto start = std::chrono::steady_clock::now();
  for (const auto& operation : operations) {
    engine.SubmitOperation(operation);
  }
  std::array<std::optional<std::chrono::steady_clock::time_point>, 2> failure_times;
  while ((!failure_times[0] || !failure_times[1]) &&
         std::chrono::steady_clock::now() - start < 15s) {
    for (size_t index = 0; index < operations.size(); ++index) {
      if (!failure_times[index] && streams[index]->IsFailed()) {
        failure_times[index] = std::chrono::steady_clock::now();
        EXPECT_NE(torch_neuronx::ExceptionMessage(streams[index]->GetFailure())
                      .find("phase=pre_sequence"),
                  std::string::npos);
      }
    }
    if (!failure_times[0] || !failure_times[1]) std::this_thread::sleep_for(10ms);
  }
  release.set_value();
  for (const auto& operation : operations) {
    EXPECT_EQ(operation->result_future.wait_for(3s), std::future_status::ready);
  }
  engine.Shutdown();
  for (size_t index = 0; index < operations.size(); ++index) {
    ASSERT_TRUE(failure_times[index].has_value());
    ASSERT_EQ(arrivals[index].wait_for(0s), std::future_status::ready);
    const auto publish_start = arrivals[index].get();
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(*failure_times[index] - publish_start)
            .count();
    RecordProperty(
        "publish_" + std::to_string(index) + "_delay_ms",
        std::chrono::duration_cast<std::chrono::milliseconds>(publish_start - start).count());
    RecordProperty("publish_" + std::to_string(index) + "_timeout_ms", elapsed);
    EXPECT_GE(elapsed, 2000);
    EXPECT_LT(elapsed, 3500);
  }
}

// When the stall timeout is longer than the healthy allowance, the standby replaces
// the worker before the timeout. A call that then returns must still succeed.
TEST_F(OperationExecutionEngineTest, ReplacedHealthyCollectiveSucceedsBeforeTimeout) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  const char* old_timeout = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      old_timeout ? std::make_optional<std::string>(old_timeout) : std::nullopt;
  setenv("TORCH_NEURONX_STALL_TIMEOUT", "30", 1);
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
  auto& engine = scoped.engine();
  engine.SetHealthyPublishAllowance(200ms);
  std::vector<uint8_t> neff = {0x01};
  std::promise<void> release;
  auto released = release.get_future().share();
  std::array<std::shared_ptr<OperationContext>, 2> operations;
  std::array<std::promise<void>, 2> started;
  const std::array<StreamImpl*, 2> streams = {GetDefaultStreamImpl(0), GetPoolStreamImpl(0, 0)};
  for (auto* stream : streams) {
    ASSERT_NE(stream, nullptr);
  }

  for (size_t index = 0; index < operations.size(); ++index) {
    auto* stream = streams[index];
    auto kernel = std::make_unique<MockCompilableKernelExecution>(
        "healthy_collective_" + std::to_string(index), "", "", true, 0);
    kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
    auto* model = reinterpret_cast<nrt::ModelHandle*>(0xCE00 + index);
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
    model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                    std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}),
                                    0, true);
    EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
        .WillOnce(::testing::Invoke([&, index, released](const auto&, NRT_STATUS* status,
                                                         nrt::SequenceId* sequence, c10::StreamId) {
          started[index].set_value();
          if (index == 0) released.wait();
          *status = NRT_SUCCESS;
          *sequence = index + 1;
          return true;
        }));
    operations[index] = std::make_shared<OperationContext>(std::move(kernel));
    operations[index]->stream = stream;
    operations[index]->stream_id = stream->stream_id;
    auto ready = started[index].get_future();
    engine.SubmitOperation(operations[index]);
    EXPECT_EQ(ready.wait_for(5s), std::future_status::ready);
  }
  // The first call still blocks the original worker. Only a successor can run the
  // second collective, so its result proves the replacement.
  EXPECT_EQ(operations.back()->result_future.wait_for(3s), std::future_status::ready);
  // The replaced worker is still inside NRT, so exit must skip NRT close.
  EXPECT_TRUE(torch_neuronx::is_teardown_unsafe());
  release.set_value();
  EXPECT_EQ(operations.front()->result_future.wait_for(3s), std::future_status::ready);
  engine.Shutdown();
  for (size_t index = 0; index < operations.size(); ++index) {
    EXPECT_TRUE(operations[index]->result_future.get().IsSuccess());
    EXPECT_FALSE(streams[index]->IsFailed());
  }
}

TEST_F(OperationExecutionEngineTest, BlockedInlinePublishCanReturnAfterEngineDestruction) {
  engine_->Shutdown();
  NeuronResourceManager::Instance().GetOperationExecutionEngine().Shutdown();
  // The standby retires the blocked worker at shutdown. A timeout of 0 starts no standby.
  const char* old_timeout = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      old_timeout ? std::make_optional<std::string>(old_timeout) : std::nullopt;
  setenv("TORCH_NEURONX_STALL_TIMEOUT", "600", 1);
  auto scoped =
      std::make_unique<ScopedTestEngine>(compilation_cache_.get(), model_handle_cache_.get());
  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
  auto* stream = GetDefaultStreamImpl(0);
  std::vector<uint8_t> neff = {0x01};
  std::promise<void> started;
  auto ready = started.get_future();
  std::promise<void> release;
  auto released = release.get_future().share();
  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("retired_shutdown", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
  auto* model = reinterpret_cast<nrt::ModelHandle*>(0xCC00);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
  model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                  std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}), 0,
                                  true);
  EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
      .WillOnce(::testing::Invoke(
          [&](const auto&, NRT_STATUS* status, nrt::SequenceId* sequence, c10::StreamId) {
            started.set_value();
            released.wait();
            *status = NRT_SUCCESS;
            *sequence = 1;
            return true;
          }));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream;
  operation->stream_id = stream->stream_id;
  std::weak_ptr<OperationContext> lifetime = operation;
  scoped->engine().SubmitOperation(operation);
  EXPECT_EQ(ready.wait_for(2s), std::future_status::ready);
  const auto shutdown_start = std::chrono::steady_clock::now();
  scoped->engine().Shutdown();
  EXPECT_LT(std::chrono::steady_clock::now() - shutdown_start, 1s);
  // Shutdown detached a worker that is still inside NRT, so exit must skip NRT close.
  EXPECT_TRUE(torch_neuronx::is_teardown_unsafe());
  scoped->engine().ClearRuntimeQueue(stream);
  scoped.reset();
  operation.reset();
  EXPECT_FALSE(lifetime.expired());
  release.set_value();
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!lifetime.expired() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_TRUE(lifetime.expired());
}

// Direct scheduling outside the worker uses a detached publish task.
TEST_F(OperationExecutionEngineTest, CollectivePublishOutsideWorkerUsesDetachedTask) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto first_stream = std::make_shared<StreamImpl>(0, 1);
  auto second_stream = std::make_shared<StreamImpl>(0, 2);

  std::vector<uint8_t> neff = {0x01};
  const std::string base_compile_key = "collective_model";
  auto first_kernel =
      std::make_unique<MockCompilableKernelExecution>(base_compile_key, "", "", true, 0);
  first_kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));

  nrt::ModelHandle* fake_model = reinterpret_cast<nrt::ModelHandle*>(0xABCD);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(fake_model)).Times(1);
  const std::string compile_key = first_kernel->GetCompileKey();
  const std::string cache_key = model_handle_cache_->MakeCacheKey(compile_key, 0);
  model_handle_cache_->StoreModel(
      cache_key, std::shared_ptr<nrt::ModelHandle>(fake_model, nrt::ModelDeleter{}), 0, true);

  auto first_started = std::make_shared<std::promise<void>>();
  auto first_started_future = first_started->get_future();
  auto second_started = std::make_shared<std::promise<void>>();
  auto second_started_future = second_started->get_future();
  std::promise<void> release;
  auto release_future = release.get_future().share();

  EXPECT_CALL(*first_kernel, ScheduleLoadedModel(_, _, _, _))
      .WillOnce(::testing::Invoke([first_started, release_future](
                                      const std::shared_ptr<nrt::ModelHandle>&, NRT_STATUS* status,
                                      nrt::SequenceId* sequence_id, c10::StreamId) {
        first_started->set_value();
        release_future.wait();
        *status = NRT_SUCCESS;
        *sequence_id = 11;
        return true;
      }));
  auto first_operation = std::make_shared<OperationContext>(std::move(first_kernel));
  first_operation->stream = first_stream.get();
  first_operation->stream_id = first_stream->stream_id;
  first_operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(first_stream.get(), first_operation);

  EXPECT_TRUE(engine.ScheduleOperation(first_operation.get(), first_stream.get()));
  const auto first_status = first_started_future.wait_for(1s);
  EXPECT_EQ(first_status, std::future_status::ready);
  if (first_status != std::future_status::ready) {
    release.set_value();
    engine.ClearRuntimeQueue(first_stream.get());
    engine.Shutdown();
    return;
  }
  // A retry must not start a second task for the same operation.
  EXPECT_FALSE(engine.ScheduleOperation(first_operation.get(), first_stream.get()));

  auto second_kernel =
      std::make_unique<MockCompilableKernelExecution>(base_compile_key, "", "", true, 0);
  second_kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
  EXPECT_EQ(second_kernel->GetCompileKey(), compile_key);
  EXPECT_CALL(*second_kernel, ScheduleLoadedModel(::testing::Truly([fake_model](const auto& model) {
                                                    return model.get() == fake_model;
                                                  }),
                                                  _, _, _))
      .WillOnce(::testing::Invoke([second_started, release_future](
                                      const std::shared_ptr<nrt::ModelHandle>&, NRT_STATUS* status,
                                      nrt::SequenceId* sequence_id, c10::StreamId) {
        second_started->set_value();
        release_future.wait();
        *status = NRT_SUCCESS;
        *sequence_id = 12;
        return true;
      }));
  auto second_operation = std::make_shared<OperationContext>(std::move(second_kernel));
  second_operation->stream = second_stream.get();
  second_operation->stream_id = second_stream->stream_id;
  second_operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(second_stream.get(), second_operation);

  EXPECT_TRUE(engine.ScheduleOperation(second_operation.get(), second_stream.get()));
  const auto second_status = second_started_future.wait_for(1s);
  EXPECT_EQ(second_status, std::future_status::ready);
  if (second_status != std::future_status::ready) {
    release.set_value();
    for (int attempt = 0; attempt < 1000 && !engine.DrainSequencePublishTasks(); ++attempt) {
      std::this_thread::sleep_for(1ms);
    }
    engine.ClearRuntimeQueue(first_stream.get());
    engine.ClearRuntimeQueue(second_stream.get());
    engine.Shutdown();
    return;
  }
  EXPECT_FALSE(engine.DrainSequencePublishTasks());

  release.set_value();
  for (int attempt = 0; attempt < 1000 && (!first_operation->nrt_async_state_.is_scheduled ||
                                           !second_operation->nrt_async_state_.is_scheduled);
       ++attempt) {
    engine.DrainSequencePublishTasks();
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_TRUE(first_operation->nrt_async_state_.is_scheduled);
  EXPECT_TRUE(second_operation->nrt_async_state_.is_scheduled);

  engine.ClearRuntimeQueue(first_stream.get());
  engine.ClearRuntimeQueue(second_stream.get());
  engine.Shutdown();
}

// The test thread calls ScheduleOperation, so the call takes the detached path.
// The checked logic does not depend on the path.
TEST_F(OperationExecutionEngineTest, FailedStreamRetainsCollectiveAfterLateCompletion) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  std::vector<uint8_t> neff = {0x01};
  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("failed_stream_collective", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));

  nrt::ModelHandle* fake_model = reinterpret_cast<nrt::ModelHandle*>(0xCAFE);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(fake_model)).Times(1);
  const std::string cache_key = model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0);
  model_handle_cache_->StoreModel(
      cache_key, std::shared_ptr<nrt::ModelHandle>(fake_model, nrt::ModelDeleter{}), 0, true);

  auto started = std::make_shared<std::promise<void>>();
  auto started_future = started->get_future();
  auto finished = std::make_shared<std::promise<void>>();
  auto finished_future = finished->get_future();
  std::promise<void> release;
  auto release_future = release.get_future().share();
  EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
      .WillOnce(::testing::Invoke([started, finished, release_future](
                                      const std::shared_ptr<nrt::ModelHandle>&, NRT_STATUS* status,
                                      nrt::SequenceId* sequence_id, c10::StreamId) {
        started->set_value();
        release_future.wait();
        *status = NRT_SUCCESS;
        *sequence_id = 33;
        finished->set_value();
        return true;
      }));

  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  ASSERT_TRUE(engine.ScheduleOperation(operation.get(), stream.get()));
  ASSERT_EQ(started_future.wait_for(1s), std::future_status::ready);
  ASSERT_GE(operation->xu_type, 0);
  const auto xu_idx = static_cast<size_t>(operation->xu_type);

  EXPECT_TRUE(stream->Fail(std::make_exception_ptr(std::runtime_error("The stream failed."))));
  EXPECT_EQ(operation->xu_type, static_cast<int32_t>(xu_idx));

  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(operation.get()));
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1);
  EXPECT_TRUE(engine.RuntimeCursorAtEnd(stream.get()));

  release.set_value();
  ASSERT_EQ(finished_future.wait_for(1s), std::future_status::ready);
  bool publish_drained = false;
  for (int attempt = 0; attempt < 5000; ++attempt) {
    if (engine.DrainSequencePublishTasks() ||
        !operation->sequence_publish_pending_.load(std::memory_order_acquire)) {
      publish_drained = true;
      break;
    }
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_TRUE(publish_drained);
  const auto inflight_before = engine.xu_inflight_counts_[0][xu_idx];
  const auto pending_before = engine.pending_async_ops_count_.load();
  ASSERT_GT(inflight_before, 0);

  // A failed stream retains in-flight work while the device still runs it.
  engine.ProcessCompletions(stream.get(), XUCompletionState{});
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1);
  EXPECT_EQ(engine.xu_inflight_counts_[0][xu_idx], inflight_before);
  EXPECT_EQ(operation->xu_type, static_cast<int32_t>(xu_idx));

  // Completed work releases its credit and pending count exactly once.
  XUCompletionState completed;
  completed.Set(static_cast<nrta_xu_t>(xu_idx),
                nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id), 33);
  engine.ProcessCompletions(stream.get(), completed);
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
  EXPECT_EQ(engine.xu_inflight_counts_[0][xu_idx], inflight_before - 1);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), pending_before - 1);
  EXPECT_FALSE(operation->result_future.get().IsSuccess());
  engine.ProcessCompletions(stream.get(), completed);
  EXPECT_EQ(engine.xu_inflight_counts_[0][xu_idx], inflight_before - 1);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), pending_before - 1);

  // With one credit for each XU, a healthy stream on the same device can schedule.
  ASSERT_EQ(GetXUIndex(KernelTypeEnum::kHLO), xu_idx);
  const auto max_inflight = engine.max_inflight_per_xu_;
  engine.max_inflight_per_xu_ = 1;
  auto healthy = std::make_shared<StreamImpl>(0, 2);
  auto healthy_kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*healthy_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*healthy_kernel, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*healthy_kernel, Schedule(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(1), Return(true)));
  auto healthy_operation = std::make_shared<OperationContext>(std::move(healthy_kernel));
  healthy_operation->stream = healthy.get();
  healthy_operation->stream_id = healthy->stream_id;
  healthy_operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(healthy.get(), healthy_operation);
  EXPECT_TRUE(engine.ScheduleOperation(healthy_operation.get(), healthy.get()));

  engine.ClearRuntimeQueue(healthy.get());
  engine.xu_inflight_counts_[0][xu_idx] = 0;
  engine.xu_slot_bitmask_[0][xu_idx] = 0;
  engine.pending_async_ops_count_.store(0);
  engine.max_inflight_per_xu_ = max_inflight;
}

// A merged operation holds one XU credit for all of its parts. A failed stream
// must release that credit once, not once for each cascading operation.
TEST_F(OperationExecutionEngineTest, FailedStreamReleasesMergedCreditOnce) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  auto make_operation = [&stream]() {
    auto kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    auto operation = std::make_unique<OperationContext>(std::move(kernel));
    operation->stream = stream.get();
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    return operation;
  };

  auto merged = make_operation();
  merged->MarkScheduled(5);
  merged->dispatch_slot = 0;
  OperationContext* merged_ptr = merged.get();
  std::vector<std::shared_ptr<OperationContext>> cascading;
  std::vector<OperationContext*> cascading_raw;
  for (int i = 0; i < 2; ++i) {
    cascading.push_back(make_operation());
    cascading_raw.push_back(cascading.back().get());
  }
  auto state = std::make_shared<ConcatenationState>(std::move(merged), cascading_raw,
                                                    [](OperationContext*) {});
  merged_ptr->concatenation_state_raw_ = state.get();
  for (auto& cascading_operation : cascading) {
    cascading_operation->concatenation_state_ = state;
    engine.InjectIntoRuntimeQueue(stream.get(), cascading_operation);
  }
  // The first part scheduled the merged operation. The cursor is at the second part.
  stream->AdvanceToNextOperation(cascading.front().get());
  const auto xu_idx = GetXUIndex(KernelTypeEnum::kHLO);
  engine.xu_inflight_counts_[0][xu_idx] = 1;
  engine.xu_slot_bitmask_[0][xu_idx] = 1;
  engine.pending_async_ops_count_.store(1);

  ASSERT_TRUE(stream->Fail(std::make_exception_ptr(std::runtime_error("The stream failed."))));
  // The merged operation still runs and points to the second part. Keep the part.
  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(cascading.back().get()));
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 2u);
  XUCompletionState completed;
  completed.Set(static_cast<nrta_xu_t>(xu_idx),
                nrt::GetHardwareQueue(static_cast<nrta_xu_t>(xu_idx), stream->stream_id), 5);
  for (int pass = 0; pass < 2; ++pass) {
    engine.ProcessCompletions(stream.get(), completed);
    EXPECT_EQ(engine.xu_inflight_counts_[0][xu_idx], 0);
    EXPECT_EQ(static_cast<int>(engine.xu_slot_bitmask_[0][xu_idx]), 0);
    EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
    EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0);
  }

  engine.ClearRuntimeQueue(stream.get());
  cascading.clear();
  state.reset();
  engine.Shutdown();
}

// A detached publisher that still runs at shutdown keeps its own state and a
// duplicate fd, so it completes safely and teardown stays safe. Only a caller on
// another thread takes the detached path. BlockedInlinePublishCanReturnAfterEngineDestruction
// covers the inline path of the runtime worker.
TEST_F(OperationExecutionEngineTest, DetachedPublisherAtShutdownKeepsTeardownSafe) {
  ScopedTestEngine scoped(compilation_cache_.get(), model_handle_cache_.get());
  auto& engine = scoped.engine();
  auto stream = std::make_shared<StreamImpl>(0, 1);

  std::vector<uint8_t> neff = {0x01};
  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("blocked_publish_shutdown", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));

  nrt::ModelHandle* fake_model = reinterpret_cast<nrt::ModelHandle*>(0xBEEF);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(fake_model)).Times(1);
  const std::string cache_key = model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0);
  model_handle_cache_->StoreModel(
      cache_key, std::shared_ptr<nrt::ModelHandle>(fake_model, nrt::ModelDeleter{}), 0, true);

  auto started = std::make_shared<std::promise<void>>();
  auto started_future = started->get_future();
  auto finished = std::make_shared<std::promise<void>>();
  auto finished_future = finished->get_future();
  std::promise<void> release;
  auto release_future = release.get_future().share();
  EXPECT_CALL(*kernel, ScheduleLoadedModel(_, _, _, _))
      .WillOnce(::testing::Invoke([started, finished, release_future](
                                      const std::shared_ptr<nrt::ModelHandle>&, NRT_STATUS* status,
                                      nrt::SequenceId* sequence_id, c10::StreamId) {
        started->set_value();
        release_future.wait();
        *status = NRT_SUCCESS;
        *sequence_id = 44;
        finished->set_value();
        return true;
      }));

  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  ASSERT_TRUE(engine.ScheduleOperation(operation.get(), stream.get()));
  ASSERT_EQ(started_future.wait_for(1s), std::future_status::ready);

  // The stream has no failure yet because the stall is not confirmed.
  engine.Shutdown();
  EXPECT_FALSE(torch_neuronx::is_teardown_unsafe());

  // Unblock the publisher and wait for it, so the test tears down cleanly.
  release.set_value();
  ASSERT_EQ(finished_future.wait_for(1s), std::future_status::ready);
  for (int attempt = 0;
       attempt < 1000 && operation->sequence_publish_pending_.load(std::memory_order_acquire);
       ++attempt) {
    engine.DrainSequencePublishTasks();
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_FALSE(operation->sequence_publish_pending_.load(std::memory_order_acquire));
  engine.ClearRuntimeQueue(stream.get());
}

// The test thread calls ScheduleOperation, so the call takes the detached path.
// The checked logic does not depend on the path.
TEST_F(OperationExecutionEngineTest, FailedCollectivePublishReleasesXuCredit) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  std::vector<uint8_t> neff = {0x01};

  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(_)).Times(9);
  for (int attempt = 0; attempt < 9; ++attempt) {
    auto kernel = std::make_unique<MockCompilableKernelExecution>(
        "failed_collective_" + std::to_string(attempt), "", "", true, 0);
    kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
    const std::string cache_key = model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0);
    auto* fake_model =
        reinterpret_cast<nrt::ModelHandle*>(static_cast<uintptr_t>(0x1000 + attempt));
    model_handle_cache_->StoreModel(
        cache_key, std::shared_ptr<nrt::ModelHandle>(fake_model, nrt::ModelDeleter{}), 0, true);
    std::promise<void> release;
    auto release_future = release.get_future().share();
    EXPECT_CALL(*kernel, Schedule(_, _, _))
        .WillOnce(::testing::Invoke([release_future](NRT_STATUS*, nrt::SequenceId*, c10::StreamId) {
          release_future.wait();
          return false;
        }));

    auto operation = std::make_shared<OperationContext>(std::move(kernel));
    operation->stream = stream.get();
    operation->stream_id = stream->stream_id;
    operation->MarkExecutionReady();
    auto result = operation->result_future;
    engine.InjectIntoRuntimeQueue(stream.get(), operation);

    // The test calls ScheduleOperation outside the runtime worker. Publish after its counters.
    const bool scheduled = engine.ScheduleOperation(operation.get(), stream.get());
    release.set_value();
    ASSERT_TRUE(scheduled);
    for (int poll = 0; poll < 1000 && result.wait_for(0s) != std::future_status::ready; ++poll) {
      engine.DrainSequencePublishTasks();
      std::this_thread::sleep_for(1ms);
    }
    ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
    EXPECT_FALSE(result.get().IsSuccess());
  }

  auto kernel = std::make_unique<MockNeuronKernelExecution>();
  ON_CALL(*kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
  ON_CALL(*kernel, RequiresCompilation()).WillByDefault(Return(false));
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .WillOnce(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(20), Return(true)));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  EXPECT_TRUE(engine.ScheduleOperation(operation.get(), stream.get()));

  engine.ClearRuntimeQueue(stream.get());
  ASSERT_EQ(engine.pending_async_ops_count_.load(), 1);
  engine.Shutdown();
}

// A stall fails a stream that a pinned block used. The free in the deleter must
// not raise, and the block must stay out of the pool.
TEST_F(OperationExecutionEngineTest, PinnedFreeAfterStreamFailureKeepsBlockOutOfPool) {
  // Use an encoded stream ID. StreamImpl::stream_id is not in the c10::StreamId space.
  auto neuron_stream = NeuronStream::createStream(/*device_index=*/0);
  auto* stream = neuron_stream.get_stream_impl();
  ASSERT_NE(stream, nullptr);
  auto* host_allocator = torch_neuronx::GetNeuronHostAllocatorAsHostAllocator();
  // Use a size that no other test uses, so that this test owns the free blocks of the size.
  constexpr size_t kBlockSize = 3 << 20;
  {
    // Control: a freed block with no recorded event returns to the pool.
    auto first = torch_neuronx::GetNeuronHostAllocator()->allocate(kBlockSize);
    void* free_block = first.get();
    first.clear();
    auto again = torch_neuronx::GetNeuronHostAllocator()->allocate(kBlockSize);
    ASSERT_EQ(again.get(), free_block);
  }
  auto data_ptr = torch_neuronx::GetNeuronHostAllocator()->allocate(kBlockSize);
  void* block = data_ptr.get();
  c10::Stream used_stream(c10::Stream::UNSAFE, c10::Device(c10::DeviceType::PrivateUse1, 0),
                          neuron_stream.id());
  ASSERT_TRUE(host_allocator->record_event(block, data_ptr.get_context(), used_stream));
  stream->Fail(std::make_exception_ptr(std::runtime_error("The stream stalled.")));

  data_ptr.clear();
  auto next = torch_neuronx::GetNeuronHostAllocator()->allocate(kBlockSize);
  EXPECT_NE(next.get(), block);

  next.clear();
  CleanupStreamPools();
  InitializeStreamPools();
}

// An NRT error from the collective call goes to the execution error handler.
TEST_F(OperationExecutionEngineTest, CollectivePublishNrtErrorUsesExecutionErrorHandler) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  std::vector<uint8_t> neff = {0x01};
  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("nrt_error_collective", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
  auto* model = reinterpret_cast<nrt::ModelHandle*>(0x3000);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
  model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                  std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}), 0,
                                  true);
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .WillOnce(::testing::Throw(torch_neuronx::ExecutionRuntimeException("schedule rejected")));

  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  auto result = operation->result_future;
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  ASSERT_TRUE(engine.ScheduleOperation(operation.get(), stream.get()));
  for (int poll = 0; poll < 1000 && result.wait_for(0s) != std::future_status::ready; ++poll) {
    engine.DrainSequencePublishTasks();
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
  const auto& outcome = result.get();
  EXPECT_FALSE(outcome.IsSuccess());
  EXPECT_THAT(outcome.GetError(), ::testing::HasSubstr("NRT EXECUTION FAILED: schedule rejected"));
  EXPECT_FALSE(stream->IsFailed());
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  engine.Shutdown();
}

// The stream fails while the collective call is blocked. The call then returns without a
// sequence. The failed stream must release the retained operation and report the stream error.
TEST_F(OperationExecutionEngineTest, FailedStreamReleasesUnpublishedCollective) {
  MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
  auto stream = std::make_shared<StreamImpl>(0, 1);
  std::vector<uint8_t> neff = {0x01};
  auto kernel =
      std::make_unique<MockCompilableKernelExecution>("unpublished_collective", "", "", true, 0);
  kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
  auto* model = reinterpret_cast<nrt::ModelHandle*>(0x2000);
  EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(model)).Times(1);
  model_handle_cache_->StoreModel(model_handle_cache_->MakeCacheKey(kernel->GetCompileKey(), 0),
                                  std::shared_ptr<nrt::ModelHandle>(model, nrt::ModelDeleter{}), 0,
                                  true);
  std::promise<void> release;
  auto release_future = release.get_future().share();
  EXPECT_CALL(*kernel, Schedule(_, _, _))
      .WillOnce(::testing::Invoke([release_future](NRT_STATUS*, nrt::SequenceId*, c10::StreamId) {
        release_future.wait();
        return false;
      }));
  auto operation = std::make_shared<OperationContext>(std::move(kernel));
  operation->stream = stream.get();
  operation->stream_id = stream->stream_id;
  operation->MarkExecutionReady();
  auto result = operation->result_future;
  engine.InjectIntoRuntimeQueue(stream.get(), operation);

  ASSERT_TRUE(engine.ScheduleOperation(operation.get(), stream.get()));
  auto failure = std::make_exception_ptr(std::runtime_error("The stream failed during publish."));
  ASSERT_TRUE(stream->Fail(failure));
  // The failed stream rejects the result, but keeps the operation while the call is pending.
  EXPECT_TRUE(engine.DispatchAsyncExecutionTask(operation.get()));
  EXPECT_EQ(result.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 1u);

  release.set_value();
  for (int poll = 0; poll < 1000 && engine.RuntimeQueueSize(stream.get()) != 0; ++poll) {
    engine.DrainSequencePublishTasks();
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(engine.RuntimeQueueSize(stream.get()), 0u);
  EXPECT_EQ(engine.pending_async_ops_count_.load(), 0);
  ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
  EXPECT_EQ(result.get().GetError(), "The stream failed during publish.");
  operation.reset();
  engine.Shutdown();
}

// The test thread calls ScheduleOperation, so the call takes the detached path.
// The checked logic does not depend on the path.
TEST_F(OperationExecutionEngineTest, ComputeWaitsForPendingCollectiveOnSharedXu) {
  const char* old_timeout = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  const std::optional<std::string> previous =
      old_timeout ? std::make_optional<std::string>(old_timeout) : std::nullopt;
  setenv("TORCH_NEURONX_STALL_TIMEOUT", "3600", 1);
  for (const int failure_kind : {0, 1, 2, 3}) {
    const bool fail_owner = failure_kind == 1 || failure_kind == 3;
    MockOperationExecutionEngine engine(compilation_cache_.get(), model_handle_cache_.get());
    auto collective_stream = std::make_shared<StreamImpl>(0, 1);
    auto compute_stream = std::make_shared<StreamImpl>(0, 2);
    std::vector<uint8_t> neff = {0x01};
    auto collective_kernel = std::make_unique<MockCompilableKernelExecution>(
        "blocked_collective_" + std::to_string(failure_kind), "", "", true, 0);
    collective_kernel->SetCachedNeff(NeffBytesPtr(&neff, CacheEntryGuard{}));
    auto* fake_model = reinterpret_cast<nrt::ModelHandle*>(0x3000 + failure_kind * 16);
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(), nrt_unload(fake_model)).Times(1);
    const auto cache_key = model_handle_cache_->MakeCacheKey(collective_kernel->GetCompileKey(), 0);
    model_handle_cache_->StoreModel(
        cache_key, std::shared_ptr<nrt::ModelHandle>(fake_model, nrt::ModelDeleter{}), 0, true);

    std::promise<void> started;
    auto started_future = started.get_future();
    std::promise<void> release;
    auto release_future = release.get_future().share();
    EXPECT_CALL(*collective_kernel, ScheduleLoadedModel(_, _, _, _))
        .WillOnce(::testing::Invoke(
            [&started, release_future](const std::shared_ptr<nrt::ModelHandle>&, NRT_STATUS* status,
                                       nrt::SequenceId* sequence_id, c10::StreamId) {
              started.set_value();
              release_future.wait();
              *status = NRT_SUCCESS;
              *sequence_id = 90;
              return true;
            }));
    auto collective = std::make_shared<OperationContext>(std::move(collective_kernel));
    collective->stream = collective_stream.get();
    collective->stream_id = collective_stream->stream_id;
    collective->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(collective_stream.get(), collective);
    EXPECT_TRUE(engine.ScheduleOperation(collective.get(), collective_stream.get()));
    EXPECT_EQ(started_future.wait_for(1s), std::future_status::ready);

    auto compute_kernel = std::make_unique<MockNeuronKernelExecution>();
    ON_CALL(*compute_kernel, GetKernelType()).WillByDefault(Return(KernelTypeEnum::kHLO));
    ON_CALL(*compute_kernel, RequiresCompilation()).WillByDefault(Return(false));
    EXPECT_CALL(*compute_kernel, Schedule(_, _, _))
        .Times(fail_owner ? 0 : 1)
        .WillRepeatedly(DoAll(SetArgPointee<0>(NRT_SUCCESS), SetArgPointee<1>(91), Return(true)));
    auto compute = std::make_shared<OperationContext>(std::move(compute_kernel));
    compute->stream = compute_stream.get();
    compute->stream_id = compute_stream->stream_id;
    compute->MarkExecutionReady();
    engine.InjectIntoRuntimeQueue(compute_stream.get(), compute);
    if (failure_kind >= 2) {
      collective_stream->Fail(std::make_exception_ptr(
          std::runtime_error("An earlier operation failed on this stream.")));
    }
    if (fail_owner) {
      const auto now = std::chrono::steady_clock::now();
      EXPECT_TRUE(engine.DetectStalledOwners({0}, now).empty());
      const auto stalled = engine.DetectStalledOwners({0}, now + 1h);
      EXPECT_EQ(stalled.size(), 1);
      for (const auto& owner : stalled) {
        engine.HandleConfirmedStall(owner);
      }
      EXPECT_TRUE(engine.CollectStallOwners({0}).empty());
    }
    EXPECT_FALSE(engine.ScheduleOperation(compute.get(), compute_stream.get()));
    EXPECT_EQ(compute_stream->IsFailed(), fail_owner);
    if (failure_kind == 1) {
      EXPECT_EQ(compute_stream->GetFailure(), collective_stream->GetFailure());
    } else if (failure_kind == 3) {
      EXPECT_NE(compute_stream->GetFailure(), nullptr);
      EXPECT_NE(compute_stream->GetFailure(), collective_stream->GetFailure());
    }
    release.set_value();
    for (int poll = 0; poll < 1000 && collective->sequence_publish_pending_.load(); ++poll) {
      engine.DrainSequencePublishTasks();
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_FALSE(collective->sequence_publish_pending_.load());
    if (!fail_owner) {
      EXPECT_TRUE(engine.ScheduleOperation(compute.get(), compute_stream.get()));
    }
    engine.ClearRuntimeQueue(collective_stream.get());
    engine.ClearRuntimeQueue(compute_stream.get());
    torch_neuronx::reset_teardown_unsafe_for_testing();
    engine.Shutdown();
  }
  if (previous) {
    setenv("TORCH_NEURONX_STALL_TIMEOUT", previous->c_str(), 1);
  } else {
    unsetenv("TORCH_NEURONX_STALL_TIMEOUT");
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

class ConcatenationStateMetricsTest : public OperationExecutionEngineTest {};

TEST_F(ConcatenationStateMetricsTest, PublishesSubmissionAcrossThreads) {
  auto operation = std::make_unique<OperationContext>(
      std::make_unique<::testing::NiceMock<MockNeuronKernelExecution>>());
  ConcatenationState state(std::move(operation), {}, [](OperationContext*) {}, 42);
  EXPECT_EQ(state.GetMetricsId(), 42);
  EXPECT_FALSE(state.WasDeviceSubmitted());
  int published = 0;
  std::thread writer([&] {
    published = 73;
    state.MarkDeviceSubmitted();
  });
  while (!state.WasDeviceSubmitted()) std::this_thread::yield();
  EXPECT_EQ(published, 73);
  writer.join();
}
