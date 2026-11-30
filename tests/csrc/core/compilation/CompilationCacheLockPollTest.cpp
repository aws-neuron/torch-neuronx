#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

#include "tests/csrc/mocks/MockNRT.h"
#include "tests/csrc/mocks/MockNeuronDevice.h"
#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/cache/FileLock.h"
#include "torch_neuronx/csrc/core/cache/PersistentCacheBackend.h"
#include "torch_neuronx/csrc/core/compilation/CompilationCache.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
#include "torch_neuronx/csrc/core/utils/TempDirectory.h"

namespace at::neuron {

class CompilationCacheTestPeer {
 public:
  static std::filesystem::path LockPath(const CompilationCache& cache,
                                        const std::string& persistent_key) {
    return cache.GetLockPath(persistent_key);
  }

  static void SetNeffReadFallback(CompilationCache& cache,
                                  PersistentCacheBackend::ReadFallback fallback) {
    cache.persistent_cache_->SetReadFallback(std::move(fallback));
  }

  static bool IsPending(const CompilationCache& cache, const std::string& cache_key) {
    std::shared_lock<std::shared_mutex> lock(cache.cache_mutex_);
    return cache.pending_compilations_.count(cache_key) > 0;
  }
};

namespace {

// This time lets a waiter get to the file lock and check the cache many times.
constexpr std::chrono::milliseconds kHoldTime(300);
constexpr std::chrono::seconds kWaitLimit(10);

size_t LockWaitSamples() {
  auto* metric = metrics::NeuronMetricsArena::Get()->GetMetric("CompilationCache.LockWaitTime");
  return metric != nullptr ? metric->TotalSamples() : 0;
}

// A kernel with HLO bytes, so CompilationCache gives it a persistent key and a file lock.
class LockPollKernel : public CompilableKernelExecution {
 public:
  explicit LockPollKernel(const std::string& key, bool requires_wrapped_hlo = false)
      : CompilableKernelExecution(
            CompilationCacheKey(requires_wrapped_hlo ? key + "|wlo" : key, "", ""), "", "", false),
        hlo_bytes_(key.begin(), key.end()),
        requires_wrapped_hlo_(requires_wrapped_hlo) {
    GetCompilationCacheKey().SetHloBytesPtr(&hlo_bytes_);
  }

  static std::vector<uint8_t> Sidecar() { return {'W', 'L', 'O'}; }

  std::vector<uint8_t> CompileToNeff() const override {
    ++compiles_;
    return CompiledNeff();
  }

  CompileResult CompileToNeffResult() const override {
    return CompileResult{CompileToNeff(),
                         requires_wrapped_hlo_ ? Sidecar() : std::vector<uint8_t>{}};
  }

  bool RequiresWrappedNeffHlo() const override { return requires_wrapped_hlo_; }

  const std::vector<uint8_t>& GetHloBytes() const override { return hlo_bytes_; }

  std::vector<uint8_t> CompiledNeff() const {
    const std::string neff = "COMPILED_" + GetCompileKey();
    return std::vector<uint8_t>(neff.begin(), neff.end());
  }

  int Compiles() const { return compiles_.load(); }

 private:
  std::vector<uint8_t> hlo_bytes_;
  bool requires_wrapped_hlo_;
  mutable std::atomic<int> compiles_{0};
};

// A kernel whose IR is deferred, as on a dispatch record replay. Its key has no HLO bytes
// until MaterializeIr().
class DeferredIrKernel : public CompilableKernelExecution {
 public:
  DeferredIrKernel(const std::string& key, const std::string& hlo)
      : CompilableKernelExecution(CompilationCacheKey(key, "", ""), "", "", false),
        hlo_bytes_(hlo.begin(), hlo.end()) {}

  // The persistent key of hlo, as CompilationCache derives it after MaterializeIr().
  static std::string ContentKey(const std::string& hlo) {
    const std::vector<uint8_t> bytes(hlo.begin(), hlo.end());
    CompilationCacheKey key("content", "", "");
    key.SetHloBytesPtr(&bytes);
    const std::string* persistent_key = key.GetPersistentKey();
    return persistent_key != nullptr ? *persistent_key : std::string();
  }

  std::vector<uint8_t> CompileToNeff() const override {
    ++compiles_;
    return {'C'};
  }

  bool MaterializeIr() const override {
    materialized_ = true;
    GetCompilationCacheKey().SetHloBytesPtr(&hlo_bytes_);
    return true;
  }

  const std::vector<uint8_t>& GetHloBytes() const override {
    static const std::vector<uint8_t> kEmpty;
    return materialized_ ? hlo_bytes_ : kEmpty;
  }

  int Compiles() const { return compiles_.load(); }

 private:
  std::vector<uint8_t> hlo_bytes_;
  mutable bool materialized_ = false;
  mutable std::atomic<int> compiles_{0};
};

class CompilationCacheLockPollTest : public ::testing::Test {
 protected:
  using Waiter = std::future<std::shared_ptr<CacheEntry>>;

  torch_neuronx::testing::MockNRTSession mock_session_;
  torch_neuronx::testing::MockNRT* mock_nrt_ = torch_neuronx::testing::MockNRT::GetInstance();

  void SetUp() override {
    nrt_instance_info_t info{};
    info.family = NRT_INSTANCE_TRN3;
    EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(::testing::_, ::testing::_))
        .Times(::testing::AnyNumber())
        .WillRepeatedly(
            ::testing::DoAll(::testing::SetArgPointee<0>(info), ::testing::Return(NRT_SUCCESS)));
    metrics::SetMetricsEnabled(true);

    neff_dir_ = std::make_unique<TempDirectory>("lock_poll_neff_");
    lock_dir_ = std::make_unique<TempDirectory>("lock_poll_local_");
    // The service backend runs the real neuronx-cc.
    SetEnv("NEURON_COMPILE_SERVICE", "0");
    SetEnv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "1");
    SetEnv("TORCH_NEURONX_NEFF_CACHE_DIR", neff_dir_->path().c_str());
    SetEnv("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", lock_dir_->path().c_str());
    SetEnv("TORCH_NEURONX_NEFF_DISABLE_CACHE", nullptr);

    cache_ = std::make_unique<CompilationCache>();
    torch_neuronx::SetMockInstanceType("trn1");
    neff_disk_ = std::make_unique<PersistentCacheBackend>(neff_dir_->fs_path());
    sidecar_disk_ =
        std::make_unique<PersistentCacheBackend>(neff_dir_->fs_path(), ".wrapped_neff_hlo");
  }

  void TearDown() override {
    cache_.reset();
    neff_disk_.reset();
    sidecar_disk_.reset();
    neff_dir_.reset();
    lock_dir_.reset();
    for (const auto& [name, value] : saved_env_) {
      if (value) {
        setenv(name.c_str(), value->c_str(), 1);
      } else {
        unsetenv(name.c_str());
      }
    }
  }

  // Sets (or with nullptr unsets) an env var until TearDown.
  void SetEnv(const char* name, const char* value) {
    if (saved_env_.find(name) == saved_env_.end()) {
      const char* old = std::getenv(name);
      saved_env_[name] = old ? std::optional<std::string>(old) : std::nullopt;
    }
    if (value) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  std::filesystem::path LockPath(const std::string& persistent_key) const {
    return CompilationCacheTestPeer::LockPath(*cache_, persistent_key);
  }

  Waiter StartWaiter(const CompilableKernelExecution& kernel) {
    return std::async(std::launch::async,
                      [this, &kernel] { return cache_->GetOrCompileNeff(kernel, 1); });
  }

  // Gives the NEFF store a read fallback that has only fallback_key.
  void SetNeffReadFallback(const std::string& fallback_key, const std::vector<uint8_t>& neff) {
    CompilationCacheTestPeer::SetNeffReadFallback(
        *cache_,
        [fallback_key, neff](const std::string& key) -> std::optional<std::vector<uint8_t>> {
          if (key == fallback_key) return neff;
          return std::nullopt;
        });
  }

  // Returns true when the waiter records its pending compilation. After that, the waiter goes
  // directly to the file lock. Returns false if the waiter completes first or the time ends.
  bool WaitUntilPending(const std::string& cache_key, const Waiter& waiter) const {
    const auto deadline = std::chrono::steady_clock::now() + kWaitLimit;
    while (!CompilationCacheTestPeer::IsPending(*cache_, cache_key)) {
      if (waiter.wait_for(std::chrono::milliseconds(1)) == std::future_status::ready ||
          std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
    }
    return true;
  }

  std::unique_ptr<TempDirectory> neff_dir_;
  std::unique_ptr<TempDirectory> lock_dir_;
  std::unique_ptr<CompilationCache> cache_;
  std::unique_ptr<PersistentCacheBackend> neff_disk_;
  std::unique_ptr<PersistentCacheBackend> sidecar_disk_;
  std::map<std::string, std::optional<std::string>> saved_env_;
};

// In each test, the holder FileLock acts as a different rank that does the compilation of the
// same key. The waiter comes before the holder in each test. Thus an early return releases the
// lock before the test joins the waiter.

TEST_F(CompilationCacheLockPollTest, StoredNeffEndsWaitWhileLockIsHeld) {
  LockPollKernel kernel("lock_poll_stored_neff");
  const std::string* persistent_key = kernel.GetCompilationCacheKey().GetPersistentKey();
  ASSERT_NE(persistent_key, nullptr);
  const size_t lock_waits = LockWaitSamples();

  Waiter waiter;
  FileLock holder(LockPath(*persistent_key));
  ASSERT_TRUE(holder.Acquire());

  waiter = StartWaiter(kernel);
  EXPECT_TRUE(WaitUntilPending(kernel.GetCompileKey(), waiter));
  EXPECT_EQ(waiter.wait_for(kHoldTime), std::future_status::timeout);

  const std::vector<uint8_t> stored{0x4e, 0x45, 0x46, 0x46};
  EXPECT_TRUE(neff_disk_->Put(*persistent_key, stored));
  EXPECT_EQ(waiter.wait_for(kWaitLimit), std::future_status::ready)
      << "The waiter did not return when the NEFF was stored";
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->neff_bytes, stored);
  ASSERT_TRUE(kernel.HasCachedNeff());
  EXPECT_EQ(kernel.GetCachedNeff(), stored);
  EXPECT_EQ(kernel.Compiles(), 0);
  EXPECT_GT(kernel.GetTimeline().lock_acquired_ns.load(), 0);
  EXPECT_EQ(LockWaitSamples(), lock_waits + 1);
}

TEST_F(CompilationCacheLockPollTest, UnreadableNeffWaitsForLockThenCompiles) {
  LockPollKernel kernel("lock_poll_unreadable_compile");
  const std::string* persistent_key = kernel.GetCompilationCacheKey().GetPersistentKey();
  ASSERT_NE(persistent_key, nullptr);
  const size_t lock_waits = LockWaitSamples();
  // An empty entry file: Exists() reports it, Get() cannot read it.
  ASSERT_TRUE(neff_disk_->Put(*persistent_key, {}));
  ASSERT_TRUE(neff_disk_->Exists(*persistent_key));
  ASSERT_FALSE(neff_disk_->Get(*persistent_key).has_value());

  Waiter waiter;
  FileLock holder(LockPath(*persistent_key));
  ASSERT_TRUE(holder.Acquire());

  waiter = StartWaiter(kernel);
  EXPECT_TRUE(WaitUntilPending(kernel.GetCompileKey(), waiter));
  // The poll reads the empty entry and finds no NEFF. Thus the waiter continues the wait.
  EXPECT_EQ(waiter.wait_for(kHoldTime), std::future_status::timeout);
  EXPECT_EQ(kernel.Compiles(), 0);
  const auto released = std::chrono::steady_clock::now();
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(kernel.Compiles(), 1);
  EXPECT_EQ(entry->neff_bytes, kernel.CompiledNeff());
  ASSERT_TRUE(kernel.HasCachedNeff());
  EXPECT_EQ(kernel.GetCachedNeff(), kernel.CompiledNeff());
  auto on_disk = neff_disk_->Get(*persistent_key);
  ASSERT_TRUE(on_disk.has_value());
  EXPECT_EQ(*on_disk, kernel.CompiledNeff());
  // The lock wait includes the wait for the lock after the read that is not satisfactory.
  EXPECT_GE(
      kernel.GetTimeline().lock_acquired_ns.load(),
      std::chrono::duration_cast<std::chrono::nanoseconds>(released.time_since_epoch()).count());
  EXPECT_EQ(LockWaitSamples(), lock_waits + 1);
}

TEST_F(CompilationCacheLockPollTest, PollContinuesAfterUnreadableNeff) {
  LockPollKernel kernel("lock_poll_unreadable_reread");
  const std::string* persistent_key = kernel.GetCompilationCacheKey().GetPersistentKey();
  ASSERT_NE(persistent_key, nullptr);
  ASSERT_TRUE(neff_disk_->Put(*persistent_key, {}));

  Waiter waiter;
  FileLock holder(LockPath(*persistent_key));
  ASSERT_TRUE(holder.Acquire());

  waiter = StartWaiter(kernel);
  EXPECT_TRUE(WaitUntilPending(kernel.GetCompileKey(), waiter));
  EXPECT_EQ(waiter.wait_for(kHoldTime), std::future_status::timeout);

  // The holder replaces the empty entry with a complete NEFF. The poll finds it before the release.
  const std::vector<uint8_t> stored{0x4e, 0x45, 0x46, 0x46, 0x02};
  EXPECT_TRUE(neff_disk_->Put(*persistent_key, stored));
  EXPECT_EQ(waiter.wait_for(kWaitLimit), std::future_status::ready)
      << "The waiter did not return when the complete NEFF was stored";
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->neff_bytes, stored);
  ASSERT_TRUE(kernel.HasCachedNeff());
  EXPECT_EQ(kernel.GetCachedNeff(), stored);
  EXPECT_EQ(kernel.Compiles(), 0);
}

TEST_F(CompilationCacheLockPollTest, NeffWithoutRequiredSidecarDoesNotEndWait) {
  // Copy a sidecar that CompilationCache wrote, so the test does not depend on its encoding.
  LockPollKernel seed("lock_poll_sidecar_seed", /*requires_wrapped_hlo=*/true);
  ASSERT_NO_THROW(cache_->GetOrCompileNeff(seed, 1));
  const std::string* seed_key = seed.GetCompilationCacheKey().GetPersistentKey();
  ASSERT_NE(seed_key, nullptr);
  const auto sidecar = sidecar_disk_->Get(*seed_key);
  ASSERT_TRUE(sidecar.has_value());

  LockPollKernel kernel("lock_poll_sidecar", /*requires_wrapped_hlo=*/true);
  const std::string* persistent_key = kernel.GetCompilationCacheKey().GetPersistentKey();
  ASSERT_NE(persistent_key, nullptr);
  const std::vector<uint8_t> stored{0x4e, 0x45, 0x46, 0x46, 0x03};
  ASSERT_TRUE(neff_disk_->Put(*persistent_key, stored));

  Waiter waiter;
  FileLock holder(LockPath(*persistent_key));
  ASSERT_TRUE(holder.Acquire());

  waiter = StartWaiter(kernel);
  EXPECT_TRUE(WaitUntilPending(kernel.GetCompileKey(), waiter));
  EXPECT_EQ(waiter.wait_for(kHoldTime), std::future_status::timeout);

  // The wait ends without the lock only when the NEFF and its sidecar are both stored.
  EXPECT_TRUE(sidecar_disk_->Put(*persistent_key, *sidecar));
  EXPECT_EQ(waiter.wait_for(kWaitLimit), std::future_status::ready)
      << "The waiter did not return when the sidecar was stored";
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->neff_bytes, stored);
  EXPECT_EQ(entry->wrapped_neff_hlo, LockPollKernel::Sidecar());
  EXPECT_EQ(kernel.Compiles(), 0);
}

TEST_F(CompilationCacheLockPollTest, FallbackNeffOfDeferredIrNeedsNoLock) {
  const std::string hlo = "lock_poll_fallback_deferred_hlo";
  const std::string content_key = DeferredIrKernel::ContentKey(hlo);
  ASSERT_FALSE(content_key.empty());
  const std::vector<uint8_t> packed{0x50, 0x41, 0x43, 0x4b};
  SetNeffReadFallback(content_key, packed);
  DeferredIrKernel kernel("lock_poll_fallback_deferred", hlo);

  FileLock holder(LockPath(content_key));
  ASSERT_TRUE(holder.Acquire());
  Waiter waiter = StartWaiter(kernel);
  EXPECT_EQ(waiter.wait_for(kWaitLimit), std::future_status::ready)
      << "The waiter waited for the lock of a NEFF in the read fallback";
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->neff_bytes, packed);
  EXPECT_EQ(kernel.Compiles(), 0);
  EXPECT_EQ(kernel.GetTimeline().lock_start_ns.load(), 0);
  EXPECT_FALSE(neff_disk_->Exists(content_key));
}

TEST_F(CompilationCacheLockPollTest, FallbackNeffAfterStaleHintNeedsNoLock) {
  // The first kernel writes the hint of the base key. Its NEFF is then removed, so the hint is
  // stale for a new process.
  // The default HLO cache mode gives the cache a hint store.
  SetEnv("TORCH_NEURONX_HLO_CACHE", nullptr);
  cache_ = std::make_unique<CompilationCache>();
  const std::string base_key = "lock_poll_fallback_stale_hint";
  const std::string old_hlo = "lock_poll_fallback_old_hlo";
  {
    // Ends before the cache is replaced: its NEFF handle points to that cache.
    DeferredIrKernel old_kernel(base_key, old_hlo);
    old_kernel.MaterializeIr();
    ASSERT_NO_THROW(cache_->GetOrCompileNeff(old_kernel, 1));
  }
  ASSERT_TRUE(neff_disk_->Remove(DeferredIrKernel::ContentKey(old_hlo)));
  cache_ = std::make_unique<CompilationCache>();

  const std::string hlo = "lock_poll_fallback_new_hlo";
  const std::string content_key = DeferredIrKernel::ContentKey(hlo);
  const std::vector<uint8_t> packed{0x50, 0x41, 0x43, 0x4b, 0x02};
  SetNeffReadFallback(content_key, packed);
  DeferredIrKernel kernel(base_key, hlo);

  FileLock holder(LockPath(content_key));
  ASSERT_TRUE(holder.Acquire());
  Waiter waiter = StartWaiter(kernel);
  EXPECT_EQ(waiter.wait_for(kWaitLimit), std::future_status::ready)
      << "The waiter waited for the lock of a NEFF in the read fallback";
  holder.Release();

  std::shared_ptr<CacheEntry> entry;
  ASSERT_NO_THROW(entry = waiter.get());
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->neff_bytes, packed);
  EXPECT_EQ(kernel.Compiles(), 0);
}

}  // namespace
}  // namespace at::neuron

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
