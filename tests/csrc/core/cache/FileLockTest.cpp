#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/cache/FileLock.h"
#include "torch_neuronx/csrc/core/utils/TempDirectory.h"

namespace at::neuron {
namespace {

constexpr auto kIpcTimeout = std::chrono::seconds(5);
constexpr auto kChildExitTimeout = std::chrono::seconds(10);

bool WriteByte(int fd, char value) {
  ssize_t result;
  do {
    result = write(fd, &value, 1);
  } while (result < 0 && errno == EINTR);
  return result == 1;
}

bool ReadByteWithTimeout(int fd, char* value, std::chrono::milliseconds timeout) {
  struct pollfd descriptor{fd, POLLIN, 0};
  int poll_result;
  do {
    poll_result = poll(&descriptor, 1, static_cast<int>(timeout.count()));
  } while (poll_result < 0 && errno == EINTR);
  if (poll_result <= 0) {
    return false;
  }

  ssize_t read_result;
  do {
    read_result = read(fd, value, 1);
  } while (read_result < 0 && errno == EINTR);
  return read_result == 1;
}

bool WaitForExecutable(pid_t pid, const std::string& suffix, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const std::string proc_path = "/proc/" + std::to_string(pid) + "/exe";
  do {
    char target[4096];
    const ssize_t length = readlink(proc_path.c_str(), target, sizeof(target));
    if (length > 0) {
      const std::string executable(target, static_cast<size_t>(length));
      if (executable.size() >= suffix.size() &&
          executable.compare(executable.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

bool WaitForFileContents(const std::filesystem::path& path, const std::string& expected,
                         std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  do {
    std::ifstream input(path);
    if (input) {
      const std::string contents{std::istreambuf_iterator<char>(input),
                                 std::istreambuf_iterator<char>()};
      if (contents.find(expected) != std::string::npos) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

class ChildProcess {
 public:
  explicit ChildProcess(pid_t pid) : pid_(pid) {}
  ~ChildProcess() { TerminateAndReap(); }

  ChildProcess(const ChildProcess&) = delete;
  ChildProcess& operator=(const ChildProcess&) = delete;

  bool WaitForExit(std::chrono::milliseconds timeout, int* status) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
      const pid_t result = waitpid(pid_, status, WNOHANG);
      if (result == pid_) {
        pid_ = -1;
        return true;
      }
      if (result < 0 && errno != EINTR) {
        pid_ = -1;
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
  }

 private:
  void TerminateAndReap() {
    if (pid_ <= 0) {
      return;
    }
    kill(pid_, SIGKILL);
    int status = 0;
    while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
    }
    pid_ = -1;
  }

  pid_t pid_;
};

class FileLockTest : public ::testing::Test {
 protected:
  void SetUp() override {
    temp_dir_ = std::make_unique<TempDirectory>("file_lock_test_");
    lock_path_ = temp_dir_->fs_path() / "test.lock";

    // Store original env values
    original_timeout_env_ = std::getenv("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT");
    if (original_timeout_env_) {
      original_timeout_value_ = original_timeout_env_;
    }
    // Clear the environment variable for consistent test behavior
    unsetenv("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT");
  }

  void TearDown() override {
    // Restore original environment
    if (!original_timeout_value_.empty()) {
      setenv("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT", original_timeout_value_.c_str(), 1);
    }
    // TempDirectory RAII will clean up automatically
    temp_dir_.reset();
  }

  std::unique_ptr<TempDirectory> temp_dir_;
  std::filesystem::path lock_path_;
  const char* original_timeout_env_ = nullptr;
  std::string original_timeout_value_;
};

// =============================================================================
// Basic Lock Acquisition and Release Tests
// =============================================================================

TEST_F(FileLockTest, BasicAcquireAndRelease) {
  EXPECT_FALSE(std::filesystem::exists(lock_path_));

  FileLock lock(lock_path_);
  EXPECT_FALSE(lock.IsHeld());

  bool acquired = lock.Acquire();
  EXPECT_TRUE(acquired);
  EXPECT_TRUE(lock.IsHeld());
  EXPECT_TRUE(std::filesystem::exists(lock_path_));

  lock.Release();
  EXPECT_FALSE(lock.IsHeld());
}

TEST_F(FileLockTest, AcquireCreatesParentDirectories) {
  std::filesystem::path nested_lock =
      temp_dir_->fs_path() / "deeply" / "nested" / "path" / "test.lock";

  FileLock lock(nested_lock);
  bool acquired = lock.Acquire();
  EXPECT_TRUE(acquired);

  EXPECT_TRUE(std::filesystem::exists(nested_lock));
  lock.Release();
}

TEST_F(FileLockTest, DoubleAcquireIsIdempotent) {
  FileLock lock(lock_path_);

  bool first_acquire = lock.Acquire();
  EXPECT_TRUE(first_acquire);
  EXPECT_TRUE(lock.IsHeld());

  // Second acquire should succeed immediately (already held)
  bool second_acquire = lock.Acquire();
  EXPECT_TRUE(second_acquire);
  EXPECT_TRUE(lock.IsHeld());

  lock.Release();
  EXPECT_FALSE(lock.IsHeld());
}

TEST_F(FileLockTest, DoubleReleaseIsSafe) {
  FileLock lock(lock_path_);

  bool acquired = lock.Acquire();
  EXPECT_TRUE(acquired);

  lock.Release();
  EXPECT_FALSE(lock.IsHeld());

  // Second release should be safe (no-op)
  lock.Release();
  EXPECT_FALSE(lock.IsHeld());
}

TEST_F(FileLockTest, DestructorReleasesLock) {
  {
    FileLock lock(lock_path_);
    bool acquired = lock.Acquire();
    EXPECT_TRUE(acquired);
    EXPECT_TRUE(lock.IsHeld());
    // Lock should be released when `lock` goes out of scope
  }

  // After destruction, we should be able to acquire the lock again
  FileLock new_lock(lock_path_);
  bool acquired = new_lock.Acquire();
  EXPECT_TRUE(acquired);
}

TEST_F(FileLockTest, ReadyPredicateStopsWaitWithoutLock) {
  FileLock holder(lock_path_);
  ASSERT_TRUE(holder.Acquire());

  std::atomic<bool> done{false};
  std::thread setter([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    done = true;
  });
  FileLockGuard waiter(lock_path_, std::chrono::seconds(30), [&]() { return done.load(); });
  setter.join();
  EXPECT_FALSE(waiter.IsHeld());
  EXPECT_TRUE(holder.IsHeld());
}

TEST_F(FileLockTest, ReadyPredicateIgnoredWhenLockIsFree) {
  FileLockGuard guard(lock_path_, std::chrono::seconds(30), []() { return true; });
  EXPECT_TRUE(guard.IsHeld());
}

// =============================================================================
// FileLockGuard (RAII) Tests
// =============================================================================

TEST_F(FileLockTest, FileLockGuardAcquiresOnConstruction) {
  FileLockGuard guard(lock_path_);
  EXPECT_TRUE(guard.IsHeld());
}

TEST_F(FileLockTest, FileLockGuardReleasesOnDestruction) {
  {
    FileLockGuard guard(lock_path_);
    EXPECT_TRUE(guard.IsHeld());
  }

  // After destruction, we should be able to acquire the lock again
  FileLockGuard new_guard(lock_path_);
  EXPECT_TRUE(new_guard.IsHeld());
}

TEST_F(FileLockTest, FileLockGuardThrowsWhenTheTimeoutExpires) {
  FileLock owner(lock_path_);
  ASSERT_TRUE(owner.Acquire());

  try {
    FileLockGuard waiter(lock_path_, std::chrono::seconds(1));
    FAIL() << "Expected lock acquisition to fail";
  } catch (const LockTimeoutError& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("in 1s"), std::string::npos) << message;
    EXPECT_NE(message.find(lock_path_.string()), std::string::npos) << message;
  }
  EXPECT_TRUE(owner.IsHeld());
}

TEST_F(FileLockTest, FileLockGuardTimeoutIsDistinctFromAnIoError) {
  // A timeout means the holder can still finish. A caller must tell it apart from
  // an I/O error, which a later request cannot clear.
  FileLock owner(lock_path_);
  ASSERT_TRUE(owner.Acquire());

  EXPECT_THROW({ FileLockGuard waiter(lock_path_, std::chrono::seconds(1)); }, LockTimeoutError);
}

TEST_F(FileLockTest, FileLockGuardTimeoutIsTheWholeWait) {
  // The timeout is the time until the error. It is not a per-attempt slice that the guard
  // multiplies. Before this contract, the guard made 10 attempts of the full timeout each.
  FileLock owner(lock_path_);
  ASSERT_TRUE(owner.Acquire());

  const auto timeout = std::chrono::seconds(2);
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW({ FileLockGuard waiter(lock_path_, timeout); }, LockTimeoutError);
  const auto elapsed = std::chrono::steady_clock::now() - start;

  EXPECT_GE(elapsed, timeout);
  EXPECT_LT(elapsed, timeout * 3) << "The guard must not multiply the timeout";
}

// =============================================================================
// Timeout Tests
// =============================================================================

TEST_F(FileLockTest, TimeoutDoesNotBreakLiveOwner) {
  FileLock first_lock(lock_path_);
  ASSERT_TRUE(first_lock.Acquire());

  FileLock second_lock(lock_path_, std::chrono::seconds(1));
  EXPECT_FALSE(second_lock.Acquire());
  EXPECT_FALSE(second_lock.IsHeld());
  EXPECT_TRUE(first_lock.IsHeld());

  first_lock.Release();
  EXPECT_TRUE(second_lock.Acquire());
}

TEST_F(FileLockTest, GetLockTimeoutFromEnvReturnsCachedDefaultTimeout) {
  // The timeout is cached at first call. Since we unsetenv in SetUp() before
  // any test runs, the cached value should be the default timeout.
  auto timeout = FileLock::GetLockTimeoutFromEnv();
  EXPECT_EQ(timeout, std::chrono::seconds(FileLock::kDefaultTimeoutSeconds));
}

TEST_F(FileLockTest, GetLockTimeoutFromEnvReturnsConsistentValue) {
  // Verify that calling GetLockTimeoutFromEnv multiple times returns the same
  // cached value, regardless of environment variable changes after first call.
  auto first_call = FileLock::GetLockTimeoutFromEnv();

  // Try to change the environment variable
  setenv("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT", "9999", 1);
  auto second_call = FileLock::GetLockTimeoutFromEnv();

  // Value should be cached, not re-read
  EXPECT_EQ(first_call, second_call);

  // The cached value should be positive
  EXPECT_GT(first_call.count(), 0);
}

// =============================================================================
// Concurrent Access Tests (Multi-threaded)
// =============================================================================

TEST_F(FileLockTest, ConcurrentAccessSameKey) {
  constexpr int kNumThreads = 10;
  std::atomic<int> concurrent_holders{0};
  std::atomic<int> max_concurrent{0};
  std::atomic<int> successful_acquisitions{0};

  auto worker = [&]() {
    FileLock lock(lock_path_);
    if (lock.Acquire()) {
      successful_acquisitions++;
      int current = ++concurrent_holders;

      // Track max concurrent holders
      int expected = max_concurrent.load();
      while (current > expected && !max_concurrent.compare_exchange_weak(expected, current)) {
        // Retry
      }

      // Simulate some work
      std::this_thread::sleep_for(std::chrono::milliseconds(10));

      --concurrent_holders;
      lock.Release();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(worker);
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // All threads should have successfully acquired the lock
  EXPECT_EQ(successful_acquisitions.load(), kNumThreads);

  // Max concurrent holders should be 1 (exclusive lock)
  EXPECT_EQ(max_concurrent.load(), 1);
}

TEST_F(FileLockTest, ConcurrentAccessDifferentKeys) {
  constexpr int kNumThreads = 5;
  std::atomic<int> successful_acquisitions{0};

  auto worker = [&](int thread_id) {
    std::filesystem::path thread_lock =
        temp_dir_->fs_path() / ("lock_" + std::to_string(thread_id) + ".lock");
    FileLock lock(thread_lock);
    if (lock.Acquire()) {
      successful_acquisitions++;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      lock.Release();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(worker, i);
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // All threads should succeed (different locks)
  EXPECT_EQ(successful_acquisitions.load(), kNumThreads);
}

TEST_F(FileLockTest, OnlyOneThreadHoldsLockAtATime) {
  constexpr int kNumThreads = 5;
  std::atomic<int> compilation_count{0};
  std::atomic<int> successful_results{0};

  auto compile_worker = [&]() {
    FileLock lock(lock_path_);
    if (lock.Acquire()) {
      // Simulate compilation
      compilation_count++;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      successful_results++;
      lock.Release();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(compile_worker);
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // All threads should eventually get the lock (one at a time)
  EXPECT_EQ(compilation_count.load(), kNumThreads);
  EXPECT_EQ(successful_results.load(), kNumThreads);
}

TEST_F(FileLockTest, ProcessExitReleasesLockWithoutUnlinking) {
  int ready_pipe[2];
  int exit_pipe[2];
  ASSERT_EQ(pipe(ready_pipe), 0);
  ASSERT_EQ(pipe(exit_pipe), 0);

  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    close(ready_pipe[0]);
    close(exit_pipe[1]);
    FileLock lock(lock_path_);
    if (!lock.Acquire()) _exit(2);
    if (!WriteByte(ready_pipe[1], '1')) _exit(3);
    close(ready_pipe[1]);

    char exit_signal = '\0';
    if (!ReadByteWithTimeout(
            exit_pipe[0], &exit_signal,
            std::chrono::duration_cast<std::chrono::milliseconds>(kChildExitTimeout)) ||
        exit_signal != 'X') {
      _exit(4);
    }
    _exit(0);
  }

  close(ready_pipe[1]);
  close(exit_pipe[0]);
  ChildProcess child_process(child);
  char ready = '\0';
  const bool child_ready = ReadByteWithTimeout(
      ready_pipe[0], &ready, std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout));
  close(ready_pipe[0]);
  ASSERT_TRUE(child_ready);
  ASSERT_EQ(ready, '1');

  struct stat original_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &original_stat), 0);

  const int contender_fd = open(lock_path_.c_str(), O_RDWR);
  ASSERT_GE(contender_fd, 0);
  const int flock_result = flock(contender_fd, LOCK_EX | LOCK_NB);
  const int flock_errno = errno;
  EXPECT_EQ(flock_result, -1);
  EXPECT_TRUE(flock_errno == EWOULDBLOCK || flock_errno == EAGAIN);
  close(contender_fd);

  ASSERT_TRUE(WriteByte(exit_pipe[1], 'X'));
  close(exit_pipe[1]);

  int status = 0;
  ASSERT_TRUE(child_process.WaitForExit(
      std::chrono::duration_cast<std::chrono::milliseconds>(kChildExitTimeout), &status));
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);

  struct stat exited_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &exited_stat), 0);
  EXPECT_EQ(original_stat.st_dev, exited_stat.st_dev);
  EXPECT_EQ(original_stat.st_ino, exited_stat.st_ino);

  FileLock successor(lock_path_, std::chrono::seconds(1));
  EXPECT_TRUE(successor.Acquire());
  EXPECT_TRUE(successor.IsHeld());
}

TEST_F(FileLockTest, ExecDoesNotInheritLock) {
  int ready_pipe[2];
  ASSERT_EQ(pipe(ready_pipe), 0);

  const pid_t child_pid = fork();
  ASSERT_GE(child_pid, 0);
  if (child_pid == 0) {
    close(ready_pipe[0]);
    FileLock owner(lock_path_);
    if (!owner.Acquire()) {
      _exit(2);
    }
    if (!WriteByte(ready_pipe[1], 'R')) {
      _exit(3);
    }
    close(ready_pipe[1]);
    execl("/bin/sleep", "sleep", "30", nullptr);
    _exit(4);
  }

  close(ready_pipe[1]);
  ChildProcess child_process(child_pid);
  char ready = '\0';
  ASSERT_TRUE(ReadByteWithTimeout(
      ready_pipe[0], &ready, std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout)));
  close(ready_pipe[0]);
  ASSERT_EQ(ready, 'R');
  ASSERT_TRUE(WaitForExecutable(
      child_pid, "/sleep", std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout)));

  FileLock successor(lock_path_, std::chrono::seconds(1));
  EXPECT_TRUE(successor.Acquire());
}

TEST_F(FileLockTest, LiveOwnerKeepsSoleWriterAndAllWaitersReuseArtifact) {
  constexpr int kNumWaiters = 3;
  const auto artifact_path = temp_dir_->fs_path() / "compiled.neff";
  const auto artifact_temp_path = temp_dir_->fs_path() / "compiled.neff.tmp";
  const auto writer_log_path = temp_dir_->fs_path() / "writers.log";
  constexpr char kArtifactContents[] = "compiled-by-owner";

  int sync_pipes[kNumWaiters][2];
  int ready_pipe[2];
  for (int i = 0; i < kNumWaiters; i++) {
    ASSERT_EQ(pipe(sync_pipes[i]), 0);
  }
  ASSERT_EQ(pipe(ready_pipe), 0);

  std::vector<std::unique_ptr<ChildProcess>> waiters;
  waiters.reserve(kNumWaiters);
  for (int waiter_id = 0; waiter_id < kNumWaiters; ++waiter_id) {
    const auto waiter_suffix = std::to_string(waiter_id);
    const auto wait_log_path = temp_dir_->fs_path() / ("wait-" + waiter_suffix + ".log");
    const auto reuse_marker_path = temp_dir_->fs_path() / ("waiter-" + waiter_suffix + ".reused");
    auto& logger = torch_neuronx::NeuronLogger::getInstance();
    // WARNING is the default level. The wait must stay visible there.
    logger.setLogLevel(torch_neuronx::LogLevel::WARNING);
    logger.setLogFile(wait_log_path.string());

    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      for (int i = 0; i < kNumWaiters; i++) {
        close(sync_pipes[i][1]);
      }
      close(ready_pipe[0]);
      for (int i = 0; i < kNumWaiters; i++) {
        if (i != waiter_id) {
          close(sync_pipes[i][0]);
        }
      }

      char start = '\0';
      if (!ReadByteWithTimeout(
              sync_pipes[waiter_id][0], &start,
              std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout)) ||
          start != 'S') {
        _exit(2);
      }
      close(sync_pipes[waiter_id][0]);

      if (!WriteByte(ready_pipe[1], static_cast<char>('0' + waiter_id))) {
        _exit(3);
      }
      close(ready_pipe[1]);

      try {
        // The timeout must exceed the time the owner holds the lock. The owner releases
        // as soon as every waiter reports the wait, so this test does not take 10s.
        FileLockGuard waiter(lock_path_, std::chrono::seconds(10));
        if (!waiter.IsHeld()) {
          _exit(4);
        }

        std::ifstream wait_log(wait_log_path);
        const std::string wait_contents{std::istreambuf_iterator<char>(wait_log),
                                        std::istreambuf_iterator<char>()};
        if (wait_contents.find("Waiting for the lock") == std::string::npos) {
          _exit(5);
        }

        std::ifstream artifact(artifact_path);
        if (!artifact) {
          {
            std::ofstream writers(writer_log_path, std::ios::app);
            writers << "waiter-" << waiter_id << '\n';
          }
          {
            std::ofstream duplicate_artifact(artifact_path);
            duplicate_artifact << "compiled-by-waiter-" << waiter_id << '\n';
          }
          _exit(6);
        }

        std::string contents;
        std::getline(artifact, contents);
        if (contents != kArtifactContents) {
          _exit(7);
        }

        std::ofstream reuse_marker(reuse_marker_path);
        reuse_marker << contents << '\n';
        if (!reuse_marker.good()) {
          _exit(8);
        }
      } catch (...) {
        _exit(9);
      }
      _exit(0);
    }
    logger.setLogFile("");
    waiters.push_back(std::make_unique<ChildProcess>(child));
  }

  for (int i = 0; i < kNumWaiters; i++) {
    close(sync_pipes[i][0]);
  }
  close(ready_pipe[1]);

  FileLock owner(lock_path_);
  ASSERT_TRUE(owner.Acquire());
  struct stat original_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &original_stat), 0);

  for (int waiter_id = 0; waiter_id < kNumWaiters; ++waiter_id) {
    ASSERT_TRUE(WriteByte(sync_pipes[waiter_id][1], 'S'));
  }
  for (int i = 0; i < kNumWaiters; i++) {
    close(sync_pipes[i][1]);
  }

  std::array<bool, kNumWaiters> waiter_ready{};
  for (int i = 0; i < kNumWaiters; ++i) {
    char ready = '\0';
    ASSERT_TRUE(ReadByteWithTimeout(
        ready_pipe[0], &ready, std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout)));
    const int waiter_id = ready - '0';
    ASSERT_GE(waiter_id, 0);
    ASSERT_LT(waiter_id, kNumWaiters);
    ASSERT_FALSE(waiter_ready[waiter_id]);
    waiter_ready[waiter_id] = true;
  }
  close(ready_pipe[0]);

  for (int waiter_id = 0; waiter_id < kNumWaiters; ++waiter_id) {
    const auto wait_log_path =
        temp_dir_->fs_path() / ("wait-" + std::to_string(waiter_id) + ".log");
    ASSERT_TRUE(
        WaitForFileContents(wait_log_path, "Waiting for the lock",
                            std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout)));
  }

  struct stat contended_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &contended_stat), 0);
  EXPECT_EQ(original_stat.st_dev, contended_stat.st_dev);
  EXPECT_EQ(original_stat.st_ino, contended_stat.st_ino);

  {
    std::ofstream artifact(artifact_temp_path);
    ASSERT_TRUE(artifact.is_open());
    artifact << kArtifactContents << '\n';
    ASSERT_TRUE(artifact.good());
  }
  std::error_code rename_error;
  std::filesystem::rename(artifact_temp_path, artifact_path, rename_error);
  ASSERT_FALSE(rename_error) << rename_error.message();
  {
    std::ofstream writers(writer_log_path, std::ios::app);
    ASSERT_TRUE(writers.is_open());
    writers << "owner\n";
    ASSERT_TRUE(writers.good());
  }
  owner.Release();

  for (int waiter_id = 0; waiter_id < kNumWaiters; ++waiter_id) {
    int status = 0;
    ASSERT_TRUE(waiters[waiter_id]->WaitForExit(
        std::chrono::duration_cast<std::chrono::milliseconds>(kChildExitTimeout), &status));
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0) << "waiter " << waiter_id;

    const auto reuse_marker_path =
        temp_dir_->fs_path() / ("waiter-" + std::to_string(waiter_id) + ".reused");
    std::ifstream reuse_marker(reuse_marker_path);
    std::string reused_contents;
    std::getline(reuse_marker, reused_contents);
    EXPECT_EQ(reused_contents, kArtifactContents) << "waiter " << waiter_id;
  }

  std::ifstream artifact(artifact_path);
  std::string artifact_contents;
  std::getline(artifact, artifact_contents);
  EXPECT_EQ(artifact_contents, kArtifactContents);

  std::ifstream writers(writer_log_path);
  const std::string writer_contents{std::istreambuf_iterator<char>(writers),
                                    std::istreambuf_iterator<char>()};
  EXPECT_EQ(writer_contents, "owner\n");

  struct stat final_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &final_stat), 0);
  EXPECT_EQ(original_stat.st_dev, final_stat.st_dev);
  EXPECT_EQ(original_stat.st_ino, final_stat.st_ino);
}

TEST_F(FileLockTest, StaleLockFileDoesNotBlockNewLock) {
  // Create a stale lock file (simulating a process that crashed)
  std::filesystem::create_directories(lock_path_.parent_path());
  std::ofstream stale_file(lock_path_);
  stale_file << "stale lock data";
  stale_file.close();

  // New lock should still be able to acquire (flock doesn't persist across process death)
  FileLock lock(lock_path_);
  bool acquired = lock.Acquire();
  EXPECT_TRUE(acquired);
  EXPECT_TRUE(lock.IsHeld());
}

TEST_F(FileLockTest, LockFileCanBeReusedAfterRelease) {
  // First lock cycle
  {
    FileLock lock(lock_path_);
    EXPECT_TRUE(lock.Acquire());
  }

  // File should still exist
  EXPECT_TRUE(std::filesystem::exists(lock_path_));

  // Second lock cycle should work
  {
    FileLock lock(lock_path_);
    EXPECT_TRUE(lock.Acquire());
  }
}

// =============================================================================
// Inode Validation Tests
// =============================================================================

TEST_F(FileLockTest, InodeValidationRecoveryOnMismatch) {
  // This test verifies that FileLock correctly detects inode mismatch and
  // recovers by reopening and reacquiring on the correct file.
  //
  // To trigger inode mismatch, we need the FileLock to already have an open fd
  // on a file, then replace the file on disk so the fd points to an orphaned
  // inode. On the next Acquire(), ValidateLockInode() should detect the mismatch,
  // close the stale fd, reopen the new file, and successfully acquire.

  const auto kTimeout = std::chrono::seconds(5);

  // Acquire the lock so the FileLock opens a fd on the original file.
  FileLock lock(lock_path_, kTimeout);
  ASSERT_TRUE(lock.Acquire());

  // Record the original inode.
  struct stat original_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &original_stat), 0);

  // Release the flock but keep the fd open (fd_ still points to original inode).
  lock.Release();
  EXPECT_FALSE(lock.IsHeld());

  // Replace the lock file on disk — new file gets a different inode.
  std::filesystem::remove(lock_path_);
  {
    std::ofstream new_file(lock_path_);
    new_file << "replaced";
  }

  // Verify the file on disk now has a different inode.
  struct stat new_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &new_stat), 0);
  EXPECT_NE(original_stat.st_ino, new_stat.st_ino);

  // Acquire again — the internal fd still points to the old (orphaned) inode.
  // Acquire() should: flock the orphaned inode (succeeds since no contention),
  // call ValidateLockInode() which detects the inode mismatch, then recover by
  // closing the stale fd, reopening the new file, and acquiring the flock on it.
  bool acquired = lock.Acquire();
  EXPECT_TRUE(acquired);
  EXPECT_TRUE(lock.IsHeld());

  // Verify that the lock is held on the canonical file by checking we
  // cannot get a non-blocking exclusive flock on it.
  int verify_fd = open(lock_path_.c_str(), O_RDWR);
  ASSERT_GE(verify_fd, 0);
  int flock_result = flock(verify_fd, LOCK_EX | LOCK_NB);
  EXPECT_EQ(flock_result, -1);
  EXPECT_TRUE(errno == EWOULDBLOCK || errno == EAGAIN);
  close(verify_fd);

  lock.Release();
}

TEST_F(FileLockTest, WaitMovesToAReplacementLockFile) {
  // Another process can replace the lock file while this process waits on a busy inode.
  // One Acquire() call must move to the new file. This recovery is what the removed retry
  // loop gave, and it must not need a second acquisition.
  //
  // The test gates on the log instead of on a sleep, because the waiter must already hold a
  // descriptor on the original inode before the replacement. The gate reports the first
  // backoff, so it does not depend on the timeout. The timeout only caps the cost of a
  // regression, and the whole target must stay inside its Bazel "short" limit.
  const auto kTimeout = std::chrono::seconds(10);
  const auto log_path = temp_dir_->fs_path() / "replacement.log";
  const auto kLogTimeout = std::chrono::duration_cast<std::chrono::milliseconds>(kIpcTimeout);

  // This holder keeps the original inode. Its lock does not guard a replacement file.
  // Acquire before the log redirect, so a failure here cannot leave the redirect in place.
  FileLock orphaned_holder(lock_path_);
  ASSERT_TRUE(orphaned_holder.Acquire());

  auto& logger = torch_neuronx::NeuronLogger::getInstance();
  logger.setLogLevel(torch_neuronx::LogLevel::DEBUG);
  logger.setLogFile(log_path.string());

  FileLock waiter(lock_path_, kTimeout);
  std::atomic<bool> acquired{false};
  // Acquire() throws on an I/O error. Catch it here, because an exception that leaves this
  // thread would end the whole test binary.
  std::atomic<bool> threw{false};
  std::thread waiter_thread([&]() {
    try {
      acquired = waiter.Acquire();
    } catch (...) {
      threw = true;
    }
  });

  // The first contention report proves that the waiter opened the original file and that
  // flock() failed on it. Only then can the replacement exercise the recovery path.
  const bool waiter_blocked =
      WaitForFileContents(log_path, "Lock contention, retrying", kLogTimeout);

  // Replace the lock file. The replacement carries no lock, so the canonical lock is free.
  std::filesystem::remove(lock_path_);
  {
    std::ofstream replacement(lock_path_);
    replacement << "replacement";
  }

  waiter_thread.join();
  logger.setLogFile("");
  logger.setLogLevel(torch_neuronx::LogLevel::WARNING);

  ASSERT_FALSE(threw.load()) << "Acquire() raised an I/O error";
  ASSERT_TRUE(waiter_blocked) << "The waiter never blocked on the original inode";
  EXPECT_TRUE(acquired.load()) << "The waiter stayed on the orphaned inode";
  EXPECT_TRUE(waiter.IsHeld());
  EXPECT_TRUE(orphaned_holder.IsHeld());

  // The recovery path must be the reason the waiter acquired. Without this check the test
  // passes when the waiter opens the replacement directly and never recovers.
  std::ifstream log(log_path);
  const std::string log_contents{std::istreambuf_iterator<char>(log),
                                 std::istreambuf_iterator<char>()};
  EXPECT_NE(log_contents.find("Lock file replaced during the wait"), std::string::npos)
      << "Acquire() did not move to the replacement file";

  waiter.Release();
}

TEST_F(FileLockTest, ContendedTimeoutsPreserveCanonicalOwner) {
  constexpr int kNumWaiters = 5;
  const auto kShortTimeout = std::chrono::seconds(1);

  FileLock initial_holder(lock_path_);
  ASSERT_TRUE(initial_holder.Acquire());
  struct stat original_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &original_stat), 0);

  std::vector<std::unique_ptr<FileLock>> locks;
  locks.reserve(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    locks.push_back(std::make_unique<FileLock>(lock_path_, kShortTimeout));
  }

  std::atomic<bool> start_race{false};
  std::atomic<int> acquisition_errors{0};
  std::vector<std::atomic<bool>> acquired(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    acquired[i] = false;
  }

  std::vector<std::thread> threads;
  threads.reserve(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    threads.emplace_back([&, i]() {
      while (!start_race.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      try {
        acquired[i] = locks[i]->Acquire();
      } catch (...) {
        acquisition_errors++;
      }
    });
  }

  start_race = true;
  for (auto& thread : threads) {
    thread.join();
  }

  EXPECT_EQ(acquisition_errors.load(), 0);
  int success_count = 0;
  for (int i = 0; i < kNumWaiters; ++i) {
    success_count += acquired[i].load() ? 1 : 0;
  }
  EXPECT_EQ(success_count, 0);

  struct stat contended_stat;
  ASSERT_EQ(stat(lock_path_.c_str(), &contended_stat), 0);
  EXPECT_EQ(original_stat.st_dev, contended_stat.st_dev);
  EXPECT_EQ(original_stat.st_ino, contended_stat.st_ino);

  int test_fd = open(lock_path_.c_str(), O_RDWR);
  ASSERT_GE(test_fd, 0) << "Failed to open lock file for verification";
  const int flock_result = flock(test_fd, LOCK_EX | LOCK_NB);
  const int flock_errno = errno;
  EXPECT_EQ(flock_result, -1);
  EXPECT_TRUE(flock_errno == EWOULDBLOCK || flock_errno == EAGAIN);
  close(test_fd);

  initial_holder.Release();
  EXPECT_TRUE(locks.front()->Acquire());
  locks.front()->Release();
}

// =============================================================================
// Stress Tests
// =============================================================================

TEST_F(FileLockTest, StressTestManyThreadsManyIterations) {
  constexpr int kNumThreads = 10;
  constexpr int kIterationsPerThread = 20;
  std::atomic<int> total_acquisitions{0};

  auto worker = [&]() {
    for (int i = 0; i < kIterationsPerThread; ++i) {
      FileLock lock(lock_path_);
      if (lock.Acquire()) {
        total_acquisitions++;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        lock.Release();
      }
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(worker);
  }

  for (auto& thread : threads) {
    thread.join();
  }

  // All acquisitions should succeed
  EXPECT_EQ(total_acquisitions.load(), kNumThreads * kIterationsPerThread);
}

TEST_F(FileLockTest, StressTestRapidAcquireRelease) {
  constexpr int kIterations = 100;

  for (int i = 0; i < kIterations; ++i) {
    FileLock lock(lock_path_);
    EXPECT_TRUE(lock.Acquire());
    EXPECT_TRUE(lock.IsHeld());
    lock.Release();
    EXPECT_FALSE(lock.IsHeld());
  }
}

}  // namespace
}  // namespace at::neuron
