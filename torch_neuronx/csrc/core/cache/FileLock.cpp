#include "FileLock.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"

namespace at::neuron {

FileLock::FileLock(const std::filesystem::path& lock_path, std::chrono::seconds timeout)
    : lock_path_(lock_path), timeout_(timeout) {}

FileLock::~FileLock() {
  Release();
  CloseLockFile();
}

FileLock::FileLock(FileLock&& other) noexcept
    : lock_path_(std::move(other.lock_path_)),
      timeout_(other.timeout_),
      fd_(other.fd_),
      is_held_(other.is_held_) {
  other.fd_ = -1;
  other.is_held_ = false;
}

FileLock& FileLock::operator=(FileLock&& other) noexcept {
  if (this != &other) {
    Release();
    CloseLockFile();

    lock_path_ = std::move(other.lock_path_);
    timeout_ = other.timeout_;
    fd_ = other.fd_;
    is_held_ = other.is_held_;

    other.fd_ = -1;
    other.is_held_ = false;
  }
  return *this;
}

std::chrono::seconds FileLock::GetLockTimeoutFromEnv() {
  static const std::chrono::seconds cache_timeout = []() {
    const auto timeout_env = utils::GetEnv("TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT");
    if (timeout_env) {
      char* end;
      long timeout_seconds = std::strtol(timeout_env->c_str(), &end, 10);
      if (end != timeout_env->c_str() && *end == '\0' && timeout_seconds > 0) {
        return std::chrono::seconds(timeout_seconds);
      }
      TORCH_NEURONX_WARN("Invalid TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT value",
                         "value=", *timeout_env);
    }
    return std::chrono::seconds(kDefaultTimeoutSeconds);
  }();
  return cache_timeout;
}

void FileLock::OpenLockFile() {
  if (fd_ >= 0) {
    return;  // Already open.
  }

  // Create parent directories if they don't exist.
  std::error_code ec;
  std::filesystem::create_directories(lock_path_.parent_path(), ec);
  if (ec) {
    throw std::runtime_error("Failed to create lock directory: " +
                             lock_path_.parent_path().string() + " (" + ec.message() + ")");
  }

  // Verify the directory was actually created
  if (!std::filesystem::is_directory(lock_path_.parent_path(), ec) || ec) {
    throw std::runtime_error("Lock directory does not exist after creation attempt: " +
                             lock_path_.parent_path().string());
  }

  // Open or create the lock file.
  // O_RDWR is required for flock() to work properly on some systems.
  // O_CREAT creates the file if it doesn't exist.
  // The process that publishes the cache entry owns the lock. Compiler
  // subprocesses must not extend that ownership after exec.
  fd_ = open(lock_path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open lock file: " + lock_path_.string() + " (" +
                             std::string(strerror(errno)) + ")");
  }

  TORCH_NEURONX_DEBUG("Lock file opened", "path=", lock_path_.string(), "fd=", fd_);
}

void FileLock::CloseLockFile() {
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
    TORCH_NEURONX_DEBUG("Lock file closed", "path=", lock_path_.string());
  }
}

bool FileLock::ValidateLockInode() const {
  // Validate that our fd still points to the canonical lock file (the file at lock_path_).
  // This detects external deletion and recreation that leaves this descriptor
  // referring to an orphaned inode.
  struct stat fd_stat, path_stat;
  if (fstat(fd_, &fd_stat) != 0) {
    TORCH_NEURONX_DEBUG("Lock inode validation: fstat failed", "path=", lock_path_.string(),
                        "error=", strerror(errno));
    return false;
  }
  if (stat(lock_path_.c_str(), &path_stat) != 0) {
    TORCH_NEURONX_DEBUG("Lock inode validation: stat failed", "path=", lock_path_.string(),
                        "error=", strerror(errno));
    return false;
  }
  if (fd_stat.st_ino != path_stat.st_ino || fd_stat.st_dev != path_stat.st_dev) {
    TORCH_NEURONX_DEBUG("Lock inode mismatch", "path=", lock_path_.string(),
                        "fd_inode=", fd_stat.st_ino, "path_inode=", path_stat.st_ino,
                        "fd_dev=", fd_stat.st_dev, "path_dev=", path_stat.st_dev);
    return false;
  }
  return true;
}

bool FileLock::PathPointsToAnotherInode() const {
  struct stat fd_stat, path_stat;
  if (fstat(fd_, &fd_stat) != 0) {
    return false;
  }
  if (stat(lock_path_.c_str(), &path_stat) != 0) {
    // The path is absent. Keep the current descriptor. A new file here could give this
    // process a lock that the holder of the old inode does not hold.
    return false;
  }
  return fd_stat.st_ino != path_stat.st_ino || fd_stat.st_dev != path_stat.st_dev;
}

bool FileLock::Acquire(const std::function<bool()>& ready) {
  if (is_held_) {
    return true;
  }

  OpenLockFile();

  auto start_time = std::chrono::steady_clock::now();
  auto deadline = start_time + timeout_;

  // Try again with a backoff that doubles after each try, with a cap of 1 s. A waiter tries the
  // lock and calls ready() at most 1 s after the holder releases the lock or stores its result.
  constexpr auto kInitialRetryDelay = std::chrono::milliseconds(10);
  constexpr auto kMaxRetryDelay = std::chrono::milliseconds(1000);
  auto retry_delay = kInitialRetryDelay;

  // Report the wait about ten times across the timeout. The default log level is WARNING,
  // so a long wait must be visible at that level.
  const auto log_interval =
      std::max(std::chrono::milliseconds(500),
               std::chrono::duration_cast<std::chrono::milliseconds>(timeout_) / 10);
  auto last_log = start_time;

  while (true) {
    // Try non-blocking lock first.
    int result = flock(fd_, LOCK_EX | LOCK_NB);

    if (result == 0) {
      // Validate the inode in case another actor replaced the lock pathname.
      if (ValidateLockInode()) {
        is_held_ = true;
        TORCH_NEURONX_DEBUG("Lock acquired", "path=", lock_path_.string());
        return true;
      }
      // Inode mismatch or stat failed - release orphaned lock, reopen,
      // and fall through to timeout check and backoff before retrying.
      int unlock_result = flock(fd_, LOCK_UN);
      if (unlock_result != 0) {
        TORCH_NEURONX_WARN("Failed to release lock", "path=", lock_path_.string(),
                           "error=", strerror(errno));
      }
      CloseLockFile();
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      OpenLockFile();
    } else if (errno != EWOULDBLOCK && errno != EAGAIN) {
      // Real error (not just lock contention).
      throw std::runtime_error("Failed to acquire lock: " + lock_path_.string() + " (" +
                               std::string(strerror(errno)) + ")");
    } else if (PathPointsToAnotherInode()) {
      // Another process replaced the lock file. Wait on the file that lock_path_ names now,
      // because the old inode is orphaned. Fall through to the timeout check and the backoff.
      TORCH_NEURONX_WARN("Lock file replaced during the wait", "path=", lock_path_.string());
      CloseLockFile();
      OpenLockFile();
    }

    // The holder can complete the work of this lock before it releases the lock. Then a wait
    // for the lock only puts this process in a queue.
    if (ready && ready()) {
      return true;
    }

    // Check if we've exceeded the timeout.
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start_time);
      TORCH_NEURONX_WARN("Lock acquisition timed out", "path=", lock_path_.string(),
                         "elapsed_seconds=", elapsed.count(), "timeout_seconds=", timeout_.count());

      // A process that exits cannot leave a stale flock behind: the kernel releases
      // its lock when the last owning file descriptor closes. Unlinking a contended
      // lock file would instead let two live processes lock different inodes.
      CloseLockFile();
      return false;
    }

    if (now - last_log >= log_interval) {
      TORCH_NEURONX_WARN("Waiting for the lock", "path=", lock_path_.string(), "elapsed_seconds=",
                         std::chrono::duration_cast<std::chrono::seconds>(now - start_time).count(),
                         "timeout_seconds=", timeout_.count());
      last_log = now;
    }

    // Wait before retrying with exponential backoff.
    auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    auto actual_delay = std::min({retry_delay, remaining, kMaxRetryDelay});

    TORCH_NEURONX_DEBUG("Lock contention, retrying", "path=", lock_path_.string(),
                        "delay_ms=", actual_delay.count());

    std::this_thread::sleep_for(actual_delay);

    retry_delay = std::min(retry_delay * 2, kMaxRetryDelay);
  }
}

void FileLock::Release() {
  if (!is_held_) {
    return;
  }

  if (fd_ >= 0) {
    int result = flock(fd_, LOCK_UN);
    if (result != 0) {
      TORCH_NEURONX_WARN("Failed to release lock", "path=", lock_path_.string(),
                         "error=", strerror(errno));
    } else {
      TORCH_NEURONX_DEBUG("Lock released", "path=", lock_path_.string());
    }
  }

  is_held_ = false;
}

FileLockGuard::FileLockGuard(const std::filesystem::path& lock_path, std::chrono::seconds timeout,
                             const std::function<bool()>& ready)
    : lock_(lock_path, timeout) {
  if (!lock_.Acquire(ready)) {
    throw LockTimeoutError("FileLockGuard: no lock for " + lock_path.string() + " in " +
                           std::to_string(timeout.count()) +
                           "s. Another process holds it. Increase "
                           "TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT, or examine the holder.");
  }
}

}  // namespace at::neuron
