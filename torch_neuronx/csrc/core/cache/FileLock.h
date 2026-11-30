#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>

namespace at::neuron {

// Thrown when a lock wait ends without the lock.
//
// The holder can still be alive and make progress, so this condition is temporary.
// A caller must not record it as a permanent failure of the work under the lock.
class LockTimeoutError : public std::runtime_error {
 public:
  explicit LockTimeoutError(const std::string& message) : std::runtime_error(message) {}
};

// RAII file lock for cross-process synchronization.
//
// This class provides exclusive file locking using POSIX flock() for
// coordinating compilation across multiple processes.
class FileLock {
 public:
  // Default total time to wait for the lock.
  //
  // A waiter never breaks the lock, so this value must exceed the longest expected
  // compile. A smaller value makes a waiter give up while the holder still works.
  // The holder has no time limit of its own, so keep headroom here.
  static constexpr int kDefaultTimeoutSeconds = 12000;

  // Constructs a FileLock for the given path.
  //
  // Args:
  //   lock_path: Path to the lock file (will be created if it doesn't exist)
  //   timeout: Total time that one Acquire() call waits for the lock
  explicit FileLock(const std::filesystem::path& lock_path,
                    std::chrono::seconds timeout = std::chrono::seconds(kDefaultTimeoutSeconds));

  // Destructor releases the lock if held.
  ~FileLock();

  // FileLock is not copyable (file descriptors can't be safely copied).
  FileLock(const FileLock&) = delete;
  FileLock& operator=(const FileLock&) = delete;

  // FileLock is movable.
  FileLock(FileLock&& other) noexcept;
  FileLock& operator=(FileLock&& other) noexcept;

  // Acquires the lock. Blocks until the lock is free or the timeout expires.
  //
  // Args:
  //   ready: An optional predicate. Acquire calls it after each unsuccessful try. When it
  //     returns true, Acquire stops the wait and returns true without the lock.
  //
  // Returns:
  //   true if the lock was acquired, or if ready() returned true. IsHeld() tells which.
  //   false if the lock was not free before the timeout
  //
  // Throws:
  //   std::runtime_error if there's an I/O error (not timeout)
  bool Acquire(const std::function<bool()>& ready = {});

  // Releases the lock if held.
  void Release();

  // Returns true if this instance currently holds the lock.
  bool IsHeld() const { return is_held_; }

  // Returns the lock file path.
  const std::filesystem::path& GetLockPath() const { return lock_path_; }

  // Gets the total lock timeout from the environment.
  // Uses TORCH_NEURONX_NEFF_CACHE_LOCK_TIMEOUT or defaults to kDefaultTimeoutSeconds.
  // The value is the time until the wait gives up. It is not a retry interval.
  static std::chrono::seconds GetLockTimeoutFromEnv();

 private:
  // Opens or creates the lock file.
  void OpenLockFile();

  // Closes the lock file descriptor.
  void CloseLockFile();

  // Validates that fd_ points to the same inode as lock_path_ on disk.
  //
  // This check is necessary to detect orphaned lock scenarios where our flock()
  // succeeds on a deleted file. flock() locks are per-inode, not per-path, so if
  // another process deleted our lock file and created a new one, we may hold a
  // lock on the old (orphaned) inode while the true lock file has a different
  // inode. This could cause multiple processes to think they hold exclusive locks.
  //
  // Returns:
  //   true if fd_ and lock_path_ have the same inode (lock is valid)
  //   false if inodes differ or stat fails (lock is on orphaned inode)
  bool ValidateLockInode() const;

  // Reports whether lock_path_ now names a file other than fd_.
  //
  // Another process can replace the lock file while this process waits for a busy inode.
  // The wait must then move to the new file, because flock() locks an inode and not a
  // pathname.
  //
  // A stat failure gives false. The path can be absent for a moment during a replacement.
  // A new file at lock_path_ would let this process lock an inode that the holder of the
  // old inode does not hold, which is the split-brain this class must prevent.
  bool PathPointsToAnotherInode() const;

  std::filesystem::path lock_path_;
  std::chrono::seconds timeout_;
  int fd_{-1};
  bool is_held_{false};
};

// RAII guard for automatic lock acquisition and release.
class FileLockGuard {
 public:
  // Constructs a guard and acquires the lock.
  //
  // The guard makes one acquisition. FileLock::Acquire() already waits for the whole
  // timeout, and it recovers on its own when another process replaces the lock file.
  // A second acquisition would only add another timeout to the wait.
  //
  // Args:
  //   lock_path: Path to the lock file
  //   timeout: Total time to wait for the lock
  //   ready: An optional predicate (refer to FileLock::Acquire). When it returns true, the
  //     constructor returns without the lock. Then IsHeld() returns false.
  //
  // Throws:
  //   LockTimeoutError if the lock is not free before the timeout
  explicit FileLockGuard(const std::filesystem::path& lock_path,
                         std::chrono::seconds timeout = FileLock::GetLockTimeoutFromEnv(),
                         const std::function<bool()>& ready = {});

  // Destructor releases the lock.
  ~FileLockGuard() = default;

  // FileLockGuard is not copyable or movable.
  FileLockGuard(const FileLockGuard&) = delete;
  FileLockGuard& operator=(const FileLockGuard&) = delete;
  FileLockGuard(FileLockGuard&&) = delete;
  FileLockGuard& operator=(FileLockGuard&&) = delete;

  // Returns true if lock is held.
  bool IsHeld() const { return lock_.IsHeld(); }

 private:
  FileLock lock_;
};

}  // namespace at::neuron
