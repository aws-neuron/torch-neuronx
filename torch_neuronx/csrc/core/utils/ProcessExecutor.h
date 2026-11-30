#pragma once

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace at::neuron {

namespace utils {
class EnvironmentSnapshot;
}  // namespace utils

// RAII owner of one file descriptor.
struct FdGuard {
  int fd = -1;
  explicit FdGuard(int f = -1) : fd(f) {}
  ~FdGuard() {
    if (fd >= 0) close(fd);
  }
  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  int release() {
    int f = fd;
    fd = -1;
    return f;
  }
};

// RAII wrapper for pipe file descriptors.
// Automatically creates a pipe on construction and closes both ends on destruction. The ends are
// close-on-exec by default, so a child that another thread spawns does not keep them open.
class PipeManager {
 public:
  explicit PipeManager(int flags = O_CLOEXEC);
  ~PipeManager();

  // Non-copyable, movable
  PipeManager(const PipeManager&) = delete;
  PipeManager& operator=(const PipeManager&) = delete;
  PipeManager(PipeManager&& other) noexcept;

  int read_fd() const { return fds_[0]; }
  int write_fd() const { return fds_[1]; }

  void CloseRead();
  void CloseWrite();

 private:
  static constexpr int kInvalidFd = -1;
  int fds_[2] = {kInvalidFd, kInvalidFd};
};

// Executes external commands and captures their output.
// Provides process management and error handling for subprocess execution.
class ProcessExecutor {
 public:
  // Executes a command and throws on failure.
  //
  // Args:
  //   args: Command arguments (first element is the executable)
  //   context: Optional context string to include in error message
  //   working_dir: Optional working directory for the command
  static void Execute(const std::vector<std::string>& args, const std::string& context = "",
                      const std::string& working_dir = "");

  // Reads each fd until EOF at the same time, so that a full pipe cannot block the writer, and
  // returns the data of each fd in out. Returns false when poll fails; out then has the data read
  // so far.
  static bool ReadUntilEof(const std::vector<int>& fds, std::vector<std::string>& out,
                           const std::string& context);

  // The exception message for a command that exits with exit_code.
  static std::string FailureMessage(const std::string& context, int exit_code,
                                    const std::string& stderr_output);

  // The path of file in the PATH of env, as execvp() finds it. A relative PATH entry is
  // relative to working_dir. Returns file when it has a slash or is not found.
  static std::string ResolveExecutable(const std::string& file,
                                       const utils::EnvironmentSnapshot& env,
                                       const std::string& working_dir);

 private:
  static constexpr size_t kPipeBufferSize = 1024;

  static void WaitAndCheckResult(pid_t pid, PipeManager& stdout_pipe, PipeManager& stderr_pipe,
                                 const std::string& context);
};

}  // namespace at::neuron
