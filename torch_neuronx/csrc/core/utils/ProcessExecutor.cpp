#include "torch_neuronx/csrc/core/utils/ProcessExecutor.h"

#include <poll.h>
#include <unistd.h>

#include <cerrno>

#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"

// The upstream-test env-lock preload exports this helper. It takes a consistent
// current environment snapshot, repairs a temporarily missing PATH from an
// immutable baseline, and resolves the executable for the intended child CWD.
// The weak reference preserves the normal non-preloaded path.
extern "C" int torch_neuronx_posix_spawn_with_stable_environ(
    pid_t* pid, const char* file, const posix_spawn_file_actions_t* file_actions,
    const posix_spawnattr_t* attrp, char* const argv[], const char* working_dir)
    __attribute__((weak));

namespace at::neuron {

std::string ProcessExecutor::ResolveExecutable(const std::string& file,
                                               const utils::EnvironmentSnapshot& env,
                                               const std::string& working_dir) {
  if (file.empty() || file.find('/') != std::string::npos) {
    return file;
  }
  const std::string path = env.Get("PATH").value_or("/bin:/usr/bin");
  size_t start = 0;
  while (start <= path.size()) {
    size_t end = path.find(':', start);
    if (end == std::string::npos) end = path.size();
    std::string directory = path.substr(start, end - start);
    if (directory.empty()) directory = ".";
    const std::string candidate = directory + "/" + file;
    const std::string checked =
        (candidate[0] != '/' && !working_dir.empty()) ? working_dir + "/" + candidate : candidate;
    if (access(checked.c_str(), X_OK) == 0) {
      return candidate;
    }
    start = end + 1;
  }
  return file;
}

// PipeManager implementation

PipeManager::PipeManager(int flags) {
  if (pipe2(fds_, flags) == -1) {
    throw std::runtime_error("Failed to create pipe: " + std::string(strerror(errno)));
  }
}

PipeManager::~PipeManager() {
  CloseRead();
  CloseWrite();
}

PipeManager::PipeManager(PipeManager&& other) noexcept {
  fds_[0] = other.fds_[0];
  fds_[1] = other.fds_[1];
  other.fds_[0] = kInvalidFd;
  other.fds_[1] = kInvalidFd;
}

void PipeManager::CloseRead() {
  if (fds_[0] != kInvalidFd) {
    close(fds_[0]);
    fds_[0] = kInvalidFd;
  }
}

void PipeManager::CloseWrite() {
  if (fds_[1] != kInvalidFd) {
    close(fds_[1]);
    fds_[1] = kInvalidFd;
  }
}

// ProcessExecutor implementation

void ProcessExecutor::Execute(const std::vector<std::string>& args, const std::string& context,
                              const std::string& working_dir) {
  if (args.empty()) {
    throw std::runtime_error("No command arguments provided");
  }

  // Convert args to char* array for posix_spawn (same format as execvp)
  std::vector<char*> argv;
  for (const auto& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  // Create pipes using RAII
  PipeManager stdout_pipe, stderr_pipe;

  // RAII for posix_spawn_file_actions_t so destroy runs on every exit path.
  struct FileActionsGuard {
    posix_spawn_file_actions_t actions{};
    bool inited{false};
    int Init() {
      int rc = posix_spawn_file_actions_init(&actions);
      inited = (rc == 0);
      return rc;
    }
    ~FileActionsGuard() {
      if (inited) posix_spawn_file_actions_destroy(&actions);
    }
  };

  // Set up file actions for the spawned child. posix_spawn avoids fork()'s
  // copy-on-write of the parent's address space.
  FileActionsGuard guard;
  int rc = guard.Init();
  if (rc != 0) {
    throw std::runtime_error("posix_spawn_file_actions_init failed: " + std::string(strerror(rc)));
  }

  // Helper: throw on non-zero rc from posix_spawn_file_actions_*.
  auto check = [](int rc, const char* op) {
    if (rc != 0) {
      throw std::runtime_error(std::string("posix_spawn_file_actions_") + op +
                               " failed: " + strerror(rc));
    }
  };

  // Redirect stdout and stderr to pipes (dup2 actions execute in registration
  // order; close actions below run after dup2 so STDOUT/STDERR retain the pipe).
  check(posix_spawn_file_actions_adddup2(&guard.actions, stdout_pipe.write_fd(), STDOUT_FILENO),
        "adddup2(stdout)");
  check(posix_spawn_file_actions_adddup2(&guard.actions, stderr_pipe.write_fd(), STDERR_FILENO),
        "adddup2(stderr)");

  // Close pipe ends the child doesn't need (parent's read fds, plus the
  // original write fds whose duplicates already live on STDOUT/STDERR_FILENO).
  check(posix_spawn_file_actions_addclose(&guard.actions, stdout_pipe.read_fd()),
        "addclose(stdout_read)");
  check(posix_spawn_file_actions_addclose(&guard.actions, stderr_pipe.read_fd()),
        "addclose(stderr_read)");
  check(posix_spawn_file_actions_addclose(&guard.actions, stdout_pipe.write_fd()),
        "addclose(stdout_write)");
  check(posix_spawn_file_actions_addclose(&guard.actions, stderr_pipe.write_fd()),
        "addclose(stderr_write)");

  // Set working directory if specified.
  if (!working_dir.empty()) {
    check(posix_spawn_file_actions_addchdir_np(&guard.actions, working_dir.c_str()), "addchdir_np");
  }

  pid_t pid;
  int err;
  if (torch_neuronx_posix_spawn_with_stable_environ != nullptr) {
    err = torch_neuronx_posix_spawn_with_stable_environ(&pid, argv[0], &guard.actions, nullptr,
                                                        argv.data(), working_dir.c_str());
  } else {
    // Do not read environ here: this runs on a compilation worker. posix_spawnp() would read
    // PATH and environ while Python can change them.
    const auto environment = utils::CurrentEnvironment();
    const std::string file = ResolveExecutable(args[0], *environment, working_dir);
    err =
        posix_spawn(&pid, file.c_str(), &guard.actions, nullptr, argv.data(), environment->Envp());
  }
  if (err != 0) {
    throw std::runtime_error("posix_spawn failed: " + std::string(strerror(err)));
  }

  WaitAndCheckResult(pid, stdout_pipe, stderr_pipe, context);
}

bool ProcessExecutor::ReadUntilEof(const std::vector<int>& fds, std::vector<std::string>& out,
                                   const std::string& context) {
  out.assign(fds.size(), "");
  std::vector<struct pollfd> pfds;
  for (int fd : fds) pfds.push_back({fd, POLLIN, 0});
  size_t open_fds = pfds.size();
  while (open_fds > 0) {
    int ret = poll(pfds.data(), pfds.size(), -1);
    if (ret < 0) {
      if (errno == EINTR) continue;
      TORCH_NEURONX_WARN("poll() failed during subprocess pipe read", "errno=", errno,
                         "context=", context);
      return false;
    }
    for (size_t i = 0; i < pfds.size(); i++) {
      if (pfds[i].fd < 0 || !(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      char buf[kPipeBufferSize];
      ssize_t n = read(pfds[i].fd, buf, sizeof(buf));
      if (n > 0) {
        out[i].append(buf, n);
        continue;
      }
      if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
      if (n < 0) {
        TORCH_NEURONX_WARN("read() failed during subprocess pipe read", "fd=", pfds[i].fd,
                           "errno=", errno, "context=", context);
      }
      pfds[i].fd = -1;  // EOF or a read error
      open_fds--;
    }
  }
  return true;
}

std::string ProcessExecutor::FailureMessage(const std::string& context, int exit_code,
                                            const std::string& stderr_output) {
  std::string error_msg = "Command failed";
  if (!context.empty()) {
    error_msg += " (" + context + ")";
  }
  error_msg += " with exit code " + std::to_string(exit_code);
  if (!stderr_output.empty()) {
    error_msg += ": " + stderr_output;
  }
  return error_msg;
}

void ProcessExecutor::WaitAndCheckResult(pid_t pid, PipeManager& stdout_pipe,
                                         PipeManager& stderr_pipe, const std::string& context) {
  stdout_pipe.CloseWrite();
  stderr_pipe.CloseWrite();

  std::vector<std::string> output;
  ReadUntilEof({stdout_pipe.read_fd(), stderr_pipe.read_fd()}, output, context);

  int status;
  if (waitpid(pid, &status, 0) == -1) {
    throw std::runtime_error("waitpid failed: " + std::string(strerror(errno)));
  }

  int exit_code = WEXITSTATUS(status);
  if (exit_code != 0) {
    throw std::runtime_error(FailureMessage(context, exit_code, output[1]));
  }
}

}  // namespace at::neuron
