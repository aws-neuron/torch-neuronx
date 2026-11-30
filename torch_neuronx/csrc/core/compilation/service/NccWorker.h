#pragma once

#include <sys/types.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace at::neuron {

namespace utils {
class EnvironmentSnapshot;
}  // namespace utils

// The neuronx-cc worker (torch_neuronx/compilation_service/ncc_worker.py) of a compilation
// service. The worker imports the compiler once and forks each compile, so a compile does not pay
// the Python import time of the compiler. It runs with the environment that the service had when it
// created the worker. The first compile starts it, and the service stops it. A worker that fails
// to start, or exits before its first hello, is not started again. Each later compile runs
// neuronx-cc directly.
class NccWorker {
 public:
  // Returns nullptr when the worker cannot be used in this environment. The script is
  // compilation_service/ncc_worker.py next to the library that holds this code (torch_neuronx/_C).
  static std::shared_ptr<NccWorker> Create(std::shared_ptr<const utils::EnvironmentSnapshot> env);
  static std::shared_ptr<NccWorker> Create(std::shared_ptr<const utils::EnvironmentSnapshot> env,
                                           const std::string& script);

  ~NccWorker();
  NccWorker(const NccWorker&) = delete;
  NccWorker& operator=(const NccWorker&) = delete;

  // Runs args (args[0] is "neuronx-cc") in working_dir through the worker. Returns false when the
  // worker did not run the compiler: then the caller runs the command directly. Each request
  // decides for itself, so a failure affects only that request. Throws std::runtime_error when the
  // compile fails.
  bool TryExecute(const std::vector<std::string>& args, const std::string& context,
                  const std::string& working_dir);

 private:
  NccWorker(std::shared_ptr<const utils::EnvironmentSnapshot> env, std::string interpreter,
            std::string script, std::string dir);

  // Returns a connection to the worker after its hello, or -1.
  int Connect();
  bool Start();   // requires mutex_
  void Retire();  // requires mutex_

  const std::shared_ptr<const utils::EnvironmentSnapshot> env_;
  const std::string interpreter_;
  const std::string script_;
  const std::string dir_;  // private to this process; holds the sockets and worker.log

  std::mutex mutex_;  // guards the members below
  pid_t pid_ = -1;
  std::string socket_path_;
  std::vector<pid_t> retired_;  // workers that can still serve the compiles they accepted
  uint64_t starts_ = 0;
  // Set by each start and cleared by the first hello of that worker, so a worker that cannot
  // start or cannot import the compiler costs one spawn.
  bool failed_ = false;
};

}  // namespace at::neuron
