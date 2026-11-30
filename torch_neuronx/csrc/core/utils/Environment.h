#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace at::neuron::utils {

// A copy of the process environment that does not change.
//
// glibc < 2.41 getenv() reads environ without a lock. When Python adds a variable to
// os.environ, glibc setenv() can move environ and free the old array. A getenv() or
// posix_spawn(environ) on a torch_neuronx worker thread can then read freed memory.
// Worker threads read this copy instead of environ.
class EnvironmentSnapshot {
 public:
  explicit EnvironmentSnapshot(char* const* env);
  // envp_ and values_ point into entries_.
  EnvironmentSnapshot(const EnvironmentSnapshot&) = delete;
  EnvironmentSnapshot& operator=(const EnvironmentSnapshot&) = delete;

  std::optional<std::string> Get(std::string_view name) const;

  // A null-terminated envp array for posix_spawn. It is valid while this object lives.
  char* const* Envp() const { return envp_.data(); }

  // True when env has the same entry pointers as the environ that made this copy.
  bool HasSameEntries(char* const* env) const;

 private:
  std::vector<std::string> entries_;
  std::vector<char*> envp_;
  std::vector<const char*> source_entries_;
  // Name to value. The views point into entries_. The first entry of a name wins, as in getenv().
  std::unordered_map<std::string_view, std::string_view> values_;
};

// Returns the current environment copy.
//
// On a worker thread, it returns the last copy and does not read environ. On another
// thread (for example the Python thread that dispatches ops), it first makes a new copy
// if environ changed. So a value there is as current as getenv().
std::shared_ptr<const EnvironmentSnapshot> CurrentEnvironment();

// Same result as getenv(name), from CurrentEnvironment().
std::optional<std::string> GetEnv(const char* name);

// Makes each GetEnv and CurrentEnvironment call on this thread use one environment copy.
//
// Out of a scope, each call on a dispatch thread compares environ with the copy. That
// comparison is one pass through environ. Hold a scope across the work of one op, so that the
// op pays for one pass. A change of environ during the scope takes effect when the scope ends.
// Do not hold a scope across a call into Python. Make a scope as a stack object, so that
// the thread that starts it also ends it. On a worker thread, a scope keeps the copy from
// its start.
class EnvironmentScope {
 public:
  EnvironmentScope();
  ~EnvironmentScope();
  EnvironmentScope(const EnvironmentScope&) = delete;
  EnvironmentScope& operator=(const EnvironmentScope&) = delete;

 private:
  // Null in a nested scope. The outer scope keeps the copy.
  std::shared_ptr<const EnvironmentSnapshot> snapshot_;
};

// The number of times that the calling thread compared environ with the copy. For tests.
uint64_t EnvironComparisonCountForTesting();

// Marks the calling thread as a torch_neuronx worker thread. Call it first in each thread
// that torch_neuronx starts.
void MarkEnvironmentWorkerThread();

}  // namespace at::neuron::utils
