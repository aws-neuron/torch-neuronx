#include "torch_neuronx/csrc/core/utils/Environment.h"

#include <pthread.h>

#include <mutex>

extern "C" char** environ;

namespace at::neuron::utils {

namespace {

thread_local bool is_worker_thread = false;
// The copy of the outer EnvironmentScope on this thread, or null.
thread_local const std::shared_ptr<const EnvironmentSnapshot>* scope_snapshot = nullptr;
thread_local uint64_t environ_comparison_count = 0;

std::mutex& SnapshotMutex() {
  static std::mutex mutex;
  return mutex;
}

std::shared_ptr<const EnvironmentSnapshot>& LatestSnapshot() {
  static std::shared_ptr<const EnvironmentSnapshot> latest;
  return latest;
}

// A fork() while another thread holds the mutex must not leave it locked in the child.
void InstallForkHandlers() {
  static std::once_flag once;
  std::call_once(once, [] {
    pthread_atfork([] { SnapshotMutex().lock(); }, [] { SnapshotMutex().unlock(); },
                   [] { SnapshotMutex().unlock(); });
  });
}

// Make the first copy at library load, on the thread that imports torch_neuronx.
[[maybe_unused]] const bool kFirstSnapshot = (CurrentEnvironment(), true);

}  // namespace

EnvironmentSnapshot::EnvironmentSnapshot(char* const* env) {
  for (char* const* entry = env; entry != nullptr && *entry != nullptr; ++entry) {
    source_entries_.push_back(*entry);
    entries_.emplace_back(*entry);
  }
  envp_.reserve(entries_.size() + 1);
  for (auto& entry : entries_) {
    envp_.push_back(entry.data());
  }
  envp_.push_back(nullptr);
  values_.reserve(entries_.size());
  for (const auto& entry : entries_) {
    const std::string_view view(entry);
    const size_t separator = view.find('=');
    if (separator != std::string_view::npos) {
      values_.emplace(view.substr(0, separator), view.substr(separator + 1));
    }
  }
}

std::optional<std::string> EnvironmentSnapshot::Get(std::string_view name) const {
  if (name.find('=') != std::string_view::npos) {
    // getenv() matches such a name against the start of an entry. The index cannot.
    for (const auto& entry : entries_) {
      if (entry.size() > name.size() && entry[name.size()] == '=' &&
          std::string_view(entry).substr(0, name.size()) == name) {
        return entry.substr(name.size() + 1);
      }
    }
    return std::nullopt;
  }
  const auto it = values_.find(name);
  if (it == values_.end()) {
    return std::nullopt;
  }
  return std::string(it->second);
}

bool EnvironmentSnapshot::HasSameEntries(char* const* env) const {
  size_t index = 0;
  for (char* const* entry = env; entry != nullptr && *entry != nullptr; ++entry, ++index) {
    if (index >= source_entries_.size() || source_entries_[index] != *entry) {
      return false;
    }
  }
  return index == source_entries_.size();
}

std::shared_ptr<const EnvironmentSnapshot> CurrentEnvironment() {
  if (scope_snapshot != nullptr) {
    return *scope_snapshot;
  }
  InstallForkHandlers();
  std::lock_guard<std::mutex> lock(SnapshotMutex());
  auto& latest = LatestSnapshot();
  if (latest != nullptr && !is_worker_thread) {
    ++environ_comparison_count;
  }
  if (latest == nullptr || (!is_worker_thread && !latest->HasSameEntries(environ))) {
    latest = std::make_shared<const EnvironmentSnapshot>(environ);
  }
  return latest;
}

std::optional<std::string> GetEnv(const char* name) {
  if (scope_snapshot != nullptr) {
    return (*scope_snapshot)->Get(name);
  }
  return CurrentEnvironment()->Get(name);
}

EnvironmentScope::EnvironmentScope() {
  if (scope_snapshot == nullptr) {
    snapshot_ = CurrentEnvironment();
    scope_snapshot = &snapshot_;
  }
}

EnvironmentScope::~EnvironmentScope() {
  if (scope_snapshot == &snapshot_) {
    scope_snapshot = nullptr;
  }
}

uint64_t EnvironComparisonCountForTesting() { return environ_comparison_count; }

void MarkEnvironmentWorkerThread() { is_worker_thread = true; }

}  // namespace at::neuron::utils
