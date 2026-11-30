#include "NeuronOpTracking.h"

#include <algorithm>
#include <atomic>
#include <iterator>
#include <stdexcept>

#include "NeuronLogging.h"
#include "OperationContext.h"
#include "concatenation/ConcatenationMetrics.h"
#include "metrics/NeuronMetrics.h"

namespace torch_neuronx {

// OpTrackerBase implementation
bool OpTrackerBase::has_been_tracked(const std::string& op_name) const {
  std::lock_guard<std::mutex> lock(tracker_mutex);
  return tracked_ops.find(op_name) != tracked_ops.end();
}

void OpTrackerBase::mark_as_tracked(const std::string& op_name) {
  std::lock_guard<std::mutex> lock(tracker_mutex);
  tracked_ops.insert(op_name);
}

std::unordered_set<std::string> OpTrackerBase::get_tracked_ops() const {
  std::lock_guard<std::mutex> lock(tracker_mutex);
  return tracked_ops;
}

void OpTrackerBase::clear() {
  std::lock_guard<std::mutex> lock(tracker_mutex);
  tracked_ops.clear();
}

// FallbackOpTracker singleton implementation
FallbackOpTracker& FallbackOpTracker::getInstance() {
  static FallbackOpTracker instance;
  return instance;
}

// ExecutedOpTracker singleton implementation
ExecutedOpTracker& ExecutedOpTracker::getInstance() {
  static ExecutedOpTracker instance;
  return instance;
}

// Helper functions implementation
bool shouldLogFallback(const std::string& op_name) {
  return !FallbackOpTracker::getInstance().has_been_tracked(op_name);
}

void markFallbackLogged(const std::string& op_name) {
  if (!FallbackOpTracker::getInstance().has_been_tracked(op_name)) {
    TORCH_NEURONX_FALLBACK_WARN(op_name);
  }
  FallbackOpTracker::getInstance().mark_as_tracked(op_name);
}

bool shouldLogExecuted(const std::string& op_name) {
  return !ExecutedOpTracker::getInstance().has_been_tracked(op_name);
}

void markExecutedLogged(const std::string& op_name) {
  ExecutedOpTracker::getInstance().mark_as_tracked(op_name);
}

void logOperationExecuted(const std::string& op_name) {
  if (shouldLogExecuted(op_name)) {
    markExecutedLogged(op_name);
  }
}

// ConcatenatedOpTracker singleton implementation
ConcatenatedOpTracker& ConcatenatedOpTracker::getInstance() {
  static ConcatenatedOpTracker instance;
  return instance;
}

void ConcatenatedOpTracker::configure(bool enabled, size_t max_records) {
  if (max_records == 0) {
    throw std::invalid_argument("The definition limit is zero. Set a positive limit.");
  }
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  if (enabled) definitions_.resize(max_records);
  enabled_ = enabled;
}

void ConcatenatedOpTracker::record_cached(
    uint64_t& id, const std::string& name,
    const std::vector<at::neuron::OperationContext*>& operations) {
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  if (!enabled_) return;
  if (auto* record = definitions_.find(id)) {
    ++record->formations;
    return;
  }
  ConcatDefinitionRecord record;
  record.name = name;
  record.formations = 1;
  record.original_ops.reserve(operations.size());
  for (auto* operation : operations) record.original_ops.push_back(operation->GetOpName());
  id = definitions_.push(std::move(record));
}

std::unordered_map<std::string, std::vector<std::string>>
ConcatenatedOpTracker::get_concatenated_ops() const {
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  std::unordered_map<std::string, std::vector<std::string>> result;
  definitions_.for_each([&](const auto& record) { result[record.name] = record.original_ops; });
  return result;
}

std::unordered_map<std::string, int64_t> ConcatenatedOpTracker::get_execution_counts() const {
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  std::unordered_map<std::string, int64_t> result;
  definitions_.for_each([&](const auto& record) { result[record.name] += record.formations; });
  return result;
}

uint64_t ConcatenatedOpTracker::dropped_records() const {
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  return definitions_.dropped();
}

void ConcatenatedOpTracker::clear() {
  std::lock_guard<std::mutex> lock(tracker_mutex_);
  definitions_.clear();
}

ConcatenationProfiler& ConcatenationProfiler::getInstance() {
  static ConcatenationProfiler instance;
  return instance;
}

bool ConcatenationProfiler::is_enabled() const {
  return ConcatenationMetrics::getInstance().profiling_enabled();
}

void ConcatenationProfiler::set_enabled(bool enabled, size_t max_samples, size_t max_types) {
  if (max_samples == 0 || max_types == 0) {
    throw std::invalid_argument("A profile limit is zero. Set positive sample and type limits.");
  }
  std::lock_guard<std::mutex> lock(profiler_mutex_);
  if (enabled) {
    for (auto& [name, profile] : profiles_) profile.samples.resize(max_samples);
    while (profiles_.size() > max_types) {
      auto last = std::prev(profiles_.end());
      dropped_types_ += last->second.invocation_count;
      profiles_.erase(last);
    }
    max_samples_ = max_samples;
    max_types_ = max_types;
  }
  ConcatenationMetrics::getInstance().set_profiling_enabled(enabled);
}

std::map<std::string, uint64_t> ConcatenationProfiler::status() const {
  std::lock_guard<std::mutex> lock(profiler_mutex_);
  return {{"enabled", is_enabled()},
          {"max_samples", max_samples_},
          {"max_types", max_types_},
          {"retained_types", profiles_.size()},
          {"dropped_types", dropped_types_}};
}

void ConcatenationProfiler::record(const std::string& concat_op_name, double merge_time_ns,
                                   int64_t group_size) {
  if (!is_enabled()) return;
  std::lock_guard<std::mutex> lock(profiler_mutex_);
  auto it = profiles_.find(concat_op_name);
  if (it == profiles_.end()) {
    if (profiles_.size() == max_types_) {
      ++dropped_types_;
      return;
    }
    ProfileHistory history;
    history.samples.resize(max_samples_);
    it = profiles_.emplace(concat_op_name, std::move(history)).first;
  }
  auto& profile = it->second;
  profile.samples.push({merge_time_ns, group_size});
  ++profile.invocation_count;
}

std::unordered_map<std::string, ConcatTypeProfile> ConcatenationProfiler::get_profiles() const {
  std::lock_guard<std::mutex> lock(profiler_mutex_);
  std::unordered_map<std::string, ConcatTypeProfile> result;
  for (const auto& [name, history] : profiles_) {
    auto& profile = result[name];
    profile.invocation_count = history.invocation_count;
    history.samples.for_each([&](const auto& sample) {
      profile.merge_times_ns.push_back(sample.merge_time_ns);
      profile.group_sizes.push_back(sample.group_size);
    });
  }
  return result;
}

void ConcatenationProfiler::clear() {
  std::lock_guard<std::mutex> lock(profiler_mutex_);
  profiles_.clear();
  dropped_types_ = 0;
}

void logConcatenationProfile(const std::string& concat_op_name, double merge_time_ns,
                             int64_t group_size) {
  ConcatenationProfiler::getInstance().record(concat_op_name, merge_time_ns, group_size);
}

std::unordered_map<std::string, ConcatTypeProfile> getConcatenationProfiles() {
  return ConcatenationProfiler::getInstance().get_profiles();
}

std::unordered_set<std::string> getFallbackOps() {
  return FallbackOpTracker::getInstance().get_tracked_ops();
}

std::unordered_set<std::string> getExecutedOps() {
  return ExecutedOpTracker::getInstance().get_tracked_ops();
}

std::unordered_map<std::string, std::vector<std::string>> getConcatenatedOps() {
  return ConcatenatedOpTracker::getInstance().get_concatenated_ops();
}

std::unordered_map<std::string, int64_t> getConcatenatedOpExecutionCounts() {
  return ConcatenatedOpTracker::getInstance().get_execution_counts();
}

void clearOpTracking() {
  FallbackOpTracker::getInstance().clear();
  ExecutedOpTracker::getInstance().clear();
  ConcatenatedOpTracker::getInstance().clear();
  ConcatenationProfiler::getInstance().clear();
  ConcatenationGroupTracker::getInstance().clear();
}

}  // namespace torch_neuronx
