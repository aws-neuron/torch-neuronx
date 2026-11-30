#ifndef TORCH_NEURONX_CSRC_CORE_NEURON_OP_TRACKING_H
#define TORCH_NEURONX_CSRC_CORE_NEURON_OP_TRACKING_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "concatenation/ConcatenationGroupTracking.h"

namespace at::neuron {
struct OperationContext;
}

namespace torch_neuronx {

// Base class for deduplication tracking of operations
class OpTrackerBase {
 protected:
  std::unordered_set<std::string> tracked_ops;
  mutable std::mutex tracker_mutex;

 public:
  // Check if an operation has been tracked
  bool has_been_tracked(const std::string& op_name) const;

  // Mark an operation as tracked
  void mark_as_tracked(const std::string& op_name);

  // Get all tracked operations
  std::unordered_set<std::string> get_tracked_ops() const;

  // Clear all tracked operations
  void clear();
};

// Singleton tracker for CPU fallback operations
class FallbackOpTracker : public OpTrackerBase {
 public:
  static FallbackOpTracker& getInstance();

 private:
  FallbackOpTracker() = default;
  FallbackOpTracker(const FallbackOpTracker&) = delete;
  FallbackOpTracker& operator=(const FallbackOpTracker&) = delete;
};

// Singleton tracker for executed operations
class ExecutedOpTracker : public OpTrackerBase {
 public:
  static ExecutedOpTracker& getInstance();

 private:
  ExecutedOpTracker() = default;
  ExecutedOpTracker(const ExecutedOpTracker&) = delete;
  ExecutedOpTracker& operator=(const ExecutedOpTracker&) = delete;
};

struct ConcatDefinitionRecord {
  std::string name;
  std::vector<std::string> original_ops;
  uint64_t formations = 0;
};

// Bounded definitions reuse a cached ID. Counts describe group formation, not execution.
class ConcatenatedOpTracker {
 public:
  static ConcatenatedOpTracker& getInstance();
  // A limit change retains the newest definitions and their formation counts.
  void configure(bool enabled, size_t max_records = kConcatRecordLimit);
  // Reuse a live ID without copying names. Replace IDs invalidated by eviction or clear.
  void record_cached(uint64_t& id, const std::string& name,
                     const std::vector<at::neuron::OperationContext*>& operations);
  std::unordered_map<std::string, std::vector<std::string>> get_concatenated_ops() const;
  std::unordered_map<std::string, int64_t> get_execution_counts() const;
  uint64_t dropped_records() const;
  void clear();

 private:
  ConcatenatedOpTracker() = default;
  ConcatenatedOpTracker(const ConcatenatedOpTracker&) = delete;
  ConcatenatedOpTracker& operator=(const ConcatenatedOpTracker&) = delete;

  mutable std::mutex tracker_mutex_;
  at::neuron::metrics::BoundedBuffer<ConcatDefinitionRecord> definitions_;
  bool enabled_ = false;
};

// Per-concatenation-type profiling data
struct ConcatTypeProfile {
  std::vector<double> merge_times_ns;  // IR merge time per invocation (nanoseconds)
  std::vector<int64_t> group_sizes;    // Number of ops per concat group
  int64_t invocation_count = 0;        // Total invocations of this concat type
};

// Singleton profiler for per-concatenation-type metrics.
// Stores detailed timing and size data keyed by concatenated op name,
// enabling analysis like "matmul|add takes 5ms avg to merge" vs
// "linear|dropout|norm takes 12ms avg to merge".
class ConcatenationProfiler {
 public:
  static ConcatenationProfiler& getInstance();

  // Enable/disable detailed per-type profiling.
  // Default: disabled. Enable via set_enabled(true) or
  // TORCH_NEURONX_CONCATENATION_PROFILING=1 env var.
  // Collection is separate from the process-wide metrics switch.
  bool is_enabled() const;
  void set_enabled(bool enabled, size_t max_samples = kConcatSampleLimit,
                   size_t max_types = kConcatProfileTypeLimit);
  std::map<std::string, uint64_t> status() const;

  // Record merge time and group size for a specific concatenation type.
  // Called from ConcatenationCore::ProcessBufferedOperationsImpl.
  // No-op if profiling is not enabled.
  void record(const std::string& concat_op_name, double merge_time_ns, int64_t group_size);

  // Get all per-type profiles
  std::unordered_map<std::string, ConcatTypeProfile> get_profiles() const;

  // Clear all profiling data
  void clear();

 private:
  ConcatenationProfiler() = default;
  ConcatenationProfiler(const ConcatenationProfiler&) = delete;
  ConcatenationProfiler& operator=(const ConcatenationProfiler&) = delete;

  mutable std::mutex profiler_mutex_;
  struct ProfileSample {
    double merge_time_ns = 0;
    int64_t group_size = 0;
  };
  struct ProfileHistory {
    at::neuron::metrics::BoundedBuffer<ProfileSample> samples;
    int64_t invocation_count = 0;
  };
  std::map<std::string, ProfileHistory> profiles_;
  size_t max_samples_ = kConcatSampleLimit;
  size_t max_types_ = kConcatProfileTypeLimit;
  uint64_t dropped_types_ = 0;
};

// Helper to record per-type profiling data
void logConcatenationProfile(const std::string& concat_op_name, double merge_time_ns,
                             int64_t group_size);

// Get all per-type concatenation profiles
std::unordered_map<std::string, ConcatTypeProfile> getConcatenationProfiles();

// Helper functions for cleaner API
bool shouldLogFallback(const std::string& op_name);
void markFallbackLogged(const std::string& op_name);
bool shouldLogExecuted(const std::string& op_name);
void markExecutedLogged(const std::string& op_name);

// Helper function to log operation execution once
void logOperationExecuted(const std::string& op_name);

// Functions to get tracked operations for testing
std::unordered_set<std::string> getFallbackOps();
std::unordered_set<std::string> getExecutedOps();
std::unordered_map<std::string, std::vector<std::string>> getConcatenatedOps();
std::unordered_map<std::string, int64_t> getConcatenatedOpExecutionCounts();
void clearOpTracking();  // Clear fallback, executed, and concatenated ops

}  // namespace torch_neuronx

#endif  // TORCH_NEURONX_CSRC_CORE_NEURON_OP_TRACKING_H
