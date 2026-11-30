#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "ConcatenationGroupTracking.h"

namespace at::neuron {
struct OperationContext;
}

namespace at::neuron::metrics {
class NeuronCounterData;
class NeuronMetricData;
}  // namespace at::neuron::metrics

namespace torch_neuronx {

enum class ConcatCounter {
  GroupsCreated,
  OpsConcatenated,
  GroupsSubmitted,
  GroupsCompleted,
  OriginalOpsInCompletedGroups,
  GroupsSkipped,
  GroupCompilationFailures,
  GroupSubmissionFailures,
  GroupExecutionFailures,
  MergeCacheHits,
  MergeCacheMisses,
  NodeCacheHits,
  BufferVisits,
  BufferLimitHits,
  BoundaryFlushes,
  StreamChangeFlushes,
  Attempts,
  Successes,
  Failures,
  Fallbacks,
  CacheInvalidations,
  ProcessingFailureFallbacks,
  UnknownExceptionFallbacks,
  InvalidatedGroupFallbacks,
  OverlapRejections,
  GraphsReduced,
  CacheHits,
  CacheMisses,
  BindingRejections,
  RegionRejections,
  OutputBindingRejections,
  Count
};
enum class ConcatSample {
  BufferProcessingTime,
  MergeTime,
  ProcessingTime,
  BufferSize,
  GroupSize,
  Count
};

class ConcatenationMetrics {
 public:
  static ConcatenationMetrics& getInstance();
  void configure(bool enabled, size_t max_records = kConcatRecordLimit);
  bool is_enabled() const { return enabled_.load(std::memory_order_relaxed); }
  void add(ConcatCounter counter, uint64_t value = 1) noexcept;
  uint64_t record_group(size_t op_count, int device_id, int64_t stream_id) noexcept;
  void record_event(uint64_t group_id, ConcatGroupEvent event, size_t op_count) noexcept;
  void record_fallback(ConcatFallbackReason reason, size_t op_count) noexcept;
  std::map<std::string, int64_t> counters() const;
  std::map<std::string, uint64_t> completed_group_sizes() const;
  void clear();

  void set_profiling_enabled(bool enabled);
  bool profiling_enabled() const { return profiling_enabled_.load(std::memory_order_acquire); }
  std::chrono::steady_clock::time_point start_time() const {
    return profiling_enabled() ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
  }
  void sample(ConcatSample metric, double value);
  void duration(ConcatSample metric, std::chrono::steady_clock::time_point start);

 private:
  ConcatenationMetrics();
  ConcatenationMetrics(const ConcatenationMetrics&) = delete;
  ConcatenationMetrics& operator=(const ConcatenationMetrics&) = delete;

  // Counters are registered at construction. This flag only gates atomic updates.
  std::atomic<bool> enabled_{false};
  std::array<std::shared_ptr<at::neuron::metrics::NeuronCounterData>,
             static_cast<size_t>(ConcatCounter::Count)>
      counters_;
  // The final slot counts groups larger than the exact-size limit.
  std::array<std::atomic<uint64_t>, kConcatExactGroupSizeLimit + 1> completed_group_sizes_{};
  // Release/acquire publishes the sample pointers initialized by call_once.
  std::atomic<bool> profiling_enabled_{false};
  std::once_flag sample_init_;
  std::array<std::shared_ptr<at::neuron::metrics::NeuronMetricData>,
             static_cast<size_t>(ConcatSample::Count)>
      samples_;
};

void recordConcatenationEvent(at::neuron::OperationContext* operation,
                              ConcatGroupEvent event) noexcept;

}  // namespace torch_neuronx

#define TORCH_NEURONX_CONCAT_COUNTER(name) \
  ::torch_neuronx::ConcatenationMetrics::getInstance().add(::torch_neuronx::ConcatCounter::name)
