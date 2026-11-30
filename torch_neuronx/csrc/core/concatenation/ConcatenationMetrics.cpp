#include "ConcatenationMetrics.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"

namespace torch_neuronx {
namespace {
constexpr std::array counter_names = {"GroupsCreated",
                                      "OpsConcatenated",
                                      "GroupsSubmitted",
                                      "GroupsCompleted",
                                      "OriginalOpsInCompletedGroups",
                                      "GroupsSkipped",
                                      "GroupCompilationFailures",
                                      "GroupSubmissionFailures",
                                      "GroupExecutionFailures",
                                      "MergeCacheHits",
                                      "MergeCacheMisses",
                                      "NodeCacheHits",
                                      "BufferVisits",
                                      "BufferLimitHits",
                                      "BoundaryFlushes",
                                      "StreamChangeFlushes",
                                      "Attempts",
                                      "Successes",
                                      "Failures",
                                      "Fallbacks",
                                      "CacheInvalidations",
                                      "ProcessingFailureFallbacks",
                                      "UnknownExceptionFallbacks",
                                      "InvalidatedGroupFallbacks",
                                      "OverlapRejections",
                                      "GraphsReduced",
                                      "CacheHits",
                                      "CacheMisses",
                                      "BindingRejections",
                                      "RegionRejections",
                                      "OutputBindingRejections"};
static_assert(counter_names.size() == static_cast<size_t>(ConcatCounter::Count));

struct SampleDefinition {
  const char* name;
  std::string (*format)(double);
};
using namespace at::neuron::metrics;
constexpr std::array sample_definitions = {
    SampleDefinition{"BufferProcessingTime", MetricFnTime},
    SampleDefinition{"MergeTime", MetricFnTime}, SampleDefinition{"ProcessingTime", MetricFnTime},
    SampleDefinition{"BufferSize", MetricFnValue}, SampleDefinition{"GroupSize", MetricFnValue}};
static_assert(sample_definitions.size() == static_cast<size_t>(ConcatSample::Count));

bool EnvironmentFlag(const char* value) {
  return value && (std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
                   std::strcmp(value, "TRUE") == 0 || std::strcmp(value, "yes") == 0 ||
                   std::strcmp(value, "YES") == 0);
}
}  // namespace

ConcatenationMetrics::ConcatenationMetrics() {
  auto* arena = at::neuron::metrics::NeuronMetricsArena::Get();
  for (size_t i = 0; i < counters_.size(); ++i) {
    arena->RegisterCounter(std::string("Concatenation.") + counter_names[i], &counters_[i]);
  }
  const char* collect = std::getenv("TORCH_NEURONX_CONCATENATION_METRICS_ENABLED");
  configure(collect ? EnvironmentFlag(collect) : at::neuron::metrics::IsMetricsEnabled());
  set_profiling_enabled(EnvironmentFlag(std::getenv("TORCH_NEURONX_CONCATENATION_PROFILING")));
}

ConcatenationMetrics& ConcatenationMetrics::getInstance() {
  static ConcatenationMetrics instance;
  return instance;
}

void ConcatenationMetrics::configure(bool enabled, size_t max_records) {
  if (max_records == 0) {
    throw std::invalid_argument("The record limit is zero. Set a positive record limit.");
  }
  ConcatenationGroupTracker::getInstance().configure(enabled, max_records);
  ConcatenatedOpTracker::getInstance().configure(enabled, max_records);
  enabled_.store(enabled, std::memory_order_relaxed);
}

void ConcatenationMetrics::add(ConcatCounter counter, uint64_t value) noexcept {
  if (!is_enabled()) return;
  counters_[static_cast<size_t>(counter)]->AddValue(value);
  if (counter == ConcatCounter::MergeCacheHits || counter == ConcatCounter::NodeCacheHits) {
    counters_[static_cast<size_t>(ConcatCounter::CacheHits)]->AddValue(value);
  } else if (counter == ConcatCounter::MergeCacheMisses) {
    counters_[static_cast<size_t>(ConcatCounter::CacheMisses)]->AddValue(value);
  }
}

uint64_t ConcatenationMetrics::record_group(size_t op_count, int device_id,
                                            int64_t stream_id) noexcept {
  if (!is_enabled()) return 0;
  add(ConcatCounter::GroupsCreated);
  add(ConcatCounter::OpsConcatenated, op_count);
  if (op_count > 1) add(ConcatCounter::GraphsReduced, op_count - 1);
  return ConcatenationGroupTracker::getInstance().record_group(op_count, device_id, stream_id);
}

void ConcatenationMetrics::record_event(uint64_t group_id, ConcatGroupEvent event,
                                        size_t op_count) noexcept {
  if (group_id != 0) ConcatenationGroupTracker::getInstance().record_event(group_id, event);
  if (!is_enabled()) return;
  switch (event) {
    case ConcatGroupEvent::Submitted:
      add(ConcatCounter::GroupsSubmitted);
      break;
    case ConcatGroupEvent::Completed:
      add(ConcatCounter::GroupsCompleted);
      add(ConcatCounter::OriginalOpsInCompletedGroups, op_count);
      if (op_count != 0) {
        completed_group_sizes_[std::min(op_count - 1, kConcatExactGroupSizeLimit)].fetch_add(
            1, std::memory_order_relaxed);
      }
      break;
    case ConcatGroupEvent::CompilationFailed:
      add(ConcatCounter::GroupCompilationFailures);
      break;
    case ConcatGroupEvent::SubmissionFailed:
      add(ConcatCounter::GroupSubmissionFailures);
      break;
    case ConcatGroupEvent::ExecutionFailed:
      add(ConcatCounter::GroupExecutionFailures);
      break;
    case ConcatGroupEvent::Skipped:
      add(ConcatCounter::GroupsSkipped);
      break;
    default:
      break;
  }
}

void ConcatenationMetrics::record_fallback(ConcatFallbackReason reason, size_t op_count) noexcept {
  if (!is_enabled()) return;
  switch (reason) {
    case ConcatFallbackReason::ProcessingFailure:
      add(ConcatCounter::ProcessingFailureFallbacks);
      break;
    case ConcatFallbackReason::UnknownException:
      add(ConcatCounter::UnknownExceptionFallbacks);
      break;
    case ConcatFallbackReason::InvalidatedCacheEntry:
      add(ConcatCounter::InvalidatedGroupFallbacks);
      break;
    case ConcatFallbackReason::InputOutputOverlap:
      add(ConcatCounter::OverlapRejections);
      break;
  }
  ConcatenationGroupTracker::getInstance().record_fallback(reason, op_count);
}

std::map<std::string, int64_t> ConcatenationMetrics::counters() const {
  std::map<std::string, int64_t> result;
  for (size_t i = 0; i < counters_.size(); ++i) {
    result[std::string("Concatenation.") + counter_names[i]] = counters_[i]->Value();
  }
  return result;
}

std::map<std::string, uint64_t> ConcatenationMetrics::completed_group_sizes() const {
  std::map<std::string, uint64_t> result;
  for (size_t i = 0; i < completed_group_sizes_.size(); ++i) {
    auto count = completed_group_sizes_[i].load(std::memory_order_relaxed);
    if (count != 0)
      result[i == kConcatExactGroupSizeLimit ? ">" + std::to_string(kConcatExactGroupSizeLimit)
                                             : std::to_string(i + 1)] = count;
  }
  return result;
}

void ConcatenationMetrics::clear() {
  for (auto& counter : counters_) counter->Clear();
  for (auto& count : completed_group_sizes_) count.store(0, std::memory_order_relaxed);
}

void ConcatenationMetrics::set_profiling_enabled(bool enabled) {
  if (enabled) {
    std::call_once(sample_init_, [this] {
      auto* arena = at::neuron::metrics::NeuronMetricsArena::Get();
      for (size_t i = 0; i < samples_.size(); ++i) {
        arena->RegisterMetric(std::string("Concatenation.") + sample_definitions[i].name,
                              sample_definitions[i].format, kConcatSampleLimit, &samples_[i]);
      }
    });
  }
  profiling_enabled_.store(enabled, std::memory_order_release);
}

void ConcatenationMetrics::sample(ConcatSample metric, double value) {
  if (!profiling_enabled()) return;
  auto now = std::chrono::steady_clock::now().time_since_epoch();
  samples_[static_cast<size_t>(metric)]->AddSample(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now).count(), value);
}

void ConcatenationMetrics::duration(ConcatSample metric,
                                    std::chrono::steady_clock::time_point start) {
  if (start == std::chrono::steady_clock::time_point{} || !profiling_enabled()) return;
  auto now = std::chrono::steady_clock::now();
  samples_[static_cast<size_t>(metric)]->AddSample(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count(),
      std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
}

void recordConcatenationEvent(at::neuron::OperationContext* operation,
                              ConcatGroupEvent event) noexcept {
  if (!operation) return;
  auto* state = operation->GetConcatenationState();
  if (!state) return;
  if (event == ConcatGroupEvent::Submitted) state->MarkDeviceSubmitted();
  if (event == ConcatGroupEvent::Completed && !state->WasDeviceSubmitted()) return;
  ConcatenationMetrics::getInstance().record_event(state->GetMetricsId(), event,
                                                   state->GetCascadingOperationsCount());
}

}  // namespace torch_neuronx
