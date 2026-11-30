#include "ConcatenationGroupTracking.h"

namespace torch_neuronx {

const char* ConcatGroupEventName(ConcatGroupEvent event) {
  switch (event) {
    case ConcatGroupEvent::Formed:
      return "formed";
    case ConcatGroupEvent::Ready:
      return "ready";
    case ConcatGroupEvent::Submitted:
      return "submitted";
    case ConcatGroupEvent::Completed:
      return "completed";
    case ConcatGroupEvent::CompilationFailed:
      return "compilation_failed";
    case ConcatGroupEvent::SubmissionFailed:
      return "submission_failed";
    case ConcatGroupEvent::ExecutionFailed:
      return "execution_failed";
    case ConcatGroupEvent::Skipped:
      return "skipped";
  }
  return "unknown";
}

const char* ConcatFallbackReasonName(ConcatFallbackReason reason) {
  switch (reason) {
    case ConcatFallbackReason::ProcessingFailure:
      return "processing_failure";
    case ConcatFallbackReason::UnknownException:
      return "unknown_exception";
    case ConcatFallbackReason::InvalidatedCacheEntry:
      return "invalidated_cache_entry";
    case ConcatFallbackReason::InputOutputOverlap:
      return "input_output_overlap";
  }
  return "unknown";
}

ConcatenationGroupTracker& ConcatenationGroupTracker::getInstance() {
  static ConcatenationGroupTracker instance;
  return instance;
}

void ConcatenationGroupTracker::configure(bool enabled, size_t max_records) {
  if (max_records == 0) {
    throw std::invalid_argument("The record limit is zero. Set a positive record limit.");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled) {
    enabled_.store(false, std::memory_order_relaxed);
    return;
  }
  groups_.resize(max_records);
  fallbacks_.resize(max_records);
  enabled_.store(enabled, std::memory_order_relaxed);
}

uint64_t ConcatenationGroupTracker::record_group(size_t original_op_count, int device_id,
                                                 int64_t stream_id) noexcept {
  if (!is_enabled()) return 0;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_enabled()) return 0;
    const auto id = groups_.push({0, original_op_count, device_id, stream_id});
    groups_.find(id)->group_id = id;
    return id;
  } catch (...) {
    // Diagnostics must not change execution.
    record_dropped();
    return 0;
  }
}

void ConcatenationGroupTracker::record_event(uint64_t group_id, ConcatGroupEvent event) noexcept {
  if (group_id == 0) return;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* record = groups_.find(group_id);
    if (!record) return;
    auto& state = record->state;
    if (state == ConcatGroupEvent::Completed || state == ConcatGroupEvent::CompilationFailed ||
        state == ConcatGroupEvent::SubmissionFailed || state == ConcatGroupEvent::ExecutionFailed ||
        state == ConcatGroupEvent::Skipped) {
      return;
    }
    state = event;
    if (event == ConcatGroupEvent::Submitted) record->device_submitted = true;
  } catch (...) {
    // Diagnostics must not interrupt a completion callback.
    record_dropped();
  }
}

ConcatGroupSnapshot ConcatenationGroupTracker::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return {groups_.snapshot(), fallbacks_.snapshot(),
          groups_.dropped() + fallbacks_.dropped() +
              recording_failures_.load(std::memory_order_relaxed)};
}

void ConcatenationGroupTracker::record_fallback(ConcatFallbackReason reason,
                                                size_t original_op_count) noexcept {
  if (!is_enabled()) return;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_enabled()) return;
    const auto id = fallbacks_.push({0, reason, original_op_count});
    fallbacks_.find(id)->fallback_id = id;
  } catch (...) {
    record_dropped();
  }
}

void ConcatenationGroupTracker::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  groups_.clear();
  fallbacks_.clear();
  recording_failures_.store(0, std::memory_order_relaxed);
  // Keep IDs unique when a cleared group still has a completion callback.
}

}  // namespace torch_neuronx
