#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "torch_neuronx/csrc/core/metrics/BoundedBuffer.h"

namespace torch_neuronx {

inline constexpr size_t kConcatRecordLimit = 1024;
inline constexpr size_t kConcatSampleLimit = 1024;
inline constexpr size_t kConcatProfileTypeLimit = 128;
inline constexpr size_t kConcatExactGroupSizeLimit = 64;

enum class ConcatGroupEvent {
  Formed,
  Ready,
  Submitted,
  Completed,
  CompilationFailed,
  SubmissionFailed,
  ExecutionFailed,
  Skipped,
};

const char* ConcatGroupEventName(ConcatGroupEvent event);

enum class ConcatFallbackReason {
  ProcessingFailure,
  UnknownException,
  InvalidatedCacheEntry,
  InputOutputOverlap,
};

const char* ConcatFallbackReasonName(ConcatFallbackReason reason);

struct ConcatGroupRecord {
  uint64_t group_id = 0;
  size_t original_op_count = 0;
  int device_id = 0;
  int64_t stream_id = 0;
  ConcatGroupEvent state = ConcatGroupEvent::Formed;
  bool device_submitted = false;
};

struct ConcatFallbackRecord {
  uint64_t fallback_id = 0;
  ConcatFallbackReason reason = ConcatFallbackReason::ProcessingFailure;
  size_t original_op_count = 0;
};

struct ConcatGroupSnapshot {
  std::vector<ConcatGroupRecord> groups;
  std::vector<ConcatFallbackRecord> fallbacks;
  uint64_t dropped_records;
};

// Configuration allocates scalar record storage before execution.
class ConcatenationGroupTracker {
 public:
  static ConcatenationGroupTracker& getInstance();
  void configure(bool enabled, size_t max_records = kConcatRecordLimit);
  bool is_enabled() const { return enabled_.load(std::memory_order_relaxed); }
  uint64_t record_group(size_t original_op_count, int device_id, int64_t stream_id) noexcept;
  void record_event(uint64_t group_id, ConcatGroupEvent event) noexcept;
  void record_fallback(ConcatFallbackReason reason, size_t original_op_count) noexcept;
  ConcatGroupSnapshot snapshot() const;
  void clear();
  void record_dropped() noexcept { recording_failures_.fetch_add(1, std::memory_order_relaxed); }

 private:
  ConcatenationGroupTracker() = default;
  ConcatenationGroupTracker(const ConcatenationGroupTracker&) = delete;
  ConcatenationGroupTracker& operator=(const ConcatenationGroupTracker&) = delete;

  std::atomic<bool> enabled_{false};
  mutable std::mutex mutex_;
  at::neuron::metrics::BoundedBuffer<ConcatGroupRecord> groups_;
  at::neuron::metrics::BoundedBuffer<ConcatFallbackRecord> fallbacks_;
  std::atomic<uint64_t> recording_failures_{0};
};

}  // namespace torch_neuronx
