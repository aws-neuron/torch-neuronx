/*
 * LICENSE -
 * Last updated December 19, 2025
 *
 * ** PyTorch XLA; version 2.9 -- https://github.com/pytorch/xla
 * Copyright (c) 2018 Google Inc.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * 3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
 *    and IDIAP Research Institute nor the names of its contributors may be
 *    used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

// Metrics infrastructure for torch-neuronx.
// Design inspired by PyTorch/XLA's metrics system (torch_xla/csrc/runtime/metrics.h).
// Adapted for Neuron with runtime enable/disable support and simplified API.

#ifndef TORCH_NEURON_CSRC_CORE_METRICS_NEURON_METRICS_H_
#define TORCH_NEURON_CSRC_CORE_METRICS_NEURON_METRICS_H_

#include <c10/core/Stream.h>
#include <c10/util/Exception.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Forward declaration for NeuronMemorySnapshot types
namespace c10_neuron {
namespace NeuronMemorySnapshot {
struct StackContext;
}  // namespace NeuronMemorySnapshot
}  // namespace c10_neuron

namespace at::neuron::metrics {

// Sample represents a timestamped value
struct Sample {
  Sample() = default;
  Sample(int64_t timestamp_ns, double value) : timestamp_ns(timestamp_ns), value(value) {}

  int64_t timestamp_ns = 0;
  double value = 0;
};

// Function type for formatting metric values
using MetricReprFn = std::function<std::string(double)>;

// Runtime metrics control
// Check if metrics collection is enabled (can be toggled at runtime)
bool IsMetricsEnabled();

// Representation functions (forward declarations)
std::string MetricFnValue(double value);  // Plain numeric value
std::string MetricFnBytes(double value);  // Human-readable bytes (KB, MB, etc.)
std::string MetricFnTime(
    double value);  // Human-readable time - IMPORTANT: expects value in NANOSECONDS

// NeuronMetricData: Thread-safe storage for time-series metric data
class NeuronMetricData {
 public:
  explicit NeuronMetricData(MetricReprFn repr_fn, size_t max_samples = 1024);

  // Add a new sample (thread-safe)
  void AddSample(int64_t timestamp_ns, double value);

  // Get current accumulator value (sum of all samples)
  double Accumulator() const;

  // Get total number of samples recorded
  size_t TotalSamples() const;

  // Get all current samples (thread-safe copy)
  std::vector<Sample> Samples(double* accumulator = nullptr, size_t* total_samples = nullptr) const;

  // Format a value using the representation function
  std::string Repr(double value) const { return repr_fn_(value); }

  // Clear all data
  void Clear();

 private:
  mutable std::mutex lock_;
  MetricReprFn repr_fn_;
  size_t count_ = 0;
  std::vector<Sample> samples_;  // Circular buffer
  double accumulator_ = 0.0;
};

// NeuronCounterData: Thread-safe atomic counter
class NeuronCounterData {
 public:
  NeuronCounterData() : value_(0) {}

  // Add value to counter (thread-safe, lock-free)
  void AddValue(int64_t value) { value_.fetch_add(value, std::memory_order_relaxed); }

  // Get current counter value (thread-safe, lock-free)
  int64_t Value() const { return value_.load(std::memory_order_relaxed); }

  // Reset counter to zero
  void Clear() { value_.store(0, std::memory_order_relaxed); }

 private:
  std::atomic<int64_t> value_;
};

// NeuronMetricsArena: Global registry for all metrics and counters
class NeuronMetricsArena {
 public:
  static NeuronMetricsArena* Get();

  // Register a new metric (thread-safe)
  void RegisterMetric(const std::string& name, MetricReprFn repr_fn, size_t max_samples,
                      std::shared_ptr<NeuronMetricData>* data);

  // Register a new counter (thread-safe)
  void RegisterCounter(const std::string& name, std::shared_ptr<NeuronCounterData>* data);

  // Iterate over all metrics (thread-safe)
  void ForEachMetric(const std::function<void(const std::string&, NeuronMetricData*)>& metric_func);

  // Iterate over all counters (thread-safe)
  void ForEachCounter(
      const std::function<void(const std::string&, NeuronCounterData*)>& counter_func);

  // Get metric names that have data
  std::vector<std::string> GetMetricNames();

  // Get specific metric by name
  NeuronMetricData* GetMetric(const std::string& name);

  // Get counter names that have data
  std::vector<std::string> GetCounterNames();

  // Get specific counter by name
  NeuronCounterData* GetCounter(const std::string& name);

  // Clear all counters
  void ClearCounters();

  // Clear all metrics
  void ClearMetrics();

 private:
  NeuronMetricsArena() = default;

  std::mutex lock_;
  std::map<std::string, std::shared_ptr<NeuronMetricData>> metrics_;
  std::map<std::string, std::shared_ptr<NeuronCounterData>> counters_;
};

// NeuronMetric: High-level interface for recording metric samples
class NeuronMetric {
 public:
  explicit NeuronMetric(std::string name, MetricReprFn repr_fn = MetricFnValue,
                        size_t max_samples = 1024);

  const std::string& Name() const { return name_; }

  // Add sample with explicit timestamp
  void AddSample(int64_t timestamp_ns, double value);

  // Add sample with current timestamp
  void AddSample(double value);

  // Get current accumulator value
  double Accumulator() const;

  // Get all samples
  std::vector<Sample> Samples(double* accumulator = nullptr, size_t* total_samples = nullptr) const;

  // Format value
  std::string Repr(double value) const;

  // Clear/reset the metric (clears all samples and accumulator)
  void Clear() { GetData()->Clear(); }

 private:
  NeuronMetricData* GetData() const;

  std::string name_;
  MetricReprFn repr_fn_;
  size_t max_samples_;
  mutable std::shared_ptr<NeuronMetricData> data_ptr_;
  mutable std::once_flag init_flag_;
};

// NeuronCounter: High-level interface for counting operations
class NeuronCounter {
 public:
  explicit NeuronCounter(std::string name);

  const std::string& Name() const { return name_; }

  // Add value to counter (only if metrics are enabled)
  void AddValue(int64_t value) {
    if (IsMetricsEnabled()) {
      GetData()->AddValue(value);
    }
  }

  // Get current counter value
  int64_t Value() const { return GetData()->Value(); }

  // Clear/reset the counter to zero
  void Clear() { GetData()->Clear(); }

 private:
  NeuronCounterData* GetData() const;

  std::string name_;
  mutable std::shared_ptr<NeuronCounterData> data_ptr_;
  mutable std::once_flag init_flag_;
};

// Utility class for automatic timing measurement
class TimedSection {
 public:
  explicit TimedSection(NeuronMetric* metric);
  ~TimedSection();

  // Discard this section so it records nothing, for a scope that turns out to do work
  // the metric must not contain.
  void Cancel();

  // Get elapsed time in seconds
  double Elapsed() const;

 private:
  NeuronMetric* metric_;
  int64_t start_time_ns_;
};

// Utility functions
int64_t GetCurrentTimeNs();

// Reporting functions
std::string CreateMetricReport();
std::string CreateMetricReport(const std::vector<std::string>& counter_names,
                               const std::vector<std::string>& metric_names);

// =============================================================================
// Runtime metrics control
// Metrics can be enabled/disabled at runtime via environment variable or API.
// Default: disabled. Set TORCH_NEURONX_METRICS_ENABLED=1 to enable.
// =============================================================================

// Check if metrics collection is enabled (can be toggled at runtime)
bool IsMetricsEnabled();

// Enable or disable metrics collection at runtime
void SetMetricsEnabled(bool enabled);

// Convenience macros for easy usage
#define TORCH_NEURONX_COUNTER(name, value)                     \
  do {                                                         \
    if (::at::neuron::metrics::IsMetricsEnabled()) {           \
      static ::at::neuron::metrics::NeuronCounter* __counter = \
          new ::at::neuron::metrics::NeuronCounter(name);      \
      __counter->AddValue(value);                              \
    }                                                          \
  } while (0)

#define TORCH_NEURONX_METRIC(name, value)                                                      \
  do {                                                                                         \
    if (::at::neuron::metrics::IsMetricsEnabled()) {                                           \
      static ::at::neuron::metrics::NeuronMetric* __metric =                                   \
          new ::at::neuron::metrics::NeuronMetric(name, ::at::neuron::metrics::MetricFnValue); \
      __metric->AddSample(value);                                                              \
    }                                                                                          \
  } while (0)

#define TORCH_NEURONX_BYTES_METRIC(name, value)                                                \
  do {                                                                                         \
    if (::at::neuron::metrics::IsMetricsEnabled()) {                                           \
      static ::at::neuron::metrics::NeuronMetric* __metric =                                   \
          new ::at::neuron::metrics::NeuronMetric(name, ::at::neuron::metrics::MetricFnBytes); \
      __metric->AddSample(value);                                                              \
    }                                                                                          \
  } while (0)

#define TORCH_NEURONX_TIME_METRIC(name, start_time, end_time)                                      \
  do {                                                                                             \
    if (::at::neuron::metrics::IsMetricsEnabled()) {                                               \
      static ::at::neuron::metrics::NeuronMetric* __metric =                                       \
          new ::at::neuron::metrics::NeuronMetric(name, ::at::neuron::metrics::MetricFnTime);      \
      auto __duration_ns =                                                                         \
          std::chrono::duration_cast<std::chrono::nanoseconds>((end_time) - (start_time)).count(); \
      __metric->AddSample(__duration_ns);                                                          \
    }                                                                                              \
  } while (0)

// Record a duration in nanoseconds that another process or component measured.
#define TORCH_NEURONX_TIME_NS_METRIC(name, duration_ns)                                       \
  do {                                                                                        \
    if (::at::neuron::metrics::IsMetricsEnabled()) {                                          \
      static ::at::neuron::metrics::NeuronMetric* __metric =                                  \
          new ::at::neuron::metrics::NeuronMetric(name, ::at::neuron::metrics::MetricFnTime); \
      __metric->AddSample(duration_ns);                                                       \
    }                                                                                         \
  } while (0)

// Do not gate this static on IsMetricsEnabled(). It runs once, so a first call
// made while metrics were off would leave __timed_metric null for the process.
// TimedSection checks enablement when it starts and when it records.
//
// The names are fixed, so two of these in one scope will not compile.
#define TORCH_NEURONX_TIMED_SECTION(name)                                                 \
  static ::at::neuron::metrics::NeuronMetric* __timed_metric =                            \
      new ::at::neuron::metrics::NeuronMetric(name, ::at::neuron::metrics::MetricFnTime); \
  ::at::neuron::metrics::TimedSection __timed_section(__timed_metric)

// Discard the enclosing TORCH_NEURONX_TIMED_SECTION, so it records nothing.
#define TORCH_NEURONX_TIMED_SECTION_CANCEL() __timed_section.Cancel()

// =============================================================================
// Memory Statistics Classes
// These classes provide memory tracking for Neuron devices.
// =============================================================================

/**
 * MemoryStatistics tracks a memory metric with current, peak, and historical totals.
 * All operations are thread-safe using atomic operations.
 */
struct MemoryStatistics {
  /**
   * Increase the stat by the given amount.
   * Updates current, peak (if new max), and allocated (historical total).
   * If bumped is non-null, sets *bumped = true if this call updated peak.
   */
  void increase(size_t amount, bool* bumped = nullptr) {
    int64_t new_current =
        current.fetch_add(static_cast<int64_t>(amount), std::memory_order_relaxed) +
        static_cast<int64_t>(amount);
    allocated.fetch_add(static_cast<int64_t>(amount), std::memory_order_relaxed);

    // Update peak using compare-exchange loop
    bool updated_peak = false;
    int64_t prev_peak = peak.load(std::memory_order_relaxed);
    while (new_current > prev_peak) {
      if (peak.compare_exchange_weak(prev_peak, new_current, std::memory_order_relaxed)) {
        updated_peak = true;
        break;
      }
    }
    if (bumped) {
      *bumped = updated_peak;
    }
  }

  /**
   * Decrease the stat by the given amount.
   * Updates current and freed (historical total).
   */
  void decrease(size_t amount) {
    int64_t new_current =
        current.fetch_sub(static_cast<int64_t>(amount), std::memory_order_relaxed) -
        static_cast<int64_t>(amount);
    freed.fetch_add(static_cast<int64_t>(amount), std::memory_order_relaxed);
    // Debug assertion - note: may have false positives under high contention but useful for
    // catching bugs
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
        new_current >= 0, "Negative tracked stat in memory allocator (likely logic error).");
  }

  /**
   * Reset peak to current value.
   * Used when user wants to track peak from this point forward.
   */
  void reset_peak() {
    peak.store(current.load(std::memory_order_relaxed), std::memory_order_relaxed);
  }

  /**
   * Reset accumulated historical counters (allocated and freed).
   */
  void reset_accumulated() {
    allocated.store(0, std::memory_order_relaxed);
    freed.store(0, std::memory_order_relaxed);
  }

  /**
   * Reset all values to zero.
   */
  void reset_all() {
    current.store(0, std::memory_order_relaxed);
    peak.store(0, std::memory_order_relaxed);
    allocated.store(0, std::memory_order_relaxed);
    freed.store(0, std::memory_order_relaxed);
  }

  std::atomic<int64_t> current{0};    // Current value
  std::atomic<int64_t> peak{0};       // Peak value since last reset
  std::atomic<int64_t> allocated{0};  // Historical total increase
  std::atomic<int64_t> freed{0};      // Historical total decrease
};

/**
 * Simple POD struct for returning memory stat values to callers.
 * Used by GetMemoryStats() to return a copy of current values.
 */
struct MemoryStatInfo {
  int64_t current = 0;    // Current value
  int64_t peak = 0;       // Peak value since last reset
  int64_t allocated = 0;  // Historical total increase
  int64_t freed = 0;      // Historical total decrease
};

/**
 * Per-device memory statistics.
 * All operations are thread-safe using atomic operations.
 *
 * Memory stat semantics (matching CUDA API):
 * - reserved_bytes: Physical device memory held by allocator (NRT segment tensors).
 *                   Includes both active blocks and free (cached) blocks within segments.
 *                   Increases on nrt_tensor_allocate (new segment), decreases on
 *                   nrt_tensor_free (EmptyCache releases unused segments).
 * - allocated_bytes: Memory occupied by allocated blocks (rounded/split sizes).
 *                    Includes internal fragmentation from size rounding.
 *                    reserved >= allocated >= active.
 * - active_bytes: Memory requested by user tensors (original requested sizes).
 *                 The difference (allocated - active) is internal fragmentation.
 */
struct DeviceMemoryStats {
  // Byte-level statistics with current and peak tracking
  MemoryStatistics allocated_bytes;  // Block sizes (rounded), includes fragmentation
  MemoryStatistics reserved_bytes;   // Segment sizes (cached physical device memory)
  MemoryStatistics active_bytes;     // Memory in active use by tensors (requested sizes)

  // Simple counters for events
  std::atomic<int64_t> num_alloc_retries{0};    // OOM retries after cache flush
  std::atomic<int64_t> num_ooms{0};             // Final OOM failures
  std::atomic<int64_t> num_tensor_frees{0};     // neuron_deleter calls
  std::atomic<int64_t> allocation_requests{0};  // Total allocation requests

  // Cache-behavior counters.
  std::atomic<int64_t> num_allocator_cache_hits{0};
  std::atomic<int64_t> num_allocator_cache_misses{0};
  std::atomic<int64_t> num_splits{0};
  std::atomic<int64_t> num_merges{0};

  std::atomic<int64_t> num_alloc_deferred{0};            // Fresh kAlloc OOM parked as Deferred
  std::atomic<int64_t> num_alloc_drain_retry_ok{0};      // RetryReady Schedule succeeded
  std::atomic<int64_t> num_alloc_drain_retry_fail{0};    // RetryReady Schedule OOM'd again
  std::atomic<int64_t> num_alloc_deferred_predicted{0};  // Deferred without an NRT call

  // Scalar device memory cache counters.
  std::atomic<int64_t> num_scalar_cache_hits{0};
  std::atomic<int64_t> num_scalar_cache_misses{0};
  std::atomic<int64_t> scalar_cache_size{0};

  void reset_peak() {
    allocated_bytes.reset_peak();
    reserved_bytes.reset_peak();
    active_bytes.reset_peak();
  }

  void reset_counters() {
    num_alloc_retries.store(0, std::memory_order_relaxed);
    num_ooms.store(0, std::memory_order_relaxed);
    num_tensor_frees.store(0, std::memory_order_relaxed);
    allocation_requests.store(0, std::memory_order_relaxed);
    num_allocator_cache_hits.store(0, std::memory_order_relaxed);
    num_allocator_cache_misses.store(0, std::memory_order_relaxed);
    num_splits.store(0, std::memory_order_relaxed);
    num_merges.store(0, std::memory_order_relaxed);
    num_alloc_deferred.store(0, std::memory_order_relaxed);
    num_alloc_drain_retry_ok.store(0, std::memory_order_relaxed);
    num_alloc_drain_retry_fail.store(0, std::memory_order_relaxed);
    num_alloc_deferred_predicted.store(0, std::memory_order_relaxed);
    num_scalar_cache_hits.store(0, std::memory_order_relaxed);
    num_scalar_cache_misses.store(0, std::memory_order_relaxed);
    scalar_cache_size.store(0, std::memory_order_relaxed);
  }

  void reset_accumulated() {
    allocated_bytes.reset_accumulated();
    reserved_bytes.reset_accumulated();
    active_bytes.reset_accumulated();
  }

  /**
   * Reset all values to zero.
   */
  void reset_all() {
    allocated_bytes.reset_all();
    reserved_bytes.reset_all();
    active_bytes.reset_all();
    reset_counters();
  }
};

/**
 * POD struct for returning all device memory stats to callers.
 * Used by GetMemoryStats() to return a copy of current values.
 */
struct DeviceMemoryStatsInfo {
  MemoryStatInfo allocated_bytes;
  MemoryStatInfo reserved_bytes;
  MemoryStatInfo active_bytes;
  int64_t num_alloc_retries = 0;
  int64_t num_ooms = 0;
  int64_t num_tensor_frees = 0;
  int64_t allocation_requests = 0;
  // Cache-behavior counters.
  int64_t num_allocator_cache_hits = 0;
  int64_t num_allocator_cache_misses = 0;
  int64_t num_splits = 0;
  int64_t num_merges = 0;
  int64_t num_alloc_deferred = 0;
  int64_t num_alloc_drain_retry_ok = 0;
  int64_t num_alloc_drain_retry_fail = 0;
  int64_t num_alloc_deferred_predicted = 0;
  // Scalar device memory cache counters.
  int64_t num_scalar_cache_hits = 0;
  int64_t num_scalar_cache_misses = 0;
  int64_t scalar_cache_size = 0;
};

/**
 * Snapshot of memory stats captured at the moment allocated_bytes.current
 * exceeds its previous peak. Cached per-device and dumped on OOM.
 */
struct PeakMemoryStats {
  DeviceMemoryStatsInfo stats;
  int64_t timestamp_ns = 0;  // When peak was recorded
  bool valid = false;        // Whether a peak has been captured
};

// =============================================================================
// Memory Statistics Helper Functions
// These functions provide a clean API for recording memory allocation events.
// They should be used by allocator code to update stats consistently.
// When snapshot parameters are provided, memory traces are also recorded.
// =============================================================================

/**
 * Record stats for a new allocation.
 * @param size_bytes Requested size (user-facing) — updates active_bytes.
 * @param block_size_bytes Rounded block size (includes internal fragmentation) —
 *                         updates allocated_bytes.
 * @param tensor_data_ptr NRT VA for recording in the ALLOC trace.
 * If snapshot params provided, also records ALLOC trace.
 */
void RecordNewAllocation(
    int device_id, size_t size_bytes, size_t block_size_bytes, void* tensor_data_ptr = nullptr,
    c10::StreamId stream_id = 0,
    const std::shared_ptr<c10_neuron::NeuronMemorySnapshot::StackContext>& context = nullptr,
    uint64_t trace_id = 0);

/**
 * Record stats for a deallocation.
 * @param size_bytes Requested size (user-facing) — decreases active_bytes.
 * @param block_size_bytes Rounded block size — decreases allocated_bytes.
 * @param tensor_data_ptr NRT VA recorded in the FREE_REQUESTED trace.
 * Increments num_tensor_frees.
 */
void RecordDeallocation(
    int device_id, size_t size_bytes, size_t block_size_bytes, void* tensor_data_ptr = nullptr,
    c10::StreamId stream_id = 0,
    const std::shared_ptr<c10_neuron::NeuronMemorySnapshot::StackContext>& context = nullptr);

/**
 * Record deallocation completed (called after cache operation completes):
 * block has been returned to the allocator's free pool.
 * Only records FREE_COMPLETED trace if snapshot recording is enabled.
 */
void RecordDeallocationCompleted(
    int device_id, size_t size_bytes, size_t block_size_bytes, void* tensor_data_ptr,
    c10::StreamId stream_id,
    const std::shared_ptr<c10_neuron::NeuronMemorySnapshot::StackContext>& context);

/**
 * Record a new segment reservation from NRT. Increments reserved_bytes and emits a
 * SEGMENT_ALLOC trace entry (no-op when memory history recording disabled).
 *
 * Call once per nrt_tensor_allocate that returns a new segment to the pool.
 * segment_base/segment_size are paired with the later RecordSegmentUnreserve to
 * enable segment lifetime reconstruction.
 */
void RecordSegmentReserve(int device_id, void* segment_base, size_t segment_size,
                          uint64_t trace_id = 0);

/**
 * Record a segment return to NRT. Decrements reserved_bytesand emits a
 * SEGMENT_FREE trace entry (no-op when memory history recording disabled).
 *
 * Call once per nrt_tensor_free that drops a segment. segment_base/size
 * must match the earlier RecordSegmentReserve for the same segment.
 */
void RecordSegmentUnreserve(int device_id, void* segment_base, size_t segment_size);

/**
 * Record an OOM retry attempt (cache cleared, retrying allocation).
 * Increments num_alloc_retries.
 *
 * When memory history recording is enabled, emits an ALLOC_CACHE_DRAIN_RETRY
 * trace entry tagged with the requesting op's size and stream so the retry
 * can be correlated with its originating alloc on the timeline.
 */
void RecordOOMRetry(int device_id, size_t size_bytes, c10::StreamId stream_id);

/**
 * Record an OOM failure (allocation failed even after retry).
 * Increments num_ooms and records OOM trace if snapshot recording is enabled.
 */
void RecordOOMFailure(
    int device_id, size_t requested_size, c10::StreamId stream_id,
    const std::shared_ptr<c10_neuron::NeuronMemorySnapshot::StackContext>& context);

/**
 * Cache-behavior helpers.
 *
 * Hit/miss/split/merge are single relaxed-increment counter updates on
 * DeviceMemoryStats; safe to call under an allocator's mutex.
 *
 */

// Record a successful cache hit (free-set hit or exact-size LIFO hit).
void RecordAllocatorCacheHit(int device_id);

// Record a cache miss that was satisfied by a new NRT segment allocation.
// Called after the NRT alloc succeeds so it reflects real NRT calls.
void RecordAllocatorCacheMiss(int device_id);

// Record a split event in MaybeSplit. Caller increments once per split.
void RecordSplit(int device_id);

// Record a merge event in MergeNeighbors. Caller increments once per absorbed
// neighbor (so a block that merges with both prev and next counts twice).
void RecordMerge(int device_id);

// Scalar device memory cache counters. Called by ScalarDeviceMemoryCache.
// A hit reuses an existing slot; a miss allocates a new slot (and increments
// the live size). RecordScalarCacheClear zeroes the live size when the cache
// is drained. A miss takes the stats from GetDeviceStats(), which can allocate on the first
// use of a device: the cache gets them before it registers the VA.
void RecordScalarCacheHit(int device_id);
void RecordScalarCacheMiss(DeviceMemoryStats& stats) noexcept;
void RecordScalarCacheClear(int device_id);

/**
 * Lazy-alloc defer-retry counters. Called from the Fresh/Deferred/RetryReady
 * state machine in ScheduleAllocOperation. Distinct from num_alloc_retries
 * above (which is the 3rd-stage AttemptOOMRecovery cache-drain retry).
 *
 * When size_bytes != 0 and memory history recording is enabled, these also
 * emit ALLOC_DEFERRED / ALLOC_DRAIN_RETRY_OK / ALLOC_DRAIN_RETRY_FAIL trace
 * entries so the retry lifecycle can be reconstructed next to the alloc.
 */
// predicted: the pool predicted the NRT failure, and the allocation deferred without the NRT call.
void RecordAllocDeferred(int device_id, size_t size_bytes, c10::StreamId stream_id,
                         bool predicted = false);
void RecordAllocDrainRetryOk(int device_id, size_t size_bytes, c10::StreamId stream_id);
void RecordAllocDrainRetryFail(int device_id, size_t size_bytes, c10::StreamId stream_id);

/**
 * Global registry for per-device memory statistics.
 * Provides thread-safe access to DeviceMemoryStats for each device.
 *
 * This is the PUBLIC API for memory statistics - all queries and resets
 * should go through this registry rather than accessing allocator internals.
 */
class DeviceMemoryStatsRegistry {
 public:
  static DeviceMemoryStatsRegistry& Instance();

  // === Internal API (for allocator to update stats) ===

  /**
   * Get mutable stats reference for a specific device (initializes if needed).
   * Note: Returns reference - caller must hold allocator mutex when modifying.
   */
  DeviceMemoryStats& GetDeviceStats(int device_index);

  // === Public API (for querying stats) ===

  /**
   * Get a copy of all stats for a device (thread-safe read).
   * Returns zero-initialized struct if device not yet initialized.
   */
  DeviceMemoryStatsInfo GetMemoryStats(int device_index);

  /**
   * Reset peak stats for a device.
   * Sets peak values to current values.
   */
  void ResetPeakStats(int device_index);

  /**
   * Reset accumulated counters for a device.
   * Resets num_alloc_retries and num_ooms to zero.
   */
  void ResetAccumulatedStats(int device_index);

  /**
   * Cache a peak stats snapshot for a device.
   * Called from RecordNewAllocation when allocated_bytes.increase() reports
   * that this thread bumped the peak (via the bumped out-param).
   * Only the thread that actually updated peak calls this, avoiding redundant snapshots.
   */
  void CachePeakStats(int device_index);

  /**
   * Get the cached peak stats for a device.
   */
  PeakMemoryStats GetPeakStats(int device_index);

 private:
  DeviceMemoryStatsRegistry() = default;

  std::mutex mutex_;  // Protects device_stats_ vector access
  std::vector<std::unique_ptr<DeviceMemoryStats>> device_stats_;
  std::vector<PeakMemoryStats> peak_stats_;  // Per-device peak snapshots
};

}  // namespace at::neuron::metrics

#endif  // TORCH_NEURON_CSRC_CORE_METRICS_NEURON_METRICS_H_
