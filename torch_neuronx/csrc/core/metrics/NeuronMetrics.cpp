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
// Design inspired by PyTorch/XLA's metrics system (torch_xla/csrc/runtime/metrics.cc).
// Adapted for Neuron with runtime enable/disable support and simplified API.

#include "NeuronMetrics.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/allocator/NeuronCachingAllocator.h"
#include "torch_neuronx/csrc/core/allocator/NeuronSegmentAllocator.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMemorySnapshot.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"

extern "C" {
#include <nrt/nrt.h>
}

namespace NeuronMemorySnapshot = c10_neuron::NeuronMemorySnapshot;

namespace at::neuron::metrics {

// =============================================================================
// Runtime metrics enable/disable flag
// =============================================================================

namespace {

// Global flag for metrics enabled state
// Initialized from environment variable TORCH_NEURONX_METRICS_ENABLED (default: false)
std::atomic<bool> g_metrics_enabled{false};
std::once_flag g_metrics_init_flag;

void InitMetricsEnabledFromEnv() {
  const auto env_value = utils::GetEnv("TORCH_NEURONX_METRICS_ENABLED");
  if (env_value) {
    const std::string& value = *env_value;
    // Enable if explicitly set to "1", "true", or "yes" (case-insensitive)
    if (value == "1" || value == "true" || value == "TRUE" || value == "yes" || value == "YES") {
      g_metrics_enabled.store(true, std::memory_order_relaxed);
    }
  }
}

}  // namespace

bool IsMetricsEnabled() {
  std::call_once(g_metrics_init_flag, InitMetricsEnabledFromEnv);
  return g_metrics_enabled.load(std::memory_order_relaxed);
}

void SetMetricsEnabled(bool enabled) {
  std::call_once(g_metrics_init_flag, InitMetricsEnabledFromEnv);
  g_metrics_enabled.store(enabled, std::memory_order_relaxed);
}

namespace {

// Helper function to emit metric information to stringstream
void EmitMetricInfo(const std::string& name, NeuronMetricData* data, std::stringstream* ss) {
  double accumulator = 0.0;
  size_t total_samples = 0;
  std::vector<Sample> samples = data->Samples(&accumulator, &total_samples);

  (*ss) << "Metric: " << name << std::endl;
  (*ss) << "  TotalSamples: " << total_samples << std::endl;
  (*ss) << "  Accumulator: " << data->Repr(accumulator) << std::endl;

  if (!samples.empty()) {
    double total = 0.0;
    for (const auto& sample : samples) {
      total += sample.value;
    }

    // Calculate basic statistics
    double mean = total / samples.size();
    (*ss) << "  Mean: " << data->Repr(mean) << std::endl;

    // Find min/max
    auto minmax =
        std::minmax_element(samples.begin(), samples.end(),
                            [](const Sample& a, const Sample& b) { return a.value < b.value; });
    (*ss) << "  Min: " << data->Repr(minmax.first->value) << std::endl;
    (*ss) << "  Max: " << data->Repr(minmax.second->value) << std::endl;
  }
}

// Helper function to emit counter information to stringstream
void EmitCounterInfo(const std::string& name, NeuronCounterData* data, std::stringstream* ss) {
  (*ss) << "Counter: " << name << std::endl;
  (*ss) << "  Value: " << data->Value() << std::endl;
}

}  // namespace

// NeuronMetricData implementation
NeuronMetricData::NeuronMetricData(MetricReprFn repr_fn, size_t max_samples)
    : repr_fn_(std::move(repr_fn)), samples_(max_samples) {}

void NeuronMetricData::AddSample(int64_t timestamp_ns, double value) {
  std::lock_guard<std::mutex> lock(lock_);
  size_t position = count_ % samples_.size();
  ++count_;
  accumulator_ += value;
  samples_[position] = Sample(timestamp_ns, value);
}

double NeuronMetricData::Accumulator() const {
  std::lock_guard<std::mutex> lock(lock_);
  return accumulator_;
}

size_t NeuronMetricData::TotalSamples() const {
  std::lock_guard<std::mutex> lock(lock_);
  return count_;
}

std::vector<Sample> NeuronMetricData::Samples(double* accumulator, size_t* total_samples) const {
  std::lock_guard<std::mutex> lock(lock_);

  std::vector<Sample> result;
  if (count_ <= samples_.size()) {
    result.insert(result.end(), samples_.begin(), samples_.begin() + count_);
  } else {
    size_t position = count_ % samples_.size();
    result.insert(result.end(), samples_.begin() + position, samples_.end());
    result.insert(result.end(), samples_.begin(), samples_.begin() + position);
  }

  if (accumulator != nullptr) {
    *accumulator = accumulator_;
  }
  if (total_samples != nullptr) {
    *total_samples = count_;
  }

  return result;
}

void NeuronMetricData::Clear() {
  std::lock_guard<std::mutex> lock(lock_);
  count_ = 0;
  accumulator_ = 0.0;
  samples_ = std::vector<Sample>(samples_.size());
}

// NeuronMetricsArena implementation
NeuronMetricsArena* NeuronMetricsArena::Get() {
  static NeuronMetricsArena* arena = new NeuronMetricsArena();
  return arena;
}

void NeuronMetricsArena::RegisterMetric(const std::string& name, MetricReprFn repr_fn,
                                        size_t max_samples,
                                        std::shared_ptr<NeuronMetricData>* data) {
  std::lock_guard<std::mutex> lock(lock_);
  if (*data == nullptr) {
    auto it = metrics_.find(name);
    if (it != metrics_.end()) {
      *data = it->second;
    } else {
      *data = std::make_shared<NeuronMetricData>(std::move(repr_fn), max_samples);
      metrics_[name] = *data;
    }
  }
}

void NeuronMetricsArena::RegisterCounter(const std::string& name,
                                         std::shared_ptr<NeuronCounterData>* data) {
  std::lock_guard<std::mutex> lock(lock_);
  if (*data == nullptr) {
    auto it = counters_.find(name);
    if (it != counters_.end()) {
      *data = it->second;
    } else {
      *data = std::make_shared<NeuronCounterData>();
      counters_[name] = *data;
    }
  }
}

void NeuronMetricsArena::ForEachMetric(
    const std::function<void(const std::string&, NeuronMetricData*)>& metric_func) {
  std::lock_guard<std::mutex> lock(lock_);
  for (const auto& name_data : metrics_) {
    metric_func(name_data.first, name_data.second.get());
  }
}

void NeuronMetricsArena::ForEachCounter(
    const std::function<void(const std::string&, NeuronCounterData*)>& counter_func) {
  std::lock_guard<std::mutex> lock(lock_);
  for (const auto& name_data : counters_) {
    counter_func(name_data.first, name_data.second.get());
  }
}

std::vector<std::string> NeuronMetricsArena::GetMetricNames() {
  std::vector<std::string> names;
  std::lock_guard<std::mutex> lock(lock_);
  for (const auto& name_data : metrics_) {
    names.push_back(name_data.first);
  }
  return names;
}

NeuronMetricData* NeuronMetricsArena::GetMetric(const std::string& name) {
  std::lock_guard<std::mutex> lock(lock_);
  auto it = metrics_.find(name);
  return (it != metrics_.end()) ? it->second.get() : nullptr;
}

std::vector<std::string> NeuronMetricsArena::GetCounterNames() {
  std::vector<std::string> names;
  std::lock_guard<std::mutex> lock(lock_);
  for (const auto& name_data : counters_) {
    names.push_back(name_data.first);
  }
  return names;
}

NeuronCounterData* NeuronMetricsArena::GetCounter(const std::string& name) {
  std::lock_guard<std::mutex> lock(lock_);
  auto it = counters_.find(name);
  return (it != counters_.end()) ? it->second.get() : nullptr;
}

void NeuronMetricsArena::ClearCounters() {
  std::lock_guard<std::mutex> lock(lock_);
  for (auto& counter : counters_) {
    counter.second->Clear();
  }
}

void NeuronMetricsArena::ClearMetrics() {
  std::lock_guard<std::mutex> lock(lock_);
  for (auto& metric : metrics_) {
    metric.second->Clear();
  }
}

// NeuronMetric implementation
NeuronMetric::NeuronMetric(std::string name, MetricReprFn repr_fn, size_t max_samples)
    : name_(std::move(name)), repr_fn_(std::move(repr_fn)), max_samples_(max_samples) {}

void NeuronMetric::AddSample(int64_t timestamp_ns, double value) {
  if (IsMetricsEnabled()) {
    GetData()->AddSample(timestamp_ns, value);
  }
}

void NeuronMetric::AddSample(double value) {
  if (IsMetricsEnabled()) {
    GetData()->AddSample(GetCurrentTimeNs(), value);
  }
}

double NeuronMetric::Accumulator() const { return GetData()->Accumulator(); }

std::vector<Sample> NeuronMetric::Samples(double* accumulator, size_t* total_samples) const {
  return GetData()->Samples(accumulator, total_samples);
}

std::string NeuronMetric::Repr(double value) const { return GetData()->Repr(value); }

NeuronMetricData* NeuronMetric::GetData() const {
  std::call_once(init_flag_, [this]() {
    NeuronMetricsArena* arena = NeuronMetricsArena::Get();
    arena->RegisterMetric(name_, repr_fn_, max_samples_, &data_ptr_);
  });
  return data_ptr_.get();
}

// NeuronCounter implementation
NeuronCounter::NeuronCounter(std::string name) : name_(std::move(name)) {}

NeuronCounterData* NeuronCounter::GetData() const {
  std::call_once(init_flag_, [this]() {
    NeuronMetricsArena* arena = NeuronMetricsArena::Get();
    arena->RegisterCounter(name_, &data_ptr_);
  });
  return data_ptr_.get();
}

// TimedSection implementation
TimedSection::TimedSection(NeuronMetric* metric)
    : metric_(metric), start_time_ns_((metric && IsMetricsEnabled()) ? GetCurrentTimeNs() : 0) {}

TimedSection::~TimedSection() {
  if (metric_ && IsMetricsEnabled() && start_time_ns_ > 0) {
    int64_t end_time_ns = GetCurrentTimeNs();
    metric_->AddSample(end_time_ns, static_cast<double>(end_time_ns - start_time_ns_));
  }
}

void TimedSection::Cancel() { start_time_ns_ = 0; }

double TimedSection::Elapsed() const {
  if (!metric_) return 0.0;
  return static_cast<double>(GetCurrentTimeNs() - start_time_ns_) * 1e-9;
}

// Representation functions
std::string MetricFnValue(double value) {
  std::stringstream ss;
  ss.precision(2);
  ss << std::fixed << value;
  return ss.str();
}

std::string MetricFnBytes(double value) {
  const int kNumSuffixes = 6;
  static const char* const kSizeSuffixes[kNumSuffixes] = {"B", "KB", "MB", "GB", "TB", "PB"};

  int suffix_idx = 0;
  for (; (suffix_idx + 1) < kNumSuffixes && value >= 1024.0; ++suffix_idx) {
    value /= 1024.0;
  }

  std::stringstream ss;
  ss.precision(2);
  ss << std::fixed << value << kSizeSuffixes[suffix_idx];
  return ss.str();
}

std::string MetricFnTime(double value) {
  // Input value is in nanoseconds
  static struct TimePart {
    const char* suffix;
    double scaler;
    int width;
    int precision;
    char fill;
  } const time_parts[] = {
      {"d", 86400.0 * 1e9, 2, 0, '0'},  // days
      {"h", 3600.0 * 1e9, 2, 0, '0'},   // hours
      {"m", 60.0 * 1e9, 2, 0, '0'},     // minutes
      {"s", 1e9, 2, 0, '0'},            // seconds
      {"ms", 1e6, 3, 0, '0'},           // milliseconds
      {"us", 1e3, 7, 3, '0'},           // microseconds
  };

  int count = 0;
  std::stringstream ss;
  for (size_t i = 0; i < sizeof(time_parts) / sizeof(time_parts[0]); ++i) {
    const TimePart& part = time_parts[i];
    double ctime = value / part.scaler;
    const bool last = i + 1 == sizeof(time_parts) / sizeof(time_parts[0]);
    if (ctime >= 1.0 || count > 0 || last) {
      ss.precision(part.precision);
      ss.width(part.width);
      ss.fill(part.fill);
      // Truncate each larger unit. The smaller units print its remainder.
      ss << std::fixed << (last ? ctime : std::floor(ctime)) << part.suffix;
      value -= std::floor(ctime) * part.scaler;
      ++count;
    }
  }
  return ss.str();
}

// Utility functions
int64_t GetCurrentTimeNs() {
  auto now = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
}

// Reporting functions
std::string CreateMetricReport() {
  NeuronMetricsArena* arena = NeuronMetricsArena::Get();
  std::stringstream ss;

  ss << "=== Neuron Metrics Report ===" << std::endl;

  arena->ForEachMetric([&ss](const std::string& name, NeuronMetricData* data) {
    if (data->TotalSamples() > 0) {
      EmitMetricInfo(name, data, &ss);
      ss << std::endl;
    }
  });

  arena->ForEachCounter([&ss](const std::string& name, NeuronCounterData* data) {
    if (data->Value() > 0) {
      EmitCounterInfo(name, data, &ss);
      ss << std::endl;
    }
  });

  return ss.str();
}

std::string CreateMetricReport(const std::vector<std::string>& counter_names,
                               const std::vector<std::string>& metric_names) {
  NeuronMetricsArena* arena = NeuronMetricsArena::Get();
  std::stringstream ss;

  ss << "=== Neuron Metrics Report (Filtered) ===" << std::endl;

  for (const std::string& metric_name : metric_names) {
    NeuronMetricData* data = arena->GetMetric(metric_name);
    if (data && data->TotalSamples() > 0) {
      EmitMetricInfo(metric_name, data, &ss);
      ss << std::endl;
    }
  }

  for (const std::string& counter_name : counter_names) {
    NeuronCounterData* data = arena->GetCounter(counter_name);
    if (data && data->Value() > 0) {
      EmitCounterInfo(counter_name, data, &ss);
      ss << std::endl;
    }
  }

  return ss.str();
}

// =============================================================================
// Memory Statistics Helper Functions implementation
// =============================================================================

void RecordNewAllocation(int device_id, size_t size_bytes, size_t block_size_bytes,
                         void* tensor_data_ptr, c10::StreamId stream_id,
                         const std::shared_ptr<NeuronMemorySnapshot::StackContext>& context,
                         uint64_t trace_id) {
  auto& registry = DeviceMemoryStatsRegistry::Instance();
  auto& stats = registry.GetDeviceStats(device_id);

  // Lock-free: increase() uses CAS to update peak and reports via bumped
  // whether this thread was the one that actually set a new peak.
  bool bumped = false;
  stats.allocated_bytes.increase(block_size_bytes, &bumped);
  stats.active_bytes.increase(size_bytes);

  if (bumped) {
    registry.CachePeakStats(device_id);
  }

  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::ALLOC, device_id,
                                      reinterpret_cast<size_t>(tensor_data_ptr), size_bytes,
                                      stream_id, context, /*device_free=*/0, block_size_bytes,
                                      trace_id);
  }
}

void RecordDeallocation(int device_id, size_t size_bytes, size_t block_size_bytes,
                        void* tensor_data_ptr, c10::StreamId stream_id,
                        const std::shared_ptr<NeuronMemorySnapshot::StackContext>& context) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_tensor_frees.fetch_add(1, std::memory_order_relaxed);
  stats.active_bytes.decrease(size_bytes);
  stats.allocated_bytes.decrease(block_size_bytes);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::FREE_REQUESTED, device_id,
                                      reinterpret_cast<size_t>(tensor_data_ptr), size_bytes,
                                      stream_id, context, /*device_free=*/0, block_size_bytes);
  }
}

void RecordDeallocationCompleted(
    int device_id, size_t size_bytes, size_t block_size_bytes, void* tensor_data_ptr,
    c10::StreamId stream_id, const std::shared_ptr<NeuronMemorySnapshot::StackContext>& context) {
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::FREE_COMPLETED, device_id,
                                      reinterpret_cast<size_t>(tensor_data_ptr), size_bytes,
                                      stream_id, context, /*device_free=*/0, block_size_bytes);
  }
}

void RecordOOMRetry(int device_id, size_t size_bytes, c10::StreamId stream_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_alloc_retries.fetch_add(1, std::memory_order_relaxed);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::ALLOC_CACHE_DRAIN_RETRY,
                                      device_id, /*addr=*/0, size_bytes, stream_id,
                                      /*context=*/nullptr, /*device_free=*/0,
                                      /*block_size=*/0);
  }
}

// -----------------------------------------------------------------------------
// Allocator cache helpers
// -----------------------------------------------------------------------------

void RecordAllocatorCacheHit(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_allocator_cache_hits.fetch_add(1, std::memory_order_relaxed);
}

void RecordAllocatorCacheMiss(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_allocator_cache_misses.fetch_add(1, std::memory_order_relaxed);
}

void RecordScalarCacheHit(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_scalar_cache_hits.fetch_add(1, std::memory_order_relaxed);
}

void RecordScalarCacheMiss(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_scalar_cache_misses.fetch_add(1, std::memory_order_relaxed);
  stats.scalar_cache_size.fetch_add(1, std::memory_order_relaxed);
}

void RecordScalarCacheClear(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.scalar_cache_size.store(0, std::memory_order_relaxed);
}

void RecordSegmentReserve(int device_id, void* segment_base, size_t segment_size,
                          uint64_t trace_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.reserved_bytes.increase(segment_size);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::SEGMENT_ALLOC, device_id,
                                      reinterpret_cast<size_t>(segment_base), segment_size,
                                      /*stream=*/0, /*context=*/nullptr,
                                      /*device_free=*/0, /*block_size=*/0, trace_id);
  }
}

void RecordSegmentUnreserve(int device_id, void* segment_base, size_t segment_size) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.reserved_bytes.decrease(segment_size);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::SEGMENT_FREE, device_id,
                                      reinterpret_cast<size_t>(segment_base), segment_size,
                                      /*stream=*/0, /*context=*/nullptr,
                                      /*device_free=*/0, /*block_size=*/0);
  }
}

void RecordSplit(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_splits.fetch_add(1, std::memory_order_relaxed);
}

void RecordMerge(int device_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_merges.fetch_add(1, std::memory_order_relaxed);
}

void RecordAllocDeferred(int device_id, size_t size_bytes, c10::StreamId stream_id,
                         bool predicted) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_alloc_deferred.fetch_add(1, std::memory_order_relaxed);
  if (predicted) stats.num_alloc_deferred_predicted.fetch_add(1, std::memory_order_relaxed);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::ALLOC_DEFERRED, device_id,
                                      /*addr=*/0, size_bytes, /*stream=*/0,
                                      /*context=*/nullptr, /*device_free=*/0,
                                      /*block_size=*/0);
  }
}

void RecordAllocDrainRetryOk(int device_id, size_t size_bytes, c10::StreamId stream_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_alloc_drain_retry_ok.fetch_add(1, std::memory_order_relaxed);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::ALLOC_DRAIN_RETRY_OK,
                                      device_id, /*addr=*/0, size_bytes, /*stream=*/0,
                                      /*context=*/nullptr, /*device_free=*/0,
                                      /*block_size=*/0);
  }
}

void RecordAllocDrainRetryFail(int device_id, size_t size_bytes, c10::StreamId stream_id) {
  auto& stats = DeviceMemoryStatsRegistry::Instance().GetDeviceStats(device_id);
  stats.num_alloc_drain_retry_fail.fetch_add(1, std::memory_order_relaxed);
  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    NeuronMemorySnapshot::RecordTrace(NeuronMemorySnapshot::TraceAction::ALLOC_DRAIN_RETRY_FAIL,
                                      device_id, /*addr=*/0, size_bytes, /*stream=*/0,
                                      /*context=*/nullptr, /*device_free=*/0,
                                      /*block_size=*/0);
  }
}

void RecordOOMFailure(int device_id, size_t requested_size, c10::StreamId stream_id,
                      const std::shared_ptr<NeuronMemorySnapshot::StackContext>& context) {
  auto& registry = DeviceMemoryStatsRegistry::Instance();
  auto& stats = registry.GetDeviceStats(device_id);
  stats.num_ooms.fetch_add(1, std::memory_order_relaxed);

  // Log cached peak stats on OOM
  auto peak = registry.GetPeakStats(device_id);
  if (peak.valid) {
    auto& p = peak.stats;
    TORCH_WARN("Neuron OOM: requested_size=", requested_size,
               " | Peak memory stats (at allocated_bytes peak):"
               " allocated_bytes.current=",
               p.allocated_bytes.current, " allocated_bytes.peak=", p.allocated_bytes.peak,
               " reserved_bytes.current=", p.reserved_bytes.current,
               " reserved_bytes.peak=", p.reserved_bytes.peak,
               " active_bytes.current=", p.active_bytes.current,
               " active_bytes.peak=", p.active_bytes.peak,
               " internal_fragmentation=", p.allocated_bytes.current - p.active_bytes.current,
               " num_alloc_retries=", p.num_alloc_retries, " num_ooms=", p.num_ooms,
               " num_alloc_deferred=", p.num_alloc_deferred,
               " num_alloc_drain_retry_ok=", p.num_alloc_drain_retry_ok,
               " num_alloc_drain_retry_fail=", p.num_alloc_drain_retry_fail,
               " num_alloc_deferred_predicted=", p.num_alloc_deferred_predicted);
  }

  // Dump segment pool state for OOM diagnostics
  try {
    auto& pool = c10_neuron::GetSegmentPool(device_id);
    auto segments = pool.GetSnapshotSegments();
    size_t total_free = 0, largest_cached_free = 0, free_chunks = 0;
    for (const auto& seg : segments) {
      for (const auto& blk : seg.blocks) {
        if (!blk.allocated) {
          total_free += blk.size;
          largest_cached_free = std::max(largest_cached_free, blk.size);
          ++free_chunks;
        }
      }
    }
    // Get total HBM
    size_t total_hbm = 0;
    uint64_t bytes_limit = 0;
    if (c10_neuron::get_vnc_memory_stats(device_id, &bytes_limit, nullptr)) {
      total_hbm = bytes_limit;
    }
    auto& cur = registry.GetDeviceStats(device_id);
    int64_t allocated = cur.allocated_bytes.current.load(std::memory_order_relaxed);
    int64_t reserved = cur.reserved_bytes.current.load(std::memory_order_relaxed);
    int64_t active = cur.active_bytes.current.load(std::memory_order_relaxed);
    int64_t cached_free = reserved - allocated;
    int64_t nrt_free = static_cast<int64_t>(total_hbm) - reserved;
    // Clamp: the scaled limit can be below the physical allocation (size_t underflow).
    size_t real_total_free =
        total_hbm > static_cast<size_t>(allocated) ? total_hbm - static_cast<size_t>(allocated) : 0;

    TORCH_WARN(
        "Neuron OOM: Segment pool state:"
        " segments=",
        segments.size(), " free_chunks=", free_chunks, " total_free=", real_total_free,
        " largest_cached_free=", largest_cached_free, " nrt_free=", nrt_free,
        " cached_free=", cached_free, " allocated=", allocated, " reserved=", reserved,
        " active=", active, " total_hbm=", total_hbm);
  } catch (...) {
    // Best effort — don't mask the OOM
  }

  if (NeuronMemorySnapshot::IsRecordingEnabled()) {
    size_t device_free = 0;
    // Try to get free memory from VNC stats
    uint64_t bytes_limit = 0, bytes_used = 0;
    if (c10_neuron::get_vnc_memory_stats(device_id, &bytes_limit, &bytes_used)) {
      // Clamp: the scaled bytes_limit can be below bytes_used (size_t underflow).
      device_free = bytes_limit > bytes_used ? bytes_limit - bytes_used : 0;
    }

    NeuronMemorySnapshot::RecordTrace(
        NeuronMemorySnapshot::TraceAction::OOM, device_id,
        requested_size,  // For OOM, addr field stores the requested size
        requested_size, stream_id, context, device_free, /*block_size=*/0);
  }
}

// =============================================================================
// DeviceMemoryStatsRegistry implementation
// =============================================================================

DeviceMemoryStatsRegistry& DeviceMemoryStatsRegistry::Instance() {
  // Intentionally process-lifetime: segment-pool teardown can record metrics during static
  // destruction. This matches NeuronMetricsArena.
  static DeviceMemoryStatsRegistry* instance = new DeviceMemoryStatsRegistry();
  return *instance;
}

DeviceMemoryStats& DeviceMemoryStatsRegistry::GetDeviceStats(int device_index) {
  std::lock_guard<std::mutex> lock(mutex_);

  // Grow vector if needed
  if (device_index >= static_cast<int>(device_stats_.size())) {
    device_stats_.resize(device_index + 1);
  }

  // Create stats for device if not exists
  if (!device_stats_[device_index]) {
    device_stats_[device_index] = std::make_unique<DeviceMemoryStats>();
  }

  return *device_stats_[device_index];
}

DeviceMemoryStatsInfo DeviceMemoryStatsRegistry::GetMemoryStats(int device_index) {
  DeviceMemoryStats* stats_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);

    // Return zeros if device not initialized
    if (device_index >= static_cast<int>(device_stats_.size()) || !device_stats_[device_index]) {
      return DeviceMemoryStatsInfo{};
    }

    stats_ptr = device_stats_[device_index].get();
  }  // Release lock before reading atomics

  return DeviceMemoryStatsInfo{
      {stats_ptr->allocated_bytes.current.load(std::memory_order_relaxed),
       stats_ptr->allocated_bytes.peak.load(std::memory_order_relaxed),
       stats_ptr->allocated_bytes.allocated.load(std::memory_order_relaxed),
       stats_ptr->allocated_bytes.freed.load(std::memory_order_relaxed)},
      {stats_ptr->reserved_bytes.current.load(std::memory_order_relaxed),
       stats_ptr->reserved_bytes.peak.load(std::memory_order_relaxed),
       stats_ptr->reserved_bytes.allocated.load(std::memory_order_relaxed),
       stats_ptr->reserved_bytes.freed.load(std::memory_order_relaxed)},
      {stats_ptr->active_bytes.current.load(std::memory_order_relaxed),
       stats_ptr->active_bytes.peak.load(std::memory_order_relaxed),
       stats_ptr->active_bytes.allocated.load(std::memory_order_relaxed),
       stats_ptr->active_bytes.freed.load(std::memory_order_relaxed)},
      stats_ptr->num_alloc_retries.load(std::memory_order_relaxed),
      stats_ptr->num_ooms.load(std::memory_order_relaxed),
      stats_ptr->num_tensor_frees.load(std::memory_order_relaxed),
      stats_ptr->allocation_requests.load(std::memory_order_relaxed),
      stats_ptr->num_allocator_cache_hits.load(std::memory_order_relaxed),
      stats_ptr->num_allocator_cache_misses.load(std::memory_order_relaxed),
      stats_ptr->num_splits.load(std::memory_order_relaxed),
      stats_ptr->num_merges.load(std::memory_order_relaxed),
      stats_ptr->num_alloc_deferred.load(std::memory_order_relaxed),
      stats_ptr->num_alloc_drain_retry_ok.load(std::memory_order_relaxed),
      stats_ptr->num_alloc_drain_retry_fail.load(std::memory_order_relaxed),
      stats_ptr->num_alloc_deferred_predicted.load(std::memory_order_relaxed),
      stats_ptr->num_scalar_cache_hits.load(std::memory_order_relaxed),
      stats_ptr->num_scalar_cache_misses.load(std::memory_order_relaxed),
      stats_ptr->scalar_cache_size.load(std::memory_order_relaxed)};
}

void DeviceMemoryStatsRegistry::ResetPeakStats(int device_index) {
  DeviceMemoryStats* stats_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (device_index >= static_cast<int>(device_stats_.size()) || !device_stats_[device_index]) {
      return;
    }
    stats_ptr = device_stats_[device_index].get();
  }  // Release lock before modifying atomics

  stats_ptr->reset_peak();
}

void DeviceMemoryStatsRegistry::ResetAccumulatedStats(int device_index) {
  DeviceMemoryStats* stats_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (device_index >= static_cast<int>(device_stats_.size()) || !device_stats_[device_index]) {
      return;
    }
    stats_ptr = device_stats_[device_index].get();
  }  // Release lock before modifying atomics

  stats_ptr->reset_counters();
  stats_ptr->reset_accumulated();
}

void DeviceMemoryStatsRegistry::CachePeakStats(int device_index) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (device_index >= static_cast<int>(peak_stats_.size())) {
    peak_stats_.resize(device_index + 1);
  }

  if (device_index >= static_cast<int>(device_stats_.size()) || !device_stats_[device_index]) {
    return;
  }

  auto* device_stats = device_stats_[device_index].get();
  auto& peak = peak_stats_[device_index];
  peak.stats = {{device_stats->allocated_bytes.current.load(std::memory_order_relaxed),
                 device_stats->allocated_bytes.peak.load(std::memory_order_relaxed),
                 device_stats->allocated_bytes.allocated.load(std::memory_order_relaxed),
                 device_stats->allocated_bytes.freed.load(std::memory_order_relaxed)},
                {device_stats->reserved_bytes.current.load(std::memory_order_relaxed),
                 device_stats->reserved_bytes.peak.load(std::memory_order_relaxed),
                 device_stats->reserved_bytes.allocated.load(std::memory_order_relaxed),
                 device_stats->reserved_bytes.freed.load(std::memory_order_relaxed)},
                {device_stats->active_bytes.current.load(std::memory_order_relaxed),
                 device_stats->active_bytes.peak.load(std::memory_order_relaxed),
                 device_stats->active_bytes.allocated.load(std::memory_order_relaxed),
                 device_stats->active_bytes.freed.load(std::memory_order_relaxed)},
                device_stats->num_alloc_retries.load(std::memory_order_relaxed),
                device_stats->num_ooms.load(std::memory_order_relaxed),
                device_stats->num_tensor_frees.load(std::memory_order_relaxed),
                device_stats->allocation_requests.load(std::memory_order_relaxed),
                device_stats->num_allocator_cache_hits.load(std::memory_order_relaxed),
                device_stats->num_allocator_cache_misses.load(std::memory_order_relaxed),
                device_stats->num_splits.load(std::memory_order_relaxed),
                device_stats->num_merges.load(std::memory_order_relaxed),
                device_stats->num_alloc_deferred.load(std::memory_order_relaxed),
                device_stats->num_alloc_drain_retry_ok.load(std::memory_order_relaxed),
                device_stats->num_alloc_drain_retry_fail.load(std::memory_order_relaxed),
                device_stats->num_alloc_deferred_predicted.load(std::memory_order_relaxed)};
  peak.timestamp_ns = GetCurrentTimeNs();
  peak.valid = true;
}

PeakMemoryStats DeviceMemoryStatsRegistry::GetPeakStats(int device_index) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (device_index < static_cast<int>(peak_stats_.size())) {
    return peak_stats_[device_index];
  }
  return PeakMemoryStats{};
}

}  // namespace at::neuron::metrics
