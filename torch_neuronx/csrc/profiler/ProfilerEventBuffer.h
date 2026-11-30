#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace at::neuron {

// Convert steady_clock time_point to nanoseconds since epoch.
inline int64_t toNs(std::chrono::steady_clock::time_point tp) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
}

// Snapshot of a completed operation, captured in CompleteOperation().
// All timing values are in nanoseconds (steady_clock epoch).
struct ProfiledOperation {
  std::string op_name;

  int64_t submit_start_ns{0};  // Top of SubmitOperationContext (PyTorch thread)
  int64_t submit_time_ns{0};   // End of SubmitOperationContext (enqueue complete)
  int64_t execute_start_ns{0};
  int64_t execute_end_ns{0};
  int64_t dispatch_start_ns{0};  // RuntimeWorker picks up op (dispatch end = execute_end_ns)

  // Compile and load pipeline. Zero means the step did not run for this op.
  int64_t compile_enqueue_ns{0};  // Pushed to compilation_queue_
  int64_t compile_dequeue_ns{0};  // Popped by RuntimeWorker
  int64_t compile_start_ns{0};    // NEFF cache lookup starts (after preprocessing)
  int64_t pool_start_ns{0};       // Pool worker starts the async compilation task of the owner
  int64_t lock_start_ns{0};       // Compile file lock requested
  int64_t lock_acquired_ns{0};    // Compile file lock held
  int64_t backend_start_ns{0};    // neuronx-cc (local or service) starts
  int64_t backend_end_ns{0};      // neuronx-cc returns
  int64_t compile_end_ns{0};      // NEFF is available to the op
  int64_t ready_time_ns{0};       // Op marked ready to execute
  int64_t load_start_ns{0};       // NEFF load into NRT starts (first execution only)
  int64_t load_end_ns{0};         // NEFF load into NRT ends
  int64_t schedule_return_ns{0};  // NRT submit returned
  int64_t pool_end_ns{0};         // Pool worker finishes the async compilation task
  int64_t service_queue_ns{-1};   // Own compile: time in the compilation service queue
  int64_t compiler_ns{-1};        // Own compile: time in the compiler
  int32_t worker_tid{0};          // OS tid of the thread that did the lookup or the pool task
  uint64_t op_id{0};              // Process-wide op id, set at submit
  uint64_t waits_on_op_id{0};     // op_id of the op whose pending compile this op waits for
  std::string compile_outcome;    // memory_hit, persistent_hit, waited_pending, compiled, failed
  bool compile_only{false};       // Op ends at compilation (no device execution)
  bool torch_compile{false};      // Kernel comes from torch.compile (compile_graph or its executor)

  uint64_t nrt_sequence_id{0};        // NRT async sequence ID (hardware-level)
  uint64_t kineto_correlation_id{0};  // Links device activity → originating CPU op
  uint64_t pytorch_thread_id{0};      // PyTorch logical thread counter (NOT an OS tid)

  int32_t device_index{0};  // Neuron device index (0, 1, ...)
  int32_t stream_id{0};     // Logical Neuron stream (0, 1, 2)
  int32_t xu_type{-1};  // XU type index (NRTA_XU_TENSOR_OP, NRTA_XU_COMPUTE, NRTA_XU_COLLECTIVES)

  int32_t neuron_stream_os_tid{-1};  // -1 = not yet assigned; valid tids are positive (gettid())
  int32_t pytorch_os_tid{0};         // OS tid (gettid) of the PyTorch calling thread
  int32_t dispatch_slot{-1};         // Inflight slot index for parallel row visualization

  // For kHost operations: index of the HostWorkerPool worker.
  int32_t host_worker_idx{-1};

  std::string hierarchy_string;      // nn.Module hierarchy (e.g. "Linear[fc1][1]/")
  std::string neff_cache_key;        // NEFF compilation cache key
  std::string persistent_cache_key;  // Persistent cache key (matches NEFF filename on disk)
  int64_t pytorch_sequence_nr{-1};   // PyTorch sequence number for cross-reference
};

// Start of the neuronx-cc run of an own compile. When the backend reports the compiler time, the
// start excludes the compilation service queue wait and the RPC. Else it is the backend start.
// The start comes from the backend end, so it is late by the time to return and read the NEFF.
inline int64_t CompilerStartNs(const ProfiledOperation& op) {
  if (op.compiler_ns < 0 || op.backend_end_ns <= 0) return op.backend_start_ns;
  return std::max(op.backend_start_ns, op.backend_end_ns - op.compiler_ns);
}

// Lightweight event for RuntimeWorker idle/sleep periods.
struct RuntimeSleepEvent {
  int64_t start_ns{0};
  int64_t end_ns{0};
};

// Thread-safe buffer for profiled operation snapshots.
// Session::start() activates the buffer and publishes it via the global atomic pointer.
// Session::stop() clears the pointer and deactivates the buffer.
// CompleteOperation() checks the global pointer and records snapshots.
class ProfilerEventBuffer {
 public:
  ProfilerEventBuffer() = default;

  // Activate the buffer — subsequent record() calls will store events.
  void activate();

  // Deactivate the buffer — subsequent record() calls are no-ops.
  void deactivate();

  // Record a profiled operation snapshot. No-op if not active.
  void record(ProfiledOperation op);

  // Record a RuntimeWorker sleep event. No-op if not active.
  void recordSleep(RuntimeSleepEvent event);

  // Drain all recorded events. Returns the events and clears the internal buffer.
  std::vector<ProfiledOperation> drain();

  // Drain sleep events.
  std::vector<RuntimeSleepEvent> drainSleepEvents();

  // Returns true if the buffer is active.
  bool isActive() const;

 private:
  mutable std::mutex mutex_;
  bool active_{false};
  std::vector<ProfiledOperation> events_;
  std::vector<RuntimeSleepEvent> sleep_events_;
};

// Global atomic pointer to the active profiler event buffer.
// Set by Session::start(), cleared by Session::stop().
// Checked by CompleteOperation() to decide whether to record.
ProfilerEventBuffer* getActiveProfilerBuffer();
void setActiveProfilerBuffer(ProfilerEventBuffer* buffer);

}  // namespace at::neuron
