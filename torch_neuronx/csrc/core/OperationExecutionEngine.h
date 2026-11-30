#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/runtime/NRTUtils.h"
#include "torch_neuronx/csrc/core/streams/StreamImpl.h"
namespace at::neuron {

// Forward declarations
class CompilationCache;
class ModelHandleCache;
class ConcatenationEngine;
class NeuronResourceManager;

// Number of HostWorkerPool threads.
inline constexpr size_t kHostWorkerThreads = 1;

// HostWorkerPool — runs RunHost() for kHost ops on dedicated CPU threads,
// decoupled from the runtime worker (polls NRT) and the autograd thread.
class HostWorkerPool {
 public:
  struct Job {
    OperationContext* op;
  };
  using CompletionCb = std::function<void(OperationContext*, std::exception_ptr)>;

  HostWorkerPool(size_t num_threads, CompletionCb on_complete);
  ~HostWorkerPool();

  HostWorkerPool(const HostWorkerPool&) = delete;
  HostWorkerPool& operator=(const HostWorkerPool&) = delete;

  // Submit a kHost OperationContext to be run on a worker thread.
  void Submit(OperationContext* op);

  // Stop accepting jobs and join all workers. Idempotent.
  void Shutdown();

  size_t NumThreads() const { return workers_.size(); }

  // Snapshot of the operation each worker runs now; stall detector input.
  std::vector<OperationContext*> GetActiveOperations() const;
  // Snapshot of the submitted jobs that no worker runs yet.
  std::vector<OperationContext*> GetQueuedOperations() const;

 private:
  void WorkerLoop(size_t worker_idx);
  // Runs progress_cb_ and updates wants_poll_. Never throws.
  void RunProgress();

  std::vector<std::thread> workers_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Job> jobs_;
  // One running-operation slot per worker, guarded by mutex_.
  std::vector<OperationContext*> active_operations_;
  std::atomic<bool> shutdown_{false};
  CompletionCb on_complete_;
  std::atomic<bool> wants_poll_{false};
};

// Work that must advance on a host worker without a job to carry it.
//
// RDMA P2P needs this: its transfers are POSTED by one host op but complete
// asynchronously, and c10d requires the Work to finish without anyone calling
// wait(). Running it on the host worker keeps that progress on the same thread
// that already owns the state, so none of it needs locking.
//
// Called after every job and, while it keeps returning true, on a short timer;
// return true while work remains. Install once, before the first batch. After
// SetHostProgressFn(nullptr) returns, no pass runs the old callback.
using HostProgressFn = bool (*)();
void SetHostProgressFn(HostProgressFn fn);
HostProgressFn GetHostProgressFn();

// Default queue depth configuration for concatenation
constexpr int64_t DEFAULT_QUEUE_LOW_THRESHOLD = 15;

// Default max inflight requests per XU (hardware queue depth limit)
constexpr int kDefaultMaxInflightPerXU = 8;

// Stall detector. The runtime worker times only the current owner of each
// resource, never queued work. The phase names the held resource. If the same
// owner holds it past TORCH_NEURONX_STALL_TIMEOUT, its stream fails.
enum class StallPhase : uint8_t {
  kPreSequence,
  kDeviceIncomplete,
  kHostRunning,
};

// One observed resource owner. Two observations match only when every field
// matches, so a completed-and-replaced owner restarts the clock.
struct StallOwner {
  OperationContext* operation{nullptr};
  StreamImpl* stream{nullptr};
  StallPhase phase{StallPhase::kDeviceIncomplete};
  nrta_xu_t xu{NRTA_XU_TYPE_NUM};
  int queue{-1};
  nrt::SequenceId sequence_id{0};
  // Monotonic identity for the host and pre-sequence phases. A raw pointer is
  // not safe here because a freed operation can reuse the same address.
  uint64_t token{0};
};

// Two-queue topology:
//   - dispatch_queue_   : global mutable buffer; ConcatenationWorker reorders
//                         and merges, then transfers ops to runtime_queue_.
//                         Concat-OFF submits skip this entirely.
//   - runtime_queue_    : per-stream committed FIFO on StreamImpl;
//                         RuntimeWorker schedules from here.
//
// Storage invariant: at every observable instant, an op is in exactly one
// of dispatch_queue_ or stream->runtime_queue_. ConcatenationEngine's
// internal buffer is raw-pointer aliases into a contiguous prefix of
// dispatch_queue_ (ownership stays in dispatch_queue_ until transfer).
class OperationExecutionEngine {
  friend struct StreamImpl;
  friend class NeuronResourceManager;

 public:
  // Default for TORCH_NEURONX_STALL_TIMEOUT. The detector polls at timeout / 5,
  // with an upper limit (see GetStallPollInterval()).
  static constexpr std::chrono::seconds kDefaultStallTimeout{600};
  // 0 means that stall detection is off.
  std::chrono::milliseconds GetStallTimeout() const { return stall_timeout_; }

  // Shutdown coordination
  void Shutdown();

  // Constructor and destructor (now public since managed by NeuronResourceManager)
  OperationExecutionEngine(CompilationCache* compilation_cache,
                           ModelHandleCache* model_handle_cache);
  ~OperationExecutionEngine();

  // Deleted copy/move constructors and assignment operators
  OperationExecutionEngine(const OperationExecutionEngine&) = delete;
  OperationExecutionEngine& operator=(const OperationExecutionEngine&) = delete;
  OperationExecutionEngine(OperationExecutionEngine&&) = delete;
  OperationExecutionEngine& operator=(OperationExecutionEngine&&) = delete;

  // Single submit entry point. Routes internally based on whether
  // concatenation is enabled:
  //   - concat ON  → push onto dispatch_queue_ and wake the
  //                  ConcatenationWorker, which reorders the buffered
  //                  window and transfers a partitioned prefix into
  //                  op->stream->runtime_queue_ at flush.
  //   - concat OFF → park the shared_ptr directly in
  //                  op->stream->runtime_queue_, no worker hop.
  void SubmitOperation(std::shared_ptr<OperationContext> op);

  void SubmitCompilationTask(OperationContext* operation);

  // Notify the runtime worker that an operation is ready
  void NotifyExecutionReady() { WriteEventfd(); }

  // Execution queue depth management
  int64_t GetExecutionQueueDepth() const { return execution_queue_depth_.load(); }
  int64_t GetQueueLowThreshold() const { return queue_low_threshold_; }
  void DecrementExecutionQueueDepth(OperationContext* operation);

  // Check if concatenation is enabled via environment variable
  bool IsConcatenationEnabled() const;

  // Handle concatenation failure - called by StreamImpl during error handling
  void HandleConcatenationFailure(OperationContext* operation);

  // True when both dispatch_queue_ and stream->runtime_queue_ are empty for
  // `stream`. Used by Synchronize / Query.
  bool IsStreamDrained(const StreamImpl* stream) const;

  // The devices the runtime worker schedules, read once when the engine starts.
  const std::vector<c10::DeviceIndex>& GetScheduledDevices() const { return scheduled_devices_; }
  bool SchedulesDevice(c10::DeviceIndex device) const;

 private:
  // A collective schedule call can block before it returns a sequence.
  struct SequencePublishTask {
    std::shared_ptr<OperationContext> operation;
    std::shared_ptr<nrt::ModelHandle> model;
    uint64_t id{0};
    // The publisher sets worker_done last; only then may the runtime
    // worker read the result fields below.
    std::atomic<bool> worker_done{false};
    bool scheduled{false};
    nrt::SequenceId sequence_id{0};
    std::exception_ptr error;
    int completion_fd{-1};
    bool worker_retired{false};
    std::exception_ptr stall_failure;
  };

  struct RuntimeWorkerState {
    std::mutex mutex;
    std::condition_variable cv;
    std::shared_ptr<SequencePublishTask> active_publish;
    std::chrono::steady_clock::time_point publish_started;
    bool owner_exited{false};
  };

  struct StallObservation {
    StallOwner owner;
    std::chrono::steady_clock::time_point first_seen;
  };

  // Worker threads
  std::thread concatenation_thread_;
  // Only the standby replaces this handle. Shutdown joins the standby first.
  std::thread runtime_thread_;
  std::thread runtime_standby_thread_;
  std::shared_ptr<RuntimeWorkerState> runtime_worker_state_{std::make_shared<RuntimeWorkerState>()};
  std::shared_ptr<SequencePublishTask> inline_publish_task_;
  inline static thread_local OperationExecutionEngine* current_runtime_worker_{nullptr};

  // Concatenation infrastructure (only initialized if flag is enabled)
  std::unique_ptr<ConcatenationEngine> concatenation_engine_;
  std::condition_variable concatenation_cv_;
  bool concatenation_enabled_{false};

  std::deque<OperationContext*> compilation_queue_;
  mutable std::mutex runtime_mutex_;

  int completion_efd_{-1};

  std::unique_ptr<HostWorkerPool> host_worker_pool_;
  std::mutex host_worker_pool_init_mutex_;
  mutable std::mutex host_completed_mutex_;
  std::deque<std::pair<OperationContext*, std::exception_ptr>> host_completed_queue_;

  // Pending collective schedule calls. The mutex covers a caller that is not the
  // runtime worker.
  mutable std::mutex sequence_publish_mutex_;
  std::list<std::shared_ptr<SequencePublishTask>> sequence_publish_tasks_;

  // Per-owner stall clocks. Runtime worker only.
  std::vector<StallObservation> stall_observations_;
  // Resources with a confirmed stall. Later work on them can never run, so its
  // stream fails at schedule time. Runtime worker only.
  struct StalledQueue {
    c10::DeviceIndex device{-1};
    size_t xu{NRTA_XU_TYPE_NUM};
    int queue{-1};
    std::exception_ptr failure;
  };
  std::vector<StalledQueue> stalled_queues_;
  std::exception_ptr host_stall_failure_;
  std::chrono::milliseconds stall_timeout_{kDefaultStallTimeout};
  // A healthy collective call can block up to this long. After that, the standby
  // starts a successor worker.
  static constexpr std::chrono::milliseconds kHealthyPublishAllowance{134210};
  std::atomic<std::chrono::milliseconds> healthy_publish_allowance_{kHealthyPublishAllowance};
  // Worker replacement must not reset the stall poll deadline.
  std::chrono::steady_clock::time_point next_stall_poll_;

  // Shutdown coordination
  std::atomic<bool> shutdown_requested_{false};

  std::vector<c10::DeviceIndex> scheduled_devices_;

  // Shared resources (accessed through resource manager)
  CompilationCache* compilation_cache_{nullptr};
  ModelHandleCache* model_handle_cache_{nullptr};

  // Execution queue depth tracking for dynamic buffering
  int64_t queue_low_threshold_;

  // Worker thread implementations
  void ConcatenationWorker();
  void RuntimeWorker();
  void RuntimeStandby();
  bool PublishInlineSequence();
  static void PublishSequence(const std::shared_ptr<SequencePublishTask>& task);
  bool CompileNextPending();

  // Hand a single shared_ptr off to op->stream->runtime_queue_. Sets the
  // cursor to the inserted op when the queue was empty. Takes the stream's
  // runtime_queue_mutex_ internally.
  void EmitToRuntimeQueue(std::shared_ptr<OperationContext> operation_context);

  // Async execution helpers
  bool HasPendingAsyncOperations() const { return pending_async_ops_count_.load() > 0; }

  // Check and process completions for all devices
  void CheckCompletions() noexcept;

  // Register eventfd on front-of-queue sequences
  void RegisterCompletionEvents();
  void RegisterSeqCompletion(StreamImpl* stream, nrt::SequenceId seq);

  // Write to completion_efd_ with EINTR retry
  void WriteEventfd();

  // Lazily construct host_worker_pool_ on first kHost dispatch. Idempotent;
  // guarded by host_worker_pool_init_mutex_. Runs on the runtime worker
  // thread (sole caller of ScheduleOperation). See host_worker_pool_.
  void EnsureHostWorkerPool();

  // Drain host_completed_queue_ on the runtime worker thread. Must be
  // called from the runtime worker only — completions are routed through
  // StreamImpl::CompleteOperation / HandleErrorWithExceptionPtr which mutate
  // the stream's active_operations_ list.
  void DrainHostCompletions();

  // HostWorkerPool callback. Pushes the (op, eptr) pair onto
  // host_completed_queue_ and notifies the runtime worker via eventfd.
  void OnHostJobComplete(OperationContext* op, std::exception_ptr eptr) noexcept;

  // Start a collective schedule call. The runtime worker makes the call inline.
  // Another caller thread makes it on a detached thread.
  void StartSequencePublishTask(OperationContext* operation, StreamImpl* stream,
                                std::shared_ptr<nrt::ModelHandle> model);
  // Resolve finished publish tasks on the runtime worker.
  bool DrainSequencePublishTasks();

  void HandleConfirmedStall(const StallOwner& owner);
  void FailStreamsBehindOwner(const StallOwner& owner, const std::exception_ptr& failure);

  // Preprocessing helpers prologue attached with operations if needed
  void ProcessPreprocessingTask(OperationContext* operation);

  void HandleCascadingCompilationComplete(const std::shared_ptr<ConcatenationState>& state);
  bool HandleFailedCompilation(OperationContext* operation, StreamImpl* stream);

  // Handle execution failure for concatenated operations
  // Returns true if this was a concatenated op failure that requires retry
  bool HandleConcatenatedExecutionFailure(OperationContext* operation,
                                          const std::string& error_msg);

 protected:
  struct ConcatenationQueueDepthSnapshot {
    int64_t current_depth;
    bool needs_flush;

    bool ShouldBypassConcatenation(size_t ready_count, int64_t low_threshold) const {
      return static_cast<int64_t>(ready_count) + current_depth <= low_threshold;
    }
  };

  ConcatenationQueueDepthSnapshot SnapshotConcatenationQueueDepth(bool shutdown) const;

  void ProcessPrepareTask(OperationContext* operation) noexcept;
  virtual void ProcessCompilationTask(OperationContext* operation);
  void HandleCompilationComplete(OperationContext* operation);
  void RouteCompilationFailure(OperationContext* operation, const std::string& error);
  void ProcessCompletions(StreamImpl* stream, const XUCompletionState& completed_seqs);
  void ReleaseXuCredit(StreamImpl* stream, OperationContext* device_op);
  void CompleteFinishedDeviceOperation(StreamImpl* stream, OperationContext* op);
  bool ScheduleOperation(OperationContext* op, StreamImpl* stream);
  bool ScheduleAllocOperation(OperationContext* op, StreamImpl* stream);

  // Stall detector pipeline: collect the owners, keep one clock per owner,
  // and recheck an expired owner before it is confirmed.
  static std::chrono::milliseconds ReadStallTimeoutFromEnv();
  static std::chrono::milliseconds GetStallPollInterval(std::chrono::milliseconds timeout);
  bool ReadCompletionState(c10::DeviceIndex device_index, XUCompletionState* completed_seqs) const;
  std::vector<StallOwner> SelectDeviceOwners(c10::DeviceIndex device_index,
                                             const std::vector<StreamImpl*>& streams,
                                             const XUCompletionState& completed_seqs) const;
  std::vector<StallOwner> CollectStallOwners(const std::vector<c10::DeviceIndex>& devices) const;
  std::optional<StallOwner> RecheckStallOwner(const StallOwner& owner) const;
  std::vector<StallOwner> ObserveStallOwners(
      const std::vector<StallOwner>& owners, std::chrono::steady_clock::time_point now,
      std::chrono::milliseconds timeout,
      const std::function<std::optional<StallOwner>(const StallOwner&)>& recheck);
  std::vector<StallOwner> DetectStalledOwners(const std::vector<c10::DeviceIndex>& devices,
                                              std::chrono::steady_clock::time_point now);

  // Process one async task without waiting. Returns true only when dispatch
  // advanced queue state, so a throttled task does not keep the worker spinning.
  bool DispatchAsyncExecutionTask(OperationContext* operation) noexcept;

  // Move ops onto each target stream->runtime_queue_ in the order of
  // `partitioned_raws`. `owners` maps each raw pointer to its shared_ptr.
  void MoveToRuntimeQueueInOrder(
      const std::list<OperationContext*>& partitioned_raws,
      std::unordered_map<OperationContext*, std::shared_ptr<OperationContext>>& owners);

  // Test-only helpers. Routed through the engine's friendship with StreamImpl.
  void TestInjectIntoRuntimeQueue(StreamImpl* stream, std::shared_ptr<OperationContext> op);
  void TestClearRuntimeQueue(StreamImpl* stream);
  size_t TestRuntimeQueueSize(const StreamImpl* stream) const;
  bool TestRuntimeCursorAtEnd(const StreamImpl* stream) const;
  bool TestRuntimeCursorAt(const StreamImpl* stream, const OperationContext* op) const;
  bool TestSetRuntimeCursorTo(StreamImpl* stream, const OperationContext* op);
  OperationContext* TestRuntimeQueueFront(const StreamImpl* stream) const;
  std::vector<OperationContext*> TestRuntimeQueueSnapshot(const StreamImpl* stream) const;
  void TestHandleErrorWithExceptionPtr(StreamImpl* stream, OperationContext* operation,
                                       std::exception_ptr eptr) {
    stream->HandleErrorWithExceptionPtr(operation, std::move(eptr));
  }
  bool TestDrainSequencePublishTasks() { return DrainSequencePublishTasks(); }
  void TestDrainHostCompletions() { DrainHostCompletions(); }
  void TestOnHostJobComplete(OperationContext* op, std::exception_ptr eptr) {
    OnHostJobComplete(op, std::move(eptr));
  }
  bool TestHasPendingAsyncOperations() const { return HasPendingAsyncOperations(); }
  void TestSetHealthyPublishAllowance(std::chrono::milliseconds allowance) {
    healthy_publish_allowance_ = allowance;
  }
  void TestHandleConfirmedStall(const StallOwner& owner) { HandleConfirmedStall(owner); }
  // Global, mutable. ConcatenationWorker drains in submission order.
  // Sole owner during dispatch stage — engine's operation_buffer_ holds raw
  // pointer aliases into a contiguous prefix of this list.
  std::list<std::shared_ptr<OperationContext>> dispatch_queue_;
  mutable std::mutex dispatch_mutex_;

  std::atomic<int64_t> execution_queue_depth_{0};

  // Track pending async operations count to avoid expensive iteration
  std::atomic<int> pending_async_ops_count_{0};

  // Per-device per-XU count of inflight operations.
  int xu_inflight_counts_[kMaxDevices][NRTA_XU_TYPE_NUM]{};

  // Per-device per-XU slot bitmask for profiler dispatch slot assignment.
  // Each bit represents an inflight slot (0 = free, 1 = occupied).
  uint8_t xu_slot_bitmask_[kMaxDevices][NRTA_XU_TYPE_NUM]{};

  // Configurable max inflight per XU
  size_t max_inflight_per_xu_{kDefaultMaxInflightPerXU};
};

}  // namespace at::neuron
