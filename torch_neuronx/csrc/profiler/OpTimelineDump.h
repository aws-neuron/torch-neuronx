#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "ProfilerEventBuffer.h"

namespace at::neuron {

// First and last times of neuronx-cc runs and of NEFF executions, for all ops, for
// torch.compile ops ("graph") and for eager ops. A compile is an op with a neuronx-cc window. A
// NEFF execution is a device op that runs a NEFF. Copies and compile-only ops are not executions.
struct OpTimelineSummary {
  enum Kind { kAll, kGraph, kEager, kKinds };
  enum Milestone {
    kFirstCompileStart,
    kFirstCompileEnd,
    kLastCompileStart,
    kLastCompileEnd,
    kFirstExecutionStart,
    kFirstExecutionEnd,
    kLastExecutionStart,
    kLastExecutionEnd,
    kMilestones,
  };
  // steady_clock nanoseconds. Zero means no op has set the milestone. op_name and op_id are kept
  // for kAll only.
  struct Mark {
    int64_t ns = 0;
    std::string op_name;
    uint64_t op_id = 0;
  };

  void Add(const ProfiledOperation& op);
  bool empty() const { return ops == 0; }

  Mark marks[kMilestones][kKinds];
  uint64_t ops = 0;
  uint64_t graph_compiles = 0;
  uint64_t eager_compiles = 0;
  int64_t compile_total_ns = 0;
  uint64_t neff_executions = 0;
};

// Process facts for the summary. t0 is the time at which Initialize() makes the dump, at import.
struct OpTimelineSummaryContext {
  int64_t pid = 0;
  std::string rank;
  int64_t import_steady_ns = 0;
  int64_t import_system_ns = 0;
  int64_t process_age_at_import_ns = -1;  // -1 means unknown.
  std::string path;
};

// Formats the summary as the stderr lines, without newlines. Exposed for tests.
std::vector<std::string> FormatOpTimelineSummaryLines(const OpTimelineSummary& summary,
                                                      const OpTimelineSummaryContext& context);
// Formats the summary as one JSON line, without the newline. Exposed for tests.
std::string FormatOpTimelineSummaryRecord(const OpTimelineSummary& summary,
                                          const OpTimelineSummaryContext& context);

// Raw per-op timeline dump that uses no profiler session. TORCH_NEURONX_OP_TIMELINE=1 turns it on,
// and the file goes to TORCH_NEURONX_METRICS_DIR (default /tmp). Each process writes one JSON Lines
// file: one header record, then one record for each completed op with the ProfiledOperation
// fields. Timestamps are raw steady_clock nanoseconds. The header gives the offset to system_clock
// (Unix epoch).
//
// Record() only queues the snapshot. A detached writer thread formats and writes the queued
// records in batches, when the batch is full, when the flush interval ends, or on request. So a
// crash or os._exit loses at most one batch. At normal exit the process prints a milestone summary
// to stderr and appends it to the file as a summary record.
class OpTimelineDump {
 public:
  // Increment when a record field changes meaning or when you remove a field.
  static constexpr int kSchemaVersion = 1;
  static constexpr size_t kDefaultBatchSize = 4096;
  static constexpr std::chrono::milliseconds kDefaultFlushInterval{1000};

  // Reads TORCH_NEURONX_OP_TIMELINE, TORCH_NEURONX_METRICS_DIR, RANK and LOCAL_RANK once, and
  // creates the process dump and the CompileStats when the switch is 1. Call it on the Python
  // thread at import, after torch_neuronx sets the switch to 0 or 1. A getenv on a worker thread
  // can crash when Python changes os.environ at the same time.
  static void Initialize(const std::string& version);
  // Returns the process dump, or nullptr when the dump is off.
  static OpTimelineDump* Get();

  OpTimelineDump(std::string dir, std::string rank, std::string local_rank, std::string version,
                 size_t batch_size = kDefaultBatchSize,
                 std::chrono::milliseconds flush_interval = kDefaultFlushInterval);
  ~OpTimelineDump();
  OpTimelineDump(const OpTimelineDump&) = delete;
  OpTimelineDump& operator=(const OpTimelineDump&) = delete;

  // Queue one record. The caller does no file access and no JSON formatting.
  void Record(ProfiledOperation op);
  // Write all queued records and wait until the writer writes them.
  void Flush();
  // Ask the writer to write the queued records. Do not wait.
  void RequestFlush();
  // Write all queued records and stop the writer. Then the caller writes the later records.
  void Shutdown();
  // Print the milestone summary to stderr and append it to the file. Call it after Shutdown(), at
  // exit. It prints once for each process, and only when the process recorded an op. The dump
  // drops the records that come after the summary.
  void WriteSummary();

  bool enabled() const { return enabled_.load(std::memory_order_acquire); }
  // File of the current process. Empty until the first write.
  std::string path() const;
  // Summary of the records that the dump wrote so far.
  OpTimelineSummary summary() const;
  OpTimelineSummaryContext summary_context() const;

  // pthread_atfork handlers. A forked child writes its own file and drops the parent's queue.
  void PrepareFork();
  void ParentAfterFork();
  void ChildAfterFork();

 private:
  void WriterLoop();
  void WritePendingNow();
  // Caller holds file_mutex_.
  void WriteBatch(const std::vector<ProfiledOperation>& batch);
  bool OpenFile();
  void Disable(const std::string& where, const std::string& reason);
  // Caller holds file_mutex_.
  OpTimelineSummaryContext SummaryContextLocked() const;

  const std::string dir_;
  const std::string rank_;
  const std::string local_rank_;
  const std::string version_;
  const std::string hostname_;
  const size_t batch_size_;
  const std::chrono::milliseconds flush_interval_;
  // t0 of the summary. In production, Initialize() makes the dump at import.
  const int64_t import_steady_ns_;
  const int64_t import_system_ns_;
  const int64_t process_age_at_import_ns_;
  std::atomic<bool> enabled_{true};

  // Queue state. A writer that waits holds no lock.
  mutable std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::vector<ProfiledOperation> pending_;
  bool writer_running_ = false;
  bool stop_ = false;
  uint64_t flush_requested_ = 0;
  uint64_t flush_done_ = 0;

  // File state. One thread writes at a time. To lock the two mutexes, lock file_mutex_ first.
  mutable std::mutex file_mutex_;
  int fd_ = -1;
  std::string path_;
  OpTimelineSummary summary_;
  bool summary_written_ = false;
};

// Formats one record as one JSON line, without the newline. Exposed for tests.
std::string FormatOpTimelineRecord(const ProfiledOperation& op);

// Compile statistics of one process, for a cold-start report. TORCH_NEURONX_OP_TIMELINE=1 turns
// them on with the op timeline dump. torch_neuronx/_compile_stats.py adds the Dynamo phases and
// writes one file per rank in the directory of the dump.
//
// The stats keep three items, with times as Unix epoch nanoseconds:
// - The milestones of OpTimelineSummary.
// - One record for each neuronx-cc run of this process. A run with an error has failed=true.
// - The idle intervals of each stream of each device while its next op waits for a NEFF.
//
// An idle interval starts at the later of two times: the end of the earlier ops on the stream and
// the op submit. It stops at the earlier of two times: the NEFF availability and the op execute
// start. An op that runs on the device in an interval removes that part of the interval. A
// compile-only op does not run on the device.
//
// The earlier ops of an op are the ops on the same stream with a smaller op_id. A waiter can
// complete before the op that makes its NEFF, so the ops can complete out of op_id order. When two
// intervals overlap, the op with the smaller op_id keeps the overlap.
class CompileStats {
 public:
  // Increment when a field changes meaning or when you remove a field.
  static constexpr int kSchemaVersion = 1;
  static constexpr size_t kMaxCompiles = 20000;
  static constexpr size_t kMaxWaits = 100000;
  static constexpr size_t kMaxKeyLength = 256;
  static constexpr size_t kStreamHistory = 64;

  // Reads TORCH_NEURONX_OP_TIMELINE once and creates the stats when it is 1.
  // OpTimelineDump::Initialize() calls it.
  static void Initialize();
  // Returns the process stats, or nullptr when the stats are off.
  static CompileStats* Get();

  // t0 of the stats. In production, Initialize() makes the stats at import.
  CompileStats();
  CompileStats(const CompileStats&) = delete;
  CompileStats& operator=(const CompileStats&) = delete;

  // Adds one completed op. The ops can come in any order. An op can come after an op with a larger
  // op_id. Then the stats find its earlier ops in the last kStreamHistory ops of the stream.
  void Add(const ProfiledOperation& op);
  // Returns the stats as one JSON object.
  std::string ToJson() const;
  // Returns the sum of the idle intervals of one stream.
  int64_t WaitNs(int32_t device_index, int32_t stream_id) const;

 private:
  struct Compile {
    std::string op_name;
    std::string key;
    bool graph = false;
    bool failed = false;
    int64_t start_ns = 0;
    int64_t end_ns = 0;
    int64_t compiler_ns = -1;
    int64_t service_queue_ns = -1;
    int64_t lock_wait_ns = 0;
  };
  struct Wait {
    uint64_t op_id = 0;
    std::string op_name;
    std::string key;
    std::string outcome;
    bool graph = false;
    int64_t start_ns = 0;
    int64_t end_ns = 0;
  };
  struct RecentOp {
    uint64_t op_id = 0;
    int64_t start_ns = 0;
    int64_t end_ns = 0;
    bool on_device = false;
  };
  struct Stream {
    int64_t max_end_ns = 0;
    uint64_t max_op_id = 0;
    std::deque<RecentOp> history;  // The last kStreamHistory ops, in completion order.
    std::vector<Wait> waits;       // In time order, with no overlap.
  };

  // Caller holds mutex_. Removes [start, end) from the waits of the ops with op_id >= min_op_id.
  void CutWaits(std::vector<Wait>& waits, int64_t start, int64_t end, uint64_t min_op_id);
  // Caller holds mutex_. Adds the wait of an op that comes after an op with a larger op_id.
  void AddLateWait(Stream& stream, const Wait& wait);

  const int64_t import_steady_ns_;
  const int64_t import_system_ns_;
  const int64_t process_age_at_import_ns_;
  mutable std::mutex mutex_;
  OpTimelineSummary summary_;
  std::vector<Compile> compiles_;
  uint64_t dropped_compiles_ = 0;
  // Stream ids repeat on each device, so the key is (device_index, stream_id).
  std::map<std::pair<int32_t, int32_t>, Stream> streams_;
  size_t wait_count_ = 0;
  uint64_t dropped_waits_ = 0;
};

}  // namespace at::neuron
