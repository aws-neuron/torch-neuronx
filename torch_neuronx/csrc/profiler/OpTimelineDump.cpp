#include "OpTimelineDump.h"

#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <new>
#include <sstream>
#include <system_error>
#include <thread>

#include "LogWrapper.h"
#include "torch_neuronx/csrc/core/streams/StreamConfig.h"

namespace at::neuron {

namespace {

constexpr const char* kEnableEnv = "TORCH_NEURONX_OP_TIMELINE";
constexpr const char* kMetricsDirEnv = "TORCH_NEURONX_METRICS_DIR";

std::atomic<OpTimelineDump*> g_dump{nullptr};
std::atomic<CompileStats*> g_stats{nullptr};

std::string EnvOrEmpty(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : "";
}

// The directory of the dump. neuron_dynamo_backend/metrics.py has the same rule for the stats.
std::string MetricsDir() {
  const char* value = std::getenv(kMetricsDirEnv);
  return value != nullptr ? value : "/tmp";
}

std::string HostName() {
  char name[256] = {};
  if (gethostname(name, sizeof(name) - 1) != 0) return "unknown";
  return name;
}

// Live dumps, for the fork handlers.
std::mutex& RegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<OpTimelineDump*>& Registry() {
  static std::vector<OpTimelineDump*> dumps;
  return dumps;
}

void ForkPrepare() {
  RegistryMutex().lock();
  for (auto* dump : Registry()) dump->PrepareFork();
}

void ForkParent() {
  for (auto* dump : Registry()) dump->ParentAfterFork();
  RegistryMutex().unlock();
}

void ForkChild() {
  for (auto* dump : Registry()) dump->ChildAfterFork();
  RegistryMutex().unlock();
}

void AppendString(std::string& out, const std::string& value) {
  out += '"';
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char escaped[8];
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
          out += escaped;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
}

// Appends "key":value to a JSON object that is open in out.
class JsonFields {
 public:
  explicit JsonFields(std::string& out) : out_(out) { out_ += '{'; }
  ~JsonFields() { out_ += '}'; }

  void Str(const char* key, const std::string& value) {
    Key(key);
    AppendString(out_, value);
  }
  template <typename T>
  void Num(const char* key, T value) {
    Key(key);
    out_ += std::to_string(value);
  }
  void Bool(const char* key, bool value) {
    Key(key);
    out_ += value ? "true" : "false";
  }
  // value is JSON text: an object, a number with a format, or null.
  void Raw(const char* key, const std::string& value) {
    Key(key);
    out_ += value;
  }

 private:
  void Key(const char* key) {
    if (!first_) out_ += ',';
    first_ = false;
    out_ += '"';
    out_ += key;
    out_ += "\":";
  }

  std::string& out_;
  bool first_ = true;
};

// Writes all of text. On failure, returns false with errno set.
bool WriteAll(int fd, const std::string& text) {
  const char* data = text.data();
  size_t left = text.size();
  while (left > 0) {
    const ssize_t n = ::write(fd, data, left);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      if (n == 0) errno = EIO;
      return false;
    }
    data += n;
    left -= static_cast<size_t>(n);
  }
  return true;
}

int64_t NowNs(std::chrono::system_clock::time_point tp) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
}

// Age of this process: /proc/uptime minus the start time in /proc/self/stat (field 22, in clock
// ticks after boot). Returns -1 when a file cannot be read.
int64_t ProcessAgeNs() {
  std::ifstream uptime_file("/proc/uptime");
  double uptime_s = 0;
  if (!(uptime_file >> uptime_s)) return -1;
  std::ifstream stat_file("/proc/self/stat");
  const std::string stat((std::istreambuf_iterator<char>(stat_file)),
                         std::istreambuf_iterator<char>());
  // Field 2 (the command name) can contain spaces, so count the fields after its ')'.
  const size_t close = stat.rfind(')');
  if (close == std::string::npos) return -1;
  std::istringstream fields(stat.substr(close + 1));
  std::string field;
  long long start_ticks = -1;
  for (int index = 3; fields >> field; ++index) {
    if (index == 22) {
      start_ticks = std::strtoll(field.c_str(), nullptr, 10);
      break;
    }
  }
  const long ticks_per_s = sysconf(_SC_CLK_TCK);
  if (start_ticks < 0 || ticks_per_s <= 0) return -1;
  const double age_s = uptime_s - static_cast<double>(start_ticks) / ticks_per_s;
  return static_cast<int64_t>(std::max(age_s, 0.0) * 1e9);
}

// HH:MM:SS.mmm in UTC.
std::string UtcClock(int64_t system_ns) {
  const time_t seconds = static_cast<time_t>(system_ns / 1000000000);
  const int millis = static_cast<int>((system_ns / 1000000) % 1000);
  struct tm utc = {};
  gmtime_r(&seconds, &utc);
  char text[16];
  std::snprintf(text, sizeof(text), "%02d:%02d:%02d.%03d", utc.tm_hour, utc.tm_min, utc.tm_sec,
                millis);
  return text;
}

std::string FormatDouble(const char* format, double value) {
  char text[64];
  std::snprintf(text, sizeof(text), format, value);
  return text;
}

constexpr const char* kSummaryPrefix = "[torch_neuronx op_timeline]";

constexpr const char* kMilestoneLabels[OpTimelineSummary::kMilestones] = {
    "first neuronx-cc start", "first neuronx-cc end",  "last neuronx-cc start",
    "last neuronx-cc end",    "first execution start", "first execution end",
    "last execution start",   "last execution end",
};

constexpr const char* kMilestoneKeys[OpTimelineSummary::kMilestones] = {
    "first_neuronx_cc_start", "first_neuronx_cc_end",  "last_neuronx_cc_start",
    "last_neuronx_cc_end",    "first_execution_start", "first_execution_end",
    "last_execution_start",   "last_execution_end",
};

constexpr const char* kKindKeys[OpTimelineSummary::kKinds] = {"all", "graph", "eager"};

// Removes [start, end) from each interval in parts.
void Subtract(std::vector<std::pair<int64_t, int64_t>>& parts, int64_t start, int64_t end) {
  std::vector<std::pair<int64_t, int64_t>> out;
  for (const auto& [a, b] : parts) {
    if (end <= a || b <= start) {
      out.emplace_back(a, b);
      continue;
    }
    if (a < start) out.emplace_back(a, start);
    if (end < b) out.emplace_back(end, b);
  }
  parts.swap(out);
}

}  // namespace

void OpTimelineSummary::Add(const ProfiledOperation& op) {
  ++ops;
  const Kind kind = op.torch_compile ? kGraph : kEager;
  // keep_min keeps the earliest time, else the latest. On a tie the first op is kept.
  const auto update = [&](Milestone milestone, int64_t ns, bool keep_min) {
    for (Kind k : {kAll, kind}) {
      Mark& mark = marks[milestone][k];
      if (mark.ns != 0 && (keep_min ? ns >= mark.ns : ns <= mark.ns)) continue;
      mark.ns = ns;
      if (k == kAll) {
        mark.op_name = op.op_name;
        mark.op_id = op.op_id;
      }
    }
  };
  if (op.backend_start_ns > 0 && op.backend_end_ns > 0) {
    (op.torch_compile ? graph_compiles : eager_compiles)++;
    const int64_t start = CompilerStartNs(op);
    compile_total_ns += op.backend_end_ns - start;
    update(kFirstCompileStart, start, true);
    update(kFirstCompileEnd, op.backend_end_ns, true);
    update(kLastCompileStart, start, false);
    update(kLastCompileEnd, op.backend_end_ns, false);
  }
  if (op.dispatch_slot >= 0 && !op.compile_only && !op.neff_cache_key.empty() &&
      op.execute_start_ns > 0 && op.execute_end_ns > 0) {
    ++neff_executions;
    update(kFirstExecutionStart, op.execute_start_ns, true);
    update(kFirstExecutionEnd, op.execute_end_ns, true);
    update(kLastExecutionStart, op.execute_start_ns, false);
    update(kLastExecutionEnd, op.execute_end_ns, false);
  }
}

std::vector<std::string> FormatOpTimelineSummaryLines(const OpTimelineSummary& summary,
                                                      const OpTimelineSummaryContext& context) {
  const int64_t offset = context.import_system_ns - context.import_steady_ns;
  const std::string prefix = kSummaryPrefix;
  std::vector<std::string> lines;
  const std::string age = context.process_age_at_import_ns >= 0
                              ? FormatDouble("%.2fs", context.process_age_at_import_ns / 1e9)
                              : "-";
  lines.push_back(prefix + " summary pid=" + std::to_string(context.pid) + " rank=" +
                  (context.rank.empty() ? "-" : context.rank) + " t0=import torch_neuronx (" +
                  UtcClock(context.import_system_ns) + " UTC), process age at import " + age);
  char row[160];
  std::snprintf(row, sizeof(row), "%s %-24s %10s %10s %10s  ", kSummaryPrefix, "milestone", "all",
                "graph", "eager");
  lines.push_back(std::string(row) + "first/last op (all)");
  for (int m = 0; m < OpTimelineSummary::kMilestones; ++m) {
    std::string cells[OpTimelineSummary::kKinds];
    for (int k = 0; k < OpTimelineSummary::kKinds; ++k) {
      const auto& mark = summary.marks[m][k];
      cells[k] =
          mark.ns == 0 ? "-" : FormatDouble("%9.2fs", (mark.ns - context.import_steady_ns) / 1e9);
    }
    const auto& all = summary.marks[m][OpTimelineSummary::kAll];
    const std::string who = all.ns == 0 ? "-"
                                        : all.op_name + " op_id=" + std::to_string(all.op_id) +
                                              " " + UtcClock(all.ns + offset);
    std::snprintf(row, sizeof(row), "%s %-24s %10s %10s %10s  ", kSummaryPrefix,
                  kMilestoneLabels[m], cells[0].c_str(), cells[1].c_str(), cells[2].c_str());
    lines.push_back(row + who);
  }
  lines.push_back(prefix + " neuronx-cc compiles=" +
                  std::to_string(summary.graph_compiles + summary.eager_compiles) + " (graph " +
                  std::to_string(summary.graph_compiles) + ", eager " +
                  std::to_string(summary.eager_compiles) +
                  ") total=" + FormatDouble("%.1fs", summary.compile_total_ns / 1e9) +
                  "; NEFF executions=" + std::to_string(summary.neff_executions) +
                  "; dump=" + (context.path.empty() ? "-" : context.path));
  return lines;
}

std::string FormatOpTimelineSummaryRecord(const OpTimelineSummary& summary,
                                          const OpTimelineSummaryContext& context) {
  std::string milestones;
  {
    JsonFields all_milestones(milestones);
    for (int m = 0; m < OpTimelineSummary::kMilestones; ++m) {
      std::string kinds;
      {
        JsonFields by_kind(kinds);
        for (int k = 0; k < OpTimelineSummary::kKinds; ++k) {
          const auto& mark = summary.marks[m][k];
          if (mark.ns == 0) {
            by_kind.Raw(kKindKeys[k], "null");
            continue;
          }
          std::string value;
          {
            JsonFields f(value);
            f.Num("steady_ns", mark.ns);
            f.Raw("since_t0_s", FormatDouble("%.6f", (mark.ns - context.import_steady_ns) / 1e9));
            if (k == OpTimelineSummary::kAll) {
              f.Str("op_name", mark.op_name);
              f.Num("op_id", mark.op_id);
            }
          }
          by_kind.Raw(kKindKeys[k], value);
        }
      }
      all_milestones.Raw(kMilestoneKeys[m], kinds);
    }
  }
  std::string out;
  {
    JsonFields f(out);
    f.Str("record", "summary");
    f.Num("pid", context.pid);
    f.Str("rank", context.rank);
    f.Str("t0", "import torch_neuronx");
    f.Num("import_steady_ns", context.import_steady_ns);
    f.Num("import_system_ns", context.import_system_ns);
    f.Num("process_age_at_import_ns", context.process_age_at_import_ns);
    f.Num("ops", summary.ops);
    f.Num("graph_compiles", summary.graph_compiles);
    f.Num("eager_compiles", summary.eager_compiles);
    f.Num("neuronx_cc_total_ns", summary.compile_total_ns);
    f.Num("neff_executions", summary.neff_executions);
    f.Raw("milestones", milestones);
  }
  return out;
}

std::string FormatOpTimelineRecord(const ProfiledOperation& op) {
  std::string out;
  out.reserve(768);
  {
    JsonFields f(out);
    f.Str("record", "op");
    f.Str("op_name", op.op_name);
    f.Num("op_id", op.op_id);
    f.Num("submit_start_ns", op.submit_start_ns);
    f.Num("submit_time_ns", op.submit_time_ns);
    f.Num("compile_enqueue_ns", op.compile_enqueue_ns);
    f.Num("compile_dequeue_ns", op.compile_dequeue_ns);
    f.Num("compile_start_ns", op.compile_start_ns);
    f.Num("pool_start_ns", op.pool_start_ns);
    f.Num("lock_start_ns", op.lock_start_ns);
    f.Num("lock_acquired_ns", op.lock_acquired_ns);
    f.Num("backend_start_ns", op.backend_start_ns);
    f.Num("backend_end_ns", op.backend_end_ns);
    f.Num("pool_end_ns", op.pool_end_ns);
    f.Num("service_queue_ns", op.service_queue_ns);
    f.Num("compiler_ns", op.compiler_ns);
    f.Num("compile_end_ns", op.compile_end_ns);
    f.Num("ready_time_ns", op.ready_time_ns);
    f.Num("dispatch_start_ns", op.dispatch_start_ns);
    f.Num("execute_start_ns", op.execute_start_ns);
    f.Num("load_start_ns", op.load_start_ns);
    f.Num("load_end_ns", op.load_end_ns);
    f.Num("schedule_return_ns", op.schedule_return_ns);
    f.Num("execute_end_ns", op.execute_end_ns);
    f.Str("compile_outcome", op.compile_outcome);
    f.Bool("compile_only", op.compile_only);
    f.Bool("torch_compile", op.torch_compile);
    f.Num("worker_tid", op.worker_tid);
    f.Num("waits_on_op_id", op.waits_on_op_id);
    f.Num("nrt_sequence_id", op.nrt_sequence_id);
    f.Num("kineto_correlation_id", op.kineto_correlation_id);
    f.Num("pytorch_thread_id", op.pytorch_thread_id);
    f.Num("pytorch_sequence_nr", op.pytorch_sequence_nr);
    f.Num("device_index", op.device_index);
    f.Num("stream_id", op.stream_id);
    f.Num("xu_type", op.xu_type);
    f.Num("dispatch_slot", op.dispatch_slot);
    f.Num("host_worker_idx", op.host_worker_idx);
    f.Num("neuron_stream_os_tid", op.neuron_stream_os_tid);
    f.Num("pytorch_os_tid", op.pytorch_os_tid);
    f.Str("hierarchy_string", op.hierarchy_string);
    f.Str("neff_cache_key", op.neff_cache_key);
    f.Str("persistent_cache_key", op.persistent_cache_key);
  }
  return out;
}

void OpTimelineDump::Initialize(const std::string& version) {
  CompileStats::Initialize();
  static std::once_flag once;
  std::call_once(once, [&version] {
    if (!config::ParseBooleanEnvironment(kEnableEnv)) return;
    // Do not delete the dump. Ops can complete during static destruction, after the exit flush.
    auto* dump =
        new OpTimelineDump(MetricsDir(), EnvOrEmpty("RANK"), EnvOrEmpty("LOCAL_RANK"), version);
    g_dump.store(dump, std::memory_order_release);
    std::atexit([] {
      if (auto* d = g_dump.load(std::memory_order_acquire)) {
        d->Shutdown();
        d->WriteSummary();
      }
    });
  });
}

OpTimelineDump* OpTimelineDump::Get() {
  auto* dump = g_dump.load(std::memory_order_acquire);
  return dump != nullptr && dump->enabled() ? dump : nullptr;
}

OpTimelineDump::OpTimelineDump(std::string dir, std::string rank, std::string local_rank,
                               std::string version, size_t batch_size,
                               std::chrono::milliseconds flush_interval)
    : dir_(std::move(dir)),
      rank_(std::move(rank)),
      local_rank_(std::move(local_rank)),
      version_(std::move(version)),
      hostname_(HostName()),
      batch_size_(std::max<size_t>(batch_size, 1)),
      flush_interval_(flush_interval),
      import_steady_ns_(toNs(std::chrono::steady_clock::now())),
      import_system_ns_(NowNs(std::chrono::system_clock::now())),
      process_age_at_import_ns_(ProcessAgeNs()) {
  static std::once_flag atfork_once;
  std::call_once(atfork_once, [] { pthread_atfork(ForkPrepare, ForkParent, ForkChild); });
  std::lock_guard<std::mutex> lock(RegistryMutex());
  Registry().push_back(this);
}

OpTimelineDump::~OpTimelineDump() {
  Shutdown();
  {
    std::lock_guard<std::mutex> lock(RegistryMutex());
    auto& dumps = Registry();
    dumps.erase(std::remove(dumps.begin(), dumps.end(), this), dumps.end());
  }
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

void OpTimelineDump::Record(ProfiledOperation op) {
  if (!enabled()) return;
  bool start_writer = false;
  bool write_now = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back(std::move(op));
    if (stop_) {
      write_now = true;
    } else if (!writer_running_) {
      writer_running_ = true;
      start_writer = true;
    } else if (pending_.size() >= batch_size_) {
      work_cv_.notify_one();
    }
  }
  if (start_writer) {
    try {
      // Detach the thread. Then a forked child holds no handle to a thread that it does not have.
      std::thread(&OpTimelineDump::WriterLoop, this).detach();
    } catch (const std::system_error&) {
      // No writer thread: write from the callers instead.
      std::lock_guard<std::mutex> lock(mutex_);
      writer_running_ = false;
      stop_ = true;
      write_now = true;
      done_cv_.notify_all();
    }
  }
  if (write_now) WritePendingNow();
}

void OpTimelineDump::RequestFlush() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!writer_running_) return;
  ++flush_requested_;
  work_cv_.notify_one();
}

void OpTimelineDump::Flush() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (writer_running_) {
      const uint64_t target = ++flush_requested_;
      work_cv_.notify_one();
      done_cv_.wait(lock, [&] { return flush_done_ >= target || !writer_running_; });
      if (writer_running_) return;
    }
  }
  WritePendingNow();
}

void OpTimelineDump::Shutdown() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    stop_ = true;
    work_cv_.notify_one();
    done_cv_.wait(lock, [this] { return !writer_running_; });
  }
  WritePendingNow();
}

std::string OpTimelineDump::path() const {
  std::lock_guard<std::mutex> lock(file_mutex_);
  return path_;
}

OpTimelineSummary OpTimelineDump::summary() const {
  std::lock_guard<std::mutex> lock(file_mutex_);
  return summary_;
}

OpTimelineSummaryContext OpTimelineDump::summary_context() const {
  std::lock_guard<std::mutex> lock(file_mutex_);
  return SummaryContextLocked();
}

OpTimelineSummaryContext OpTimelineDump::SummaryContextLocked() const {
  OpTimelineSummaryContext context;
  context.pid = getpid();
  context.rank = rank_;
  context.import_steady_ns = import_steady_ns_;
  context.import_system_ns = import_system_ns_;
  context.process_age_at_import_ns = process_age_at_import_ns_;
  context.path = path_;
  return context;
}

void OpTimelineDump::WriteSummary() {
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  if (summary_written_ || summary_.empty()) return;
  summary_written_ = true;
  const auto context = SummaryContextLocked();
  // Write each line with one write call. Then the lines of two processes do not mix in a line.
  for (const auto& line : FormatOpTimelineSummaryLines(summary_, context)) {
    WriteAll(STDERR_FILENO, line + '\n');
  }
  if (enabled() && fd_ >= 0 &&
      !WriteAll(fd_, FormatOpTimelineSummaryRecord(summary_, context) + '\n')) {
    Disable(path_, std::strerror(errno));
  }
}

void OpTimelineDump::WriterLoop() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (true) {
    // The timeout also covers a notification lost to a waiter of the parent after fork.
    work_cv_.wait_for(lock, flush_interval_, [this] {
      return stop_ || flush_requested_ > flush_done_ || pending_.size() >= batch_size_;
    });
    std::vector<ProfiledOperation> batch;
    batch.swap(pending_);
    const uint64_t flush_target = flush_requested_;
    const bool stop = stop_;
    lock.unlock();
    if (!batch.empty()) {
      std::lock_guard<std::mutex> file_lock(file_mutex_);
      WriteBatch(batch);
    }
    lock.lock();
    flush_done_ = std::max(flush_done_, flush_target);
    done_cv_.notify_all();
    if (stop && pending_.empty()) break;
  }
  writer_running_ = false;
  done_cv_.notify_all();
  // Do not touch members after this point. The owner can destroy the dump after this thread
  // releases the lock.
}

void OpTimelineDump::WritePendingNow() {
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  std::vector<ProfiledOperation> batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    batch.swap(pending_);
  }
  if (!batch.empty()) WriteBatch(batch);
}

bool OpTimelineDump::OpenFile() {
  std::error_code ec;
  std::filesystem::create_directories(dir_, ec);
  if (ec) {
    Disable(dir_, ec.message());
    return false;
  }
  std::string name = "op_timeline_" + hostname_ + "_" + std::to_string(getpid());
  if (!rank_.empty()) name += "_rank" + rank_;
  const std::string path = (std::filesystem::path(dir_) / (name + ".jsonl")).string();
  // The directory can be the shared /tmp, so do not open the target of a symlink at the path.
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
  if (fd < 0) {
    Disable(path, std::strerror(errno));
    return false;
  }
  fd_ = fd;
  path_ = path;

  const auto steady_now = std::chrono::steady_clock::now();
  const auto system_now = std::chrono::system_clock::now();
  std::string header;
  {
    JsonFields f(header);
    f.Str("record", "header");
    f.Num("schema_version", kSchemaVersion);
    f.Num("pid", static_cast<int64_t>(getpid()));
    f.Str("hostname", hostname_);
    f.Str("rank", rank_);
    f.Str("local_rank", local_rank_);
    f.Str("torch_neuronx_version", version_);
    f.Str("timestamp_clock", "steady_clock");
    f.Str("timestamp_unit", "ns");
    f.Str("system_clock_epoch", "unix");
    f.Num("header_steady_ns", toNs(steady_now));
    f.Num("header_system_ns", NowNs(system_now));
    f.Num("steady_to_system_offset_ns", NowNs(system_now) - toNs(steady_now));
    f.Num("import_steady_ns", import_steady_ns_);
    f.Num("import_system_ns", import_system_ns_);
    f.Num("process_age_at_import_ns", process_age_at_import_ns_);
  }
  header += '\n';
  if (!WriteAll(fd_, header)) {
    Disable(path_, std::strerror(errno));
    return false;
  }
  return true;
}

void OpTimelineDump::WriteBatch(const std::vector<ProfiledOperation>& batch) {
  // The summary is the last record. Drop the ops that complete after it, in static destruction.
  if (!enabled() || summary_written_) return;
  if (fd_ < 0 && !OpenFile()) return;
  std::string text;
  text.reserve(batch.size() * 768);
  for (const auto& op : batch) {
    summary_.Add(op);
    text += FormatOpTimelineRecord(op);
    text += '\n';
  }
  if (!WriteAll(fd_, text)) Disable(path_, std::strerror(errno));
}

void OpTimelineDump::Disable(const std::string& where, const std::string& reason) {
  if (!enabled_.exchange(false)) return;
  NPROF_WARN("The op timeline dump cannot write to", where, ":", reason, ". Set", kMetricsDirEnv,
             "to a writable directory. The dump is off for this process.");
}

void OpTimelineDump::PrepareFork() {
  file_mutex_.lock();
  mutex_.lock();
}

void OpTimelineDump::ParentAfterFork() {
  mutex_.unlock();
  file_mutex_.unlock();
}

void OpTimelineDump::ChildAfterFork() {
  // The parent writes its own queue and file. The child has no writer thread yet.
  // The copied condition variables can still count waiters of the parent, and a signal can then
  // block. Construct them again. Do not destroy the old ones, because a destroy can also block.
  new (&work_cv_) std::condition_variable();
  new (&done_cv_) std::condition_variable();
  pending_.clear();
  writer_running_ = false;
  stop_ = false;
  flush_requested_ = 0;
  flush_done_ = 0;
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  path_.clear();
  // The child keeps t0 from the import of the parent, and summarizes only its own ops.
  summary_ = OpTimelineSummary();
  summary_written_ = false;
  mutex_.unlock();
  file_mutex_.unlock();
}

void CompileStats::Initialize() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (!config::ParseBooleanEnvironment(kEnableEnv)) return;
    // Do not delete the stats. Ops can complete during static destruction.
    g_stats.store(new CompileStats(), std::memory_order_release);
  });
}

CompileStats* CompileStats::Get() { return g_stats.load(std::memory_order_acquire); }

CompileStats::CompileStats()
    : import_steady_ns_(toNs(std::chrono::steady_clock::now())),
      import_system_ns_(NowNs(std::chrono::system_clock::now())),
      process_age_at_import_ns_(ProcessAgeNs()) {}

void CompileStats::Add(const ProfiledOperation& op) {
  std::lock_guard<std::mutex> lock(mutex_);
  summary_.Add(op);
  const bool graph = op.torch_compile;
  const bool failed = op.compile_outcome == "failed";
  if ((failed || op.compile_outcome == "compiled") && op.backend_start_ns > 0 &&
      op.backend_end_ns > 0) {
    if (compiles_.size() < kMaxCompiles) {
      Compile c;
      c.op_name = op.op_name;
      c.key = op.neff_cache_key.substr(0, kMaxKeyLength);
      c.graph = graph;
      c.failed = failed;
      c.start_ns = CompilerStartNs(op);
      c.end_ns = op.backend_end_ns;
      c.compiler_ns = op.compiler_ns;
      c.service_queue_ns = op.service_queue_ns;
      if (op.lock_start_ns > 0 && op.lock_acquired_ns > 0) {
        c.lock_wait_ns = op.lock_acquired_ns - op.lock_start_ns;
      }
      compiles_.push_back(std::move(c));
    } else {
      ++dropped_compiles_;
    }
  }
  const int64_t start = op.execute_start_ns;
  const int64_t end = op.execute_end_ns;
  if (start <= 0 || end <= 0) return;
  Stream& stream = streams_[{op.device_index, op.stream_id}];
  auto& waits = stream.waits;
  // The stream was not idle in [start, end) when this op ran on the device. A compile-only op
  // retires when its compilation completes and does not run on the device.
  if (!op.compile_only) CutWaits(waits, start, end, 0);
  int64_t gap_start = stream.max_end_ns > 0 ? stream.max_end_ns : import_steady_ns_;
  // A waiter can complete before the op that makes its NEFF, so this op can come late.
  const bool late = op.op_id != 0 && op.op_id < stream.max_op_id;
  if (late) {
    // The ops after this op in stream order do not wait before this op ends.
    CutWaits(waits, op.submit_time_ns, end, op.op_id + 1);
    // All ops before this op have a smaller op_id. The import is the start for the first op.
    gap_start = import_steady_ns_;
    for (const RecentOp& recent : stream.history) {
      if (recent.op_id < op.op_id) gap_start = std::max(gap_start, recent.end_ns);
    }
  }
  // A compile-only op is also in the FIFO of the stream. The ops after it wait for its NEFF.
  const bool needs_neff = op.compile_outcome == "compiled" ||
                          op.compile_outcome == "persistent_hit" ||
                          op.compile_outcome == "waited_pending";
  if (needs_neff && op.compile_end_ns > 0) {
    const int64_t wait_start = std::max(gap_start, op.submit_time_ns);
    const int64_t wait_end = std::min(op.compile_end_ns, start);
    if (wait_end > wait_start) {
      Wait w;
      w.op_id = op.op_id;
      w.op_name = op.op_name;
      w.key = op.neff_cache_key.substr(0, kMaxKeyLength);
      w.outcome = op.compile_outcome;
      w.graph = graph;
      w.start_ns = wait_start;
      w.end_ns = wait_end;
      if (late) {
        AddLateWait(stream, w);
      } else if (wait_count_ < kMaxWaits) {
        waits.push_back(std::move(w));
        ++wait_count_;
      } else {
        ++dropped_waits_;
      }
    }
  }
  stream.max_end_ns = std::max(stream.max_end_ns > 0 ? stream.max_end_ns : import_steady_ns_, end);
  stream.max_op_id = std::max(stream.max_op_id, op.op_id);
  stream.history.push_back({op.op_id, start, end, !op.compile_only});
  if (stream.history.size() > kStreamHistory) stream.history.pop_front();
}

void CompileStats::CutWaits(std::vector<Wait>& waits, int64_t start, int64_t end,
                            uint64_t min_op_id) {
  // The waits are in time order and do not overlap, so stop at the first wait that ends before.
  for (size_t i = waits.size(); i-- > 0;) {
    Wait& w = waits[i];
    if (w.end_ns <= start) break;
    if (end <= w.start_ns || w.op_id < min_op_id) continue;
    if (start <= w.start_ns && end >= w.end_ns) {
      waits.erase(waits.begin() + static_cast<std::ptrdiff_t>(i));
      --wait_count_;
    } else if (start <= w.start_ns) {
      w.start_ns = end;
    } else if (end >= w.end_ns) {
      w.end_ns = start;
    } else {
      Wait tail = w;
      tail.start_ns = end;
      w.end_ns = start;
      waits.insert(waits.begin() + static_cast<std::ptrdiff_t>(i) + 1, std::move(tail));
      ++wait_count_;
    }
  }
}

void CompileStats::AddLateWait(Stream& stream, const Wait& wait) {
  std::vector<std::pair<int64_t, int64_t>> parts{{wait.start_ns, wait.end_ns}};
  // The stream was not idle when a later op in stream order ran on the device.
  for (const RecentOp& recent : stream.history) {
    if (recent.on_device && recent.op_id > wait.op_id) {
      Subtract(parts, recent.start_ns, recent.end_ns);
    }
  }
  // An earlier op keeps its own wait.
  auto& waits = stream.waits;
  for (size_t i = waits.size(); i-- > 0;) {
    const Wait& w = waits[i];
    if (w.end_ns <= wait.start_ns) break;
    if (w.op_id < wait.op_id) Subtract(parts, w.start_ns, w.end_ns);
  }
  for (const auto& [part_start, part_end] : parts) {
    if (wait_count_ >= kMaxWaits) {
      ++dropped_waits_;
      continue;
    }
    Wait part = wait;
    part.start_ns = part_start;
    part.end_ns = part_end;
    const auto at =
        std::upper_bound(waits.begin(), waits.end(), part_start,
                         [](int64_t time_ns, const Wait& w) { return time_ns < w.start_ns; });
    waits.insert(at, std::move(part));
    ++wait_count_;
  }
}

int64_t CompileStats::WaitNs(int32_t device_index, int32_t stream_id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = streams_.find({device_index, stream_id});
  if (it == streams_.end()) return 0;
  int64_t total = 0;
  for (const Wait& w : it->second.waits) total += w.end_ns - w.start_ns;
  return total;
}

std::string CompileStats::ToJson() const {
  // Copy under the lock and format after it. Then Add() waits only for the copy.
  OpTimelineSummary summary;
  std::vector<Compile> compile_records;
  decltype(streams_) streams;
  uint64_t dropped_compiles = 0;
  uint64_t dropped_waits = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    summary = summary_;
    compile_records = compiles_;
    streams = streams_;
    dropped_compiles = dropped_compiles_;
    dropped_waits = dropped_waits_;
  }
  const int64_t offset = import_system_ns_ - import_steady_ns_;
  const auto unix_ns = [offset](int64_t steady_ns) { return steady_ns + offset; };
  std::string milestones;
  {
    JsonFields all(milestones);
    for (int m = 0; m < OpTimelineSummary::kMilestones; ++m) {
      std::string kinds;
      {
        JsonFields by_kind(kinds);
        for (int k = 0; k < OpTimelineSummary::kKinds; ++k) {
          const auto& mark = summary.marks[m][k];
          by_kind.Raw(kKindKeys[k], mark.ns == 0 ? "null" : std::to_string(unix_ns(mark.ns)));
        }
      }
      all.Raw(kMilestoneKeys[m], kinds);
    }
  }
  std::string compiles = "[";
  for (size_t i = 0; i < compile_records.size(); ++i) {
    const Compile& c = compile_records[i];
    if (i > 0) compiles += ',';
    JsonFields f(compiles);
    f.Str("op", c.op_name);
    f.Str("key", c.key);
    f.Bool("graph", c.graph);
    f.Bool("failed", c.failed);
    f.Num("start_ns", unix_ns(c.start_ns));
    f.Num("end_ns", unix_ns(c.end_ns));
    f.Num("compiler_ns", c.compiler_ns);
    f.Num("service_queue_ns", c.service_queue_ns);
    f.Num("lock_wait_ns", c.lock_wait_ns);
  }
  compiles += ']';
  std::string waits = "[";
  bool first = true;
  for (const auto& [device_stream, stream] : streams) {
    for (const Wait& w : stream.waits) {
      if (!first) waits += ',';
      first = false;
      JsonFields f(waits);
      f.Str("op", w.op_name);
      f.Str("key", w.key);
      f.Str("outcome", w.outcome);
      f.Bool("graph", w.graph);
      f.Num("device", device_stream.first);
      f.Num("stream", device_stream.second);
      f.Num("start_ns", unix_ns(w.start_ns));
      f.Num("end_ns", unix_ns(w.end_ns));
    }
  }
  waits += ']';
  const auto& first_exec =
      summary.marks[OpTimelineSummary::kFirstExecutionStart][OpTimelineSummary::kAll];
  std::string out;
  {
    JsonFields f(out);
    f.Num("native_schema_version", kSchemaVersion);
    f.Str("clock", "unix_ns");
    f.Num("import_unix_ns", import_system_ns_);
    f.Num("process_age_at_import_ns", process_age_at_import_ns_);
    f.Num("ops", summary.ops);
    f.Num("neff_executions", summary.neff_executions);
    f.Raw("milestones", milestones);
    f.Str("first_execution_op", first_exec.op_name);
    f.Raw("compiles", compiles);
    f.Num("dropped_compiles", dropped_compiles);
    f.Raw("waits", waits);
    f.Num("dropped_waits", dropped_waits);
  }
  return out;
}

}  // namespace at::neuron
