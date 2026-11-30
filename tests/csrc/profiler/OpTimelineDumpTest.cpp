#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include "torch_neuronx/csrc/profiler/OpTimelineDump.h"

namespace at::neuron {
namespace {

namespace fs = std::filesystem;

class OpTimelineDumpTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static int counter = 0;
    dir_ = fs::temp_directory_path() /
           ("op_timeline_test_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
    fs::remove_all(dir_);
  }
  void TearDown() override { fs::remove_all(dir_); }

  static ProfiledOperation MakeOp(const std::string& name, uint64_t op_id) {
    ProfiledOperation op;
    op.op_name = name;
    op.op_id = op_id;
    op.submit_start_ns = 100;
    op.execute_end_ns = 900;
    op.compile_outcome = "compiled";
    op.backend_start_ns = 300;
    op.backend_end_ns = 700;
    return op;
  }

  static std::vector<std::string> ReadLines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
  }

  static bool Contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
  }

  // Waits until the file has at least count lines.
  static std::vector<std::string> WaitForLines(const OpTimelineDump& dump, size_t count) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      const std::string path = dump.path();
      if (!path.empty()) {
        auto lines = ReadLines(path);
        if (lines.size() >= count) return lines;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return {};
  }

  fs::path dir_;
};

// t0 of the summary tests: 1000 s on the steady clock, 2023-11-14 22:13:20 UTC on the system clock.
constexpr int64_t kT0Steady = 1000LL * 1000000000LL;
constexpr int64_t kT0System = 1700000000LL * 1000000000LL;

int64_t AtSeconds(double seconds) { return kT0Steady + static_cast<int64_t>(seconds * 1e9 + 0.5); }

OpTimelineSummaryContext TestContext() {
  OpTimelineSummaryContext context;
  context.pid = 42;
  context.import_steady_ns = kT0Steady;
  context.import_system_ns = kT0System;
  context.path = "/out/op_timeline_host_42.jsonl";
  return context;
}

// A graph compile-only op, a graph execute op, an eager op with a compilation and an execution, and
// a copy.
std::vector<ProfiledOperation> MixedOps() {
  ProfiledOperation compile_only;
  compile_only.op_name = "torch_compile";
  compile_only.op_id = 2;
  compile_only.torch_compile = true;
  compile_only.compile_only = true;
  compile_only.neff_cache_key = "graph_key";
  compile_only.backend_start_ns = AtSeconds(81.91);
  compile_only.backend_end_ns = AtSeconds(246.60);

  ProfiledOperation execute;
  execute.op_name = "model_default";
  execute.op_id = 4;
  execute.torch_compile = true;
  execute.neff_cache_key = "graph_key";
  execute.dispatch_slot = 0;
  execute.execute_start_ns = AtSeconds(246.70);
  execute.execute_end_ns = AtSeconds(249.42);

  ProfiledOperation eager;
  eager.op_name = "aten::isin";
  eager.op_id = 3;
  eager.neff_cache_key = "eager_key";
  eager.dispatch_slot = 1;
  eager.backend_start_ns = AtSeconds(44.16);
  eager.backend_end_ns = AtSeconds(45.59);
  eager.execute_start_ns = AtSeconds(45.69);
  eager.execute_end_ns = AtSeconds(45.70);

  ProfiledOperation copy;
  copy.op_name = "neuron::copy::cpu_to_neuron";
  copy.op_id = 1;
  copy.dispatch_slot = 0;
  copy.execute_start_ns = AtSeconds(0.05);
  copy.execute_end_ns = AtSeconds(4.21);
  return {copy, compile_only, eager, execute};
}

TEST_F(OpTimelineDumpTest, SummaryKeepsFirstAndLastByKind) {
  OpTimelineSummary summary;
  for (const auto& op : MixedOps()) summary.Add(op);
  using S = OpTimelineSummary;
  EXPECT_EQ(summary.ops, 4u);
  EXPECT_EQ(summary.graph_compiles, 1u);
  EXPECT_EQ(summary.eager_compiles, 1u);
  EXPECT_EQ(summary.neff_executions, 2u) << "the copy and the compile-only op are not executions";
  EXPECT_EQ(summary.compile_total_ns,
            (AtSeconds(246.60) - AtSeconds(81.91)) + (AtSeconds(45.59) - AtSeconds(44.16)));

  EXPECT_EQ(summary.marks[S::kFirstCompileStart][S::kAll].ns, AtSeconds(44.16));
  EXPECT_EQ(summary.marks[S::kFirstCompileStart][S::kAll].op_name, "aten::isin");
  EXPECT_EQ(summary.marks[S::kFirstCompileStart][S::kGraph].ns, AtSeconds(81.91));
  EXPECT_EQ(summary.marks[S::kLastCompileEnd][S::kAll].ns, AtSeconds(246.60));
  EXPECT_EQ(summary.marks[S::kLastCompileEnd][S::kAll].op_id, 2u);
  EXPECT_EQ(summary.marks[S::kFirstExecutionStart][S::kAll].ns, AtSeconds(45.69));
  EXPECT_EQ(summary.marks[S::kFirstExecutionStart][S::kGraph].ns, AtSeconds(246.70));
  EXPECT_EQ(summary.marks[S::kLastExecutionEnd][S::kAll].ns, AtSeconds(249.42));
  EXPECT_EQ(summary.marks[S::kLastExecutionEnd][S::kEager].ns, AtSeconds(45.70));
}

TEST_F(OpTimelineDumpTest, SummaryUsesTheReportedCompilerTime) {
  // The service reports 100 ns of compiler time in a 400 ns backend call.
  auto op = MakeOp("aten::add", 1);
  op.compiler_ns = 100;
  EXPECT_EQ(CompilerStartNs(op), 600);
  OpTimelineSummary summary;
  summary.Add(op);
  using S = OpTimelineSummary;
  EXPECT_EQ(summary.compile_total_ns, 100);
  EXPECT_EQ(summary.marks[S::kFirstCompileStart][S::kAll].ns, 600);
  EXPECT_EQ(summary.marks[S::kLastCompileEnd][S::kAll].ns, 700);
  // Without a reported time, the compile starts at the backend start.
  op.compiler_ns = -1;
  EXPECT_EQ(CompilerStartNs(op), 300);
}

TEST_F(OpTimelineDumpTest, SummaryLinesHaveTheAgreedShape) {
  OpTimelineSummary summary;
  for (const auto& op : MixedOps()) summary.Add(op);
  const auto lines = FormatOpTimelineSummaryLines(summary, TestContext());
  ASSERT_EQ(lines.size(), 11u);
  EXPECT_EQ(lines[0],
            "[torch_neuronx op_timeline] summary pid=42 rank=- t0=import torch_neuronx "
            "(22:13:20.000 UTC), process age at import -");
  EXPECT_EQ(lines[1],
            "[torch_neuronx op_timeline] milestone                       all      graph      eager"
            "  first/last op (all)");
  EXPECT_EQ(lines[2],
            "[torch_neuronx op_timeline] first neuronx-cc start       44.16s     81.91s     44.16s"
            "  aten::isin op_id=3 22:14:04.160");
  EXPECT_EQ(lines[5],
            "[torch_neuronx op_timeline] last neuronx-cc end         246.60s    246.60s     45.59s"
            "  torch_compile op_id=2 22:17:26.600");
  EXPECT_EQ(lines[6],
            "[torch_neuronx op_timeline] first execution start        45.69s    246.70s     45.69s"
            "  aten::isin op_id=3 22:14:05.690");
  EXPECT_EQ(lines[10],
            "[torch_neuronx op_timeline] neuronx-cc compiles=2 (graph 1, eager 1) total=166.1s; "
            "NEFF executions=2; dump=/out/op_timeline_host_42.jsonl");
}

TEST_F(OpTimelineDumpTest, SummaryPrintsDashForEmptyCategories) {
  OpTimelineSummary summary;
  ProfiledOperation eager_compile;
  eager_compile.op_name = "aten::mm";
  eager_compile.op_id = 5;
  eager_compile.backend_start_ns = AtSeconds(1.0);
  eager_compile.backend_end_ns = AtSeconds(2.0);
  summary.Add(eager_compile);
  auto context = TestContext();
  context.rank = "3";
  context.process_age_at_import_ns = 1500000000;
  const auto lines = FormatOpTimelineSummaryLines(summary, context);
  ASSERT_EQ(lines.size(), 11u);
  EXPECT_TRUE(Contains(lines[0], "rank=3 ")) << lines[0];
  EXPECT_TRUE(Contains(lines[0], "process age at import 1.50s")) << lines[0];
  EXPECT_EQ(lines[2],
            "[torch_neuronx op_timeline] first neuronx-cc start        1.00s          -      1.00s"
            "  aten::mm op_id=5 22:13:21.000");
  EXPECT_EQ(lines[6],
            "[torch_neuronx op_timeline] first execution start             -          -          -"
            "  -");

  const std::string record = FormatOpTimelineSummaryRecord(summary, context);
  EXPECT_TRUE(Contains(record, R"("record":"summary")"));
  EXPECT_TRUE(Contains(record, R"("first_neuronx_cc_start":{"all":{"steady_ns":)"));
  EXPECT_TRUE(Contains(record, R"("since_t0_s":1.000000,"op_name":"aten::mm","op_id":5})"));
  EXPECT_TRUE(Contains(record, R"("graph":null)"));
  EXPECT_TRUE(
      Contains(record, R"("first_execution_start":{"all":null,"graph":null,"eager":null})"));
  EXPECT_TRUE(Contains(record, R"("process_age_at_import_ns":1500000000)"));
}

TEST_F(OpTimelineDumpTest, WriteSummaryPrintsOnceAndAppendsTheLastRecord) {
  OpTimelineDump dump(dir_.string(), "", "", "");
  dump.Record(MakeOp("compiled_op", 1));
  dump.Shutdown();

  testing::internal::CaptureStderr();
  dump.WriteSummary();
  dump.WriteSummary();
  const std::string err = testing::internal::GetCapturedStderr();
  size_t summary_lines = 0;
  for (size_t at = err.find("[torch_neuronx op_timeline]"); at != std::string::npos;
       at = err.find("[torch_neuronx op_timeline]", at + 1)) {
    ++summary_lines;
  }
  EXPECT_EQ(summary_lines, 11u) << err;
  EXPECT_TRUE(Contains(err, "compiles=1 (graph 0, eager 1)")) << err;
  EXPECT_TRUE(Contains(err, "dump=" + dump.path())) << err;

  dump.Record(MakeOp("after_summary", 2));
  const auto lines = ReadLines(dump.path());
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_TRUE(Contains(lines[0], R"("import_steady_ns":)"));
  EXPECT_TRUE(Contains(lines[0], R"("process_age_at_import_ns":)"));
  EXPECT_TRUE(Contains(lines[2], R"("record":"summary")"));
  EXPECT_TRUE(Contains(lines[2], R"("first_neuronx_cc_start":{"all":{"steady_ns":300,)"));
}

TEST_F(OpTimelineDumpTest, NoSummaryWithoutOps) {
  OpTimelineDump dump(dir_.string(), "", "", "");
  dump.Shutdown();
  testing::internal::CaptureStderr();
  dump.WriteSummary();
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
  EXPECT_TRUE(dump.path().empty());
}

TEST_F(OpTimelineDumpTest, ForkedChildResetsTheSummary) {
  OpTimelineDump dump(dir_.string(), "", "", "");
  dump.Record(MakeOp("parent_op", 1));
  dump.Flush();
  ASSERT_EQ(dump.summary().ops, 1u);
  const int64_t parent_t0 = dump.summary_context().import_steady_ns;

  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    bool ok = dump.summary().ops == 0;
    dump.Record(MakeOp("child_op", 2));
    dump.Flush();
    const auto summary = dump.summary();
    ok = ok && summary.ops == 1 &&
         summary.marks[OpTimelineSummary::kFirstCompileStart][OpTimelineSummary::kAll].op_name ==
             "child_op" &&
         dump.summary_context().import_steady_ns == parent_t0 &&
         dump.summary_context().pid == getpid();
    _exit(ok ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0) << "the child summary is wrong";
  EXPECT_EQ(dump.summary().ops, 1u);
}

TEST_F(OpTimelineDumpTest, FormatEscapesStringsAndKeepsFields) {
  auto op = MakeOp("a\"b\\c\nd", 7);
  op.compile_only = true;
  const std::string line = FormatOpTimelineRecord(op);
  EXPECT_TRUE(Contains(line, R"("op_name":"a\"b\\c\nd")"));
  EXPECT_TRUE(Contains(line, R"("op_id":7)"));
  EXPECT_TRUE(Contains(line, R"("backend_start_ns":300)"));
  EXPECT_TRUE(Contains(line, R"("backend_end_ns":700)"));
  EXPECT_TRUE(Contains(line, R"("compile_only":true)"));
  EXPECT_TRUE(Contains(line, R"("compile_outcome":"compiled")"));
  EXPECT_EQ(line.front(), '{');
  EXPECT_EQ(line.back(), '}');
  EXPECT_FALSE(Contains(line, "\n"));
}

TEST_F(OpTimelineDumpTest, RecordsRoundTripWithHeader) {
  OpTimelineDump dump(dir_.string(), "3", "1", "1.2.3", /*batch_size=*/2);
  for (uint64_t i = 1; i <= 5; ++i) dump.Record(MakeOp("op" + std::to_string(i), i));
  dump.Flush();

  const std::string path = dump.path();
  EXPECT_TRUE(Contains(path, "_" + std::to_string(getpid()) + "_rank3.jsonl")) << path;
  const auto lines = ReadLines(path);
  ASSERT_EQ(lines.size(), 6u);
  EXPECT_TRUE(Contains(lines[0], R"("record":"header")"));
  EXPECT_TRUE(Contains(lines[0], R"("schema_version":1)"));
  EXPECT_TRUE(Contains(lines[0], R"("rank":"3")"));
  EXPECT_TRUE(Contains(lines[0], R"("local_rank":"1")"));
  EXPECT_TRUE(Contains(lines[0], R"("torch_neuronx_version":"1.2.3")"));
  EXPECT_TRUE(Contains(lines[0], R"("steady_to_system_offset_ns":)"));
  for (size_t i = 1; i <= 5; ++i) {
    EXPECT_TRUE(Contains(lines[i], R"("record":"op")"));
    EXPECT_TRUE(Contains(lines[i], "\"op_name\":\"op" + std::to_string(i) + "\""));
  }
  EXPECT_EQ(dump.summary_context().rank, "3");
}

TEST_F(OpTimelineDumpTest, WriterWritesFullBatchWithoutFlush) {
  OpTimelineDump dump(dir_.string(), "", "", "", /*batch_size=*/1,
                      /*flush_interval=*/std::chrono::milliseconds(60000));
  dump.Record(MakeOp("batched", 1));
  const auto lines = WaitForLines(dump, 2);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_TRUE(Contains(lines[1], R"("op_name":"batched")"));
}

TEST_F(OpTimelineDumpTest, WriterWritesPartialBatchAfterInterval) {
  OpTimelineDump dump(dir_.string(), "", "", "", /*batch_size=*/1000,
                      /*flush_interval=*/std::chrono::milliseconds(20));
  dump.Record(MakeOp("interval", 1));
  const auto lines = WaitForLines(dump, 2);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_TRUE(Contains(lines[1], R"("op_name":"interval")"));
}

TEST_F(OpTimelineDumpTest, RecordAfterShutdownIsWrittenByCaller) {
  OpTimelineDump dump(dir_.string(), "", "", "");
  dump.Record(MakeOp("before", 1));
  dump.Shutdown();
  dump.Record(MakeOp("after", 2));
  const auto lines = ReadLines(dump.path());
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_TRUE(Contains(lines[1], R"("op_name":"before")"));
  EXPECT_TRUE(Contains(lines[2], R"("op_name":"after")"));
}

TEST_F(OpTimelineDumpTest, UnwritableDirectoryTurnsTheDumpOff) {
  fs::create_directories(dir_);
  const fs::path file = dir_ / "not_a_directory";
  std::ofstream(file) << "x";
  OpTimelineDump dump((file / "sub").string(), "", "", "");
  dump.Record(MakeOp("lost", 1));
  dump.Flush();
  EXPECT_FALSE(dump.enabled());
  EXPECT_TRUE(dump.path().empty());
  dump.Record(MakeOp("ignored", 2));
  dump.Flush();
}

TEST_F(OpTimelineDumpTest, SymlinkAtTheDumpPathTurnsTheDumpOff) {
  fs::create_directories(dir_);
  const fs::path target = dir_ / "target";
  std::ofstream(target) << "keep";
  char host[256] = {};
  ASSERT_EQ(gethostname(host, sizeof(host) - 1), 0);
  const fs::path link =
      dir_ / ("op_timeline_" + std::string(host) + "_" + std::to_string(getpid()) + ".jsonl");
  fs::create_symlink(target, link);
  OpTimelineDump dump(dir_.string(), "", "", "");
  // After Shutdown(), Record() writes on this thread.
  dump.Shutdown();
  testing::internal::CaptureStderr();
  dump.Record(MakeOp("lost", 1));
  const std::string err = testing::internal::GetCapturedStderr();
  EXPECT_FALSE(dump.enabled());
  EXPECT_TRUE(dump.path().empty());
  EXPECT_TRUE(Contains(err, "cannot write to")) << err;
  EXPECT_TRUE(fs::is_symlink(link));
  std::ifstream in(target);
  const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_EQ(content, "keep");
}

TEST_F(OpTimelineDumpTest, OffWhenTheSwitchIsZero) {
  setenv("TORCH_NEURONX_OP_TIMELINE", "0", 1);
  OpTimelineDump::Initialize("1.2.3");
  EXPECT_EQ(OpTimelineDump::Get(), nullptr);
}

TEST_F(OpTimelineDumpTest, ForkedChildWritesOnlyItsOwnFile) {
  OpTimelineDump dump(dir_.string(), "", "", "", /*batch_size=*/1000,
                      /*flush_interval=*/std::chrono::milliseconds(60000));
  dump.Record(MakeOp("parent_before_fork", 1));

  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    dump.Record(MakeOp("child_op", 2));
    dump.Flush();
    const std::string path = dump.path();
    const auto lines = ReadLines(path);
    const bool ok = Contains(path, "_" + std::to_string(getpid()) + ".jsonl") &&
                    lines.size() == 2 && Contains(lines[1], R"("op_name":"child_op")");
    _exit(ok ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0) << "the child wrote a wrong file";

  dump.Record(MakeOp("parent_after_fork", 3));
  dump.Flush();
  const std::string path = dump.path();
  EXPECT_TRUE(Contains(path, "_" + std::to_string(getpid()) + ".jsonl")) << path;
  const auto lines = ReadLines(path);
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_TRUE(Contains(lines[1], R"("op_name":"parent_before_fork")"));
  EXPECT_TRUE(Contains(lines[2], R"("op_name":"parent_after_fork")"));
  size_t files = 0;
  for (const auto& entry : fs::directory_iterator(dir_)) {
    (void)entry;
    ++files;
  }
  EXPECT_EQ(files, 2u);
}

// Times of the CompileStats tests: steady clock nanoseconds after the creation of the stats.
int64_t AfterNow(int64_t ns) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
             .count() +
         1000000000LL + ns;
}

ProfiledOperation StreamOp(const std::string& outcome, int64_t submit, int64_t compile_end,
                           int64_t start, int64_t end) {
  ProfiledOperation op;
  op.op_name = "aten::mul";
  op.neff_cache_key = "mul_key";
  op.compile_outcome = outcome;
  op.submit_time_ns = submit;
  op.compile_end_ns = compile_end;
  op.execute_start_ns = start;
  op.execute_end_ns = end;
  return op;
}

TEST_F(OpTimelineDumpTest, CompileStatsRecordsAnOwnCompile) {
  CompileStats stats;
  auto op = MakeOp("aten::add", 1);
  op.neff_cache_key = "add_key";
  op.compiler_ns = 350;
  op.service_queue_ns = 40;
  op.lock_start_ns = 200;
  op.lock_acquired_ns = 260;
  stats.Add(op);
  auto hit = MakeOp("aten::sub", 2);
  hit.compile_outcome = "persistent_hit";
  stats.Add(hit);
  auto failed = MakeOp("aten::div", 3);
  failed.neff_cache_key = "div_key";
  failed.compile_outcome = "failed";
  stats.Add(failed);

  const std::string json = stats.ToJson();
  EXPECT_TRUE(Contains(json, R"("op":"aten::add","key":"add_key","graph":false,"failed":false)"))
      << json;
  EXPECT_TRUE(Contains(json, R"("op":"aten::div","key":"div_key","graph":false,"failed":true)"))
      << json;
  EXPECT_TRUE(Contains(json, R"("compiler_ns":350,"service_queue_ns":40,"lock_wait_ns":60)"));
  EXPECT_FALSE(Contains(json, R"("op":"aten::sub")"));
  EXPECT_TRUE(Contains(json, R"("dropped_compiles":0)"));
  EXPECT_TRUE(Contains(json, R"("clock":"unix_ns")"));
  // The record starts at the compiler start, 350 ns before the backend end.
  std::smatch m;
  ASSERT_TRUE(std::regex_search(json, m, std::regex(R"("start_ns":(\d+),"end_ns":(\d+))"))) << json;
  EXPECT_EQ(std::stoll(m[2].str()) - std::stoll(m[1].str()), 350);
}

TEST_F(OpTimelineDumpTest, CompileStatsWaitStartsAfterEarlierOpsAndSubmit) {
  CompileStats stats;
  const int64_t t = AfterNow(0);
  stats.Add(StreamOp("memory_hit", t + 0, 0, t + 1000, t + 2000));
  stats.Add(StreamOp("waited_pending", t + 1500, t + 5000, t + 5100, t + 6000));
  EXPECT_EQ(stats.WaitNs(0, 0), 3000);
  // A memory hit adds no wait. The persistent hit waits from its submit until its NEFF is ready.
  stats.Add(StreamOp("memory_hit", t + 6000, 0, t + 9000, t + 9500));
  stats.Add(StreamOp("persistent_hit", t + 9600, t + 9700, t + 9800, t + 9900));
  EXPECT_EQ(stats.WaitNs(0, 0), 3100);
  EXPECT_EQ(stats.WaitNs(0, 1), 0);
}

TEST_F(OpTimelineDumpTest, CompileStatsLaterOpRemovesTheBusyPart) {
  CompileStats stats;
  const int64_t t = AfterNow(0);
  stats.Add(StreamOp("memory_hit", t + 0, 0, t + 1000, t + 2000));
  stats.Add(StreamOp("compiled", t + 1500, t + 5000, t + 5100, t + 6000));
  ASSERT_EQ(stats.WaitNs(0, 0), 3000);
  // This op completes later but ran in [2500, 3000) of the wait.
  stats.Add(StreamOp("memory_hit", t + 1600, 0, t + 2500, t + 3000));
  EXPECT_EQ(stats.WaitNs(0, 0), 2500);
  // This op covers all of the second part.
  stats.Add(StreamOp("memory_hit", t + 1700, 0, t + 2900, t + 5050));
  EXPECT_EQ(stats.WaitNs(0, 0), 500);
  const std::string json = stats.ToJson();
  EXPECT_TRUE(Contains(json, R"("outcome":"compiled","graph":false,"device":0,"stream":0)"))
      << json;
}

TEST_F(OpTimelineDumpTest, CompileStatsKeepStreamsOfEachDeviceApart) {
  CompileStats stats;
  const int64_t t = AfterNow(0);
  stats.Add(StreamOp("memory_hit", t + 0, 0, t + 1000, t + 2000));
  stats.Add(StreamOp("compiled", t + 1500, t + 5000, t + 5100, t + 6000));
  ASSERT_EQ(stats.WaitNs(0, 0), 3000);
  // Stream 0 of device 1 runs in the wait of stream 0 of device 0. That wait stays the same.
  auto other_device = StreamOp("compiled", t + 1500, t + 2500, t + 2600, t + 4000);
  other_device.device_index = 1;
  stats.Add(other_device);
  EXPECT_EQ(stats.WaitNs(0, 0), 3000);
  // Device 1 has its own stream state, so the wait of its op starts at the op submit.
  EXPECT_EQ(stats.WaitNs(1, 0), 1000);
  const std::string json = stats.ToJson();
  EXPECT_TRUE(Contains(json, R"("device":1,"stream":0)")) << json;
}

// Ops 12 to 14 of a cold run, in ns after the submit of op 13. Op 13 makes the graph NEFF. Op 14 is
// a compile-only waiter for the same NEFF, and it completes before op 13.
std::vector<ProfiledOperation> GraphCompileOps(int64_t t) {
  auto before = StreamOp("memory_hit", t - 1539128432, 0, t - 46577166, t - 42411928);
  before.op_id = 12;
  auto owner = StreamOp("compiled", t, t + 1461839640, t + 1461839640, t + 1461839935);
  owner.op_id = 13;
  auto waiter =
      StreamOp("waited_pending", t + 32826428, t + 1461794823, t + 1461794823, t + 1461797516);
  waiter.op_id = 14;
  for (auto* op : {&owner, &waiter}) {
    op->op_name = "torch_compile";
    op->neff_cache_key = "graph_key";
    op->torch_compile = true;
    op->compile_only = true;
  }
  return {before, owner, waiter};
}

// The stream waits once: op 13, from its submit to the end of its compilation.
void ExpectOnlyTheOwnerWaits(const CompileStats& stats) {
  EXPECT_EQ(stats.WaitNs(0, 0), 1461839640);
  const std::string json = stats.ToJson();
  size_t waits = 0;
  for (size_t at = json.find(R"("outcome":)"); at != std::string::npos;
       at = json.find(R"("outcome":)", at + 1)) {
    ++waits;
  }
  EXPECT_EQ(waits, 1u) << json;
  EXPECT_NE(
      json.find(R"("op":"torch_compile","key":"graph_key","outcome":"compiled","graph":true,)"),
      std::string::npos)
      << json;
}

TEST_F(OpTimelineDumpTest, CompileStatsGiveTheWaitToTheOwnerThatCompletesLate) {
  CompileStats stats;
  const auto ops = GraphCompileOps(AfterNow(2000000000));
  stats.Add(ops[0]);
  stats.Add(ops[2]);
  stats.Add(ops[1]);
  ExpectOnlyTheOwnerWaits(stats);
}

TEST_F(OpTimelineDumpTest, CompileStatsGiveTheSameWaitWhenTheOwnerCompletesFirst) {
  CompileStats stats;
  for (const auto& op : GraphCompileOps(AfterNow(2000000000))) stats.Add(op);
  ExpectOnlyTheOwnerWaits(stats);
}

TEST_F(OpTimelineDumpTest, CompileStatsLateOpTrimsTheWaitOfALaterOp) {
  // Op 3 waits for a different NEFF. Its wait starts after op 2 ends, in each completion order.
  for (const bool late : {false, true}) {
    CompileStats stats;
    const int64_t t = AfterNow(0);
    auto first = StreamOp("compiled", t + 1000, t + 5000, t + 5000, t + 5001);
    first.op_id = 2;
    first.compile_only = true;
    auto second = StreamOp("compiled", t + 1500, t + 8000, t + 8000, t + 8002);
    second.op_id = 3;
    second.compile_only = true;
    stats.Add(late ? second : first);
    stats.Add(late ? first : second);
    EXPECT_EQ(stats.WaitNs(0, 0), 4000 + 2999) << "late=" << late;
  }
}

TEST_F(OpTimelineDumpTest, CompileStatsOffWhenTheSwitchIsZero) {
  setenv("TORCH_NEURONX_OP_TIMELINE", "0", 1);
  CompileStats::Initialize();
  EXPECT_EQ(CompileStats::Get(), nullptr);
}

}  // namespace
}  // namespace at::neuron
