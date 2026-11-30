#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tests/csrc/mocks/MockKernelExecution.h"
#include "tests/csrc/mocks/MockNRT.h"
#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/concatenation/ConcatenationMetrics.h"

using namespace torch_neuronx;

class NeuronOpTrackingTest : public ::testing::Test {
 protected:
  torch_neuronx::testing::MockNRTSession mock_session_;

  void Record(uint64_t& id, const std::string& name, const std::vector<std::string>& names) {
    std::vector<std::unique_ptr<at::neuron::OperationContext>> owners;
    std::vector<at::neuron::OperationContext*> operations;
    for (const auto& op_name : names) {
      auto kernel = std::make_unique<
          ::testing::NiceMock<at::neuron::testing::MockXLACompilableKernelExecution>>(op_name);
      owners.push_back(std::make_unique<at::neuron::OperationContext>(std::move(kernel)));
      operations.push_back(owners.back().get());
    }
    ConcatenatedOpTracker::getInstance().record_cached(id, name, operations);
  }
  void SetUp() override {
    nrt_instance_info_t info{};
    info.family = NRT_INSTANCE_TRN3;
    EXPECT_CALL(*torch_neuronx::testing::MockNRT::GetInstance(),
                nrt_get_instance_info(::testing::_, ::testing::_))
        .Times(::testing::AnyNumber())
        .WillRepeatedly(
            ::testing::DoAll(::testing::SetArgPointee<0>(info), ::testing::Return(NRT_SUCCESS)));
    ConcatenationMetrics::getInstance().configure(true);
    clearOpTracking();
    ConcatenationProfiler::getInstance().set_enabled(false);
  }
  void TearDown() override {
    ConcatenationMetrics::getInstance().configure(false);
    clearOpTracking();
    ConcatenationProfiler::getInstance().set_enabled(false);
  }
};

// ============================================================================
// ConcatenatedOpTracker Tests
// ============================================================================

TEST_F(NeuronOpTrackingTest, TrackerEmptyOnStart) {
  EXPECT_EQ(getConcatenatedOps().size(), 0);
  EXPECT_EQ(getConcatenatedOpExecutionCounts().size(), 0);
}

TEST_F(NeuronOpTrackingTest, TrackerRecordAndRetrieve) {
  std::vector<std::string> ops = {"aten::mm", "aten::add.Tensor"};
  uint64_t id = 0;
  Record(id, "aten::mm|aten::add.Tensor", ops);

  auto result = getConcatenatedOps();
  ASSERT_EQ(result.size(), 1);
  ASSERT_TRUE(result.count("aten::mm|aten::add.Tensor"));
  EXPECT_EQ(result["aten::mm|aten::add.Tensor"].size(), 2);
  EXPECT_EQ(result["aten::mm|aten::add.Tensor"][0], "aten::mm");
  EXPECT_EQ(result["aten::mm|aten::add.Tensor"][1], "aten::add.Tensor");
}

TEST_F(NeuronOpTrackingTest, TrackerDeduplicationAndExecutionCounts) {
  uint64_t id = 0, other = 0;
  // Record the same cached definition three times.
  Record(id, "op_a|op_b", {"op_a", "op_b"});
  Record(id, "op_a|op_b", {"op_a", "op_b"});
  Record(id, "op_a|op_b", {"op_a", "op_b"});
  // Different group recorded once
  Record(other, "op_c|op_d", {"op_c", "op_d"});

  // Verify deduplication: ops map should have 2 entries, not 4
  auto ops = getConcatenatedOps();
  ASSERT_EQ(ops.size(), 2);
  EXPECT_EQ(ops["op_a|op_b"].size(), 2);
  EXPECT_EQ(ops["op_c|op_d"].size(), 2);

  // Counts describe repeated formation from one cached definition.
  auto counts = getConcatenatedOpExecutionCounts();
  ASSERT_EQ(counts.size(), 2);
  EXPECT_EQ(counts["op_a|op_b"], 3);
  EXPECT_EQ(counts["op_c|op_d"], 1);
}

TEST_F(NeuronOpTrackingTest, TrackerClear) {
  uint64_t id = 0;
  Record(id, "op_a|op_b", {"op_a", "op_b"});
  ASSERT_GT(getConcatenatedOps().size(), 0);

  clearOpTracking();
  EXPECT_EQ(getConcatenatedOps().size(), 0);
  EXPECT_EQ(getConcatenatedOpExecutionCounts().size(), 0);
}

// ============================================================================
// ConcatenationProfiler Tests
// ============================================================================

TEST_F(NeuronOpTrackingTest, ProfilerDisabledByDefault) {
  EXPECT_FALSE(ConcatenationProfiler::getInstance().is_enabled());
}

TEST_F(NeuronOpTrackingTest, ProfilerNoRecordWhenDisabled) {
  logConcatenationProfile("op_a|op_b", 1000000.0, 2);
  EXPECT_EQ(getConcatenationProfiles().size(), 0);
}

TEST_F(NeuronOpTrackingTest, ProfilerRecordWhenEnabled) {
  ConcatenationProfiler::getInstance().set_enabled(true);

  // Two invocations of same type, one of different type
  logConcatenationProfile("op_a|op_b", 1000000.0, 2);
  logConcatenationProfile("op_a|op_b", 500000.0, 2);
  logConcatenationProfile("op_c|op_d|op_e", 2000000.0, 3);

  auto profiles = getConcatenationProfiles();
  ASSERT_EQ(profiles.size(), 2);

  auto& ab = profiles["op_a|op_b"];
  EXPECT_EQ(ab.invocation_count, 2);
  ASSERT_EQ(ab.merge_times_ns.size(), 2);
  EXPECT_DOUBLE_EQ(ab.merge_times_ns[0], 1000000.0);
  EXPECT_DOUBLE_EQ(ab.merge_times_ns[1], 500000.0);
  EXPECT_EQ(ab.group_sizes[0], 2);

  auto& cde = profiles["op_c|op_d|op_e"];
  EXPECT_EQ(cde.invocation_count, 1);
  EXPECT_EQ(cde.group_sizes[0], 3);
}

TEST_F(NeuronOpTrackingTest, ProfilerBoundsSamplesAndTypes) {
  auto& profiler = ConcatenationProfiler::getInstance();
  profiler.set_enabled(true, 2, 1);
  logConcatenationProfile("first", 1, 2);
  logConcatenationProfile("first", 2, 3);
  logConcatenationProfile("first", 3, 4);
  logConcatenationProfile("second", 4, 5);
  profiler.set_enabled(false);
  auto profiles = getConcatenationProfiles();
  ASSERT_EQ(profiles.size(), 1);
  EXPECT_EQ(profiles.at("first").invocation_count, 3);
  EXPECT_EQ(profiles.at("first").merge_times_ns, (std::vector<double>{2, 3}));
  EXPECT_EQ(profiles.at("first").group_sizes, (std::vector<int64_t>{3, 4}));
  EXPECT_EQ(profiler.status().at("dropped_types"), 1);
  EXPECT_THROW(profiler.set_enabled(true, 0, 1), std::invalid_argument);
}

TEST_F(NeuronOpTrackingTest, ProfilerClearedByOpTrackingClear) {
  ConcatenationProfiler::getInstance().set_enabled(true);
  logConcatenationProfile("op_a|op_b", 1000000.0, 2);
  ASSERT_EQ(getConcatenationProfiles().size(), 1);

  clearOpTracking();  // Should also clear profiler data
  EXPECT_EQ(getConcatenationProfiles().size(), 0);
}

TEST_F(NeuronOpTrackingTest, ProfileResizePreservesNewestPairedSamples) {
  auto& profiler = ConcatenationProfiler::getInstance();
  profiler.set_enabled(true, 3, 2);
  for (int i = 1; i <= 5; ++i) profiler.record("group", i * 100, i);
  profiler.set_enabled(true, 2, 2);
  auto profile = profiler.get_profiles().at("group");
  EXPECT_EQ(profile.invocation_count, 5);
  EXPECT_EQ(profile.merge_times_ns, (std::vector<double>{400, 500}));
  EXPECT_EQ(profile.group_sizes, (std::vector<int64_t>{4, 5}));
  profiler.set_enabled(true, 5, 2);
  profiler.record("group", 600, 6);
  profile = profiler.get_profiles().at("group");
  EXPECT_EQ(profile.invocation_count, 6);
  EXPECT_EQ(profile.merge_times_ns, (std::vector<double>{400, 500, 600}));
  EXPECT_EQ(profile.group_sizes, (std::vector<int64_t>{4, 5, 6}));
}

TEST_F(NeuronOpTrackingTest, ProfilingUsesOneEnableFlag) {
  auto& metrics = ConcatenationMetrics::getInstance();
  auto& profiler = ConcatenationProfiler::getInstance();
  profiler.set_enabled(true);
  EXPECT_TRUE(metrics.profiling_enabled());
  EXPECT_TRUE(profiler.is_enabled());
  metrics.set_profiling_enabled(false);
  EXPECT_FALSE(profiler.is_enabled());
  profiler.record("disabled", 1, 2);
  EXPECT_TRUE(profiler.get_profiles().empty());
}
