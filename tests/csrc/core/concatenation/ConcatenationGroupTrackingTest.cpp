#include <gtest/gtest.h>

#include <cstdlib>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_set>

#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/concatenation/ConcatenationMetrics.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"

using namespace torch_neuronx;

namespace {
thread_local bool count_allocations = false;
thread_local size_t allocation_count = 0;
}  // namespace

void* operator new(std::size_t size) {
  if (count_allocations) ++allocation_count;
  if (auto* result = std::malloc(size == 0 ? 1 : size)) return result;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

static_assert(!std::is_default_constructible_v<ConcatenationGroupTracker>);
static_assert(!std::is_copy_constructible_v<ConcatenationGroupTracker>);
static_assert(!std::is_default_constructible_v<ConcatenatedOpTracker>);
static_assert(!std::is_copy_constructible_v<ConcatenatedOpTracker>);
static_assert(std::is_trivially_copyable_v<ConcatGroupRecord>);
static_assert(std::is_trivially_copyable_v<ConcatFallbackRecord>);

class ConcatenationGroupTrackingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    tracker.configure(false);
    tracker.clear();
  }
  void TearDown() override {
    tracker.configure(false);
    tracker.clear();
  }
  ConcatenationGroupTracker& tracker = ConcatenationGroupTracker::getInstance();
};

class ConcatenationMetricsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    framework_enabled_ = at::neuron::metrics::IsMetricsEnabled();
    at::neuron::metrics::SetMetricsEnabled(false);
    metrics_.configure(false);
    metrics_.clear();
    clearOpTracking();
  }
  void TearDown() override {
    metrics_.configure(false);
    metrics_.clear();
    clearOpTracking();
    at::neuron::metrics::SetMetricsEnabled(framework_enabled_);
  }
  ConcatenationMetrics& metrics_ = ConcatenationMetrics::getInstance();
  bool framework_enabled_ = false;
};

TEST_F(ConcatenationMetricsTest, CountsExecutionWithoutFrameworkMetrics) {
  metrics_.configure(true);
  auto id = metrics_.record_group(3, 0, 1);
  EXPECT_NE(id, 0);
  metrics_.record_event(id, ConcatGroupEvent::Submitted, 0);
  metrics_.record_event(id, ConcatGroupEvent::Completed, 3);
  auto large_id = metrics_.record_group(70, 0, 1);
  metrics_.record_event(large_id, ConcatGroupEvent::Submitted, 0);
  metrics_.record_event(large_id, ConcatGroupEvent::Completed, 70);
  metrics_.add(ConcatCounter::MergeCacheHits, 2);
  metrics_.add(ConcatCounter::NodeCacheHits, 5);
  auto counters = metrics_.counters();
  EXPECT_FALSE(at::neuron::metrics::IsMetricsEnabled());
  EXPECT_EQ(counters.at("Concatenation.GroupsCompleted"), 2);
  EXPECT_EQ(counters.at("Concatenation.OriginalOpsInCompletedGroups"), 73);
  EXPECT_EQ(counters.at("Concatenation.GraphsReduced"), 71);
  EXPECT_EQ(counters.at("Concatenation.CacheHits"), 7);
  EXPECT_EQ(metrics_.completed_group_sizes().at("3"), 1);
  EXPECT_EQ(metrics_.completed_group_sizes().at(">64"), 1);
  EXPECT_EQ(ConcatenationGroupTracker::getInstance().snapshot().groups.size(), 2);
  EXPECT_TRUE(getConcatenatedOps().empty());
}

TEST_F(ConcatenationMetricsTest, OffIgnoresFrameworkEnableAndFailureCountersStaySeparate) {
  at::neuron::metrics::SetMetricsEnabled(true);
  metrics_.record_group(3, 0, 1);
  metrics_.record_event(0, ConcatGroupEvent::Completed, 3);
  EXPECT_EQ(metrics_.counters().at("Concatenation.GroupsCreated"), 0);
  EXPECT_TRUE(metrics_.completed_group_sizes().empty());
  metrics_.configure(true);
  metrics_.record_group(3, 0, 1);
  metrics_.record_event(0, ConcatGroupEvent::CompilationFailed, 3);
  metrics_.record_event(0, ConcatGroupEvent::Skipped, 3);
  metrics_.record_fallback(ConcatFallbackReason::InputOutputOverlap, 3);
  EXPECT_EQ(metrics_.counters().at("Concatenation.GroupCompilationFailures"), 1);
  EXPECT_EQ(metrics_.counters().at("Concatenation.GroupsSkipped"), 1);
  EXPECT_EQ(metrics_.counters().at("Concatenation.OverlapRejections"), 1);
  EXPECT_EQ(metrics_.counters().at("Concatenation.GroupsCompleted"), 0);
  EXPECT_TRUE(metrics_.completed_group_sizes().empty());
}

TEST_F(ConcatenationMetricsTest, CollectionAllocatesNoStorageAfterConfiguration) {
  metrics_.configure(true, 2);
  allocation_count = 0;
  count_allocations = true;
  for (int i = 0; i < 1000; ++i) {
    auto id = metrics_.record_group(3, 0, 1);
    metrics_.record_event(id, ConcatGroupEvent::Submitted, 0);
    metrics_.record_event(id, ConcatGroupEvent::Completed, 3);
    metrics_.record_fallback(ConcatFallbackReason::ProcessingFailure, 3);
  }
  count_allocations = false;
  EXPECT_EQ(allocation_count, 0);
}

TEST_F(ConcatenationMetricsTest, CachedDefinitionsReuseStorageAndRecoverAfterClear) {
  metrics_.configure(true, 2);
  auto& definitions = ConcatenatedOpTracker::getInstance();
  uint64_t id = 0;
  std::string name(100, 'x');
  std::vector<at::neuron::OperationContext*> operations;
  definitions.record_cached(id, name, operations);
  auto first_id = id;
  allocation_count = 0;
  count_allocations = true;
  for (int i = 0; i < 1000; ++i) definitions.record_cached(id, name, operations);
  count_allocations = false;
  EXPECT_EQ(allocation_count, 0);
  EXPECT_EQ(getConcatenatedOpExecutionCounts().at(name), 1001);
  definitions.clear();
  definitions.record_cached(id, name, operations);
  EXPECT_GT(id, first_id);
  EXPECT_EQ(getConcatenatedOpExecutionCounts().at(name), 1);
  uint64_t second = 0;
  uint64_t third = 0;
  definitions.record_cached(second, "second", operations);
  definitions.record_cached(third, "third", operations);
  EXPECT_EQ(getConcatenatedOps().size(), 2);
  EXPECT_EQ(definitions.dropped_records(), 1);
}

TEST_F(ConcatenationGroupTrackingTest, DisabledTrackingRetainsNothing) {
  EXPECT_EQ(tracker.record_group(2, 0, 1), 0);
  tracker.record_fallback(ConcatFallbackReason::ProcessingFailure, 2);
  EXPECT_TRUE(tracker.snapshot().groups.empty());
  EXPECT_TRUE(tracker.snapshot().fallbacks.empty());
}

TEST_F(ConcatenationGroupTrackingTest, RecordsCountsAndDistinctInstances) {
  tracker.configure(true);
  auto first = tracker.record_group(3, 2, 7);
  auto second = tracker.record_group(3, 2, 7);
  auto different_graph = tracker.record_group(5, 2, 7);
  EXPECT_NE(first, second);
  EXPECT_NE(second, different_graph);
  auto result = tracker.snapshot();
  ASSERT_EQ(result.groups.size(), 3);
  EXPECT_EQ(result.groups[0].original_op_count, 3);
  EXPECT_EQ(result.groups[0].device_id, 2);
  EXPECT_EQ(result.groups[0].stream_id, 7);
  EXPECT_EQ(result.groups[0].state, ConcatGroupEvent::Formed);
  EXPECT_FALSE(result.groups[0].device_submitted);
  EXPECT_EQ(result.groups[2].original_op_count, 5);
}

TEST_F(ConcatenationGroupTrackingTest, FailedCompilationDoesNotBecomeCompleted) {
  tracker.configure(true);
  auto id = tracker.record_group(2, 0, 1);
  tracker.record_event(id, ConcatGroupEvent::CompilationFailed);
  tracker.record_event(id, ConcatGroupEvent::Ready);
  tracker.record_event(id, ConcatGroupEvent::Completed);
  auto group = tracker.snapshot().groups.at(0);
  EXPECT_EQ(group.state, ConcatGroupEvent::CompilationFailed);
  EXPECT_FALSE(group.device_submitted);
}

TEST_F(ConcatenationGroupTrackingTest, PreservesFullLogicalStreamId) {
  tracker.configure(true);
  int64_t stream_id = (int64_t{1} << 35) | 3;
  tracker.record_group(2, 0, stream_id);
  EXPECT_EQ(tracker.snapshot().groups.at(0).stream_id, stream_id);
}

TEST_F(ConcatenationGroupTrackingTest, SuccessfulCompletionRetainsSubmissionEvidence) {
  tracker.configure(true);
  auto id = tracker.record_group(2, 0, 1);
  tracker.record_event(id, ConcatGroupEvent::Ready);
  tracker.record_event(id, ConcatGroupEvent::Submitted);
  tracker.record_event(id, ConcatGroupEvent::Completed);
  tracker.record_event(id, ConcatGroupEvent::Ready);
  auto group = tracker.snapshot().groups.at(0);
  EXPECT_EQ(group.state, ConcatGroupEvent::Completed);
  EXPECT_TRUE(group.device_submitted);
}

TEST_F(ConcatenationGroupTrackingTest, NoWorkRemainsSkipped) {
  tracker.configure(true);
  auto id = tracker.record_group(2, 0, 1);
  tracker.record_event(id, ConcatGroupEvent::Skipped);
  tracker.record_event(id, ConcatGroupEvent::Completed);
  auto group = tracker.snapshot().groups.at(0);
  EXPECT_EQ(group.state, ConcatGroupEvent::Skipped);
  EXPECT_FALSE(group.device_submitted);
}

TEST_F(ConcatenationGroupTrackingTest, CapacityEvictsOldRecordsAndIgnoresLateEvents) {
  tracker.configure(true, 2);
  auto evicted = tracker.record_group(2, 0, 1);
  tracker.record_group(2, 0, 1);
  tracker.record_group(2, 0, 1);
  tracker.record_event(evicted, ConcatGroupEvent::Completed);
  auto result = tracker.snapshot();
  ASSERT_EQ(result.groups.size(), 2);
  EXPECT_EQ(result.dropped_records, 1);
  EXPECT_EQ(result.groups.front().group_id, evicted + 1);
  EXPECT_EQ(result.groups.back().state, ConcatGroupEvent::Formed);
  EXPECT_EQ(result.groups.front().state, ConcatGroupEvent::Formed);
  tracker.configure(true, 1);
  EXPECT_EQ(tracker.snapshot().groups.size(), 1);
  EXPECT_EQ(tracker.snapshot().dropped_records, 2);
}

TEST_F(ConcatenationGroupTrackingTest, ClearDoesNotReusePendingGroupIds) {
  tracker.configure(true);
  auto old_id = tracker.record_group(2, 0, 1);
  tracker.clear();
  auto new_id = tracker.record_group(2, 0, 1);
  tracker.record_event(old_id, ConcatGroupEvent::Completed);
  EXPECT_GT(new_id, old_id);
  EXPECT_EQ(tracker.snapshot().groups.at(0).state, ConcatGroupEvent::Formed);
}

TEST_F(ConcatenationGroupTrackingTest, DisableStopsNewRecordsAndAllowsPendingCompletion) {
  tracker.configure(true);
  auto id = tracker.record_group(2, 0, 1);
  tracker.record_event(id, ConcatGroupEvent::Submitted);
  tracker.configure(false);
  EXPECT_EQ(tracker.record_group(2, 0, 1), 0);
  tracker.record_event(id, ConcatGroupEvent::Completed);
  EXPECT_EQ(tracker.snapshot().groups.at(0).state, ConcatGroupEvent::Completed);
}

TEST_F(ConcatenationGroupTrackingTest, FallbackVisitsDoNotCreateGroups) {
  tracker.configure(true, 2);
  tracker.record_fallback(ConcatFallbackReason::ProcessingFailure, 2);
  tracker.record_fallback(ConcatFallbackReason::ProcessingFailure, 2);
  tracker.record_fallback(ConcatFallbackReason::InputOutputOverlap, 3);
  auto result = tracker.snapshot();
  EXPECT_TRUE(result.groups.empty());
  ASSERT_EQ(result.fallbacks.size(), 2);
  EXPECT_EQ(result.fallbacks.back().reason, ConcatFallbackReason::InputOutputOverlap);
  EXPECT_EQ(result.fallbacks.back().original_op_count, 3);
  EXPECT_EQ(result.dropped_records, 1);
  tracker.clear();
  EXPECT_TRUE(tracker.snapshot().fallbacks.empty());
  EXPECT_EQ(tracker.snapshot().dropped_records, 0);
}

TEST_F(ConcatenationGroupTrackingTest, ConcurrentRecordsHaveUniqueIds) {
  tracker.configure(true, 400);
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([&] {
      for (int j = 0; j < 100; ++j) {
        auto id = tracker.record_group(2, 0, 1);
        tracker.record_event(id, ConcatGroupEvent::Submitted);
        tracker.record_event(id, ConcatGroupEvent::Completed);
      }
    });
  }
  for (auto& worker : workers) worker.join();
  auto result = tracker.snapshot();
  ASSERT_EQ(result.groups.size(), 400);
  std::unordered_set<uint64_t> ids;
  for (const auto& group : result.groups) {
    EXPECT_TRUE(ids.insert(group.group_id).second);
    EXPECT_EQ(group.state, ConcatGroupEvent::Completed);
  }
}

TEST_F(ConcatenationGroupTrackingTest, ZeroCapacityIsRejected) {
  EXPECT_THROW(tracker.configure(true, 0), std::invalid_argument);
}

TEST_F(ConcatenationGroupTrackingTest, RecordingAndWraparoundDoNotAllocate) {
  tracker.configure(true, 4);
  allocation_count = 0;
  count_allocations = true;
  void* probe = ::operator new(1);
  ::operator delete(probe);
  count_allocations = false;
  ASSERT_EQ(allocation_count, 1);
  allocation_count = 0;
  count_allocations = true;
  for (int i = 0; i < 1000; ++i) {
    auto id = tracker.record_group(3, 0, 1);
    tracker.record_event(id, ConcatGroupEvent::Ready);
    tracker.record_event(id, ConcatGroupEvent::Submitted);
    tracker.record_event(id, ConcatGroupEvent::Completed);
    tracker.record_fallback(ConcatFallbackReason::ProcessingFailure, 2);
  }
  tracker.clear();
  auto id = tracker.record_group(3, 0, 1);
  tracker.record_event(id, ConcatGroupEvent::Completed);
  count_allocations = false;
  EXPECT_EQ(allocation_count, 0);
  auto result = tracker.snapshot();
  ASSERT_EQ(result.groups.size(), 1);
  EXPECT_EQ(result.groups[0].state, ConcatGroupEvent::Completed);
  EXPECT_EQ(result.dropped_records, 0);
}

TEST_F(ConcatenationGroupTrackingTest, ResizeRetainsNewestRecordsAndLateCompletions) {
  tracker.configure(true, 4);
  uint64_t newest = 0;
  for (int i = 0; i < 7; ++i) {
    newest = tracker.record_group(i + 2, 0, 1);
    tracker.record_fallback(ConcatFallbackReason::InvalidatedCacheEntry, i + 2);
  }
  tracker.configure(true, 2);
  tracker.record_event(newest - 2, ConcatGroupEvent::Completed);
  tracker.record_event(newest, ConcatGroupEvent::Submitted);
  auto result = tracker.snapshot();
  ASSERT_EQ(result.groups.size(), 2);
  EXPECT_EQ(result.groups[0].group_id, newest - 1);
  EXPECT_EQ(result.groups[0].state, ConcatGroupEvent::Formed);
  EXPECT_EQ(result.groups[1].state, ConcatGroupEvent::Submitted);
  ASSERT_EQ(result.fallbacks.size(), 2);
  EXPECT_EQ(result.fallbacks[0].original_op_count, 7);
  EXPECT_EQ(result.fallbacks[1].original_op_count, 8);
  EXPECT_EQ(result.dropped_records, 10);
  tracker.configure(true, 8);
  tracker.record_event(newest, ConcatGroupEvent::Completed);
  result = tracker.snapshot();
  EXPECT_EQ(result.groups.size(), 2);
  EXPECT_EQ(result.groups.back().state, ConcatGroupEvent::Completed);
  EXPECT_EQ(result.fallbacks.size(), 2);
  EXPECT_EQ(result.dropped_records, 10);
}

TEST_F(ConcatenationMetricsTest, ArenaOwnsCountersAndReportsEachNameOnce) {
  metrics_.configure(true);
  metrics_.record_group(4, 0, 1);
  metrics_.add(ConcatCounter::MergeCacheHits, 2);
  metrics_.add(ConcatCounter::NodeCacheHits, 3);
  metrics_.add(ConcatCounter::MergeCacheMisses);
  auto* arena = at::neuron::metrics::NeuronMetricsArena::Get();
  for (const auto& [name, value] : metrics_.counters()) {
    ASSERT_NE(arena->GetCounter(name), nullptr);
    EXPECT_EQ(arena->GetCounter(name)->Value(), value);
  }
  const auto report = at::neuron::metrics::CreateMetricReport();
  const std::string heading = "Counter: Concatenation.GroupsCreated\n";
  auto position = report.find(heading);
  ASSERT_NE(position, std::string::npos);
  EXPECT_EQ(report.find(heading, position + heading.size()), std::string::npos);
  EXPECT_EQ(arena->GetCounter("Concatenation.CacheHits")->Value(), 5);
  EXPECT_EQ(arena->GetCounter("Concatenation.CacheMisses")->Value(), 1);
  EXPECT_EQ(arena->GetCounter("Concatenation.GraphsReduced")->Value(), 3);
  arena->ClearCounters();
  for (const auto& [name, value] : metrics_.counters()) EXPECT_EQ(value, 0) << name;
}

TEST_F(ConcatenationMetricsTest, DefinitionResizeKeepsRecentIdsAndFormationCounts) {
  auto& definitions = ConcatenatedOpTracker::getInstance();
  metrics_.configure(true, 3);
  std::vector<at::neuron::OperationContext*> operations;
  uint64_t first = 0, second = 0, third = 0;
  definitions.record_cached(first, "first", operations);
  definitions.record_cached(second, "second", operations);
  definitions.record_cached(third, "third", operations);
  definitions.record_cached(third, "third", operations);
  metrics_.configure(true, 2);
  EXPECT_EQ(definitions.dropped_records(), 1);
  EXPECT_EQ(definitions.get_execution_counts().at("third"), 2);
  EXPECT_EQ(definitions.get_execution_counts().count("first"), 0);
  metrics_.configure(true, 5);
  auto retained_id = third;
  definitions.record_cached(third, "third", operations);
  EXPECT_EQ(third, retained_id);
  EXPECT_EQ(definitions.get_execution_counts().at("third"), 3);
  EXPECT_EQ(definitions.dropped_records(), 1);
}
