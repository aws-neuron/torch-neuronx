/* Copyright Amazon Web Services and its Affiliates. All Rights Reserved.
==============================================================================*/
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "torch_neuronx/csrc/core/utils/Environment.h"
#include "torch_neuronx/csrc/core/utils/ProcessExecutor.h"

namespace at::neuron::utils {
namespace {

constexpr const char* kName = "TORCH_NEURONX_ENVIRONMENT_TEST";

std::optional<std::string> GetEnvOnWorker(const char* name) {
  std::optional<std::string> value;
  std::thread([&] {
    MarkEnvironmentWorkerThread();
    value = GetEnv(name);
  }).join();
  return value;
}

TEST(EnvironmentTest, GetEnvSeesSetenvOnTheCallingThread) {
  ::setenv(kName, "a", 1);
  EXPECT_EQ(GetEnv(kName), "a");
  ::setenv(kName, "b", 1);
  EXPECT_EQ(GetEnv(kName), "b");
  ::unsetenv(kName);
  EXPECT_EQ(GetEnv(kName), std::nullopt);
}

TEST(EnvironmentTest, WorkerReadsTheLastCopy) {
  ::setenv(kName, "a", 1);
  ASSERT_EQ(GetEnv(kName), "a");
  ::setenv(kName, "b", 1);
  // A worker does not read environ, so it keeps the copy from the last GetEnv on this thread.
  EXPECT_EQ(GetEnvOnWorker(kName), "a");
  EXPECT_EQ(GetEnv(kName), "b");
  EXPECT_EQ(GetEnvOnWorker(kName), "b");
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, SnapshotKeepsItsValuesAfterChanges) {
  ::setenv(kName, "a", 1);
  const auto snapshot = CurrentEnvironment();
  ::setenv(kName, "b", 1);
  ::unsetenv(kName);
  EXPECT_EQ(snapshot->Get(kName), "a");
  EXPECT_EQ(CurrentEnvironment()->Get(kName), std::nullopt);
}

// glibc setenv() can move environ and free the old array. With std::getenv on the workers,
// this test crashes. Keep environ small so that the freed array goes to the tcache, which
// overwrites its first entries. The heap noise forces the array to move.
TEST(EnvironmentTest, WorkersDuringSetenvAndUnsetenv) {
  constexpr int kWorkers = 8;
  constexpr int kCycles = 500;
  constexpr int kAddsPerCycle = 48;
  std::atomic<bool> stop{false};
  std::vector<std::thread> workers;
  for (int i = 0; i < kWorkers; ++i) {
    workers.emplace_back([&stop] {
      MarkEnvironmentWorkerThread();
      while (!stop.load(std::memory_order_relaxed)) {
        if (GetEnv("TORCH_NEURONX_ENVIRONMENT_TEST_ABSENT")) {
          std::abort();
        }
        std::this_thread::yield();
      }
    });
  }
  std::vector<std::string> names;
  std::vector<std::unique_ptr<char[]>> noise;
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    for (int i = 0; i < kAddsPerCycle; ++i) {
      names.push_back(std::string(kName) + "_" + std::to_string(i));
      ::setenv(names.back().c_str(), "1", 1);
      noise.emplace_back(new char[16 + (i % 4) * 16]);
    }
    for (const auto& name : names) {
      ::unsetenv(name.c_str());
    }
    names.clear();
    noise.clear();
  }
  stop = true;
  for (auto& worker : workers) {
    worker.join();
  }
}

TEST(EnvironmentTest, ProcessExecutorUsesTheCopyOnAWorker) {
  ::setenv(kName, "1", 1);
  GetEnv(kName);
  ::unsetenv(kName);
  // The worker spawns with the last copy, which still has the variable, and finds sh in PATH.
  std::exception_ptr error;
  std::thread([&] {
    MarkEnvironmentWorkerThread();
    try {
      ProcessExecutor::Execute({"sh", "-c", std::string("test \"$") + kName + "\" = 1"});
    } catch (...) {
      error = std::current_exception();
    }
  }).join();
  EXPECT_EQ(error, nullptr);
  GetEnv(kName);
}

TEST(EnvironmentTest, GetEnvReadsEachEntryForm) {
  ::setenv(kName, "", 1);
  EXPECT_EQ(GetEnv(kName), "");
  ::setenv(kName, "a=b", 1);
  EXPECT_EQ(GetEnv(kName), "a=b");
  // getenv() reads a name with '=' as the start of an entry.
  EXPECT_EQ(GetEnv("TORCH_NEURONX_ENVIRONMENT_TEST=a"), "b");
  EXPECT_EQ(GetEnv("TORCH_NEURONX_ENVIRONMENT_TEST=b"), std::nullopt);
  ::unsetenv(kName);
  // The first entry of a name wins, and an entry without '=' is not a variable.
  char first[] = "TORCH_NEURONX_ENVIRONMENT_TEST=first";
  char second[] = "TORCH_NEURONX_ENVIRONMENT_TEST=second";
  char no_separator[] = "TORCH_NEURONX_ENVIRONMENT_TEST_NO_SEPARATOR";
  char* env[] = {no_separator, first, second, nullptr};
  const EnvironmentSnapshot snapshot(env);
  EXPECT_EQ(snapshot.Get(kName), "first");
  EXPECT_EQ(snapshot.Get("TORCH_NEURONX_ENVIRONMENT_TEST_NO_SEPARATOR"), std::nullopt);
  EXPECT_EQ(snapshot.Get("TORCH_NEURONX_ENVIRONMENT_TEST_ABSENT"), std::nullopt);
}

TEST(EnvironmentTest, ScopeComparesEnvironOneTime) {
  ::setenv(kName, "a", 1);
  const uint64_t before = EnvironComparisonCountForTesting();
  {
    EnvironmentScope scope;
    for (int i = 0; i < 16; ++i) {
      EXPECT_EQ(GetEnv(kName), "a");
      EXPECT_EQ(CurrentEnvironment()->Get(kName), "a");
    }
  }
  EXPECT_EQ(EnvironComparisonCountForTesting() - before, 1u);
  // Out of a scope, each read compares environ, so each read is as current as getenv().
  GetEnv(kName);
  GetEnv(kName);
  EXPECT_EQ(EnvironComparisonCountForTesting() - before, 3u);
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, ScopeComparesEnvironOneTimeWithALargeEnvironment) {
  constexpr int kAdded = 2000;
  for (int i = 0; i < kAdded; ++i) {
    ::setenv((std::string(kName) + "_" + std::to_string(i)).c_str(), "1", 1);
  }
  ::setenv(kName, "a", 1);
  const uint64_t before = EnvironComparisonCountForTesting();
  {
    EnvironmentScope scope;
    for (int i = 0; i < 16; ++i) {
      EXPECT_EQ(GetEnv(kName), "a");
      EXPECT_EQ(GetEnv("TORCH_NEURONX_ENVIRONMENT_TEST_ABSENT"), std::nullopt);
    }
    EXPECT_EQ(GetEnv((std::string(kName) + "_1999").c_str()), "1");
  }
  EXPECT_EQ(EnvironComparisonCountForTesting() - before, 1u);
  for (int i = 0; i < kAdded; ++i) {
    ::unsetenv((std::string(kName) + "_" + std::to_string(i)).c_str());
  }
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, ScopeSeesAChangeMadeBeforeIt) {
  ::setenv(kName, "a", 1);
  ASSERT_EQ(GetEnv(kName), "a");
  ::setenv(kName, "b", 1);
  {
    EnvironmentScope scope;
    EXPECT_EQ(GetEnv(kName), "b");
  }
  ::unsetenv(kName);
  {
    EnvironmentScope scope;
    EXPECT_EQ(GetEnv(kName), std::nullopt);
  }
  ::setenv(kName, "c", 1);
  {
    EnvironmentScope scope;
    EXPECT_EQ(GetEnv(kName), "c");
  }
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, ChangeDuringAScopeTakesEffectAfterIt) {
  ::setenv(kName, "a", 1);
  {
    EnvironmentScope scope;
    ASSERT_EQ(GetEnv(kName), "a");
    ::setenv(kName, "b", 1);
    EXPECT_EQ(GetEnv(kName), "a");
    ::unsetenv(kName);
    EXPECT_EQ(GetEnv(kName), "a");
    ::setenv(kName, "c", 1);
  }
  EXPECT_EQ(GetEnv(kName), "c");
  ::unsetenv(kName);
  EXPECT_EQ(GetEnv(kName), std::nullopt);
}

TEST(EnvironmentTest, NestedScopeUsesTheOuterCopy) {
  ::setenv(kName, "a", 1);
  const uint64_t before = EnvironComparisonCountForTesting();
  {
    EnvironmentScope outer;
    ::setenv(kName, "b", 1);
    {
      EnvironmentScope inner;
      EXPECT_EQ(GetEnv(kName), "a");
    }
    // The end of the inner scope does not end the outer scope.
    EXPECT_EQ(GetEnv(kName), "a");
    EXPECT_EQ(EnvironComparisonCountForTesting() - before, 1u);
  }
  EXPECT_EQ(GetEnv(kName), "b");
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, ScopeOnAWorkerKeepsTheCopyFromItsStart) {
  ::setenv(kName, "a", 1);
  ASSERT_EQ(GetEnv(kName), "a");
  ::setenv(kName, "b", 1);
  std::optional<std::string> at_start;
  std::optional<std::string> after_refresh;
  std::optional<std::string> after_scope;
  std::thread([&] {
    MarkEnvironmentWorkerThread();
    {
      EnvironmentScope scope;
      at_start = GetEnv(kName);
      // Another dispatch thread makes a new copy during the scope.
      std::thread([] { GetEnv(kName); }).join();
      after_refresh = GetEnv(kName);
    }
    after_scope = GetEnv(kName);
  }).join();
  EXPECT_EQ(at_start, "a");
  EXPECT_EQ(after_refresh, "a");
  EXPECT_EQ(after_scope, "b");
  ::unsetenv(kName);
  GetEnv(kName);
}

TEST(EnvironmentTest, ScopeEndsWhenAnExceptionLeavesIt) {
  ::setenv(kName, "a", 1);
  const uint64_t before = EnvironComparisonCountForTesting();
  try {
    EnvironmentScope scope;
    ASSERT_EQ(GetEnv(kName), "a");
    ::setenv(kName, "b", 1);
    throw std::runtime_error("submit failed");
  } catch (const std::runtime_error&) {
  }
  EXPECT_EQ(GetEnv(kName), "b");
  EXPECT_EQ(EnvironComparisonCountForTesting() - before, 2u);
  ::unsetenv(kName);
  GetEnv(kName);
}

// A scope on one thread does not change what another dispatch thread reads.
TEST(EnvironmentTest, ScopeIsLocalToItsThread) {
  ::setenv(kName, "a", 1);
  {
    EnvironmentScope scope;
    ASSERT_EQ(GetEnv(kName), "a");
    std::optional<std::string> value;
    std::thread([&] {
      ::setenv(kName, "b", 1);
      value = GetEnv(kName);
      ::unsetenv(kName);
    }).join();
    EXPECT_EQ(value, "b");
    EXPECT_EQ(GetEnv(kName), "a");
  }
  EXPECT_EQ(GetEnv(kName), std::nullopt);
}

}  // namespace
}  // namespace at::neuron::utils
