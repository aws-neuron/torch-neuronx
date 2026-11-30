/**
 * Unit tests for the cpu_fallback_if predicate of an op registration.
 *
 * GetOrLowerOperation calls the predicate on a cache miss. True caches a CPU marker entry, so a
 * cache hit returns it without the GIL. False or a raising predicate falls through to lower_func.
 */

#include <gtest/gtest.h>
#include <pybind11/eval.h>

#include <chrono>
#include <future>
#include <string>
#include <vector>

#include "torch_neuronx/csrc/core/dispatch/NeuronDispatcher.h"

namespace torch_neuronx {
namespace dispatch {

class NeuronDispatcherTestAccess {
 public:
  static std::shared_ptr<DispatchCacheEntry> GetOrLower(NeuronDispatcher& d, const std::string& key,
                                                        const OpRegistration& reg,
                                                        const std::vector<c10::IValue>& args,
                                                        const c10::FunctionSchema& schema) {
    return d.GetOrLowerOperation(key, reg, args, args, schema);
  }
  static std::shared_ptr<DispatchCacheEntry> CacheLookup(NeuronDispatcher& d,
                                                         const std::string& key) {
    return d.CacheLookup(key);
  }
};

namespace {

using TA = NeuronDispatcherTestAccess;

class PythonEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    if (!Py_IsInitialized()) {
      Py_Initialize();
    }
  }
};

::testing::Environment* const python_env =
    ::testing::AddGlobalTestEnvironment(new PythonEnvironment);

class CpuFallbackIfTest : public ::testing::Test {
 protected:
  void SetUp() override {
    d_ = &NeuronDispatcher::Instance();
    d_->Cleanup();
    py::gil_scoped_acquire gil;
    ns_ = py::dict();
    ns_["__builtins__"] = py::module_::import("builtins");
    // A stub torch_neuronx keeps the lowering path from loading the real extension module.
    py::exec(R"(
import sys, types
sys.modules["torch_neuronx"] = types.SimpleNamespace(_dispatch_context=types.SimpleNamespace())
calls = []
lowered = []
def to_cpu(a, b):
    calls.append((a, b))
    return a > b
def raises(a, b):
    calls.append((a, b))
    raise RuntimeError("predicate error")
def lower(*args, **kwargs):
    lowered.append(args)
    return None
)",
             ns_, ns_);
  }

  OpRegistration Reg(const char* predicate) {
    py::gil_scoped_acquire gil;
    OpRegistration reg{py::none(), ns_["lower"], {}, {}, false, true};
    reg.cpu_fallback_if = ns_[predicate];
    return reg;
  }

  size_t Count(const char* name) {
    py::gil_scoped_acquire gil;
    return py::len(ns_[name]);
  }

  static c10::FunctionSchema Schema() {
    return c10::FunctionSchema(
        "test::op", "",
        {c10::Argument("a", c10::IntType::get()), c10::Argument("b", c10::IntType::get())}, {});
  }

  NeuronDispatcher* d_;
  py::dict ns_;
};

TEST_F(CpuFallbackIfTest, TrueCachesCpuMarker) {
  auto reg = Reg("to_cpu");
  auto entry = TA::GetOrLower(*d_, "k_true", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(entry->cpu_fallback);
  EXPECT_EQ(Count("calls"), 1u);
  EXPECT_EQ(Count("lowered"), 0u);
  auto cached = TA::CacheLookup(*d_, "k_true");
  ASSERT_NE(cached, nullptr);
  EXPECT_TRUE(cached->cpu_fallback);
}

TEST_F(CpuFallbackIfTest, CacheHitSkipsPredicate) {
  auto reg = Reg("to_cpu");
  auto first = TA::GetOrLower(*d_, "k_hit", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  auto second = TA::GetOrLower(*d_, "k_hit", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  EXPECT_EQ(first, second);
  EXPECT_EQ(Count("calls"), 1u);
}

TEST_F(CpuFallbackIfTest, CacheHitIsGilFree) {
  auto reg = Reg("to_cpu");
  auto first = TA::GetOrLower(*d_, "k_gil", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  ASSERT_TRUE(first && first->cpu_fallback);
  // This thread holds the GIL, so a hit that acquired it would never finish.
  py::gil_scoped_acquire gil;
  auto hit = std::async(std::launch::async, [&] {
    return TA::GetOrLower(*d_, "k_gil", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  });
  auto status = hit.wait_for(std::chrono::seconds(10));
  // Release the GIL so that a hit that waits for it finishes and the test fails instead of hanging.
  py::gil_scoped_release release;
  ASSERT_EQ(status, std::future_status::ready);
  EXPECT_EQ(hit.get(), first);
}

TEST_F(CpuFallbackIfTest, FalseLowers) {
  auto reg = Reg("to_cpu");
  auto entry = TA::GetOrLower(*d_, "k_false", reg, {c10::IValue(1), c10::IValue(3)}, Schema());
  EXPECT_EQ(entry, nullptr);  // the test lower_func returns None
  EXPECT_EQ(Count("calls"), 1u);
  EXPECT_EQ(Count("lowered"), 1u);
  EXPECT_EQ(TA::CacheLookup(*d_, "k_false"), nullptr);
}

TEST_F(CpuFallbackIfTest, RaisingPredicateLowers) {
  auto reg = Reg("raises");
  auto entry = TA::GetOrLower(*d_, "k_raise", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  EXPECT_EQ(entry, nullptr);
  EXPECT_EQ(Count("lowered"), 1u);
}

TEST_F(CpuFallbackIfTest, NoPredicateLowers) {
  OpRegistration reg{py::none(), ns_["lower"], {}, {}, false, true};
  auto entry = TA::GetOrLower(*d_, "k_none", reg, {c10::IValue(3), c10::IValue(1)}, Schema());
  EXPECT_EQ(entry, nullptr);
  EXPECT_EQ(Count("lowered"), 1u);
}

}  // namespace
}  // namespace dispatch
}  // namespace torch_neuronx
