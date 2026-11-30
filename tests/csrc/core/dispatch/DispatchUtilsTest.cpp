/**
 * Unit tests for DispatchUtils free functions.
 *
 * Covers: HasEmptyTensorInput, HasEmptyOutputTensor, HasComplexInput,
 * HasComplexNonOutputInput, IsSupportedDtype, DowncastArgs,
 * SnapshotOutTensors, HasExplicitDtypeKwarg, ExtractBaseOpName,
 * GetReductionConfig, GetIndexOpConfig, IsIndexOp, TensorToMeta,
 * IValueToMeta.
 *
 * No Python or hardware required — all tests use CPU tensors.
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

#include "torch_neuronx/csrc/core/dispatch/DispatchUtils.h"
#include "torch_neuronx/csrc/core/dispatch/Int64Policy.h"

namespace torch_neuronx {
namespace dispatch {
namespace {

// ═══════════════════════════════════════════════════════════════
//  Schema helpers — reuse well-known ATen schemas for testing
// ═══════════════════════════════════════════════════════════════

static c10::FunctionSchema AddSchema() {
  return c10::Dispatcher::singleton().findSchemaOrThrow("aten::add", "Tensor").schema();
}

// aten::sum.dim_IntList has a dtype kwarg
static c10::FunctionSchema SumSchema() {
  return c10::Dispatcher::singleton().findSchemaOrThrow("aten::sum", "dim_IntList").schema();
}

// aten::copy_ has a write alias (Tensor(a!) self)
static c10::FunctionSchema CopySchema() {
  return c10::Dispatcher::singleton().findSchemaOrThrow("aten::copy_", "").schema();
}

// aten::complex.out(Tensor real, Tensor imag, *, Tensor(a!) out) -> Tensor(a!)
// Non-write inputs + write-aliased out = good schema for out-param tests.
static c10::FunctionSchema ComplexOutSchema() {
  return c10::Dispatcher::singleton().findSchemaOrThrow("aten::complex", "out").schema();
}

// aten::embedding(Tensor weight, Tensor indices, ...) -- per-op cpu_bounce target (#2095).
static c10::FunctionSchema EmbeddingSchema() {
  return c10::Dispatcher::singleton().findSchemaOrThrow("aten::embedding", "").schema();
}

// ═══════════════════════════════════════════════════════════════
//  HasEmptyTensorInput
// ═══════════════════════════════════════════════════════════════

TEST(HasEmptyTensorInputTest, NoEmpty) {
  std::vector<c10::IValue> args = {torch::zeros({2, 3}), torch::ones({4})};
  EXPECT_FALSE(HasEmptyTensorInput(args));
}

TEST(HasEmptyTensorInputTest, HasEmpty) {
  std::vector<c10::IValue> args = {torch::zeros({0, 3}), torch::ones({4})};
  EXPECT_TRUE(HasEmptyTensorInput(args));
}

TEST(HasEmptyTensorInputTest, ZeroDimNotEmpty) {
  std::vector<c10::IValue> args = {torch::tensor(5.0)};
  EXPECT_FALSE(HasEmptyTensorInput(args));
}

TEST(HasEmptyTensorInputTest, NoTensors) {
  std::vector<c10::IValue> args = {c10::IValue(42)};
  EXPECT_FALSE(HasEmptyTensorInput(args));
}

TEST(HasEmptyTensorInputTest, EmptyInTensorList) {
  c10::List<at::Tensor> tl({torch::zeros({2}), torch::zeros({0, 3})});
  std::vector<c10::IValue> args = {c10::IValue(tl)};
  EXPECT_TRUE(HasEmptyTensorInput(args));
}

TEST(HasEmptyTensorInputTest, EmptyArgs) { EXPECT_FALSE(HasEmptyTensorInput({})); }

// ═══════════════════════════════════════════════════════════════
//  HasEmptyOutputTensor
// ═══════════════════════════════════════════════════════════════

TEST(HasEmptyOutputTensorTest, CopyWithNonEmptySelf) {
  auto self = torch::zeros({2, 3});
  auto src = torch::ones({2, 3});
  std::vector<c10::IValue> args = {self, src, false};
  EXPECT_FALSE(HasEmptyOutputTensor(args, CopySchema()));
}

TEST(HasEmptyOutputTensorTest, CopyWithEmptySelf) {
  auto self = torch::zeros({0, 3});
  auto src = torch::ones({2, 3});
  std::vector<c10::IValue> args = {self, src, false};
  EXPECT_TRUE(HasEmptyOutputTensor(args, CopySchema()));
}

TEST(HasEmptyOutputTensorTest, NonInplaceSchemaIgnoresArgs) {
  // aten::add has no write alias — even if a tensor is empty, it's not an "output"
  std::vector<c10::IValue> args = {torch::zeros({0, 3}), torch::ones({2}), 1};
  EXPECT_FALSE(HasEmptyOutputTensor(args, AddSchema()));
}

// ShouldHandleEmpty was removed — its logic is now consolidated into
// NeuronDispatcher::TryHandleEmptyTensors, tested via Python integration tests.

// ═══════════════════════════════════════════════════════════════
//  HasComplexNonOutputInput — skips out= params via schema
// ═══════════════════════════════════════════════════════════════

TEST(HasComplexNonOutputInputTest, NoComplexAnywhere) {
  std::vector<c10::IValue> args = {torch::ones({2, 3}), torch::zeros({2, 3}), torch::zeros({2, 3})};
  EXPECT_FALSE(HasComplexNonOutputInput(args, ComplexOutSchema()));
}

TEST(HasComplexNonOutputInputTest, ComplexOutputOnly) {
  // aten::complex.out: args are (real, imag, out=). Only `out` is complex.
  auto real = torch::ones({2, 3});
  auto imag = torch::zeros({2, 3});
  auto out = torch::zeros({2, 3}, torch::kComplexFloat);
  std::vector<c10::IValue> args = {real, imag, out};
  // HasComplexInput sees all tensors and flags the complex out.
  EXPECT_TRUE(HasComplexInput(args));
  // HasComplexNonOutputInput skips the write-aliased out param.
  EXPECT_FALSE(HasComplexNonOutputInput(args, ComplexOutSchema()));
}

TEST(HasComplexNonOutputInputTest, ComplexInput) {
  // Complex in the real input position — should be caught.
  auto real = torch::ones({2, 3}, torch::kComplexFloat);
  auto imag = torch::zeros({2, 3});
  auto out = torch::zeros({2, 3}, torch::kComplexFloat);
  std::vector<c10::IValue> args = {real, imag, out};
  EXPECT_TRUE(HasComplexNonOutputInput(args, ComplexOutSchema()));
}

TEST(HasComplexNonOutputInputTest, NoOutParamFallsBackToHasComplex) {
  // aten::add has no out= param in this schema variant — every tensor
  // is an input. Complex anywhere should be caught.
  auto a = torch::ones({2, 3}, torch::kComplexFloat);
  auto b = torch::zeros({2, 3});
  std::vector<c10::IValue> args = {a, b, 1};
  EXPECT_TRUE(HasComplexNonOutputInput(args, AddSchema()));
}

TEST(HasComplexNonOutputInputTest, EmptyArgs) {
  EXPECT_FALSE(HasComplexNonOutputInput({}, AddSchema()));
}

// ═══════════════════════════════════════════════════════════════
//  RaiseComplexFallbackDisabled — unconditional noreturn helper
// ═══════════════════════════════════════════════════════════════

TEST(RaiseComplexFallbackDisabledTest, ThrowsWithExpectedMessage) {
  try {
    RaiseComplexFallbackDisabled("aten::some_op");
    FAIL() << "Expected RaiseComplexFallbackDisabled to throw";
  } catch (const c10::Error& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("CPU fallback disabled"), std::string::npos);
    EXPECT_NE(msg.find("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1"), std::string::npos);
    EXPECT_NE(msg.find("complex-dtype input"), std::string::npos);
    EXPECT_NE(msg.find("aten::some_op"), std::string::npos);
  }
}

// ═══════════════════════════════════════════════════════════════
//  IsSupportedDtype
// ═══════════════════════════════════════════════════════════════

TEST(IsSupportedDtypeTest, Supported) {
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Float));
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Half));
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::BFloat16));
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Int));
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Bool));
}

TEST(IsSupportedDtypeTest, Unsupported) { EXPECT_FALSE(IsSupportedDtype(c10::ScalarType::Double)); }

TEST(IsSupportedDtypeTest, LongDependsOnInt64Mode) {
  // Long is "supported" (kept, not downcast in DowncastArgs) when it is handled
  // on-device: S64 to the compiler (native / native_strict) OR the packed view
  // (packed keeps logical int64 and binds its int32[..., 2] physical view at the
  // graph boundary). cpu_bounce is a CPU-roundtrip cast, so Long is unsupported.
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);

  SetInt64ModeForTesting(Int64Mode::kNative);
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Long));

  SetInt64ModeForTesting(Int64Mode::kNativeStrict);
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Long));

  SetInt64ModeForTesting(Int64Mode::kPacked);
  EXPECT_TRUE(IsSupportedDtype(c10::ScalarType::Long));

  SetInt64ModeForTesting(Int64Mode::kCpuBounce);
  EXPECT_FALSE(IsSupportedDtype(c10::ScalarType::Long));

  SetInt64ModeForTesting(Int64Mode::kNative);  // restore default
}

// ═══════════════════════════════════════════════════════════════
//  DowncastArgs — tests with CPU tensors (NeuronSafeCast on CPU
//  uses direct .to(), no device round-trip needed)
// ═══════════════════════════════════════════════════════════════

TEST(DowncastArgsTest, Float64ToFloat32) {
  auto t = torch::ones({2, 3}, torch::kFloat64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kFloat64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Float);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Float);
}

TEST(DowncastArgsTest, Int64KeptUnderPackedMode) {
  // In packed mode, int64 operands are kept Long (packed on-device via the
  // graph-boundary physical view), not downcast to int32. (Default is now
  // native, so packed must be selected explicitly.)
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kPacked);
  auto t = torch::ones({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kInt64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Long);
  SetInt64ModeForTesting(Int64Mode::kNative);
}

TEST(DowncastArgsTest, Int64ToInt32_CpuBounce) {
  // In cpu_bounce mode, int64 is downcast to int32 at the DowncastArgs layer
  // (via a CPU roundtrip in NeuronSafeCast on device).
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kCpuBounce);

  auto t = torch::ones({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kInt64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Int);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Int);
  SetInt64ModeForTesting(Int64Mode::kNative);
}

TEST(DowncastArgsTest, EmbeddingInt64_PerOpCpuBounce) {
  // aten::embedding is in kCpuBounceInt64Ops, so its int64 indices are routed
  // through a CPU int32 roundtrip even in native mode. This avoids the native-S64
  // gather that reads out of bounds cross-stream under HostCC (NRT 1006) and the
  // packed int32[..., 2] view that races to an intermittent NaN. The float weight
  // is untouched. Contrast Int64KeptInNativeMode_EvenForNonNativeOp (add keeps Long).
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kNative);

  auto weight = torch::ones({16, 4}, torch::kFloat32);
  auto indices = torch::zeros({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {weight, indices};
  DowncastArgs(args, EmbeddingSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Float);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Int);
}

TEST(DowncastArgsTest, Int64Preserved_NativeMode) {
  // In native mode, int64 to a NATIVE-listed op reaches the compiler unchanged
  // (S64 passthrough). DowncastArgs is op-aware, so add must be registered.
  std::unordered_set<std::string> native = {"aten::add"};
  std::unordered_set<std::string> empty;
  InitInt64Policy(native, empty);
  SetInt64ModeForTesting(Int64Mode::kNative);

  auto t = torch::ones({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kInt64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Long);
}

TEST(DowncastArgsTest, Int64KeptInNativeMode_EvenForNonNativeOp) {
  // DowncastArgs is op-unaware: in native mode int64 is kept (IsSupportedDtype
  // (Long) is true) whether or not the op is NATIVE. The per-op choice of S64
  // vs the packed int32[..., 2] view is made downstream in FlattenAndFilterInputs
  // (UsePackedInt64ViewForOp), not here.
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);  // add not registered → non-native
  SetInt64ModeForTesting(Int64Mode::kNative);

  auto t = torch::ones({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kInt64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Long);
}

TEST(DowncastArgsTest, Int64Preserved_NativeStrictMode) {
  // In native_strict mode, int64 also reaches the compiler unchanged for
  // ops that are NATIVE; for non-native ops the dispatcher's CPU-fallback
  // gate fires before DowncastArgs, so this layer never has to differ from
  // native mode. DowncastArgs is op-aware, so add must be registered.
  std::unordered_set<std::string> native = {"aten::add"};
  std::unordered_set<std::string> empty;
  InitInt64Policy(native, empty);
  SetInt64ModeForTesting(Int64Mode::kNativeStrict);

  auto t = torch::ones({2, 3}, torch::kInt64);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kInt64), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Long);
}

TEST(DowncastArgsTest, Float64DowncastIndependentOfInt64Mode) {
  // Float64 → Float32 must happen regardless of int64 mode (ensures the
  // refactor didn't accidentally couple Float64 handling to int64 state).
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  for (auto m :
       {Int64Mode::kNative, Int64Mode::kNativeStrict, Int64Mode::kPacked, Int64Mode::kCpuBounce}) {
    SetInt64ModeForTesting(m);
    auto t = torch::ones({2, 3}, torch::kFloat64);
    std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kFloat64), 1};
    DowncastArgs(args, AddSchema());
    EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Float)
        << "Float64 should always downcast; mode=" << static_cast<int>(m);
    EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Float)
        << "Float64 should always downcast; mode=" << static_cast<int>(m);
  }
  SetInt64ModeForTesting(Int64Mode::kNative);
}

TEST(DowncastArgsTest, Int64TensorListDowncast_CpuBounce) {
  // _foreach_add(Tensor[] self, Tensor[] other, ...) — the TensorList path
  // must also honor the mode for int64.
  auto schema =
      c10::Dispatcher::singleton().findSchemaOrThrow("aten::_foreach_add", "List").schema();

  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kCpuBounce);

  c10::List<at::Tensor> self_list(
      {torch::ones({2}, torch::kInt64), torch::ones({2}, torch::kInt64)});
  c10::List<at::Tensor> other_list(
      {torch::ones({2}, torch::kInt64), torch::ones({2}, torch::kInt64)});
  std::vector<c10::IValue> args = {c10::IValue(self_list), c10::IValue(other_list)};
  DowncastArgs(args, schema);

  auto self_after = args[0].toTensorList();
  for (size_t j = 0; j < self_after.size(); ++j) {
    EXPECT_EQ(self_after.get(j).scalar_type(), c10::ScalarType::Int);
  }
  auto other_after = args[1].toTensorList();
  for (size_t j = 0; j < other_after.size(); ++j) {
    EXPECT_EQ(other_after.get(j).scalar_type(), c10::ScalarType::Int);
  }
}

TEST(CloneIValueListContainersTest, DowncastDoesNotMutateSnapshot) {
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kCpuBounce);

  auto schema =
      c10::Dispatcher::singleton().findSchemaOrThrow("aten::_foreach_add", "List").schema();
  c10::List<at::Tensor> tensors({torch::ones({2}, torch::kInt64)});
  std::vector<c10::IValue> args = {c10::IValue(tensors), c10::IValue(tensors.copy())};
  auto snapshot = CloneIValueListContainers(args);

  DowncastArgs(args, schema);

  EXPECT_EQ(args[0].toTensorList().get(0).scalar_type(), c10::ScalarType::Int);
  EXPECT_EQ(snapshot[0].toTensorList().get(0).scalar_type(), c10::ScalarType::Long);
  SetInt64ModeForTesting(Int64Mode::kNative);
}

TEST(DowncastArgsTest, Int64TensorListPreserved_Native) {
  auto schema =
      c10::Dispatcher::singleton().findSchemaOrThrow("aten::_foreach_add", "List").schema();

  std::unordered_set<std::string> native = {"aten::_foreach_add"};
  std::unordered_set<std::string> empty;
  InitInt64Policy(native, empty);
  SetInt64ModeForTesting(Int64Mode::kNative);

  c10::List<at::Tensor> self_list({torch::ones({2}, torch::kInt64)});
  c10::List<at::Tensor> other_list({torch::ones({2}, torch::kInt64)});
  std::vector<c10::IValue> args = {c10::IValue(self_list), c10::IValue(other_list)};
  DowncastArgs(args, schema);

  EXPECT_EQ(args[0].toTensorList().get(0).scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(args[1].toTensorList().get(0).scalar_type(), c10::ScalarType::Long);
}

TEST(DowncastArgsTest, Int64DtypeKwarg_CpuBounce) {
  // aten::sum.dim_IntList has a `ScalarType? dtype` kwarg. In cpu_bounce
  // mode, an int64 dtype request should be rewritten to int32 alongside the
  // tensor inputs.
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);
  SetInt64ModeForTesting(Int64Mode::kCpuBounce);

  auto t = torch::ones({2, 3}, torch::kFloat32);
  // sum.dim_IntList: (Tensor self, int[1] dim, bool keepdim=False, *, ScalarType? dtype=None)
  std::vector<c10::IValue> args = {
      t,
      c10::IValue(std::vector<int64_t>{0}),
      false,
      c10::IValue(static_cast<int64_t>(c10::ScalarType::Long)),
  };
  DowncastArgs(args, SumSchema());
  EXPECT_EQ(static_cast<c10::ScalarType>(args[3].toInt()), c10::ScalarType::Int);
}

TEST(DowncastArgsTest, Int64DtypeKwargPreserved_Native) {
  std::unordered_set<std::string> native = {"aten::sum"};
  std::unordered_set<std::string> empty;
  InitInt64Policy(native, empty);
  SetInt64ModeForTesting(Int64Mode::kNative);

  auto t = torch::ones({2, 3}, torch::kFloat32);
  std::vector<c10::IValue> args = {
      t,
      c10::IValue(std::vector<int64_t>{0}),
      false,
      c10::IValue(static_cast<int64_t>(c10::ScalarType::Long)),
  };
  DowncastArgs(args, SumSchema());
  EXPECT_EQ(static_cast<c10::ScalarType>(args[3].toInt()), c10::ScalarType::Long);
}

TEST(DowncastArgsTest, WriteAliasedInt64_CpuBounceDowncasts_PackedKeeps) {
  // copy_(Tensor(a!) self, Tensor src, bool non_blocking) — `self` is
  // write-aliased. DowncastArgs keys only off IsSupportedDtype:
  //   - cpu_bounce: int64 is unsupported → demoted to int32 here (the alias
  //     contract is preserved via the original_out_tensors snapshot +
  //     UpcastExecutionOutputs/CopyBackToOriginal path).
  //   - packed: int64 is "supported" (kept logical; its int32[..., 2] physical
  //     view is bound at the graph boundary), so it is NOT downcast here.
  std::unordered_set<std::string> empty;
  InitInt64Policy(empty, empty);

  SetInt64ModeForTesting(Int64Mode::kCpuBounce);
  {
    auto self = torch::ones({2, 3}, torch::kInt64);
    auto src = torch::ones({2, 3}, torch::kInt32);
    std::vector<c10::IValue> args = {self, src, false};
    DowncastArgs(args, CopySchema());
    EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Int)
        << "cpu_bounce: write-aliased int64 is demoted to int32";
  }

  SetInt64ModeForTesting(Int64Mode::kPacked);
  {
    auto self = torch::ones({2, 3}, torch::kInt64);
    auto src = torch::ones({2, 3}, torch::kInt32);
    std::vector<c10::IValue> args = {self, src, false};
    DowncastArgs(args, CopySchema());
    EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Long)
        << "packed: int64 is kept (physical view bound at the boundary)";
  }
  SetInt64ModeForTesting(Int64Mode::kNative);
}

TEST(DowncastArgsTest, SupportedDtypeUnchanged) {
  auto t = torch::ones({2, 3}, torch::kFloat32);
  std::vector<c10::IValue> args = {t, torch::ones({2, 3}, torch::kFloat32), 1};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Float);
}

TEST(DowncastArgsTest, UndefinedTensorSkipped) {
  std::vector<c10::IValue> args = {c10::IValue(torch::Tensor()), torch::zeros({2}), 1};
  EXPECT_NO_THROW(DowncastArgs(args, AddSchema()));
}

TEST(DowncastArgsTest, NonTensorArgsUnchanged) {
  std::vector<c10::IValue> args = {torch::zeros({2}), torch::zeros({2}), 42};
  DowncastArgs(args, AddSchema());
  EXPECT_EQ(args[2].toInt(), 42);
}

TEST(DowncastArgsTest, PreservesValues) {
  auto t = torch::tensor({1.5, 2.5, 3.5}, torch::kFloat64);
  std::vector<c10::IValue> args = {t, torch::zeros({3}, torch::kFloat64), 1};
  DowncastArgs(args, AddSchema());
  auto result = args[0].toTensor();
  EXPECT_EQ(result.scalar_type(), c10::ScalarType::Float);
  EXPECT_NEAR(result[0].item<float>(), 1.5f, 1e-6);
  EXPECT_NEAR(result[2].item<float>(), 3.5f, 1e-6);
}

TEST(DowncastArgsTest, Float8ToFloat32KeepsFractions) {
  for (auto dt : {c10::ScalarType::Float8_e4m3fn, c10::ScalarType::Float8_e5m2}) {
    auto t = torch::tensor({0.25, 0.5, 1.5, -2.5}, torch::kFloat32).to(dt);
    std::vector<c10::IValue> args = {t, torch::zeros({4}, dt), 1};
    DowncastArgs(args, AddSchema());
    auto result = args[0].toTensor();
    EXPECT_EQ(result.scalar_type(), c10::ScalarType::Float) << dt;
    EXPECT_NEAR(result[0].item<float>(), 0.25f, 1e-6) << dt;
    EXPECT_NEAR(result[1].item<float>(), 0.5f, 1e-6) << dt;
    EXPECT_NEAR(result[2].item<float>(), 1.5f, 1e-6) << dt;
    EXPECT_NEAR(result[3].item<float>(), -2.5f, 1e-6) << dt;
  }
}

TEST(DowncastTensorListTest, Float8ToFloat32KeepsFractions) {
  // A collective downcasts its tensors with this function. An int32 target gave 0 for 0.5.
  std::vector<at::Tensor> tensors = {
      torch::tensor({0.5, 1.5}, torch::kFloat32).to(c10::ScalarType::Float8_e4m3fn)};
  EXPECT_TRUE(DowncastTensorList(tensors));
  EXPECT_EQ(tensors[0].scalar_type(), c10::ScalarType::Float);
  EXPECT_NEAR(tensors[0][0].item<float>(), 0.5f, 1e-6);
  EXPECT_NEAR(tensors[0][1].item<float>(), 1.5f, 1e-6);
}

// ═══════════════════════════════════════════════════════════════
//  SnapshotOutTensors
// ═══════════════════════════════════════════════════════════════

TEST(SnapshotOutTensorsTest, InplaceOpCapturesSelf) {
  // copy_ schema: Tensor(a!) self, Tensor src, bool non_blocking → Tensor(a!)
  auto self = torch::zeros({2, 3});
  auto src = torch::ones({2, 3});
  std::vector<c10::IValue> args = {self, src, false};
  auto result = SnapshotOutTensors(CopySchema(), args);
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result[0].first, 0u);  // return index 0
  EXPECT_EQ(result[0].second.data_ptr(), self.data_ptr());
}

TEST(SnapshotOutTensorsTest, NonInplaceReturnsEmpty) {
  // add schema has no write aliases
  std::vector<c10::IValue> args = {torch::zeros({2}), torch::ones({2}), 1};
  auto result = SnapshotOutTensors(AddSchema(), args);
  EXPECT_TRUE(result.empty());
}

TEST(SnapshotOutTensorsTest, UndefinedTensorSkipped) {
  std::vector<c10::IValue> args = {c10::IValue(torch::Tensor()), torch::ones({2}), false};
  auto result = SnapshotOutTensors(CopySchema(), args);
  EXPECT_TRUE(result.empty());
}

// ═══════════════════════════════════════════════════════════════
//  HasExplicitDtypeKwarg
// ═══════════════════════════════════════════════════════════════

TEST(HasExplicitDtypeKwargTest, SumWithDtype) {
  auto schema = SumSchema();
  // sum.dim_IntList(Tensor self, int[1]? dim=None, bool keepdim=False, *, ScalarType? dtype=None)
  auto self = torch::zeros({2, 3});
  auto dim = c10::IValue(c10::List<int64_t>({1}));
  auto keepdim = c10::IValue(false);
  auto dtype = c10::IValue(static_cast<int64_t>(c10::ScalarType::Float));

  std::vector<c10::IValue> args = {self, dim, keepdim, dtype};
  EXPECT_TRUE(HasExplicitDtypeKwarg(schema, args));
}

TEST(HasExplicitDtypeKwargTest, SumWithoutDtype) {
  auto schema = SumSchema();
  auto self = torch::zeros({2, 3});
  auto dim = c10::IValue(c10::List<int64_t>({1}));
  auto keepdim = c10::IValue(false);
  auto dtype = c10::IValue();  // None

  std::vector<c10::IValue> args = {self, dim, keepdim, dtype};
  EXPECT_FALSE(HasExplicitDtypeKwarg(schema, args));
}

TEST(HasExplicitDtypeKwargTest, NoDtypeKwargInSchema) {
  // aten::add has no dtype kwarg
  std::vector<c10::IValue> args = {torch::zeros({2}), torch::zeros({2}), 1};
  EXPECT_FALSE(HasExplicitDtypeKwarg(AddSchema(), args));
}

// ═══════════════════════════════════════════════════════════════
//  HasComplexInput
// ═══════════════════════════════════════════════════════════════

TEST(HasComplexInputTest, NoComplex) {
  std::vector<c10::IValue> args = {torch::zeros({2, 3}), torch::ones({4})};
  EXPECT_FALSE(HasComplexInput(args));
}

TEST(HasComplexInputTest, HasComplex64) {
  std::vector<c10::IValue> args = {torch::zeros({2, 3}, torch::kComplexFloat)};
  EXPECT_TRUE(HasComplexInput(args));
}

TEST(HasComplexInputTest, HasComplex128) {
  std::vector<c10::IValue> args = {torch::zeros({2, 3}, torch::kComplexDouble)};
  EXPECT_TRUE(HasComplexInput(args));
}

TEST(HasComplexInputTest, MixedRealAndComplex) {
  std::vector<c10::IValue> args = {torch::zeros({2}, torch::kFloat32),
                                   torch::zeros({2}, torch::kComplexFloat)};
  EXPECT_TRUE(HasComplexInput(args));
}

TEST(HasComplexInputTest, EmptyArgs) { EXPECT_FALSE(HasComplexInput({})); }

TEST(HasComplexInputTest, NonTensorArgsOnly) {
  std::vector<c10::IValue> args = {c10::IValue(42), c10::IValue(3.14)};
  EXPECT_FALSE(HasComplexInput(args));
}

TEST(HasComplexInputTest, ComplexInTensorList) {
  c10::List<at::Tensor> tl({torch::zeros({2}), torch::zeros({3}, torch::kComplexFloat)});
  std::vector<c10::IValue> args = {c10::IValue(tl)};
  EXPECT_TRUE(HasComplexInput(args));
}

class ComplexDecompositionEnabledTest : public ::testing::Test {
 protected:
  static constexpr const char* kEnvName = "TORCH_NEURONX_COMPLEX_DECOMPOSE";

  void SetUp() override {
    const char* value = std::getenv(kEnvName);
    if (value != nullptr) {
      saved_value_ = value;
      was_set_ = true;
    }
    unsetenv(kEnvName);
  }

  void TearDown() override {
    if (was_set_) {
      setenv(kEnvName, saved_value_.c_str(), 1);
    } else {
      unsetenv(kEnvName);
    }
  }

 private:
  bool was_set_ = false;
  std::string saved_value_;
};

TEST_F(ComplexDecompositionEnabledTest, EnabledWhenUnset) {
  EXPECT_TRUE(ComplexDecompositionEnabled());
  EXPECT_TRUE(ShouldUseComplexDecomposition("reciprocal", true));
  EXPECT_FALSE(ShouldUseComplexDecomposition("reciprocal", false));
}

TEST_F(ComplexDecompositionEnabledTest, CanBeDisabled) {
  setenv(kEnvName, "0", 1);
  EXPECT_FALSE(ComplexDecompositionEnabled());
  EXPECT_FALSE(ShouldUseComplexDecomposition("reciprocal", true));
}

TEST_F(ComplexDecompositionEnabledTest, NativeComplexOpsRetainPriority) {
  setenv(kEnvName, "1", 1);
  EXPECT_FALSE(ShouldUseComplexDecomposition("abs", true));
}

// ═══════════════════════════════════════════════════════════════
//  ExtractBaseOpName
// ═══════════════════════════════════════════════════════════════

TEST(ExtractBaseOpNameTest, FullyQualified) {
  EXPECT_EQ(ExtractBaseOpName("aten::sum.dim_IntList"), "sum");
}

TEST(ExtractBaseOpNameTest, WithoutNamespace) { EXPECT_EQ(ExtractBaseOpName("add.Tensor"), "add"); }

TEST(ExtractBaseOpNameTest, PlainName) { EXPECT_EQ(ExtractBaseOpName("relu"), "relu"); }

TEST(ExtractBaseOpNameTest, InplaceOp) { EXPECT_EQ(ExtractBaseOpName("aten::copy_"), "copy_"); }

TEST(ExtractBaseOpNameTest, EmptyString) { EXPECT_EQ(ExtractBaseOpName(""), ""); }

TEST(ExtractBaseOpNameTest, CaseNormalization) {
  // ExtractBaseOpName lowercases
  EXPECT_EQ(ExtractBaseOpName("aten::SUM.dim_IntList"), "sum");
}

// ═══════════════════════════════════════════════════════════════
//  GetReductionConfig
// ═══════════════════════════════════════════════════════════════

TEST(GetReductionConfigTest, SumIsIdentityZero) {
  auto* cfg = GetReductionConfig("aten::sum.dim_IntList");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->fill_type, ReductionConfig::FillType::kIdentity);
  EXPECT_DOUBLE_EQ(cfg->identity_value, 0.0);
}

TEST(GetReductionConfigTest, ProdIsIdentityOne) {
  auto* cfg = GetReductionConfig("prod");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->fill_type, ReductionConfig::FillType::kIdentity);
  EXPECT_DOUBLE_EQ(cfg->identity_value, 1.0);
}

TEST(GetReductionConfigTest, MeanIsNaN) {
  auto* cfg = GetReductionConfig("aten::mean");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->fill_type, ReductionConfig::FillType::kNaN);
}

TEST(GetReductionConfigTest, MaxIsError) {
  auto* cfg = GetReductionConfig("aten::max");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->fill_type, ReductionConfig::FillType::kError);
}

TEST(GetReductionConfigTest, UnknownOpReturnsNull) {
  EXPECT_EQ(GetReductionConfig("aten::matmul"), nullptr);
}

TEST(GetReductionConfigTest, AllKnownReductions) {
  // Verify all documented reductions are present
  EXPECT_NE(GetReductionConfig("sum"), nullptr);
  EXPECT_NE(GetReductionConfig("prod"), nullptr);
  EXPECT_NE(GetReductionConfig("all"), nullptr);
  EXPECT_NE(GetReductionConfig("any"), nullptr);
  EXPECT_NE(GetReductionConfig("norm"), nullptr);
  EXPECT_NE(GetReductionConfig("mean"), nullptr);
  EXPECT_NE(GetReductionConfig("std"), nullptr);
  EXPECT_NE(GetReductionConfig("var"), nullptr);
  EXPECT_NE(GetReductionConfig("max"), nullptr);
  EXPECT_NE(GetReductionConfig("min"), nullptr);
  EXPECT_NE(GetReductionConfig("amax"), nullptr);
  EXPECT_NE(GetReductionConfig("amin"), nullptr);
  EXPECT_NE(GetReductionConfig("argmax"), nullptr);
  EXPECT_NE(GetReductionConfig("argmin"), nullptr);
}

// ═══════════════════════════════════════════════════════════════
//  GetIndexOpConfig
// ═══════════════════════════════════════════════════════════════

TEST(GetIndexOpConfigTest, ScatterConfig) {
  auto* cfg = GetIndexOpConfig("scatter");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->index_argnum, 2);
  EXPECT_EQ(cfg->input_argnum, 0);
  EXPECT_EQ(cfg->source_argnum, 3);
}

TEST(GetIndexOpConfigTest, ScatterAddConfig) {
  auto* cfg = GetIndexOpConfig("scatter_add");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->index_argnum, 2);
  EXPECT_EQ(cfg->input_argnum, 0);
  EXPECT_EQ(cfg->source_argnum, 3);
}

TEST(GetIndexOpConfigTest, IndexPutImplConfig) {
  auto* cfg = GetIndexOpConfig("aten::_index_put_impl_");
  ASSERT_NE(cfg, nullptr);
  EXPECT_EQ(cfg->index_argnum, 1);
  EXPECT_EQ(cfg->input_argnum, 0);
  EXPECT_EQ(cfg->source_argnum, 2);
}

// The overload is stripped before lookup, so `scatter.value_out` shares
// `scatter`'s config. Its source argument is a Scalar rather than a tensor,
// which is what keeps an empty `out=` from being read as an empty source.
TEST(GetIndexOpConfigTest, ScatterOverloadsShareTheBaseConfig) {
  for (const char* name : {"scatter.value_out", "scatter.src_out", "scatter.value_reduce_out"}) {
    auto* cfg = GetIndexOpConfig(name);
    ASSERT_NE(cfg, nullptr) << name;
    EXPECT_EQ(cfg->source_argnum, 3) << name;
  }
}

TEST(GetIndexOpConfigTest, UnknownOpReturnsNull) { EXPECT_EQ(GetIndexOpConfig("matmul"), nullptr); }

// ═══════════════════════════════════════════════════════════════
//  IsIndexOp
// ═══════════════════════════════════════════════════════════════

TEST(IsIndexOpTest, KnownIndexOps) {
  EXPECT_TRUE(IsIndexOp("aten::index_copy"));
  EXPECT_TRUE(IsIndexOp("index_copy_"));
  EXPECT_TRUE(IsIndexOp("aten::index_add"));
  EXPECT_TRUE(IsIndexOp("aten::index_select"));
  EXPECT_TRUE(IsIndexOp("aten::gather"));
  EXPECT_TRUE(IsIndexOp("aten::put"));
  EXPECT_TRUE(IsIndexOp("put_"));
}

TEST(IsIndexOpTest, NonIndexOps) {
  EXPECT_FALSE(IsIndexOp("aten::add"));
  EXPECT_FALSE(IsIndexOp("aten::sum"));
  EXPECT_FALSE(IsIndexOp("matmul"));
}

TEST(IsIndexOpTest, IndexOpConfigOpsAreNotIsIndexOp) {
  // scatter, scatter_add, _index_put_impl_ have their own handling
  EXPECT_FALSE(IsIndexOp("scatter"));
  EXPECT_FALSE(IsIndexOp("scatter_add"));
  EXPECT_FALSE(IsIndexOp("_index_put_impl_"));
}

// ═══════════════════════════════════════════════════════════════
//  TensorToMeta
// ═══════════════════════════════════════════════════════════════

TEST(TensorToMetaTest, PreservesShapeAndDtype) {
  auto t = torch::zeros({3, 4, 5}, torch::kFloat32);
  auto meta = TensorToMeta(t);
  EXPECT_EQ(meta.sizes(), t.sizes());
  EXPECT_EQ(meta.scalar_type(), c10::ScalarType::Float);
  EXPECT_TRUE(meta.device().is_meta());
}

TEST(TensorToMetaTest, PreservesStrides) {
  auto t = torch::zeros({3, 4}).t();  // transposed → non-contiguous
  auto meta = TensorToMeta(t);
  EXPECT_EQ(meta.strides(), t.strides());
}

TEST(TensorToMetaTest, UndefinedReturnsUndefined) {
  auto t = torch::Tensor();
  auto meta = TensorToMeta(t);
  EXPECT_FALSE(meta.defined());
}

TEST(TensorToMetaTest, ZeroDim) {
  auto t = torch::tensor(5.0);
  auto meta = TensorToMeta(t);
  EXPECT_EQ(meta.dim(), 0);
  EXPECT_TRUE(meta.device().is_meta());
}

TEST(TensorToMetaTest, DifferentDtypes) {
  EXPECT_EQ(TensorToMeta(torch::zeros({2}, torch::kInt64)).scalar_type(), c10::ScalarType::Long);
  EXPECT_EQ(TensorToMeta(torch::zeros({2}, torch::kBool)).scalar_type(), c10::ScalarType::Bool);
  EXPECT_EQ(TensorToMeta(torch::zeros({2}, torch::kHalf)).scalar_type(), c10::ScalarType::Half);
}

TEST(TensorToMetaTest, KeepsWrappedNumberOnCpu) {
  auto wrapped = torch::tensor(7, torch::kInt64);
  wrapped.unsafeGetTensorImpl()->set_wrapped_number(true);

  auto meta = TensorToMeta(wrapped);

  EXPECT_TRUE(meta.unsafeGetTensorImpl()->is_wrapped_number());
  EXPECT_EQ(meta.scalar_type(), c10::ScalarType::Long);
  EXPECT_TRUE(meta.device().is_cpu());
  EXPECT_TRUE(meta.is_same(wrapped));
}

TEST(TensorToMetaTest, ExplicitZeroDimRemainsUnwrapped) {
  auto explicit_tensor = torch::tensor(7, torch::kInt64);
  auto meta = TensorToMeta(explicit_tensor);
  EXPECT_FALSE(meta.unsafeGetTensorImpl()->is_wrapped_number());
}

// ═══════════════════════════════════════════════════════════════
//  IValueToMeta
// ═══════════════════════════════════════════════════════════════

TEST(IValueToMetaTest, TensorArg) {
  auto val = c10::IValue(torch::zeros({2, 3}));
  auto meta_val = IValueToMeta(val);
  ASSERT_TRUE(meta_val.isTensor());
  EXPECT_TRUE(meta_val.toTensor().device().is_meta());
  EXPECT_EQ(meta_val.toTensor().sizes(), (std::vector<int64_t>{2, 3}));
}

TEST(IValueToMetaTest, TensorListArg) {
  c10::List<at::Tensor> tl({torch::zeros({2}), torch::ones({3})});
  auto meta_val = IValueToMeta(c10::IValue(tl));
  ASSERT_TRUE(meta_val.isTensorList());
  auto meta_tl = meta_val.toTensorList();
  EXPECT_EQ(meta_tl.size(), 2u);
  at::Tensor t0 = meta_tl[0];
  EXPECT_TRUE(t0.device().is_meta());
}

TEST(IValueToMetaTest, NonTensorPassthrough) {
  auto int_val = c10::IValue(42);
  auto result = IValueToMeta(int_val);
  EXPECT_TRUE(result.isInt());
  EXPECT_EQ(result.toInt(), 42);
}

TEST(IValueToMetaTest, NonePassthrough) {
  auto none_val = c10::IValue();
  auto result = IValueToMeta(none_val);
  EXPECT_TRUE(result.isNone());
}

TEST(IValueToMetaTest, GenericListWithTensors) {
  c10::List<c10::IValue> gl(c10::AnyType::get());
  gl.push_back(c10::IValue(torch::zeros({2})));
  gl.push_back(c10::IValue(42));
  auto result = IValueToMeta(c10::IValue(gl));
  ASSERT_TRUE(result.isList());
  auto list = result.toListRef();
  EXPECT_TRUE(list[0].toTensor().device().is_meta());
  EXPECT_EQ(list[1].toInt(), 42);
}

// ═══════════════════════════════════════════════════════════════
//  Meta-derived wrapped integer normalization
// ═══════════════════════════════════════════════════════════════

static at::Tensor WrappedLong(int64_t value) {
  auto tensor = torch::tensor(value, torch::kInt64);
  tensor.unsafeGetTensorImpl()->set_wrapped_number(true);
  return tensor;
}

static c10::OperatorHandle FindOp(const char* name, const char* overload) {
  return c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, ExactFamiliesUseMetaDerivedDtype) {
  struct Case {
    const char* name;
    const char* overload;
    bool has_alpha;
    c10::ScalarType dtype;
  };
  const std::vector<Case> cases = {
      {"aten::add", "Tensor", true, c10::ScalarType::Char},
      {"aten::add", "Tensor", true, c10::ScalarType::Byte},
      {"aten::add", "Tensor", true, c10::ScalarType::Short},
      {"aten::add", "Tensor", true, c10::ScalarType::Int},
      {"aten::mul", "Tensor", false, c10::ScalarType::Byte},
      {"aten::mul", "Tensor", false, c10::ScalarType::Short},
      {"aten::sub", "Tensor", true, c10::ScalarType::Char},
      {"aten::sub", "Tensor", true, c10::ScalarType::Byte},
      {"aten::sub", "Tensor", true, c10::ScalarType::Short},
      {"aten::sub", "Tensor", true, c10::ScalarType::Int},
  };

  for (const auto& test_case : cases) {
    auto op = FindOp(test_case.name, test_case.overload);
    auto options = torch::TensorOptions().dtype(test_case.dtype);
    std::vector<c10::IValue> args = {torch::tensor(5, options), WrappedLong(2)};
    if (test_case.has_alpha) args.emplace_back(1);

    ASSERT_TRUE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema())) << test_case.name;
    ASSERT_TRUE(args[1].isTensor());
    EXPECT_EQ(args[1].toTensor().scalar_type(), test_case.dtype) << test_case.name;
    EXPECT_FALSE(args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number()) << test_case.name;
  }
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, PythonRegisteredMetaKernelsAreConservative) {
  // These Meta kernels are registered by torch/_meta_registrations.py.  A
  // standalone C++ test binary does not import those registrations, so this
  // helper must conservatively leave the operands unchanged.  The Python
  // hardware regression covers their positive routes after normal torch
  // initialization.
  for (const auto& [name, overload] : std::vector<std::pair<const char*, const char*>>{
           {"aten::floor_divide", ""},
           {"aten::rsub", "Tensor"},
       }) {
    auto op = FindOp(name, overload);
    std::vector<c10::IValue> args = {
        torch::tensor(5, torch::kUInt8),
        WrappedLong(2),
    };
    if (std::string(name) == "aten::rsub") args.emplace_back(1);

    EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema())) << name;
    EXPECT_TRUE(args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number()) << name;
  }
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, ExplicitTensorIsNotNormalized) {
  auto op = FindOp("aten::add", "Tensor");
  std::vector<c10::IValue> args = {
      torch::tensor(5, torch::kInt16),
      torch::tensor(2, torch::kInt64),
      1,
  };

  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Long);
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, WrappedFirstOperandIsNormalized) {
  auto op = FindOp("aten::add", "Tensor");
  std::vector<c10::IValue> args = {
      WrappedLong(2),
      torch::tensor(5, torch::kInt16),
      1,
  };

  ASSERT_TRUE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_EQ(args[0].toTensor().scalar_type(), c10::ScalarType::Short);
  EXPECT_FALSE(args[0].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, MultidimOperandIsNormalized) {
  auto op = FindOp("aten::sub", "Tensor");
  std::vector<c10::IValue> args = {
      torch::zeros({8, 2048}, torch::kInt32),
      WrappedLong(1),
      1,
  };

  ASSERT_TRUE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Int);
  EXPECT_EQ(args[1].toTensor().dim(), 0);
  EXPECT_FALSE(args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, SameDtypeOperandIsLeftUnchanged) {
  auto op = FindOp("aten::sub", "Tensor");
  std::vector<c10::IValue> args = {
      torch::zeros({8, 2048}, torch::kInt64),
      WrappedLong(1),
      1,
  };

  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_TRUE(args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, VerdictIsMemoizedByKey) {
  // A rejected verdict stored under a key is reused for later calls with the
  // same key without consulting Meta again, so a normalizable call that
  // (artificially) shares the key is left unchanged.
  const std::string key = "VerdictIsMemoizedByKey";
  auto div = FindOp("aten::div", "Tensor");
  std::vector<c10::IValue> div_args = {torch::zeros({4}, torch::kInt32), WrappedLong(2)};
  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(div, div_args, div.schema(), key));

  auto sub = FindOp("aten::sub", "Tensor");
  std::vector<c10::IValue> sub_args = {torch::zeros({4}, torch::kInt32), WrappedLong(1), 1};
  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(sub, sub_args, sub.schema(), key));
  EXPECT_TRUE(sub_args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());

  // A positive verdict is reused as well and still casts the scalar.
  const std::string sub_key = "VerdictIsMemoizedByKey:sub";
  for (int i = 0; i < 2; ++i) {
    std::vector<c10::IValue> args = {torch::zeros({4}, torch::kInt32), WrappedLong(1), 1};
    ASSERT_TRUE(NormalizeWrappedIntegerScalarViaMeta(sub, args, sub.schema(), sub_key)) << i;
    EXPECT_EQ(args[1].toTensor().scalar_type(), c10::ScalarType::Int) << i;
  }
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, NonPromotingTensorRoleIsRejected) {
  auto op = FindOp("aten::gather", "");
  std::vector<c10::IValue> args = {
      torch::tensor(5, torch::kInt16),
      0,
      WrappedLong(0),
      false,
  };

  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_TRUE(args[2].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, OutputPolicyMustProveOperandDtype) {
  auto div = FindOp("aten::div", "Tensor");
  std::vector<c10::IValue> div_args = {
      torch::tensor(5, torch::kInt16),
      WrappedLong(2),
  };
  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(div, div_args, div.schema()));
  EXPECT_TRUE(div_args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());

  auto eq = FindOp("aten::eq", "Tensor");
  std::vector<c10::IValue> eq_args = {
      torch::tensor(5, torch::kInt16),
      WrappedLong(2),
  };
  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(eq, eq_args, eq.schema()));
  EXPECT_TRUE(eq_args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
}

TEST(NormalizeWrappedIntegerScalarViaMetaTest, WritableOutRouteIsUnchanged) {
  auto op = FindOp("aten::add", "out");
  auto wrapped = WrappedLong(2);
  std::vector<c10::IValue> args = {
      torch::tensor(5, torch::kInt16),
      wrapped,
      1,
      torch::empty({}, torch::kInt32),
  };

  EXPECT_FALSE(NormalizeWrappedIntegerScalarViaMeta(op, args, op.schema()));
  EXPECT_TRUE(args[1].toTensor().unsafeGetTensorImpl()->is_wrapped_number());
  EXPECT_EQ(args[3].toTensor().scalar_type(), c10::ScalarType::Int);
}

// ═══════════════════════════════════════════════════════════════
//  RawNrtCopyOverlaps — byte-range overlap test for shared storage
// ═══════════════════════════════════════════════════════════════

TEST(RawNrtCopyOverlapsTest, DifferentStorageNeverOverlaps) {
  auto a = torch::zeros({100}, torch::kFloat32);
  auto b = torch::zeros({100}, torch::kFloat32);
  EXPECT_FALSE(RawNrtCopyOverlaps(a, b));
}

TEST(RawNrtCopyOverlapsTest, IdenticalView) {
  auto base = torch::zeros({100}, torch::kFloat32);
  EXPECT_TRUE(RawNrtCopyOverlaps(base, base));
}

TEST(RawNrtCopyOverlapsTest, AdjacentViewsDoNotOverlap) {
  auto base = torch::zeros({100}, torch::kFloat32);
  auto a = base.slice(0, 0, 50);    // [0, 50)
  auto b = base.slice(0, 50, 100);  // [50, 100)
  EXPECT_FALSE(RawNrtCopyOverlaps(a, b));
  EXPECT_FALSE(RawNrtCopyOverlaps(b, a));
}

TEST(RawNrtCopyOverlapsTest, PartialOverlap) {
  auto base = torch::zeros({100}, torch::kFloat32);
  auto a = base.slice(0, 10, 50);  // [10, 50)
  auto b = base.slice(0, 30, 80);  // [30, 80)
  EXPECT_TRUE(RawNrtCopyOverlaps(a, b));
  EXPECT_TRUE(RawNrtCopyOverlaps(b, a));
}

TEST(RawNrtCopyOverlapsTest, ContainedView) {
  auto base = torch::zeros({100}, torch::kFloat32);
  auto outer = base.slice(0, 10, 80);  // [10, 80)
  auto inner = base.slice(0, 30, 50);  // [30, 50)
  EXPECT_TRUE(RawNrtCopyOverlaps(outer, inner));
  EXPECT_TRUE(RawNrtCopyOverlaps(inner, outer));
}

TEST(RawNrtCopyOverlapsTest, ExactBoundaryDoesNotOverlap) {
  // Half-open intervals: [0, 50) and [50, 100) touch but do not overlap.
  auto base = torch::zeros({100}, torch::kFloat32);
  auto a = base.slice(0, 0, 50);
  auto b = base.slice(0, 50, 100);
  EXPECT_FALSE(RawNrtCopyOverlaps(a, b));
}

TEST(RawNrtCopyOverlapsTest, DifferentDtypesSameStorage) {
  // Bool view of fp32 storage via storage-sharing.
  auto fp32 = torch::zeros({10}, torch::kFloat32);  // 40 bytes
  auto i8_view = torch::empty({40}, torch::kInt8);
  i8_view.set_(fp32.storage(), 0, {40}, {1});
  // fp32[0:5] occupies bytes [0, 20); i8_view[10:30] occupies bytes [10, 30) —
  // overlap on [10, 20).
  auto fp32_slice = fp32.slice(0, 0, 5);
  auto i8_slice = i8_view.slice(0, 10, 30);
  EXPECT_TRUE(RawNrtCopyOverlaps(fp32_slice, i8_slice));
}

TEST(RawNrtCopyOverlapsTest, EmptyTensorsDoNotOverlap) {
  auto base = torch::zeros({100}, torch::kFloat32);
  auto empty = base.slice(0, 50, 50);  // numel == 0
  auto nonempty = base.slice(0, 0, 100);
  EXPECT_FALSE(RawNrtCopyOverlaps(empty, nonempty));
  EXPECT_FALSE(RawNrtCopyOverlaps(nonempty, empty));
}

TEST(RawNrtCopyOverlapsTest, NonZeroStorageOffsets) {
  auto base = torch::zeros({200}, torch::kFloat32);
  auto a = base.slice(0, 50, 100);  // storage_offset=50
  auto b = base.slice(0, 75, 125);  // storage_offset=75; overlap [75, 100)
  EXPECT_TRUE(RawNrtCopyOverlaps(a, b));

  auto c = base.slice(0, 100, 150);  // storage_offset=100; no overlap with a
  EXPECT_FALSE(RawNrtCopyOverlaps(a, c));
}

// ═══════════════════════════════════════════════════════════════
//  CoalesceAdjacentViews — does a TensorList tile one storage?
// ═══════════════════════════════════════════════════════════════

namespace {
c10::List<at::Tensor> MakeList(std::vector<at::Tensor> ts) {
  c10::List<at::Tensor> l;
  for (auto& t : ts) l.push_back(t);
  return l;
}
}  // namespace

TEST(CoalesceAdjacentViewsTest, AdjacentSlicesTileAndSpanTheUnion) {
  auto base = torch::zeros({4096}, torch::kFloat32);
  auto out =
      CoalesceAdjacentViews(MakeList({base.slice(0, 0, 1024), base.slice(0, 1024, 2048),
                                      base.slice(0, 2048, 3072), base.slice(0, 3072, 4096)}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.numel(), 4096);
  EXPECT_EQ(out.storage_offset(), 0);
  EXPECT_EQ(out.storage().data(), base.storage().data());
}

TEST(CoalesceAdjacentViewsTest, UnevenSplitsStillTile) {
  auto base = torch::zeros({1236}, torch::kFloat32);
  auto out = CoalesceAdjacentViews(MakeList({base.slice(0, 0, 300), base.slice(0, 300, 400),
                                             base.slice(0, 400, 1212), base.slice(0, 1212, 1236)}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.numel(), 1236);
}

TEST(CoalesceAdjacentViewsTest, SpanStartsAtTheFirstEntrysOffset) {
  auto base = torch::zeros({200}, torch::kFloat32);
  auto out = CoalesceAdjacentViews(MakeList({base.slice(0, 50, 100), base.slice(0, 100, 150)}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.storage_offset(), 50);
  EXPECT_EQ(out.numel(), 100);  // union is [50, 150), never past the inputs
}

TEST(CoalesceAdjacentViewsTest, DeclinesOnOffsetGap) {
  auto base = torch::zeros({4096}, torch::kFloat32);
  // second slice starts at 2048, not where the first ended (1024)
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({base.slice(0, 0, 1024), base.slice(0, 2048, 3072)}))
                   .defined());
}

TEST(CoalesceAdjacentViewsTest, DeclinesOnOutOfOrderOffsets) {
  auto base = torch::zeros({2048}, torch::kFloat32);
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({base.slice(0, 1024, 2048), base.slice(0, 0, 1024)}))
                   .defined());
}

TEST(CoalesceAdjacentViewsTest, DeclinesOnSeparateStorages) {
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({torch::zeros({16}, torch::kFloat32),
                                               torch::zeros({16}, torch::kFloat32)}))
                   .defined());
}

TEST(CoalesceAdjacentViewsTest, DeclinesOnNonOneDim) {
  auto base = torch::zeros({64, 64}, torch::kFloat32);
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({base, base})).defined());
}

TEST(CoalesceAdjacentViewsTest, DeclinesOnNonContiguous) {
  auto base = torch::zeros({2048}, torch::kFloat32);
  auto strided = base.slice(0, 0, 1024, /*step=*/2);
  EXPECT_FALSE(strided.is_contiguous());
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({strided})).defined());
}

// Dtype, not element size: bf16 and fp16 are both two bytes, so an element-size
// comparison would accept this and type the span as the first entry, casting every
// element to bf16 where the pairwise copies cast each to its own dtype.
TEST(CoalesceAdjacentViewsTest, DeclinesOnMixedDtypeOfEqualElementSize) {
  auto base = torch::zeros({2048}, torch::kBFloat16);
  auto a = base.slice(0, 0, 1024);
  auto b = base.slice(0, 1024, 2048).view(torch::kFloat16);
  EXPECT_EQ(a.element_size(), b.element_size());
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({a, b})).defined());
}

// Both flags live outside memory, so a span built from entry 0 would copy entry 1's
// bytes untransformed. conj() stands in for the shared
// `if (t.is_neg() || t.is_conj())` branch here because it is plain ATen in C++;
// the neg half is covered from Python, where _neg_view() is directly available
// (tests/python_ops/test_foreach_copy.py).
TEST(CoalesceAdjacentViewsTest, DeclinesOnConjOnAnyEntry) {
  auto base = torch::zeros({2048}, torch::kComplexFloat);
  auto a = base.slice(0, 0, 1024);
  auto b = base.slice(0, 1024, 2048).conj();
  ASSERT_TRUE(b.is_conj());
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({a, b})).defined());
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({b, a})).defined());
}

TEST(CoalesceAdjacentViewsTest, ZeroNumelEntriesDoNotBreakAdjacency) {
  auto base = torch::zeros({2048}, torch::kFloat32);
  auto empty = torch::empty({0}, torch::kFloat32);
  auto out =
      CoalesceAdjacentViews(MakeList({base.slice(0, 0, 1024), empty, base.slice(0, 1024, 2048)}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.numel(), 2048);  // the empty contributes nothing to the span
}

TEST(CoalesceAdjacentViewsTest, LeadingZeroNumelSeedsFromFirstNonEmpty) {
  auto base = torch::zeros({200}, torch::kFloat32);
  auto out =
      CoalesceAdjacentViews(MakeList({torch::empty({0}, torch::kFloat32), base.slice(0, 50, 150)}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.storage_offset(), 50);
  EXPECT_EQ(out.numel(), 100);
}

TEST(CoalesceAdjacentViewsTest, ZeroNumelDoesNotBridgeAGap) {
  auto base = torch::zeros({4096}, torch::kFloat32);
  EXPECT_FALSE(
      CoalesceAdjacentViews(MakeList({base.slice(0, 0, 1024), torch::empty({0}, torch::kFloat32),
                                      base.slice(0, 2048, 3072)}))
          .defined());
}

TEST(CoalesceAdjacentViewsTest, AllEmptyDeclines) {
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({torch::empty({0}, torch::kFloat32),
                                               torch::empty({0}, torch::kFloat32)}))
                   .defined());
}

TEST(CoalesceAdjacentViewsTest, EmptyListDeclines) {
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({})).defined());
}

TEST(CoalesceAdjacentViewsTest, SingleEntryTilesItself) {
  auto base = torch::zeros({512}, torch::kFloat32);
  auto out = CoalesceAdjacentViews(MakeList({base}));
  ASSERT_TRUE(out.defined());
  EXPECT_EQ(out.numel(), 512);
}

TEST(CoalesceAdjacentViewsTest, UndefinedEntryDeclines) {
  auto base = torch::zeros({512}, torch::kFloat32);
  EXPECT_FALSE(CoalesceAdjacentViews(MakeList({base, at::Tensor()})).defined());
}

// ---------------------------------------------------------------
//  CoalesceSmallRowView
// ---------------------------------------------------------------

static void ExpectSameElements(const at::Tensor& t, const std::vector<int64_t>& sizes,
                               const std::vector<int64_t>& strides) {
  auto flat = t.as_strided(sizes, strides, t.storage_offset());
  EXPECT_TRUE(torch::equal(flat.contiguous().view(t.sizes()), t.contiguous()));
}

TEST(CoalesceSmallRowViewTest, FusedQkvSplitViewMergesToRank2) {
  auto qkv = torch::arange(4 * 64 * 2 * 10 * 64, torch::kFloat32).to(torch::kBFloat16);
  auto xk = qkv.view({4, 64, 2, 10, 64}).narrow(3, 8, 1).reshape({4, 64, 2, 64});
  ASSERT_FALSE(xk.is_contiguous());
  std::vector<int64_t> sizes, strides;
  ASSERT_TRUE(CoalesceSmallRowView(xk, sizes, strides));
  EXPECT_EQ(sizes, (std::vector<int64_t>{512, 64}));
  EXPECT_EQ(strides, (std::vector<int64_t>{640, 1}));
  ExpectSameElements(xk, sizes, strides);
}

TEST(CoalesceSmallRowViewTest, RowBytesWindow) {
  std::vector<int64_t> sizes, strides;
  auto base = torch::zeros({4, 8, 2, 10, 64}, torch::kFloat32);
  auto rows = [&](int64_t w) { return base.select(3, 5).narrow(3, 0, w); };
  EXPECT_FALSE(CoalesceSmallRowView(rows(16), sizes, strides));  // 64 B
  EXPECT_TRUE(CoalesceSmallRowView(rows(17), sizes, strides));   // 68 B
  EXPECT_TRUE(CoalesceSmallRowView(rows(32), sizes, strides));   // 128 B
  EXPECT_FALSE(CoalesceSmallRowView(rows(33), sizes, strides));  // 132 B
  auto half = base.to(torch::kBFloat16);
  EXPECT_TRUE(CoalesceSmallRowView(half.select(3, 5), sizes, strides));  // 128 B
  EXPECT_FALSE(CoalesceSmallRowView(half.select(3, 5).narrow(3, 0, 32), sizes, strides));
}

TEST(CoalesceSmallRowViewTest, DtypeGate) {
  std::vector<int64_t> sizes, strides;
  auto base = torch::zeros({4, 8, 2, 10, 128}, torch::kInt8);
  EXPECT_FALSE(CoalesceSmallRowView(base.select(3, 5), sizes, strides));
  EXPECT_FALSE(CoalesceSmallRowView(base.to(torch::kBool).select(3, 5), sizes, strides));
  auto rows = [&](c10::ScalarType dt, int64_t w) {
    return base.to(dt).select(3, 5).narrow(3, 0, w);
  };
  EXPECT_FALSE(CoalesceSmallRowView(rows(torch::kInt16, 64), sizes, strides));
  EXPECT_TRUE(CoalesceSmallRowView(rows(torch::kHalf, 64), sizes, strides));
  EXPECT_TRUE(CoalesceSmallRowView(rows(torch::kInt32, 32), sizes, strides));
  EXPECT_FALSE(CoalesceSmallRowView(rows(torch::kFloat64, 16), sizes, strides));
}

TEST(CoalesceSmallRowViewTest, DeclinesLowRankStridedRowsAndNoMerge) {
  std::vector<int64_t> sizes, strides;
  auto base = torch::zeros({64, 10, 64}, torch::kBFloat16);
  EXPECT_FALSE(CoalesceSmallRowView(base.select(1, 3), sizes, strides));  // rank 2
  auto t = torch::zeros({4, 64, 128}, torch::kBFloat16).transpose(0, 1).narrow(2, 0, 64);
  EXPECT_FALSE(CoalesceSmallRowView(t, sizes, strides));  // transposed outer dims do not merge
  auto step = torch::zeros({4, 8, 128}, torch::kBFloat16).slice(2, 0, 128, 2);
  EXPECT_FALSE(CoalesceSmallRowView(step, sizes, strides));  // last stride 2
}

TEST(CoalesceSmallRowViewTest, DropsSizeOneDimsAndKeepsOffset) {
  auto base = torch::arange(3 * 1 * 16 * 1 * 128, torch::kFloat32).view({3, 1, 16, 1, 128});
  auto v = base.narrow(0, 1, 2).narrow(4, 8, 32);
  std::vector<int64_t> sizes, strides;
  ASSERT_TRUE(CoalesceSmallRowView(v, sizes, strides));
  EXPECT_EQ(sizes, (std::vector<int64_t>{32, 32}));
  EXPECT_EQ(strides, (std::vector<int64_t>{128, 1}));
  ExpectSameElements(v, sizes, strides);
}

TEST(CoalesceSmallRowViewTest, ExpandedDimsKeepStrideZero) {
  auto v =
      torch::arange(64, torch::kFloat32).to(torch::kBFloat16).view({1, 1, 64}).expand({4, 32, 64});
  std::vector<int64_t> sizes, strides;
  ASSERT_TRUE(CoalesceSmallRowView(v, sizes, strides));
  EXPECT_EQ(sizes, (std::vector<int64_t>{128, 64}));
  EXPECT_EQ(strides, (std::vector<int64_t>{0, 1}));
  ExpectSameElements(v, sizes, strides);
}

// ═══════════════════════════════════════════════════════════════
//  Dynamic NKI shape pre-check
// ═══════════════════════════════════════════════════════════════

static c10::IValue MetaTensor(c10::IntArrayRef shape, c10::ScalarType dtype = at::kFloat) {
  return c10::IValue(at::empty(shape, at::TensorOptions().dtype(dtype).device(at::kMeta)));
}

TEST(DynNkiShapeGateTest, BaseName) {
  EXPECT_EQ(DynNkiBaseName("aten::mul.Tensor"), "mul");
  EXPECT_EQ(DynNkiBaseName("aten::add_"), "add_");
  EXPECT_EQ(DynNkiBaseName("index"), "index");
}

TEST(DynNkiShapeGateTest, Pow2CliffAtAndBelowThreshold) {
  const std::vector<c10::IValue> at_min = {MetaTensor({65536, 2048}), MetaTensor({65536, 1})};
  const std::vector<c10::IValue> below = {MetaTensor({32768, 2048}), MetaTensor({32768, 1})};
  EXPECT_TRUE(DynNkiShapeGateMayHandle("mul", at_min));
  EXPECT_TRUE(DynNkiShapeGateMayHandle("add_", at_min));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("mul", below));
  // mul is commutative: the cliff tensor can be the second operand.
  EXPECT_TRUE(DynNkiShapeGateMayHandle("mul", {at_min[1], at_min[0]}));
  EXPECT_TRUE(DynNkiShapeGateMayHandle("sum", {at_min[0], c10::IValue(std::vector<int64_t>{-1})}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("div", at_min));
}

TEST(DynNkiShapeGateTest, AlignedCliffAtAndBelowThreshold) {
  // fp32 [98304, 2048] = 3 * 2^28 bytes; bf16 of the same shape = 3 * 2^27 bytes.
  EXPECT_TRUE(DynNkiShapeGateMayHandle("mul", {MetaTensor({98304, 2048}), c10::IValue(2.0)}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle(
      "mul", {MetaTensor({98304, 2048}, at::kBFloat16), c10::IValue(2.0)}));
  // 2^28 bytes: aligned, below the 2^29-byte minimum.
  EXPECT_FALSE(DynNkiShapeGateMayHandle("mul", {MetaTensor({32768, 2048}), c10::IValue(2.0)}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("mul", {MetaTensor({98303, 2048}), c10::IValue(2.0)}));
}

TEST(DynNkiShapeGateTest, CliffNeedsContiguousFloatRank2) {
  auto t = at::empty({2048, 65536}, at::TensorOptions().device(at::kMeta));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("mul", {c10::IValue(t.t()), c10::IValue(2.0)}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("mul", {MetaTensor({int64_t{1} << 27}), c10::IValue(2.0)}));
  EXPECT_FALSE(
      DynNkiShapeGateMayHandle("mul", {MetaTensor({65536, 2048}, at::kInt), c10::IValue(2.0)}));
}

TEST(DynNkiShapeGateTest, LaneViewAtAndBelowThreshold) {
  auto x = at::empty({256, 128}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMeta));
  auto y = at::empty({255, 128}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMeta));
  using at::indexing::None;
  using at::indexing::Slice;
  const c10::IValue at_min(x.index({"...", Slice(None, None, 2)}));  // 16384 elements
  const c10::IValue below(y.index({"...", Slice(None, None, 2)}));   // 16320 elements
  EXPECT_TRUE(DynNkiShapeGateMayHandle("lt", {at_min, c10::IValue(0.0)}));
  EXPECT_TRUE(DynNkiShapeGateMayHandle("ge", {at_min, c10::IValue(0.0)}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("lt", {below, c10::IValue(0.0)}));
  EXPECT_FALSE(DynNkiShapeGateMayHandle("lt", {c10::IValue(x), c10::IValue(0.0)}));
  // clamp needs 2^24 view elements.
  EXPECT_FALSE(DynNkiShapeGateMayHandle("clamp", {at_min, c10::IValue(0.0)}));
  auto big = at::empty({4096, 8192}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMeta));
  const c10::IValue clamp_min(big.index({"...", Slice(None, None, 2)}));  // 2^24 elements
  EXPECT_TRUE(DynNkiShapeGateMayHandle("clamp", {clamp_min, c10::IValue(0.0)}));
  auto small = at::empty({4095, 8192}, at::TensorOptions().dtype(at::kBFloat16).device(at::kMeta));
  EXPECT_FALSE(DynNkiShapeGateMayHandle(
      "clamp", {c10::IValue(small.index({"...", Slice(None, None, 2)})), c10::IValue(0.0)}));
}

TEST(DynNkiShapeGateTest, AllowListHasEveryShapeGatedKey) {
  for (std::string_view key :
       {"mul_row_split", "add_row_split", "sub_row_split", "sum_row_split", "add_inplace_row_split",
        "clamp_lane", "lt_lane", "gt_lane", "le_lane", "ge_lane"}) {
    EXPECT_TRUE(DynNkiListHas(kDynNkiAllowList, key)) << key;
  }
  for (std::string_view op : kDynNkiRowSplitOps) {
    EXPECT_FALSE(DynNkiListHas(kDynNkiAllowList, op)) << op;
  }
  for (std::string_view op : kDynNkiLaneOps) {
    EXPECT_FALSE(DynNkiListHas(kDynNkiAllowList, op)) << op;
  }
}

TEST(FindInputOnOtherDeviceTest, FindsAVectorOnAnotherDevice) {
  const auto schema = c10::Dispatcher::singleton().findSchemaOrThrow("aten::eq", "Tensor").schema();
  const c10::Device neuron(c10::DeviceType::PrivateUse1, 0);
  std::vector<c10::IValue> args{torch::zeros({0}), torch::zeros({0})};
  EXPECT_EQ(FindInputOnOtherDevice(args, schema, neuron), c10::Device(c10::kCPU));
  // Every input on the op's device.
  EXPECT_EQ(FindInputOnOtherDevice(args, schema, c10::Device(c10::kCPU)), std::nullopt);
}

TEST(FindInputOnOtherDeviceTest, AllowsCpuScalarsAndSkipsWrittenArguments) {
  const c10::Device neuron(c10::DeviceType::PrivateUse1, 0);
  const auto eq = c10::Dispatcher::singleton().findSchemaOrThrow("aten::eq", "Tensor").schema();
  std::vector<c10::IValue> scalars{torch::tensor(1.0), torch::tensor(2.0)};
  EXPECT_EQ(FindInputOnOtherDevice(scalars, eq, neuron), std::nullopt);
  const auto eq_out =
      c10::Dispatcher::singleton().findSchemaOrThrow("aten::eq", "Tensor_out").schema();
  std::vector<c10::IValue> with_out{torch::tensor(1.0), torch::tensor(2.0), torch::zeros({0})};
  EXPECT_EQ(FindInputOnOtherDevice(with_out, eq_out, neuron), std::nullopt);
}

TEST(HasWrittenArgumentTest, FunctionalOutAndInPlaceSchemas) {
  auto schema = [](const char* name, const char* overload) {
    return c10::Dispatcher::singleton().findSchemaOrThrow(name, overload).schema();
  };
  EXPECT_FALSE(HasWrittenArgument(schema("aten::eq", "Tensor")));
  EXPECT_TRUE(HasWrittenArgument(schema("aten::eq", "Tensor_out")));
  EXPECT_TRUE(HasWrittenArgument(schema("aten::add_", "Tensor")));
}

TEST(HasTensorListArgumentTest, ListAndPlainSchemas) {
  auto schema = [](const char* name, const char* overload) {
    return c10::Dispatcher::singleton().findSchemaOrThrow(name, overload).schema();
  };
  EXPECT_FALSE(HasTensorListArgument(schema("aten::eq", "Tensor")));
  // A foreach op takes its packed scalars as a CPU vector beside its Tensor[] arguments.
  EXPECT_TRUE(HasTensorListArgument(schema("aten::_foreach_addcmul", "Tensor")));
  EXPECT_TRUE(HasTensorListArgument(schema("aten::index", "Tensor")));  // Tensor?[] indices
}

}  // namespace
}  // namespace dispatch
}  // namespace torch_neuronx
