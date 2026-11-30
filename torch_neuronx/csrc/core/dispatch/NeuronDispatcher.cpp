#include <ATen/ExpandUtils.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/transformers/sdp_utils.h>
#include <ATen/ops/_conj.h>
#include <ATen/ops/_neg_view.h>
#include <ATen/ops/nonzero_numpy.h>
#include <ATen/ops/stack.h>
#include <ATen/ops/view_as_real.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/jit/python/pybind_utils.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>

#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/NeuronOpsApi.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/cache/CacheKeyGenerator.h"
#include "torch_neuronx/csrc/core/dispatch/DispatchCacheRecord.h"
#include "torch_neuronx/csrc/core/dispatch/DispatchUtils.h"
#include "torch_neuronx/csrc/core/dispatch/DtypeUtils.h"
#include "torch_neuronx/csrc/core/dispatch/Int64Policy.h"
#include "torch_neuronx/csrc/core/dispatch/LoweringResult.h"
#include "torch_neuronx/csrc/core/dispatch/OutputProcessing.h"
#include "torch_neuronx/csrc/core/dispatch/ParseLoweringResult.h"
#include "torch_neuronx/csrc/core/dispatch/PreprocessArgs.h"
#include "torch_neuronx/csrc/core/dispatch/StructuralComplexOps.h"
#include "torch_neuronx/csrc/core/lazy_materialization/Transformations.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
#include "torch_neuronx/csrc/core/streams/StreamConfig.h"
#include "torch_neuronx/csrc/core/utils/CopyUtils.h"
#include "torch_neuronx/csrc/core/utils/DtypeCastVec.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"
#include "torch_neuronx/csrc/core/utils/HostChain.h"
#include "torch_neuronx/csrc/core/utils/PackedInt64Utils.h"
#include "torch_neuronx/csrc/ops/InternalOps.h"

namespace torch_neuronx {
namespace dispatch {

// RAII guard for setting/clearing the dispatch cache key on the Python
// threading.local context.  Guarantees cleanup on all exit paths.
struct DispatchContextGuard {
  py::object ctx_;
  DispatchContextGuard(py::object ctx, const std::string& key,
                       bool use_complex_decomposition = false)
      : ctx_(std::move(ctx)) {
    ctx_.attr("cache_key") = py::cast(key);
    ctx_.attr("use_complex_decomposition") = py::bool_(use_complex_decomposition);
  }
  ~DispatchContextGuard() {
    ctx_.attr("cache_key") = py::none();
    ctx_.attr("use_complex_decomposition") = py::bool_(false);
  }
};

// Returns global_version_hash() of this process, or an empty string when Python cannot
// compute it. The first call takes the GIL, and the GIL serializes the computation. The
// hash is never freed, because it lives for the process.
static const std::string& VersionHash() {
  static std::atomic<const std::string*> cached{nullptr};
  if (const std::string* hash = cached.load(std::memory_order_acquire)) return *hash;

  py::gil_scoped_acquire gil;
  if (const std::string* hash = cached.load(std::memory_order_acquire)) return *hash;
  std::string value;
  try {
    value = py::module_::import("torch_neuronx.utils")
                .attr("global_version_hash")()
                .cast<std::string>();
  } catch (const py::error_already_set& e) {
    TORCH_NEURONX_WARN("global_version_hash() failed. Dispatch records are off: ", e.what());
  }
  const auto* hash = new std::string(std::move(value));
  cached.store(hash, std::memory_order_release);
  return *hash;
}

// Persists the entry that a lowering produced. The caller holds the GIL, and this
// releases it for the disk access.
static void PersistEntry(const std::string& cache_key, DispatchCacheEntry& entry) {
  if (!IsDispatchRecordStoreEnabled()) return;
  const std::string& version_hash = VersionHash();
  if (version_hash.empty()) return;

  py::gil_scoped_release release;
  StoreDispatchRecord(DispatchRecordName(cache_key, version_hash), entry);
}

// Flag: when set, ops that cannot run on Neuron raise an error instead of
// falling back to CPU.  Used in multiple dispatch functions.
static const bool kFallbackOnlyForUnimplemented = []() {
  const char* env = std::getenv("TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS");
  return env != nullptr && std::string(env) == "1";
}();

// Cached Python callable for hierarchy capture. Stored as a raw PyObject*
// (no C++ destructor) to avoid Py_XDECREF during static destruction after
// the Python interpreter has been finalized.
static PyObject* g_hierarchy_fn = nullptr;

// ═══════════════════════════════════════════════════════════════
//  Singleton
// ═══════════════════════════════════════════════════════════════

NeuronDispatcher& NeuronDispatcher::Instance() {
  static NeuronDispatcher instance;
  return instance;
}

void NeuronDispatcher::Cleanup() {
  op_registrations_.clear();
  dispatch_lib_.reset();
  dispatch_cache_.clear();
  // Release cached Python callables before interpreter finalization.
  if (g_hierarchy_fn) {
    if (Py_IsInitialized()) {
      py::gil_scoped_acquire gil;
      PyObject* tmp = g_hierarchy_fn;
      g_hierarchy_fn = nullptr;
      Py_DECREF(tmp);
    } else {
      g_hierarchy_fn = nullptr;
    }
  }
}

torch::Library& NeuronDispatcher::GetDispatchLib() {
  if (!dispatch_lib_) {
    dispatch_lib_ = std::make_unique<torch::Library>(torch::Library::IMPL, "aten",
                                                     c10::DispatchKey::PrivateUse1,
                                                     /*file=*/"NeuronDispatcher.cpp", /*line=*/0);
  }
  return *dispatch_lib_;
}

// ═══════════════════════════════════════════════════════════════
//  Registration
// ═══════════════════════════════════════════════════════════════

static bool HasMixedDeviceSlowPath(const std::string& op_name);  // defined below

void NeuronDispatcher::RegisterOp(const std::string& op_name, py::object python_wrapper,
                                  py::object lower_func, std::vector<int64_t> static_argnums_vec,
                                  std::vector<std::string> static_argnames_vec, bool skip_cache,
                                  py::object lowering_result_transform,
                                  std::vector<std::string> cache_if_set_argnames_vec,
                                  py::object broadcast_fn, py::object cpu_fallback_if,
                                  py::object validate_inputs) {
  std::unordered_set<size_t> sa_set(static_argnums_vec.begin(), static_argnums_vec.end());
  std::unordered_set<std::string> sn_set(static_argnames_vec.begin(), static_argnames_vec.end());

  std::unordered_set<std::string> cs_set(cache_if_set_argnames_vec.begin(),
                                         cache_if_set_argnames_vec.end());
  for (const auto& name : cs_set) {
    TORCH_CHECK(skip_cache && sn_set.count(name), op_name, ": cache_if_set_argnames name '", name,
                "' is not a static argname of a skip_cache op. Add it to static_argnames.");
  }

  bool has_lower = !lower_func.is_none();
  auto reg = std::make_shared<OpRegistration>(OpRegistration{
      std::move(python_wrapper), std::move(lower_func), std::move(sa_set), std::move(sn_set),
      skip_cache, has_lower, std::move(lowering_result_transform), std::move(cs_set),
      std::move(broadcast_fn), std::move(cpu_fallback_if), std::move(validate_inputs)});

  reg->has_mixed_device_slow_path = HasMixedDeviceSlowPath(op_name);
  op_registrations_[op_name] = reg;

  auto& lib = GetDispatchLib();

  // Ops that bypass the full lowering pipeline and use a dedicated handler.
  static const std::unordered_set<std::string> kScalarTensorOps = {
      "scalar_tensor",
  };
  static const std::unordered_set<std::string> kCopyOps = {
      "copy_",
  };
  static const std::unordered_set<std::string> kToCopyOps = {
      "_to_copy",
  };
  static const std::unordered_set<std::string> kForeachCopyOps = {
      "_foreach_copy_",
  };
  static const std::unordered_set<std::string> kContiguousOps = {
      "contiguous",
  };
  static const std::unordered_set<std::string> kNonzeroOps = {
      "nonzero",
      "nonzero.out",
  };
  static const std::unordered_set<std::string> kIndexOps = {
      "index.Tensor",
      "index.Tensor_out",
  };
  static const std::unordered_set<std::string> kSdpaFwdOps = {
      "_scaled_dot_product_fused_attention_overrideable",
  };
  static const std::unordered_set<std::string> kSdpaBwdOps = {
      "_scaled_dot_product_fused_attention_overrideable_backward",
  };

  // Strip "aten::" prefix if present for the lookup.
  std::string bare_name = op_name;
  if (bare_name.rfind("aten::", 0) == 0) {
    bare_name = bare_name.substr(6);
  }

  // Each handler captures the shared_ptr<OpRegistration> via BoxedDispatchFunctor,
  // so the dispatch hot path accesses it directly — no map lookup,
  // no py::object copy/refcount overhead.
  if (kScalarTensorOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchScalarTensor handler", " op=", op_name);
    // scalar_tensor doesn't use the registration, keep static function.
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunction<&NeuronDispatcher::DispatchScalarTensor>());
  } else if (kCopyOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::RegisterOp] registered DispatchCopy handler",
                                 " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(
                 std::make_unique<BoxedDispatchFunctor>(reg, &NeuronDispatcher::DispatchCopyImpl)));
  } else if (kToCopyOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::RegisterOp] registered DispatchToCopy handler",
                                 " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchToCopyImpl)));
  } else if (kForeachCopyOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchForeachCopy handler", " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchForeachCopyImpl)));
  } else if (kContiguousOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchContiguous handler", " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchContiguousImpl)));
  } else if (kNonzeroOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchNonzero handler", " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchNonzeroImpl)));
  } else if (kIndexOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::RegisterOp] registered DispatchIndex handler",
                                 " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchIndexImpl)));
  } else if (kSdpaFwdOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchSdpaFwd handler", " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchSdpaFwdImpl)));
  } else if (kSdpaBwdOps.count(bare_name)) {
    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::RegisterOp] registered DispatchSdpaBwd handler", " op=", op_name);
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(std::make_unique<BoxedDispatchFunctor>(
                 reg, &NeuronDispatcher::DispatchSdpaBwdImpl)));
  } else {
    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::RegisterOp] registered C++ boxed handler",
                                 " op=", op_name, " has_lower=", !reg->lower_func.is_none(),
                                 " total_registered=", op_registrations_.size());
    lib.impl(op_name.c_str(),
             torch::CppFunction::makeFromBoxedFunctor(
                 std::make_unique<BoxedDispatchFunctor>(reg, &NeuronDispatcher::DispatchImpl)));
  }
}

std::vector<std::string> NeuronDispatcher::GetRegisteredOps() const {
  std::vector<std::string> ops;
  ops.reserve(op_registrations_.size());
  for (const auto& [name, _] : op_registrations_) {
    ops.push_back(name);
  }
  return ops;
}

// ═══════════════════════════════════════════════════════════════
//  Scalar tensor shortcircuit: create on CPU, copy to Neuron
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchScalarTensor(const c10::OperatorHandle& op,
                                            c10::DispatchKeySet dispatch_keys,
                                            torch::jit::Stack* stack) {
  TORCH_NEURONX_TIMED_SECTION("Dispatch.Total");

  // Schema: aten::scalar_tensor(Scalar s, *, ScalarType? dtype=None,
  //           Layout? layout=None, Device? device=None, bool? pin_memory=None)
  auto schema = op.schema();
  size_t num_args = schema.arguments().size();
  auto args = torch::jit::pop(*stack, num_args);

  auto scalar = args[0].toScalar();

  // Capture the target Neuron device (from the device kwarg, or current device)
  torch::Device target_device(c10::DeviceType::PrivateUse1,
                              static_cast<c10::DeviceIndex>(at::neuron::current_device()));
  if (args.size() > 3 && !args[3].isNone()) {
    target_device = args[3].toDevice();
  }

  // Build CPU tensor options, forwarding all original kwargs except device
  auto opts = torch::TensorOptions().device(torch::kCPU);
  if (args.size() > 1 && !args[1].isNone()) {
    opts = opts.dtype(args[1].toScalarType());
  }
  if (args.size() > 2 && !args[2].isNone()) {
    opts = opts.layout(args[2].toLayout());
  }
  if (args.size() > 4 && !args[4].isNone()) {
    opts = opts.pinned_memory(args[4].toBool());
  }

  // Delegate to CPU – let PyTorch handle all dtype inference
  auto cpu_tensor = at::scalar_tensor(scalar, opts);

  // Copy CPU → Neuron (non-blocking to allow overlap with other work)
  // Scalar device cache not used - this result goes to the
  // caller, who can write it in place. This would corrupt the shared slot and
  // every later scalar of that value.
  auto neuron_tensor = cpu_tensor.to(target_device, /*non_blocking=*/true);

  // Log for op tracking so test framework sees the op as executed.
  logOperationExecuted("aten::scalar_tensor");

  TORCH_NEURONX_DISPATCH_DEBUG(
      "[DispatchScalarTensor] scalar=", scalar.toDouble(), " cpu_dtype=", cpu_tensor.scalar_type(),
      " target_device=", target_device.str(), " neuron_dtype=", neuron_tensor.scalar_type());

  torch::jit::push(*stack, neuron_tensor);
}

// ═══════════════════════════════════════════════════════════════
//  Helper: copy Neuron tensor to contiguous CPU tensor via raw NRT.
//  Makes src contiguous on device (if needed), then copies to CPU.
//  Allocates pinned memory when non_blocking=true for async DMA.
// ═══════════════════════════════════════════════════════════════
static torch::Tensor NeuronToContiguousCPU(const at::Tensor& src, bool non_blocking = false) {
  auto opts = torch::TensorOptions().dtype(src.scalar_type()).device(torch::kCPU);
  if (non_blocking) opts = opts.pinned_memory(true);
  if (src.is_contiguous()) {
    auto cpu = torch::empty(src.sizes(), opts);
    torch_neuronx::utils::copy_neuron_to_cpu(src, cpu, non_blocking);
    return cpu;
  }

  // Non-contiguous: copy full storage to CPU, restride there.
  // Cannot use contiguous_internal on device here — it may recurse back
  // through _to_copy → NeuronToContiguousCPU for non-lowerable patterns.
  auto storage_bytes = src.storage().nbytes();
  auto elem_size = src.element_size();
  int64_t storage_numel = static_cast<int64_t>(storage_bytes / elem_size);

  auto flat_neuron = src.as_strided({storage_numel}, {1}, 0);
  auto flat_cpu = torch::empty({storage_numel},
                               torch::TensorOptions().dtype(src.scalar_type()).device(torch::kCPU));
  torch_neuronx::utils::copy_neuron_to_cpu(flat_neuron, flat_cpu, /*non_blocking=*/false);

  auto result = flat_cpu.as_strided(src.sizes().vec(), src.strides().vec(), src.storage_offset())
                    .contiguous();
  if (non_blocking) result = result.pin_memory(at::kPrivateUse1);
  return result;
}

// ═══════════════════════════════════════════════════════════════
//  Shared NRT copy helpers — used by DispatchCopyImpl and
//  DispatchToCopyImpl.  All follow the Copy{Src}To{Dst} pattern.
// ═══════════════════════════════════════════════════════════════

/// Copy a Neuron tensor to a contiguous CPU tensor, casting to target_dtype.
static torch::Tensor CopyNeuronToCPU(const at::Tensor& src, c10::ScalarType target_dtype,
                                     bool non_blocking = false) {
  auto cpu = NeuronToContiguousCPU(src, non_blocking);
  // Materialize conj/neg bits that raw byte copy does not handle.
  if (src.is_conj()) cpu = cpu.conj_physical_();
  if (src.is_neg()) cpu = cpu.neg_();
  if (cpu.scalar_type() != target_dtype) {
    // Synchronize before reading data for the dtype cast — the non-blocking
    // copy may still be in flight.
    auto stream = at::neuron::getCurrentNeuronStream(src.device().index());
    stream.synchronize();
    cpu = cpu.to(target_dtype);
  }
  return cpu;
}

/// Copy a CPU tensor into a new Neuron tensor, returning the new tensor.
static torch::Tensor CopyCPUToNewNeuron(const at::Tensor& cpu_src, torch::Device device,
                                        bool non_blocking) {
  auto dst = torch::empty(cpu_src.sizes(),
                          torch::TensorOptions().dtype(cpu_src.scalar_type()).device(device));
  torch_neuronx::utils::copy_cpu_to_neuron(cpu_src, dst, non_blocking);
  return dst;
}

/// Copy a CPU tensor into an existing Neuron tensor (handles non-contiguous dst).
static void CopyCPUIntoNeuron(const at::Tensor& cpu_src, at::Tensor& dst, bool non_blocking) {
  if (dst.is_contiguous()) {
    torch_neuronx::utils::copy_cpu_to_neuron(cpu_src, dst, non_blocking);
  } else {
    // Upload to a contiguous temp on Neuron, then use on-device stride matching.
    // Note: non_blocking is intentionally not forwarded for the temp upload —
    // CopyToNonContiguous depends on the data being present in the temp tensor,
    // and the temp is transient (not visible to the caller).
    auto temp = torch::empty(
        cpu_src.sizes(), torch::TensorOptions().dtype(cpu_src.scalar_type()).device(dst.device()));
    torch_neuronx::utils::copy_cpu_to_neuron(cpu_src, temp, /*non_blocking=*/false);
    torch_neuronx::utils::CopyToNonContiguous(dst, temp);
  }
}

/// Cast a CPU tensor to target_dtype and make contiguous — prepares for NRT upload.
static torch::Tensor CastContiguousCPU(const at::Tensor& src, c10::ScalarType target_dtype) {
  auto out = src;
  if (out.scalar_type() != target_dtype) {
    out = out.to(target_dtype);
  }
  if (!out.is_contiguous()) {
    out = out.contiguous();
  }
  return out;
}

static bool IsExactSelfCopy(const at::Tensor& dst, const at::Tensor& src) {
  return dst.device() == src.device() && dst.scalar_type() == src.scalar_type() &&
         dst.storage().is_alias_of(src.storage()) && dst.storage_offset() == src.storage_offset() &&
         dst.sizes() == src.sizes() && dst.strides() == src.strides() &&
         dst.is_conj() == src.is_conj() && dst.is_neg() == src.is_neg();
}

/// Neuron's equivalent of "copy does not require a temporary": a raw NRT read
/// completely implements Neuron-to-CPU copy_ semantics.
///
/// NRT bypasses TensorIterator and cannot perform dtype/layout conversion or
/// reconcile mismatched conjugate or negative metadata.
static bool CanUseDirectNeuronToCPUCopy(const at::Tensor& logical_src,
                                        const at::Tensor& transfer_src, const at::Tensor& dst) {
  return logical_src.sizes() == dst.sizes() && transfer_src.layout() == c10::kStrided &&
         dst.layout() == c10::kStrided && !transfer_src.is_quantized() && !dst.is_quantized() &&
         transfer_src.sizes() == dst.sizes() && transfer_src.scalar_type() == dst.scalar_type() &&
         transfer_src.is_contiguous() && dst.is_contiguous() &&
         transfer_src.is_conj() == dst.is_conj() && transfer_src.is_neg() == dst.is_neg();
}

/// Dtype supported by the MLIR aten::copy_ lowering (excludes Bool).
static bool IsCopyMlirDtypeSupported(c10::ScalarType dt) {
  // IsSupportedDtype() accepts Long when int64 reaches the compiler as S64
  // (native / native_strict) or when packed int64 is on. The copy lowering
  // carries int64 in those modes, so Long needs no special case here. See
  // IsCopyMlirPairSupported() for the one pair the lowering cannot carry.
  return IsSupportedDtype(dt) && !c10::isComplexType(dt);
}

static bool IsNarrowIntDtype(c10::ScalarType dt) {
  return dt == c10::ScalarType::Char || dt == c10::ScalarType::Byte || dt == c10::ScalarType::Short;
}

/// Dtype pair the MLIR aten::copy_ lowering can carry. int64 to or from a float
/// needs all 64 bits, and the device convert keeps the low word only, so that
/// pair stays on the CPU bounce.
static bool IsCopyMlirPairSupported(c10::ScalarType src_dt, c10::ScalarType dst_dt) {
  if (!IsCopyMlirDtypeSupported(src_dt) || !IsCopyMlirDtypeSupported(dst_dt)) return false;
  if (src_dt == c10::ScalarType::Long && c10::isFloatingType(dst_dt)) return false;
  if (dst_dt == c10::ScalarType::Long && c10::isFloatingType(src_dt)) return false;
  return true;
}

/// Dtype supported by the MLIR aten::_to_copy lowering.
/// Long is conditionally supported when int64 reaches the compiler as S64
/// (native / native_strict, via IsNativeInt64Enabled) or when packed int64 is
/// enabled.
static bool IsToCopyMlirDtypeSupported(c10::ScalarType dt) {
  const bool native_int64 = IsNativeInt64Enabled();
  const bool packed_int64 = IsPackedInt64Enabled();
  if (dt == c10::ScalarType::Long) return native_int64 || packed_int64;
  return dt == c10::ScalarType::Half || dt == c10::ScalarType::BFloat16 ||
         dt == c10::ScalarType::Float || dt == c10::ScalarType::Int || dt == c10::ScalarType::Bool;
}

/// Returns true when on a non-default stream with host-cc enabled.
/// Mirrors Python can_handle() guard: `not (is_host_cc_enabled() and
/// current_stream() != default_stream())`.
static bool IsNonDefaultStreamWithHostCC(c10::DeviceIndex device_index) {
  if (!at::neuron::config::IsHostCCEnabled()) return false;
  auto current = at::neuron::getCurrentNeuronStream(device_index);
  auto default_s = at::neuron::getDefaultNeuronStream(device_index);
  return current != default_s;
}

/// Dtype pair supported by `RunDtypeCast` v1: bf16↔fp32,
/// fp16↔fp32, identity. Cross-dtype pairs outside this set fall through to the
/// synchronous Tier-3 CPU bounce.
static bool IsKHostCastSupported(c10::ScalarType src_dt, c10::ScalarType dst_dt) {
  using ST = c10::ScalarType;
  if (src_dt == dst_dt) return true;
  return (src_dt == ST::BFloat16 && dst_dt == ST::Float) ||
         (src_dt == ST::Float && dst_dt == ST::BFloat16) ||
         (src_dt == ST::Half && dst_dt == ST::Float) || (src_dt == ST::Float && dst_dt == ST::Half);
}

/// Cast-specific thin wrapper over SubmitHostChain: dtype-cast src → dst via the
/// kRead → kHost → kWrite chain. Returns false if the chain wasn't submitted
/// (numel==0), so the caller can fall back to a synchronous path.
static bool SubmitKHostCastChain(const at::Tensor& src, at::Tensor& dst) {
  TORCH_INTERNAL_ASSERT(src.numel() == dst.numel(),
                        "SubmitKHostCastChain requires src.numel() == dst.numel()");
  const c10::ScalarType src_dtype = src.scalar_type();
  const c10::ScalarType dst_dtype = dst.scalar_type();
  TORCH_INTERNAL_ASSERT(IsKHostCastSupported(src_dtype, dst_dtype),
                        "SubmitKHostCastChain: unsupported dtype pair ", src_dtype, " -> ",
                        dst_dtype);
  const int64_t numel = src.numel();
  return at::neuron::SubmitHostChain(
      "neuron::host::dtype_cast", {src}, {dst},
      [src_dtype, dst_dtype, numel](const std::vector<at::neuron::TensorDataRef>& srcs,
                                    const std::vector<at::neuron::TensorDataRef>& dsts) {
        torch_neuronx::utils::RunDtypeCast(srcs[0].ptr, dsts[0].ptr, numel, src_dtype, dst_dtype);
      });
}

/// Whether `src`→`dst` qualifies for the async kHost cross-dtype chain.
static bool CanUseKHostCastChain(const at::Tensor& src, c10::ScalarType dst_dtype,
                                 c10::DeviceIndex dst_device, bool is_non_default_hostcc) {
  return is_non_default_hostcc && src.scalar_type() != dst_dtype &&
         IsKHostCastSupported(src.scalar_type(), dst_dtype) && src.device().index() == dst_device &&
         !src.is_neg() && !src.is_conj();
}

static bool RunKHostCastChain(const at::Tensor& src, at::Tensor& dst) {
  auto src_prepared = src.is_contiguous() ? src
                                          : torch_neuronx::ops::contiguous_internal(
                                                src, c10::MemoryFormat::Contiguous);
  return SubmitKHostCastChain(src_prepared, dst);
}

/// The same complex tensor with its conj/neg bits toggled off, sharing storage.
static at::Tensor WithoutConjNeg(const at::Tensor& t) {
  at::Tensor physical = t;
  if (physical.is_conj()) physical = at::_conj(physical);
  if (physical.is_neg()) physical = at::_neg_view(physical);
  return physical;
}

/// Interleaved real view with the conj/neg bits cleared: `at::view_as_real`
/// rejects a conjugated tensor and carries a neg bit onto its result.
static at::Tensor PhysicalRealView(const at::Tensor& t) {
  return at::view_as_real(WithoutConjNeg(t));
}

/// Cases the on-device complex path declines, leaving them to the CPU bounce.
static bool ComplexCopyMustBounce(const at::Tensor& src, const at::Tensor& dst) {
  // A cast, which copying interleaved real lanes does not do.
  if (src.scalar_type() != dst.scalar_type()) return true;

  // A peer copy: `dst_real.copy_(src_real)` reaches GetTargetDeviceId, which
  // rejects a mismatched input/output device index.
  if (src.device() != dst.device()) return true;

  // A device write could read a lane it has already overwritten.
  if (src.storage().is_alias_of(dst.storage())) return true;

  // complex128 lanes are float64, which DowncastArgs silently rewrites to float32
  // for the nested neg/stack. complex32 lanes are float16, which is supported.
  return !IsSupportedDtype(c10::toRealValueType(src.scalar_type()));
}

/// Neuron→Neuron `copy_` for complex dtypes, on device.
///
/// `aten::copy_` is a fallthrough at ATen's Conjugate and Negative keys, so
/// materializing those bits belongs to this op, and complex has no MLIR copy
/// lowering — which left the CPU bounce below as the only implementation. View
/// both sides as interleaved real instead and flip the lanes the metadata asks
/// for: conj flips the imaginary lane, neg both, the two together only the real.
/// Returns false for ComplexCopyMustBounce's cases, after normalizing a flagged
/// dst, which the bounce cannot express.
static bool TryComplexNeuronToNeuronCopy(const at::Tensor& src, at::Tensor& dst) {
  if (ComplexCopyMustBounce(src, dst)) {
    // The bounce materializes only the source — `CopyNeuronToCPU` reads
    // `src.is_conj()` and never looks at dst — so move dst's bits onto src and
    // redispatch against the physical dst. `_conj`/`_neg_view` toggle, so each
    // composes as a logical conjugate. No recursion: that dst carries no bits.
    if (!dst.is_conj() && !dst.is_neg()) return false;

    at::Tensor src_adjusted = src;
    if (dst.is_conj()) src_adjusted = at::_conj(src_adjusted);
    if (dst.is_neg()) src_adjusted = at::_neg_view(src_adjusted);
    at::Tensor dst_physical = WithoutConjNeg(dst);
    dst_physical.copy_(src_adjusted);
    return true;
  }

  const bool flip_conj = src.is_conj() != dst.is_conj();
  const bool flip_neg = src.is_neg() != dst.is_neg();

  at::Tensor src_real = PhysicalRealView(src);
  at::Tensor dst_real = PhysicalRealView(dst);

  if (flip_conj && flip_neg) {
    // conj ∘ neg — real lane only.
    src_real = at::stack({src_real.select(-1, 0).neg(), src_real.select(-1, 1)}, -1);
  } else if (flip_conj) {
    src_real = at::stack({src_real.select(-1, 0), src_real.select(-1, 1).neg()}, -1);
  } else if (flip_neg) {
    src_real = src_real.neg();
  }

  // Real dtype from here: no recursion, and the real paths handle broadcast and
  // a non-contiguous dst.
  dst_real.copy_(src_real);
  return true;
}

static bool IsNrtTensorCastEligible(const at::Tensor& src, c10::ScalarType dst_dtype,
                                    c10::DeviceIndex dst_device, bool is_non_default_hostcc) {
  return is_non_default_hostcc && src.scalar_type() != dst_dtype &&
         torch_neuronx::utils::is_nrt_tensor_cast_supported(src.scalar_type(), dst_dtype) &&
         src.device().index() == dst_device && !src.is_neg() && !src.is_conj();
}

static bool CanUseNrtTensorCast(const at::Tensor& src, const at::Tensor& dst,
                                bool is_non_default_hostcc) {
  return IsNrtTensorCastEligible(src, dst.scalar_type(), dst.device().index(),
                                 is_non_default_hostcc) &&
         src.numel() == dst.numel() && !dst.is_neg() && !dst.is_conj() && dst.is_contiguous() &&
         !src.storage().is_alias_of(dst.storage());
}

static void RunNrtTensorCast(const at::Tensor& src, at::Tensor& dst) {
  auto src_prepared = src.is_contiguous() ? src
                                          : torch_neuronx::ops::contiguous_internal(
                                                src, c10::MemoryFormat::Contiguous);
  torch_neuronx::utils::cast_neuron_to_neuron(src_prepared, dst);
}

// How the default-stream _to_copy converts a dtype pair on one device.
// int8/uint8/int16 have no other on-device cast. The convert kernel takes
// them natively (DowncastArgs keeps them for _to_copy): widening is exact,
// and narrowing from int32 wraps like CPU, so these are one device kernel
// instead of a CPU round trip. A narrow int narrows to a smaller one through
// int32 (a direct int16 -> int8/uint8 convert does not wrap). A float source
// keeps the CPU bounce: out-of-int32-range values convert to INT_MIN on CPU
// but saturate on device, so the low bits would differ.
struct ToCopyCastRoute {
  bool int_or_bool;
  bool narrow_int_narrow;
  bool mlir_can_handle;
};

static ToCopyCastRoute GetToCopyCastRoute(c10::ScalarType src_dt, c10::ScalarType target_dt) {
  ToCopyCastRoute route;
  route.int_or_bool = src_dt == c10::ScalarType::Int || src_dt == c10::ScalarType::Bool;
  // int8/uint8 -> int16 is a widening too, so it converts directly.
  const bool narrow_to_int16 = target_dt == c10::ScalarType::Short &&
                               (src_dt == c10::ScalarType::Char || src_dt == c10::ScalarType::Byte);
  const bool narrow_int_widen =
      IsNarrowInt(src_dt) && ((!IsNarrowInt(target_dt) && IsToCopyMlirDtypeSupported(target_dt) &&
                               target_dt != c10::ScalarType::Long) ||
                              narrow_to_int16);
  route.narrow_int_narrow =
      !narrow_to_int16 && IsNarrowInt(target_dt) && (route.int_or_bool || IsNarrowInt(src_dt));
  route.mlir_can_handle =
      (IsToCopyMlirDtypeSupported(src_dt) && IsToCopyMlirDtypeSupported(target_dt)) ||
      narrow_int_widen || (route.narrow_int_narrow && route.int_or_bool);
  return route;
}

/// Whether the default-stream _to_copy casts this pair on device rather than on the host.
static bool ToCopyCastsOnDevice(c10::ScalarType src_dt, c10::ScalarType target_dt) {
  if (src_dt == target_dt) return true;
  if (UsePackedInt64() && (src_dt == c10::ScalarType::Long || target_dt == c10::ScalarType::Long)) {
    return (target_dt == c10::ScalarType::Long && !c10::isFloatingType(src_dt)) ||
           target_dt == c10::ScalarType::Int;
  }
  const auto route = GetToCopyCastRoute(src_dt, target_dt);
  return route.mlir_can_handle || route.narrow_int_narrow;
}

/// Flat contiguous view from the first to the last element of `t`.
static at::Tensor StorageSpan(const at::Tensor& t) {
  int64_t span = 1;
  for (int64_t d = 0; d < t.dim(); ++d) span += (t.size(d) - 1) * t.stride(d);
  return t.as_strided({span}, {1}, t.storage_offset());
}

/// Copies `src` into `dst` when they are on different Neuron devices. The runtime
/// has no copy between devices, so the bytes go through the host: one read of
/// `src` and one write of `dst`. A dtype pair is cast on the source device when
/// _to_copy casts it on device there, and on the host otherwise.
static void CopyAcrossNeuronDevices(const at::Tensor& src, const at::Tensor& dst, bool non_blocking,
                                    const std::string& op_name) {
  TORCH_NEURONX_DISPATCH_DEBUG("[CopyAcrossNeuronDevices]", " op=", op_name,
                               " src_device=", src.device(), " src_dtype=", src.scalar_type(),
                               " dst_device=", dst.device(), " dst_dtype=", dst.scalar_type(),
                               " non_blocking=", non_blocking);
  torch_neuronx::markFallbackLogged(op_name + "[cross_device_host_bounce]");
  if (dst.numel() == 0) return;

  at::Tensor from = src;
  if (from.scalar_type() != dst.scalar_type() &&
      ToCopyCastsOnDevice(from.scalar_type(), dst.scalar_type())) {
    from = from.to(dst.scalar_type());
  }
  at::Tensor from_physical = WithoutConjNeg(from);
  const bool dense_dst = dst.is_non_overlapping_and_dense();
  // A HostCC non-default stream does not lower a device copy of a strided source.
  const bool device_restride = !IsNonDefaultStreamWithHostCC(from.device().index());
  if (device_restride && dense_dst && from.scalar_type() == dst.scalar_type() &&
      from.sizes() == dst.sizes() && from_physical.strides() != dst.strides() &&
      IsCopyMlirDtypeSupported(dst.scalar_type())) {
    // A device copy restrides faster than the host.
    auto restrided = at::empty_strided(dst.sizes(), dst.strides(), from_physical.options());
    restrided.copy_(from_physical);
    from_physical = restrided;
  }
  // Read the span of `from`. Pack a view with gaps on its device first if one
  // device copy can do it. Otherwise the host gathers from the span.
  auto from_span = StorageSpan(from_physical);
  if (device_restride && from_span.numel() > from.numel()) {
    auto packed = at::empty(from.sizes(), from_physical.options());
    const bool mlir_pack = IsCopyMlirDtypeSupported(packed.scalar_type());
    if (mlir_pack || torch_neuronx::utils::IsNkiStridedCopyEligible(from_physical, packed)) {
      if (mlir_pack) {
        packed.copy_(from_physical);
      } else {
        torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(from_physical, packed);
      }
      from_physical = packed;
      from_span = StorageSpan(packed);
    }
  }
  auto host_from_flat = at::empty({from_span.numel()}, from_physical.options().device(at::kCPU));
  torch_neuronx::utils::copy_neuron_to_cpu(from_span, host_from_flat, /*non_blocking=*/false);
  at::Tensor host_from = host_from_flat.as_strided(from.sizes(), from_physical.strides(), 0);
  if (from.is_conj()) host_from = at::_conj(host_from);
  if (from.is_neg()) host_from = at::_neg_view(host_from);

  at::Tensor dst_physical = WithoutConjNeg(dst);
  auto dst_span = StorageSpan(dst_physical);
  at::Tensor host_dst_flat;
  if (dense_dst && host_from.scalar_type() == dst.scalar_type() &&
      host_from.sizes() == dst.sizes() && host_from.strides() == dst.strides() &&
      host_from.is_conj() == dst.is_conj() && host_from.is_neg() == dst.is_neg()) {
    host_dst_flat = host_from_flat;
  } else {
    host_dst_flat = at::empty({dst_span.numel()}, dst_physical.options().device(at::kCPU));
    if (!dense_dst) {
      // The write covers the gaps of a strided dst, so start from its current bytes.
      torch_neuronx::utils::copy_neuron_to_cpu(dst_span, host_dst_flat, /*non_blocking=*/false);
    }
    at::Tensor host_dst = host_dst_flat.as_strided(dst.sizes(), dst.strides(), 0);
    if (dst.is_conj()) host_dst = at::_conj(host_dst);
    if (dst.is_neg()) host_dst = at::_neg_view(host_dst);
    host_dst.copy_(host_from);
  }
  torch_neuronx::utils::copy_cpu_to_neuron(host_dst_flat, dst_span, non_blocking);
}

// ═══════════════════════════════════════════════════════════════
//  aten::copy_ — CPU↔Neuron via NRT, Neuron→Neuron via MLIR or NRT
// ═══════════════════════════════════════════════════════════════

// Feature flag, read once. The env var is process-fixed, so when the feature is
// off this is a single cached bool test on the hot path (no getenv, no GIL).
static const bool kDynNkiEnabled = IsDynamicNkiEnabled();

// With the allow list on (unless TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST=0), only allow-listed ops
// and shape-gated ops at a gated shape can get a dynamic kernel, so every other op skips the GIL
// and the Python call.
static bool DynNkiMayHandle(const std::string& lookup_name, const std::vector<c10::IValue>& args) {
  const std::string_view name = DynNkiBaseName(lookup_name);
  if (DynNkiListHas(kDynNkiAllowList, name) || DynNkiShapeGateMayHandle(name, args) ||
      g_dyn_nki_unrestricted) {
    return true;
  }
  const char* env = std::getenv("TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST");
  return env != nullptr && std::strcmp(env, "0") == 0;
}

// Dtypes the dynamic copy/cast kernels can move: adapter_utils._SUPPORTED_DTYPES plus
// int32, which has no cast kernel but rides the strided kernel's passthrough variant.
static inline bool DynNkiCopyDtype(c10::ScalarType t) {
  return t == c10::ScalarType::BFloat16 || t == c10::ScalarType::Half ||
         t == c10::ScalarType::Float || t == c10::ScalarType::Int;
}

// Keeps the GIL off the hot path: only a strided source of a kernel-supported dtype is
// worth a Python can_handle walk. A contiguous copy_ still reaches the adapter via the
// Python impl path, so filtering it here costs no NEFF (measured: block test unchanged).
static inline bool DynNkiCopyCandidate(const at::Tensor& dst, const at::Tensor& src) {
  return DynNkiCopyDtype(dst.scalar_type()) && DynNkiCopyDtype(src.scalar_type()) &&
         !src.is_contiguous();
}

// Forward declaration — TryDynNkiDispatch is defined below, after the copy handlers.
static bool TryDynNkiDispatch(const c10::OperatorHandle& op, torch::jit::Stack* stack,
                              const std::string& lookup_name, const std::vector<c10::IValue>& args,
                              const c10::FunctionSchema& schema, const std::string& op_name);

void NeuronDispatcher::DispatchCopyImpl(const c10::OperatorHandle& op,
                                        c10::DispatchKeySet dispatch_keys, torch::jit::Stack* stack,
                                        const OpRegistration& reg) {
  // Schema: aten::copy_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)
  auto schema = op.schema();
  size_t num_args = schema.arguments().size();
  auto args = torch::jit::pop(*stack, num_args);

  auto self_tensor = args[0].toTensor();
  auto src_ivalue = args[1];
  bool non_blocking = (args.size() > 2 && !args[2].isNone()) ? args[2].toBool() : false;

  // Handle scalar src → CPU tensor
  torch::Tensor src;
  if (src_ivalue.isScalar()) {
    auto scalar = src_ivalue.toScalar();
    src = at::scalar_tensor(
              scalar, torch::TensorOptions().dtype(self_tensor.scalar_type()).device(torch::kCPU))
              .expand(self_tensor.sizes())
              .contiguous();
  } else {
    src = src_ivalue.toTensor();
  }

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] ENTER", " dst_device=", self_tensor.device(),
                               " dst_dtype=", self_tensor.scalar_type(),
                               " dst_shape=", self_tensor.sizes(), " src_device=", src.device(),
                               " src_dtype=", src.scalar_type(), " src_shape=", src.sizes(),
                               " non_blocking=", non_blocking);

  bool needs_broadcast = (self_tensor.sizes() != src.sizes());
  if (needs_broadcast) {
    TORCH_CHECK(at::is_expandable_to(src.sizes(), self_tensor.sizes()), "copy_(): source shape ",
                src.sizes(), " is not broadcastable to destination shape ", self_tensor.sizes());
  }

  // ── Empty tensor shortcircuit: validated no-op ──
  if (self_tensor.numel() == 0) {
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Self-copy shortcircuit ──
  if (IsExactSelfCopy(self_tensor, src)) {
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  bool src_is_neuron = src.is_privateuseone();
  bool dst_is_neuron = self_tensor.is_privateuseone();

  if (src_is_neuron && dst_is_neuron && src.device().index() != self_tensor.device().index()) {
    const bool async_write =
        non_blocking || IsNonDefaultStreamWithHostCC(self_tensor.device().index());
    CopyAcrossNeuronDevices(src, self_tensor, async_write, "aten::copy_");
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Dynamic-NKI pre-check ── runs first so the kernel's access pattern reads the
  // strided source directly; .contiguous() here would let the prologue bake the row count.
  if (kDynNkiEnabled && src_is_neuron && dst_is_neuron && !needs_broadcast &&
      self_tensor.is_contiguous() && self_tensor.numel() > 0 &&
      DynNkiCopyCandidate(self_tensor, src)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] dynamic-NKI pre-check", " src_shape=", src.sizes(),
                                 " src_strides=", src.strides());
    if (TryDynNkiDispatch(op, stack, "copy_", args, schema, "aten::copy_")) {
      return;
    }
  }

  // ── CPU → Neuron ──
  if (src.device().is_cpu() && dst_is_neuron) {
    // Broadcast on CPU (free and correct), then copy to Neuron
    auto cpu_src = needs_broadcast ? src.expand_as(self_tensor).contiguous() : src;
    auto cpu_prepared = CastContiguousCPU(cpu_src, self_tensor.scalar_type());
    CopyCPUIntoNeuron(cpu_prepared, self_tensor, non_blocking);
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Neuron → CPU ──
  if (src_is_neuron && self_tensor.device().is_cpu()) {
    auto src_prepared = src.is_contiguous() ? src
                                            : torch_neuronx::ops::contiguous_internal(
                                                  src, c10::MemoryFormat::Contiguous);

    // Raw D2H is valid only when the transfer itself fully implements copy_
    // semantics. Everything requiring broadcast, conversion, restriding, or
    // metadata materialization stays on the CPU-temporary fallback.
    if (CanUseDirectNeuronToCPUCopy(src, src_prepared, self_tensor)) {
      TORCH_NEURONX_DISPATCH_DEBUG(
          "[DispatchCopy] Neuron→CPU raw NRT direct", " src_dtype=", src_prepared.scalar_type(),
          " src_shape=", src_prepared.sizes(), " non_blocking=", non_blocking);
      torch_neuronx::utils::copy_neuron_to_cpu(src_prepared, self_tensor, non_blocking);
      logOperationExecuted("aten::copy_");
      torch::jit::push(*stack, self_tensor);
      return;
    }

    auto tmp_cpu = CopyNeuronToCPU(src_prepared, self_tensor.scalar_type(), /*non_blocking=*/false);
    // CPU copy_ handles broadcasting natively
    self_tensor.copy_(tmp_cpu, non_blocking);
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Neuron → Neuron ──
  //   0. Complex          — via the interleaved real view, conj/neg on device
  //   0.5. Narrow int     - same-dtype byte copy: NKI stride-S kernel or raw NRT
  //   1. MLIR pipeline    — contiguous dst, supported dtypes, default stream
  //   2. NRT on-device    — non-contiguous dst, same dtype, same shape
  //   2.5. Raw NRT N→N    — same dtype, contiguous src, non-default stream + hostCC
  //   3. NRT device cast  — supported cross-dtype copies on hostCC streams
  //   4. kHost fallback   — remaining supported cross-dtype copies
  //   5. NRT CPU bounce   — everything else
  if (src_is_neuron && dst_is_neuron) {
    // ── 0. Complex: reconcile conj/neg on device instead of on the host ──
    if (src.is_complex() && self_tensor.is_complex() &&
        TryComplexNeuronToNeuronCopy(src, self_tensor)) {
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] Neuron→Neuron complex real-view path",
                                   " dtype=", src.scalar_type(), " shape=", src.sizes(),
                                   " src_conj=", src.is_conj(), " src_neg=", src.is_neg());
      logOperationExecuted("aten::copy_");
      torch::jit::push(*stack, self_tensor);
      return;
    }

    // 0.5. MLIR rejects narrow ints, but a same-dtype copy only moves bytes.
    if (IsNarrowIntDtype(src.scalar_type()) && src.scalar_type() == self_tensor.scalar_type() &&
        !needs_broadcast && src.device().index() == self_tensor.device().index() && !src.is_neg() &&
        !self_tensor.is_neg() && !src.storage().is_alias_of(self_tensor.storage())) {
      // The NKI kernel is a NEFF, so it follows the MLIR rule for hostCC streams.
      const bool strided = !IsNonDefaultStreamWithHostCC(self_tensor.device().index()) &&
                           torch_neuronx::utils::IsNkiStridedCopyEligible(src, self_tensor);
      if (strided || (self_tensor.is_contiguous() && src.is_contiguous())) {
        if (strided) {
          torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(src, self_tensor);
        } else {
          torch_neuronx::utils::copy_neuron_to_neuron(src, self_tensor);
        }
        TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] narrow-int on device",
                                     " dtype=", src.scalar_type(), " src_strides=", src.strides(),
                                     " dst_strides=", self_tensor.strides());
        logOperationExecuted("aten::copy_");
        torch::jit::push(*stack, self_tensor);
        return;
      }
    }

    const bool is_non_default_hostcc = IsNonDefaultStreamWithHostCC(self_tensor.device().index());
    bool mlir_can_handle = self_tensor.dim() > 0 && self_tensor.is_contiguous() &&
                           IsCopyMlirPairSupported(src.scalar_type(), self_tensor.scalar_type()) &&
                           !is_non_default_hostcc;

    // ── 1. MLIR lowering pipeline (most optimal) ──
    // Mirrors Python CopyMLIRImpl.can_handle(): contiguous dst, supported
    // dtypes, on default stream (or host-cc disabled).
    if (mlir_can_handle) {
      if (needs_broadcast) {
        if (!src.is_contiguous()) {
          src = torch_neuronx::ops::contiguous_internal(src, c10::MemoryFormat::Contiguous);
        }
        src = src.expand_as(self_tensor).contiguous();
        args[1] = c10::IValue(src);
      }
      // Replace non_blocking (arg[2]) with None — it's a bool scalar that
      // PreprocessArgs would convert to a 0-dim Bool tensor on Neuron.
      // copy_lower only uses args[0] (dest) and args[1] (src).
      if (args.size() > 2) {
        args[2] = c10::IValue();
      }
      for (auto& arg : args) {
        torch::jit::push(*stack, arg);
      }
      NeuronDispatcher::DispatchImpl(op, dispatch_keys, stack, reg);
      return;
    }

    // ── 2. Non-contiguous dst: on-device stride matching via NRT ──
    if (!self_tensor.is_contiguous()) {
      // Unsupported dtype → CPU bounce (must come before on-device paths)
      if (!IsCopyMlirPairSupported(src.scalar_type(), self_tensor.scalar_type())) {
        auto tmp_cpu = CopyNeuronToCPU(src, self_tensor.scalar_type());
        if (needs_broadcast) {
          tmp_cpu = tmp_cpu.expand_as(self_tensor).contiguous();
        }
        CopyCPUIntoNeuron(tmp_cpu, self_tensor, /*non_blocking=*/false);
        logOperationExecuted("aten::copy_");
        torch::jit::push(*stack, self_tensor);
        return;
      }

      // Dtype mismatch: cast on-device (both dtypes are supported at this point)
      if (src.scalar_type() != self_tensor.scalar_type()) {
        src = src.to(self_tensor.scalar_type());
        args[1] = c10::IValue(src);
      }

      // Broadcast + non-contiguous dst → CPU bounce
      if (needs_broadcast) {
        auto tmp_cpu = CopyNeuronToCPU(src, self_tensor.scalar_type());
        tmp_cpu = tmp_cpu.expand_as(self_tensor).contiguous();
        CopyCPUIntoNeuron(tmp_cpu, self_tensor, /*non_blocking=*/false);
        logOperationExecuted("aten::copy_");
        torch::jit::push(*stack, self_tensor);
        return;
      }

      // Same dtype, same shape — route through MLIR pipeline with epilogue.
      // EnqueueXlaOperation's ProcessOutputTransformations detects non-contiguous
      // output and fuses transpose into the NEFF. No recursion risk since epilogue
      // fallback allocates a contiguous temp, not a copy_() call.
      if (torch_neuronx::IsEpilogueEnabled()) {
        // Null out non_blocking arg to avoid 0-dim Bool tensor on Neuron.
        {
          const auto& schema_args = op.schema().arguments();
          for (size_t ai = 0; ai < schema_args.size() && ai < args.size(); ++ai) {
            if (schema_args[ai].name() == "non_blocking") {
              args[ai] = c10::IValue();
              break;
            }
          }
        }
        for (auto& arg : args) torch::jit::push(*stack, arg);
        NeuronDispatcher::DispatchImpl(op, dispatch_keys, stack, reg);
        return;
      }

      // Fallback (epilogue disabled): on-device transpose + flat D2D copy via CopyToNonContiguous.
      auto src_prepared = src.is_contiguous() ? src
                                              : torch_neuronx::ops::contiguous_internal(
                                                    src, c10::MemoryFormat::Contiguous);
      torch_neuronx::utils::CopyToNonContiguous(self_tensor, src_prepared);
      logOperationExecuted("aten::copy_");
      torch::jit::push(*stack, self_tensor);
      return;
    }

    // ── 2.5. Raw NRT on-device copy (non-default stream + hostCC) ──
    // Identity copy has no fused collective, so raw NRT is safe even though
    // MLIR is gated. Predicate rejects anything byte-copy can't reproduce.
    if (is_non_default_hostcc && src.scalar_type() == self_tensor.scalar_type() &&
        IsCopyMlirDtypeSupported(src.scalar_type()) && !needs_broadcast &&
        src.device().index() == self_tensor.device().index() && !src.is_neg() && !src.is_conj() &&
        !self_tensor.is_neg() && !self_tensor.is_conj() && src.is_contiguous() &&
        !RawNrtCopyOverlaps(src, self_tensor)) {
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] Neuron→Neuron raw NRT on-device",
                                   " src_dtype=", src.scalar_type(), " src_shape=", src.sizes());
      torch_neuronx::utils::copy_neuron_to_neuron(src, self_tensor);
      logOperationExecuted("aten::copy_");
      torch::jit::push(*stack, self_tensor);
      return;
    }

    // ── 3. Raw NRT cross-dtype cast (non-default stream + hostCC) ──
    if (!needs_broadcast && CanUseNrtTensorCast(src, self_tensor, is_non_default_hostcc)) {
      TORCH_NEURONX_DISPATCH_DEBUG(
          "[DispatchCopy] Neuron→Neuron raw NRT cross-dtype cast", " src_dtype=", src.scalar_type(),
          " dst_dtype=", self_tensor.scalar_type(), " numel=", src.numel());
      RunNrtTensorCast(src, self_tensor);
      logOperationExecuted("aten::copy_");
      torch::jit::push(*stack, self_tensor);
      return;
    }

    // ── 4. kHost cross-dtype fallback ──
    if (!needs_broadcast &&
        CanUseKHostCastChain(src, self_tensor.scalar_type(), self_tensor.device().index(),
                             is_non_default_hostcc)) {
      TORCH_NEURONX_DISPATCH_DEBUG(
          "[DispatchCopy] Neuron→Neuron kHost cross-dtype chain", " src_dtype=", src.scalar_type(),
          " dst_dtype=", self_tensor.scalar_type(), " numel=", src.numel());
      if (RunKHostCastChain(src, self_tensor)) {
        logOperationExecuted("aten::copy_");
        torch::jit::push(*stack, self_tensor);
        return;
      }
      // Fall through on failure (numel==0 etc.)
    }

    // ── 5. NRT CPU bounce (least optimal) ── when MLIR, raw NRT, and the
    // kHost chain don't apply.
    bool async_write = is_non_default_hostcc;
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCopy] Neuron→Neuron NRT CPU bounce",
                                 " async_write=", async_write);
    auto tmp_cpu = CopyNeuronToCPU(src, self_tensor.scalar_type());
    if (needs_broadcast) {
      tmp_cpu = tmp_cpu.expand_as(self_tensor).contiguous();
    }
    CopyCPUIntoNeuron(tmp_cpu, self_tensor, /*non_blocking=*/async_write);
    logOperationExecuted("aten::copy_");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Unhandled case ──
  // If we reach here, the dispatch branches above have a gap.  Fail loudly
  // instead of calling cpu_fallback, which would trigger recursive copy_
  // dispatch.
  TORCH_CHECK(false, "DispatchCopy: unhandled case — src_device=", src.device(),
              " src_dtype=", src.scalar_type(), " dst_device=", self_tensor.device(),
              " dst_dtype=", self_tensor.scalar_type(), " non_blocking=", non_blocking,
              " needs_broadcast=", needs_broadcast);
}

// ═══════════════════════════════════════════════════════════════
//  aten::_to_copy — CPU↔Neuron via NRT, Neuron→Neuron via MLIR or NRT
// ═══════════════════════════════════════════════════════════════

// Defined later in this file. Reorders a tensor into channels_last layout via
// NRT strided copy (dtype-agnostic, bypasses MLIR). _to_copy reuses it for
// channels_last reformats — see the Neuron→Neuron branch below.
static torch::Tensor MakeChannelsLast(const torch::Tensor& self_tensor,
                                      c10::MemoryFormat memory_format);

void NeuronDispatcher::DispatchToCopyImpl(const c10::OperatorHandle& op,
                                          c10::DispatchKeySet dispatch_keys,
                                          torch::jit::Stack* stack, const OpRegistration& reg) {
  // Schema: aten::_to_copy(Tensor self, *, ScalarType? dtype=None,
  //           Layout? layout=None, Device? device=None,
  //           bool? pin_memory=None, bool non_blocking=False,
  //           MemoryFormat? memory_format=None) -> Tensor
  auto schema = op.schema();
  size_t num_args = schema.arguments().size();
  auto args = torch::jit::pop(*stack, num_args);

  auto self_tensor = args[0].toTensor();

  // Resolve kwargs by schema position
  c10::optional<c10::ScalarType> dtype_opt;
  c10::optional<torch::Device> device_opt;
  c10::optional<c10::MemoryFormat> memory_format_opt;
  bool non_blocking = false;

  const auto& schema_args = schema.arguments();

  for (size_t i = 1; i < args.size() && i < schema_args.size(); ++i) {
    const auto& name = schema_args[i].name();
    if (name == "dtype" && !args[i].isNone()) {
      dtype_opt = args[i].toScalarType();
    } else if (name == "device" && !args[i].isNone()) {
      device_opt = args[i].toDevice();
    } else if (name == "non_blocking" && !args[i].isNone()) {
      non_blocking = args[i].toBool();
    } else if (name == "memory_format" && !args[i].isNone()) {
      memory_format_opt = args[i].toMemoryFormat();
    }
  }

  auto target_dtype = dtype_opt.value_or(self_tensor.scalar_type());
  auto target_device = device_opt.value_or(self_tensor.device());
  bool preserve_fmt =
      !memory_format_opt.has_value() || *memory_format_opt == c10::MemoryFormat::Preserve;

  TORCH_NEURONX_DISPATCH_DEBUG(
      "[DispatchToCopy] ENTER", " src_device=", self_tensor.device(),
      " src_dtype=", self_tensor.scalar_type(), " src_shape=", self_tensor.sizes(),
      " target_device=", target_device, " target_dtype=", target_dtype,
      " non_blocking=", non_blocking, " memory_format=",
      (memory_format_opt.has_value() ? c10::toString(*memory_format_opt) : "None"));

  bool src_is_neuron = self_tensor.is_privateuseone();
  bool dst_is_neuron = (target_device.type() == c10::DeviceType::PrivateUse1);

  // ── No-op fast path ──
  // Return the tensor directly instead of cloning — _to_copy with identical
  // dtype and device is a no-op.  Matches Python to_copy.py:89-95 which
  // returns self_tensor without copying.
  // IMPORTANT: Only take this shortcut when memory_format is not requesting a
  // layout change (None or Preserve), OR the tensor is already contiguous in
  // the requested format.  If a concrete format like contiguous_format is
  // requested on a non-contiguous tensor, we must fall through so the tensor
  // is made contiguous — otherwise callers (e.g. DDP gradient bucketing in
  // FSDP+TP 2D composability) that expect contiguous data will access
  // out-of-bounds memory.
  bool no_format_change = !memory_format_opt.has_value() ||
                          *memory_format_opt == c10::MemoryFormat::Preserve ||
                          self_tensor.is_contiguous(*memory_format_opt);
  if (target_dtype == self_tensor.scalar_type() && target_device == self_tensor.device() &&
      no_format_change) {
    logOperationExecuted("aten::_to_copy");
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // ── Empty tensor shortcircuit ──
  if (self_tensor.numel() == 0) {
    auto result = torch::empty(self_tensor.sizes(),
                               torch::TensorOptions().dtype(target_dtype).device(target_device));
    logOperationExecuted("aten::_to_copy");
    torch::jit::push(*stack, result);
    return;
  }

  // ── CPU → Neuron ──
  if (self_tensor.device().is_cpu() && dst_is_neuron) {
    auto src_strides = self_tensor.strides().vec();
    auto cpu_prepared = CastContiguousCPU(self_tensor, target_dtype);
    auto dst = CopyCPUToNewNeuron(cpu_prepared, target_device, non_blocking);
    // Preserve original strides only when MemoryFormat::Preserve is requested
    // (or unset, which defaults to Preserve) — to match PyTorch _to_copy semantics.
    if (preserve_fmt && !self_tensor.is_contiguous() && dst.strides().vec() != src_strides) {
      auto strided =
          torch::empty_strided(self_tensor.sizes(), src_strides,
                               torch::TensorOptions().dtype(target_dtype).device(target_device));
      if (self_tensor.is_non_overlapping_and_dense() && IsCopyMlirDtypeSupported(target_dtype)) {
        // Dense permutation (transpose/permute/gappy-but-dense): the strided
        // dst has no aliasing, so aten::copy_ (fast device strided copy) is
        // safe. Avoids copy_strided_neuron_to_neuron's per-element fallback,
        // which is extremely slow.
        strided.copy_(dst);
      } else {
        // Overlapping strides (e.g. expand's stride-0): `strided` aliases the
        // same storage across the broadcast dim, so aten::copy_ rejects it
        // ("more than one element ... refers to a single memory location").
        // Fall back to the byte-wise per-element copy, which writes the
        // (identical) broadcast values into the aliased slots correctly.
        //
        // Dtypes the MLIR copy can't handle also take this path: redispatching
        // aten::copy_ detours them through CopyToNonContiguous's on-device
        // transpose, which calls aten::contiguous — a hard error for complex
        // under TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1 (e.g.
        // linalg_eig's CPU-fallback results copied back F-contiguous), and a
        // 32-bit downcast risk for 8-byte dtypes. The byte-wise copy never
        // redispatches and is exact for whole elements.
        torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(dst, strided);
      }
      dst = strided;
    }
    logOperationExecuted("aten::_to_copy");
    torch::jit::push(*stack, dst);
    return;
  }

  // ── Neuron → CPU ──
  if (src_is_neuron && target_device.is_cpu()) {
    auto cpu_result = CopyNeuronToCPU(self_tensor, target_dtype, non_blocking);
    // Preserve strides only when MemoryFormat::Preserve is requested (or unset)
    // — to match PyTorch _to_copy semantics.
    if (preserve_fmt && !self_tensor.is_contiguous() &&
        self_tensor.is_non_overlapping_and_dense()) {
      auto strided_out =
          torch::empty_strided(self_tensor.sizes(), self_tensor.strides(), cpu_result.options());
      strided_out.copy_(cpu_result);
      cpu_result = strided_out;
    }
    logOperationExecuted("aten::_to_copy");
    torch::jit::push(*stack, cpu_result);
    return;
  }

  // ── Neuron → Neuron ──
  //   1. MLIR pipeline   — supported dtypes, default stream (or hostCC off)
  //   2. Raw NRT N→N     — same dtype, contiguous src, non-default stream + hostCC
  //   3. NRT CPU bounce  — everything else
  if (src_is_neuron && dst_is_neuron) {
    const bool is_non_default_hostcc = IsNonDefaultStreamWithHostCC(self_tensor.device().index());
    const bool same_dtype = (target_dtype == self_tensor.scalar_type());
    const bool same_index = (self_tensor.device().index() == target_device.index());

    if (!same_index) {
      std::vector<int64_t> strides;
      if (preserve_fmt) {
        strides = self_tensor.is_non_overlapping_and_dense()
                      ? self_tensor.strides().vec()
                      : at::infer_dense_strides(self_tensor.sizes(), self_tensor.strides());
      } else {
        strides = at::empty(self_tensor.sizes(),
                            at::TensorOptions().device(at::kMeta).memory_format(*memory_format_opt))
                      .strides()
                      .vec();
      }
      auto result =
          at::empty_strided(self_tensor.sizes(), strides,
                            at::TensorOptions().dtype(target_dtype).device(target_device));
      CopyAcrossNeuronDevices(self_tensor, result, non_blocking || is_non_default_hostcc,
                              "aten::_to_copy");
      logOperationExecuted("aten::_to_copy");
      torch::jit::push(*stack, result);
      return;
    }

    // ── host-CC, non-default stream: preserved as-is ──
    // On a non-default stream with host-CC, MLIR lowering is disabled and these
    // copies have stream-specific (async) semantics. Keep the original behavior
    // verbatim and do not run it through the dtype/layout pipeline below.
    if (is_non_default_hostcc) {
      if (same_dtype && IsCopyMlirDtypeSupported(self_tensor.scalar_type()) && same_index &&
          !self_tensor.is_neg() && !self_tensor.is_conj() && self_tensor.is_contiguous()) {
        TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] Neuron→Neuron raw NRT on-device (hostCC)",
                                     " dtype=", self_tensor.scalar_type(),
                                     " src_shape=", self_tensor.sizes());
        auto dst = at::empty(self_tensor.sizes(),
                             at::TensorOptions().dtype(target_dtype).device(target_device));
        torch_neuronx::utils::copy_neuron_to_neuron(self_tensor, dst);
        logOperationExecuted("aten::_to_copy");
        torch::jit::push(*stack, dst);
        return;
      }
      if (IsNrtTensorCastEligible(self_tensor, target_dtype, target_device.index(),
                                  is_non_default_hostcc)) {
        TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] Neuron→Neuron raw NRT cross-dtype cast",
                                     " src_dtype=", self_tensor.scalar_type(),
                                     " target_dtype=", target_dtype,
                                     " numel=", self_tensor.numel());
        auto dst = at::empty(self_tensor.sizes(),
                             at::TensorOptions().dtype(target_dtype).device(target_device));
        RunNrtTensorCast(self_tensor, dst);
        logOperationExecuted("aten::_to_copy");
        torch::jit::push(*stack, dst);
        return;
      }
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] Neuron→Neuron NRT CPU bounce (hostCC async)");
      auto cpu_tmp = CopyNeuronToCPU(self_tensor, target_dtype);
      auto dst = CopyCPUToNewNeuron(cpu_tmp, target_device, /*non_blocking=*/true);
      logOperationExecuted("aten::_to_copy");
      torch::jit::push(*stack, dst);
      return;
    }

    // ── Dynamic-NKI pre-check ── same reason as DispatchCopyImpl.
    if (kDynNkiEnabled && src_is_neuron && dst_is_neuron && preserve_fmt &&
        self_tensor.numel() > 0 && DynNkiCopyDtype(target_dtype) && !self_tensor.is_contiguous()) {
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] dynamic-NKI pre-check",
                                   " src_shape=", self_tensor.sizes(),
                                   " src_strides=", self_tensor.strides());
      if (TryDynNkiDispatch(op, stack, "_to_copy", args, schema, "aten::_to_copy")) {
        return;
      }
    }

    // ── default stream: dtype (Phase 1) then layout (Phase 2) ──
    // _to_copy is two independent transforms — a dtype conversion and a
    // memory_format change. Doing dtype first, layout second.
    // UsePackedInt64(): packed mode and the native cascade both demote int64
    // casts on device via the packed view (_to_copy is a non-native op).
    const bool packed_int64 = UsePackedInt64();
    const bool is_channels_last =
        memory_format_opt.has_value() && (*memory_format_opt == c10::MemoryFormat::ChannelsLast ||
                                          *memory_format_opt == c10::MemoryFormat::ChannelsLast3d);

    // ===== Phase 1: dtype conversion → `converted` (target_dtype) =====
    // `converted` can be non-contiguous. The same-dtype passthrough keeps self's
    // layout, and the MLIR lowering keeps the ATen output layout of a permuted
    // input. Phase 2 applies the requested memory_format.
    const auto src_dt = self_tensor.scalar_type();
    const auto route = GetToCopyCastRoute(src_dt, target_dtype);
    const bool int_or_bool = route.int_or_bool;
    const bool narrow_int_narrow = route.narrow_int_narrow;
    const bool mlir_can_handle = route.mlir_can_handle;
    const bool narrow_via_int32 = narrow_int_narrow && IsNarrowInt(src_dt);
    // neuronx-cc saturates a narrowing convert that is fused with the strided-input
    // prologue for a non-dense source (expanded or sliced), so narrow from a
    // contiguous copy. Dense permuted sources narrow correctly as they are.
    const bool narrow_strided_int =
        narrow_int_narrow && int_or_bool && !self_tensor.is_non_overlapping_and_dense();
    torch::Tensor converted;
    bool converted_contiguous = true;

    if (packed_int64 && (target_dtype == c10::ScalarType::Long ||
                         self_tensor.scalar_type() == c10::ScalarType::Long)) {
      // Packed int64 — bypass MLIR (it can't carry int64)
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] N2N phase1 packed int64",
                                   " src_dtype=", self_tensor.scalar_type(),
                                   " target_dtype=", target_dtype);
      if (same_dtype) {
        // int64 → int64: no dtype change; carry self into Phase 2 (the NRT
        // layout copies there move whole 8-byte elements, preserving all bits).
        converted = self_tensor;
        converted_contiguous = self_tensor.is_contiguous();
      } else if (target_dtype == c10::ScalarType::Long && !self_tensor.is_floating_point()) {
        // integer source (≤32-bit: int8/int16/int32/bool) → int64: bring the
        // source to int32, then materialize (low word + sign extension) on
        // device. Exact because the source fits in int32.
        auto self_contig = self_tensor.is_contiguous() ? self_tensor : self_tensor.contiguous();
        auto as_int32 = (self_contig.scalar_type() == c10::ScalarType::Int)
                            ? self_contig
                            : self_contig.to(c10::ScalarType::Int);
        converted = torch_neuronx::packed_int64::materialize_from_i32(as_int32);
      } else if (target_dtype == c10::ScalarType::Int) {
        // int64 → int32: extract the low words on device (matches int64→int32
        // truncation to the low 32 bits).
        auto self_contig = self_tensor.is_contiguous() ? self_tensor : self_tensor.contiguous();
        converted = torch_neuronx::packed_int64::execution_view(self_contig);
      } else {
        // float → int64 and int64 → float/other: full-64-bit CPU bounce. Both
        // need all 64 bits — materialize's low-word + sign-extend cannot
        // represent an int64 outside int32 range (float→int64 of large values),
        // and extracting int64's low words would truncate a →float conversion.
        // Matches CPU.
        auto cpu_tmp = CopyNeuronToCPU(self_tensor, target_dtype);
        converted = CopyCPUToNewNeuron(cpu_tmp, target_device, /*non_blocking=*/false);
      }
    } else if (same_dtype) {
      // No dtype change (reached only with a real layout change). Carry self
      // into Phase 2.
      converted = self_tensor;
      converted_contiguous = self_tensor.is_contiguous();
    } else if (narrow_strided_int) {
      converted = self_tensor.contiguous().to(target_dtype);
      converted_contiguous = converted.is_contiguous();
    } else if (narrow_via_int32) {
      // int16 -> int8/uint8 and int8 <-> uint8: widen to int32, then narrow.
      // Both converts are exact or wrap like CPU.
      converted = self_tensor.to(c10::ScalarType::Int).to(target_dtype);
      converted_contiguous = converted.is_contiguous();
    } else if (mlir_can_handle) {
      // MLIR _to_copy. It ignores memory_format and returns the ATen output
      // layout, so Phase 2 applies the requested layout.
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] N2N phase1 MLIR",
                                   " src_dtype=", self_tensor.scalar_type(),
                                   " target_dtype=", target_dtype);
      for (auto& arg : args) {
        torch::jit::push(*stack, arg);
      }
      NeuronDispatcher::DispatchImpl(op, dispatch_keys, stack, reg);
      converted = torch::jit::pop(*stack).toTensor();
      converted_contiguous = converted.is_contiguous();
    } else {
      // CPU bounce (fp64, complex128, other unsupported dtype conversions).
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] N2N phase1 CPU bounce",
                                   " src_dtype=", self_tensor.scalar_type(),
                                   " target_dtype=", target_dtype);
      auto cpu_tmp = CopyNeuronToCPU(self_tensor, target_dtype);
      converted = CopyCPUToNewNeuron(cpu_tmp, target_device, /*non_blocking=*/false);
    }

    // ===== Phase 2: layout (memory_format) =====
    // One place handles every layout; the copies are dtype-agnostic whole-
    // element NRT moves (byte-safe for int64/float64's 8-byte storage too).
    torch::Tensor result;
    if (is_channels_last) {
      result = MakeChannelsLast(converted, *memory_format_opt);
    } else if (preserve_fmt && !self_tensor.is_contiguous()) {
      // Preserve: replay the dim order of the source. Reached only with a dtype
      // change. The top of the function handles a same-dtype Preserve.
      //
      // infer_dense_strides is the ATen rule for Preserve. It gives the strides
      // of the source when the source is dense. It densifies the dim order when
      // the source is a strided view of a bigger buffer. A plain replay of the
      // strides of the source is wrong in the second case.
      auto preserved = at::infer_dense_strides(self_tensor.sizes(), self_tensor.strides());
      if (converted.sizes().equals(self_tensor.sizes()) && converted.strides().equals(preserved)) {
        // Phase 1 already gives this layout for a permuted input. Skip the copy.
        TORCH_NEURONX_DISPATCH_DEBUG("[DispatchToCopy] N2N phase2 preserve already applied",
                                     " strides=", converted.strides());
        result = converted;
      } else {
        result = torch::empty_strided(self_tensor.sizes(), preserved, converted.options());
        if (IsCopyMlirDtypeSupported(result.scalar_type())) {
          result.copy_(converted);
        } else {
          // Unsupported dtype (complex, 8-byte): byte-wise copy. The aten::copy_
          // redispatch would detour through CopyToNonContiguous / aten::contiguous
          // (hard error for complex when fallback is restricted; downcast risk
          // for 8-byte dtypes). See the CPU to Neuron strided branch above.
          torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(converted, result);
        }
      }
    } else if (!converted_contiguous) {
      // contiguous_format requested but `converted` is the non-contiguous
      // same-dtype passthrough → materialize contiguous.
      result = at::empty(self_tensor.sizes(),
                         at::TensorOptions().dtype(target_dtype).device(target_device));
      if (IsCopyMlirDtypeSupported(result.scalar_type())) {
        result.copy_(converted);
      } else {
        // Unsupported dtype: byte-wise copy — see above.
        torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(converted, result);
      }
    } else {
      result = converted;
    }

    logOperationExecuted("aten::_to_copy");
    torch::jit::push(*stack, result);
    return;
  }

  // ── Unhandled case ──
  // If we reach here, the dispatch branches above have a gap.  Fail loudly
  // instead of calling cpu_fallback, which would trigger recursive _to_copy
  // dispatch.
  TORCH_CHECK(false, "DispatchToCopy: unhandled case — src_device=", self_tensor.device(),
              " src_dtype=", self_tensor.scalar_type(), " target_device=", target_device,
              " target_dtype=", target_dtype, " non_blocking=", non_blocking);
}

// ═══════════════════════════════════════════════════════════════
//  aten::_foreach_copy_
// ═══════════════════════════════════════════════════════════════

/// Dtype the fused list kernel can express.
///
/// Wider than IsCopyMlirDtypeSupported, which describes what aten::copy_'s own
/// lowering handles. The list kernel is a clone or a cast, and the compiler takes
/// those for the narrow integer types copy_'s specialised path does not. Using
/// copy_'s predicate here sent uint8 lists pair by pair into copy_'s CPU bounce:
/// measured at 1167us against 249us for the single kernel, on 20 x 4096 uint8.
static bool IsForeachCopyKernelDtype(c10::ScalarType dt) {
  switch (dt) {
    case c10::ScalarType::Float:
    case c10::ScalarType::Half:
    case c10::ScalarType::BFloat16:
    case c10::ScalarType::Int:
    case c10::ScalarType::Short:
    case c10::ScalarType::Char:
    case c10::ScalarType::Byte:
    case c10::ScalarType::Bool:
      return true;
    case c10::ScalarType::Long:
      return IsNativeInt64Enabled();
    default:
      return false;  // float64, complex, uint16/32/64, and anything new
  }
}

/// True when every dst/src pair has the same sizes.
///
/// aten::copy_ broadcasts src into dst, so dst's shape wins. Neither of the batch
/// routes does that: the kernel clones the source, giving it src's shape, and a
/// coalesced span copies elementwise across the whole buffer. Pairs that differ
/// in shape therefore have to go one at a time, where copy_ broadcasts properly.
static bool PairShapesMatch(const c10::List<at::Tensor>& dsts, const c10::List<at::Tensor>& srcs) {
  if (dsts.size() != srcs.size()) return false;
  for (size_t i = 0; i < dsts.size(); ++i) {
    at::Tensor d = dsts[i];
    at::Tensor s = srcs[i];
    if (!d.defined() || !s.defined() || d.sizes() != s.sizes()) return false;
  }
  return true;
}

void NeuronDispatcher::DispatchForeachCopyImpl(const c10::OperatorHandle& op,
                                               c10::DispatchKeySet dispatch_keys,
                                               torch::jit::Stack* stack,
                                               const OpRegistration& reg) {
  // Schema: aten::_foreach_copy_(Tensor(a!)[] self, Tensor[] src,
  //                              bool non_blocking=False) -> ()
  //
  // _foreach_copy_ is a batch of aten::copy_, and one kernel copying every src
  // into its dst is correct whatever those tensors look like in memory. So the
  // whole list goes on the ordinary cached path whenever every pair is something
  // that kernel can express, and pair by pair into aten::copy_ when it is not.
  //
  // All of the routing has to happen here, ahead of the cache lookup, because it
  // turns on things a cached entry cannot carry: the current stream and storage
  // adjacency are not part of the cache key, and the Python factory that would
  // otherwise decide runs only on a cache miss, so its decision would be
  // replayed on calls it never saw.
  auto schema = op.schema();
  auto args = torch::jit::pop(*stack, schema.arguments().size());

  auto self_list = args[0].toTensorList();
  auto src_list = args[1].toTensorList();
  const size_t n = self_list.size();

  // ATen's own checks, which this handler now gates on their behalf. Without them
  // an empty call and a length mismatch both succeed quietly where CPU raises.
  TORCH_CHECK(n > 0, "Tensor list must have at least one tensor.");
  TORCH_CHECK(n == src_list.size(), "Tensor lists must have the same number of tensors, got ", n,
              " and ", src_list.size());

  const bool non_blocking = (args.size() > 2 && !args[2].isNone()) ? args[2].toBool() : false;

  // ── Coalesce, when both sides tile one storage ──
  // Copying dst[i] <- src[i] over lists that are each adjacent 1-D views of one
  // buffer touches exactly the bytes of the combined span, in order, so the
  // whole list is one copy. This is the FSDP all-gather copy-in.
  //
  // This sits ahead of the stream rule below on purpose, because coalescing wins
  // on either side of it: on the default stream it is one MLIR kernel instead of
  // N, and on a non-default stream, where MLIR is gated, it is one DMA instead
  // of N.
  //
  // A second reason this cannot move into the Python factory: as_strided
  // synthesizes a tensor with no counterpart among the raw arguments, so the
  // kernel's recorded input indices could not be replayed on a cache hit.
  if (n > 0 && n == src_list.size()) {
    at::Tensor dst_flat = CoalesceAdjacentViews(self_list);
    at::Tensor src_flat = CoalesceAdjacentViews(src_list);
    // PairShapesMatch is asked last: it walks the list, and by this point both
    // sides have already tiled, so it only runs when a coalesce is otherwise on.
    // Equal totals are not enough — dsts of 4+4 and srcs of 2+6 tile the same
    // span while the pairwise copies would reject the shapes outright.
    if (dst_flat.defined() && src_flat.defined() && dst_flat.numel() == src_flat.numel() &&
        !RawNrtCopyOverlaps(src_flat, dst_flat) && PairShapesMatch(self_list, src_list)) {
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchForeachCopy] coalesced ", n,
                                   " pairs into one copy of ", dst_flat.numel(), " elements");
      dst_flat.copy_(src_flat, non_blocking);
      logOperationExecuted("aten::_foreach_copy_");
      return;
    }
  }

  // Eligible for the single fused kernel: matching lengths, and every pair a
  // same-device Neuron pair in a dtype the copy lowering supports.
  //
  // A neg or conj tensor is excluded: it carries the sign or conjugation as a
  // flag rather than in memory, and the compiled kernel reads memory, so it
  // would copy unnegated values. aten::copy_ materializes the flag on its way
  // through, which is why those pairs go one at a time below. Shapes must match
  // for the same reason: the kernel clones the source and so produces src's
  // shape, where copy_ broadcasts src into dst and dst's shape wins.
  bool one_kernel = n > 0 && n == src_list.size();
  for (size_t i = 0; i < n && one_kernel; ++i) {
    at::Tensor dst = self_list[i];
    at::Tensor src = src_list[i];
    one_kernel = dst.defined() && src.defined() && dst.device() == src.device() &&
                 dst.is_privateuseone() && dst.sizes() == src.sizes() &&
                 IsForeachCopyKernelDtype(dst.scalar_type()) &&
                 IsForeachCopyKernelDtype(src.scalar_type()) && !src.is_neg() && !src.is_conj() &&
                 !dst.is_neg() && !dst.is_conj();
  }
  // Aliased lists go pair by pair. ATen copies in list order, so a write can be
  // seen by a later read: _foreach_copy_([x, y], [y, x]) leaves both holding y. The
  // fused kernel gets both buffers with no declared aliasing relationship, so the
  // order of its reads and writes is the compiler's choice and it may swap them
  // instead. The pair route keeps ATen's ordering.
  //
  // A destination may overlap its own source, which is just that pair's copy, but
  // nothing else. RawNrtCopyOverlaps compares buffer identity before it computes
  // ranges, so for a list of separate allocations each call here is one pointer
  // comparison, and a list tiling one buffer is judged on ranges and stays eligible.
  //
  // Overlap requires a shared storage, so if every storage below is distinct no pair
  // can overlap and the walk has nothing to find.
  bool storages_all_distinct = true;
  {
    std::unordered_set<const void*> seen;
    seen.reserve(2 * n);
    for (size_t i = 0; i < n && storages_all_distinct; ++i) {
      for (const at::Tensor& t : {at::Tensor(self_list[i]), at::Tensor(src_list[i])}) {
        if (!t.defined() || !t.has_storage()) continue;
        if (!seen.insert(t.storage().data()).second) storages_all_distinct = false;
      }
    }
  }
  for (size_t i = 0; i < n && one_kernel && !storages_all_distinct; ++i) {
    at::Tensor dst = self_list[i];
    for (size_t j = 0; j < n && one_kernel; ++j) {
      if (i != j && RawNrtCopyOverlaps(dst, at::Tensor(src_list[j]))) one_kernel = false;
      if (j > i && RawNrtCopyOverlaps(dst, at::Tensor(self_list[j]))) one_kernel = false;
    }
  }

  // MLIR must not run on a non-default stream while host collectives are
  // enabled — the rule aten::copy_ follows.
  if (one_kernel && IsNonDefaultStreamWithHostCC(at::Tensor(self_list[0]).device().index())) {
    one_kernel = false;
  }

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchForeachCopy] n=", n, " one_kernel=", one_kernel);

  if (one_kernel) {
    for (auto& arg : args) torch::jit::push(*stack, arg);
    NeuronDispatcher::DispatchImpl(op, dispatch_keys, stack, reg);
    return;
  }

  for (size_t i = 0; i < n; ++i) {
    at::Tensor dst = self_list[i];
    at::Tensor src = src_list[i];
    if (!dst.defined() || !src.defined()) continue;
    // Empty pairs are deliberately not skipped. DispatchCopyImpl checks
    // broadcastability *before* its own zero-element short-circuit, so handing the
    // pair over keeps the error CPU raises for shapes that do not broadcast even
    // though both sides are empty: a (0,2) dst against a (0,3) src has no elements
    // either side, yet 3 does not stretch to 2. Any skip written here would have to
    // repeat that check to stay in parity, so let copy_ own it.
    dst.copy_(src, non_blocking);
  }
  logOperationExecuted("aten::_foreach_copy_");
}

// ═══════════════════════════════════════════════════════════════
//  Dynamic-NKI pre-check
// ═══════════════════════════════════════════════════════════════

// When the feature is enabled and a registered dynamic kernel can_handle this
// op, Python compiles-once + executes the NEFF at the actual runtime shape and
// pushes the result onto the stack; returns true (op handled). Otherwise returns
// false and the caller proceeds with the standard lower/compile/execute path.
//
// Called from the boxed-dispatch entry points (DispatchImpl for
// mm/scatter/silu/add/mul; DispatchIndexImpl for index)
//
// The Python entry fn is imported once and cached as a leaked py::object* to
// avoid a destructor during interpreter finalization. Acquires the GIL.
static bool TryDynNkiDispatch(const c10::OperatorHandle& op, torch::jit::Stack* stack,
                              const std::string& lookup_name, const std::vector<c10::IValue>& args,
                              const c10::FunctionSchema& schema, const std::string& op_name) {
  if (!kDynNkiEnabled || !DynNkiMayHandle(lookup_name, args)) {
    return false;
  }
  py::gil_scoped_acquire gil;
  static py::object* entry_fn = new py::object(
      py::module_::import("torch_neuronx.python_ops.torch_mlir.ops.dynamic_kernels.dispatch_entry")
          .attr("try_dynamic_nki_dispatch"));
  auto py = IValuesToPyArgsKwargs(args, schema);
  try {
    // entry fn: (op_name, args_tuple, kwargs_dict). Returns result tensor/tuple or None.
    py::object handled = (*entry_fn)(lookup_name, py.args, py.kwargs);
    if (handled.is_none()) {
      return false;  // op not handled by a dynamic kernel -> standard path
    }
    std::vector<torch::Tensor> outputs;
    if (py::isinstance<py::tuple>(handled) || py::isinstance<py::list>(handled)) {
      for (auto item : handled) {
        outputs.push_back(py::cast<torch::Tensor>(item));
      }
    } else {
      outputs.push_back(py::cast<torch::Tensor>(handled));
    }
    PushOutputsToStack(stack, outputs, schema);
    logOperationExecuted(op_name);
    return true;
  } catch (const py::error_already_set& e) {
    if (e.matches(PyExc_TypeError) || e.matches(PyExc_ValueError) || e.matches(PyExc_IndexError) ||
        kFallbackOnlyForUnimplemented) {
      throw;
    }
    TORCH_NEURONX_WARN("[TryDynNkiDispatch] dynamic NKI dispatch failed for op=", op_name, ": ",
                       e.what(), " — falling back to standard lowering");
    return false;
  }
}

// Calls reg.broadcast_fn when a tensor argument has a broadcast dim, before
// PreprocessArgs makes it dense. Returns true when the callback handled the op.
static bool TryBroadcastDispatch(torch::jit::Stack* stack, const std::vector<c10::IValue>& args,
                                 const c10::FunctionSchema& schema, const OpRegistration& reg,
                                 const std::string& op_name) {
  if (reg.broadcast_fn.is_none() || schema.is_mutable()) {
    return false;
  }
  bool has_broadcast = false;
  for (const auto& a : args) {
    if (!a.isTensor() || !a.toTensor().defined()) continue;
    const auto& t = a.toTensor();
    for (int64_t d = 0; d < t.dim() && !has_broadcast; ++d) {
      has_broadcast = t.stride(d) == 0 && t.size(d) > 1;
    }
    if (has_broadcast) break;
  }
  if (!has_broadcast) {
    return false;
  }
  py::gil_scoped_acquire gil;
  auto py = IValuesToPyArgsKwargs(args, schema);
  py::object result = reg.broadcast_fn(*py.args, **py.kwargs);
  if (result.is_none()) {
    return false;
  }
  PushOutputsToStack(stack, {py::cast<torch::Tensor>(result)}, schema);
  logOperationExecuted(op_name);
  return true;
}

// ═══════════════════════════════════════════════════════════════
//  Main Dispatch Pipeline
// ═══════════════════════════════════════════════════════════════

// True when the Tensor[] arguments hold tensors on more than one device, so the
// call cannot run as one Neuron kernel.
//
// A CPU 0-dim tensor in a list the op only reads is a scalar operand when another
// list holds a tensor on another device at the same position (the i-th elements
// of a foreach op's lists go together): the dispatch path moves it to that device,
// as CPU and CUDA do, so it does not count. Anywhere else it is a real CPU input or
// destination and counts: with no partner (torch._foreach_mul([n, torch.tensor(3.)],
// 2.) has a CPU result, torch.stack([n, torch.tensor(1.)]) a CPU input), with a CPU
// partner, or in a list the op writes.
static bool TensorListsSpanDevices(const c10::FunctionSchema& schema,
                                   const std::vector<c10::IValue>& args) {
  struct List {
    c10::List<at::Tensor> tensors;
    bool written;
  };
  std::vector<List> lists;
  for (size_t i = 0; i < args.size(); ++i) {
    if (!args[i].isTensorList()) continue;
    const auto* alias = schema.arguments()[i].alias_info();
    lists.push_back({args[i].toTensorList(), alias != nullptr && alias->isWrite()});
  }
  auto partner_on_other_device = [&lists](const List& own, size_t pos) {
    for (const List& other : lists) {
      if (&other == &own || pos >= other.tensors.size()) continue;
      const at::Tensor t = other.tensors[pos];
      if (t.defined() && !t.device().is_cpu()) return true;
    }
    return false;
  };
  c10::optional<c10::Device> device;
  for (const List& list : lists) {
    for (size_t pos = 0; pos < list.tensors.size(); ++pos) {
      const at::Tensor t = list.tensors[pos];
      if (!t.defined()) continue;
      if (!list.written && t.device().is_cpu() && t.dim() == 0 &&
          partner_on_other_device(list, pos)) {
        continue;  // a scalar operand
      }
      if (!device) {
        device = t.device();
      } else if (t.device() != *device) {
        return true;
      }
    }
  }
  return false;
}

// True for an op whose Tensor[] arguments may span devices and that has a
// per-tensor slow path for that case: a CompositeExplicitAutograd kernel, a
// Tensor[] argument, and no Tensor[] out= argument. Fixed per op, so RegisterOp
// computes it once. An out= list is left to the regular path, which raises when it
// spans devices: the slow path would copy into each out tensor without a device
// check (the CompositeExplicitAutograd .out wrappers only copy_).
static bool HasMixedDeviceSlowPath(const std::string& op_name) {
  const std::string qualified = op_name.rfind("aten::", 0) == 0 ? op_name : "aten::" + op_name;
  const auto dot = qualified.find('.');
  const std::string name = qualified.substr(0, dot);
  const std::string overload = dot == std::string::npos ? "" : qualified.substr(dot + 1);
  const auto op = c10::Dispatcher::singleton().findSchema({name, overload});
  if (!op || !op->hasKernelForDispatchKey(c10::DispatchKey::CompositeExplicitAutograd)) {
    return false;
  }
  bool has_list = false;
  for (const auto& arg : op->schema().arguments()) {
    if (!arg.type()->isSubtypeOf(*c10::ListType::ofTensors())) continue;
    has_list = true;
    if (arg.kwarg_only() && arg.alias_info() && arg.alias_info()->isWrite()) return false;
  }
  return has_list;
}

void NeuronDispatcher::DispatchImpl(const c10::OperatorHandle& op,
                                    c10::DispatchKeySet dispatch_keys, torch::jit::Stack* stack,
                                    const OpRegistration& reg) {
  auto op_name = c10::toString(op.schema().operator_name());
  std::string lookup_name = op_name;
  if (lookup_name.rfind("aten::", 0) == 0) {
    lookup_name = lookup_name.substr(6);
  }

  auto& dispatcher = NeuronDispatcher::Instance();

  TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] ENTER", " op=", op_name,
                               " lookup=", lookup_name);

  auto schema = op.schema();
  auto arguments = schema.arguments();
  size_t num_args = arguments.size();
  auto args = torch::jit::pop(*stack, num_args);

  TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] popped args", " op=", op_name,
                               " num_args=", num_args, " has_lower=", !reg.lower_func.is_none());

  // A Tensor[] argument that spans devices cannot run as one Neuron kernel. When the
  // op has a CompositeExplicitAutograd kernel (every foreach op does: it is the
  // per-tensor slow path CUDA falls back to for such lists), run that kernel: it
  // calls the regular op per element, which dispatches by that element's device.
  // This applies to any op with such a kernel, not only foreach. An op without one
  // (the fused optimizers, cat) continues below and raises a device error, though
  // not always CUDA's message.
  if (reg.has_mixed_device_slow_path && TensorListsSpanDevices(schema, args)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] Tensor[] spans devices, running ",
                                 "the CompositeExplicitAutograd kernel per element",
                                 " op=", op_name);
    logOperationExecuted(op_name + "[mixed_device_slow_path]");
    for (auto& a : args) stack->push_back(std::move(a));
    op.callBoxedForDispatchKey(c10::DispatchKey::CompositeExplicitAutograd, *stack);
    return;
  }

  {
    // A python-number operand arrives as a wrapped-number float64 0-dim tensor.
    // Neuron mis-infers the output dtype (picks up float64) UNLESS a dim>0
    // floating tensor operand anchors it: ones(4,half)+1.0 already yields half,
    // but a 0-dim half tensor + 1.0, or an int/bool tensor + 1.0, wrongly yields
    // float64. So rewrite a wrapped float64 0-dim scalar to the correct weak
    // dtype ONLY when there is no dim>0 floating tensor operand; when one is
    // present, leave the scalar alone -- Neuron already infers correctly and
    // narrowing the scalar to that dtype would overflow (half(70000)=inf) or
    // lose precision (bf16 x/d != x*(1/d)). The target is the widest standard
    // floating operand dtype (a 0-dim half stays half), else Float (int/bool ->
    // default float32). Only standard floats {Double,Float,Half,BFloat16} feed
    // promoteTypes -- never uint16/uint32/uint64/float8 (they throw
    // "Unsupported ScalarType").
    bool has_wrapped_double = false;
    bool has_multidim_float = false;
    c10::optional<c10::ScalarType> float_operand_dtype;
    for (const auto& a : args) {
      if (!a.isTensor()) continue;
      const auto& t = a.toTensor();
      if (!t.defined()) continue;
      if (t.unsafeGetTensorImpl()->is_wrapped_number()) {
        if (t.dim() == 0 && t.scalar_type() == c10::ScalarType::Double) {
          has_wrapped_double = true;
        }
        continue;
      }
      const auto st = t.scalar_type();
      if (st == c10::ScalarType::Double || st == c10::ScalarType::Float ||
          st == c10::ScalarType::Half || st == c10::ScalarType::BFloat16) {
        if (t.dim() > 0) has_multidim_float = true;
        float_operand_dtype =
            float_operand_dtype ? c10::promoteTypes(*float_operand_dtype, st) : st;
      } else if (c10::isFloatingType(st)) {
        if (t.dim() > 0) has_multidim_float = true;
      }
    }
    if (has_wrapped_double && !has_multidim_float) {
      // No float tensor operand: a weak float scalar promotes to the default
      // dtype (torch.get_default_dtype()), matching CPU. Neuron has no float64,
      // so a float64 default still materializes as float32.
      c10::ScalarType neuron_default_st = c10::typeMetaToScalarType(at::get_default_dtype());
      if (neuron_default_st == c10::ScalarType::Double) neuron_default_st = c10::ScalarType::Float;
      c10::ScalarType weak_dtype = float_operand_dtype ? *float_operand_dtype : neuron_default_st;
      if (weak_dtype != c10::ScalarType::Double) {
        for (auto& a : args) {
          if (!a.isTensor()) continue;
          const auto& t = a.toTensor();
          if (t.defined() && t.dim() == 0 && t.scalar_type() == c10::ScalarType::Double &&
              t.unsafeGetTensorImpl()->is_wrapped_number()) {
            a = c10::IValue(t.to(weak_dtype));
          }
        }
      }
    }
  }

  // Empty tensors (numel()==0) cannot be compiled by the Neuron compiler.
  if (TryHandleEmptyTensors(op, stack, args, schema, op_name, reg)) {
    return;
  }

  // Dynamic-NKI pre-check. Runs before the lower_func TORCH_CHECK below because
  // the dynamic path has no lower_func. No-op (single bool test) when off.
  if (TryDynNkiDispatch(op, stack, lookup_name, args, schema, op_name)) {
    return;
  }

  if (TryBroadcastDispatch(stack, args, schema, reg, op_name)) {
    return;
  }

  // Complex dtype routing:
  //   1. use a verified native lowering when one exists;
  //   2. otherwise try structural/general decomposition;
  //   3. otherwise raise under strict mode or fall back to CPU.
  if (HasComplexInput(args) && !HasNativeComplexLowering(lookup_name)) {
    if (TryDispatchStructuralComplexOp(lookup_name, args, stack, op_name)) {
      return;
    }
    if (ShouldUseComplexDecomposition(lookup_name, !reg.lower_func.is_none())) {
      std::string decomp_cache_key = GenerateCacheKey(lookup_name, schema, args, reg);
      decomp_cache_key += ":complex_decomp";
      DispatchWithCasting(op, dispatch_keys, stack, args, schema, reg, dispatcher, op_name,
                          decomp_cache_key, false, true);
      return;
    }

    if (kFallbackOnlyForUnimplemented && HasComplexNonOutputInput(args, schema)) {
      RaiseComplexFallbackDisabled(op_name);
    }

    TORCH_NEURONX_DISPATCH_DEBUG(
        "[NeuronDispatcher::Dispatch] complex input not in allowlist → CPU fallback",
        " op=", op_name);
    for (auto& arg : args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    torch_neuronx::markFallbackLogged(op_name);
    return;
  }

  TORCH_CHECK(!reg.lower_func.is_none(), "NeuronDispatcher: operation '", op_name,
              "' was registered without a "
              "lower_func. Every op must have a C++ lowering path.");

  // ── 1. Strong int64 → CPU fallback ──
  // ShouldCpuFallback returns true when:
  //   - The op is UNSUPPORTED (e.g. matmul/conv on int64 would produce garbage), or
  //   - The active Int64Mode steers this op away from Neuron — namely
  //     native_strict, where any non-native op runs on CPU. (packed and
  //     cpu_bounce never force a whole-op CPU fallback.)
  // A wrapped int64 is a weak Python scalar adapter, not a strong int64
  // operand. Defer it to DispatchWithCasting so Meta can resolve its semantic
  // dtype first; an unresolved wrapped scalar still takes the later fallback.
  if (ShouldCpuFallback(op_name)) {
    bool has_int64_input = false;
    ForEachTensor(args, [&](const at::Tensor& t) {
      if (t.scalar_type() == c10::ScalarType::Long &&
          !t.unsafeGetTensorImpl()->is_wrapped_number()) {
        has_int64_input = true;
      }
    });
    if (has_int64_input) {
      TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] int64 → CPU fallback",
                                   " op=", op_name);
      torch_neuronx::markFallbackLogged(op_name);
      for (auto& arg : args) torch::jit::push(*stack, arg);
      at::native::cpu_fallback(op, stack);
      return;
    }
  }

  // Dispatch benchmark measurement starts here, not at function entry, so the CPU
  // fallbacks and early returns above record nothing and their ops land in the CSV as
  // no_dispatch. Excluded from the measurement: the two op-name strings, the arg pop
  // and the early-out checks. DispatchScalarTensor and the two SDPA entry points do
  // start at entry, so dispatch_us reads a little higher for those 3 ops of 532.
  // TODO: align the four by starting at entry and cancelling on each early return
  // above. That also changes what the complex path and a throwing lower_func check
  // record, so it needs its own testing.
  TORCH_NEURONX_TIMED_SECTION("Dispatch.Total");

  // ── 2. Generate cache key on RAW args (before any downcast) ──
  std::string cache_key = GenerateCacheKey(lookup_name, schema, args, reg);
  TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] cache_key", " op=", op_name,
                               " cache_key=", cache_key);

  // ── 3. Dispatch with casting ──
  // Dtype inference is unified into the lowering step: on cache miss,
  // lower_func receives both downcasted and original args, and the
  // LoweringResult contains inferred_output_dtypes for upcasting.
  DispatchWithCasting(op, dispatch_keys, stack, args, schema, reg, dispatcher, op_name, cache_key);
}

// ═══════════════════════════════════════════════════════════════
//  MakeChannelsLast — NRT strided copy into channels_last layout
// ═══════════════════════════════════════════════════════════════

/// Reorder a tensor to channels_last (or channels_last_3d) layout on-device
/// using NRT strided copy.  Works for any input layout — broadcast, transposed,
/// sliced, etc. — without MLIR compilation.
static torch::Tensor MakeChannelsLast(const torch::Tensor& self_tensor,
                                      c10::MemoryFormat memory_format) {
  auto src = self_tensor;

  // Materialize broadcast sources (stride=0) to avoid O(numel) element-by-element
  // NRT copy calls.  The strided-copy helper recurses per element when a stride is 0.
  for (auto s : src.strides()) {
    if (s == 0) {
      src = src.clone();
      break;
    }
  }

  auto output = torch::empty_like(src, src.options().memory_format(memory_format));
  torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(src, output);
  return output;
}

// ═══════════════════════════════════════════════════════════════
//  aten::contiguous — prologue-driven: the identity kernel just
//  clones, and ProcessInputTransformations handles all non-contiguous
//  patterns (broadcast, transpose, slice, compound).
//
//  No recursion risk: ProcessInputTransformations uses NRT strided
//  copy (not contiguous_internal) for unsupported patterns, so it
//  never re-enters the dispatch pipeline.
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchContiguousImpl(const c10::OperatorHandle& op,
                                              c10::DispatchKeySet dispatch_keys,
                                              torch::jit::Stack* stack, const OpRegistration& reg) {
  auto op_name = c10::toString(op.schema().operator_name());
  std::string lookup_name = op_name;
  if (lookup_name.rfind("aten::", 0) == 0) {
    lookup_name = lookup_name.substr(6);
  }

  auto& dispatcher = NeuronDispatcher::Instance();

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] ENTER", " op=", op_name);

  auto schema = op.schema();
  auto args = torch::jit::pop(*stack, schema.arguments().size());

  if (TryHandleEmptyTensors(op, stack, args, schema, op_name, reg)) {
    return;
  }

  auto self_tensor = args[0].toTensor();
  auto memory_format = c10::MemoryFormat::Contiguous;
  if (args.size() > 1 && args[1].isInt()) {
    memory_format = static_cast<c10::MemoryFormat>(args[1].toInt());
  }

  // Fast exit: already contiguous in the requested format.
  if (self_tensor.is_contiguous(memory_format)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] already contiguous — returning as-is",
                                 " op=", op_name);
    torch::jit::push(*stack, self_tensor);
    return;
  }

  // Complex default-format contiguous can preserve real/imag pairs through an
  // interleaved real view. Unsupported complex layouts retain CPU fallback.
  // Complex: `contiguous` is an allocate-and-copy, and TryComplexNeuronToNeuronCopy
  // reconciles the conj/neg bits on device, so route through it instead of the host —
  // this is the op ATen's Conjugate key materializes a non-contiguous conjugated view
  // through, as in `index_select(x.t().conj(), ...)`. Gated on copy_'s own real-lane
  // dtype check: this branch sits above kFallbackOnlyForUnimplemented, so a dtype
  // copy_ declines would otherwise reach the host bounce with the policy skipped.
  // channels_last stays on the fallback below, which the real copy cannot express.
  if (self_tensor.is_complex() && memory_format == c10::MemoryFormat::Contiguous &&
      IsSupportedDtype(c10::toRealValueType(self_tensor.scalar_type()))) {
    auto dst = at::empty(
        self_tensor.sizes(),
        at::TensorOptions().dtype(self_tensor.scalar_type()).device(self_tensor.device()));
    dst.copy_(self_tensor);
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] complex via copy_", " op=", op_name,
                                 " dtype=", self_tensor.scalar_type(),
                                 " is_conj=", self_tensor.is_conj());
    logOperationExecuted(op_name);
    torch::jit::push(*stack, dst);
    return;
  }

  // Complex dtypes: fall back to CPU
  if (HasComplexInput(args)) {
    if (TryDispatchStructuralComplexOp(lookup_name, args, stack, op_name)) {
      return;
    }
    if (kFallbackOnlyForUnimplemented && HasComplexNonOutputInput(args, schema)) {
      RaiseComplexFallbackDisabled(op_name);
    }
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] complex dtype → CPU fallback",
                                 " op=", op_name);
    for (auto& arg : args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    logOperationExecuted(op_name);
    return;
  }

  // Channels-last: use NRT strided copy for all cases (any input layout →
  // channels_last output).  The prologue/MLIR pipeline doesn't handle
  // channels_last output strides.
  bool is_channels_last = (memory_format == c10::MemoryFormat::ChannelsLast ||
                           memory_format == c10::MemoryFormat::ChannelsLast3d);
  if (is_channels_last) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] channels_last via NRT strided copy",
                                 " op=", op_name);
    auto output = MakeChannelsLast(self_tensor, memory_format);
    logOperationExecuted(op_name);
    torch::jit::push(*stack, output);
    return;
  }

  if (reg.lower_func.is_none()) {
    TORCH_CHECK(false, "[DispatchContiguous] op '", op_name,
                "' registered without lower_func — this should not happen");
  }

  // CPU-roundtrip contiguify for dtypes with no on-device contiguify:
  const auto self_dt = self_tensor.scalar_type();
  // int64 contiguify. The prologue can't contiguify a non-contiguous int64: it
  // would emit an i64 strided-copy module that can't connect to the packed
  // int32[..., 2] NEFF parameter (the i64↔i32x2 boundary mismatch). When int64
  // runs on-device (packed / native cascade), contiguify the int32[..., 2]
  // *physical view* here instead — the same on-device mechanism NeuronSafeCast
  // uses. contiguous_internal on the int32 view can't recurse into this branch
  // (int32 is a supported dtype), and the [low, high] pairs are value-preserving
  // so logical_view of the result equals self.contiguous(). PreprocessArgs routes
  // non-contiguous operands of general ops through here via t.contiguous().
  if (self_dt == c10::ScalarType::Long && UsePackedInt64()) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] on-device packed-int64 contiguify",
                                 " op=", op_name);
    auto phys = torch_neuronx::packed_int64::physical_view(self_tensor);  // int32[..., 2], strided
    auto phys_contig = torch_neuronx::ops::contiguous_internal(phys, c10::MemoryFormat::Contiguous);
    auto result = torch_neuronx::packed_int64::logical_view(phys_contig);  // int64, contiguous
    logOperationExecuted(op_name);
    torch::jit::push(*stack, result);
    return;
  }
  if (IsNarrowIntDtype(self_dt) && memory_format == c10::MemoryFormat::Contiguous) {
    auto output = at::empty(self_tensor.sizes(), self_tensor.options());
    if (torch_neuronx::utils::IsNkiStridedCopyEligible(self_tensor, output)) {
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] NKI strided gather", " op=", op_name,
                                   " dtype=", self_dt, " strides=", self_tensor.strides());
      torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(self_tensor, output);
      logOperationExecuted(op_name);
      torch::jit::push(*stack, output);
      return;
    }
  }
  // Unsupported dtypes (float64) and int64 in modes that don't run it on-device
  // (cpu_bounce) → CPU roundtrip. (Contiguous int64 already fast-exited above.)
  if (!IsSupportedDtype(self_dt) || self_dt == c10::ScalarType::Long) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] CPU-roundtrip contiguify", " op=", op_name,
                                 " dtype=", self_dt);
    auto cpu_contiguous = NeuronToContiguousCPU(self_tensor, /*non_blocking=*/false);
    auto result = CopyCPUToNewNeuron(cpu_contiguous, self_tensor.device(), /*non_blocking=*/false);
    logOperationExecuted(op_name);
    torch::jit::push(*stack, result);
    return;
  }

  // ── Dynamic-NKI pre-check ── same reason as DispatchCopyImpl.
  if (kDynNkiEnabled && !self_tensor.is_contiguous() && self_tensor.numel() > 0) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] dynamic-NKI pre-check",
                                 " shape=", self_tensor.sizes(),
                                 " strides=", self_tensor.strides());
    if (TryDynNkiDispatch(op, stack, lookup_name, args, schema, op_name)) {
      return;
    }
  }

  auto original_args = args;

  std::vector<int64_t> flat_sizes, flat_strides;
  const bool coalesced = memory_format == c10::MemoryFormat::Contiguous &&
                         CoalesceSmallRowView(self_tensor, flat_sizes, flat_strides);
  if (coalesced) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] coalesced view", " op=", op_name,
                                 " shape=", self_tensor.sizes(), " -> ", flat_sizes);
    args[0] =
        c10::IValue(self_tensor.as_strided(flat_sizes, flat_strides, self_tensor.storage_offset()));
  }

  std::string cache_key = GenerateCacheKey(lookup_name, schema, args, reg);

  // An anchored transpose reads from its view offset, so only other offset views key on the offset.
  if (self_tensor.storage_offset() != 0 &&
      !c10_neuron::lazy::IsOffsetAnchoredTranspose(args[0].toTensor())) {
    cache_key += ":so=" + std::to_string(self_tensor.storage_offset());
  }

  try {
    // skip_contiguous=true: we ARE the contiguous implementation — asking
    // PreprocessArgs to call t.contiguous() would re-dispatch back into
    // DispatchContiguousImpl and cause infinite recursion (stack overflow).
    // ProcessInputTransformations handles the non-contiguous input by
    // prepending transformations (broadcast, transpose, slice, compound)
    // to the kernel. The kernel itself is a simple clone.
    DispatchWithCasting(op, dispatch_keys, stack, args, schema, reg, dispatcher, op_name, cache_key,
                        /*skip_contiguous=*/true);
    if (coalesced) {
      auto output = torch::jit::pop(*stack).toTensor();
      torch::jit::push(*stack, at::_unsafe_view(output, self_tensor.sizes()));
    }
  } catch (const std::exception& e) {
    static bool fatal = std::getenv("TORCH_NEURONX_CONTIGUOUS_FALLBACK_FATAL") != nullptr;
    if (fatal) {
      TORCH_CHECK(false, "[DispatchContiguous] lowering failed for op '", op_name, "': ", e.what(),
                  ". Contiguous CPU fallback is fatal because "
                  "TORCH_NEURONX_CONTIGUOUS_FALLBACK_FATAL is set.");
    }
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchContiguous] lowering failed → CPU fallback",
                                 " op=", op_name, " error=", e.what());
    for (auto& arg : original_args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    torch_neuronx::markFallbackLogged(op_name);
    return;
  }
}

// ═══════════════════════════════════════════════════════════════
//  aten::nonzero — uses nonzero_with_count kernel which returns
//  (indices, count) as 2 tensors. Post-processes: indices[:count].to(int64).
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchNonzeroImpl(const c10::OperatorHandle& op,
                                           c10::DispatchKeySet dispatch_keys,
                                           torch::jit::Stack* stack, const OpRegistration& reg) {
  auto op_name = c10::toString(op.schema().operator_name());
  std::string lookup_name = op_name;
  if (lookup_name.rfind("aten::", 0) == 0) {
    lookup_name = lookup_name.substr(6);
  }

  auto& dispatcher = NeuronDispatcher::Instance();

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchNonzero] ENTER", " op=", op_name);

  auto schema = op.schema();
  auto args = torch::jit::pop(*stack, schema.arguments().size());

  // Validate out= dtype and device if present (nonzero.out requires an int64
  // output on the same device as the input).
  for (size_t i = 0; i < args.size() && i < schema.arguments().size(); ++i) {
    const auto& alias_info = schema.arguments()[i].alias_info();
    if (alias_info && alias_info->isWrite() && args[i].isTensor()) {
      auto out_tensor = args[i].toTensor();
      if (out_tensor.defined() && out_tensor.scalar_type() != c10::ScalarType::Long) {
        TORCH_CHECK(false,
                    "nonzero: Expected out tensor to have scalar type Long but got scalar type",
                    c10::toString(out_tensor.scalar_type()));
      }
      // ATen rejects an out= on another device. Neuron would otherwise copy the
      // result across and return it.
      if (out_tensor.defined() && !args.empty() && args[0].isTensor()) {
        auto self_tensor = args[0].toTensor();
        if (self_tensor.defined() && out_tensor.device().type() != self_tensor.device().type()) {
          TORCH_CHECK(false,
                      "Expected all tensors to be on the same device, but found at least two "
                      "devices, ",
                      self_tensor.device(), " and ", out_tensor.device(), "!");
        }
      }
    }
  }

  if (TryHandleEmptyTensors(op, stack, args, schema, op_name, reg)) {
    return;
  }

  if (HasComplexInput(args)) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchNonzero] complex dtype → CPU fallback", " op=", op_name);
    for (auto& arg : args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    torch_neuronx::markFallbackLogged(op_name);
    return;
  }

  TORCH_CHECK(!reg.lower_func.is_none(), "NeuronDispatcher: operation '", op_name,
              "' was registered without a lower_func.");

  std::string cache_key = GenerateCacheKey(lookup_name, schema, args, reg);

  // ── Snapshot + downcast + preprocess (same as DispatchWithCasting steps 1-4) ──
  auto fallback_ctx = BuildCPUFallbackContext(args, schema);
  auto original_args = args;
  for (size_t i = 0; i < original_args.size(); ++i) {
    if (original_args[i].isTensorList()) {
      original_args[i] = c10::IValue(original_args[i].toTensorList().copy());
    } else if (original_args[i].isList()) {
      original_args[i] = c10::IValue(original_args[i].toList().copy());
    }
  }

  // ── Strip the out= arg before dispatch ──
  // nonzero's execution output spec is the *static max-count* index buffer
  // (shape [numel, ndim]) — not the logical result shape [count, ndim].
  // Letting AllocateExecutionOutputs see the out= arg makes it resize the
  // user's out= tensor to the max-count spec shape (reallocating storage and
  // emitting a spurious resize warning) before the epilogue below resizes it
  // back — violating the out= storage-reuse contract
  // (test_nonzero_discontiguous). Replace the write-aliased arg with an
  // undefined tensor so DispatchCore always allocates a fresh execution
  // buffer; the epilogue copies indices[:count] into the original out=
  // (still held by original_args).
  for (size_t i = 0; i < args.size() && i < schema.arguments().size(); ++i) {
    const auto& alias_info = schema.arguments()[i].alias_info();
    if (alias_info && alias_info->isWrite() && args[i].isTensor()) {
      args[i] = c10::IValue(torch::Tensor());
    }
  }

  DowncastArgs(args, schema);

  auto effective_static_argnums = reg.static_argnums;
  if (!reg.static_argnames.empty()) {
    const auto& sa = schema.arguments();
    for (size_t i = 0; i < sa.size(); ++i) {
      if (reg.static_argnames.count(sa[i].name())) {
        effective_static_argnums.insert(i);
      }
    }
  }
  PreprocessArgs(args, schema, effective_static_argnums, /*skip_contiguous=*/false, op_name);

  // ── Run DispatchCore — returns 2 tensors: (indices, count) ──
  auto exec_outputs = DispatchCore(op_name, cache_key, op, dispatch_keys, stack, args, schema, reg,
                                   dispatcher, std::move(fallback_ctx), original_args);

  if (exec_outputs.empty()) {
    // DispatchCore already handled fallback and pushed to stack
    return;
  }

  TORCH_CHECK(exec_outputs.size() == 2,
              "[DispatchNonzero] expected 2 outputs (indices, count) from nonzero_with_count, got ",
              exec_outputs.size());

  // ── Post-process: slice indices[:count] and cast to int64 ──
  auto& indices = exec_outputs[0];
  auto& count_tensor = exec_outputs[1];

  // count is a scalar tensor on Neuron — synchronize and read
  auto stream = at::neuron::getCurrentNeuronStream(count_tensor.device().index());
  stream.synchronize();
  auto count_cpu = count_tensor.cpu();
  int64_t count = count_cpu.item<int64_t>();

  auto result = indices.slice(0, 0, count);

  // Cast to int64 — nonzero always returns Long dtype
  if (result.scalar_type() != c10::ScalarType::Long) {
    result = NeuronSafeCast(result, c10::ScalarType::Long);
  }

  // Handle out= parameter if present
  // Schema: nonzero(Tensor self) -> Tensor
  // Schema: nonzero.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  const auto& schema_args = schema.arguments();
  for (size_t i = 0; i < original_args.size() && i < schema_args.size(); ++i) {
    const auto& alias_info = schema_args[i].alias_info();
    if (!alias_info || !alias_info->isWrite()) continue;
    if (!original_args[i].isTensor()) continue;
    auto out_tensor = original_args[i].toTensor();
    if (out_tensor.defined()) {
      ResizeOutputWithWarning(out_tensor, result.sizes());
      out_tensor.copy_(result);
      result = out_tensor;
      break;
    }
  }

  // Push single tensor result
  torch::jit::push(*stack, result);

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchNonzero] EXIT", " op=", op_name, " count=", count,
                               " result_shape=", result.sizes());
}

namespace {

// Result sizes for an advanced index that selects nothing, e.g. an all-false
// boolean mask. The index broadcast replaces the indexed dimensions and the
// un-indexed ones are kept, so (8, 4) indexed by an all-false (8,) mask is
// (0, 4), not (0,). Indexed dimensions stay in place when their positions are
// contiguous and otherwise collapse to the front.
std::vector<int64_t> ZeroSizeIndexResultSizes(const at::Tensor& self,
                                              const c10::List<c10::optional<at::Tensor>>& indices) {
  TORCH_CHECK_INDEX(static_cast<int64_t>(indices.size()) <= self.dim(),
                    "too many indices for tensor of dimension ", self.dim());

  std::vector<int64_t> broadcast;
  std::vector<int64_t> indexed_dims;
  for (size_t i = 0; i < indices.size(); ++i) {
    const auto index = indices.get(i);
    if (!index.has_value() || !index->defined()) continue;
    broadcast =
        indexed_dims.empty() ? index->sizes().vec() : at::infer_size(broadcast, index->sizes());
    indexed_dims.push_back(static_cast<int64_t>(i));
  }
  TORCH_INTERNAL_ASSERT(!indexed_dims.empty());

  const bool positions_contiguous =
      indexed_dims.back() - indexed_dims.front() + 1 == static_cast<int64_t>(indexed_dims.size());

  std::vector<int64_t> sizes;
  if (positions_contiguous) {
    for (int64_t dim = 0; dim < indexed_dims.front(); ++dim) sizes.push_back(self.size(dim));
    sizes.insert(sizes.end(), broadcast.begin(), broadcast.end());
    for (int64_t dim = indexed_dims.back() + 1; dim < self.dim(); ++dim) {
      sizes.push_back(self.size(dim));
    }
  } else {
    sizes = broadcast;
    for (int64_t dim = 0; dim < self.dim(); ++dim) {
      if (std::find(indexed_dims.begin(), indexed_dims.end(), dim) == indexed_dims.end()) {
        sizes.push_back(self.size(dim));
      }
    }
  }
  return sizes;
}

}  // namespace

// ═══════════════════════════════════════════════════════════════
//  aten::index.Tensor — convert boolean indices to integer indices
//  BEFORE cache key generation (data-dependent shapes).
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchIndexImpl(const c10::OperatorHandle& op,
                                         c10::DispatchKeySet dispatch_keys,
                                         torch::jit::Stack* stack, const OpRegistration& reg) {
  auto op_name = c10::toString(op.schema().operator_name());
  std::string lookup_name = op_name;
  if (lookup_name.rfind("aten::", 0) == 0) {
    lookup_name = lookup_name.substr(6);
  }

  auto& dispatcher = NeuronDispatcher::Instance();

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchIndex] ENTER", " op=", op_name);

  auto schema = op.schema();
  auto args = torch::jit::pop(*stack, schema.arguments().size());

  if (TryHandleEmptyTensors(op, stack, args, schema, op_name, reg)) {
    return;
  }

  TORCH_CHECK(!reg.lower_func.is_none(), "NeuronDispatcher: operation '", op_name,
              "' was registered without a lower_func.");

  // Validate index dtypes — must be long, int, byte, or bool.
  // Invalid dtypes fall back to CPU (matches PyTorch's index validation).
  if (args.size() > 1 && args[1].isList()) {
    auto idx_list_check = args[1].toListRef();
    for (const auto& elem : idx_list_check) {
      if (!elem.isNone() && elem.isTensor()) {
        auto idx = elem.toTensor();
        if (idx.defined()) {
          auto dt = idx.scalar_type();
          if (dt != c10::ScalarType::Long && dt != c10::ScalarType::Int &&
              dt != c10::ScalarType::Byte && dt != c10::ScalarType::Bool) {
            for (auto& arg : args) {
              torch::jit::push(*stack, arg);
            }
            at::native::cpu_fallback(op, stack);
            torch_neuronx::markFallbackLogged(op_name);
            return;
          }
        }
      }
    }
  }

  // ── Convert boolean indices to integer indices ──
  // Schema: index.Tensor(Tensor self, Tensor?[] indices) -> Tensor
  // args[1] is the indices list (c10::List<c10::optional<at::Tensor>>).
  // Boolean indices produce data-dependent shapes via nonzero, so this
  // conversion must happen BEFORE cache key generation.
  // Also move CPU indices to Neuron device.
  const auto& self = args[0].toTensor();
  auto self_device = self.device();
  if (args.size() > 1 && args[1].isList()) {
    auto indices_list = args[1].toListRef();
    c10::List<c10::optional<at::Tensor>> converted;
    bool needs_update = false;

    for (const auto& elem : indices_list) {
      if (elem.isNone()) {
        converted.push_back(c10::nullopt);
      } else if (elem.isTensor()) {
        auto idx = elem.toTensor();
        if (idx.defined() && idx.scalar_type() == c10::ScalarType::Bool) {
          needs_update = true;
          const int64_t start_dim = static_cast<int64_t>(converted.size());
          TORCH_CHECK_INDEX(start_dim + idx.dim() <= self.dim(),
                            "too many indices for tensor of dimension ", self.dim());
          for (const auto j : c10::irange(idx.dim())) {
            const int64_t src_dim = start_dim + j;
            TORCH_CHECK_INDEX(idx.size(j) == self.size(src_dim), "The shape of the mask ",
                              idx.sizes(), " at index ", j,
                              " does not match the shape of the indexed tensor ", self.sizes(),
                              " at index ", src_dim);
          }
          auto nonzero_indices = at::nonzero_numpy(idx);
          for (auto& nz_idx : nonzero_indices) {
            converted.push_back(std::move(nz_idx));
          }
        } else if (idx.defined() && !idx.is_privateuseone()) {
          // Move CPU index to Neuron device
          needs_update = true;
          converted.push_back(idx.to(self_device));
        } else {
          converted.push_back(idx);
        }
      } else {
        converted.push_back(c10::nullopt);
      }
    }

    if (needs_update) {
      args[1] = c10::IValue(converted);
      TORCH_NEURONX_DISPATCH_DEBUG("[DispatchIndex] converted boolean indices to integer",
                                   " op=", op_name, " num_converted_indices=", converted.size());

      // Check for empty indices after conversion (e.g., all-false boolean mask).
      // Return empty result without executing the kernel.
      bool has_empty_index = false;
      for (size_t i = 0; i < converted.size(); ++i) {
        auto elem = converted.get(i);
        if (elem.has_value() && elem->defined() && elem->numel() == 0) {
          has_empty_index = true;
          break;
        }
      }
      if (has_empty_index) {
        auto sizes = ZeroSizeIndexResultSizes(self, converted);
        torch::jit::push(*stack, torch::empty(sizes, self.options()));
        return;
      }
    }
  }

  // Keep complex routing after boolean/index normalization so decomposition
  // receives valid on-device integer indices. Native allowlisted ops bypass
  // decomposition; non-native ops try structural/general decomposition before
  // strict error or CPU fallback.
  if (HasComplexInput(args) && !HasNativeComplexLowering(lookup_name)) {
    if (TryDispatchStructuralComplexOp(lookup_name, args, stack, op_name)) {
      return;
    }
    if (ShouldUseComplexDecomposition(lookup_name, !reg.lower_func.is_none())) {
      std::string decomp_cache_key = GenerateCacheKey(lookup_name, schema, args, reg);
      decomp_cache_key += ":complex_decomp";
      DispatchWithCasting(op, dispatch_keys, stack, args, schema, reg, dispatcher, op_name,
                          decomp_cache_key, false, true);
      return;
    }
    if (kFallbackOnlyForUnimplemented && HasComplexNonOutputInput(args, schema)) {
      RaiseComplexFallbackDisabled(op_name);
    }
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchIndex] complex dtype → CPU fallback", " op=", op_name);
    torch_neuronx::markFallbackLogged(op_name);
    for (auto& arg : args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    return;
  }

  // ── Dynamic-NKI pre-check ──
  // After bool→int + device normalization above, so the dynamic gather adapter
  // receives clean on-device integer indices. No-op when the feature is off.
  if (TryDynNkiDispatch(op, stack, lookup_name, args, schema, op_name)) {
    return;
  }

  // ── Generate cache key with converted indices ──
  std::string cache_key = GenerateCacheKey(lookup_name, schema, args, reg);

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchIndex] cache_key", " op=", op_name,
                               " cache_key=", cache_key);

  // ── Standard dispatch pipeline ──
  DispatchWithCasting(op, dispatch_keys, stack, args, schema, reg, dispatcher, op_name, cache_key);
}

// Must match auto_registration.PYTHON_FALLBACK.
static constexpr const char* kPythonFallback = "python_fallback";

// Run the op's Python wrapper (its implementation chain) and push its results by the schema's
// return types. The Python implementation logs the op itself.
static void RunPythonWrapper(const OpRegistration& reg, torch::jit::Stack* stack,
                             const std::vector<c10::IValue>& args,
                             const c10::FunctionSchema& schema) {
  py::gil_scoped_acquire gil;
  auto py = IValuesToPyArgsKwargs(args, schema);
  py::object result = reg.python_wrapper(*py.args, **py.kwargs);
  const auto& returns = schema.returns();
  if (returns.size() == 1) {
    torch::jit::push(*stack, torch::jit::toIValue(result, returns[0].type()));
  } else if (returns.size() > 1) {
    auto items = py::cast<py::sequence>(result);
    TORCH_CHECK(items.size() == returns.size(), "NeuronDispatcher: the Python implementation of ",
                schema.name(), " returned ", items.size(), " values, expected ", returns.size());
    for (size_t i = 0; i < returns.size(); ++i) {
      torch::jit::push(*stack, torch::jit::toIValue(items[i], returns[i].type()));
    }
  }
}

// ═══════════════════════════════════════════════════════════════
//  NKI dispatch core — shared pipeline for SDPA ops
//
//  Bypasses DowncastArgs/UpcastOutputs entirely — NKI ops only
//  accept bf16/fp16/fp32, never float64/int64, so dtype casting
//  is unnecessary and causes regressions (CPU round-trips via
//  NeuronSafeCast on backward logsumexp float32).
// ═══════════════════════════════════════════════════════════════

SdpaCoreResult NeuronDispatcher::DispatchSdpaCore(const c10::OperatorHandle& op,
                                                  c10::DispatchKeySet dispatch_keys,
                                                  torch::jit::Stack* stack,
                                                  const OpRegistration& reg) {
  auto op_name = c10::toString(op.schema().operator_name());
  auto& dispatcher = NeuronDispatcher::Instance();
  auto schema = op.schema();
  auto args = torch::jit::pop(*stack, schema.arguments().size());

  // Early exit: empty tensors
  if (TryHandleEmptyTensors(op, stack, args, schema, op_name, reg)) {
    return {{}, {}, torch::Device(torch::kCPU), true, true};
  }

  // Complex dtypes: fall back to CPU
  if (HasComplexInput(args)) {
    if (kFallbackOnlyForUnimplemented && HasComplexNonOutputInput(args, schema)) {
      RaiseComplexFallbackDisabled(op_name);
    }
    for (auto& arg : args) torch::jit::push(*stack, arg);
    at::native::cpu_fallback(op, stack);
    logOperationExecuted(op_name);
    return {{}, {}, torch::Device(torch::kCPU), true, true};
  }

  std::string lookup_name = op_name;
  if (lookup_name.rfind("aten::", 0) == 0) lookup_name = lookup_name.substr(6);

  auto cache_key = GenerateCacheKey(lookup_name, schema, args, reg);
  auto original_args = args;

  // PreprocessArgs only — NO DowncastArgs.
  auto effective_static_argnums = reg.static_argnums;
  if (!reg.static_argnames.empty()) {
    const auto& sa = schema.arguments();
    for (size_t i = 0; i < sa.size(); ++i) {
      if (reg.static_argnames.count(sa[i].name())) {
        effective_static_argnums.insert(i);
      }
    }
  }
  PreprocessArgs(args, schema, effective_static_argnums, /*skip_contiguous=*/false, op_name);

  // GetOrLower
  auto entry = dispatcher.GetOrLowerOperation(cache_key, reg, args, original_args, schema);
  if (entry && entry->run_python_wrapper) {
    RunPythonWrapper(reg, stack, original_args, schema);
    return {{}, {}, ExtractDevice(original_args), true, true};
  }
  if (!entry || entry->cpu_fallback) {
    if (!entry && kFallbackOnlyForUnimplemented) {
      TORCH_CHECK(false,
                  "NeuronDispatcher: CPU fallback disabled because "
                  "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1. Operation '",
                  op_name, "' could not be lowered to Neuron.");
    }
    for (const auto& arg : original_args) torch::jit::push(*stack, arg);
    at::native::cpu_fallback(op, stack);
    torch_neuronx::markFallbackLogged(op_name);
    logOperationExecuted(op_name);
    return {{}, {}, torch::Device(torch::kCPU), true, true};
  }

  // Empty-tensor lowering result
  if (entry->is_empty_tensor) {
    auto device = ExtractDevice(args);
    std::vector<torch::Tensor> empty_outputs;
    for (const auto& spec : entry->original_output_specs) {
      if (spec.dtype == c10::ScalarType::Undefined) {
        empty_outputs.push_back(torch::Tensor());
      } else {
        empty_outputs.push_back(
            torch::empty(spec.shape, torch::TensorOptions().dtype(spec.dtype).device(device)));
      }
    }
    PushOutputsToStack(stack, empty_outputs, schema);
    logOperationExecuted(op_name);
    return {{}, {}, device, true};
  }

  // Identity op: no HLO and no output buffer. Satisfy it from
  // the inputs rather than executing a NEFF.
  if (IsPureInputPassthrough(*entry)) {
    auto device = ExtractDevice(args);
    auto outputs = ReconstructOutputs(/*exec_outputs=*/{}, *entry, args, device);
    PushOutputsToStack(stack, outputs, schema);
    logOperationExecuted(op_name);
    return {{}, {}, device, true};
  }

  // Execute
  auto device = ExtractDevice(args);
  auto filtered_inputs =
      FlattenAndFilterInputs(args, schema, entry->kept_input_indices, op_name, reg.static_argnums,
                             reg.static_argnames, entry->ir_input_count);

  auto exec_outputs = AllocateExecutionOutputs(*entry, args, filtered_inputs, device, schema);
  BindBroadcastInt64Bases(entry->broadcast_int64_inputs, filtered_inputs);

  int device_id = c10_neuron::GetTargetDeviceId(filtered_inputs, exec_outputs);
  auto fallback_ctx = BuildCPUFallbackContext(original_args, schema);

  EnqueueXlaOperation(entry->op_name, filtered_inputs, exec_outputs, entry->stablehlo_bytes,
                      entry->neff_cache_key, entry->has_collectives, device_id,
                      std::move(fallback_ctx), /*hierarchy_string=*/"", entry->deferred_hlo);

  auto final_outputs = ReconstructOutputs(exec_outputs, *entry, args, device);

  return {std::move(final_outputs), std::move(original_args), device, false};
}

// ═══════════════════════════════════════════════════════════════
//  SDPA Forward — C++ handler with stride fixup and 9-tuple output
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchSdpaFwdImpl(const c10::OperatorHandle& op,
                                           c10::DispatchKeySet dispatch_keys,
                                           torch::jit::Stack* stack, const OpRegistration& reg) {
  TORCH_NEURONX_TIMED_SECTION("Dispatch.Total");

  auto op_name = c10::toString(op.schema().operator_name());

  // Validate return_debug_mask (arg index 6 in the ATen schema)
  auto schema = op.schema();
  size_t num_args = schema.arguments().size();
  if (num_args > 6) {
    const auto& debug_mask_arg = (*stack)[stack->size() - num_args + 6];
    if (debug_mask_arg.isBool() && debug_mask_arg.toBool()) {
      TORCH_CHECK(false, "return_debug_mask=True is not supported in Neuron SDPA implementation");
    }
  }

  // Reject an explicit mask together with is_causal, as ATen does. Upstream
  // raises this from _scaled_dot_product_attention_math, so CPU raises whenever
  // the math backend runs (a float64 query rules out flash). Neuron always runs
  // its fused kernel, so the check has to live here to keep the same contract.
  {
    const auto& schema_args = schema.arguments();
    const size_t base = stack->size() - num_args;
    bool has_mask = false;
    bool is_causal = false;
    for (size_t i = 0; i < num_args && i < schema_args.size(); ++i) {
      const auto& name = schema_args[i].name();
      const auto& slot = (*stack)[base + i];
      if (name == "attn_bias" || name == "attn_mask") {
        has_mask = slot.isTensor() && slot.toTensor().defined();
      } else if (name == "is_causal" && slot.isBool()) {
        is_causal = slot.toBool();
      }
    }
    TORCH_CHECK(!(has_mask && is_causal),
                "_scaled_dot_product_attention: Explicit attn_mask should not be set when "
                "is_causal=True");
  }

  // Neuron computes SDPA in float32. Every other op reaches float32 through
  // DowncastArgs, but DispatchSdpaCore skips it ("PreprocessArgs only"), so a
  // float64 query used to fail the dtype guard below while add/matmul/softmax
  // accept float64. Downcast the floating tensor operands here and restore the
  // query dtype on the output, which matches the documented platform policy
  // that float64 is computed as float32. Every Double tensor slot is rewritten
  // rather than a fixed index, because the mask/bias position differs between
  // the flash and efficient-attention overloads.
  c10::ScalarType sdpa_orig_dtype = c10::ScalarType::Undefined;
  {
    const size_t base = stack->size() - num_args;
    const auto& q_in = (*stack)[base];
    if (q_in.isTensor() && q_in.toTensor().defined() &&
        q_in.toTensor().scalar_type() == c10::ScalarType::Double) {
      sdpa_orig_dtype = c10::ScalarType::Double;
      for (size_t i = 0; i < num_args; ++i) {
        auto& slot = (*stack)[base + i];
        if (!slot.isTensor()) continue;
        const auto& t = slot.toTensor();
        if (t.defined() && t.scalar_type() == c10::ScalarType::Double) {
          slot = c10::IValue(t.to(c10::ScalarType::Float));
        }
      }
    }
  }

  // Capture query tensor reference before DispatchSdpaCore pops args from stack
  {
    // Validate SDPA input dtypes and shapes
    const auto& q = (*stack)[stack->size() - num_args].toTensor();
    const auto& k = (*stack)[stack->size() - num_args + 1].toTensor();
    const auto& v = (*stack)[stack->size() - num_args + 2].toTensor();

    // Dtype validation: must be float32, float16, or bfloat16, and all must match
    auto dt = q.scalar_type();
    TORCH_CHECK(dt == c10::ScalarType::Float || dt == c10::ScalarType::Half ||
                    dt == c10::ScalarType::BFloat16,
                "SDPA: query dtype must be float32, float16, or bfloat16, got ", c10::toString(dt));
    TORCH_CHECK(k.scalar_type() == dt && v.scalar_type() == dt,
                "SDPA: query, key, value must have the same dtype");

    // Shape validation: must be 4D (B, H, S, D)
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "SDPA: query, key, value must be 4D tensors (B, H, S, D)");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0), "SDPA: batch sizes must match");
    TORCH_CHECK(k.size(1) == v.size(1), "SDPA: key and value must have the same number of heads");
    TORCH_CHECK(k.size(2) == v.size(2), "SDPA: key and value must have the same sequence length");
    TORCH_CHECK(q.size(1) % k.size(1) == 0,
                "SDPA: Number of heads in key and value must divide the number of heads in query");
  }

  auto result = DispatchSdpaCore(op, dispatch_keys, stack, reg);
  if (result.handled) {
    // The op ran somewhere other than the dispatch path, so drop the sample.
    if (result.bypassed_dispatch) TORCH_NEURONX_TIMED_SECTION_CANCEL();
    return;
  }

  auto& final_outputs = result.final_outputs;
  TORCH_CHECK(final_outputs.size() == 7, "SDPA forward expected 7 outputs, got ",
              final_outputs.size());

  // Stride fixup: use alloc_with_matching_layout to produce output with strides
  // matching query's layout (ATen contract).
  // When epilogue is enabled AND target_strides was applied (output is already
  // non-contiguous), the epilogue has fused the stride relayout into the NEFF —
  // skip the fixup to avoid a redundant neuron-to-neuron copy.
  // When the output is contiguous (target_strides was None), we still need the
  // fixup to match the query's non-contiguous layout.
  if (!final_outputs.empty() && final_outputs[0].defined()) {
    bool epilogue_handled_strides =
        torch_neuronx::IsEpilogueEnabled() && !final_outputs[0].is_contiguous();
    if (!epilogue_handled_strides) {
      const auto& query = result.original_args[0].toTensor();
      const auto& value = result.original_args[2].toTensor();
      std::vector<int64_t> res_shape = {query.size(0), query.size(1), query.size(2), value.size(3)};
      at::Tensor fixed;
      at::native::alloc_with_matching_layout(query, fixed, res_shape);
      if (fixed.strides().vec() != final_outputs[0].strides().vec()) {
        fixed.copy_(final_outputs[0]);
        final_outputs[0] = fixed;
      }
    }
  }

  // Restore the caller's dtype after the float32 compute. This runs after the
  // stride fixup because alloc_with_matching_layout allocates with the (already
  // downcast) query dtype, so an earlier upcast would be undone by its copy_.
  if (sdpa_orig_dtype != c10::ScalarType::Undefined && !final_outputs.empty() &&
      final_outputs[0].defined()) {
    final_outputs[0] = final_outputs[0].to(sdpa_orig_dtype);
  }

  // Push 9-tuple with SymInt and None slots
  int64_t seq_len_q = result.original_args[0].toTensor().size(2);
  int64_t seq_len_k = result.original_args[1].toTensor().size(2);
  torch::jit::push(*stack, final_outputs[0]);  // output
  torch::jit::push(*stack, final_outputs[1]);  // logsumexp
  torch::jit::push(*stack, at::Tensor());      // cum_seq_q = None
  torch::jit::push(*stack, at::Tensor());      // cum_seq_k = None
  torch::jit::push(*stack, seq_len_q);         // max_q
  torch::jit::push(*stack, seq_len_k);         // max_k
  torch::jit::push(*stack, final_outputs[4]);  // philox_seed
  torch::jit::push(*stack, final_outputs[5]);  // philox_offset
  torch::jit::push(*stack, at::Tensor());      // debug_mask = None

  logOperationExecuted(op_name);
}

// ═══════════════════════════════════════════════════════════════
//  SDPA Backward — C++ handler with grad stride fixup
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchSdpaBwdImpl(const c10::OperatorHandle& op,
                                           c10::DispatchKeySet dispatch_keys,
                                           torch::jit::Stack* stack, const OpRegistration& reg) {
  TORCH_NEURONX_TIMED_SECTION("Dispatch.Total");

  auto op_name = c10::toString(op.schema().operator_name());

  auto result = DispatchSdpaCore(op, dispatch_keys, stack, reg);
  if (result.handled) {
    // The op ran somewhere other than the dispatch path, so drop the sample.
    if (result.bypassed_dispatch) TORCH_NEURONX_TIMED_SECTION_CANCEL();
    return;
  }

  auto& final_outputs = result.final_outputs;

  // Fix grad strides to match input strides (ATen contract).
  // When epilogue is enabled AND target_strides was applied (grad is already
  // non-contiguous), the epilogue has fused the stride relayout — skip fixup.
  // When grad is contiguous (target_strides was None), still need fixup.
  {
    auto fixGradStrides = [](torch::Tensor& grad, const at::Tensor& ref) {
      if (!grad.defined()) return;
      // Skip if epilogue already produced the correct non-contiguous layout
      if (torch_neuronx::IsEpilogueEnabled() && !grad.is_contiguous()) return;
      // Use alloc_with_matching_layout (same as DispatchSdpaFwdImpl) instead of a
      // raw empty_strided(ref.strides()). When ref is a broadcast/expand view
      // (e.g. transformers' repeat_kv carries stride=0 on some dims), feeding
      // those strides straight into empty_strided would allocate a
      // storage-overlapping buffer and the following copy_ would trip PyTorch's
      // overlap-write check.
      at::Tensor fixed;
      at::native::alloc_with_matching_layout(ref, fixed, grad.sizes().vec());
      if (fixed.strides().vec() != grad.strides().vec()) {
        fixed.copy_(grad);
        grad = fixed;
      }
    };
    // grad_query matches query (arg 1), grad_key matches key (arg 2), grad_value matches value
    // (arg 3)
    if (final_outputs.size() > 0)
      fixGradStrides(final_outputs[0], result.original_args[1].toTensor());
    if (final_outputs.size() > 1)
      fixGradStrides(final_outputs[1], result.original_args[2].toTensor());
    if (final_outputs.size() > 2)
      fixGradStrides(final_outputs[2], result.original_args[3].toTensor());
  }

  // If attn_bias was None, set grad_attn_bias to None
  if (final_outputs.size() > 3) {
    auto attn_bias = result.original_args[4];
    bool attn_bias_is_none = !attn_bias.isTensor() || !attn_bias.toTensor().defined();
    if (attn_bias_is_none) {
      final_outputs[3] = at::Tensor();
    }
  }

  PushOutputsToStack(stack, final_outputs, op.schema());
  logOperationExecuted(op_name);
}

// ═══════════════════════════════════════════════════════════════
//  DispatchCore — shared execution pipeline (no casting awareness)
// ═══════════════════════════════════════════════════════════════

std::vector<torch::Tensor> NeuronDispatcher::DispatchCore(
    const std::string& op_name, const std::string& cache_key, const c10::OperatorHandle& op,
    c10::DispatchKeySet dispatch_keys, torch::jit::Stack* stack, std::vector<c10::IValue>& args,
    const c10::FunctionSchema& schema, const OpRegistration& reg, NeuronDispatcher& dispatcher,
    at::neuron::CPUFallbackContext fallback_ctx, const std::vector<c10::IValue>& original_args,
    std::shared_ptr<DispatchCacheEntry>* out_entry, bool use_complex_decomposition,
    const std::vector<c10::IValue>& raw_fallback_args) {
  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCore] using cache_key", " op=", op_name,
                               " cache_key=", cache_key);

  LogArgs("[DispatchCore]", args);

  auto entry = dispatcher.GetOrLowerOperation(cache_key, reg, args, original_args, schema,
                                              use_complex_decomposition);

  if (out_entry) *out_entry = entry;

  if (entry && entry->run_python_wrapper) {
    RunPythonWrapper(reg, stack,
                     !raw_fallback_args.empty() ? raw_fallback_args
                                                : (original_args.empty() ? args : original_args),
                     schema);
    return {};
  }

  if (!entry || entry->cpu_fallback) {
    if (!entry && kFallbackOnlyForUnimplemented) {
      TORCH_CHECK(false,
                  "NeuronDispatcher: CPU fallback disabled because "
                  "TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS=1. "
                  "Operation '",
                  op_name, "' could not be lowered to Neuron.");
    }
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCore] lowering returned null → CPU fallback",
                                 " op=", op_name);
    // Use original (pre-downcast) args for CPU fallback when available,
    // so that dtypes (e.g. int64) are preserved instead of using the
    // downcasted args (e.g. int32) from DowncastArgs.
    const auto& fallback_args = !raw_fallback_args.empty()
                                    ? raw_fallback_args
                                    : (original_args.empty() ? args : original_args);
    for (const auto& arg : fallback_args) {
      torch::jit::push(*stack, arg);
    }
    at::native::cpu_fallback(op, stack);
    torch_neuronx::markFallbackLogged(op_name);
    return {};
  }

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCore] cache entry obtained", " op=", op_name,
                               " neff_cache_key=", entry->neff_cache_key,
                               " num_output_specs=", entry->output_specs.size());

  // ── Zero-sized outputs: skip compilation and NRT execution entirely ──
  if (entry->is_empty_tensor) {
    logOperationExecuted(op_name);
    auto device = ExtractDevice(args);
    std::vector<torch::Tensor> empty_outputs;
    for (const auto& spec : entry->original_output_specs) {
      if (spec.dtype == c10::ScalarType::Undefined) {
        empty_outputs.push_back(torch::Tensor());
      } else {
        auto opts = torch::TensorOptions().dtype(spec.dtype).device(device);
        empty_outputs.push_back(torch::empty(spec.shape, opts));
      }
    }
    return empty_outputs;
  }

  // Identity op: lowering emitted no HLO and no output buffer. Return the (cloned) inputs.
  if (IsPureInputPassthrough(*entry)) {
    logOperationExecuted(op_name);
    auto device = ExtractDevice(args);
    return ReconstructOutputs(/*exec_outputs=*/{}, *entry, args, device);
  }

  // A persisted entry defers its HLO to the HLO cache.
  TORCH_CHECK(!entry->stablehlo_bytes.empty() || entry->deferred_hlo,
              "[DispatchCore] StableHLO bytes are empty for non-empty-tensor op '", op_name,
              "' — lowering produced no HLO");

  if (!entry->stablehlo_bytes.empty() &&
      (NeuronLogger::shouldLog(LogLevel::DEBUG) || dispatch_debug_enabled())) {
    std::string hlo_str(reinterpret_cast<const char*>(entry->stablehlo_bytes.data()),
                        entry->stablehlo_bytes.size());
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCore] StableHLO for ", op_name, ":\n", hlo_str);
  }

  auto device = ExtractDevice(args);

  auto filtered_inputs =
      FlattenAndFilterInputs(args, schema, entry->kept_input_indices, op_name, reg.static_argnums,
                             reg.static_argnames, entry->ir_input_count);

  TORCH_NEURONX_DISPATCH_DEBUG("[DispatchCore] filtered inputs ready", " op=", op_name,
                               " num_filtered_inputs=", filtered_inputs.size());

  LogTensors("[DispatchCore] filtered_inputs", filtered_inputs);

  auto exec_outputs = AllocateExecutionOutputs(*entry, args, filtered_inputs, device, schema);
  BindBroadcastInt64Bases(entry->broadcast_int64_inputs, filtered_inputs);

  LogTensors("[DispatchCore] exec_outputs", exec_outputs);

  int device_id = c10_neuron::GetTargetDeviceId(filtered_inputs, exec_outputs);

  // Capture hierarchy string from the live Python call stack.
  // Only when NEURON_HIERARCHY_DEBUG=1 to avoid GIL overhead in production.
  // Optimization: cache the Python function object and logger to avoid
  // py::module_::import + attr lookup on every call (~5-10µs saved per op).
  std::string hierarchy_str;
  {
    static const bool hierarchy_enabled = []() {
      const char* env = std::getenv("NEURON_HIERARCHY_DEBUG");
      return env != nullptr && std::string(env) == "1";
    }();
    if (hierarchy_enabled) {
      py::gil_scoped_acquire gil;
      try {
        if (!g_hierarchy_fn) {
          auto mod = py::module_::import("torch_neuronx.python_ops.torch_mlir.eager_hierarchy");
          g_hierarchy_fn = mod.attr("get_hierarchy_from_stack").ptr();
          Py_XINCREF(g_hierarchy_fn);
        }
        auto result =
            py::reinterpret_borrow<py::object>(g_hierarchy_fn)(py::arg("op_name") = entry->op_name);
        hierarchy_str = result.cast<std::string>();
      } catch (const py::error_already_set& e) {
        TORCH_WARN_ONCE("[DispatchCore] hierarchy capture failed (Python): ", e.what());
        hierarchy_str = "";
      } catch (const std::exception& e) {
        TORCH_WARN_ONCE("[DispatchCore] hierarchy capture failed: ", e.what());
        hierarchy_str = "";
      }
    }
  }

  EnqueueXlaOperation(entry->op_name, filtered_inputs, exec_outputs, entry->stablehlo_bytes,
                      entry->neff_cache_key, entry->has_collectives, device_id,
                      std::move(fallback_ctx), hierarchy_str, entry->deferred_hlo);

  auto final_outputs = ReconstructOutputs(exec_outputs, *entry, args, device);

  LogTensors("[DispatchCore] final_outputs", final_outputs);

  return final_outputs;
}

// ═══════════════════════════════════════════════════════════════
//  DispatchWithCasting — 64-bit dtype casting path
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::DispatchWithCasting(const c10::OperatorHandle& op,
                                           c10::DispatchKeySet dispatch_keys,
                                           torch::jit::Stack* stack, std::vector<c10::IValue>& args,
                                           const c10::FunctionSchema& schema,
                                           const OpRegistration& reg, NeuronDispatcher& dispatcher,
                                           const std::string& op_name, const std::string& cache_key,
                                           bool skip_contiguous, bool use_complex_decomposition) {
  try {
    // ── 1. Snapshot out tensors before any mutation ──
    auto original_out_tensors = SnapshotOutTensors(schema, args);

    // ── 1.5. Build CPU fallback context on RAW args (before downcast/preprocess) ──
    // The fallback executor needs original dtypes and scalar types to reconstruct
    // the op correctly on CPU. Building after DowncastArgs/PreprocessArgs would
    // capture mutated types (int64→int32, scalars→tensors) causing type mismatches.
    auto fallback_ctx = BuildCPUFallbackContext(args, schema);

    // Keep a distinct raw copy for immediate CPU fallback. The semantic args
    // below may be normalized for lowering, but fallback must reproduce the
    // exact user call, including wrapped Python-scalar provenance.
    auto raw_fallback_args = CloneIValueListContainers(args);

    // Resolve only the Meta-proven functional weak-integer route.
    // The cache key was generated from raw args and distinguishes wrapped
    // scalars from explicit rank-0 tensors.
    NormalizeWrappedIntegerScalarViaMeta(op, args, schema, cache_key);

    // Apply whole-op int64 routing after weak wrapped integers have had a
    // chance to resolve to their Meta-proven narrow dtype. A strong int64
    // tensor still takes the existing fallback route.
    if (ShouldCpuFallback(op_name)) {
      bool has_int64_input = false;
      ForEachTensor(args, [&](const at::Tensor& t) {
        if (t.scalar_type() == c10::ScalarType::Long) has_int64_input = true;
      });
      if (has_int64_input) {
        TORCH_NEURONX_DISPATCH_DEBUG("[DispatchWithCasting] int64 → CPU fallback", " op=", op_name);
        torch_neuronx::markFallbackLogged(op_name);
        for (const auto& arg : raw_fallback_args) torch::jit::push(*stack, arg);
        at::native::cpu_fallback(op, stack);
        return;
      }
    }

    // ── 2. Snapshot semantic original args before Neuron downcast ──
    // Semantic original args are passed to lower_func on cache miss for dtype
    // inference at original precision. CPU fallback uses raw_fallback_args.
    // Deep-copy TensorList/GenericList args because DowncastArgs mutates them
    // in-place via shared intrusive_ptr storage.
    auto original_args = CloneIValueListContainers(args);

    // ── 3. Downcast args (tensors + dtype kwargs) to supported types ──
    DowncastArgs(args, schema);

    // ── 4. PreprocessArgs (scalar→tensor, contiguous, device — NO dtype cast) ──
    auto effective_static_argnums = reg.static_argnums;
    if (!reg.static_argnames.empty()) {
      const auto& sa = schema.arguments();
      for (size_t i = 0; i < sa.size(); ++i) {
        if (reg.static_argnames.count(sa[i].name())) {
          effective_static_argnums.insert(i);
        }
      }
    }
    PreprocessArgs(args, schema, effective_static_argnums, skip_contiguous, op_name);

    // ── 4.5. Promote binary compare/logical op operands to a common dtype ──
    // No-op for non-compare ops and for already same-dtype operands.
    PromoteBinaryCompareOperands(args, schema);

    // ── 5. Run core dispatch pipeline ──
    // DispatchCore calls GetOrLowerOperation which, on cache miss, passes both
    // downcasted args (for HLO compilation) and original args (for dtype inference)
    // to the Python lower_func in a single GIL acquisition.
    std::shared_ptr<DispatchCacheEntry> cache_entry;
    auto exec_outputs = DispatchCore(op_name, cache_key, op, dispatch_keys, stack, args, schema,
                                     reg, dispatcher, std::move(fallback_ctx), original_args,
                                     &cache_entry, use_complex_decomposition, raw_fallback_args);

    if (exec_outputs.empty()) {
      // DispatchCore already handled fallback and pushed to stack
      return;
    }

    // ── 6. Upcast outputs + copy-back into original out/inplace tensors ──
    // UpcastExecutionOutputs uses inferred_output_dtypes from the cache entry
    // (exact per-output dtypes at original precision) and handles out-tensor
    // copy-back atomically.
    if (cache_entry) {
      exec_outputs = UpcastExecutionOutputs(exec_outputs, *cache_entry, original_out_tensors);
    }

    // ── 7. Push to stack ──
    PushOutputsToStack(stack, exec_outputs, schema);

    TORCH_NEURONX_DISPATCH_DEBUG("[NeuronDispatcher::Dispatch] EXIT (CASTING PATH)",
                                 " op=", op_name);

  } catch (const std::exception& e) {
    TORCH_NEURONX_DISPATCH_DEBUG("[DispatchWithCasting] Failed EXCEPTION (re-throwing)",
                                 " op=", op_name, " error=", e.what());
    throw;
  }
}

// ═══════════════════════════════════════════════════════════════
//  ApplyAtenOutputLayouts
// ═══════════════════════════════════════════════════════════════
//
// ATen gives an op that has a permuted input an output with the same
// permutation. A TensorIterator kernel gets this for free, because it
// allocates its own output while it holds the input strides.
//
// The Neuron dispatcher allocates from DispatchCacheEntry::output_specs, which
// the Python lowering fills with a shape and a dtype only. The ATen rule has no
// field to live in, so AllocateExecutionOutputs falls back to a contiguous
// output and the permutation is lost.
//
// This function fills output_specs[i].target_strides. AllocateExecutionOutputs
// then allocates a physical-shape buffer plus an as_strided view, and
// ProcessOutputTransformations merges the inverse transpose into the MLIR. The
// NEFF writes the permuted layout directly, so no copy runs.
//
// The cache key holds the strides of each non-contiguous input
// (CacheKeyGenerator::AppendTensor), and Dispatch builds the key before
// PreprocessArgs makes the inputs contiguous. One cache entry therefore serves
// one input layout, so the output layout is a property of the entry. One Meta
// dispatch for each cache miss is enough.
static void ApplyAtenOutputLayouts(DispatchCacheEntry& entry, const c10::FunctionSchema& schema,
                                   const std::vector<c10::IValue>& original_args) {
  if (original_args.empty() || entry.output_specs.empty()) return;

  auto handle = c10::Dispatcher::singleton().findOp(schema.operator_name());
  if (!handle.has_value()) return;

  auto layouts = AtenOutputLayouts(*handle, schema, original_args);

  // The Meta returns and output_specs disagree for an op that drops or repacks
  // a return. Keep the contiguous output unless the count and the shape both
  // agree, so a mismatch can never apply a layout to the wrong output.
  if (layouts.size() != entry.output_specs.size()) return;

  for (size_t i = 0; i < layouts.size(); ++i) {
    auto& spec = entry.output_specs[i];
    if (layouts[i].strides.empty()) continue;
    if (layouts[i].shape != spec.shape) continue;
    // A lowering that sets target_strides itself already knows the layout of
    // its NEFF. Do not overrule it.
    if (spec.target_strides.has_value()) continue;

    spec.target_strides = layouts[i].strides;
    TORCH_NEURONX_DISPATCH_DEBUG("[ApplyAtenOutputLayouts] keeping the ATen layout",
                                 " op=", entry.op_name, " output_idx=", i, " shape=", spec.shape,
                                 " target_strides=", spec.target_strides.value());
  }
}

// ═══════════════════════════════════════════════════════════════
//  GetOrLowerOperation (cache hit or miss)
// ═══════════════════════════════════════════════════════════════

bool NeuronDispatcher::SkipCache(const OpRegistration& reg, const c10::FunctionSchema& schema,
                                 const std::vector<c10::IValue>& args) {
  const auto& names = reg.cache_if_set_argnames;
  if (!reg.skip_cache || names.empty()) return reg.skip_cache;
  size_t found = 0;
  const auto& sa = schema.arguments();
  for (size_t i = 0; i < sa.size(); ++i) {
    if (!names.count(sa[i].name())) continue;
    if (i >= args.size() || args[i].isNone()) return true;
    ++found;
  }
  return found != names.size();
}

std::shared_ptr<DispatchCacheEntry> NeuronDispatcher::GetOrLowerOperation(
    const std::string& cache_key, const OpRegistration& reg, const std::vector<c10::IValue>& args,
    const std::vector<c10::IValue>& original_args, const c10::FunctionSchema& schema,
    bool use_complex_decomposition) {
  const bool skip_cache = SkipCache(reg, schema, args);
  TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] looking up cache", " cache_key=", cache_key,
                               " skip_cache=", skip_cache);

  std::shared_ptr<DispatchCacheEntry> persisted;
  if (!skip_cache) {
    auto entry = CacheLookup(cache_key);
    if (entry) {
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] CACHE HIT (no GIL)",
                                   " cache_key=", cache_key);
      return entry;
    }
    // A record from an earlier process replaces the lowering. The entry then has no HLO,
    // and its kernel reads the HLO cache only on a NEFF cache miss. An op with a Python check
    // runs the check below first, because the check can read a value that the key does not hold.
    persisted = LoadPersistedEntry(cache_key);
    if (persisted && reg.cpu_fallback_if.is_none() && reg.validate_inputs.is_none()) {
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] PERSISTED ENTRY HIT (no lowering)",
                                   " cache_key=", cache_key);
      CacheInsert(cache_key, persisted);
      return persisted;
    }
  }

  TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] ",
                               skip_cache ? "skip_cache set" : "CACHE MISS", ", acquiring GIL",
                               " cache_key=", cache_key);

  py::gil_scoped_acquire gil;

  if (!skip_cache) {
    auto entry = CacheLookup(cache_key);
    if (entry) {
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] CACHE HIT (after GIL)",
                                   " cache_key=", cache_key);
      return entry;
    }
  }

  auto [py_args, py_kwargs] = IValuesToPyArgsKwargs(args, schema);
  py::tuple logical_args = py_args;
  py::dict logical_kwargs = py_kwargs;

  // Pass original (pre-downcast) args to lower_func for dtype inference.
  // lower_func uses these to infer output dtypes at original precision.
  if (!original_args.empty()) {
    auto [orig_py_args, orig_py_kwargs] = IValuesToPyArgsKwargs(original_args, schema);
    logical_args = orig_py_args;
    logical_kwargs = orig_py_kwargs;
    py_kwargs["original_args"] = orig_py_args;
    py_kwargs["original_kwargs"] = orig_py_kwargs;
  }

  if (!reg.cpu_fallback_if.is_none()) {
    bool to_cpu = false;
    try {
      to_cpu = py::cast<bool>(reg.cpu_fallback_if(*logical_args, **logical_kwargs));
    } catch (const std::exception& e) {
      TORCH_NEURONX_WARN("[GetOrLowerOperation] cpu_fallback_if failed: ", e.what(),
                         " cache_key=", cache_key, ", lowering to Neuron");
    }
    if (to_cpu) {
      auto entry = std::make_shared<DispatchCacheEntry>();
      entry->cpu_fallback = true;
      if (!skip_cache) CacheInsert(cache_key, entry);
      return entry;
    }
  }

  if (persisted) {
    try {
      // lower_func validates the original args only, so do the same.
      if (!reg.validate_inputs.is_none() && !original_args.empty()) {
        reg.validate_inputs(*logical_args, **logical_kwargs);
      }
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] PERSISTED ENTRY HIT (checked)",
                                   " cache_key=", cache_key);
      CacheInsert(cache_key, persisted);
      return persisted;
    } catch (const py::error_already_set& e) {
      // lower_func raises the same error, and its caller handles it as for any lowering.
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] persisted entry failed validation",
                                   " cache_key=", cache_key, " error=", e.what());
    }
  }

  // Set the dispatch cache key on Python threading.local so the lowering code
  // can reuse it.  RAII guard guarantees cleanup on all exit paths.
  py::module_ tnx = py::module_::import("torch_neuronx");
  DispatchContextGuard dispatch_ctx_guard(tnx.attr("_dispatch_context"), cache_key,
                                          use_complex_decomposition);

  TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] calling Python lower_func",
                               " cache_key=", cache_key, " num_positional=", py_args.size(),
                               " num_kwargs=", py::len(py_kwargs));

  try {
    py::object result = reg.lower_func(*py_args, **py_kwargs);

    if (py::isinstance<py::str>(result) && result.cast<std::string>() == kPythonFallback &&
        !reg.python_wrapper.is_none()) {
      // Not cached: the choice comes from can_handle, which can read values.
      auto entry = std::make_shared<DispatchCacheEntry>();
      entry->run_python_wrapper = true;
      return entry;
    }

    if (result.is_none() || py::isinstance<py::str>(result)) {
      // Composite lower signals no impl could lower — the caller (DispatchCore)
      // catches the nullptr and falls back to CPU or raises based on the flag.
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] lower_func returned None",
                                   " cache_key=", cache_key);
      return nullptr;
    }

    if (!reg.lowering_result_transform.is_none()) {
      reg.lowering_result_transform(result, logical_args, logical_kwargs);
    }

    TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] parsing LoweringResult",
                                 " cache_key=", cache_key);
    auto entry = ParseLoweringResult(result);

    if (entry) {
      ApplyAtenOutputLayouts(*entry, schema, original_args);
      if (!skip_cache) {
        TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] caching result",
                                     " cache_key=", cache_key, " op_name=", entry->op_name,
                                     " neff_key=", entry->neff_cache_key);
        PersistEntry(cache_key, *entry);
        CacheInsert(cache_key, entry);
      } else {
        TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] skip_cache, not caching",
                                     " cache_key=", cache_key, " op_name=", entry->op_name);
      }
    }

    return entry;
  } catch (const py::error_already_set& e) {
    // IndexError/ValueError/TypeError are user/input contract errors and
    // must surface to match Pytorch behavior.
    if (e.matches(PyExc_IndexError) || e.matches(PyExc_ValueError) || e.matches(PyExc_TypeError) ||
        kFallbackOnlyForUnimplemented) {
      TORCH_NEURONX_DISPATCH_DEBUG("[GetOrLowerOperation] propagating Python exception",
                                   " cache_key=", cache_key, " error=", e.what());
      throw;
    }
    TORCH_NEURONX_WARN("[GetOrLowerOperation] Python lower_func failed: ", e.what(),
                       " cache_key=", cache_key, " — falling back to CPU");
    return nullptr;
  }
}

std::shared_ptr<DispatchCacheEntry> NeuronDispatcher::GetOrLowerCollectiveOperation(
    const std::string& cache_key, py::object& lower_callback, c10d::OpType op_type,
    const std::vector<at::Tensor>& inputs, const std::vector<at::Tensor>& outputs,
    const std::vector<std::vector<int>>& replica_groups, int reduce_op, bool slice_output) {
  if (auto entry = CacheLookup(cache_key)) return entry;

  py::gil_scoped_acquire gil;

  TORCH_CHECK(lower_callback, "Collective lowering callback not set");

  py::dict kwargs;
  if (!outputs.empty()) {
    py::tuple out_tuple(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) out_tuple[i] = outputs[i];
    kwargs["out"] = out_tuple;
  }
  if (slice_output) kwargs["slice_output"] = py::bool_(true);

  auto result = lower_callback(op_type, inputs, replica_groups, reduce_op, kwargs);
  auto entry = ParseLoweringResult(result);
  CacheInsert(cache_key, entry);
  return entry;
}

// ═══════════════════════════════════════════════════════════════
//  Cache operations
// ═══════════════════════════════════════════════════════════════

std::shared_ptr<DispatchCacheEntry> NeuronDispatcher::CacheLookup(const std::string& cache_key) {
  std::shared_lock lock(cache_mutex_);
  auto it = dispatch_cache_.find(cache_key);
  if (it != dispatch_cache_.end()) {
    return it->second;
  }
  return nullptr;
}

void NeuronDispatcher::CacheInsert(const std::string& cache_key,
                                   std::shared_ptr<DispatchCacheEntry> entry) {
  std::unique_lock lock(cache_mutex_);
  dispatch_cache_[cache_key] = std::move(entry);
}

void NeuronDispatcher::CacheEraseIfSame(const std::string& cache_key,
                                        const DispatchCacheEntry* entry) {
  std::unique_lock lock(cache_mutex_);
  auto it = dispatch_cache_.find(cache_key);
  if (it != dispatch_cache_.end() && it->second.get() == entry) {
    dispatch_cache_.erase(it);
  }
}

std::shared_ptr<DispatchCacheEntry> NeuronDispatcher::LoadPersistedEntry(
    const std::string& cache_key) {
  if (!IsDispatchRecordStoreEnabled()) return nullptr;
  const std::string& version_hash = VersionHash();
  if (version_hash.empty()) return nullptr;

  const std::string record_name = DispatchRecordName(cache_key, version_hash);
  auto entry = LoadDispatchRecord(record_name);
  if (!entry) {
    TORCH_NEURONX_COUNTER("DispatchCache.PersistentMisses", 1);
    return nullptr;
  }
  TORCH_NEURONX_COUNTER("DispatchCache.PersistentHits", 1);

  if (!entry->hlo_cache_key.empty()) {
    // The entry owns the DeferredHlo, so the callback holds only a weak reference to it.
    std::weak_ptr<DispatchCacheEntry> weak_entry = entry;
    auto drop_stale_entry = [this, cache_key, record_name, weak_entry]() {
      if (auto stale = weak_entry.lock()) CacheEraseIfSame(cache_key, stale.get());
      RemoveDispatchRecord(record_name);
    };
    entry->deferred_hlo = std::make_shared<const at::neuron::DeferredHlo>(
        entry->op_name, entry->hlo_cache_key, entry->hlo_hash, std::move(drop_stale_entry));
  }
  return entry;
}

// ═══════════════════════════════════════════════════════════════
//  Cache key generation — delegates to CacheKeyGenerator
// ═══════════════════════════════════════════════════════════════

std::string NeuronDispatcher::GenerateCacheKey(const std::string& op_name,
                                               const c10::FunctionSchema& schema,
                                               const std::vector<c10::IValue>& args,
                                               const OpRegistration& reg) {
  return at::neuron::CacheKeyGenerator::Generate(op_name, schema, args, reg.static_argnums,
                                                 reg.static_argnames);
}

// ═══════════════════════════════════════════════════════════════
//  Input helpers
// ═══════════════════════════════════════════════════════════════

// Extract all defined tensors from a single IValue into `out`.
// Handles Tensor, TensorList, and GenericList (Tensor?[]).
static void FlattenTensorsFromIValue(const c10::IValue& val, std::vector<torch::Tensor>& out) {
  if (val.isTensor()) {
    auto t = val.toTensor();
    if (t.defined()) out.push_back(t);
  } else if (val.isTensorList()) {
    for (const auto& t_ref : val.toTensorList()) {
      at::Tensor t = t_ref;
      if (t.defined()) out.push_back(t);
    }
  } else if (val.isList()) {
    // GenericList — covers Tensor?[] (e.g. _index_put_impl_ indices).
    // Elements may be Tensor or None; skip non-tensor entries.
    for (const auto& elem : val.toListRef()) {
      if (elem.isTensor()) {
        auto t = elem.toTensor();
        if (t.defined()) out.push_back(t);
      }
    }
  }
}

// Convert a scalar list (IntList or DoubleList) to 0-dim tensors and append to out.
// This mirrors Python preprocess_inputs(scalar_to_tensor=True) which converts
// each scalar element of a Scalar[] arg to a 0-dim tensor during lowering.
// On cache hit, C++ must produce the same flat tensor layout.
static void FlattenScalarListToTensors(const c10::IValue& val, std::vector<torch::Tensor>& out,
                                       const torch::Device& target_device,
                                       c10::ScalarType ref_int_dtype = c10::ScalarType::Undefined) {
  static const bool native_int64 = IsNativeInt64Enabled();

  // Weak-scalar promotion: a Scalar[] element combined with a tensor takes the
  // tensor operand's dtype (int32 tensor + int -> int32, int64 tensor + int ->
  // int64). Materializing at the accompanying integer tensor's dtype keeps the
  // scalar's representation consistent with what the compute op expects. Without
  // this, native mode over-promotes *every* int scalar to int64; the prologue
  // then binds it as the packed int32[..., 2] physical view while the op's main
  // graph keeps it int32, and op-concat rejects the boundary (2xi32 vs i32).
  // Fall back to the mode default when there is no integer tensor operand (e.g.
  // a float tensor list — the int scalar promotes to float in-graph regardless).
  // Weak-scalar promotion: a Scalar[] element combined with a tensor takes the
  // tensor operand's dtype. An int64 scalar is only needed when the tensor
  // operand is itself int64 (then the whole op is int64 and packs/executes
  // consistently). For every other operand dtype — int32, smaller ints, float,
  // bf16/fp16, bool — an int32 scalar is correct: it either matches (int32) or
  // promotes in-graph (to float/etc.) without ever being materialized as a
  // packed int64. Blindly using int64 in native mode made the prologue bind the
  // scalar as the packed int32[..., 2] physical view while the op's main graph
  // kept it int32/float, tripping the op-concat boundary check (2xi32 vs i32).
  const bool ref_is_int64 = (ref_int_dtype == c10::ScalarType::Long);
  const auto int_dtype = (native_int64 && ref_is_int64) ? torch::kInt64 : torch::kInt32;

  if (val.isIntList()) {
    const auto& il = val.toIntList();
    for (size_t j = 0; j < il.size(); ++j) {
      auto t = torch::tensor(il[j], torch::TensorOptions().dtype(int_dtype)).to(target_device);
      out.push_back(std::move(t));
    }
  } else if (val.isDoubleList()) {
    const auto& dl = val.toDoubleList();
    for (size_t j = 0; j < dl.size(); ++j) {
      auto t =
          torch::tensor(dl[j], torch::TensorOptions().dtype(torch::kFloat32)).to(target_device);
      out.push_back(std::move(t));
    }
  } else if (val.isList()) {
    // Generic List<Scalar>, as produced by _foreach_*.ScalarList ops. Expanding
    // each scalar with its own .to(device) costs one host→device submission per
    // element; the per-submission overhead dominates. Instead, pack all scalars
    // into one CPU tensor, transfer once, and return 0-dim views into it.
    auto list = val.toList();
    if (list.size() == 0) return;

    // Determine homogeneous dtype: int only if every element is integral.
    bool all_int = true;
    for (size_t j = 0; j < list.size(); ++j) {
      if (!list.get(j).toScalar().isIntegral(false)) {
        all_int = false;
        break;
      }
    }
    auto c_dtype = all_int ? int_dtype : torch::kFloat32;

    // Build one CPU tensor holding all scalars.
    torch::Tensor cpu_vec;
    if (all_int) {
      std::vector<int64_t> v;
      v.reserve(list.size());
      for (size_t j = 0; j < list.size(); ++j) v.push_back(list.get(j).toScalar().toLong());
      cpu_vec = torch::tensor(v, torch::TensorOptions().dtype(c_dtype));
    } else {
      std::vector<double> v;
      v.reserve(list.size());
      for (size_t j = 0; j < list.size(); ++j) v.push_back(list.get(j).toScalar().toDouble());
      cpu_vec = torch::tensor(v, torch::TensorOptions().dtype(c_dtype));
    }

    // One async host→device transfer. copy_cpu_to_neuron (vs cpu_vec.to(), which
    // would block) is safe here: it copies cpu_vec's bytes into a kernel-owned
    // bounce buffer before returning, and schedules the write on the same stream
    // as the consuming NEFF — so in-order execution guarantees it lands first.
    auto dev_vec = torch::empty({static_cast<int64_t>(list.size())},
                                torch::TensorOptions().dtype(c_dtype).device(target_device));
    torch_neuronx::utils::copy_cpu_to_neuron(cpu_vec, dev_vec, /*non_blocking=*/true);

    // select(0, j) is a 0-dim view (contiguous, data_ptr at element j) — feeds
    // the NEFF identically to a standalone 0-dim tensor.
    out.reserve(out.size() + list.size());
    for (int64_t j = 0; j < dev_vec.size(0); ++j) out.push_back(dev_vec.select(0, j));
  }
}

std::vector<torch::Tensor> NeuronDispatcher::FlattenAndFilterInputs(
    const std::vector<c10::IValue>& args, const c10::FunctionSchema& schema,
    const std::vector<int>& kept_input_indices, const std::string& op_name,
    const std::unordered_set<size_t>& static_argnums,
    const std::unordered_set<std::string>& static_argnames, int64_t ir_input_count) {
  const auto& schema_args = schema.arguments();
  std::vector<torch::Tensor> flattened;
  // A zero-input factory NEFF must drop write-aliased args (see the empty
  // kept_input_indices branch below), so track which flattened tensors they are.
  std::vector<char> flattened_is_write_aliased;
  auto mark_write_aliased = [&](size_t schema_idx, size_t before) {
    flattened_is_write_aliased.resize(flattened.size(), false);
    const auto& ai = schema_args[schema_idx].alias_info();
    if (ai != nullptr && ai->isWrite()) {
      for (size_t k = before; k < flattened.size(); ++k) flattened_is_write_aliased[k] = true;
    }
  };

  // Determine target device for scalar→tensor conversion (same logic as PreprocessArgs).
  // Also capture the first integer tensor operand's dtype so Scalar[] elements are
  // materialized with weak-scalar promotion (see FlattenScalarListToTensors).
  torch::Device target_device(c10::DeviceType::PrivateUse1,
                              static_cast<c10::DeviceIndex>(at::neuron::current_device()));
  bool found_device = false;
  c10::ScalarType ref_tensor_dtype = c10::ScalarType::Undefined;
  ForEachTensor(args, [&](const at::Tensor& t) {
    if (!found_device && t.is_privateuseone() && t.dim() > 0) {
      target_device = t.device();
      ref_tensor_dtype = t.scalar_type();
      found_device = true;
    }
  });

  // Positional (non-kwarg-only) tensor args
  for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
    if (schema_args[i].kwarg_only()) continue;
    size_t before = flattened.size();
    // A non-static number list (Scalar[]) is a runtime input: the NEFF was lowered
    // with each element as its own 0-dim tensor, so expand it the same way here.
    // A static number list (e.g. normalized_shape int[]) is a compile-time
    // constant baked into the NEFF, not an input, so leave it out of `flattened`.
    // CacheKeyGenerator asks the same predicate, which is what keeps the key and
    // the bound inputs describing the same NEFF.
    if (IsRuntimeScalarList(schema, i, args[i], static_argnums, static_argnames)) {
      FlattenScalarListToTensors(args[i], flattened, target_device, ref_tensor_dtype);
    } else {
      // Extracts real tensors only; for a static number list this adds nothing.
      FlattenTensorsFromIValue(args[i], flattened);
    }
    mark_write_aliased(i, before);
  }
  // Kwarg-only tensor args
  for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
    if (!schema_args[i].kwarg_only()) continue;
    size_t before = flattened.size();
    FlattenTensorsFromIValue(args[i], flattened);
    mark_write_aliased(i, before);
  }

  TORCH_NEURONX_DISPATCH_DEBUG(
      "[FlattenAndFilterInputs] flattened", " op=", op_name, " num_flattened=", flattened.size(),
      " num_kept=", kept_input_indices.size(), " ir_input_count=", ir_input_count);

  if (ir_input_count == 0) {
    TORCH_CHECK(kept_input_indices.empty(),
                "[FlattenAndFilterInputs] zero-input IR has kept input indices for op '", op_name,
                "'");
    return {};
  }

  if (kept_input_indices.empty()) {
    // Empty means the NEFF uses no inputs (a factory op: arange/ones/zeros with
    // out=). A write-aliased out=/self is an output binding, not a NEFF input.
    // Keeping it makes a phantom input and trips an NRT arity check. Drop the
    // write-aliased args; keep any read-only inputs.
    bool any_write_aliased = false;
    for (char w : flattened_is_write_aliased) any_write_aliased |= (w != 0);
    if (!any_write_aliased) return flattened;
    std::vector<torch::Tensor> read_only;
    read_only.reserve(flattened.size());
    for (size_t k = 0; k < flattened.size(); ++k) {
      if (k >= flattened_is_write_aliased.size() || flattened_is_write_aliased[k] == 0) {
        read_only.push_back(flattened[k]);
      }
    }
    return read_only;
  }

  std::vector<torch::Tensor> filtered;
  filtered.reserve(kept_input_indices.size());
  for (int idx : kept_input_indices) {
    if (idx >= 0 && static_cast<size_t>(idx) < flattened.size()) {
      filtered.push_back(flattened[idx]);
    }
  }

  TORCH_NEURONX_DISPATCH_DEBUG("[FlattenAndFilterInputs] filtered", " op=", op_name,
                               " num_filtered=", filtered.size());

  return filtered;
}

// ═══════════════════════════════════════════════════════════════
//  Device extraction
// ═══════════════════════════════════════════════════════════════

torch::Device NeuronDispatcher::ExtractDevice(const std::vector<c10::IValue>& args) {
  torch::Device result(c10::DeviceType::PrivateUse1,
                       static_cast<c10::DeviceIndex>(at::neuron::current_device()));
  bool found = false;
  // First, check input tensors for device info.
  ForEachTensor(args, [&](const at::Tensor& t) {
    if (!found && t.is_privateuseone()) {
      result = t.device();
      found = true;
    }
  });
  // For creation ops (ones, zeros, etc.) there are no input tensors.
  // Fall back to the explicit device kwarg if present.
  if (!found) {
    for (const auto& arg : args) {
      if (arg.isDevice()) {
        auto dev = arg.toDevice();
        if (dev.type() == c10::DeviceType::PrivateUse1) {
          result = dev;
          break;
        }
      }
    }
  }
  return result;
}

// ═══════════════════════════════════════════════════════════════
//  Empty-tensor handling — two-layer approach
//
//  Layer 1: C++ mirror of Python _handle_empty_tensors (kernel.py).
//    Uses Meta dispatch for output shape/dtype inference, then
//    fills outputs with correct values based on op type:
//      - Reductions → identity value (0, 1, NaN, or error)
//      - Index ops  → return input tensor unchanged
//      - General    → zeros
//    Tensors are created on CPU then moved to Neuron to avoid
//    reentrancy (torch::zeros on Neuron would re-enter via fill_).
//
//  Layer 2: CPU fallback (safety net if Meta dispatch fails).
//    Falls through to cpu_fallback for ops without Meta kernels.
// ═══════════════════════════════════════════════════════════════

static std::vector<std::optional<std::vector<int64_t>>> TransformEmptyOutputSpecs(
    const std::vector<MetaOutputSpec>& meta_specs, const std::vector<c10::IValue>& args,
    const c10::FunctionSchema& schema, const OpRegistration& reg) {
  std::vector<std::optional<std::vector<int64_t>>> target_strides(meta_specs.size());
  if (reg.lowering_result_transform.is_none()) {
    return target_strides;
  }

  py::gil_scoped_acquire gil;
  LoweringResult lowering_result;
  for (const auto& spec : meta_specs) {
    py::tuple shape(spec.shape.size());
    for (size_t i = 0; i < spec.shape.size(); ++i) {
      shape[i] = py::int_(spec.shape[i]);
    }
    py::object dtype = py::none();
    if (!spec.is_undefined) {
      dtype = py::int_(static_cast<int>(spec.dtype));
    }
    lowering_result.output_specs.append(py::make_tuple(std::move(shape), std::move(dtype)));
  }

  auto [logical_args, logical_kwargs] = IValuesToPyArgsKwargs(args, schema);
  auto result = py::cast(&lowering_result, py::return_value_policy::reference);
  reg.lowering_result_transform(result, logical_args, logical_kwargs);

  TORCH_CHECK(lowering_result.output_specs.size() == meta_specs.size(),
              "lowering_result_transform must preserve the number of output specs");
  for (size_t i = 0; i < meta_specs.size(); ++i) {
    auto transformed = lowering_result.output_specs[i].cast<py::tuple>();
    TORCH_CHECK(transformed.size() >= 2,
                "lowering_result_transform produced an invalid output spec");

    auto shape = transformed[0].cast<std::vector<int64_t>>();
    TORCH_CHECK(shape == meta_specs[i].shape,
                "lowering_result_transform must not change output shapes");
    if (transformed.size() < 3 || transformed[2].is_none()) {
      continue;
    }

    auto strides = transformed[2].cast<std::vector<int64_t>>();
    TORCH_CHECK(strides.size() == shape.size(),
                "lowering_result_transform target strides must match output rank");
    target_strides[i] = std::move(strides);
  }
  return target_strides;
}

bool NeuronDispatcher::TryHandleEmptyTensors(
    const c10::OperatorHandle& op, torch::jit::Stack* stack, const std::vector<c10::IValue>& args,
    const c10::FunctionSchema& schema, const std::string& op_name, const OpRegistration& reg) {
  // ════════════════════════════════════════════════════════════
  //  Detection: does this op have empty tensors that we should handle?
  //  Each op category checks a different subset of args.
  // ════════════════════════════════════════════════════════════

  // Ops that receive an empty tensor as a "reconstruct me" sentinel opt out —
  // their decomposition rebuilds it from other args, so normal lowering must run.
  if (IsEmptySentinelOp(op_name)) return false;

  // The scaled-matmul decomposition validates scales and preserves bias for K=0.
  const auto base_op = ExtractBaseOpName(op_name);
  if ((base_op == "_scaled_mm" || base_op == "_scaled_mm_v2") && !args.empty() &&
      args[0].isTensor() && args[0].toTensor().dim() == 2 && args[0].toTensor().size(1) == 0) {
    return false;
  }

  auto* index_cfg = GetIndexOpConfig(op_name);

  if (index_cfg) {
    // ── Category 1: GetIndexOpConfig ops (scatter, scatter_add, _index_put_impl_, index_fill) ──
    // Check ALL args including lists for empty tensors.
    bool has_empty = false;
    for (const auto& arg : args) {
      if (arg.isTensor()) {
        if (arg.toTensor().defined() && arg.toTensor().numel() == 0) {
          has_empty = true;
          break;
        }
      } else if (arg.isList()) {
        for (const auto& elem : arg.toListRef()) {
          if (elem.isTensor() && elem.toTensor().defined() && elem.toTensor().numel() == 0) {
            has_empty = true;
            break;
          }
        }
        if (has_empty) break;
      }
    }
    if (!has_empty) return false;

  } else if (IsIndexOp(op_name)) {
    // ── Category 2: IsIndexOp ops (gather, index_copy, index_select, ...) ──
    // Meta dispatch does NOT validate shapes for these.
    // Only treat as empty if the tensor has an integer/bool dtype — CPU
    // validates index dtype before checking emptiness, so a float empty
    // index should NOT be short-circuited (must raise RuntimeError).
    bool has_empty = false;
    for (const auto& arg : args) {
      if (arg.isTensor()) {
        auto t = arg.toTensor();
        if (t.defined() && t.is_privateuseone() && t.numel() == 0 && t.dim() > 0 &&
            at::isIntegralType(t.scalar_type(), /*includeBool=*/true)) {
          has_empty = true;
          break;
        }
      }
    }
    if (!has_empty) return false;

    // Empty self (arg 0) → normal lowering validates shapes (Meta doesn't).
    if (!args.empty() && args[0].isTensor() && args[0].toTensor().defined() &&
        args[0].toTensor().numel() == 0) {
      TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] index op empty self → skip", " op=", op_name);
      return false;
    }
    // Self is non-empty, some other arg (index) is empty → fall through to Meta + zeros.

  } else {
    // ── Category 3+4: Non-index ops (reductions, general) ──
    // For top-level tensors: handle if any is empty.
    // For list args (e.g. cat): handle only if ALL tensors in the list are empty.
    // Mixed empty + non-empty lists are handled by the torch_fn which filters empties.
    bool has_empty = false;
    const auto& schema_args = schema.arguments();
    for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
      if (schema_args[i].kwarg_only()) continue;
      if (args[i].isTensor()) {
        auto t = args[i].toTensor();
        if (t.defined() && t.is_privateuseone() && t.numel() == 0 && t.dim() > 0) {
          has_empty = true;
          break;
        }
      } else if (args[i].isList()) {
        bool all_empty = true, has_tensors = false;
        for (const auto& elem : args[i].toListRef()) {
          if (!elem.isTensor()) continue;
          auto t = elem.toTensor();
          if (!t.defined() || !t.is_privateuseone()) continue;
          has_tensors = true;
          if (t.numel() != 0 || t.dim() == 0) {
            all_empty = false;
            break;
          }
        }
        if (has_tensors && all_empty) {
          has_empty = true;
          break;
        }
      }
    }
    if (!has_empty) return false;
  }

  // ════════════════════════════════════════════════════════════
  //  Handling: produce correct outputs for empty tensor cases.
  // ════════════════════════════════════════════════════════════
  TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] ENTER handling", " op=", op_name);

  // An out= on a different device is an error even when there is nothing to
  // compute. The outputs below are fabricated on the *input* device, so without
  // this check a CPU out= is silently ignored instead of raising (upstream
  // test_out asserts the raise for every op with an out= variant). This sits
  // outside the try/catch below, which would otherwise swallow it and fall
  // through to a confusing _copy_from_and_resize failure.
  {
    const auto& schema_args = schema.arguments();
    auto in_device = ExtractDevice(args);
    for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
      if (!schema_args[i].kwarg_only()) continue;
      if (!args[i].isTensor()) continue;
      const auto& out_t = args[i].toTensor();
      if (out_t.defined() && out_t.device() != in_device) {
        TORCH_CHECK(false, "Expected out tensor to have device ", in_device, ", but got ",
                    out_t.device(), " instead");
      }
    }
  }

  // A functional call with an input on another device is an error too, as ATen's
  // same-device check raises it before any work. Schemas with a written argument
  // (copy_ takes its source from any device) or a Tensor[] argument (a foreach op's
  // packed scalars are a CPU vector) keep their own device rules.
  if (!HasWrittenArgument(schema) && !HasTensorListArgument(schema)) {
    auto in_device = ExtractDevice(args);
    if (auto other = FindInputOnOtherDevice(args, schema, in_device)) {
      TORCH_CHECK(false, "Expected all tensors to be on the same device, but found at least two ",
                  "devices, ", in_device, " and ", *other, "!");
    }
  }

  try {
    auto device = ExtractDevice(args);

    // ── 1a. Infer output shapes/dtypes ──
    // Matmul-accumulate ops (baddbmm/addmm) include overloads such as
    // baddbmm.dtype that have no usable Meta kernel — its meta decomposition
    // mishandles the positional ScalarType arg and throws. Infer their single
    // output spec from the matmul operands directly (shape = mat1's non-
    // contraction dims + mat2's last dim; dtype = explicit out_dtype if given,
    // else self's) so the branch below never depends on Meta dispatch. All
    // other ops use Meta.
    auto* matmul_cfg = GetMatmulAccumulateConfig(op_name);
    std::vector<MetaOutputSpec> meta_specs;
    if (matmul_cfg) {
      const int self_argnum = matmul_cfg->self_argnum;
      const auto& self_t = args[self_argnum].toTensor();
      const auto& mat1 = args[self_argnum + 1].toTensor();
      const auto& mat2 = args[self_argnum + 2].toTensor();
      std::vector<int64_t> shape(mat1.sizes().begin(), mat1.sizes().end() - 1);
      shape.push_back(mat2.sizes().back());
      c10::ScalarType dtype = self_t.scalar_type();
      const auto& schema_args = schema.arguments();
      for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
        if (schema_args[i].name() == "out_dtype") dtype = args[i].toScalarType();
      }
      meta_specs.push_back({std::move(shape), dtype, /*is_undefined=*/false});
    } else {
      meta_specs = InferOutputsViaMeta(op, args);
    }

    TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] Meta inferred", " op=", op_name,
                                 " num_outputs=", meta_specs.size());

    auto target_strides = TransformEmptyOutputSpecs(meta_specs, args, schema, reg);

    // Helpers: create tensors on CPU then move to Neuron to avoid reentrancy.
    // torch::zeros/full on Neuron would re-enter the dispatcher via fill_.
    // torch::empty on Neuron is safe — goes through allocator only.
    auto apply_target_strides = [&](torch::Tensor output, size_t output_index) {
      const auto& target = target_strides[output_index];
      if (!target.has_value() || output.strides().vec() == *target) {
        return output;
      }
      auto relayout = torch::empty_strided(output.sizes(), *target, output.options());
      if (output.numel() != 0) {
        relayout.copy_(output);
      }
      return relayout;
    };
    auto make_zeros = [&](const MetaOutputSpec& spec, size_t output_index) {
      auto cpu_opts = torch::TensorOptions().dtype(spec.dtype).device(c10::kCPU);
      return apply_target_strides(torch::zeros(spec.shape, cpu_opts), output_index);
    };
    auto make_empty = [&](const MetaOutputSpec& spec, size_t output_index) {
      auto opts = torch::TensorOptions().dtype(spec.dtype).device(device);
      return apply_target_strides(torch::empty(spec.shape, opts), output_index);
    };
    auto make_full = [&](const MetaOutputSpec& spec, size_t output_index, double fill_value) {
      auto cpu_opts = torch::TensorOptions().dtype(spec.dtype).device(c10::kCPU);
      return apply_target_strides(torch::full(spec.shape, fill_value, cpu_opts), output_index);
    };

    // ── 1b. Create output tensors with correct fill values ──
    std::vector<torch::Tensor> outputs;
    outputs.reserve(meta_specs.size());

    auto* reduction_cfg = GetReductionConfig(op_name);

    if (reduction_cfg) {
      // ── Reduction: fill with identity value ──
      TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] reduction op", " op=", op_name);

      if (reduction_cfg->fill_type == ReductionConfig::FillType::kError) {
        TORCH_CHECK(false, "Cannot perform ", op_name, " on empty tensor (no identity value)");
      }

      double fill_value = 0.0;
      if (reduction_cfg->fill_type == ReductionConfig::FillType::kNaN) {
        fill_value = std::numeric_limits<double>::quiet_NaN();
      } else {
        fill_value = reduction_cfg->identity_value;
      }

      for (size_t i = 0; i < meta_specs.size(); ++i) {
        const auto& spec = meta_specs[i];
        if (spec.is_undefined) {
          outputs.push_back(torch::Tensor());
        } else if (i == 0) {
          // First output gets the identity value
          outputs.push_back(make_full(spec, i, fill_value));
        } else {
          // Additional outputs (like indices) get zeros
          outputs.push_back(make_zeros(spec, i));
        }
      }

    } else if (index_cfg) {
      // ── Index op: return input tensor if index is empty ──
      TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] index op", " op=", op_name);

      bool returned_input = false;
      int idx_argnum = index_cfg->index_argnum;
      int inp_argnum = index_cfg->input_argnum;

      if (idx_argnum < static_cast<int>(args.size()) &&
          inp_argnum < static_cast<int>(args.size()) && args[inp_argnum].isTensor()) {
        auto input_tensor = args[inp_argnum].toTensor();

        if (input_tensor.defined() && input_tensor.numel() > 0) {
          // Check if the index arg is empty
          bool index_is_empty = false;
          if (args[idx_argnum].isTensor()) {
            index_is_empty = args[idx_argnum].toTensor().numel() == 0;
          } else if (args[idx_argnum].isList()) {
            index_is_empty = true;
            for (const auto& elem : args[idx_argnum].toListRef()) {
              if (elem.isTensor() && elem.toTensor().defined() && elem.toTensor().numel() != 0) {
                index_is_empty = false;
                break;
              }
            }
          }

          bool index_is_bool_mask = false;
          if (args[idx_argnum].isTensor()) {
            const auto& idx = args[idx_argnum].toTensor();
            index_is_bool_mask = idx.defined() && idx.scalar_type() == at::kBool;
          } else if (args[idx_argnum].isList()) {
            for (const auto& elem : args[idx_argnum].toListRef()) {
              if (elem.isTensor() && elem.toTensor().defined() &&
                  elem.toTensor().scalar_type() == at::kBool) {
                index_is_bool_mask = true;
                break;
              }
            }
          }

          // An all-False mask writes nothing even though the mask is non-empty.
          // Restricted to a mask: with an integer index, a non-empty index and an
          // empty source is a call ATen rejects, not a no-op.
          bool source_is_empty = false;
          const int src_argnum = index_cfg->source_argnum;
          if (index_is_bool_mask && src_argnum >= 0 && src_argnum < static_cast<int>(args.size()) &&
              args[src_argnum].isTensor()) {
            const auto& src = args[src_argnum].toTensor();
            source_is_empty = src.defined() && src.numel() == 0;
          }

          if (index_is_empty || source_is_empty) {
            outputs.push_back(input_tensor);
            returned_input = true;
          }
        }
      }

      if (!returned_input) {
        // Fallback: create zeros
        for (size_t i = 0; i < meta_specs.size(); ++i) {
          const auto& spec = meta_specs[i];
          if (spec.is_undefined) {
            outputs.push_back(torch::Tensor());
          } else {
            outputs.push_back(HasZeroDim(spec.shape) ? make_empty(spec, i) : make_zeros(spec, i));
          }
        }
      }

    } else if (matmul_cfg) {
      // ── Matmul-accumulate (baddbmm/addmm) with a zero contraction dim ──
      // `beta * self + alpha * (matmul)`: when only the contraction dim is
      // empty the matmul term is an empty sum (zero) but the output is NOT
      // empty — the result is `beta * self` broadcast to the output shape.
      // Fabricate that directly here; a genuinely empty output (some
      // batch/row/col dim is zero) still gets an empty tensor.
      TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] matmul-accumulate op", " op=", op_name);
      const auto& self_t = args[matmul_cfg->self_argnum].toTensor();
      const c10::Scalar beta = ExtractScalarArg(args, schema, "beta", 1);
      for (size_t i = 0; i < meta_specs.size(); ++i) {
        const auto& spec = meta_specs[i];
        if (spec.is_undefined) {
          outputs.push_back(torch::Tensor());
        } else if (HasZeroDim(spec.shape)) {
          outputs.push_back(make_empty(spec, i));  // genuinely empty output
        } else if (beta.equal(0)) {
          outputs.push_back(make_zeros(spec, i));  // beta=0 drops self (incl. NaN)
        } else {
          // beta * self, in the output dtype. `beta` stays a c10::Scalar so the
          // multiply keeps an integer output integer: a scalar bumps only the
          // type *category*, never the dtype within it (int32.mul(scalar) stays
          // int32, not float32/int64). A float beta on an integer baddbmm/addmm
          // is rejected by aten before this path, matching CPU.
          outputs.push_back(self_t.to(spec.dtype).mul(beta).expand(spec.shape).contiguous());
        }
      }

    } else if (auto* fill_cfg = GetFillValueConfig(op_name)) {
      // Fill-value op (constant_pad_nd, linear): fill with configured value.
      TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] fill-value op", " op=", op_name);

      for (size_t i = 0; i < meta_specs.size(); ++i) {
        const auto& spec = meta_specs[i];
        if (spec.is_undefined) {
          outputs.push_back(torch::Tensor());
        } else if (HasZeroDim(spec.shape)) {
          outputs.push_back(make_empty(spec, i));
        } else if (fill_cfg->is_tensor_fill) {
          auto fill_tensor = ExtractTensorArg(args, schema, fill_cfg->fill_arg);
          if (fill_tensor.defined()) {
            outputs.push_back(
                fill_tensor.to(spec.dtype).expand(spec.shape).contiguous().to(device));
          } else {
            outputs.push_back(make_zeros(spec, i));  // bias=None → zeros
          }
        } else {
          double fill_value =
              ExtractScalarArg(args, schema, fill_cfg->fill_arg, fill_cfg->fill_default).toDouble();
          outputs.push_back(make_full(spec, i, fill_value));
        }
      }

    } else {
      // ── General case: create zeros ──
      for (size_t i = 0; i < meta_specs.size(); ++i) {
        const auto& spec = meta_specs[i];
        if (spec.is_undefined) {
          outputs.push_back(torch::Tensor());
        } else {
          outputs.push_back(HasZeroDim(spec.shape) ? make_empty(spec, i) : make_zeros(spec, i));
        }
      }
    }

    // ── 1c. Handle out= / inplace tensors ──
    const auto& schema_args = schema.arguments();
    const auto& returns = schema.returns();
    for (size_t i = 0; i < args.size() && i < schema_args.size(); ++i) {
      const auto& alias_info = schema_args[i].alias_info();
      if (!alias_info || !alias_info->isWrite()) continue;
      if (!args[i].isTensor()) continue;

      auto out_tensor = args[i].toTensor();
      if (!out_tensor.defined()) continue;

      for (size_t ret_idx = 0; ret_idx < returns.size(); ++ret_idx) {
        const auto& ret_alias = returns[ret_idx].alias_info();
        if (!ret_alias || !ret_alias->isWrite()) continue;
        if (ret_alias->beforeSets() != alias_info->beforeSets()) continue;
        if (ret_idx >= outputs.size() || !outputs[ret_idx].defined()) break;

        ResizeOutputWithWarning(out_tensor, outputs[ret_idx].sizes());
        out_tensor.copy_(outputs[ret_idx]);
        outputs[ret_idx] = out_tensor;
        break;
      }
    }

    // make_zeros/make_full build the fabricated fill on host so an out= write
    // is a single host->device copy (no device-side 0-d copy_ round-trip). Any
    // output not written into a device out= (functional returns) must still land
    // on the device before it is returned.
    for (auto& fabricated : outputs) {
      if (fabricated.defined() && fabricated.device().is_cpu()) {
        fabricated = fabricated.to(device);
      }
    }

    // ── 1d. Push outputs to stack ──
    PushOutputsToStack(stack, outputs, schema);
    logOperationExecuted(op_name);

    TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] EXIT (Layer 1 — Meta + fill)", " op=", op_name);
    return true;

  } catch (const std::exception& e) {
    TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] Layer 1 failed, falling back to CPU",
                                 " op=", op_name, " error=", e.what());
  }

  // ════════════════════════════════════════════════
  //  Layer 2: CPU fallback (safety net)
  // ════════════════════════════════════════════════
  for (const auto& arg : args) {
    torch::jit::push(*stack, arg);
  }
  at::native::cpu_fallback(op, stack);
  logOperationExecuted(op_name);

  TORCH_NEURONX_DISPATCH_DEBUG("[TryHandleEmpty] EXIT (Layer 2 — CPU fallback)", " op=", op_name);
  return true;
}

// ═══════════════════════════════════════════════════════════════
//  EnqueueXlaOperation — dispatches to KernelExecution
// ═══════════════════════════════════════════════════════════════

void NeuronDispatcher::EnqueueXlaOperation(
    const std::string& op_name, const std::vector<torch::Tensor>& inputs,
    std::vector<torch::Tensor>& outputs, const std::vector<uint8_t>& stablehlo_bytes,
    const std::string& neff_cache_key, bool has_collectives, int device_id,
    at::neuron::CPUFallbackContext fallback_ctx, const std::string& hierarchy_string,
    std::shared_ptr<const at::neuron::DeferredHlo> deferred_hlo) {
  TORCH_NEURONX_DISPATCH_DEBUG("[EnqueueXlaOperation] op=", op_name, " inputs=", inputs.size(),
                               " outputs=", outputs.size(), " neff_key=", neff_cache_key,
                               " has_collectives=", has_collectives, " device_id=", device_id);

  // Eager ATen ops flow through the prologue/epilogue merge pass, so fuse iff
  // not a collective. has_collectives is effectively always false here (c10d
  // collectives do not take the ATen dispatch path), so !has_collectives
  // preserves the pre-existing eager fusion behavior.
  const bool fuse_transforms = true;
  auto transform_result =
      torch_neuronx::ProcessInputTransformations(op_name, inputs, fuse_transforms);

  // ── Output transformations (epilogue) ──
  // Detects non-contiguous outputs and either:
  //   - Fuses a transpose/scatter into the NEFF (epilogue supported)
  //   - Falls back to a contiguous temp (epilogue unsupported)
  auto output_transform_result =
      torch_neuronx::ProcessOutputTransformations(op_name, outputs, fuse_transforms);

  // Update caller's outputs for the epilogue-UNSUPPORTED fallback case only.
  // When epilogue is supported (kernel_transforms[i] non-empty): the NEFF writes into the
  //   base storage via fused epilogue, and the caller's non-contiguous tensor shares that
  //   storage — no update needed (CopyBackToOriginal will be a no-op via data_ptr match).
  // When epilogue is unsupported (kernel_transforms[i] empty but output was non-contiguous):
  //   ProcessOutputTransformations allocated a contiguous temp — update outputs[i] so
  //   CopyBackToOriginal can scatter the computed data back to the original non-contiguous tensor.
  for (size_t i = 0; i < outputs.size() && i < output_transform_result.final_outputs.size(); ++i) {
    bool epilogue_handled = (i < output_transform_result.kernel_transforms.size() &&
                             !output_transform_result.kernel_transforms[i].empty());
    if (!epilogue_handled &&
        output_transform_result.final_outputs[i].data_ptr() != outputs[i].data_ptr()) {
      outputs[i] = output_transform_result.final_outputs[i];
    }
  }

  auto stream = at::neuron::getCurrentNeuronStream();

  auto [input_refs, input_contexts] =
      torch_neuronx::PrepareKernelTensors(transform_result.final_inputs);
  auto [output_refs, output_contexts] =
      torch_neuronx::PrepareKernelTensors(output_transform_result.final_outputs);

  // The kernel and its compile key read several settings. Compare environ one time for the op.
  at::neuron::utils::EnvironmentScope environment_scope;
  auto xla_kernel = std::make_unique<at::neuron::XLACompilableKernelExecution>(
      op_name, std::move(input_refs), std::move(output_refs), input_contexts, output_contexts,
      neff_cache_key, stablehlo_bytes, has_collectives, device_id);
  if (stablehlo_bytes.empty() && deferred_hlo) {
    xla_kernel->SetDeferredHlo(std::move(deferred_hlo));
  }

  if (transform_result.has_input_transforms) {
    xla_kernel->SetInputTransformations(std::move(transform_result.kernel_transforms));
  }

  // Output transformations (epilogue): attach to kernel for MLIR merge at runtime.
  if (output_transform_result.has_output_transforms) {
    xla_kernel->SetOutputTransformations(std::move(output_transform_result.kernel_transforms));
  }

  at::neuron::CPUFallbackContext fb_ctx = std::move(fallback_ctx);
  auto context = std::make_unique<at::neuron::OperationContext>(
      std::move(xla_kernel), /*python_stack_trace=*/"", std::move(fb_ctx), hierarchy_string);
  at::neuron::SubmitOperationContext(stream, std::move(context));
}

}  // namespace dispatch
}  // namespace torch_neuronx
