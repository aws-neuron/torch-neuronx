#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/native/CPUFallback.h>
#include <c10/core/Device.h>
#include <c10/core/DeviceType.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <pthread.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <unordered_set>
#include <vector>

// Include our native functions
#include "torch_neuronx/csrc/aten/NeuronNativeFunctions.h"
// Cache key generation
#include "torch_neuronx/csrc/core/cache/CacheKeyGenerator.h"
// Include the allocator
#include "torch_neuronx/csrc/core/allocator/NeuronCachingAllocator.h"
#include "torch_neuronx/csrc/core/allocator/NeuronSegmentAllocator.h"
// Include logging
#include "torch_neuronx/csrc/core/Coexistence.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/NeuronOpTracking.h"
#include "torch_neuronx/csrc/core/concatenation/ConcatenationMetrics.h"
#include "torch_neuronx/csrc/core/utils/ErrorHandler.h"
#include "torch_neuronx/csrc/core/utils/OpErrorHandler.h"
// Include dispatch helpers (HasComplexInput)
#include "torch_neuronx/csrc/core/dispatch/DispatchUtils.h"
// Include device management
#include "torch_neuronx/csrc/core/NeuronBarrier.h"
#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/NeuronGuardImpl.h"
#include "torch_neuronx/csrc/core/NeuronHooksInterface.h"
#include "torch_neuronx/csrc/core/NeuronStorageImpl.h"
#include "torch_neuronx/csrc/core/cache/CacheUtils.h"
#include "torch_neuronx/csrc/core/cache/PersistentCacheBackend.h"
#include "torch_neuronx/csrc/core/compilation/CompilationCache.h"
#include "torch_neuronx/csrc/core/precompiled/PrecompiledLibrary.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"
#include "torch_neuronx/csrc/core/utils/NeuronExceptions.h"
#include "torch_neuronx/csrc/core/utils/NeuronResourceManager.h"
#include "torch_neuronx/csrc/core/utils/PlatformUtils.h"
#include "torch_neuronx/csrc/core/utils/PythonTypeConverter.h"
// Include Streams
#include "torch_neuronx/csrc/Stream.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronEvent.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
// Metrics
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
// Include Distributed Work and Watchdog (for async collective completion tracking)
#include "torch_neuronx/csrc/distributed/DynamicCollectiveTiling.h"
#include "torch_neuronx/csrc/distributed/NeuronBackend.h"
#include "torch_neuronx/csrc/distributed/NeuronWatchdog.h"
#include "torch_neuronx/csrc/distributed/NeuronWork.h"
// Include memory snapshot
#include "torch_neuronx/csrc/core/metrics/NeuronMemorySnapshot.h"
// Copy helpers
#include "torch_neuronx/csrc/core/utils/CopyUtils.h"
#include "torch_neuronx/csrc/core/utils/PackedInt64Utils.h"

// Dispatch helpers (shared out= resize/warning)
#include "torch_neuronx/csrc/core/dispatch/CpuFallback.h"
#include "torch_neuronx/csrc/core/dispatch/DtypeUtils.h"
#include "torch_neuronx/csrc/core/dispatch/Int64Policy.h"
// Runtime utilities (including profiling)
#include "torch_neuronx/csrc/core/runtime/NRTUtils.h"
// Operation execution
#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
// Profiler mapping collector
#include "torch_neuronx/csrc/core/ProfilerMappingCollector.h"
// Lazy transformation management
#include "torch_neuronx/csrc/core/lazy_materialization/LazyTransformationManager.h"
#include "torch_neuronx/csrc/core/lazy_materialization/TransformationRegistration.h"
#include "torch_neuronx/csrc/core/lazy_materialization/TransformationRegistry.h"
#include "torch_neuronx/csrc/core/lazy_materialization/Transformations.h"
#include "torch_neuronx/csrc/core/lazy_materialization/TypeUtils.h"
// Internal operations
#include "torch_neuronx/csrc/ops/InternalOps.h"
#include "torch_neuronx/csrc/profiler/ContinuousExporter.h"
#include "torch_neuronx/csrc/profiler/OpTimelineDump.h"
#include "torch_neuronx/csrc/profiler/Registration.h"

// Neuron C++ Dispatcher
#include "torch_neuronx/csrc/core/dispatch/DispatchCacheRecord.h"
#include "torch_neuronx/csrc/core/dispatch/LoweringResult.h"
#include "torch_neuronx/csrc/core/dispatch/NeuronDispatcher.h"
#include "torch_neuronx/csrc/core/dispatch/NkiDispatcher.h"
// Shared API for operation submission helpers (InputTransformationResult, etc.)
#include "torch_neuronx/csrc/core/NeuronOpsApi.h"

// Include Neuron Runtime headers
extern "C" {
#include <nrt/nrt.h>
#include <nrt/nrt_experimental.h>
#include <nrt/nrt_profile.h>
}

namespace torch_neuronx {

namespace {
std::atomic<bool> g_teardown_unsafe{false};
}  // namespace

// Forward declarations
bool are_python_ops_registered();

// Helper function to convert c10d::OpType to CollectiveDirectKernelExecution::CollectiveType
at::neuron::CollectiveDirectKernelExecution::CollectiveType ConvertOpTypeToCollectiveType(
    c10d::OpType op_type) {
  using CollectiveType = at::neuron::CollectiveDirectKernelExecution::CollectiveType;
  switch (op_type) {
    case c10d::OpType::ALLGATHER:
    case c10d::OpType::_ALLGATHER_BASE:
      return CollectiveType::kAllGather;
    case c10d::OpType::ALLREDUCE:
      return CollectiveType::kAllReduce;
    case c10d::OpType::REDUCE_SCATTER:
      return CollectiveType::kReduceScatter;
    case c10d::OpType::ALLTOALL:
    case c10d::OpType::ALLTOALL_BASE:
      return CollectiveType::kAllToAll;
    case c10d::OpType::BROADCAST:
      return CollectiveType::kBroadcast;
    case c10d::OpType::REDUCE:
      return CollectiveType::kReduce;
    default:
      TORCH_CHECK(false, "Unsupported collective operation type: ", static_cast<int>(op_type));
  }
}

// Make a non-contiguous Neuron tensor contiguous via CPU roundtrip.
// Copies the full storage to CPU, restrides with original shape/strides/offset,
// calls .contiguous() on CPU (which handles any stride pattern), then copies
// the result back to the original device.
// This is the last line of defense when the prologue system cannot decompose
// the stride pattern.  It avoids re-entering the C++ dispatch pipeline.
static at::Tensor MakeContiguousViaCPU(const at::Tensor& input) {
  auto device = input.device();
  auto storage_bytes = input.storage().nbytes();
  auto elem_size = input.element_size();
  int64_t storage_numel = static_cast<int64_t>(storage_bytes / elem_size);

  // Copy full storage to CPU as a flat 1-D tensor
  auto flat_neuron = input.as_strided({storage_numel}, {1}, 0);
  auto flat_cpu = torch::empty(
      {storage_numel}, torch::TensorOptions().dtype(input.scalar_type()).device(torch::kCPU));
  torch_neuronx::utils::copy_neuron_to_cpu(flat_neuron, flat_cpu, /*non_blocking=*/false);

  // Restride on CPU using original shape/strides/offset, then make contiguous
  auto cpu_strided =
      flat_cpu.as_strided(input.sizes().vec(), input.strides().vec(), input.storage_offset());
  auto cpu_contiguous = cpu_strided.contiguous();

  // Copy contiguous CPU tensor back to device
  auto result = torch::empty(cpu_contiguous.sizes(),
                             torch::TensorOptions().dtype(input.scalar_type()).device(device));
  torch_neuronx::utils::copy_cpu_to_neuron(cpu_contiguous, result, /*non_blocking=*/false);
  return result;
}

InputTransformationResult ProcessInputTransformations(const std::string& op_name,
                                                      const std::vector<torch::Tensor>& inputs,
                                                      bool fuse_transforms) {
  InputTransformationResult result;
  result.final_inputs.reserve(inputs.size());
  result.kernel_transforms.resize(inputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];

    // Check if tensor is non-contiguous
    if (!input.is_contiguous()) {
      // TODO: Add timing counter here for prologue perf measurement
      TORCH_NEURONX_DEBUG("Detected non-contiguous input", "op=", op_name, "input_index=", i,
                          "input_shape=", input.sizes(), "fuse_transforms=", fuse_transforms);

      // Non-contiguous int64: never build a strided prologue transform for it.
      // In the native int64 cascade a strided transform emits *unpacked* int64
      // (tensor<...xi64>), but a packed/DOWNCAST consumer expects the packed
      // physical view (tensor<...x2xi32>) — an unmergeable op-concat boundary;
      // and native S64 strided compute can also hang the device. Materialize to
      // a clean contiguous int64 instead; the consumer's input binding then
      // packs it consistently.
      //
      // Do this ON DEVICE via the int32 physical view (no CPU roundtrip):
      // contiguify the int32[...,2] view (well-defined 4-byte strides) with
      // contiguous_internal, then logical_view back to int64. Operating on the
      // int32 view is recursion-safe — contiguous_internal redispatches, but on
      // int32 it can't re-enter this int64 branch. The [low,high] pairs are
      // value-preserving, so the result equals input.contiguous().
      if (input.scalar_type() == c10::ScalarType::Long) {
        TORCH_NEURONX_DEBUG(
            "Non-contiguous int64: on-device contiguify via physical view (no prologue transform)",
            "op=", op_name, "input_index=", i);
        auto phys = torch_neuronx::packed_int64::physical_view(input);
        auto phys_contig =
            torch_neuronx::ops::contiguous_internal(phys, c10::MemoryFormat::Contiguous);
        result.final_inputs.push_back(torch_neuronx::packed_int64::logical_view(phys_contig));
        continue;
      }

      if (!fuse_transforms) {
        // Kernel cannot absorb a prologue merge (e.g. direct-NRT host-CC
        // collective): materialize a contiguous copy via CPU roundtrip.
        TORCH_NEURONX_DEBUG(
            "Prologue fusion disabled: using CPU roundtrip for non-contiguous input",
            "op=", op_name, "input_index=", i);

        auto contiguous_tensor = MakeContiguousViaCPU(input);
        result.final_inputs.push_back(contiguous_tensor);
        // kernel_transforms[i] remains empty for this input
        // Not a whole-op CPU fallback: the op still runs on device — only the
        // non-contiguous input is materialized via a host round-trip. Report
        // under a distinct name so it does not shadow the bare op name in the
        // executed-ops list.
        torch_neuronx::markFallbackLogged(op_name + "[prologue_cpu_roundtrip]");
      } else {
        // For non-collective operations, try to create a transformation
        auto& registry = c10_neuron::lazy::TransformationRegistry::Get();
        auto transform_result = registry.TryCreateAnyTransformation(input, op_name, i);

        if (transform_result.has_value()) {
          // SUPPORTED pattern - use the transformation(s)
          TORCH_NEURONX_DEBUG("Using supported pattern transformation", "op=", op_name,
                              "input_index=", i, "pattern=", transform_result->pattern_name,
                              "num_transforms=", transform_result->transformations.size());

          for (const auto& t : transform_result->transformations) {
            result.kernel_transforms[i].push_back(t);
          }
          result.has_input_transforms = true;
          result.final_inputs.push_back(transform_result->processed_input);
        } else {
          // UNSUPPORTED pattern — use CPU roundtrip to materialize directly.
          // Copies full storage to CPU, restrides there, calls .contiguous(),
          // and copies back.  Avoids re-entering the C++ dispatch pipeline.
          TORCH_NEURONX_DEBUG("Unsupported pattern, using CPU roundtrip fallback", "op=", op_name,
                              "input_index=", i);

          auto contiguous_tensor = MakeContiguousViaCPU(input);
          result.final_inputs.push_back(contiguous_tensor);
          // kernel_transforms[i] remains empty for this input
          // Partial (input-restride) host round-trip, not a whole-op fallback —
          // reported under a distinct name (see collective branch above).
          torch_neuronx::markFallbackLogged(op_name + "[prologue_cpu_roundtrip]");
        }
      }
    } else {
      // Already contiguous - use as-is
      result.final_inputs.push_back(input);
    }
  }

  return result;
}

// ProcessOutputTransformations — implementation of the function declared in NeuronOpsApi.h
OutputTransformationResult ProcessOutputTransformations(const std::string& op_name,
                                                        const std::vector<torch::Tensor>& outputs,
                                                        bool fuse_transforms) {
  OutputTransformationResult result;
  result.final_outputs.reserve(outputs.size());
  result.kernel_transforms.resize(outputs.size());

  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& output = outputs[i];

    // Check if output tensor is non-contiguous and epilogue fusion is allowed
    if (!output.is_contiguous() && IsEpilogueEnabled() && fuse_transforms) {
      TORCH_NEURONX_DEBUG("Detected non-contiguous output", "op=", op_name, "output_index=", i,
                          "output_shape=", output.sizes(), "fuse_transforms=", fuse_transforms);

      // Try to create epilogue (inverse) transformations
      auto epilogue_result = c10_neuron::lazy::Creators::TryCreateEpilogue(output, op_name, i);

      if (epilogue_result.has_value()) {
        // SUPPORTED: record inverse transforms, use base tensor as output buffer
        TORCH_NEURONX_DEBUG("Using epilogue transformation for output", "op=", op_name,
                            "output_index=", i, "pattern=", epilogue_result->pattern_name,
                            "num_transforms=", epilogue_result->transformations.size());

        for (const auto& t : epilogue_result->transformations) {
          result.kernel_transforms[i].push_back(t);
        }
        result.has_output_transforms = true;
        result.final_outputs.push_back(epilogue_result->processed_input);  // base tensor
      } else {
        // UNSUPPORTED pattern — allocate contiguous temp for PrepareKernelTensors,
        // CopyBackToOriginal will handle the scatter back to non-contiguous original.
        TORCH_NEURONX_DEBUG("Epilogue unsupported for output, using contiguous temp fallback",
                            "op=", op_name, "output_index=", i);
        auto contiguous_temp = torch::empty(
            output.sizes().vec(), output.options().memory_format(c10::MemoryFormat::Contiguous));
        result.final_outputs.push_back(contiguous_temp);
        // Not a whole-op CPU fallback: the op still runs on device — only the
        // scatter of its result back into the non-contiguous output round-trips
        // through the host. Report under a distinct name so it does not shadow
        // the bare op name in the executed-ops list.
        torch_neuronx::markFallbackLogged(op_name + "[epilogue_cpu_roundtrip]");
      }
    } else {
      // Contiguous output or epilogue disabled — pass through
      result.final_outputs.push_back(output);
    }
  }

  return result;
}

// PrepareKernelTensors — implementation of the function declared in NeuronOpsApi.h
std::pair<std::vector<at::neuron::TensorDataRef>, std::vector<at::neuron::TensorContext>>
PrepareKernelTensors(const std::vector<torch::Tensor>& tensors, bool allow_non_contiguous) {
  std::vector<at::neuron::TensorDataRef> refs;
  std::vector<at::neuron::TensorContext> contexts;
  refs.reserve(tensors.size());
  contexts.reserve(tensors.size());

  for (const auto& t : tensors) {
    if (!allow_non_contiguous && !t.is_contiguous()) {
      throw std::runtime_error("Cannot process non-contiguous tensors");
    }
    void* ptr = const_cast<void*>(t.storage().data());
    if (t.is_contiguous()) {
      contexts.push_back(at::neuron::TensorContext::FromTensor(t));
    } else {
      // Non-contiguous tensor handling for skip_contiguous=true callers
      // (e.g. aten::contiguous, slice lowering).
      //
      // Background: normally all tensors are made contiguous before reaching
      // here. The C++ dispatch pipeline added skip_contiguous for ops whose
      // NEFF is compiled to handle the non-contiguous layout directly (the
      // lowering accounts for strides in the HLO prologue). We need to tell
      // the NRT runtime what physical memory region to map for the NEFF.
      //
      // physical_numel: the memory span covered by the view's strides.
      //   Computed as max(size[i] * stride[i]) across all dims — this gives
      //   the extent of the largest-stride dimension, which bounds the total
      //   span for standard non-overlapping strides.
      //   NOTE: this is an approximation. The exact formula would be
      //   1 + sum((size[i]-1) * stride[i]), but max() is safe because it
      //   can only overestimate (larger NRT slice), never underestimate.
      //   Minimum 1 for zero-stride (expand/broadcast) tensors.
      //
      // base_storage_offset: the start of the physical buffer within the
      //   allocation. A view's storage_offset may point into the middle of
      //   a row (e.g. x[2:5, 1:3] has offset=9 on a [10,4] tensor). We
      //   align down to the largest stride boundary to find the start of
      //   the outermost dimension's row. This works for both single-axis
      //   and multi-axis slices because max_stride corresponds to the
      //   outermost dimension, and view_offset % max_stride gives the
      //   within-row offset contributed by inner dimensions.
      //   Examples:
      //     x[2:5]       of [10,4]: offset=8,  max_stride=4, base=8
      //     x[2:5, 1:3]  of [10,4]: offset=9,  max_stride=4, base=8
      //     x[:, 1:3]    of [10,4]: offset=1,  max_stride=4, base=0
      //     x[1:4:2,::2] of [6,6]:  offset=6,  max_stride=12, base=0
      size_t physical_numel = 1;
      int64_t max_stride = 0;
      for (int64_t dim = 0; dim < t.dim(); ++dim) {
        size_t dim_extent =
            static_cast<size_t>(t.sizes()[dim]) * static_cast<size_t>(t.strides()[dim]);
        physical_numel = std::max(physical_numel, dim_extent);
        max_stride = std::max(max_stride, t.strides()[dim]);
      }
      size_t physical_bytes = physical_numel * t.element_size();

      size_t view_offset = static_cast<size_t>(t.storage_offset());
      size_t base_storage_offset =
          (max_stride > 0) ? view_offset - (view_offset % static_cast<size_t>(max_stride))
                           : view_offset;

      contexts.push_back(at::neuron::TensorContext{
          physical_numel, physical_bytes, static_cast<size_t>(t.element_size()), t.sizes().vec(),
          base_storage_offset, t.options().requires_grad(t.requires_grad())});
    }
    auto tensor_ptr = c10_neuron::NeuronCachingAllocator::findTensorPtr(ptr);
    refs.emplace_back(std::move(tensor_ptr), ptr);
  }

  return {std::move(refs), std::move(contexts)};
}

namespace {

// True when Executor._prepare_input changes this tensor: a CPU tensor goes to the device, a
// non-contiguous one is made contiguous, and a 64-bit or complex128 dtype is narrowed. Keep this
// in step with that method.
bool NeedsGraphInputPreparation(const at::Tensor& tensor) {
  if (tensor.device().type() == c10::DeviceType::CPU || !tensor.is_contiguous()) return true;
  switch (tensor.scalar_type()) {
    case at::kLong:
    case at::kUInt64:
    case at::kDouble:
    case at::kComplexDouble:
      return true;
    default:
      return false;
  }
}

// The kernel refs and contexts of a compiled graph's contiguous inputs or outputs. The runtime
// worker resolves each ref's NRT tensor from its address when it schedules the NEFF, so the refs
// carry the address only.
std::pair<std::vector<at::neuron::TensorDataRef>, std::vector<at::neuron::TensorContext>>
PrepareGraphTensors(const std::vector<torch::Tensor>& tensors) {
  std::vector<at::neuron::TensorDataRef> refs;
  std::vector<at::neuron::TensorContext> contexts;
  refs.reserve(tensors.size());
  contexts.reserve(tensors.size());
  for (const auto& t : tensors) {
    if (!t.is_contiguous()) {
      throw std::runtime_error("Cannot process non-contiguous tensors");
    }
    contexts.push_back(at::neuron::TensorContext::FromTensor(t));
    refs.emplace_back(nullptr, const_cast<void*>(t.storage().data()));
  }
  return {std::move(refs), std::move(contexts)};
}

}  // namespace

// Whitelist of view operations that only manipulate metadata
static const std::unordered_set<std::string> VIEW_OPS_WHITELIST = {
    // Basic reshaping
    "aten::view",
    "aten::reshape",
    "aten::flatten",

    // Dimension manipulation
    "aten::squeeze",
    "aten::unsqueeze",
    "aten::transpose",
    "aten::permute",

    // Slicing and indexing
    "aten::select",
    "aten::slice",
    "aten::narrow",
    "aten::split",
    "aten::chunk",

    // Advanced views
    "aten::expand",
    "aten::expand_as",
    "aten::as_strided",
    "aten::unfold",

    // Diagonal operations
    "aten::diagonal",
    "aten::diagonal_backward",

    // Complex/real views
    "aten::view_as_real",
    "aten::view_as_complex",
    "aten::real",
    "aten::imag",

    // Conjugate/neg views
    "aten::conj",
    "aten::_conj",
    "aten::_neg_view",

    // Alias operations
    "aten::alias",
    "aten::detach",

    // Shape operations
    "aten::view_as",
    "aten::reshape_as",

    // Matrix operations
    "aten::t",   // 2D transpose
    "aten::mT",  // Matrix transpose (batched)
    "aten::mH",  // Matrix Hermitian transpose
    "aten::adjoint",

    // Dimension rearrangement
    "aten::movedim",
    "aten::moveaxis",
    "aten::swapaxes",
    "aten::swapdims",
};

static c10::optional<c10::Device> FindPrivateUse1ReadInputDevice(
    const std::vector<c10::IValue>& args, const c10::FunctionSchema& schema) {
  const auto& schema_args = schema.arguments();
  TORCH_INTERNAL_ASSERT(args.size() == schema_args.size(),
                        "Expected one IValue per op schema argument");

  c10::optional<c10::Device> device;
  for (size_t i = 0; i < args.size() && !device.has_value(); ++i) {
    const auto& alias_info = schema_args[i].alias_info();
    if (alias_info && alias_info->isWrite()) continue;
    torch_neuronx::dispatch::ForEachTensor({args[i]}, [&](const at::Tensor& tensor) {
      if (!device.has_value() && tensor.device().type() == c10::DeviceType::PrivateUse1) {
        device = tensor.device();
      }
    });
  }
  return device;
}

// Unregistered ops can use CPU fallback for any dtype supported by CPU.
// NeuronDispatcher enforces the fallback policy for registered ops.
void neuron_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  auto op_name = c10::toString(op.schema().operator_name());

  const bool is_whitelisted_view = VIEW_OPS_WHITELIST.find(op_name) != VIEW_OPS_WHITELIST.end();

  // Cross-device out= guard. A write-aliased (out=/inplace) tensor on a device
  // different from the Neuron inputs is the same-device violation PyTorch
  // reports up front. Without this, at::native::cpu_fallback proceeds and later
  // fails in _copy_from_and_resize when copying the Neuron result into a
  // non-Neuron out (e.g. linalg cholesky/qr/svd with a CPU out=).
  {
    const auto& schema = op.schema();
    const auto n_args = schema.arguments().size();
    if (stack->size() >= n_args) {
      const auto args_begin = stack->size() - n_args;
      const std::vector<c10::IValue> args(stack->end() - n_args, stack->end());
      const auto in_dev = FindPrivateUse1ReadInputDevice(args, schema);
      if (in_dev.has_value()) {
        for (size_t i = 0; i < n_args; ++i) {
          const auto& info = schema.arguments()[i].alias_info();
          const bool is_write = info != nullptr && info->isWrite();
          if (!is_write) continue;
          const auto& v = (*stack)[args_begin + i];
          if (v.isTensor()) {
            const auto& t = v.toTensor();
            if (t.defined() && t.device() != *in_dev) {
              TORCH_CHECK(false,
                          "Expected all tensors to be on the same device, but the output tensor"
                          " is on ",
                          t.device().str(), " and the inputs are on ", in_dev->str());
            }
          }
        }
      }
    }
  }

  static const std::unordered_set<std::string> kSameDeviceReadInputOps = {
      "aten::linalg_householder_product",
      "aten::linalg_householder_product.out",
  };
  if (kSameDeviceReadInputOps.count(op_name) != 0) {
    const auto& schema_args = op.schema().arguments();
    const auto n_args = schema_args.size();
    TORCH_INTERNAL_ASSERT(stack->size() >= n_args,
                          "neuron_cpu_fallback: stack has fewer IValues than op schema args");
    const std::vector<c10::IValue> args(stack->end() - n_args, stack->end());
    const auto reference_device = FindPrivateUse1ReadInputDevice(args, op.schema());

    if (reference_device) {
      for (size_t i = 0; i < n_args; ++i) {
        const auto& alias_info = schema_args[i].alias_info();
        if (alias_info && alias_info->isWrite()) continue;
        torch_neuronx::dispatch::ForEachTensor({args[i]}, [&](const at::Tensor& tensor) {
          const bool is_cpu_scalar = tensor.device().is_cpu() && tensor.dim() == 0;
          TORCH_CHECK(is_cpu_scalar || tensor.device() == *reference_device,
                      "Expected all tensors to be on the same device, but argument '",
                      schema_args[i].name(), "' is on ", tensor.device().str(), " and expected ",
                      reference_device->str());
        });
      }
    }
  }

  at::native::cpu_fallback(op, stack);

  if (!is_whitelisted_view) {
    torch_neuronx::markFallbackLogged(op_name);
  }
}

// Device properties structure
struct __attribute__((visibility("hidden"))) NeuronDeviceProperties {
  std::string name;
  int64_t total_memory;
};

// Forward declarations
static void neuron_cleanup_atexit();

// The core reset helper that torch_neuronx/distributed/core_reset.py started at import.
// Every nrt_init waits for it, so no runtime init overlaps the helper's hold on the cores.
static std::mutex core_reset_mutex;
static std::string core_reset_claim;
static long core_reset_helper_pid = 0;
static unsigned long long core_reset_helper_start = 0;

static std::string read_file(const std::string& path) {
  std::ifstream f(path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Start time of a running process, or 0 if it exited (zombies count as exited).
static unsigned long long process_start(long pid) {
  std::string stat = read_file("/proc/" + std::to_string(pid) + "/stat");
  auto end = stat.rfind(')');
  if (end == std::string::npos) {
    return 0;
  }
  std::istringstream rest(stat.substr(end + 1));
  std::vector<std::string> fields{std::istream_iterator<std::string>(rest),
                                  std::istream_iterator<std::string>()};
  if (fields.size() < 20 || fields[0] == "Z" || fields[0] == "X") {
    return 0;
  }
  return std::stoull(fields[19]);
}

static void set_core_reset_wait(const std::string& claim, long helper_pid,
                                unsigned long long helper_start) {
  std::lock_guard<std::mutex> lock(core_reset_mutex);
  core_reset_claim = claim;
  core_reset_helper_pid = helper_pid;
  core_reset_helper_start = helper_start;
}

static void wait_core_reset_helper() {
  std::string claim;
  long pid;
  unsigned long long start;
  {
    std::lock_guard<std::mutex> lock(core_reset_mutex);
    claim = core_reset_claim;
    pid = core_reset_helper_pid;
    start = core_reset_helper_start;
    core_reset_helper_pid = 0;
  }
  if (pid <= 0 || start == 0) {
    return;
  }
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
  while (std::chrono::steady_clock::now() < deadline) {
    if (process_start(pid) != start || read_file(claim).find(" ok") != std::string::npos) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

// Runtime initialization
void neuron_init() {
  if (c10_neuron::is_initialized()) {
    return;
  }

  TORCH_CHECK(!c10_neuron::is_in_bad_fork(),
              "Neuron runtime should not be used after fork(); use spawn or num_workers=0.");

  // pthread_atfork (not Python's register_at_fork, which gates on a flag the
  // C++ op path never sets): fires in every forked child to poison inherited
  // runtime state so device ops fail fast.
  static std::once_flag atfork_once;
  std::call_once(atfork_once,
                 [] { pthread_atfork(nullptr, nullptr, [] { c10_neuron::mark_in_bad_fork(); }); });

  // Disable NRT's automatic OOM logging/file dumps. We control when to report
  // OOM ourselves (only on final OOM, not on every recoverable retry).
  setenv("NEURON_RT_ENABLE_DEVICE_MEMORY_OOM_LOG", "0", 0);  // 0 = don't overwrite if user set

  wait_core_reset_helper();

  // Compile-only: nrt_init failure is non-fatal; compilation uses streams only.
  NRT_STATUS status = nrt_init(NRT_FRAMEWORK_TYPE_PYTORCH,  // Framework type
                               "2.0",                       // Framework version (PyTorch version)
                               "1.0"                        // FAL version
  );

  if (status != NRT_SUCCESS) {
    if (!c10_neuron::is_compile_only()) {
      std::stringstream ss;
      ss << "Failed to initialize Neuron Runtime: status code " << status;
      throw std::runtime_error(ss.str());
    }
  }

  // DeviceIndex is int8_t; >127 devices overflows autograd's per-device vectors.
  if (status == NRT_SUCCESS) {
    int actual_devices = c10_neuron::device_count();
    const auto max_representable = std::numeric_limits<c10::DeviceIndex>::max();
    if (actual_devices > static_cast<int>(max_representable) + 1) {
      std::stringstream ss;
      ss << "Detected " << actual_devices
         << " Neuron devices (virtual neuron cores), but PyTorch's DeviceIndex"
            " is limited to "
         << static_cast<int>(max_representable)
         << ". This exceeds what PyTorch's PrivateUse1/autograd integration can"
            " safely handle and would cause failures during backward. "
            "Reduce the number of visible Neuron devices (e.g., via"
            " NEURON_RT_NUM_CORES or NEURON_RT_VISIBLE_CORES) or avoid"
            " configurations that expose >= 128 devices.";
      throw std::runtime_error(ss.str());
    }
  }

  at::neuron::InitializeStreamPools();

  c10_neuron::set_initialized(true);

  // Register cleanup function
  std::atexit(neuron_cleanup_atexit);
}

// Maybe initialize - this is what native functions should call
void maybe_lazy_init() {
  // fail fast (not deadlock) if used in a bad-forked child.
  TORCH_CHECK(!c10_neuron::is_in_bad_fork(),
              "Neuron runtime should not be used after fork(); use spawn or num_workers=0.");
  if (c10_neuron::is_initialized()) {
    return;
  }
  // Serialize first-touch init. Concurrent callers must not run nrt_init() at
  // the same time. Init once under a lock; later callers see it done.
  static std::mutex init_mutex;
  std::lock_guard<std::mutex> lock(init_mutex);
  if (!c10_neuron::is_initialized()) {
    neuron_init();
  }
}

// Register 'neuron' as the name for PrivateUse1 device type
void register_neuron_device() {
  // Another backend owns PrivateUse1; re-registering overwrites its allocator/hooks.
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  static bool registered = false;
  if (!registered) {
    c10::register_privateuse1_backend("neuron");

    // Register the allocator - needed for GetAllocator to work
    c10::SetAllocator(c10::DeviceType::PrivateUse1, c10_neuron::NeuronCachingAllocator::get());

    // Register custom StorageImpl creator for storage creation operations
    c10::SetStorageImplCreate(
        c10::DeviceType::PrivateUse1,
        [](c10::StorageImpl::use_byte_size_t use_byte_size, c10::SymInt size_bytes,
           c10::DataPtr data_ptr, c10::Allocator* allocator,
           bool resizable) -> c10::intrusive_ptr<c10::StorageImpl> {
          if (!allocator) {
            allocator = c10_neuron::NeuronCachingAllocator::get();
          }

          c10::intrusive_ptr<c10::StorageImpl> neuron_storage_impl;
          if (data_ptr.get() == nullptr) {
            // Constructor without data_ptr - let allocator handle allocation
            neuron_storage_impl = c10::make_intrusive<c10_neuron::NeuronStorageImpl>(
                use_byte_size, size_bytes.as_int_unchecked(), allocator, resizable);
          } else {
            // Constructor with data_ptr
            neuron_storage_impl = c10::make_intrusive<c10_neuron::NeuronStorageImpl>(
                use_byte_size, size_bytes.as_int_unchecked(), std::move(data_ptr), allocator,
                resizable);
          }

          return neuron_storage_impl;
        });

    // Register the hooks interface for autograd support
    at::RegisterPrivateUse1HooksInterface(torch_neuronx::get_neuron_hooks());
    registered = true;
  }
}

// Device management functions that delegate to NeuronDevice.cpp
int64_t neuron_getDeviceCount() { return static_cast<int64_t>(c10_neuron::device_count()); }

int64_t neuron_getCurrentDevice() { return static_cast<int64_t>(c10_neuron::current_device()); }

void neuron_setDevice(int64_t device_id) { c10_neuron::set_device(static_cast<int>(device_id)); }

// Get device properties for a specific device
NeuronDeviceProperties neuron_getDeviceProperties(int64_t device_id) {
  NeuronDeviceProperties props;

  props.name = at::neuron::utils::GetInstanceType();

  // Get memory info from runtime using VNC stats
  uint64_t bytes_limit = 0;
  if (c10_neuron::get_vnc_memory_stats(device_id, &bytes_limit, nullptr)) {
    props.total_memory = static_cast<int64_t>(bytes_limit);
  } else {
    torch_neuronx::NeuronLogger::getInstance().log(
        torch_neuronx::LogLevel::WARNING, torch_neuronx::LogCategory::MEMORY,
        "Failed to get VNC memory stats for device " + std::to_string(device_id) +
            ". Falling back to total_memory=0");
    props.total_memory = 0;
  }

  return props;
}

// Cleanup function
void mark_teardown_unsafe() { g_teardown_unsafe.store(true, std::memory_order_release); }

bool is_teardown_unsafe() { return g_teardown_unsafe.load(std::memory_order_acquire); }

void reset_teardown_unsafe_for_testing() {
  g_teardown_unsafe.store(false, std::memory_order_release);
}

void neuron_close() { nrt_close(); }

// Static cleanup function for atexit
static void neuron_cleanup_atexit() {
  if (is_teardown_unsafe()) {
    TORCH_NEURONX_ERROR(
        "A runtime call can still be running on the device. Skip Neuron runtime close.");
    return;
  }
  neuron_close();
}

}  // namespace torch_neuronx

// Register native functions with PyTorch dispatch
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // Another backend owns PrivateUse1; registering here overwrites its kernels.
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  m.impl("empty.memory_format", &at::native::empty_neuron);
  m.impl("empty_strided", &at::native::empty_strided_neuron);
  m.impl("new_empty", &at::native::new_empty_neuron);
  m.impl("resize_", &at::native::resize_neuron);
  m.impl("clone", &at::native::clone_neuron);
  m.impl("_local_scalar_dense", &at::native::_local_scalar_dense_neuron);
  // Copy operations
  // Moved to Python implementation via @neuron_op; C++ impl disabled.
  // m.impl("copy_", &torch_neuronx::copy_neuron);
  // m.impl("_to_copy", &torch_neuronx::_to_copy_neuron);
  m.impl("_copy_from_and_resize", &torch_neuronx::_copy_from_and_resize_neuron);
  // View operations
  m.impl("view", &torch_neuronx::view_neuron);
  m.impl("unfold", &torch_neuronx::unfold_neuron);
  m.impl("as_strided", &torch_neuronx::as_strided_neuron);
  m.impl("_reshape_alias", &torch_neuronx::_reshape_alias_neuron);
  m.impl("view_as_real", &torch_neuronx::view_as_real_neuron);
  m.impl("view_as_complex", &torch_neuronx::view_as_complex_neuron);
  m.impl("argsort.stable", &torch_neuronx::argsort_stable_neuron);
  // Set Operations
  // https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml#L8031-L8078
  m.impl("set_.source_Storage", &at::native::set_neuron);
  m.impl("set_.source_Storage_storage_offset", &at::native::set_storage_neuron);
  m.impl("set_.source_Tensor", &at::native::set_tensor_neuron);
  m.impl("set_.source_Tensor_storage_offset", &at::native::set_tensor_storage_offset_neuron);
  m.impl("set_", &at::native::set_empty_neuron);
  // Streams
  m.impl("record_stream", &torch_neuronx::record_stream_neuron);
  // Type Properties
  m.impl("_has_compatible_shallow_copy_type",
         &at::native::_has_compatible_shallow_copy_type_neuron);
}

namespace torch_neuronx {

// Flag to track if Python ops are registered
static bool g_python_ops_registered = false;

void set_python_ops_registered(bool registered) { g_python_ops_registered = registered; }

bool are_python_ops_registered() { return g_python_ops_registered; }

// Autograd function for contiguous — identity backward since contiguous
// is a layout-only change (same values, different memory layout).
struct ContiguousAutogradFn : public torch::autograd::Function<ContiguousAutogradFn> {
  static at::Tensor forward(torch::autograd::AutogradContext* ctx, const at::Tensor& self,
                            int64_t memory_format_int) {
    TORCH_NEURONX_DEBUG("[ContiguousAutogradFn::forward] ENTER", " shape=", self.sizes(),
                        " strides=", self.strides(), " is_contiguous=", self.is_contiguous(),
                        " requires_grad=", self.requires_grad(), " device=", self.device().str());
    auto memory_format = static_cast<c10::MemoryFormat>(memory_format_int);
    auto dispatch_key_set = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1);
    // Keep the Python keys when a TorchDispatchMode is active, so that the mode sees
    // this op once and not the internal ops of the contiguous path.
    if (c10::impl::TorchDispatchModeTLS::any_modes_set() &&
        !c10::impl::tls_is_dispatch_key_excluded(c10::DispatchKey::Python)) {
      dispatch_key_set = dispatch_key_set | c10::python_ks;
    }
    auto result = at::_ops::contiguous::redispatch(dispatch_key_set, self, memory_format);
    TORCH_NEURONX_DEBUG("[ContiguousAutogradFn::forward] EXIT", " result_shape=", result.sizes(),
                        " result_strides=", result.strides(),
                        " result_is_contiguous=", result.is_contiguous(),
                        " result_data_ptr=", result.data_ptr());
    return result;
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                 torch::autograd::variable_list grad_outputs) {
    auto& grad = grad_outputs[0];
    TORCH_NEURONX_DEBUG("[ContiguousAutogradFn::backward] ENTER", " grad_defined=", grad.defined(),
                        " grad_shape=", grad.defined() ? grad.sizes() : c10::IntArrayRef{},
                        " grad_strides=", grad.defined() ? grad.strides() : c10::IntArrayRef{},
                        " grad_is_contiguous=", grad.defined() && grad.is_contiguous(),
                        " grad_device=", grad.defined() ? grad.device().str() : "N/A",
                        " grad_data_ptr=", grad.defined() ? grad.data_ptr() : nullptr);
    // Identity — gradient passes through unchanged
    return {grad, at::Tensor()};
  }
};

// Contiguous implementation for AutogradPrivateUse1
at::Tensor contiguous_autograd_neuron(const at::Tensor& self, c10::MemoryFormat memory_format) {
  TORCH_NEURONX_DEBUG("[contiguous_autograd_neuron] ENTER", " shape=", self.sizes(),
                      " strides=", self.strides(), " is_contiguous=", self.is_contiguous(),
                      " requires_grad=", self.requires_grad(),
                      " is_python_dispatch=", self.unsafeGetTensorImpl()->is_python_dispatch(),
                      " device=", self.device().str());

  if (self.unsafeGetTensorImpl()->is_python_dispatch()) {
    // During dynamo tracing, just return a clone or the tensor itself
    if (self.is_contiguous(memory_format)) {
      return self;
    }
    return at::clone(self, memory_format);
  }

  // If already contiguous, return self (no autograd node needed)
  if (self.is_contiguous(memory_format)) {
    TORCH_NEURONX_DEBUG("[contiguous_autograd_neuron] already contiguous, returning self");
    return self;
  }

  // Use autograd Function to connect the output to the grad graph,
  // then redispatch to PrivateUse1 (DispatchContiguous) for execution.
  TORCH_NEURONX_DEBUG("[contiguous_autograd_neuron] dispatching via ContiguousAutogradFn");
  return ContiguousAutogradFn::apply(self, static_cast<int64_t>(memory_format));
}

// Simple autograd fallback that redispatches to the actual implementation
// This prevents the CPU fallback warning for operations that have implementations
void autograd_fallback(const c10::OperatorHandle& op, c10::DispatchKeySet dispatch_keys,
                       torch::jit::Stack* stack) {
  // Remove autograd keys and redispatch to the actual implementation
  auto new_keys = dispatch_keys & c10::after_autograd_keyset;
  op.redispatchBoxed(new_keys, stack);
}

}  // namespace torch_neuronx

// CPU fallback for unimplemented ops. Dispatcher aborts on duplicate
// PrivateUse1 fallback registration; gate on ownership. See Coexistence.h.
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&torch_neuronx::neuron_cpu_fallback>());
}

// Register autograd fallback that just redispatches
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&torch_neuronx::autograd_fallback>());
}

// Register contiguous for AutogradPrivateUse1 — redispatches to PrivateUse1
// (DispatchContiguous) so the C++ lowering path handles requires_grad tensors.
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  m.impl("contiguous", &torch_neuronx::contiguous_autograd_neuron);
}

// Register autocast fallback
TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
  if (torch_neuronx::privateuse1_owned_by_other()) {
    return;
  }
  m.fallback(torch::CppFunction::makeFallthrough());
}

// Python bindings
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Initialize the logger
  torch_neuronx::NeuronLogger::getInstance();
  // Register transformations explicitly (static initializer may not run)
  c10_neuron::lazy::RegisterTransformations();

  // Bind LoweringResult — single source of truth for the Python↔C++ schema.
  torch_neuronx::dispatch::BindLoweringResult(m);

  // NKI eager dispatch — bypasses HOP + boxed dispatch for eager mode.
  m.def("_nki_dispatch_eager", &torch_neuronx::dispatch::NkiDispatchEager, py::arg("tensor_args"),
        py::arg("kernel_idx"), py::arg("constant_args_key"), py::arg("grid"),
        py::arg("operand_output_aliases"), py::arg("has_collectives"));

  // Initialize Stream and Event base classes
  THNPStream_init(m.ptr());
  THNPEvent_init(m.ptr());

  // Define the device properties class for Python
  py::class_<torch_neuronx::NeuronDeviceProperties>(m, "NeuronDeviceProperties")
      .def_readonly("name", &torch_neuronx::NeuronDeviceProperties::name)
      .def_readonly("total_memory", &torch_neuronx::NeuronDeviceProperties::total_memory)
      .def("__repr__", [](const torch_neuronx::NeuronDeviceProperties& props) {
        return "<NeuronDeviceProperties(name='" + props.name +
               "', total_memory=" + std::to_string(props.total_memory) + ")>";
      });

  m.def("_register_device", &torch_neuronx::register_neuron_device,
        "Register neuron as a device type in PyTorch");
  m.def("_register_profiler", &at::neuron::registerNeuronProfiler,
        "Register Neuron profiler with libkineto");
  m.def("_set_python_ops_registered", &torch_neuronx::set_python_ops_registered,
        "Set flag indicating Python operations are registered");
  m.def(
      "_current_graph_task_keep_graph",
      []() { return torch::autograd::get_current_graph_task_keep_graph(); },
      "Return whether the current autograd GraphTask keeps its graph.");
  // Raw NRT memory operations for CPU fallback
  m.def(
      "_nrt_copy_raw_to_cpu",
      [](const at::Tensor& src, at::Tensor& dst, bool non_blocking = false) {
        torch_neuronx::utils::copy_neuron_to_cpu(src, dst, non_blocking);
      },
      "Copy raw data from Neuron device to CPU tensor");

  m.def(
      "_nrt_copy_cpu_to_raw",
      [](const at::Tensor& src, at::Tensor& dst, bool non_blocking = false) {
        torch_neuronx::utils::copy_cpu_to_neuron(src, dst, non_blocking);
      },
      "Copy raw data from CPU tensor to Neuron device");

  m.def(
      "_get_nrt_tensor_capsule",
      [](const at::Tensor& tensor) -> py::capsule {
        TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                    "Expected Neuron tensor, got ", tensor.device());

        // Get the storage implementation
        auto storage_impl = tensor.storage().unsafeGetStorageImpl();
        auto neuron_storage = static_cast<c10_neuron::NeuronStorageImpl*>(storage_impl);
        nrt_tensor_t* nrt_tensor = neuron_storage->neuron_tensor();

        // Check for null pointer before creating PyCapsule
        TORCH_CHECK(nrt_tensor != nullptr,
                    "Cannot get NRT tensor capsule: tensor data pointer is null. "
                    "This may indicate the tensor was not properly allocated or "
                    "the allocation operation has not completed yet. "
                    "Tensor shape: ",
                    tensor.sizes(), ", dtype: ", tensor.dtype(), ", device: ", tensor.device());

        // Return as a PyCapsule to avoid exposing raw pointer
        return py::capsule(nrt_tensor, "nrt_tensor_t");
      },
      "Get NRT tensor handle as a capsule");

  // High-level tensor copy helpers using NRT directly (no Tensor.to used)
  m.def(
      "_nrt_copy_cpu_to_neuron_tensor",
      [](const at::Tensor& src_cpu, at::Tensor& dst_neuron, bool non_blocking = false) {
        torch_neuronx::utils::copy_cpu_to_neuron(src_cpu, dst_neuron, non_blocking);
      },
      "Copy from CPU tensor to Neuron tensor using NRT", py::arg("src_cpu"), py::arg("dst_neuron"),
      py::arg("non_blocking") = false);
  m.def(
      "_nrt_copy_neuron_to_cpu_tensor",
      [](const at::Tensor& src_neuron, at::Tensor& dst_cpu, bool non_blocking = false) {
        torch_neuronx::utils::copy_neuron_to_cpu(src_neuron, dst_cpu, non_blocking);
      },
      "Copy from Neuron tensor to CPU tensor using NRT", py::arg("src_neuron"), py::arg("dst_cpu"),
      py::arg("non_blocking") = false);
  m.def(
      "_nrt_copy_neuron_to_neuron_tensor",
      [](const at::Tensor& src_neuron, at::Tensor& dst_neuron) {
        torch_neuronx::utils::copy_neuron_to_neuron(src_neuron, dst_neuron);
      },
      "Copy from Neuron tensor to Neuron tensor (same device) using NRT", py::arg("src_neuron"),
      py::arg("dst_neuron"));
  m.def(
      "_nrt_copy_strided_neuron_to_neuron",
      [](const at::Tensor& src_neuron, at::Tensor& dst_neuron) {
        torch_neuronx::utils::copy_strided_neuron_to_neuron(src_neuron, dst_neuron);
      },
      "Strided copy between Neuron tensors using only NRT — handles arbitrary src/dst strides. "
      "Never routes to the NKI kernel, so nki_strided_copy_ can fall back here without recursing.",
      py::arg("src"), py::arg("dst"));
  m.def(
      "_nki_copy_strided_neuron_to_neuron",
      [](const at::Tensor& src_neuron, at::Tensor& dst_neuron) {
        torch_neuronx::utils::nki_copy_strided_neuron_to_neuron(src_neuron, dst_neuron);
      },
      "Strided copy between Neuron tensors preferring the on-device NKI stride-S kernel, "
      "delegating to _nrt_copy_strided_neuron_to_neuron for patterns it does not handle. "
      "The default entry point for a strided copy.",
      py::arg("src"), py::arg("dst"));

  // ── Packed int64 utilities ──
  m.def(
      "_packed_int64_physical_view",
      [](const at::Tensor& t) -> at::Tensor {
        return torch_neuronx::packed_int64::physical_view(t);
      },
      "Create int32 physical view of a packed int64 tensor (zero-copy, shares storage)",
      py::arg("t"));
  m.def(
      "_packed_int64_execution_view",
      [](const at::Tensor& t) -> at::Tensor {
        return torch_neuronx::packed_int64::execution_view(t);
      },
      "Extract contiguous int32 low words from packed int64 tensor (device-side strided copy)",
      py::arg("t"));

  // Shared out= resize helper: resizes `out` to `target_shape` and emits the
  // same UserWarning as at::native::resize_output_check when `out` is
  // non-empty. Exposed to Python so the torch-mlir path can share the single
  // canonical warning string with the C++ dispatcher path.
  m.def(
      "_resize_output_with_warning",
      [](at::Tensor& out, std::vector<int64_t> target_shape) {
        torch_neuronx::dispatch::ResizeOutputWithWarning(out, target_shape);
      },
      "Resize an out= tensor with PyTorch's resize-output UserWarning on shape mismatch",
      py::arg("out"), py::arg("target_shape"));

  m.def("_is_epilogue_enabled", &torch_neuronx::IsEpilogueEnabled,
        "Check if operation epilogue is enabled (TORCH_NEURONX_ENABLE_EPILOGUE=1)");

  m.def("version", []() { return "0.1.0"; });
  m.def(
      "_get_default_generator",
      [](c10::DeviceIndex device_index) -> py::object {
        return py::reinterpret_steal<py::object>(THPGenerator_initDefaultGenerator(
            torch_neuronx::getDefaultNeuronGenerator(device_index)));
      },
      "Get the default generator for a Neuron device", py::arg("device_index") = -1);
  m.def("_get_default_generator_count", &torch_neuronx::getDefaultGeneratorCount,
        "Number of per-device default generators this process can access");
  m.def("_is_neuron_runtime_initialized", &c10_neuron::is_initialized,
        "Check if the runtime is initialized");
  m.def("_is_compile_only", &c10_neuron::is_compile_only,
        "Check if compile-only mode is enabled (compile without device/runtime)");
  m.def("_set_compile_only", &c10_neuron::set_compile_only, "Enable/disable compile-only mode",
        py::arg("value"));
  m.def("_privateuse1_owned_by_other", &torch_neuronx::privateuse1_owned_by_other,
        "True if another backend (e.g. libtorch_neuronx_lite) owns the PrivateUse1 "
        "device surface. Frozen snapshot taken at native's first static-init "
        "registration; Python-side registrations gate on this to match the C++ "
        "yield. See Coexistence.h.");
  m.def("_neuron_init", &torch_neuronx::neuron_init, "Initialize Neuron runtime");
  m.def("_set_core_reset_wait", &torch_neuronx::set_core_reset_wait,
        "Make the next nrt_init wait for this core reset helper", py::arg("claim"),
        py::arg("helper_pid"), py::arg("helper_start"));
  m.def("_neuron_getDeviceCount", &torch_neuronx::neuron_getDeviceCount,
        "Get the number of Neuron devices");
  m.def("_neuron_getCurrentDevice", &torch_neuronx::neuron_getCurrentDevice,
        "Get the current Neuron device");
  m.def("_neuron_setDevice", &torch_neuronx::neuron_setDevice, "Set the current Neuron device",
        py::arg("device_id"));
  m.def("_neuron_getDeviceProperties", &torch_neuronx::neuron_getDeviceProperties,
        "Get properties of a Neuron device", py::arg("device_id"));
  m.def("_neuron_close", &torch_neuronx::neuron_close,
        "Close Neuron runtime and clean up resources");

  // Local rank to vnc_id mapping functions
  m.def(
      "_set_local_world_size", [](int size) { c10_neuron::set_local_world_size(size); },
      "Set the local world size for vnc_id mapping", py::arg("size"));
  m.def(
      "_set_local_device_start_index", [](int id) { c10_neuron::set_local_device_start_index(id); },
      "Set the local start index for vnc_id mapping", py::arg("id"));
  m.def(
      "_set_world_size", [](int size) { c10_neuron::set_world_size(size); }, "Set the world size",
      py::arg("size"));
  m.def("_set_rank", [](int rank) { c10_neuron::set_rank(rank); }, "Set the rank", py::arg("rank"));
  m.def(
      "_get_vnc_id", [](int device_id) { return c10_neuron::get_vnc_id(device_id); },
      "Get vnc_id from device_id", py::arg("device_id"));
  m.def(
      "_vnc_count", []() { return c10_neuron::vnc_count(); },
      "Get the number of visible neuron cores");
  m.def(
      "_reset_vnc_count", []() { c10_neuron::reset_vnc_count(); },
      "Reset the cached vnc count so it re-queries NRT");

  // Stream management functions
  m.def(
      "_neuron_getCurrentStream",
      [](c10::DeviceIndex device_index) -> py::tuple {
        auto stream = at::neuron::getCurrentNeuronStream(device_index);
        return py::make_tuple(stream.id(), stream.device_index(),
                              static_cast<int64_t>(stream.device().type()));
      },
      "Get current stream for device", py::arg("device_index") = -1);

  m.def(
      "_neuron_getDefaultStream",
      [](c10::DeviceIndex device_index) -> py::tuple {
        auto stream = at::neuron::getDefaultNeuronStream(device_index);
        return py::make_tuple(stream.id(), stream.device_index(),
                              static_cast<int64_t>(stream.device().type()));
      },
      "Get default stream for device", py::arg("device_index") = -1);

  m.def(
      "_neuron_setStream",
      [](c10::StreamId stream_id, c10::DeviceIndex device_index, int64_t device_type) {
        TORCH_CHECK(device_type == static_cast<int64_t>(c10::DeviceType::PrivateUse1),
                    "Expected Neuron device type");
        if (c10_neuron::current_device() != device_index) {
          c10_neuron::set_device(device_index);
        }
        auto stream =
            at::neuron::NeuronStream(stream_id, device_index, at::neuron::NeuronStream::UNCHECKED);
        at::neuron::setCurrentNeuronStream(stream);
      },
      "Set current stream", py::arg("stream_id"), py::arg("device_index"), py::arg("device_type"));

  m.def(
      "_neuron_synchronize",
      [](c10::DeviceIndex device_index, bool wait_off_stream) {
        at::neuron::synchronize(device_index);
        // The user-facing syncs and NeuronGuardImpl::synchronizeDevice wait for P2P Works.
        // An internal caller passes wait_off_stream=False, see synchronize_off_stream.
        if (wait_off_stream) {
          py::gil_scoped_release no_gil;
          at::neuron::synchronize_off_stream(device_index);
        }
        if (auto* dump = at::neuron::OpTimelineDump::Get()) dump->RequestFlush();
      },
      "Synchronize all streams and RDMA P2P Works on device", py::arg("device_index") = -1,
      py::arg("wait_off_stream") = true);

  m.def(
      "_init_op_timeline",
      [](const std::string& version) { at::neuron::OpTimelineDump::Initialize(version); },
      "Start the op timeline dump and the compile stats when TORCH_NEURONX_OP_TIMELINE is 1",
      py::arg("version"));

  m.def(
      "_compile_stats_json",
      []() -> std::string {
        auto* stats = at::neuron::CompileStats::Get();
        if (stats == nullptr) return "";
        py::gil_scoped_release release;
        return stats->ToJson();
      },
      "Return the compile stats as JSON text, or an empty string when the stats are off");

  // Bind the lazy per-op error context handed to Python error handlers. Its
  // accessors materialize tensors to CPU only when asked; shapes/scalars come
  // from metadata with no copy. See torch_neuronx/python_ops/op_error_handlers.py.
  py::class_<at::neuron::OpErrorContext>(m, "OpErrorContext")
      .def(
          "shape",
          [](const at::neuron::OpErrorContext& ctx, size_t arg_index) {
            py::list out;
            for (int64_t d : ctx.Shape(arg_index)) {
              out.append(d);
            }
            return out;
          },
          "Shape of the arg_index-th positional arg (a tensor). Metadata only.",
          py::arg("arg_index"))
      .def(
          "scalar",
          [](const at::neuron::OpErrorContext& ctx, size_t arg_index) {
            return torch::jit::toPyObject(ctx.Scalar(arg_index));
          },
          "Value of the arg_index-th positional arg (a scalar).", py::arg("arg_index"))
      .def("tensor", &at::neuron::OpErrorContext::Tensor,
           "Copy the arg_index-th positional arg (a single tensor) to CPU.", py::arg("arg_index"))
      .def(
          "tensor_list",
          [](const at::neuron::OpErrorContext& ctx, size_t arg_index) {
            py::list out;
            for (auto& t : ctx.TensorList(arg_index)) {
              out.append(t);
            }
            return out;
          },
          "Copy the arg_index-th positional arg (a tensor list) to CPU.", py::arg("arg_index"));

  m.def(
      "_register_error_handler_invoker",
      [](py::object invoker) {
        // Leak the py::object so its destructor never runs without the GIL
        // (e.g. at interpreter shutdown); the std::function holds only a raw
        // pointer, so it is itself trivially destructible.
        auto* held = new py::object(std::move(invoker));
        at::neuron::OpErrorHandler::RegisterInvoker(
            [held](const std::string& op_name, at::neuron::OpErrorContext& ctx) {
              py::gil_scoped_acquire gil;
              // Pass ctx by reference; the handler must not retain it (it is a
              // stack object valid only for this call). Calls
              // op_error_handlers._invoke, which may raise.
              (*held)(op_name, py::cast(&ctx, py::return_value_policy::reference));
            });
      },
      "Register the Python invoker(op_name, ctx) for per-op error handlers.", py::arg("invoker"));

  // Int64 policy initialization — populates C++ lookup tables from Python.
  // The active mode is read from TORCH_NEURONX_INT64_MODE via GetInt64Mode();
  // these tables only carry the per-op native/unsupported classification.
  m.def(
      "_init_int64_policy",
      [](std::vector<std::string> native_ops, std::vector<std::string> unsupported_ops) {
        std::unordered_set<std::string> n(native_ops.begin(), native_ops.end());
        std::unordered_set<std::string> u(unsupported_ops.begin(), unsupported_ops.end());
        torch_neuronx::dispatch::InitInt64Policy(n, u);
      },
      "Initialize per-op int64 policy tables for C++ dispatch (mode is read from "
      "TORCH_NEURONX_INT64_MODE via GetInt64Mode)",
      py::arg("native_ops"), py::arg("unsupported_ops"));

  // Test-only: override the process int64 mode in-place so the pytest harness
  // can exercise every mode in one process (conftest.py int64_mode marker).
  // Pass one of: "cpu_bounce", "native", "packed", "native_strict". Production
  // code never calls this; the mode otherwise comes from the env once at init.
  // Mirror with Python reset_int64_mode_cache() so both layers agree.
  m.def(
      "_set_int64_mode_for_testing",
      [](const std::string& mode) {
        namespace d = torch_neuronx::dispatch;
        if (mode == "cpu_bounce") {
          d::SetInt64ModeForTesting(d::Int64Mode::kCpuBounce);
        } else if (mode == "native") {
          d::SetInt64ModeForTesting(d::Int64Mode::kNative);
        } else if (mode == "packed") {
          d::SetInt64ModeForTesting(d::Int64Mode::kPacked);
        } else if (mode == "native_strict") {
          d::SetInt64ModeForTesting(d::Int64Mode::kNativeStrict);
        } else if (mode == "cpu_fallback") {
          d::SetInt64ModeForTesting(d::Int64Mode::kCpuFallback);
        } else {
          throw std::invalid_argument(
              "Invalid int64 mode '" + mode +
              "'. Valid: cpu_bounce, native, packed, native_strict, cpu_fallback.");
        }
      },
      "TEST ONLY: override the C++ int64 dispatch mode for the current process.", py::arg("mode"));

  // Test-only: re-parse TORCH_NEURONX_INT64_MODE into the C++ mode storage.
  m.def("_reset_int64_mode_from_env", &torch_neuronx::dispatch::ResetInt64ModeFromEnv,
        "TEST ONLY: re-read TORCH_NEURONX_INT64_MODE into the C++ mode storage.");

  m.def(
      "_dynamic_nki_allow_list",
      []() {
        std::vector<std::string> names;
        for (std::string_view name : torch_neuronx::dispatch::kDynNkiAllowList) {
          names.emplace_back(name);
        }
        return names;
      },
      "Ops that may get a dynamic NKI kernel while TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST is on.");

  m.def(
      "_dynamic_nki_shape_gates",
      []() {
        namespace d = torch_neuronx::dispatch;
        auto names = [](const auto& list) {
          std::vector<std::string> out;
          for (std::string_view name : list) {
            out.emplace_back(name);
          }
          return out;
        };
        const auto& g = d::g_dyn_nki_shape_gates;
        py::dict thresholds;
        thresholds["POW2_SPLIT_MIN"] = g.pow2_split_min;
        thresholds["CLIFF_MIN_BYTES"] = g.cliff_min_bytes;
        thresholds["CLIFF_ALIGN_BYTES"] = g.cliff_align_bytes;
        thresholds["LANE_MIN_NUMEL"] = g.lane_min_numel;
        thresholds["LANE_CLAMP_MIN_NUMEL"] = g.lane_clamp_min_numel;
        thresholds["LANE_MAX_NUMEL"] = g.lane_max_numel;
        py::dict gates;
        gates["row_split_ops"] = py::cast(names(d::kDynNkiRowSplitOps));
        gates["lane_ops"] = py::cast(names(d::kDynNkiLaneOps));
        gates["thresholds"] = thresholds;
        return gates;
      },
      "Op names and shape thresholds of the row split and lane dynamic NKI adapters.");

  m.def(
      "_set_dynamic_nki_shape_gate",
      [](const std::string& name, int64_t value) {
        auto& g = torch_neuronx::dispatch::g_dyn_nki_shape_gates;
        int64_t* field = name == "POW2_SPLIT_MIN"         ? &g.pow2_split_min
                         : name == "CLIFF_MIN_BYTES"      ? &g.cliff_min_bytes
                         : name == "CLIFF_ALIGN_BYTES"    ? &g.cliff_align_bytes
                         : name == "LANE_MIN_NUMEL"       ? &g.lane_min_numel
                         : name == "LANE_CLAMP_MIN_NUMEL" ? &g.lane_clamp_min_numel
                         : name == "LANE_MAX_NUMEL"       ? &g.lane_max_numel
                                                          : nullptr;
        TORCH_CHECK(field != nullptr, "unknown dynamic NKI shape gate: ", name);
        *field = value;
      },
      "TEST ONLY: set one threshold of the C++ shape pre-check.");

  m.def(
      "_set_dynamic_nki_unrestricted",
      [](bool on) {
        bool prev = torch_neuronx::dispatch::g_dyn_nki_unrestricted;
        torch_neuronx::dispatch::g_dyn_nki_unrestricted = on;
        return prev;
      },
      "Let every op on this thread reach the dynamic NKI dispatch. Returns the previous value.");

  // CPU fallback helper for the python-dispatch path.
  // Mirrors what neuron_cpu_fallback / NeuronDispatcher do for the C++ path,
  // by dispatching through PyTorch's at::native::cpu_fallback. Honors out=,
  // inplace, multi-return, and schema-based kwarg filtering.
  m.def("_cpu_fallback", &torch_neuronx::dispatch::RunCpuFallback,
        "Run an aten op via at::native::cpu_fallback. "
        "Used by python_ops/torch_mlir/op_impl.py when Int64Policy decides to "
        "fall back to CPU. The first argument is the full op name with overload, "
        "e.g. 'aten::mm.out'; remaining args/kwargs are forwarded to the op.");

  // Expose allocator submodule temporarily for testing
  // ToDo: Remove this later
  py::module allocator_m = m.def_submodule("NeuronCachingAllocator", "Neuron memory allocator");
  allocator_m.def(
      "get",
      []() -> py::object {
        c10::Allocator* allocator = c10_neuron::NeuronCachingAllocator::get();
        // Return as opaque pointer - Python will hold a reference but can't call methods directly
        return py::cast(allocator, py::return_value_policy::reference);
      },
      "Get the Neuron allocator instance");
  allocator_m.def("emptyCache", &c10_neuron::NeuronCachingAllocator::emptyCache,
                  "Empty the allocator cache");
  allocator_m.def("getCachedBlocks", &c10_neuron::NeuronCachingAllocator::getCachedBlocks,
                  "Get the number of cached memory blocks");
  allocator_m.def(
      "findTensor",
      [](py::int_ ptr) -> py::object {
        uintptr_t int_ptr = ptr.cast<uintptr_t>();
        void* data_ptr = reinterpret_cast<void*>(int_ptr);
        nrt_tensor_t* tensor = c10_neuron::NeuronCachingAllocator::findTensor(data_ptr);
        if (tensor) {
          // Return as opaque pointer (integer) that can be passed to krtlib
          return py::int_(reinterpret_cast<uintptr_t>(tensor));
        }
        return py::none();
      },
      "Find the nrt_tensor_t* for a given data pointer", py::arg("data_ptr"));

  // A dispatch, functional or functorch mode needs its own tensor, so return None under one.
  // Compile-only mode runs no kernel, so return None there too, also for a value already written.
  m.def(
      "_cached_scalar_tensor",
      [](py::handle value, at::ScalarType dtype,
         std::optional<c10::DeviceIndex> device_index) -> std::optional<at::Tensor> {
        if (c10_neuron::is_compile_only() || c10::impl::TorchDispatchModeTLS::any_modes_set() ||
            c10::impl::tls_is_dispatch_key_included(c10::DispatchKey::PreDispatch) ||
            c10::impl::tls_is_dispatch_key_included(c10::DispatchKey::Functionalize) ||
            c10::impl::tls_is_dispatch_key_included(
                c10::DispatchKey::FuncTorchDynamicLayerFrontMode) ||
            c10::impl::tls_is_dispatch_key_included(
                c10::DispatchKey::FuncTorchDynamicLayerBackMode)) {
          return std::nullopt;
        }
        // pybind11 cannot load a c10::Scalar, so convert the Python number here. bool is an int.
        c10::Scalar scalar = py::isinstance<py::bool_>(value)  ? c10::Scalar(value.cast<bool>())
                             : py::isinstance<py::int_>(value) ? c10::Scalar(value.cast<int64_t>())
                                                               : c10::Scalar(value.cast<double>());
        return c10_neuron::NeuronCachingAllocator::createCachedScalarTensor(
            scalar, dtype, device_index.value_or(-1));
      },
      "Return the device tensor of a scalar from the scalar cache, or None", py::arg("value"),
      py::arg("dtype"), py::arg("device_index") = py::none());

  m.def(
      "_nrt_barrier",
      [](py::int_ device_id, py::int_ global_device_id, py::int_ global_device_count) {
        nrt_barrier_impl(device_id, global_device_id, global_device_count);
      },
      "Execute barrier across all the devices", py::arg("device_id"), py::arg("global_device_id"),
      py::arg("global_device_count"));

  // Expose logging functions
  m.def(
      "_log_executed_op",
      [](const std::string& op_name) {
        // Log only once per unique operation
        if (torch_neuronx::shouldLogExecuted(op_name)) {
          torch_neuronx::NeuronLogger::getInstance().log(
              torch_neuronx::LogLevel::INFO, torch_neuronx::LogCategory::OPERATOR_EXECUTED,
              "Operator '" + op_name + "' executed on Neuron");
          torch_neuronx::markExecutedLogged(op_name);
        }
      },
      "Log an operation that was executed on Neuron device (deduplicated)", py::arg("op_name"));

  m.def(
      "_log_offloaded_op",
      [](const std::string& op_name) {
        // Log only once per unique operation
        if (torch_neuronx::shouldLogFallback(op_name)) {
          torch_neuronx::NeuronLogger::getInstance().log(
              torch_neuronx::LogLevel::WARNING, torch_neuronx::LogCategory::OPERATOR_FALLBACK,
              "Operator '" + op_name + "' fell back to CPU");
          torch_neuronx::markFallbackLogged(op_name);
        }
      },
      "Log an operation that fell back to CPU (deduplicated)", py::arg("op_name"));

  // NEFF cache logging functions
  m.def(
      "_log_neff_cache_hit",
      [](const std::string& cache_key) {
        torch_neuronx::NeuronLogger::getInstance().log(
            torch_neuronx::LogLevel::INFO, torch_neuronx::LogCategory::NEFF_CACHE,
            "[NEFF_CACHE] Cache HIT for key: " + cache_key);
      },
      "Log a NEFF cache hit", py::arg("cache_key"));

  m.def(
      "_log_neff_cache_miss",
      [](const std::string& cache_key) {
        torch_neuronx::NeuronLogger::getInstance().log(
            torch_neuronx::LogLevel::INFO, torch_neuronx::LogCategory::NEFF_CACHE,
            "[NEFF_CACHE] Cache MISS for key: " + cache_key);
      },
      "Log a NEFF cache miss", py::arg("cache_key"));

  m.def(
      "_log_neff_cache_store",
      [](const std::string& cache_key) {
        torch_neuronx::NeuronLogger::getInstance().log(
            torch_neuronx::LogLevel::INFO, torch_neuronx::LogCategory::NEFF_CACHE,
            "[NEFF_CACHE] Storing NEFF for key: " + cache_key);
      },
      "Log a NEFF cache store operation", py::arg("cache_key"));

  // Op tracking API for testing
  m.def(
      "_get_fallback_ops",
      []() {
        auto ops = torch_neuronx::getFallbackOps();
        return py::list(py::cast(ops));
      },
      "Get the list of operations that fell back to CPU");

  m.def(
      "_get_executed_ops",
      []() {
        auto ops = torch_neuronx::getExecutedOps();
        return py::list(py::cast(ops));
      },
      "Get the list of operations that executed on Neuron");

  m.def("_clear_op_tracking", &torch_neuronx::clearOpTracking,
        "Clear fallback, executed, and concatenated operation tracking");

  m.def(
      "_get_concatenated_ops",
      []() {
        auto ops = torch_neuronx::getConcatenatedOps();
        py::dict result;
        for (const auto& [concat_name, original_names] : ops) {
          result[py::cast(concat_name)] = py::cast(original_names);
        }
        return result;
      },
      "Get mapping of concatenated op names to their original constituent op names");

  m.attr("_CONCAT_RECORD_LIMIT") = torch_neuronx::kConcatRecordLimit;
  m.attr("_CONCAT_SAMPLE_LIMIT") = torch_neuronx::kConcatSampleLimit;
  m.attr("_CONCAT_PROFILE_TYPE_LIMIT") = torch_neuronx::kConcatProfileTypeLimit;

  m.def(
      "_set_concatenation_metrics_enabled",
      [](bool enabled, size_t max_records) {
        torch_neuronx::ConcatenationMetrics::getInstance().configure(enabled, max_records);
      },
      py::arg("enabled"), py::arg("max_records") = torch_neuronx::kConcatRecordLimit);

  m.def("_get_concatenation_metrics", [] {
    auto& metrics = torch_neuronx::ConcatenationMetrics::getInstance();
    py::dict result;
    result["enabled"] = metrics.is_enabled();
    result["counters"] = py::cast(metrics.counters());
    result["completed_group_size_histogram"] = py::cast(metrics.completed_group_sizes());
    result["dropped_definitions"] =
        torch_neuronx::ConcatenatedOpTracker::getInstance().dropped_records();
    return result;
  });

  m.def("_clear_concatenation_counters",
        [] { torch_neuronx::ConcatenationMetrics::getInstance().clear(); });
  m.def("_clear_concatenation_diagnostics", [] {
    torch_neuronx::ConcatenationGroupTracker::getInstance().clear();
    torch_neuronx::ConcatenatedOpTracker::getInstance().clear();
    torch_neuronx::ConcatenationProfiler::getInstance().clear();
  });

  m.def(
      "_get_concatenation_group_metrics",
      []() {
        auto snapshot = torch_neuronx::ConcatenationGroupTracker::getInstance().snapshot();
        py::list groups;
        for (const auto& group : snapshot.groups) {
          py::dict row;
          row["group_id"] = group.group_id;
          row["original_op_count"] = group.original_op_count;
          row["device_id"] = group.device_id;
          row["stream_id"] = group.stream_id;
          row["state"] = torch_neuronx::ConcatGroupEventName(group.state);
          row["device_submitted"] = group.device_submitted;
          groups.append(row);
        }
        py::list fallbacks;
        for (const auto& fallback : snapshot.fallbacks) {
          py::dict row;
          row["fallback_id"] = fallback.fallback_id;
          row["reason"] = torch_neuronx::ConcatFallbackReasonName(fallback.reason);
          row["original_op_count"] = fallback.original_op_count;
          fallbacks.append(row);
        }
        py::dict result;
        result["groups"] = groups;
        result["fallbacks"] = fallbacks;
        result["dropped_records"] = snapshot.dropped_records;
        return result;
      },
      "Get group and buffer fallback records. Synchronize first for completed results.");

  m.def(
      "_get_concatenated_op_execution_counts",
      []() {
        auto counts = torch_neuronx::getConcatenatedOpExecutionCounts();
        py::dict result;
        for (const auto& [op_name, count] : counts) {
          result[py::cast(op_name)] = py::cast(count);
        }
        return result;
      },
      "Get legacy group-formation counts by operation name. These are not execution or cache "
      "counts.");

  m.def(
      "_get_concatenation_profiles",
      []() {
        auto profiles = torch_neuronx::getConcatenationProfiles();
        py::dict result;
        for (const auto& [op_name, profile] : profiles) {
          py::dict profile_dict;
          profile_dict["merge_times_ns"] = py::cast(profile.merge_times_ns);
          profile_dict["group_sizes"] = py::cast(profile.group_sizes);
          profile_dict["invocation_count"] = py::cast(profile.invocation_count);
          profile_dict["dropped_samples"] =
              profile.invocation_count - profile.merge_times_ns.size();
          result[py::cast(op_name)] = profile_dict;
        }
        return result;
      },
      "Get per-concatenation-type profiling data (merge times, group sizes, invocation counts)");

  m.def(
      "_set_concatenation_profiling_enabled",
      [](bool enabled, size_t max_samples, size_t max_types) {
        torch_neuronx::ConcatenationProfiler::getInstance().set_enabled(enabled, max_samples,
                                                                        max_types);
      },
      "Set bounded concat timing collection. Synchronize before a change.", py::arg("enabled"),
      py::arg("max_samples") = torch_neuronx::kConcatSampleLimit,
      py::arg("max_types") = torch_neuronx::kConcatProfileTypeLimit);

  m.def("_get_concatenation_profiling_status",
        [] { return torch_neuronx::ConcatenationProfiler::getInstance().status(); });

  m.def(
      "_is_concatenation_profiling_enabled",
      []() { return torch_neuronx::ConcatenationProfiler::getInstance().is_enabled(); },
      "Check if per-type concatenation profiling is enabled");

  // ============================================================================
  // NeuronDispatcher — C++ dispatch registration
  // ============================================================================
  //
  // skip_cache: a VALUE_DEPENDENT op reads a tensor value in its preprocessing and puts
  // what it read into the graph. masked_select takes the output size from mask.sum();
  // one_hot takes num_classes from torch.max(x). The dispatch cache key is
  // (op_name, shapes, dtypes, strides, static_args) and holds none of those values, so a
  // replay returns the wrong shape. skip_cache makes the dispatcher call lower_func on
  // every invocation. Python derives it from preprocessing=Preprocessing.VALUE_DEPENDENT.
  // cache_if_set_argnames: with skip_cache, a call is cached when each named static arg is
  // set. The value then comes from the call, so the cache key holds it.
  m.def(
      "_register_neuron_op",
      [](const std::string& op_name, py::object python_wrapper, py::object lower_func,
         std::vector<int64_t> static_argnums, std::vector<std::string> static_argnames,
         bool skip_cache, py::object lowering_result_transform,
         std::vector<std::string> cache_if_set_argnames, py::object broadcast_fn,
         py::object cpu_fallback_if, py::object validate_inputs) {
        torch_neuronx::dispatch::NeuronDispatcher::Instance().RegisterOp(
            op_name, std::move(python_wrapper), std::move(lower_func), std::move(static_argnums),
            std::move(static_argnames), skip_cache, std::move(lowering_result_transform),
            std::move(cache_if_set_argnames), std::move(broadcast_fn), std::move(cpu_fallback_if),
            std::move(validate_inputs));
      },
      "Register an op with the C++ NeuronDispatcher.\n"
      "  python_wrapper: Full Python execution fallback (Phase 1)\n"
      "  lower_func: kernel.lower(*args) → LoweringResult (for cache path)\n"
      "  lowering_result_transform: Optional output metadata callback\n"
      "  static_argnums: Positional arg indices that are compile-time constants\n"
      "  static_argnames: Kwarg names that are compile-time constants\n"
      "  skip_cache: If true, always call lower_func (never cache the lowering result)\n"
      "  cache_if_set_argnames: With skip_cache, cache a call when all these static args are set\n"
      "  broadcast_fn: Optional callback for a broadcast tensor argument; None continues\n"
      "  cpu_fallback_if: Optional predicate over the logical args; True runs the op on CPU\n"
      "  validate_inputs: Optional validate_static_inputs; runs before a dispatch record is used",
      py::arg("op_name"), py::arg("python_wrapper"), py::arg("lower_func") = py::none(),
      py::arg("static_argnums") = std::vector<int64_t>{},
      py::arg("static_argnames") = std::vector<std::string>{}, py::arg("skip_cache") = false,
      py::arg("lowering_result_transform") = py::none(),
      py::arg("cache_if_set_argnames") = std::vector<std::string>{},
      py::arg("broadcast_fn") = py::none(), py::arg("cpu_fallback_if") = py::none(),
      py::arg("validate_inputs") = py::none());

  m.def(
      "_get_neuron_dispatcher_ops",
      []() -> py::list {
        auto ops = torch_neuronx::dispatch::NeuronDispatcher::Instance().GetRegisteredOps();
        return py::cast(ops);
      },
      "Get list of ops registered through the C++ NeuronDispatcher");

  m.def(
      "_generate_cache_key",
      [](const std::string& op_name, py::tuple args, py::dict kwargs,
         std::vector<int64_t> static_argnums_vec, std::vector<std::string> static_argnames_vec) {
        std::unordered_set<size_t> sa_set(static_argnums_vec.begin(), static_argnums_vec.end());
        std::unordered_set<std::string> sn_set(static_argnames_vec.begin(),
                                               static_argnames_vec.end());
        return at::neuron::CacheKeyGenerator::GenerateFromPython(op_name, args, kwargs, sa_set,
                                                                 sn_set);
      },
      "Generate a dispatch cache key from Python arguments.\n"
      "  op_name: Operation name (e.g. 'aten.add.Tensor')\n"
      "  args: Positional arguments (tensors, scalars, lists)\n"
      "  kwargs: Keyword arguments\n"
      "  static_argnums: Positional arg indices whose VALUES go in the key\n"
      "  static_argnames: Kwarg names whose VALUES go in the key",
      py::arg("op_name"), py::arg("args"), py::arg("kwargs") = py::dict(),
      py::arg("static_argnums") = std::vector<int64_t>{},
      py::arg("static_argnames") = std::vector<std::string>{});

  m.def(
      "_get_instance_type", []() -> std::string { return at::neuron::utils::GetInstanceType(); },
      "Get the instance info from Neuron runtime");

  m.def(
      "_get_platform_target",
      []() -> std::string { return at::neuron::utils::GetPlatformTarget(); },
      "Get the platform target");

  m.def(
      "_get_logical_neuron_cores",
      []() -> std::string { return at::neuron::utils::GetLogicalNeuronCores(); },
      "Get the logical neuron cores setting");

  // Compilation cache statistics API
  m.def(
      "_get_compilation_cache_stats",
      []() -> py::dict {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        auto* metrics_arena = at::neuron::metrics::NeuronMetricsArena::Get();

        py::dict result;

        // Get counter values from centralized metrics
        auto in_memory_hits_data = metrics_arena->GetCounter("CompilationCache.InMemoryHits");
        auto in_memory_misses_data = metrics_arena->GetCounter("CompilationCache.InMemoryMisses");
        auto persistent_hits_data = metrics_arena->GetCounter("CompilationCache.PersistentHits");
        auto persistent_misses_data =
            metrics_arena->GetCounter("CompilationCache.PersistentMisses");
        auto evictions_data = metrics_arena->GetCounter("CompilationCache.Evictions");
        auto total_compilations_data =
            metrics_arena->GetCounter("CompilationCache.TotalCompilations");

        int64_t in_memory_hits = in_memory_hits_data ? in_memory_hits_data->Value() : 0;
        int64_t in_memory_misses = in_memory_misses_data ? in_memory_misses_data->Value() : 0;
        int64_t persistent_hits = persistent_hits_data ? persistent_hits_data->Value() : 0;
        int64_t persistent_misses = persistent_misses_data ? persistent_misses_data->Value() : 0;
        int64_t evictions = evictions_data ? evictions_data->Value() : 0;
        int64_t total_compilations = total_compilations_data ? total_compilations_data->Value() : 0;

        // Compute aggregate hits/misses for backward compatibility
        int64_t cache_hits = in_memory_hits + persistent_hits;
        int64_t cache_misses = in_memory_misses + persistent_misses;

        size_t total_entries = cache.GetCacheSize();

        // Get metric data for timing and memory
        auto compilation_time_metric = metrics_arena->GetMetric("CompilationCache.CompilationTime");
        auto memory_usage_metric = metrics_arena->GetMetric("CompilationCache.MemoryUsage");

        double total_compilation_time_us = 0.0;
        size_t total_samples = 0;
        if (compilation_time_metric) {
          compilation_time_metric->Samples(&total_compilation_time_us, &total_samples);
        }

        double memory_usage_bytes = 0.0;
        size_t memory_samples = 0;
        if (memory_usage_metric) {
          memory_usage_metric->Samples(&memory_usage_bytes, &memory_samples);
        }

        // Calculate derived statistics
        int64_t total_requests = cache_hits + cache_misses;
        double hit_rate = total_requests > 0 ? (double)cache_hits / total_requests : 0.0;

        // Get cache configuration (these are still stored in the cache object)
        size_t max_cache_size_bytes = cache.GetMaxCacheSizeBytes();
        size_t max_cache_entries = cache.GetMaxCacheEntries();

        // Get current memory usage from cache directly
        size_t current_memory_usage = cache.GetMemoryUsageBytes();
        double memory_utilization_ratio =
            max_cache_size_bytes > 0 ? (double)current_memory_usage / max_cache_size_bytes : 0.0;

        // Populate result dictionary
        result["total_entries"] = total_entries;
        result["in_memory_hits"] = in_memory_hits;
        result["in_memory_misses"] = in_memory_misses;
        result["persistent_hits"] = persistent_hits;
        result["persistent_misses"] = persistent_misses;
        result["cache_hits"] = cache_hits;
        result["cache_misses"] = cache_misses;
        result["hit_rate"] = hit_rate;
        result["memory_usage_bytes"] = current_memory_usage;
        result["total_compilation_time_ms"] =
            total_compilation_time_us / 1000.0;  // Convert µs to ms
        result["evictions_performed"] = evictions;
        result["total_compilations"] = total_compilations;
        result["max_cache_size_bytes"] = max_cache_size_bytes;
        result["max_cache_entries"] = max_cache_entries;
        result["memory_utilization_ratio"] = memory_utilization_ratio;
        return result;
      },
      "Get compilation cache statistics from metrics arena");

  // CompilationCache is otherwise only ever constructed as a side effect of
  // the first compile a process submit
  // ensure_compilation_service() lets a caller force that construction
  // explicitly
  m.def(
      "ensure_compilation_service",
      []() {
        // Constructing/touching CompilationCache is enough
        // No compile is submitted.
        at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
      },
      "Ensure the shared compilation service is set up in this process. "
      "Idempotent -- safe to call from any process, any number of times. "
      "Call this from a long-lived process BEFORE forking short-lived "
      "children, so the forked children never become the service's owner.");

  m.def(
      "_clear_compilation_cache",
      []() {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        cache.Clear();
      },
      "Clear the compilation cache");
  m.def(
      "_clear_compilation_memory_cache",
      []() {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        cache.ClearInMemoryCache();
      },
      "Clear the compilation cache");
  m.def(
      "_get_compilation_cache_entries",
      []() -> py::list {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        auto entries = cache.GetCacheEntries();

        py::list result;
        for (const auto& entry : entries) {
          py::dict d;
          d["cache_key"] = entry.cache_key;
          d["neff_size_bytes"] = entry.neff_size_bytes;
          d["access_count"] = entry.access_count;
          d["compilation_time_ms"] = entry.compilation_time.count();
          result.append(d);
        }
        return result;
      },
      "Get compilation cache entries with per-graph compilation times, for torch.compile graph "
      "metrics tracking");

  m.def(
      "_get_all_cache_keys",
      []() -> py::set {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        auto keys = cache.GetAllCacheKeys();
        py::set result;
        for (const auto& key : keys) {
          result.add(key);
        }
        return result;
      },
      "Get all cache keys");

  // ============================================================================
  // Metrics Bindings
  // ============================================================================

  m.def(
      "_neuron_counter_names",
      []() { return at::neuron::metrics::NeuronMetricsArena::Get()->GetCounterNames(); },
      "Get list of all counter names that have data");

  m.def(
      "_neuron_counter_value",
      [](const std::string& name) -> py::object {
        auto* data = at::neuron::metrics::NeuronMetricsArena::Get()->GetCounter(name);
        return data != nullptr ? py::cast<int64_t>(data->Value()) : py::none();
      },
      "Get the value of a specific counter");

  m.def(
      "_neuron_metric_names",
      []() { return at::neuron::metrics::NeuronMetricsArena::Get()->GetMetricNames(); },
      "Get list of all metric names that have data");

  m.def(
      "_neuron_metric_data",
      [](const std::string& name) -> py::object {
        auto* data = at::neuron::metrics::NeuronMetricsArena::Get()->GetMetric(name);
        if (data == nullptr) {
          return py::none();
        }

        double accumulator = 0.0;
        size_t total_samples = 0;
        auto samples = data->Samples(&accumulator, &total_samples);

        py::dict result;
        result["accumulator"] = accumulator;
        result["total_samples"] = total_samples;
        result["repr"] = data->Repr(accumulator);

        py::list sample_list;
        for (const auto& sample : samples) {
          py::dict sample_dict;
          sample_dict["timestamp_ns"] = sample.timestamp_ns;
          sample_dict["value"] = sample.value;
          sample_list.append(sample_dict);
        }
        result["samples"] = sample_list;

        return result;
      },
      "Get detailed data for a specific metric");

  m.def(
      "_neuron_metrics_report", []() { return at::neuron::metrics::CreateMetricReport(); },
      "Generate a comprehensive metrics report");

  m.def(
      "_neuron_metrics_report_filtered",
      [](const py::list& counter_names, const py::list& metric_names) {
        std::vector<std::string> counter_vec;
        std::vector<std::string> metric_vec;

        for (auto& counter : counter_names) {
          counter_vec.push_back(counter.cast<std::string>());
        }
        for (auto& metric : metric_names) {
          metric_vec.push_back(metric.cast<std::string>());
        }

        return at::neuron::metrics::CreateMetricReport(counter_vec, metric_vec);
      },
      "Generate a filtered metrics report with specific counters and metrics");

  m.def(
      "_neuron_clear_counters",
      []() { at::neuron::metrics::NeuronMetricsArena::Get()->ClearCounters(); },
      "Clear all counter values");

  m.def(
      "_neuron_clear_metrics",
      []() { at::neuron::metrics::NeuronMetricsArena::Get()->ClearMetrics(); },
      "Clear all metric data");

  m.def(
      "_neuron_metrics_enabled", []() { return at::neuron::metrics::IsMetricsEnabled(); },
      "Check if metrics collection is enabled");

  m.def(
      "_neuron_set_metrics_enabled",
      [](bool enabled) { at::neuron::metrics::SetMetricsEnabled(enabled); },
      "Enable or disable metrics collection at runtime", py::arg("enabled"));

  // ============================================================================
  // Memory Statistics Bindings
  // ============================================================================

  // Shared helper for converting MemoryStatInfo to Python dict
  auto memoryStatToDict = [](const at::neuron::metrics::MemoryStatInfo& stat) {
    py::dict d;
    d["current"] = stat.current;
    d["peak"] = stat.peak;
    d["allocated"] = stat.allocated;
    d["freed"] = stat.freed;
    return d;
  };

  m.def(
      "_get_memory_stats",
      [memoryStatToDict](int device_index) -> py::dict {
        auto stats =
            at::neuron::metrics::DeviceMemoryStatsRegistry::Instance().GetMemoryStats(device_index);

        py::dict result;
        result["allocated_bytes"] = memoryStatToDict(stats.allocated_bytes);
        result["reserved_bytes"] = memoryStatToDict(stats.reserved_bytes);
        result["active_bytes"] = memoryStatToDict(stats.active_bytes);
        result["num_alloc_retries"] = stats.num_alloc_retries;
        result["num_ooms"] = stats.num_ooms;
        result["num_tensor_frees"] = stats.num_tensor_frees;
        result["allocation_requests"] = stats.allocation_requests;
        // Cache-behavior counters.
        result["num_allocator_cache_hits"] = stats.num_allocator_cache_hits;
        result["num_allocator_cache_misses"] = stats.num_allocator_cache_misses;
        result["num_splits"] = stats.num_splits;
        result["num_merges"] = stats.num_merges;
        result["num_alloc_deferred"] = stats.num_alloc_deferred;
        result["num_alloc_drain_retry_ok"] = stats.num_alloc_drain_retry_ok;
        result["num_alloc_drain_retry_fail"] = stats.num_alloc_drain_retry_fail;
        result["num_alloc_deferred_predicted"] = stats.num_alloc_deferred_predicted;
        result["num_scalar_cache_hits"] = stats.num_scalar_cache_hits;
        result["num_scalar_cache_misses"] = stats.num_scalar_cache_misses;
        result["scalar_cache_size"] = stats.scalar_cache_size;
        return result;
      },
      "Get memory statistics for a device", py::arg("device_index"));

  m.def(
      "_nrt_get_memory_usage_breakdown",
      [](int device_index) -> py::list {
        py::list result;
        uint32_t vnc = static_cast<uint32_t>(c10_neuron::get_vnc_id(device_index));
        auto breakdown = at::neuron::nrt::GetMemoryUsageBreakdown(vnc);
        for (const auto& entry : breakdown) {
          result.append(py::make_tuple(py::str(entry.first), py::int_(entry.second)));
        }
        return result;
      },
      "Get per-category HBM memory usage breakdown", py::arg("device_index"));

  m.def(
      "_reset_peak_memory_stats",
      [](int device_index) {
        at::neuron::metrics::DeviceMemoryStatsRegistry::Instance().ResetPeakStats(device_index);
      },
      "Reset peak memory statistics", py::arg("device_index"));

  m.def(
      "_reset_accumulated_memory_stats",
      [](int device_index) {
        at::neuron::metrics::DeviceMemoryStatsRegistry::Instance().ResetAccumulatedStats(
            device_index);
      },
      "Reset accumulated memory statistics", py::arg("device_index"));

  m.def(
      "_get_peak_memory_stats",
      [memoryStatToDict](int device_index) -> py::dict {
        auto peak =
            at::neuron::metrics::DeviceMemoryStatsRegistry::Instance().GetPeakStats(device_index);

        py::dict result;
        result["valid"] = peak.valid;
        result["timestamp_ns"] = peak.timestamp_ns;
        result["allocated_bytes"] = memoryStatToDict(peak.stats.allocated_bytes);
        result["reserved_bytes"] = memoryStatToDict(peak.stats.reserved_bytes);
        result["active_bytes"] = memoryStatToDict(peak.stats.active_bytes);
        result["internal_fragmentation"] =
            peak.stats.allocated_bytes.current - peak.stats.active_bytes.current;
        result["num_alloc_retries"] = peak.stats.num_alloc_retries;
        result["num_ooms"] = peak.stats.num_ooms;
        result["num_tensor_frees"] = peak.stats.num_tensor_frees;
        result["allocation_requests"] = peak.stats.allocation_requests;
        result["num_allocator_cache_hits"] = peak.stats.num_allocator_cache_hits;
        result["num_allocator_cache_misses"] = peak.stats.num_allocator_cache_misses;
        result["num_splits"] = peak.stats.num_splits;
        result["num_merges"] = peak.stats.num_merges;
        result["num_alloc_deferred"] = peak.stats.num_alloc_deferred;
        result["num_alloc_drain_retry_ok"] = peak.stats.num_alloc_drain_retry_ok;
        result["num_alloc_drain_retry_fail"] = peak.stats.num_alloc_drain_retry_fail;
        result["num_alloc_deferred_predicted"] = peak.stats.num_alloc_deferred_predicted;
        return result;
      },
      "Get peak memory stats snapshot for a device", py::arg("device_index"));

  // ============================================================================
  // Memory Snapshot Bindings
  // ============================================================================

  m.def(
      "_neuron_record_memory_history",
      [](py::object enabled_obj, py::object context_obj, py::object stacks_obj, size_t max_entries,
         bool clear_history) {
        // Parse enabled parameter
        bool enabled = true;
        if (!enabled_obj.is_none()) {
          if (py::isinstance<py::bool_>(enabled_obj)) {
            enabled = enabled_obj.cast<bool>();
          } else if (py::isinstance<py::str>(enabled_obj)) {
            std::string enabled_str = enabled_obj.cast<std::string>();
            enabled = (enabled_str != "none" && enabled_str != "never");
          }
        }

        // Parse context parameter
        c10_neuron::NeuronMemorySnapshot::RecordContext when =
            c10_neuron::NeuronMemorySnapshot::RecordContext::ALLOC;
        if (!context_obj.is_none()) {
          std::string context_str = context_obj.cast<std::string>();
          try {
            when = c10_neuron::NeuronMemorySnapshot::StringToRecordContext(context_str);
          } catch (const std::invalid_argument& e) {
            throw py::value_error(e.what());
          }
        }

        // Parse stacks parameter (for include_cpp_frames)
        bool include_cpp_frames = false;
        if (!stacks_obj.is_none()) {
          std::string stacks_str = stacks_obj.cast<std::string>();
          include_cpp_frames = (stacks_str == "all");
        }

        c10_neuron::NeuronMemorySnapshot::RecordHistory(enabled, when, include_cpp_frames,
                                                        max_entries, clear_history);
      },
      "Enable or disable memory history recording", py::arg("enabled") = py::none(),
      py::arg("context") = py::none(), py::arg("stacks") = py::none(), py::arg("max_entries") = 1,
      py::arg("clear_history") = false);

  m.def(
      "_neuron_memory_snapshot",
      []() -> py::dict {
        auto snapshot_info = c10_neuron::NeuronMemorySnapshot::snapshot();

        // Convert StackContext frames to Python list
        auto framesToPyList =
            [](const std::shared_ptr<c10_neuron::NeuronMemorySnapshot::StackContext>& ctx)
            -> py::list {
          py::list frames;
          if (ctx) {
            for (const auto& frame : ctx->frames) {
              py::dict frame_dict;
              frame_dict["filename"] = frame.filename;
              frame_dict["name"] = frame.funcname;
              frame_dict["line"] = frame.lineno;
              frames.append(frame_dict);
            }
          }
          return frames;
        };

        // Convert segments
        py::list segments;
        for (const auto& seg : snapshot_info.segments) {
          py::dict seg_dict;
          seg_dict["device"] = seg.device;
          seg_dict["address"] = seg.address;
          seg_dict["total_size"] = seg.total_size;
          seg_dict["allocated_size"] = seg.allocated_size;
          seg_dict["active_size"] = seg.active_size;
          seg_dict["stream"] = seg.stream;
          seg_dict["is_small"] = seg.is_small;

          py::list blocks;
          for (const auto& block : seg.blocks) {
            py::dict block_dict;
            block_dict["size"] = block.size;
            block_dict["requested_size"] = block.requested_size;
            block_dict["address"] = block.address;
            block_dict["state"] = block.allocated ? "active_allocated" : "inactive";
            block_dict["frames"] = framesToPyList(block.context);
            blocks.append(block_dict);
          }
          seg_dict["blocks"] = blocks;
          segments.append(seg_dict);
        }

        // Convert device traces with absolute timestamps
        py::list device_traces;
        for (const auto& traces : snapshot_info.device_traces) {
          py::list trace_list;
          for (const auto& entry : traces) {
            py::dict entry_dict;
            entry_dict["action"] =
                c10_neuron::NeuronMemorySnapshot::TraceActionToString(entry.action);
            entry_dict["device"] = entry.device;
            entry_dict["addr"] = entry.addr;
            entry_dict["size"] = entry.size;
            entry_dict["block_size"] = entry.block_size;
            entry_dict["stream"] = entry.stream;
            // Use absolute timestamp for pytorch.org/memory_viz compatibility
            entry_dict["time_us"] = entry.timestamp_us;
            entry_dict["frames"] = framesToPyList(entry.context);
            if (entry.trace_id != 0) {
              entry_dict["trace_id"] = entry.trace_id;
            }
            if (entry.action == c10_neuron::NeuronMemorySnapshot::TraceAction::OOM) {
              entry_dict["device_free"] = entry.device_free;
            }
            trace_list.append(entry_dict);
          }
          device_traces.append(trace_list);
        }

        py::dict result;
        result["segments"] = segments;
        result["device_traces"] = device_traces;
        result["clock_domain_offset_us"] =
            c10_neuron::NeuronMemorySnapshot::GetClockDomainOffsetUs();
        return result;
      },
      "Capture current memory snapshot");

  m.def(
      "_submit_xla_task_to_pipeline",
      [](const std::string& op_name, const std::vector<torch::Tensor>& inputs,
         const std::vector<torch::Tensor>& outputs, py::bytes lowered_ir_bytes,
         py::object stream_obj, const std::string& cache_key, const std::string& python_stack_trace,
         const bool has_collectives, const py::object& cpu_fallback_context = py::none(),
         const std::string& hierarchy_string = "") {
        // Eager ATen path (collectives never reach it): always fuse. The
        // has_collectives arg only tags the kernel below; it does not gate fusion.
        auto transform_result =
            torch_neuronx::ProcessInputTransformations(op_name, inputs, /*fuse_transforms*/ true);

        at::neuron::NeuronStream stream;
        if (!stream_obj.is_none() && THNPStream_Check(stream_obj.ptr())) {
          stream = THNPStream_Unpack(stream_obj.ptr());
        } else {
          stream = at::neuron::getCurrentNeuronStream();
        }

        std::string_view ir_str = lowered_ir_bytes.cast<std::string_view>();
        std::vector<uint8_t> ir_bytes(
            reinterpret_cast<const uint8_t*>(ir_str.data()),
            reinterpret_cast<const uint8_t*>(ir_str.data()) + ir_str.size());

        // Convert Python CPU fallback context to C++ struct
        at::neuron::CPUFallbackContext fallback_ctx =
            at::neuron::utils::ConvertToCPUFallbackContext(cpu_fallback_context);

        int device_id = c10_neuron::GetTargetDeviceId(transform_result.final_inputs, outputs);

        // Extract tensor data with contiguity validation
        auto [input_refs, input_contexts] =
            torch_neuronx::PrepareKernelTensors(transform_result.final_inputs);
        auto [output_refs, output_contexts] = torch_neuronx::PrepareKernelTensors(outputs);

        auto xla_kernel = std::make_unique<at::neuron::XLACompilableKernelExecution>(
            op_name, std::move(input_refs), std::move(output_refs), input_contexts, output_contexts,
            cache_key, ir_bytes, has_collectives, device_id);

        if (transform_result.has_input_transforms) {
          xla_kernel->SetInputTransformations(std::move(transform_result.kernel_transforms));
        }

        auto context = std::make_unique<at::neuron::OperationContext>(
            std::move(xla_kernel), python_stack_trace, std::move(fallback_ctx), hierarchy_string);
        at::neuron::SubmitOperationContext(stream, std::move(context));
      },
      "Submit XLA task with pre-lowered IR for asynchronous execution", py::arg("op_name"),
      py::arg("inputs"), py::arg("outputs"), py::arg("lowered_ir_bytes"), py::arg("stream"),
      py::arg("cache_key"), py::arg("python_stack_trace"), py::arg("has_collectives"),
      py::arg("cpu_fallback_context") = py::none(), py::arg("hierarchy_string") = "");

  m.def(
      "compile_graph",
      [](const std::string& base_cache_key, py::bytes mlir_bytes, bool has_collectives,
         bool use_tensorizer, bool wlo, const std::string& extra_args,
         const std::string& compiler_args) -> std::string {
        if (wlo && use_tensorizer) {
          throw std::runtime_error(
              "compile_graph: wlo=True is not supported with use_tensorizer=True");
        }
        if (use_tensorizer && !compiler_args.empty()) {
          throw std::runtime_error(
              "compile_graph: the tensorizer path ignores compiler_args. Remove compiler_args or "
              "use_tensorizer=True.");
        }
        std::string_view mlir_str = mlir_bytes.cast<std::string_view>();
        std::vector<uint8_t> mlir_vec(mlir_str.begin(), mlir_str.end());

        auto mode = wlo ? at::neuron::CompileMode::kWlo
                        : (use_tensorizer ? at::neuron::CompileMode::kTensorizer
                                          : at::neuron::CompileMode::kStandard);
        auto compile_kernel = std::make_unique<at::neuron::CompileOnlyKernelExecution>(
            base_cache_key, mlir_vec, has_collectives, mode, extra_args, compiler_args);
        std::string cache_key = compile_kernel->GetCompileKey();

        auto context =
            std::make_unique<at::neuron::OperationContext>(std::move(compile_kernel), "");

        // Submit for compilation via proper stream infrastructure
        auto stream = at::neuron::getCurrentNeuronStream();
        at::neuron::SubmitOperationContext(stream, std::move(context));
        return cache_key;
      },
      "Compile MLIR to NEFF and store in cache, return final cache key (wlo=True emits a "
      "wrapped_neff.hlo sidecar recoverable via get_wrapped_neff_hlo). extra_args adds "
      "compiler flags to this compile only. compiler_args adds the neuronx-cc flags of this graph; "
      "they come after NEURON_CC_FLAGS, and neuronx-cc keeps the last value of a repeated flag. "
      "Known limit: an explicit NEURON_COMPILER_OPT_LEVEL=-O1 plus a graph -O2 or -O3 keeps "
      "modular compilation on, as NEURON_CC_FLAGS does today. base_cache_key must identify them.",
      py::arg("base_cache_key"), py::arg("mlir_bytes"), py::arg("has_collectives"),
      py::arg("use_tensorizer") = false, py::arg("wlo") = false, py::arg("extra_args") = "",
      py::arg("compiler_args") = "");

  m.def(
      "get_wrapped_neff_hlo",
      [](const std::string& cache_key) -> py::bytes {
        std::vector<uint8_t> wrapped_hlo;
        {
          py::gil_scoped_release release;
          auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
          wrapped_hlo = cache.GetWrappedNeffHlo(cache_key);
        }
        return py::bytes(reinterpret_cast<const char*>(wrapped_hlo.data()), wrapped_hlo.size());
      },
      "Wait for the WLO compile of cache_key and return its wrapped_neff.hlo sidecar bytes",
      py::arg("cache_key"));

  // Expose the eager dispatch's compiler configuration so precompile paths can use it.
  // Returns (additional_args, optimization_level) matching XLACompilableKernelExecution.
  m.def(
      "_get_eager_compiler_config",
      []() -> py::tuple {
        return py::make_tuple(at::neuron::XLACompilableKernelExecution::GetXLAAdditionalArgs(),
                              at::neuron::XLACompilableKernelExecution::GetXLAOptimizationLevel());
      },
      "Get the eager dispatch compiler configuration (additional_args, optimization_level)");

  // Compile MLIR to NEFF using explicit compiler configuration. Use _get_eager_compiler_config()
  // to match the eager dispatch path for precompiling NEFFs that will be looked up at runtime.
  m.def(
      "compile_graph_with_config",
      [](const std::string& base_cache_key, py::bytes mlir_bytes, bool has_collectives,
         const std::string& additional_args, const std::string& optimization_level) -> std::string {
        std::string_view mlir_str = mlir_bytes.cast<std::string_view>();
        std::vector<uint8_t> mlir_vec(mlir_str.begin(), mlir_str.end());

        auto compile_kernel = std::make_unique<at::neuron::CompileOnlyKernelExecution>(
            base_cache_key, mlir_vec, has_collectives, additional_args, optimization_level);
        std::string cache_key = compile_kernel->GetCompileKey();

        auto context =
            std::make_unique<at::neuron::OperationContext>(std::move(compile_kernel), "");

        auto stream = at::neuron::getCurrentNeuronStream();
        at::neuron::SubmitOperationContext(stream, std::move(context));
        return cache_key;
      },
      "Compile MLIR to NEFF with explicit compiler config, return final cache key",
      py::arg("base_cache_key"), py::arg("mlir_bytes"), py::arg("has_collectives"),
      py::arg("additional_args"), py::arg("optimization_level"));

  m.def(
      "_graph_inputs_to_prepare",
      [](const py::list& inputs) {
        py::list indices;
        const Py_ssize_t count = PyList_GET_SIZE(inputs.ptr());
        for (Py_ssize_t i = 0; i < count; ++i) {
          PyObject* obj = PyList_GET_ITEM(inputs.ptr(), i);
          // A Tensor or a Parameter only: a subclass can change what its device or dtype means.
          if (!THPVariable_CheckExact(obj) ||
              torch_neuronx::NeedsGraphInputPreparation(THPVariable_Unpack(obj))) {
            indices.append(i);
          }
        }
        return indices;
      },
      "Return the indices of the compiled-graph inputs that Executor._prepare_inputs must prepare.",
      py::arg("inputs"));

  // torch.compile: execute compiled graph using cache key
  m.def(
      "execute_compiled_graph",
      [](const std::string& graph_name, const std::string& cache_key,
         const std::vector<torch::Tensor>& inputs, const std::vector<torch::Tensor>& outputs,
         bool has_collectives, const std::vector<std::string>& input_names,
         const std::vector<std::string>& output_names) {
        TORCH_NEURONX_DEBUG("execute_compiled_graph invoked.", "graph_name=", graph_name,
                            "cache_key=", cache_key);

        // Get current stream
        auto stream = at::neuron::getCurrentNeuronStream();

        // Extract device_id from tensors
        int target_device_id = c10_neuron::GetTargetDeviceId(inputs, outputs);

        // Extract tensor data with contiguity validation
        auto [input_refs, input_contexts] = torch_neuronx::PrepareGraphTensors(inputs);
        auto [output_refs, output_contexts] = torch_neuronx::PrepareGraphTensors(outputs);

        auto kernel = std::make_unique<at::neuron::NeffDirectKernelExecution>(
            graph_name, cache_key, std::move(input_refs), std::move(output_refs), input_contexts,
            output_contexts, target_device_id, has_collectives);
        if (!input_names.empty()) {
          TORCH_CHECK(input_names.size() == inputs.size(), "input_names has ", input_names.size(),
                      " entries but inputs has ", inputs.size());
          kernel->SetInputNames(input_names);
        }
        if (!output_names.empty()) {
          TORCH_CHECK(output_names.size() == outputs.size(), "output_names has ",
                      output_names.size(), " entries but outputs has ", outputs.size());
          kernel->SetOutputNames(output_names);
        }

        // Create and submit operation context
        auto context = std::make_unique<at::neuron::OperationContext>(std::move(kernel), "");
        at::neuron::SubmitOperationContext(stream, std::move(context));
      },
      "Execute compiled graph using cache key. See docstring for input_names / output_names "
      "semantics.",
      py::arg("graph_name"), py::arg("cache_key"), py::arg("inputs"), py::arg("outputs"),
      py::arg("has_collectives"), py::arg("input_names") = std::vector<std::string>{},
      py::arg("output_names") = std::vector<std::string>{});

  // Dynamic multi-tier AllGather tiling plan — test/parity utility exposing
  // the C++ ComputePlan so a Python test can assert it matches
  // dynamic_collectives.plan_dynamic_allgather (the two implementations must stay in lock-step).
  m.def(
      "_allgather_compute_plan",
      [](int64_t numel, int64_t ranks, int64_t nprg, int64_t dtype_size,
         const std::string& platform) {
        std::string plat = platform.empty() ? at::neuron::utils::GetPlatformTarget() : platform;
        auto p = torch_neuronx::distributed::collective_tiling::ComputePlan(numel, ranks, nprg,
                                                                            dtype_size, plat);
        return py::make_tuple(p.large, p.medium, p.small, p.trace_numel, p.eligible, p.unroll);
      },
      "Compute the AllGather tiling plan -> (large, medium, small, trace_numel, eligible, "
      "unroll). platform defaults to the runtime platform target when empty.",
      py::arg("numel"), py::arg("ranks"), py::arg("nprg"), py::arg("dtype_size"),
      py::arg("platform") = "");

  // Dynamic multi-tier AllReduce tiling plan — parity utility exposing the C++ ComputePlan
  // (all-reduce variant, PER-RANK byte accounting) so a Python test can assert it matches
  // dynamic_collectives.plan_dynamic_allreduce.
  m.def(
      "_allreduce_compute_plan",
      [](int64_t numel, int64_t ranks, int64_t nprg, int64_t dtype_size,
         const std::string& platform) {
        std::string plat = platform.empty() ? at::neuron::utils::GetPlatformTarget() : platform;
        auto p = torch_neuronx::distributed::collective_tiling::ComputePlan(
            numel, ranks, nprg, dtype_size, plat,
            torch_neuronx::distributed::collective_tiling::Collective::kAllReduce);
        return py::make_tuple(p.large, p.medium, p.small, p.trace_numel, p.eligible, p.unroll);
      },
      "Compute the AllReduce tiling plan -> (large, medium, small, trace_numel, eligible, "
      "unroll). platform defaults to the runtime platform target when empty.",
      py::arg("numel"), py::arg("ranks"), py::arg("nprg"), py::arg("dtype_size"),
      py::arg("platform") = "");

  // torch.compile MegaCache: write NEFF to persistent cache.
  m.def(
      "put_neff_cache",
      [](const std::string& persistent_key, py::bytes neff_bytes,
         const std::string& base_key) -> bool {
        if (persistent_key.empty()) return false;

        at::neuron::PersistentCacheBackend cache;

        std::string_view neff_str = neff_bytes.cast<std::string_view>();
        // Copy required: Put() takes const ref, needs owned data
        std::vector<uint8_t> neff_vec(neff_str.begin(), neff_str.end());

        if (!cache.Put(persistent_key, neff_vec)) return false;

        // Bind the base key so a later execute_compiled_graph() finds this NEFF. Only a
        // caller that stages a NEFF without a compile step in this process needs it.
        // The NEFF also goes in the in-memory cache, for more efficient access in this process.
        if (!base_key.empty()) {
          at::neuron::NeuronResourceManager::Instance().GetCompilationCache().StageNeff(
              base_key, persistent_key, std::move(neff_vec));
        }
        return true;
      },
      "Write NEFF to persistent cache under a persistent key from get_neff_info(). A base cache "
      "key cannot derive that key. Pass base_key to also record base_key -> persistent_key, so a "
      "later execute_compiled_graph(base_key) finds this NEFF. compile_graph records that pair "
      "itself, so only a caller that stages a NEFF without compiling needs base_key.",
      py::arg("persistent_key"), py::arg("neff_bytes"), py::arg("base_key") = "");

  // torch.compile MegaCache: read NEFF from persistent cache.
  m.def(
      "get_neff_cache",
      [](const std::string& persistent_key) -> py::object {
        if (persistent_key.empty()) return py::none();

        at::neuron::PersistentCacheBackend cache;

        auto result = cache.Get(persistent_key);
        if (result.has_value()) {
          return py::bytes(reinterpret_cast<const char*>(result->data()), result->size());
        }
        return py::none();
      },
      "Read NEFF from persistent cache by an already-derived persistent key, returns None if not "
      "found",
      py::arg("persistent_key"));

  // HLO persistent cache: write serialized HLO entry
  m.def(
      "_put_hlo_cache",
      [](const std::string& key, py::bytes data) -> bool {
        auto cache = at::neuron::cache_utils::HloCacheStore();

        // The HLO cache has no NEFF, so it must not use the content-addressed NEFF key.
        const std::string pk = at::neuron::cache_utils::HashHloCacheKey(key);

        if (cache.Exists(pk)) {
          return true;
        }

        std::string_view data_str = data.cast<std::string_view>();
        std::vector<uint8_t> data_vec(data_str.begin(), data_str.end());
        return cache.Put(pk, data_vec);
      },
      "Write serialized HLO cache entry to persistent cache", py::arg("key"), py::arg("data"));

  // HLO persistent cache: read serialized HLO entry
  m.def(
      "_get_hlo_cache",
      [](const std::string& key) -> py::object {
        auto cache = at::neuron::cache_utils::HloCacheStore();

        const std::string pk = at::neuron::cache_utils::HashHloCacheKey(key);

        auto result = cache.Get(pk);
        if (result.has_value()) {
          return py::bytes(reinterpret_cast<const char*>(result->data()), result->size());
        }
        return py::none();
      },
      "Read serialized HLO cache entry from persistent cache, returns None if not found",
      py::arg("key"));

  // HLO persistent cache: check if entry exists
  m.def(
      "_exists_hlo_cache",
      [](const std::string& key) -> bool {
        auto cache = at::neuron::cache_utils::HloCacheStore();

        return cache.Exists(at::neuron::cache_utils::HashHloCacheKey(key));
      },
      "Check if HLO cache entry exists", py::arg("key"));

  // HLO cache storage name. Exposed for tests.
  m.def(
      "_hash_hlo_cache_key",
      [](const std::string& key) -> std::string {
        return at::neuron::cache_utils::HashHloCacheKey(key);
      },
      "Return the HLO cache storage name for a frontend key", py::arg("key"));

  m.def("_environ_comparison_count", &at::neuron::utils::EnvironComparisonCountForTesting,
        "Return the number of times that the calling thread compared environ with its copy");
  m.def("_lowering_environment_hash", &torch_neuronx::dispatch::LoweringEnvironmentHash,
        "Return the hash of the environment variables that change a lowering");
  m.def("_lowering_environment_variables", &torch_neuronx::dispatch::LoweringEnvironmentVariables,
        "Return the names of the environment variables that change a lowering");

  // torch.compile MegaCache: get NEFF info from in-memory compilation cache
  m.def(
      "get_neff_info",
      [](const std::string& cache_key) -> py::object {
        auto& cache = at::neuron::NeuronResourceManager::Instance().GetCompilationCache();
        auto entry = cache.GetEntry(cache_key);
        if (!entry) {
          return py::none();
        }
        // Failed compiles are cached; raise the stored error, not empty bytes.
        if (entry->IsFailed()) {
          throw torch_neuronx::CompilationRuntimeException(entry->GetFailureMessage());
        }
        return py::make_tuple(entry->persistent_cache_key,
                              py::bytes(reinterpret_cast<const char*>(entry->neff_bytes.data()),
                                        entry->neff_bytes.size()));
      },
      "Get (persistent_key, neff_bytes) from compilation cache; returns None if not "
      "found, raises the stored compiler error if the compilation failed",
      py::arg("cache_key"));

  m.def(
      "_precompiled_set_root",
      [](const std::string& root) { at::neuron::precompiled::Library::SetRoot(root); },
      "Set the root directory of the pre-compiled packs. An empty root turns the library off. "
      "Call before the first compile.",
      py::arg("root"));

  m.def(
      "_precompiled_status", []() { return at::neuron::precompiled::Library::Instance().Status(); },
      "Return \"ok\", \"off\", or the reason why the pre-compiled library is empty.");

  m.def(
      "_precompiled_fingerprint",
      []() {
        py::dict d;
        d["format"] = at::neuron::precompiled::Library::kFormat;
        d["target"] = at::neuron::utils::GetPlatformTarget();
        d["lnc"] = at::neuron::utils::GetLogicalNeuronCores();
        d["neuronx_cc"] = at::neuron::utils::GetCompilerVersion();
        return d;
      },
      "Return the pack header fields that the pre-compiled library of this process checks.");

  m.def(
      "_precompiled_hash",
      [](py::bytes data) {
        std::string_view view = data.cast<std::string_view>();
        return at::neuron::cache_utils::ComputeXXH3Hash128(
            std::vector<uint8_t>(view.begin(), view.end()));
      },
      "Return the XXH3-128 hex digest that a pre-compiled index stores for a file.",
      py::arg("data"));

  // Register cleanup function that runs during module destruction
  // This happens before Python's atexit handlers and before C++ destructors
  static auto module_cleanup_func = +[]() {
    // Drain any in-flight device ops submitted
    at::neuron::drain_visible_device_streams("module_cleanup:pre");
    // The host worker is still alive, so the P2P batches can finalize.
    torch_neuronx::distributed::DrainP2PWorks("module_cleanup:pre");
    try {
      torch_neuronx::dispatch::NeuronDispatcher::Instance().Cleanup();
      torch_neuronx::distributed::NeuronBackend::Cleanup();
    } catch (const std::exception& e) {
      std::cerr << "Warning: Dispatcher cleanup failed during module cleanup: " << e.what()
                << std::endl;
    } catch (...) {
      std::cerr << "Warning: Dispatcher cleanup failed during module cleanup" << std::endl;
    }
    // Drain any lingering shelved tensors
    at::neuron::drain_visible_device_streams("module_cleanup:post");
  };

  // Profiler mapping collector functions
  m.def(
      "_set_profiler_mapping_enabled",
      [](bool enabled) { at::neuron::ProfilerMappingCollector::Instance().SetEnabled(enabled); },
      "Enable/disable profiler mapping collection", py::arg("enabled"));

  m.def(
      "_get_profiler_mappings",
      []() -> py::dict {
        auto mappings = at::neuron::ProfilerMappingCollector::Instance().GetAndClear();
        py::list data;
        for (const auto& [seq_id, fw_ids] : mappings) {
          py::list fw_list;
          for (const auto& fw_id : fw_ids) {
            py::dict fw_dict;
            fw_dict["seq_nr"] = fw_id.seq_nr;
            fw_dict["th_id"] = fw_id.th_id;
            fw_dict["stream_id"] = fw_id.stream_id;
            fw_dict["os_tid"] = fw_id.os_tid;
            fw_dict["event_id"] = fw_id.event_id;
            fw_list.append(fw_dict);
          }
          py::dict entry;
          entry["nrta_seq_id"] = seq_id;
          entry["framework_op_exec_ids"] = fw_list;
          data.append(entry);
        }
        py::dict result;
        result["version"] = 1;
        result["data"] = data;
        return result;
      },
      "Get and clear profiler mappings (nrta_sequence_id -> framework_op_exec_ids)");

  // NRT profiling functions

  m.def(
      "_nrt_inspect_get_instance_output_dir",
      [](const std::string& output_dir) -> std::string {
        char buffer[PATH_MAX] = {0};
        NRT_STATUS status =
            at::neuron::nrt::GetInstanceOutputDir(output_dir.c_str(), buffer, sizeof(buffer));
        if (status != NRT_SUCCESS) {
          throw std::runtime_error("Failed to get instance output directory. Status: " +
                                   std::to_string(static_cast<int>(status)));
        }
        return std::string(buffer);
      },
      "Get the instance-specific output directory path used by NRT profiling",
      py::arg("output_dir"));

  m.def(
      "_nrt_inspect_precache_enable", []() { at::neuron::nrt::PrecacheEnable(); },
      "Enable pre-caching of profile node info during wait iterations");

  m.def(
      "_nrt_inspect_export_now",
      [](uint32_t mask) -> int {
        // Pure passthrough: returns nrt_inspect_export's NRT_STATUS verbatim.
        return static_cast<int>(at::neuron::exportNow(mask));
      },
      // The drain blocks on file I/O; release the GIL so only the calling
      // thread waits.
      py::call_guard<py::gil_scoped_release>(), py::arg("mask"),
      "Synchronously export selected NRT inspect trace data; returns the NRT status");

  m.def(
      "_nrt_inspect_request_export",
      [](uint32_t mask) -> int { return static_cast<int>(at::neuron::requestActiveExport(mask)); },
      py::arg("mask"),
      "Request an asynchronous NRT inspect export; returns a frontend ExportStatus");

  // Single cleanup capsule — explicit ordering, no dependency on attribute destruction order
  auto cleanup_capsule = py::capsule(module_cleanup_func);
  m.add_object("_module_cleanup_capsule", cleanup_capsule);

  // ============== Distributed Bindings ==============
  // NeuronWork class for tracking async collective operations
  // Inherit from c10d::Work and use intrusive_ptr so PyTorch's distributed
  // code can cast NeuronWork back to c10d::Work when needed
  py::class_<torch_neuronx::distributed::NeuronWork, c10d::Work,
             c10::intrusive_ptr<torch_neuronx::distributed::NeuronWork>>(m, "NeuronWork")
      .def(py::init([](const std::string& pg_uid, const std::string& pg_desc, int device_index,
                       int rank, const std::string& op_type, uint64_t seq_num,
                       std::vector<at::Tensor> outputs, bool enable_timing, float timeout_ms,
                       py::object stream_obj) {
             at::Device device(c10::DeviceType::PrivateUse1, device_index);
             at::neuron::NeuronStream* stream_ptr = nullptr;
             at::neuron::NeuronStream stream;
             if (!stream_obj.is_none() && THNPStream_Check(stream_obj.ptr())) {
               stream = THNPStream_Unpack(stream_obj.ptr());
               stream_ptr = &stream;
             }
             return c10::make_intrusive<torch_neuronx::distributed::NeuronWork>(
                 pg_uid, pg_desc, device, rank, op_type, seq_num, std::move(outputs), enable_timing,
                 timeout_ms, stream_ptr);
           }),
           py::arg("pg_uid"), py::arg("pg_desc"), py::arg("device_index"), py::arg("rank"),
           py::arg("op_type"), py::arg("seq_num"), py::arg("outputs") = std::vector<at::Tensor>(),
           py::arg("enable_timing") = false, py::arg("timeout_ms") = 300000.0f,
           py::arg("stream") = py::none())
      .def("is_completed", &torch_neuronx::distributed::NeuronWork::isCompleted,
           "Check if work has completed (non-blocking)")
      .def(
          "wait",
          [](torch_neuronx::distributed::NeuronWork& self, int64_t timeout_ms) {
            if (timeout_ms < 0) {
              return self.wait();
            }
            return self.wait(std::chrono::milliseconds(timeout_ms));
          },
          "Block until work completes", py::arg("timeout_ms") = -1)
      .def("synchronize", &torch_neuronx::distributed::NeuronWork::synchronize,
           "Make current stream wait for this work")
      .def(
          "get_future",
          [](torch_neuronx::distributed::NeuronWork& self)
              -> std::shared_ptr<torch::jit::PythonFutureWrapper> {
            return std::make_shared<torch::jit::PythonFutureWrapper>(self.getFuture());
          },
          "Get future for async completion tracking")
      .def(
          "record_start_event",
          [](torch_neuronx::distributed::NeuronWork& self, py::object stream_obj) {
            at::neuron::NeuronStream* stream_ptr = nullptr;
            at::neuron::NeuronStream stream;
            if (!stream_obj.is_none() && THNPStream_Check(stream_obj.ptr())) {
              stream = THNPStream_Unpack(stream_obj.ptr());
              stream_ptr = &stream;
            }
            self.recordStartEvent(stream_ptr);
          },
          "Record start event for timing", py::arg("stream") = py::none())
      .def(
          "record_end_event",
          [](torch_neuronx::distributed::NeuronWork& self, py::object stream_obj, bool async_op) {
            at::neuron::NeuronStream* stream_ptr = nullptr;
            at::neuron::NeuronStream stream;
            if (!stream_obj.is_none() && THNPStream_Check(stream_obj.ptr())) {
              stream = THNPStream_Unpack(stream_obj.ptr());
              stream_ptr = &stream;
            }
            self.recordEndEvent(stream_ptr, async_op);
          },
          "Record end event for completion tracking", py::arg("stream") = py::none(),
          py::arg("async_op") = true)
      .def("stash", &torch_neuronx::distributed::NeuronWork::stash,
           "Stash tensors to keep them alive until work completes", py::arg("tensors"))
      .def("unstash_tensors", &torch_neuronx::distributed::NeuronWork::unstashTensors,
           "Release stashed tensor references")
      .def("register_with_tensors", &torch_neuronx::distributed::NeuronWork::registerWithTensors,
           "Register work with output tensors for wait_tensor() support")
      .def("get_sequence_number", &torch_neuronx::distributed::NeuronWork::getSequenceNumber,
           "Get operation sequence number")
      .def("get_op_type", &torch_neuronx::distributed::NeuronWork::getOpType, "Get operation type")
      .def(
          "get_device",
          [](const torch_neuronx::distributed::NeuronWork& self) {
            return self.getDevice().index();
          },
          "Get device index")
      .def(
          "check_timeout",
          [](torch_neuronx::distributed::NeuronWork& self, std::optional<int64_t> timeout_ms) {
            std::optional<std::chrono::milliseconds> timeout;
            if (timeout_ms.has_value()) {
              timeout = std::chrono::milliseconds(timeout_ms.value());
            }
            return self.checkTimeout(timeout);
          },
          "Check if work has timed out", py::arg("timeout_ms") = py::none())
      .def("result", &torch_neuronx::distributed::NeuronWork::result, "Get output tensors")
      .def("get_duration", &torch_neuronx::distributed::NeuronWork::getDuration,
           "Get operation duration (requires timing enabled)")
      .def_property_readonly(
          "_end_event",
          [](const torch_neuronx::distributed::NeuronWork& self) {
            // Use THNPEvent_Wrap as in Stream.cpp line 162
            at::neuron::NeuronEvent event = self.getEndEvent();
            return py::reinterpret_steal<py::object>(THNPEvent_Wrap(std::move(event)));
          },
          "Get end event for external synchronization")
      .def_property_readonly(
          "_stream",
          [](const torch_neuronx::distributed::NeuronWork& self) {
            // Use THNPStream_Wrap as in Stream.cpp line 473
            at::neuron::NeuronStream stream = self.getStream();
            return py::reinterpret_steal<py::object>(THNPStream_Wrap(stream));
          },
          "Get stream this work runs on");

  // NeuronWatchdog class for monitoring async operations
  py::class_<torch_neuronx::distributed::NeuronWatchdog,
             std::unique_ptr<torch_neuronx::distributed::NeuronWatchdog>>(m, "NeuronWatchdog")
      .def(py::init<>())
      .def("start", &torch_neuronx::distributed::NeuronWatchdog::start, "Start watchdog thread")
      .def("stop", &torch_neuronx::distributed::NeuronWatchdog::stop, "Stop watchdog thread")
      .def("notify", &torch_neuronx::distributed::NeuronWatchdog::notify,
           "Notify watchdog of new work")
      .def("enqueue_work", &torch_neuronx::distributed::NeuronWatchdog::enqueueWork,
           "Add work to monitoring queue", py::arg("work"));

  m.def("_stop_watchdog_thread_releases",
        &torch_neuronx::distributed::NeuronWatchdog::stopThreadReleases,
        "Stop the tensor release on watchdog threads. Python calls it at interpreter shutdown.");

  py::class_<torch_neuronx::distributed::NeuronBackend, c10d::Backend,
             c10::intrusive_ptr<torch_neuronx::distributed::NeuronBackend>>(m, "NeuronBackend")
      .def(py::init([](const c10::intrusive_ptr<c10d::Store>& store,
                       const c10::intrusive_ptr<c10d::Backend::Options>& options, int rank,
                       int size, int global_world_size, py::object lower_callback) {
             return c10::make_intrusive<torch_neuronx::distributed::NeuronBackend>(
                 store, options, rank, size, global_world_size, std::move(lower_callback));
           }),
           py::arg("store"), py::arg("options"), py::arg("rank"), py::arg("size"),
           py::arg("global_world_size"), py::arg("lower_callback"));
}
