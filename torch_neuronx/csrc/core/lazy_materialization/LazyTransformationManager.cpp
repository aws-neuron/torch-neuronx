#include "LazyTransformationManager.h"

#include <chrono>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/OperationContext.h"
#include "torch_neuronx/csrc/core/compilation/CompilationCache.h"
#include "torch_neuronx/csrc/core/concatenation/OpConcatUtils.h"
#include "torch_neuronx/csrc/core/lazy_materialization/TypeUtils.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"

namespace c10_neuron {
namespace lazy {

namespace {

// MergedOperationCache: Cache for merged prologue + operation MLIR bytes
// This caches the final result of merging prologue with operation,
// avoiding expensive MLIR merge operations on every call.
struct MergedOperationCacheEntry {
  std::vector<uint8_t> mlir_bytes;
  std::vector<size_t> input_dedup_map;  // empty if no dedup
  size_t deduped_input_count = 0;
  std::vector<std::vector<int64_t>> deduped_input_shapes;  // shape per deduped slot
  // Epilogue extra-src wiring (dst→src): the merged epilogue MLIR has ONE extra
  // input (the flat base storage) per SCATTER_IOTA output. On a cache hit we must
  // re-add one extra src (the output buffer) per entry, in this same order, so
  // the kernel's src count matches the merged program's argument count.
  std::vector<size_t> scatter_iota_output_indices;
};

static std::unordered_map<std::string, MergedOperationCacheEntry> g_merged_operation_cache;
static std::mutex g_merged_operation_cache_mutex;

// Helper to apply cached MLIR bytes to kernel (in-place update)
void ApplyCachedMlirToKernel(at::neuron::XLACompilableKernelExecution* kernel,
                             const std::vector<uint8_t>& merged_mlir_bytes,
                             const std::string& merged_operation_cache_key) {
  // Update kernel with cached HLO bytes only - tensors are already correct
  kernel->UpdateHloBytes(merged_mlir_bytes);

  // Update kernel's cache key since MLIR has changed
  // Operations with different prologues must have different kernel cache keys
  kernel->UpdateCompileKey(merged_operation_cache_key);
}

// Helper to apply input deduplication to kernel src data
void ApplyInputDedup(at::neuron::XLACompilableKernelExecution* kernel,
                     const std::vector<size_t>& dedup_map, size_t deduped_count,
                     const std::vector<std::vector<int64_t>>& deduped_shapes,
                     const std::string& op_name) {
  if (deduped_count == 0 || deduped_count >= dedup_map.size()) return;

  const auto& orig_src_refs = kernel->GetSrcRefs();
  const auto& orig_src_ctxs = kernel->GetSrcTensorContexts();

  std::vector<at::neuron::TensorDataRef> deduped_refs(deduped_count);
  std::vector<at::neuron::TensorContext> deduped_ctxs(deduped_count);
  std::vector<bool> slot_filled(deduped_count, false);

  // The context offset is the prologue base offset. A base at offset 0 slices views from the
  // storage start, so keep offset 0 and cover the furthest view end. An anchored base (offset != 0)
  // reads from the view offset, so keep the offset and cover only the view.
  struct SlotAccum {
    size_t max_end_bytes = 0;
    size_t max_numel = 0;
    size_t offset = 0;
    bool offset_seen = false;
    bool offset_uniform = true;
  };
  std::vector<SlotAccum> slots(deduped_count);
  for (size_t i = 0; i < dedup_map.size(); ++i) {
    const auto& ctx = orig_src_ctxs[i];
    auto& acc = slots[dedup_map[i]];
    acc.max_end_bytes =
        std::max(acc.max_end_bytes, (ctx.storage_offset + ctx.numel) * ctx.element_size);
    acc.max_numel = std::max(acc.max_numel, ctx.numel);
    if (!acc.offset_seen) {
      acc.offset = ctx.storage_offset;
      acc.offset_seen = true;
    } else if (acc.offset != ctx.storage_offset) {
      acc.offset_uniform = false;
    }
  }

  for (size_t i = 0; i < dedup_map.size(); ++i) {
    size_t slot = dedup_map[i];
    if (!slot_filled[slot]) {
      deduped_refs[slot] = at::neuron::TensorDataRef(orig_src_refs[i]);
      deduped_ctxs[slot] = orig_src_ctxs[i];
      const auto& shape = deduped_shapes[slot];
      size_t full_numel = 1;
      for (auto d : shape) full_numel *= d;
      deduped_ctxs[slot].numel = full_numel;
      deduped_ctxs[slot].shape = shape;
      const auto& acc = slots[slot];
      // A deduped slot maps to ONE buffer with ONE base offset. Every view in the slot must
      // agree on that offset. ComputeInputDedupMap keys on (storage base, offset, shape), so
      // views at different offsets already fall in separate slots and this holds by
      // construction. Check it, so a later change to the dedup key cannot silently give an
      // anchored chain a base at offset 0 and read the wrong data. See PR #2100 review.
      TORCH_CHECK(acc.offset_uniform, "op '", op_name,
                  "' shares one input slot for views with different storage offsets. ",
                  "One slot gives one base offset. Keep these views in separate slots.");
      bool anchored = acc.offset != 0;
      if (anchored) {
        deduped_ctxs[slot].size_bytes = acc.max_numel * orig_src_ctxs[i].element_size;
      } else {
        deduped_ctxs[slot].storage_offset = 0;
        deduped_ctxs[slot].size_bytes = acc.max_end_bytes;
      }
      slot_filled[slot] = true;
    }
  }

  kernel->UpdateSrcData(std::move(deduped_refs), deduped_ctxs);
  TORCH_NEURONX_DEBUG("Applied input dedup", "op=", op_name, "original=", dedup_map.size(),
                      "deduped=", deduped_count);
}

// The dedup signature is part of the merged key, so different storage layouts get different
// entries.
std::string DedupKeySuffix(const std::vector<size_t>& dedup_map, size_t deduped_count) {
  if (deduped_count >= dedup_map.size()) return "";
  std::stringstream ss;
  ss << "_dedup";
  for (size_t slot : dedup_map) {
    ss << "_" << slot;
  }
  return ss.str();
}

// The merged epilogue program has one extra input (the flat base storage) per SCATTER_IOTA
// output. The output buffer is that storage, so add it as one extra src per scatter output,
// in the order of scatter_indices.
void AddScatterIotaSources(at::neuron::XLACompilableKernelExecution* kernel,
                           const std::vector<size_t>& scatter_indices, const std::string& op_name) {
  if (scatter_indices.empty()) return;
  const auto& dst_ptrs = kernel->GetDstPtrs();
  const auto& dst_ctxs = kernel->GetOutputContexts();
  const auto& dst_refs = kernel->GetDstRefs();
  auto src_refs = kernel->GetSrcRefs();
  auto src_ctxs = kernel->GetSrcTensorContexts();
  for (size_t out_idx : scatter_indices) {
    if (out_idx < dst_ptrs.size() && out_idx < dst_ctxs.size() && out_idx < dst_refs.size()) {
      src_refs.push_back(dst_refs[out_idx]);
      src_ctxs.push_back(dst_ctxs[out_idx]);
      TORCH_NEURONX_DEBUG("Added flat storage as extra src input (SCATTER_IOTA)", "op=", op_name,
                          "output_idx=", out_idx);
    }
  }
  kernel->UpdateSrcData(std::move(src_refs), src_ctxs);
}

// The merge path and ApplyTransformationsWithoutMerge use these keys and this input layout. A
// later process finds the merged NEFF by the key and runs it with the layout, so they must agree.
struct PrologueKey {
  std::string prologue_key;
  std::vector<size_t> input_dedup_map;
  size_t deduped_input_count = 0;
  std::string merged_key;
};

struct EpilogueKey {
  std::string epilogue_key;
  std::string merged_key;
};

// The prologue key wraps base_key.
PrologueKey ComputePrologueKey(const at::neuron::XLACompilableKernelExecution& kernel,
                               const std::string& op_name, const std::string& base_key) {
  const auto& input_ptrs = kernel.GetSrcPtrs();
  const auto& input_contexts = kernel.GetInputContexts();
  PrologueKey key;
  key.prologue_key = OperationPrologue::ComputePrologueCacheKey(input_ptrs, input_contexts, op_name,
                                                                kernel.GetInputTransformations());
  // Inputs share a DMA slot only when they have the same storage base pointer and shape.
  std::tie(key.input_dedup_map, key.deduped_input_count) =
      ComputeInputDedupMap(input_ptrs, input_contexts);
  key.merged_key = key.prologue_key + DedupKeySuffix(key.input_dedup_map, key.deduped_input_count) +
                   "_" + base_key;
  return key;
}

// The epilogue key wraps base_key, which is the prologue key when the op has a prologue.
EpilogueKey ComputeEpilogueKey(const at::neuron::XLACompilableKernelExecution& kernel,
                               const std::string& op_name, const std::string& base_key) {
  EpilogueKey key;
  key.epilogue_key = OperationEpilogue::ComputeEpilogueCacheKey(
      kernel.GetDstPtrs(), kernel.GetOutputContexts(), op_name, kernel.GetOutputTransformations());
  key.merged_key = key.epilogue_key + "_" + base_key;
  return key;
}

// Gives the kernel one input per deduped slot, in the order of the merged program. Returns the
// slot shapes, or an empty list when no inputs share a slot.
std::vector<std::vector<int64_t>> ApplyDedupedInputs(
    at::neuron::XLACompilableKernelExecution* kernel, const PrologueKey& key,
    const std::string& op_name) {
  if (key.deduped_input_count == 0 || key.deduped_input_count >= key.input_dedup_map.size()) {
    return {};
  }
  auto shapes = OperationPrologue::DedupedInputShapes(
      kernel->GetSrcPtrs(), kernel->GetInputContexts(), op_name, kernel->GetInputTransformations(),
      key.input_dedup_map, key.deduped_input_count);
  ApplyInputDedup(kernel, key.input_dedup_map, key.deduped_input_count, shapes, op_name);
  return shapes;
}

}  // anonymous namespace

std::vector<uint8_t> LazyTransformationManager::ProcessPrologueWithMlirMerge(
    const PrologueResult& prologue_result, const std::string& op_name,
    at::neuron::XLACompilableKernelExecution* compilable_kernel) {
  // Get original operation's MLIR and pointer addresses
  compilable_kernel->MaterializeIr();
  const auto& original_hlo_bytes = compilable_kernel->GetHloBytes();
  std::string original_mlir_str(original_hlo_bytes.begin(), original_hlo_bytes.end());
  const auto& original_input_ptrs = compilable_kernel->GetSrcPtrs();
  const auto& original_output_ptrs = compilable_kernel->GetDstPtrs();

  // Generate cache key for the merged result (for kernel naming)
  std::string merged_operation_cache_key =
      prologue_result.prologue_cache_key + "_" + compilable_kernel->GetCompileKey();

  TORCH_NEURONX_DEBUG("ProcessPrologueWithMlirMerge: Merging prologue with operation",
                      "op=", op_name);

  // Create slot vectors - each element's address serves as a unique identifier for merge API
  // Account for input deduplication from prologue
  size_t num_inputs = original_input_ptrs.size();
  size_t num_outputs = original_output_ptrs.size();
  bool has_dedup =
      prologue_result.deduped_input_count > 0 && prologue_result.deduped_input_count < num_inputs;
  size_t num_prologue_inputs = has_dedup ? prologue_result.deduped_input_count : num_inputs;

  std::vector<size_t> prologue_input_slots(num_prologue_inputs);
  std::vector<size_t> prologue_output_slots(num_inputs);
  std::vector<size_t> operation_input_slots(num_inputs);
  std::vector<size_t> operation_output_slots(num_outputs);

  // Build address vectors from slot objects
  std::vector<void*> prologue_input_addrs, prologue_output_addrs;
  std::vector<void*> operation_input_addrs, operation_output_addrs;

  for (size_t i = 0; i < num_prologue_inputs; ++i) {
    prologue_input_addrs.push_back(&prologue_input_slots[i]);
  }
  for (size_t i = 0; i < num_inputs; ++i) {
    prologue_output_addrs.push_back(&prologue_output_slots[i]);
    // Operation inputs connect to prologue outputs (same slot = data flows through)
    operation_input_addrs.push_back(&prologue_output_slots[i]);
  }
  for (size_t i = 0; i < num_outputs; ++i) {
    operation_output_addrs.push_back(&operation_output_slots[i]);
  }

  // Perform merge using slot addresses
  torch_neuronx::MergeMapping final_merge_mapping;
  std::string merged_mlir = torch_neuronx::mergeStableHLOModulesSkipIntermediates(
      prologue_result.prologue_mlir_str, original_mlir_str, prologue_input_addrs,
      prologue_output_addrs, operation_input_addrs, operation_output_addrs, &final_merge_mapping);

  TORCH_CHECK(!merged_mlir.empty(), "Failed to merge prologue with operation for '", op_name, "'");

  // With NONE transformations, every input has a transformation task, so input order is conserved.
  // Assert this invariant and use original pointers directly.

  // Assert: Input count must match (accounting for deduplication)
  TORCH_CHECK(final_merge_mapping.total_inputs == num_prologue_inputs,
              "Input count mismatch after merge for operation '", op_name,
              "': ", "expected=", num_prologue_inputs, ", got=", final_merge_mapping.total_inputs);

  // Assert: Output count must match
  TORCH_CHECK(final_merge_mapping.total_outputs == original_output_ptrs.size(),
              "Output count mismatch after merge for operation '", op_name,
              "': ", "expected=", original_output_ptrs.size(),
              ", got=", final_merge_mapping.total_outputs);

  // Assert: Input order is conserved via prologue outputs
  // With NONE transformations, all inputs flow through prologue in order
  // Skip strict mapping check when dedup is active (mapping changes)
  if (!has_dedup) {
    for (size_t i = 0; i < original_input_ptrs.size(); ++i) {
      auto it = final_merge_mapping.input_mapping.find(i);
      TORCH_CHECK(
          it != final_merge_mapping.input_mapping.end() && it->second.first == 1 &&
              it->second.second == i,
          "Input order not conserved at index ", i, " for operation '", op_name, "'. ",
          "Expected mapping to prologue output ", i, " (module 1). ",
          "Got module=", (it != final_merge_mapping.input_mapping.end() ? it->second.first : -1),
          ", index=", (it != final_merge_mapping.input_mapping.end() ? it->second.second : -1));
    }
  }

  TORCH_NEURONX_DEBUG("Merged prologue with operation", "op=", op_name);

  // Return merged MLIR bytes
  return std::vector<uint8_t>(merged_mlir.begin(), merged_mlir.end());
}

void LazyTransformationManager::ProcessOperationInputs(
    at::neuron::OperationContext* operation_context) {
  // Validate operation_context is not null
  TORCH_CHECK(operation_context != nullptr,
              "[ProcessOperationInputs] Received null operation_context");

  // Validate kernel_execution before dynamic_cast to catch use-after-free
  auto* kernel_ptr = operation_context->kernel_execution.get();
  TORCH_CHECK(kernel_ptr != nullptr,
              "[ProcessOperationInputs] Operation has null kernel_execution. ",
              "This indicates memory corruption or use-after-free. ",
              "stream=", static_cast<void*>(operation_context->stream),
              " pytorch_seq_nr=", operation_context->pytorch_sequence_nr);

  // Early exit: Only process if kernel is compilable and has input transformations
  // TODO(mengchiy): Remove usage of dynamic_cast
  auto* xla_compilable = dynamic_cast<at::neuron::XLACompilableKernelExecution*>(kernel_ptr);
  if (!xla_compilable || !xla_compilable->HasInputTransformations()) {
    // No transformations needed, skip processing
    return;
  }

  // Get op_name and transformations from the compilable kernel
  const std::string& op_name = operation_context->GetOpName();
  std::vector<std::vector<TensorTransformation>> kernel_transforms =
      xla_compilable->GetInputTransformations();

  // Get input pointers and contexts from kernel
  const auto& input_ptrs = xla_compilable->GetSrcPtrs();
  const auto& input_contexts = xla_compilable->GetInputContexts();

  const PrologueKey key =
      ComputePrologueKey(*xla_compilable, op_name, xla_compilable->GetCompileKey());
  const std::string& merged_operation_cache_key = key.merged_key;

  // Check MergedOperationCache FIRST - avoid prologue generation if cached result exists
  {
    std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
    auto it = g_merged_operation_cache.find(merged_operation_cache_key);
    if (it != g_merged_operation_cache.end()) {
      // Cache HIT - use cached merged MLIR directly
      TORCH_NEURONX_DEBUG("MergedOperationCache HIT", "op=", op_name,
                          "key=", merged_operation_cache_key);

      // Apply cached MLIR bytes to kernel (updates in-place)
      ApplyCachedMlirToKernel(xla_compilable, it->second.mlir_bytes, merged_operation_cache_key);
      // Apply input deduplication if cached entry has it
      ApplyInputDedup(xla_compilable, it->second.input_dedup_map, it->second.deduped_input_count,
                      it->second.deduped_input_shapes, op_name);
      return;
    }
  }

  // Cache MISS - generate prologue and merge
  TORCH_NEURONX_DEBUG("MergedOperationCache MISS", "op=", op_name,
                      "key=", merged_operation_cache_key);

  // Generate prologue using pointers and contexts, passing the pre-computed cache key and dedup
  auto prologue_result = OperationPrologue::GeneratePrologue(
      input_ptrs, input_contexts, op_name, kernel_transforms, key.prologue_key, key.input_dedup_map,
      key.deduped_input_count);

  // Check for errors
  if (!prologue_result.success) {
    std::string error_message = "Failed to generate prologue: " + prologue_result.error_message;
    TORCH_NEURONX_ERROR("Prologue generation failed", "op=", op_name, "error=", error_message);
    throw std::runtime_error(error_message);
  }

  // Merge prologue with operation (throws on failure)
  auto merged_mlir_bytes = ProcessPrologueWithMlirMerge(prologue_result, op_name, xla_compilable);

  // Apply merged MLIR bytes to kernel
  ApplyCachedMlirToKernel(xla_compilable, merged_mlir_bytes, merged_operation_cache_key);

  auto deduped_shapes = ApplyDedupedInputs(xla_compilable, key, op_name);

  // Cache the result for future use
  std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
  g_merged_operation_cache[merged_operation_cache_key] = MergedOperationCacheEntry{
      merged_mlir_bytes, key.input_dedup_map, key.deduped_input_count, deduped_shapes};
  TORCH_NEURONX_DEBUG("Cached merged result", "op=", op_name);
}

bool LazyTransformationManager::ApplyTransformationsWithoutMerge(
    at::neuron::OperationContext* operation_context,
    at::neuron::CompilationCache& compilation_cache) {
  auto* xla_compilable = dynamic_cast<at::neuron::XLACompilableKernelExecution*>(
      operation_context->kernel_execution.get());
  if (!xla_compilable || !xla_compilable->HasDeferredHlo()) return false;
  const bool has_input_transforms = xla_compilable->HasInputTransformations();
  const bool has_output_transforms = xla_compilable->HasOutputTransformations();
  if (!has_input_transforms && !has_output_transforms) return false;

  const std::string& op_name = operation_context->GetOpName();

  std::string merged_key = xla_compilable->GetCompileKey();
  std::optional<PrologueKey> prologue_key;
  if (has_input_transforms) {
    prologue_key = ComputePrologueKey(*xla_compilable, op_name, merged_key);
    merged_key = prologue_key->merged_key;
  }
  if (has_output_transforms) {
    merged_key = ComputeEpilogueKey(*xla_compilable, op_name, merged_key).merged_key;
  }

  // Only the merge path compiles a NEFF under a merged key, so a NEFF under this key is the
  // merged program.
  at::neuron::CompilationCacheKey candidate = xla_compilable->GetCompilationCacheKey();
  candidate.SetKey(merged_key);
  if (!compilation_cache.LoadNeffWithoutIr(candidate)) return false;

  if (prologue_key) ApplyDedupedInputs(xla_compilable, *prologue_key, op_name);
  if (has_output_transforms) {
    AddScatterIotaSources(xla_compilable,
                          OperationEpilogue::ScatterIotaOutputIndices(
                              xla_compilable->GetDstPtrs(), xla_compilable->GetOutputContexts(),
                              op_name, xla_compilable->GetOutputTransformations()),
                          op_name);
  }
  xla_compilable->UpdateCompileKey(merged_key);
  xla_compilable->DropDeferredHlo();

  TORCH_NEURONX_COUNTER("LazyTransformation.MergesSkipped", 1);
  TORCH_NEURONX_DEBUG("Skipped the MLIR merge: the merged NEFF is available", "op=", op_name,
                      "key=", merged_key);
  return true;
}

void LazyTransformationManager::ClearMergedOperationCache() {
  std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
  g_merged_operation_cache.clear();
  TORCH_NEURONX_DEBUG("Cleared MergedOperationCache");
}

size_t LazyTransformationManager::GetMergedOperationCacheSize() {
  std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
  return g_merged_operation_cache.size();
}

// ============================================================================
// ProcessOperationOutputs — Epilogue integration
// ============================================================================

void LazyTransformationManager::ProcessOperationOutputs(
    at::neuron::OperationContext* operation_context) {
  TORCH_CHECK(operation_context != nullptr,
              "[ProcessOperationOutputs] Received null operation_context");

  auto* kernel_ptr = operation_context->kernel_execution.get();
  TORCH_CHECK(kernel_ptr != nullptr,
              "[ProcessOperationOutputs] Operation has null kernel_execution.");

  // Early exit: Only process if kernel is XLA compilable and has output transformations
  // TODO(mengchiy): Remove usage of dynamic_cast
  auto* xla_compilable = dynamic_cast<at::neuron::XLACompilableKernelExecution*>(kernel_ptr);
  if (!xla_compilable || !xla_compilable->HasOutputTransformations()) {
    return;
  }

  const std::string& op_name = operation_context->GetOpName();
  std::vector<std::vector<TensorTransformation>> kernel_transforms =
      xla_compilable->GetOutputTransformations();

  const auto& output_ptrs = xla_compilable->GetDstPtrs();
  const auto& output_contexts = xla_compilable->GetOutputContexts();

  const EpilogueKey key =
      ComputeEpilogueKey(*xla_compilable, op_name, xla_compilable->GetCompileKey());
  const std::string& epilogue_cache_key = key.epilogue_key;
  const std::string& merged_epilogue_cache_key = key.merged_key;

  // Check MergedOperationCache for cached epilogue result
  {
    std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
    auto it = g_merged_operation_cache.find(merged_epilogue_cache_key);
    if (it != g_merged_operation_cache.end()) {
      TORCH_NEURONX_DEBUG("MergedOperationCache HIT (epilogue)", "op=", op_name);
      ApplyCachedMlirToKernel(xla_compilable, it->second.mlir_bytes, merged_epilogue_cache_key);

      // Re-wire extra src tensors for SCATTER_IOTA on cache hit. The kernel only has its
      // original src tensors, and the merged MLIR expects one extra input per scatter output.
      AddScatterIotaSources(xla_compilable, it->second.scatter_iota_output_indices, op_name);
      return;
    }
  }

  TORCH_NEURONX_DEBUG("MergedOperationCache MISS (epilogue)", "op=", op_name);

  // Generate epilogue
  auto epilogue_result = OperationEpilogue::GenerateEpilogue(output_ptrs, output_contexts, op_name,
                                                             kernel_transforms, epilogue_cache_key);

  if (!epilogue_result.success) {
    TORCH_NEURONX_WARN(
        "[ProcessOperationOutputs] Epilogue generation failed, falling back to "
        "CopyBackToOriginal. op=",
        op_name, " error=", epilogue_result.error_message);
    xla_compilable->SetOutputTransformations({});
    return;
  }

  if (!epilogue_result.has_transformations) {
    return;
  }

  // Merge epilogue with operation (appended after)
  auto merged_mlir_bytes = ProcessEpilogueWithMlirMerge(epilogue_result, op_name, xla_compilable);

  ApplyCachedMlirToKernel(xla_compilable, merged_mlir_bytes, merged_epilogue_cache_key);

  // Cache the result — record the SCATTER_IOTA output indices so a cache HIT can
  // re-wire one extra src (the output buffer / flat storage) per scatter output,
  // in the same order the merged program's extra arguments were built. Multiple
  // scatter outputs per op are fully supported (e.g. multi-output ops such as
  // max.dim / min.dim / _native_batch_norm_legit with a strided out= tensor).
  MergedOperationCacheEntry entry;
  entry.mlir_bytes = merged_mlir_bytes;
  entry.scatter_iota_output_indices = epilogue_result.scatter_iota_output_indices;

  std::lock_guard<std::mutex> lock(g_merged_operation_cache_mutex);
  g_merged_operation_cache[merged_epilogue_cache_key] = std::move(entry);
  TORCH_NEURONX_DEBUG("Cached merged epilogue result", "op=", op_name,
                      "num_scatter_outputs=", epilogue_result.scatter_iota_output_indices.size());
}

std::vector<uint8_t> LazyTransformationManager::ProcessEpilogueWithMlirMerge(
    const EpilogueResult& epilogue_result, const std::string& op_name,
    at::neuron::XLACompilableKernelExecution* compilable_kernel) {
  compilable_kernel->MaterializeIr();
  const auto& original_hlo_bytes = compilable_kernel->GetHloBytes();
  std::string original_mlir_str(original_hlo_bytes.begin(), original_hlo_bytes.end());
  const auto& original_output_ptrs = compilable_kernel->GetDstPtrs();

  size_t num_inputs = compilable_kernel->GetSrcPtrs().size();
  size_t num_outputs = original_output_ptrs.size();

  std::vector<size_t> operation_input_slots(num_inputs);
  std::vector<size_t> operation_output_slots(num_outputs);
  std::vector<size_t> epilogue_input_slots(num_outputs);
  std::vector<size_t> epilogue_output_slots(num_outputs);
  // One extra base-storage slot per output (only the scatter outputs' slots are
  // actually wired). Each must be a DISTINCT address so the merge creates a
  // separate function argument.
  const auto& scatter_indices = epilogue_result.scatter_iota_output_indices;
  std::set<size_t> scatter_set(scatter_indices.begin(), scatter_indices.end());
  std::vector<size_t> epilogue_base_slots(num_outputs);

  std::vector<void*> operation_input_addrs, operation_output_addrs;
  std::vector<void*> epilogue_input_addrs, epilogue_output_addrs;

  for (size_t i = 0; i < num_inputs; ++i) {
    operation_input_addrs.push_back(&operation_input_slots[i]);
  }
  for (size_t i = 0; i < num_outputs; ++i) {
    operation_output_addrs.push_back(&operation_output_slots[i]);
    epilogue_output_addrs.push_back(&epilogue_output_slots[i]);
  }

  // Build the epilogue module's input-argument signature in EXACTLY the order
  // GenerateEpilogue produced it: per output, the primary (update) input, then —
  // if that output has a SCATTER_IOTA — its extra base-storage input, immediately
  // after. This interleaved order (primary_0, base_0?, primary_1, base_1?, ...)
  // must match the merged epilogue MLIR's argument order, otherwise the operation
  // outputs and the scatter base storage get wired to the wrong arguments.
  for (size_t i = 0; i < num_outputs; ++i) {
    // Epilogue primary input connects to the operation output of the same index.
    epilogue_input_addrs.push_back(&operation_output_slots[i]);
    if (scatter_set.count(i)) {
      epilogue_input_addrs.push_back(&epilogue_base_slots[i]);
    }
  }
  if (!scatter_indices.empty()) {
    TORCH_NEURONX_DEBUG("ProcessEpilogueWithMlirMerge: adding extra base tensor inputs",
                        "op=", op_name, "num_scatter_outputs=", scatter_indices.size());
  }

  // Merge: operation + epilogue
  torch_neuronx::MergeMapping final_merge_mapping;
  std::string merged_mlir = torch_neuronx::mergeStableHLOModulesSkipIntermediates(
      original_mlir_str, epilogue_result.epilogue_mlir_str, operation_input_addrs,
      operation_output_addrs, epilogue_input_addrs, epilogue_output_addrs, &final_merge_mapping);

  TORCH_CHECK(!merged_mlir.empty(), "Failed to merge operation with epilogue for '", op_name, "'");

  // For each SCATTER_IOTA output the merged program has an extra input (the flat
  // storage). The output buffer IS that flat storage, so add one extra src per
  // scatter output, in ascending output-index order (the same order the extra
  // inputs were appended above and in GenerateEpilogue's per-output merge).
  if (!scatter_indices.empty()) {
    const auto& dst_ptrs = compilable_kernel->GetDstPtrs();
    const auto& dst_ctxs = compilable_kernel->GetOutputContexts();
    const auto& dst_refs = compilable_kernel->GetDstRefs();

    auto src_refs = compilable_kernel->GetSrcRefs();
    auto src_ctxs = compilable_kernel->GetSrcTensorContexts();

    for (size_t out_idx : scatter_indices) {
      if (out_idx < dst_ptrs.size() && out_idx < dst_ctxs.size() && out_idx < dst_refs.size()) {
        src_refs.push_back(dst_refs[out_idx]);
        src_ctxs.push_back(dst_ctxs[out_idx]);
        TORCH_NEURONX_DEBUG("Added flat storage as extra src input (SCATTER_IOTA)", "op=", op_name,
                            "output_idx=", out_idx);
      }
    }

    compilable_kernel->UpdateSrcData(std::move(src_refs), src_ctxs);
    TORCH_NEURONX_DEBUG(
        "After SCATTER_IOTA UpdateSrcData: num_src=", compilable_kernel->GetSrcPtrs().size(),
        " num_dst=", compilable_kernel->GetDstPtrs().size());
  }

  TORCH_NEURONX_DEBUG("Merged operation with epilogue", "op=", op_name,
                      "num_scatter_outputs=", scatter_indices.size());

  return std::vector<uint8_t>(merged_mlir.begin(), merged_mlir.end());
}

}  // namespace lazy
}  // namespace c10_neuron
