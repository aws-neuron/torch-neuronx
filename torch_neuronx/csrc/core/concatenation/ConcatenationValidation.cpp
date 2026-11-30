#include "ConcatenationValidation.h"

#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace torch_neuronx {

namespace {

bool HasRegionMetadata(const at::neuron::TensorContext& context) {
  return context.element_size != 0 &&
         context.numel <= std::numeric_limits<size_t>::max() / context.element_size &&
         context.size_bytes == context.numel * context.element_size &&
         context.storage_offset <= std::numeric_limits<size_t>::max() / context.element_size;
}

bool SameRegion(const at::neuron::TensorContext& first, const at::neuron::TensorContext& second) {
  return first.storage_offset == second.storage_offset && first.size_bytes == second.size_bytes &&
         first.element_size == second.element_size && first.numel == second.numel &&
         first.shape == second.shape && first.get_dtype() == second.get_dtype() &&
         first.get_layout() == second.get_layout() && first.get_device() == second.get_device();
}

}  // namespace

const char* ConcatenationRejectionMessage(ConcatenationRejectionReason reason) {
  switch (reason) {
    case ConcatenationRejectionReason::SharedRegionMismatch:
      return "Shared storage has different tensor regions. Execute the original operations.";
    case ConcatenationRejectionReason::MissingRegionMetadata:
      return "Shared storage has incomplete region metadata. Execute the original operations.";
    case ConcatenationRejectionReason::UnsupportedLayout:
      return "Shared storage lacks a linear binding or supported layout. "
             "Execute the original operations.";
    case ConcatenationRejectionReason::ReusedStorage:
      return "Buffered operations reuse a storage address. Execute the original operations.";
    case ConcatenationRejectionReason::DuplicateExternalResults:
      return "Required outputs repeat a storage address. Execute the original "
             "operations.";
  }
  return "The concat mapping is unsupported. Execute the original operations.";
}

std::optional<ConcatenationRejectionReason> GetStorageRejectionReason(
    const std::list<IrNode*>& nodes) {
  struct StorageUse {
    const at::neuron::TensorContext* context;
    const void* owner;
  };
  std::unordered_map<void*, StorageUse> storage_uses;
  std::unordered_set<void*> allocations;
  std::unordered_set<void*> frees;

  auto check_tensors = [&](const std::vector<void*>& addresses,
                           const std::vector<at::neuron::TensorDataRef>& references,
                           const std::vector<at::neuron::TensorContext>& contexts)
      -> std::optional<ConcatenationRejectionReason> {
    for (size_t index = 0; index < addresses.size(); ++index) {
      void* address = addresses[index];
      if (!address) continue;
      if (frees.count(address)) return ConcatenationRejectionReason::ReusedStorage;
      const void* owner = index < references.size() ? references[index].tensor_ptr.get() : nullptr;
      const auto* context = index < contexts.size() ? &contexts[index] : nullptr;
      auto [position, inserted] = storage_uses.try_emplace(address, StorageUse{context, owner});
      if (inserted) continue;
      const auto& previous = position->second;
      // A different owner can reuse the same address without allocation or free hints.
      if (previous.owner && owner && previous.owner != owner) {
        return ConcatenationRejectionReason::ReusedStorage;
      }
      if (!previous.context || !context || !HasRegionMetadata(*previous.context) ||
          !HasRegionMetadata(*context)) {
        return ConcatenationRejectionReason::MissingRegionMetadata;
      }
      if (previous.context->get_layout() != c10::kStrided ||
          context->get_layout() != c10::kStrided || !previous.context->raw_linear_binding ||
          !context->raw_linear_binding) {
        return ConcatenationRejectionReason::UnsupportedLayout;
      }
      // The merger matches dependencies and common inputs by base address.
      // Reject different regions so it cannot connect a reader to the wrong slice.
      if (!SameRegion(*previous.context, *context)) {
        return ConcatenationRejectionReason::SharedRegionMismatch;
      }
    }
    return std::nullopt;
  };

  for (const auto* node : nodes) {
    if (node->ir_type == IrNodeType::ALLOC_HINT) {
      void* address = static_cast<const AllocHintNode*>(node)->alloc_address;
      // A reused address can belong to a different storage lifetime.
      // The merger can mistake it for the previous storage.
      if (address &&
          (storage_uses.count(address) || allocations.count(address) || frees.count(address))) {
        return ConcatenationRejectionReason::ReusedStorage;
      }
      allocations.insert(address);
    } else if (node->ir_type == IrNodeType::DEALLOC_HINT) {
      frees.insert(static_cast<const DeallocHintNode*>(node)->dealloc_address);
    } else {
      if (auto reason = check_tensors(node->inputs, node->input_data_refs, node->input_contexts)) {
        return reason;
      }
      if (auto reason =
              check_tensors(node->outputs, node->output_data_refs, node->output_contexts)) {
        return reason;
      }
    }
  }
  return std::nullopt;
}

}  // namespace torch_neuronx
