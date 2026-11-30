#pragma once

#include <list>
#include <optional>

#include "torch_neuronx/csrc/core/concatenation/IrNode.h"

namespace torch_neuronx {

enum class ConcatenationRejectionReason {
  SharedRegionMismatch,
  MissingRegionMetadata,
  UnsupportedLayout,
  ReusedStorage,
  DuplicateExternalResults,
};

const char* ConcatenationRejectionMessage(ConcatenationRejectionReason reason);

// Check shared storage before the merger can treat different regions as one tensor.
// Return the first storage rejection reason, or nullopt to permit later graph and output checks.
std::optional<ConcatenationRejectionReason> GetStorageRejectionReason(
    const std::list<IrNode*>& nodes);

}  // namespace torch_neuronx
