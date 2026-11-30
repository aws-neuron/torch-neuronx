#pragma once

#include <memory>
#include <string>
#include <vector>

#include "torch_neuronx/csrc/core/dispatch/NeuronDispatcher.h"

namespace torch_neuronx {
namespace dispatch {

// A dispatch record persists one DispatchCacheEntry, so that a new process can dispatch an
// op with no Python lowering. The record holds every field except the HLO. The HLO stays in
// the persistent HLO cache, and the kernel reads it only for a compile or an IR merge.
// Records are in TORCH_NEURONX_HLO_CACHE_DIR with the extension ".dispatch".

// Returns true when TORCH_NEURONX_HLO_CACHE=read_hint (the default) and caching is not disabled.
bool IsDispatchRecordStoreEnabled();

// Returns the record name of a dispatch cache key. The dispatch cache key holds neither the
// lowering sources nor the environment, so the name folds in version_hash (the value of
// global_version_hash()) and the value of each environment variable in the explicit list of
// variables that change a lowering (kLoweringEnvironment).
std::string DispatchRecordName(const std::string& dispatch_cache_key,
                               const std::string& version_hash);

std::vector<uint8_t> SerializeDispatchCacheEntry(const DispatchCacheEntry& entry);

// Returns nullptr when the bytes are not a complete record of the current version.
std::shared_ptr<DispatchCacheEntry> DeserializeDispatchCacheEntry(
    const std::vector<uint8_t>& bytes);

// Returns the entry of a record, without HLO bytes. Returns nullptr on a miss, and when the
// HLO cache no longer holds the HLO that the entry needs.
std::shared_ptr<DispatchCacheEntry> LoadDispatchRecord(const std::string& name);

// Writes the record of an entry that a lowering produced, and sets entry.hlo_hash. A loaded
// entry must find its HLO in the HLO cache, so an entry whose HLO cache entry holds other
// bytes gets no record.
void StoreDispatchRecord(const std::string& name, DispatchCacheEntry& entry);

// Deletes a record whose HLO is gone, so the next process lowers the op again.
void RemoveDispatchRecord(const std::string& name);

// Returns a 32-character hash of the value of each variable in kLoweringEnvironment. The
// Python lowering adds it to each cache key, so the HLO cache entry, the NEFF base key, and
// the key hint of an op all change with the lowering environment.
std::string LoweringEnvironmentHash();

// Returns the name of each variable in kLoweringEnvironment.
std::vector<std::string> LoweringEnvironmentVariables();

}  // namespace dispatch
}  // namespace torch_neuronx
