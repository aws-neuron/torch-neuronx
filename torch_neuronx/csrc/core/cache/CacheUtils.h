#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "torch_neuronx/csrc/core/cache/PersistentCacheBackend.h"

namespace at::neuron {
namespace cache_utils {

// Computes XXH3_128 hash of byte vector and returns a 32-character hex string.
//
// This is the hashing function used for persistent cache keys.
// Returns a string of 32 hex characters representing the 128-bit hash.
// For null or empty input, returns a 32-char string of zeros.
//
// Args:
//   data: bytes vector to hash
//
// Returns:
//   32-character hex string (128-bit hash)
std::string ComputeXXH3Hash128(const std::vector<uint8_t>& data);

// Returns a filesystem-safe 32-character hex name for a cache key string.
//
// Use this for a store that is already keyed by its own frontend key, for example the
// HLO cache. Do NOT use it for the persistent NEFF key: that key must stay
// content-addressed on the lowered IR. See CompilationCacheKey.
std::string HashCacheKeyString(const std::string& key);

// Returns a filesystem-safe 32-character hex name for an HLO cache entry.
//
// Folds in CompilationCacheKey::BuildCompilerExtension(). The HLO is target-specific
// (flex-attention bakes `grid: [lnc]` into the graph) and the eager frontend key carries
// no platform target and no LNC count.
std::string HashHloCacheKey(const std::string& key);

// Returns the persistent HLO cache store in TORCH_NEURONX_HLO_CACHE_DIR (default
// /tmp/hlo_cache). Name each entry with HashHloCacheKey(). The extension selects one
// kind of entry: ".bin" for the HLO and manifest blobs of python_ops/compilation/hlo_cache.py.
PersistentCacheBackend HloCacheStore(const std::string& extension = ".bin");

// Returns the full compilation working directory path for a given kernel ID.
//
// The path is constructed as: <debug_dir>/neuronx-cc/<random hash>
// where debug_dir is obtained from GetDebugDir().
//
// Returns the full path to the compilation working directory.
std::string GetCompilationWorkdir();

// Checks if compilation artifacts should be preserved.
//
// Reads the TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS environment variable.
// Returns true if the lowercase value is "1", "true", or "yes".
//
// Returns true if artifacts should be preserved, false otherwise.
bool ShouldPreserveCompilationArtifacts();

}  // namespace cache_utils
}  // namespace at::neuron
