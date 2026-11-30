#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace at::neuron::precompiled {

// A store of the library. Each store mirrors one persistent cache store and uses its keys.
enum class Store {
  kNeff,  // The NEFF, by persistent NEFF cache key.
};

// Read-only pre-compiled artifacts that ship in the torch-neuronx package.
//
// The root holds one pack for each platform target and logical core count:
//
//   <root>/<target>_lnc<lnc>/index.json
//
// index.json has the pack header and one map for each store, from a key to a file of the pack
// and its XXH3 hash. A file path is relative to the pack directory.
class Library {
 public:
  // Change the format when a reader of the old format would misread a new pack. A new store
  // map does not change it, because a reader skips the maps it does not know.
  static constexpr int kFormat = 1;

  // Opens the pack of target and lnc under root. The library is empty when the pack is
  // missing, or when its index does not match format, target, lnc or compiler_version.
  Library(const std::filesystem::path& root, const std::string& target, const std::string& lnc,
          const std::string& compiler_version);

  // Returns the library of this process. It opens on the first call, with the root of the
  // SetRoot call, the platform target, the logical core count and the compiler version.
  // TORCH_NEURONX_DISABLE_PRECOMPILED=1 or TORCH_NEURONX_NEFF_DISABLE_CACHE=1 turns it off.
  static const Library& Instance();

  // Sets the root of Instance(). An empty root turns the library off. A call after the first
  // Instance() call only warns.
  static void SetRoot(const std::filesystem::path& root);

  // Returns the item of store under key, or nullopt. A file whose hash does not match the
  // index is a miss. Never throws.
  std::optional<std::vector<uint8_t>> Read(Store store, const std::string& key) const;

  // "ok", "off", or the reason why the library is empty.
  const std::string& Status() const { return status_; }

  size_t Size(Store store) const { return entries_[static_cast<size_t>(store)].size(); }

 private:
  struct Entry {
    std::string file;
    std::string xxh3;
  };
  static constexpr size_t kStores = 1;

  void Load(const std::string& target, const std::string& lnc, const std::string& compiler_version);

  std::filesystem::path dir_;
  std::array<std::unordered_map<std::string, Entry>, kStores> entries_;
  std::string status_;
};

}  // namespace at::neuron::precompiled
