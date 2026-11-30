#include "torch_neuronx/csrc/core/precompiled/PrecompiledLibrary.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>

#include "llvm/Support/JSON.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/cache/CacheUtils.h"
#include "torch_neuronx/csrc/core/cache/PersistentCacheBackend.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"
#include "torch_neuronx/csrc/core/utils/PlatformUtils.h"

namespace at::neuron::precompiled {

namespace {

std::mutex g_root_mutex;
std::filesystem::path g_root;
bool g_opened = false;

std::optional<std::vector<uint8_t>> ReadFile(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return std::nullopt;
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>());
}

// The index map of each store, in Store order.
constexpr std::array<const char*, 1> kStoreMaps = {"neffs"};

// A pack file path must stay in the pack directory.
bool IsPackPath(const std::filesystem::path& path) {
  return !path.empty() && path.is_relative() &&
         std::none_of(path.begin(), path.end(), [](const auto& part) { return part == ".."; });
}

std::string Mismatch(const std::string& field, const std::string& pack,
                     const std::string& process) {
  return field + " mismatch: pack " + pack + ", process " + process;
}

}  // namespace

Library::Library(const std::filesystem::path& root, const std::string& target,
                 const std::string& lnc, const std::string& compiler_version) {
  if (root.empty()) {
    status_ = "off";
    return;
  }
  dir_ = root / (target + "_lnc" + lnc);
  Load(target, lnc, compiler_version);
  if (status_ == "ok") {
    TORCH_NEURONX_INFO("Pre-compiled pack loaded", "dir=", dir_.string(),
                       "neffs=", Size(Store::kNeff));
  } else {
    TORCH_NEURONX_INFO("Pre-compiled pack is not used", "dir=", dir_.string(), "reason=", status_);
  }
}

void Library::Load(const std::string& target, const std::string& lnc,
                   const std::string& compiler_version) {
  const auto text = ReadFile(dir_ / "index.json");
  if (!text) {
    status_ = "no pack";
    return;
  }
  auto parsed =
      llvm::json::parse(llvm::StringRef(reinterpret_cast<const char*>(text->data()), text->size()));
  if (!parsed) {
    status_ = "bad index: " + llvm::toString(parsed.takeError());
    return;
  }
  const llvm::json::Object* index = parsed->getAsObject();
  if (index == nullptr) {
    status_ = "bad index: not an object";
    return;
  }
  const auto str = [&](llvm::StringRef k) { return index->getString(k).value_or("").str(); };
  const int64_t format = index->getInteger("format").value_or(-1);
  if (format != kFormat) {
    status_ = Mismatch("format", std::to_string(format), std::to_string(kFormat));
    return;
  }
  if (str("target") != target) {
    status_ = Mismatch("target", str("target"), target);
    return;
  }
  if (str("lnc") != lnc) {
    status_ = Mismatch("lnc", str("lnc"), lnc);
    return;
  }
  if (str("neuronx_cc") != compiler_version) {
    status_ = Mismatch("neuronx_cc", str("neuronx_cc"), compiler_version);
    return;
  }
  static_assert(kStoreMaps.size() == kStores);
  for (size_t store = 0; store < kStores; ++store) {
    const llvm::json::Object* items = index->getObject(kStoreMaps[store]);
    if (items == nullptr) continue;
    for (const auto& [key, value] : *items) {
      const llvm::json::Object* entry = value.getAsObject();
      const auto file = entry ? entry->getString("file") : std::nullopt;
      const auto xxh3 = entry ? entry->getString("xxh3") : std::nullopt;
      if (!file || !xxh3 || !IsPackPath(file->str())) {
        TORCH_NEURONX_WARN("Pre-compiled index entry is not valid. Skipping it.",
                           "dir=", dir_.string(), "key=", key.str());
        continue;
      }
      entries_[store].emplace(key.str(), Entry{file->str(), xxh3->str()});
    }
  }
  status_ = "ok";
}

const Library& Library::Instance() {
  static const Library library = [] {
    std::filesystem::path root;
    {
      std::lock_guard<std::mutex> lock(g_root_mutex);
      root = g_root;
      g_opened = true;
    }
    // The pack is a part of the NEFF cache, thus TORCH_NEURONX_NEFF_DISABLE_CACHE=1 also
    // turns it off.
    const char* env = std::getenv("TORCH_NEURONX_DISABLE_PRECOMPILED");
    if (root.empty() || (env != nullptr && std::string(env) == "1") ||
        PersistentCacheBackend::IsCachingDisabled()) {
      return Library({}, "", "", "");
    }
    return Library(root, utils::GetPlatformTarget(), utils::GetLogicalNeuronCores(),
                   utils::GetCompilerVersion());
  }();
  return library;
}

void Library::SetRoot(const std::filesystem::path& root) {
  std::lock_guard<std::mutex> lock(g_root_mutex);
  if (g_opened) {
    TORCH_NEURONX_WARN("The pre-compiled library is already open. The new root is not used.",
                       "root=", root.string());
    return;
  }
  g_root = root;
}

std::optional<std::vector<uint8_t>> Library::Read(Store store, const std::string& key) const {
  const auto& entries = entries_[static_cast<size_t>(store)];
  const auto it = entries.find(key);
  if (it == entries.end()) return std::nullopt;
  auto bytes = ReadFile(dir_ / it->second.file);
  if (!bytes) {
    TORCH_NEURONX_WARN("Pre-compiled file is missing", "key=", key);
    return std::nullopt;
  }
  if (cache_utils::ComputeXXH3Hash128(*bytes) != it->second.xxh3) {
    TORCH_NEURONX_WARN("Pre-compiled file hash does not match the index", "key=", key);
    return std::nullopt;
  }
  TORCH_NEURONX_COUNTER("Precompiled.Hits", 1);
  TORCH_NEURONX_DEBUG("Pre-compiled hit", "key=", key, "size=", bytes->size());
  return bytes;
}

}  // namespace at::neuron::precompiled
