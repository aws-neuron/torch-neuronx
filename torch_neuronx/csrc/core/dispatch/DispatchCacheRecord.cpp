#include "torch_neuronx/csrc/core/dispatch/DispatchCacheRecord.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/NeuronOpsApi.h"
#include "torch_neuronx/csrc/core/cache/CacheUtils.h"
#include "torch_neuronx/csrc/core/cache/PersistentCacheBackend.h"
#include "torch_neuronx/csrc/core/dispatch/DispatchUtils.h"
#include "torch_neuronx/csrc/core/dispatch/OutputProcessing.h"
#include "torch_neuronx/csrc/core/utils/PlatformUtils.h"

namespace torch_neuronx {
namespace dispatch {

namespace {

using at::neuron::cache_utils::HashHloCacheKey;
using at::neuron::cache_utils::HloCacheStore;

constexpr char kRecordMagic[] = {'T', 'N', 'X', 'D'};
constexpr uint32_t kRecordVersion = 1;
constexpr const char* kRecordExtension = ".dispatch";

class RecordWriter {
 public:
  template <typename T>
  void Pod(T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    out_.insert(out_.end(), bytes, bytes + sizeof(T));
  }
  void Size(size_t n) { Pod<uint64_t>(n); }
  void Str(const std::string& s) {
    Size(s.size());
    out_.insert(out_.end(), s.begin(), s.end());
  }
  template <typename T>
  void Vec(const std::vector<T>& values) {
    Size(values.size());
    for (const auto& value : values) Pod<T>(value);
  }
  void Pairs(const std::vector<std::pair<int, int>>& pairs) {
    Size(pairs.size());
    for (const auto& [first, second] : pairs) {
      Pod<int32_t>(first);
      Pod<int32_t>(second);
    }
  }
  void Dtype(c10::ScalarType dtype) { Pod<int8_t>(static_cast<int8_t>(dtype)); }
  std::vector<uint8_t> Take() { return std::move(out_); }

 private:
  std::vector<uint8_t> out_;
};

class RecordReader {
 public:
  explicit RecordReader(const std::vector<uint8_t>& in) : in_(in) {}

  template <typename T>
  bool Pod(T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (in_.size() - pos_ < sizeof(T)) return false;
    std::memcpy(&value, in_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return true;
  }
  // Each element takes at least one byte, so a count above the remaining bytes is corrupt.
  bool Size(size_t& n) {
    uint64_t value = 0;
    if (!Pod(value) || value > in_.size() - pos_) return false;
    n = static_cast<size_t>(value);
    return true;
  }
  bool Str(std::string& s) {
    size_t n = 0;
    if (!Size(n)) return false;
    s.assign(reinterpret_cast<const char*>(in_.data() + pos_), n);
    pos_ += n;
    return true;
  }
  template <typename T>
  bool Vec(std::vector<T>& values) {
    size_t n = 0;
    if (!Size(n)) return false;
    values.resize(n);
    for (auto& value : values) {
      if (!Pod(value)) return false;
    }
    return true;
  }
  bool Pairs(std::vector<std::pair<int, int>>& pairs) {
    size_t n = 0;
    if (!Size(n)) return false;
    pairs.resize(n);
    for (auto& [first, second] : pairs) {
      int32_t a = 0;
      int32_t b = 0;
      if (!Pod(a) || !Pod(b)) return false;
      first = a;
      second = b;
    }
    return true;
  }
  bool Flag(bool& value) {
    uint8_t byte = 0;
    if (!Pod(byte) || byte > 1) return false;
    value = byte == 1;
    return true;
  }
  bool Dtype(c10::ScalarType& dtype) {
    int8_t value = 0;
    if (!Pod(value) || value < 0 || value >= static_cast<int8_t>(c10::ScalarType::NumOptions)) {
      return false;
    }
    dtype = static_cast<c10::ScalarType>(value);
    return true;
  }
  bool AtEnd() const { return pos_ == in_.size(); }

 private:
  const std::vector<uint8_t>& in_;
  size_t pos_ = 0;
};

std::vector<std::pair<int, int>> SortedPairs(const std::unordered_map<int, int>& map) {
  std::vector<std::pair<int, int>> pairs(map.begin(), map.end());
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

void WriteOutputSpecs(RecordWriter& w, const std::vector<DispatchCacheEntry::OutputSpec>& specs) {
  w.Size(specs.size());
  for (const auto& spec : specs) {
    w.Vec(spec.shape);
    w.Dtype(spec.dtype);
    w.Pod<uint8_t>(spec.target_strides.has_value() ? 1 : 0);
    if (spec.target_strides) w.Vec(*spec.target_strides);
  }
}

bool ReadOutputSpecs(RecordReader& r, std::vector<DispatchCacheEntry::OutputSpec>& specs) {
  size_t n = 0;
  if (!r.Size(n)) return false;
  specs.resize(n);
  for (auto& spec : specs) {
    bool has_target_strides = false;
    if (!r.Vec(spec.shape) || !r.Dtype(spec.dtype) || !r.Flag(has_target_strides)) return false;
    if (has_target_strides) {
      std::vector<int64_t> strides;
      if (!r.Vec(strides)) return false;
      spec.target_strides = std::move(strides);
    }
  }
  return true;
}

// Returns true when the entry executes a NEFF, so that a loaded entry needs its HLO on a
// NEFF cache miss.
bool NeedsHlo(const DispatchCacheEntry& entry) {
  return !entry.is_empty_tensor && !IsPureInputPassthrough(entry);
}

// An unset variable and an empty value are different settings.
std::string EnvValue(const char* name) {
  const char* value = std::getenv(name);
  return value ? std::string("=") + value : std::string();
}

std::string PrologueValue(const char*) { return IsPrologueEnabled() ? "1" : "0"; }
std::string EpilogueValue(const char*) { return IsEpilogueEnabled() ? "1" : "0"; }
std::string Int64ModeValue(const char*) { return std::to_string(static_cast<int>(GetInt64Mode())); }
std::string DynamicNkiValue(const char*) { return IsDynamicNkiEnabled() ? "1" : "0"; }

// For a variable that is read once with no accessor. The first fingerprint of a process comes
// after the import and near the first dispatch.
std::string ValueAtFirstCall(const char* name) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::string> values;
  std::lock_guard<std::mutex> lock(mutex);
  auto [it, inserted] = values.try_emplace(name);
  if (inserted) it->second = EnvValue(name);
  return it->second;
}

struct LoweringVariable {
  const char* name;
  // Set for a variable that is read only once. A later change of the environment does not
  // reach that reader, but another reader can read the new value. Thus the fingerprint holds
  // both values.
  std::string (*value_in_use)(const char* name) = nullptr;
};

// Environment variables that change an eager lowering or its dispatch entry. The dispatch
// cache key holds none of them. Add a variable here when a lowering starts to read it,
// otherwise a record made under one value serves a process with another value.
constexpr LoweringVariable kLoweringEnvironment[] = {
    // C++ dispatch: the input layout, the output target_strides, and the complex routing.
    {"TORCH_NEURONX_ENABLE_PROLOGUE", PrologueValue},
    {"TORCH_NEURONX_ENABLE_EPILOGUE", EpilogueValue},
    {"TORCH_NEURONX_ENABLE_SCATTER_IOTA", ValueAtFirstCall},
    {"TORCH_NEURONX_COMPLEX_DECOMPOSE"},
    // Python lowering.
    {"TORCH_NEURONX_INT64_MODE", Int64ModeValue},
    {"TORCH_NEURONX_INT64_FULL_CAST"},
    {"TORCH_NEURONX_PACKED_INT64_CHECK_OVERFLOW"},
    {"TORCH_NEURONX_MLIR_ATEN_OPS"},
    {"TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS", DynamicNkiValue},
    {"TORCH_NEURONX_DYNAMIC_NKI_ALLOW_LIST"},
    {"TORCH_NEURONX_DYNAMIC_NKI_BETA_LIST"},
    {"TORCH_NEURONX_USE_TILED_GROUPED_MM_KERNELS", ValueAtFirstCall},
    {"TORCH_NEURONX_NKI_EAGER_DISPATCH"},
    {"TORCH_NEURONX_ENABLE_NKI_FREE_VAR"},
    {"TORCH_NEURONX_ENABLE_NKI_SDPA"},
    {"TORCH_NEURONX_ENABLE_NKI_RING_ATTENTION"},
    {"TORCH_NEURONX_FLEX_NKI_COMPILE_BUDGET_S"},
    {"TORCH_NEURONX_FLEX_DOCUMENT_CAPACITY"},
    {"TORCH_NEURONX_FLEX_VARLEN_FAST_PATH"},
    {"TORCH_NEURONX_EMBEDDING_BWD_NKI_THRESHOLD"},
    {"TORCH_NEURONX_SLICE_SCATTER_PAD_SELECT_MAX_BYTES"},
    {"TORCH_NEURONX_ATEN_HIERARCHY"},
    {"TORCH_NEURONX_ATEN_GMM_ALIGN"},
    {"TORCH_NEURONX_INLINE_INVOKE_SUBGRAPH"},
    {"TORCH_NEURONX_SKIP_OP_PRECONDITIONS"},
    {"TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION"},
    {"TORCH_NEURONX_DEVICE_SORT"},
    {"TORCH_NEURONX_ENABLE_HOST_CC", ValueAtFirstCall},
    {"NEURON_LAUNCH_BLOCKING"},
    {"UNSAFE_FP8FNCAST"},
    // Collectives.
    {"TORCH_NEURONX_SPMD_DISABLE"},
    {"TORCH_NEURONX_VOCAB_SHARDING_SPMD_DISABLE"},
    {"NEURON_DYN_NKI_COLLECTIVES", ValueAtFirstCall},
    {"NEURON_USE_SPLIT_ALLGATHER", ValueAtFirstCall},
    {"NEURON_USE_SPLIT_REDUCE_SCATTER", ValueAtFirstCall},
    {"NEURON_USE_NKI_ALLTOALLV"},
    {"NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE"},
    // Read by the NKI compiler when a lowering traces an NKI kernel.
    {"NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE"},
    {"NKI_USE_COLZ"},
    {"NKI_COMPILE_MODE"},
    {"NKI_STABLE_OP_ID"},
};

// Reads the environment on each call, because a process can change it after import. An
// environment value cannot hold '\0', so '\0' after each field keeps two settings apart.
std::string LoweringEnvironment() {
  std::string joined;
  for (const auto& var : kLoweringEnvironment) {
    joined += var.name;
    joined += '\0';
    if (var.value_in_use != nullptr) joined += var.value_in_use(var.name);
    joined += '\0';
    joined += EnvValue(var.name);
    joined += '\0';
  }
  return joined;
}

}  // namespace

bool IsDispatchRecordStoreEnabled() {
  return at::neuron::utils::GetHloCacheMode() == at::neuron::utils::HloCacheMode::kReadHint &&
         !at::neuron::PersistentCacheBackend::IsCachingDisabled();
}

std::string DispatchRecordName(const std::string& dispatch_cache_key,
                               const std::string& version_hash) {
  return HashHloCacheKey("dispatch_v" + std::to_string(kRecordVersion) + '\xff' + version_hash +
                         '\xff' + LoweringEnvironment() + '\xff' + dispatch_cache_key);
}

std::vector<uint8_t> SerializeDispatchCacheEntry(const DispatchCacheEntry& entry) {
  RecordWriter w;
  for (char c : kRecordMagic) w.Pod<char>(c);
  w.Pod<uint32_t>(kRecordVersion);

  w.Str(entry.hlo_cache_key);
  w.Str(entry.hlo_hash);
  w.Str(entry.neff_cache_key);
  w.Vec(entry.kept_input_indices);
  w.Pod<int64_t>(entry.ir_input_count);
  w.Vec(entry.broadcast_int64_inputs);
  w.Vec(entry.kept_output_indices);
  WriteOutputSpecs(w, entry.output_specs);
  WriteOutputSpecs(w, entry.original_output_specs);
  w.Pairs(SortedPairs(entry.passthrough_mappings));
  w.Pairs(entry.input_output_aliases);
  w.Str(entry.op_name);
  w.Pod<uint8_t>(entry.is_inplace ? 1 : 0);
  w.Pod<uint8_t>(entry.has_collectives ? 1 : 0);
  w.Pod<uint8_t>(entry.is_empty_tensor ? 1 : 0);
  w.Size(entry.inferred_output_dtypes.size());
  for (auto dtype : entry.inferred_output_dtypes) w.Dtype(dtype);
  w.Size(entry.nki_output_specs.size());
  for (const auto& spec : entry.nki_output_specs) {
    w.Str(spec.dtype_str);
    w.Vec(spec.shape);
  }
  w.Pairs(SortedPairs(entry.nki_operand_output_aliases));
  w.Pod<uint8_t>(entry.has_nki_config ? 1 : 0);
  return w.Take();
}

std::shared_ptr<DispatchCacheEntry> DeserializeDispatchCacheEntry(
    const std::vector<uint8_t>& bytes) {
  RecordReader r(bytes);
  for (char expected : kRecordMagic) {
    char c = 0;
    if (!r.Pod(c) || c != expected) return nullptr;
  }
  uint32_t version = 0;
  if (!r.Pod(version) || version != kRecordVersion) return nullptr;

  auto entry = std::make_shared<DispatchCacheEntry>();
  std::vector<std::pair<int, int>> passthrough_mappings;
  std::vector<std::pair<int, int>> nki_operand_output_aliases;
  size_t num_inferred_dtypes = 0;
  size_t num_nki_specs = 0;

  bool ok = r.Str(entry->hlo_cache_key) && r.Str(entry->hlo_hash) && r.Str(entry->neff_cache_key) &&
            r.Vec(entry->kept_input_indices) && r.Pod(entry->ir_input_count) &&
            r.Vec(entry->broadcast_int64_inputs) && r.Vec(entry->kept_output_indices) &&
            ReadOutputSpecs(r, entry->output_specs) &&
            ReadOutputSpecs(r, entry->original_output_specs) && r.Pairs(passthrough_mappings) &&
            r.Pairs(entry->input_output_aliases) && r.Str(entry->op_name) &&
            r.Flag(entry->is_inplace) && r.Flag(entry->has_collectives) &&
            r.Flag(entry->is_empty_tensor) && r.Size(num_inferred_dtypes);
  if (!ok) return nullptr;

  entry->inferred_output_dtypes.resize(num_inferred_dtypes);
  for (auto& dtype : entry->inferred_output_dtypes) {
    if (!r.Dtype(dtype)) return nullptr;
  }
  if (!r.Size(num_nki_specs)) return nullptr;
  entry->nki_output_specs.resize(num_nki_specs);
  for (auto& spec : entry->nki_output_specs) {
    if (!r.Str(spec.dtype_str) || !r.Vec(spec.shape)) return nullptr;
  }
  if (!r.Pairs(nki_operand_output_aliases) || !r.Flag(entry->has_nki_config) || !r.AtEnd()) {
    return nullptr;
  }

  entry->passthrough_mappings.insert(passthrough_mappings.begin(), passthrough_mappings.end());
  entry->nki_operand_output_aliases.insert(nki_operand_output_aliases.begin(),
                                           nki_operand_output_aliases.end());
  return entry;
}

std::shared_ptr<DispatchCacheEntry> LoadDispatchRecord(const std::string& name) {
  auto bytes = HloCacheStore(kRecordExtension).Get(name);
  if (!bytes) return nullptr;

  auto entry = DeserializeDispatchCacheEntry(*bytes);
  if (!entry) {
    TORCH_NEURONX_DEBUG("Dispatch record is corrupt or from another version", "name=", name);
    return nullptr;
  }
  if (NeedsHlo(*entry) && (entry->hlo_cache_key.empty() ||
                           !HloCacheStore().Exists(HashHloCacheKey(entry->hlo_cache_key)))) {
    TORCH_NEURONX_DEBUG("Dispatch record has no HLO in the HLO cache", "name=", name);
    return nullptr;
  }
  return entry;
}

void StoreDispatchRecord(const std::string& name, DispatchCacheEntry& entry) {
  if (NeedsHlo(entry)) {
    if (entry.hlo_cache_key.empty() || entry.stablehlo_bytes.empty()) return;
    auto stored = HloCacheStore().Get(HashHloCacheKey(entry.hlo_cache_key));
    if (!stored || *stored != entry.stablehlo_bytes) {
      TORCH_NEURONX_DEBUG("Skipping dispatch record: the HLO cache holds other bytes",
                          "op=", entry.op_name);
      return;
    }
    entry.hlo_hash = at::neuron::cache_utils::ComputeXXH3Hash128(entry.stablehlo_bytes);
  }
  HloCacheStore(kRecordExtension).Put(name, SerializeDispatchCacheEntry(entry));
}

void RemoveDispatchRecord(const std::string& name) { HloCacheStore(kRecordExtension).Remove(name); }

std::string LoweringEnvironmentHash() {
  return at::neuron::cache_utils::HashCacheKeyString(LoweringEnvironment());
}

std::vector<std::string> LoweringEnvironmentVariables() {
  std::vector<std::string> names;
  for (const auto& var : kLoweringEnvironment) names.emplace_back(var.name);
  return names;
}

}  // namespace dispatch
}  // namespace torch_neuronx
