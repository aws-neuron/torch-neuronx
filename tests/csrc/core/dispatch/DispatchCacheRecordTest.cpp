#include <gtest/gtest.h>

#include <cstdlib>
#include <map>
#include <memory>

#include "torch_neuronx/csrc/core/KernelExecution.h"
#include "torch_neuronx/csrc/core/cache/CacheUtils.h"
#include "torch_neuronx/csrc/core/dispatch/DispatchCacheRecord.h"
#include "torch_neuronx/csrc/core/dispatch/DispatchUtils.h"
#include "torch_neuronx/csrc/core/utils/TempDirectory.h"

namespace torch_neuronx {
namespace dispatch {
namespace {

using at::neuron::cache_utils::ComputeXXH3Hash128;
using at::neuron::cache_utils::HashHloCacheKey;
using at::neuron::cache_utils::HloCacheStore;

DispatchCacheEntry FullEntry() {
  DispatchCacheEntry entry;
  entry.stablehlo_bytes = {'h', 'l', 'o'};
  entry.hlo_cache_key = "add.Tensor--_[2,3]:Float:abc_v1_hlo";
  entry.hlo_hash = "0123456789abcdef0123456789abcdef";
  entry.neff_cache_key = "add.Tensor--_[2,3]:Float:abc";
  entry.kept_input_indices = {0, 2};
  entry.ir_input_count = 2;
  entry.broadcast_int64_inputs = {1};
  entry.kept_output_indices = {1};
  entry.output_specs = {{{2, 3}, c10::ScalarType::Float, std::vector<int64_t>{1, 2}},
                        {{4}, c10::ScalarType::Int, std::nullopt}};
  entry.original_output_specs = {{{2, 3}, c10::ScalarType::Double, std::nullopt},
                                 {{}, c10::ScalarType::Undefined, std::nullopt}};
  entry.passthrough_mappings = {{1, 0}, {3, 2}};
  entry.input_output_aliases = {{0, 0}, {1, 1}};
  entry.op_name = "add.Tensor";
  entry.is_inplace = true;
  entry.has_collectives = true;
  entry.inferred_output_dtypes = {c10::ScalarType::Long, c10::ScalarType::Undefined};
  entry.nki_output_specs = {{"bfloat16", {8, 16}}};
  entry.nki_operand_output_aliases = {{2, 0}};
  entry.has_nki_config = true;
  return entry;
}

void ExpectSameSpecs(const std::vector<DispatchCacheEntry::OutputSpec>& actual,
                     const std::vector<DispatchCacheEntry::OutputSpec>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual[i].shape, expected[i].shape);
    EXPECT_EQ(actual[i].dtype, expected[i].dtype);
    EXPECT_EQ(actual[i].target_strides, expected[i].target_strides);
  }
}

TEST(DispatchCacheRecordTest, RoundTripKeepsEveryFieldButTheHlo) {
  const auto expected = FullEntry();
  auto actual = DeserializeDispatchCacheEntry(SerializeDispatchCacheEntry(expected));
  ASSERT_NE(actual, nullptr);

  EXPECT_TRUE(actual->stablehlo_bytes.empty());
  EXPECT_EQ(actual->hlo_cache_key, expected.hlo_cache_key);
  EXPECT_EQ(actual->hlo_hash, expected.hlo_hash);
  EXPECT_EQ(actual->neff_cache_key, expected.neff_cache_key);
  EXPECT_EQ(actual->kept_input_indices, expected.kept_input_indices);
  EXPECT_EQ(actual->ir_input_count, expected.ir_input_count);
  EXPECT_EQ(actual->broadcast_int64_inputs, expected.broadcast_int64_inputs);
  EXPECT_EQ(actual->kept_output_indices, expected.kept_output_indices);
  ExpectSameSpecs(actual->output_specs, expected.output_specs);
  ExpectSameSpecs(actual->original_output_specs, expected.original_output_specs);
  EXPECT_EQ(actual->passthrough_mappings, expected.passthrough_mappings);
  EXPECT_EQ(actual->input_output_aliases, expected.input_output_aliases);
  EXPECT_EQ(actual->op_name, expected.op_name);
  EXPECT_EQ(actual->is_inplace, expected.is_inplace);
  EXPECT_EQ(actual->has_collectives, expected.has_collectives);
  EXPECT_EQ(actual->is_empty_tensor, expected.is_empty_tensor);
  EXPECT_EQ(actual->inferred_output_dtypes, expected.inferred_output_dtypes);
  ASSERT_EQ(actual->nki_output_specs.size(), 1u);
  EXPECT_EQ(actual->nki_output_specs[0].dtype_str, "bfloat16");
  EXPECT_EQ(actual->nki_output_specs[0].shape, (std::vector<int64_t>{8, 16}));
  EXPECT_EQ(actual->nki_operand_output_aliases, expected.nki_operand_output_aliases);
  EXPECT_EQ(actual->has_nki_config, expected.has_nki_config);
}

TEST(DispatchCacheRecordTest, RejectsAnIncompleteRecord) {
  auto bytes = SerializeDispatchCacheEntry(FullEntry());

  auto truncated = bytes;
  truncated.pop_back();
  EXPECT_EQ(DeserializeDispatchCacheEntry(truncated), nullptr);

  auto extended = bytes;
  extended.push_back(0);
  EXPECT_EQ(DeserializeDispatchCacheEntry(extended), nullptr);

  EXPECT_EQ(DeserializeDispatchCacheEntry({}), nullptr);
}

TEST(DispatchCacheRecordTest, RejectsAnotherVersion) {
  auto bytes = SerializeDispatchCacheEntry(FullEntry());
  // The version follows the 4-byte magic.
  bytes[4] ^= 0xFF;
  EXPECT_EQ(DeserializeDispatchCacheEntry(bytes), nullptr);
}

class DispatchRecordStoreTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (const char* name : kSavedVars) {
      if (const char* value = std::getenv(name)) saved_[name] = value;
    }
    // Fix the platform, so HashHloCacheKey() does not query the runtime.
    setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2", 1);
    setenv("NEURON_LOGICAL_NC_CONFIG", "2", 1);
    setenv("TORCH_NEURONX_HLO_CACHE_DIR", hlo_cache_dir_.path().c_str(), 1);
    unsetenv("TORCH_NEURONX_ENABLE_EPILOGUE");
    unsetenv("TORCH_NEURONX_LOG_LEVEL");
  }

  void TearDown() override {
    for (const char* name : kSavedVars) {
      auto it = saved_.find(name);
      if (it != saved_.end()) {
        setenv(name, it->second.c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  }

  static constexpr const char* kSavedVars[] = {
      "NEURON_PLATFORM_TARGET_OVERRIDE", "NEURON_LOGICAL_NC_CONFIG",
      "TORCH_NEURONX_HLO_CACHE_DIR",     "TORCH_NEURONX_ENABLE_EPILOGUE",
      "TORCH_NEURONX_ENABLE_NKI_SDPA",   "TORCH_NEURONX_LOG_LEVEL",
  };

  at::neuron::TempDirectory hlo_cache_dir_{"dispatch_record_test_"};
  std::map<std::string, std::string> saved_;
};

TEST_F(DispatchRecordStoreTest, NameChangesWithTheVersionHash) {
  EXPECT_NE(DispatchRecordName("add--key", "version_a"),
            DispatchRecordName("add--key", "version_b"));
}

TEST_F(DispatchRecordStoreTest, NameChangesWithALoweringVariable) {
  const auto before = DispatchRecordName("add--key", "version");
  setenv("TORCH_NEURONX_ENABLE_NKI_SDPA", "0", 1);
  EXPECT_NE(DispatchRecordName("add--key", "version"), before);
}

// C++ reads TORCH_NEURONX_INT64_MODE once. The name must follow the mode in use, also when
// the environment does not change.
TEST_F(DispatchRecordStoreTest, NameChangesWithTheInt64ModeInUse) {
  const auto before = DispatchRecordName("add--key", "version");
  SetInt64ModeForTesting(GetInt64Mode() == Int64Mode::kPacked ? Int64Mode::kNative
                                                              : Int64Mode::kPacked);
  const auto changed = DispatchRecordName("add--key", "version");
  ResetInt64ModeFromEnv();
  EXPECT_NE(changed, before);
}

TEST_F(DispatchRecordStoreTest, NameIgnoresALogVariable) {
  const auto before = DispatchRecordName("add--key", "version");
  setenv("TORCH_NEURONX_LOG_LEVEL", "3", 1);
  EXPECT_EQ(DispatchRecordName("add--key", "version"), before);
}

TEST_F(DispatchRecordStoreTest, LoadedEntryDefersItsHlo) {
  auto entry = FullEntry();
  entry.passthrough_mappings.clear();
  HloCacheStore().Put(HashHloCacheKey(entry.hlo_cache_key), entry.stablehlo_bytes);

  StoreDispatchRecord("record", entry);
  auto loaded = LoadDispatchRecord("record");

  ASSERT_NE(loaded, nullptr);
  EXPECT_TRUE(loaded->stablehlo_bytes.empty());
  EXPECT_EQ(loaded->hlo_hash, ComputeXXH3Hash128(entry.stablehlo_bytes));
  EXPECT_EQ(loaded->op_name, entry.op_name);
}

TEST_F(DispatchRecordStoreTest, NoRecordWhenTheHloCacheHoldsOtherBytes) {
  auto entry = FullEntry();
  HloCacheStore().Put(HashHloCacheKey(entry.hlo_cache_key), std::vector<uint8_t>{'x'});

  StoreDispatchRecord("record", entry);
  EXPECT_EQ(LoadDispatchRecord("record"), nullptr);
}

TEST_F(DispatchRecordStoreTest, LoadMissesWhenTheHloIsGone) {
  auto entry = FullEntry();
  const auto hlo_name = HashHloCacheKey(entry.hlo_cache_key);
  HloCacheStore().Put(hlo_name, entry.stablehlo_bytes);
  StoreDispatchRecord("record", entry);

  HloCacheStore().Remove(hlo_name);
  EXPECT_EQ(LoadDispatchRecord("record"), nullptr);
}

TEST_F(DispatchRecordStoreTest, EntryWithNoNeffNeedsNoHlo) {
  DispatchCacheEntry entry;
  entry.op_name = "empty_like";
  entry.is_empty_tensor = true;
  entry.original_output_specs = {{{0, 4}, c10::ScalarType::Float, std::nullopt}};

  StoreDispatchRecord("record", entry);
  auto loaded = LoadDispatchRecord("record");
  ASSERT_NE(loaded, nullptr);
  EXPECT_TRUE(loaded->is_empty_tensor);
}

TEST_F(DispatchRecordStoreTest, RemovedRecordMisses) {
  DispatchCacheEntry entry;
  entry.op_name = "empty_like";
  entry.is_empty_tensor = true;
  StoreDispatchRecord("record", entry);

  RemoveDispatchRecord("record");
  EXPECT_EQ(LoadDispatchRecord("record"), nullptr);
}

TEST_F(DispatchRecordStoreTest, DeferredHloReadsHloOnce) {
  const std::vector<uint8_t> hlo = {'h', 'l', 'o'};
  const std::string key = "deferred_once_v1_hlo";
  HloCacheStore().Put(HashHloCacheKey(key), hlo);
  int missing_calls = 0;
  at::neuron::DeferredHlo deferred("add.Tensor", key, ComputeXXH3Hash128(hlo),
                                   [&] { ++missing_calls; });

  EXPECT_EQ(deferred.Get(), hlo);
  // A later read uses the bytes in memory, so the deleted entry does not matter.
  HloCacheStore().Remove(HashHloCacheKey(key));
  EXPECT_EQ(deferred.Get(), hlo);
  EXPECT_EQ(missing_calls, 0);
}

TEST_F(DispatchRecordStoreTest, DeferredHloReportsMissingEntry) {
  int missing_calls = 0;
  at::neuron::DeferredHlo deferred("add.Tensor", "absent_v1_hlo", std::string(32, '0'),
                                   [&] { ++missing_calls; });

  EXPECT_THROW(deferred.Get(), at::neuron::DeferredHloError);
  EXPECT_EQ(missing_calls, 1);
}

TEST_F(DispatchRecordStoreTest, DeferredHloRejectsChangedBytes) {
  const std::string key = "changed_v1_hlo";
  HloCacheStore().Put(HashHloCacheKey(key), std::vector<uint8_t>{'n', 'e', 'w'});
  int missing_calls = 0;
  at::neuron::DeferredHlo deferred("add.Tensor", key,
                                   ComputeXXH3Hash128(std::vector<uint8_t>{'o', 'l', 'd'}),
                                   [&] { ++missing_calls; });

  EXPECT_THROW(deferred.Get(), at::neuron::DeferredHloError);
  EXPECT_EQ(missing_calls, 1);
}

}  // namespace
}  // namespace dispatch
}  // namespace torch_neuronx
