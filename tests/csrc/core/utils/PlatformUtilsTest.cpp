/* Copyright Amazon Web Services and its Affiliates. All Rights Reserved.
==============================================================================*/
#include <gtest/gtest.h>

#include <cstring>

#include "tests/csrc/mocks/MockNRT.h"
#include "torch_neuronx/csrc/core/utils/PlatformUtils.h"

namespace at::neuron::utils {
namespace {

using ::testing::_;
using ::testing::DoAll;
using ::testing::Return;
using ::testing::SetArgPointee;

// Helper to build a mock nrt_instance_info_t
nrt_instance_info_t MakeInstanceInfo(uint32_t family, const char* revision = "") {
  nrt_instance_info_t info{};
  info.family = family;
  std::strncpy(info.device_revision, revision, sizeof(info.device_revision) - 1);
  return info;
}

class PlatformUtilsTest : public ::testing::Test {
 protected:
  torch_neuronx::testing::MockNRTSession mock_session_;
  torch_neuronx::testing::MockNRT* mock_nrt_ = torch_neuronx::testing::MockNRT::GetInstance();
};

// --- GetInstanceType tests ---

TEST_F(PlatformUtilsTest, GetInstanceType_Trn3) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetInstanceType(), "trn3");
}

TEST_F(PlatformUtilsTest, GetInstanceType_Trn3PDS98) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3PDS98);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetInstanceType(), "trn3u");
}

TEST_F(PlatformUtilsTest, GetInstanceType_Trn3EN) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3EN);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetInstanceType(), "trn3en");
}

TEST_F(PlatformUtilsTest, GetInstanceType_NrtFailure) {
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _)).WillOnce(Return(NRT_FAILURE));
  EXPECT_THROW(GetInstanceType(), std::runtime_error);
}

// --- GetPlatformTarget tests ---

TEST_F(PlatformUtilsTest, GetPlatformTarget_Trn3_NoRevision) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetPlatformTarget(), "trn3");
}

TEST_F(PlatformUtilsTest, GetPlatformTarget_Trn3_B1Revision) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3, "b1");
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetPlatformTarget(), "trn3");
}

TEST_F(PlatformUtilsTest, GetPlatformTarget_Trn3EN) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3EN);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetPlatformTarget(), "trn3");
}

TEST_F(PlatformUtilsTest, GetPlatformTarget_Trn2_NoRevision) {
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_EQ(GetPlatformTarget(), "trn2");
}

// --- GetVncHbmLimitScale tests ---

// Mocks NRT and saves NEURON_LOGICAL_NC_CONFIG. Cardinality is load-bearing: the
// code reads the instance type once when the variable is set, twice when unset.
class GetVncHbmLimitScaleTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* existing = std::getenv("NEURON_LOGICAL_NC_CONFIG");
    saved_value_ = existing ? std::string(existing) : "";
    had_value_ = existing != nullptr;
  }

  void TearDown() override {
    if (had_value_) {
      ::setenv("NEURON_LOGICAL_NC_CONFIG", saved_value_.c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv("NEURON_LOGICAL_NC_CONFIG");
    }
  }

  torch_neuronx::testing::MockNRTSession mock_session_;
  torch_neuronx::testing::MockNRT* mock_nrt_ = torch_neuronx::testing::MockNRT::GetInstance();
  std::string saved_value_;
  bool had_value_ = false;
};

TEST_F(GetVncHbmLimitScaleTest, Trn2ActiveLncOneHalvesScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "1", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 0.5);
}

TEST_F(GetVncHbmLimitScaleTest, Trn2ActiveLncTwoKeepsFullScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "2", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, Trn2UnsetLncConfigKeepsFullScale) {
  ::unsetenv("NEURON_LOGICAL_NC_CONFIG");
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .Times(2)
      .WillRepeatedly(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, Trn1KeepsFullScale) {
  ::unsetenv("NEURON_LOGICAL_NC_CONFIG");
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN1);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .Times(2)
      .WillRepeatedly(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, ActiveLncAboveDefaultKeepsFullScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "4", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, ZeroLncConfigKeepsFullScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "0", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, NonNumericLncConfigKeepsFullScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "abc", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN2);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

TEST_F(GetVncHbmLimitScaleTest, Trn3ActiveLncOneHalvesScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "1", /*overwrite=*/1);
  auto info = MakeInstanceInfo(NRT_INSTANCE_TRN3);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 0.5);
}

// Locks the safe fallback: an unknown or new device keeps 1.0, not a silent under-report.
TEST_F(GetVncHbmLimitScaleTest, UnknownInstanceKeepsFullScale) {
  ::setenv("NEURON_LOGICAL_NC_CONFIG", "1", /*overwrite=*/1);
  auto info = MakeInstanceInfo(/*family=*/9999);
  EXPECT_CALL(*mock_nrt_, nrt_get_instance_info(_, _))
      .WillOnce(DoAll(SetArgPointee<0>(info), Return(NRT_SUCCESS)));
  EXPECT_DOUBLE_EQ(GetVncHbmLimitScale(), 1.0);
}

// --- GetCompilerVersion tests ---

class GetCompilerVersionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* existing = std::getenv("NEURONXCC_VERSION");
    saved_value_ = existing ? std::string(existing) : "";
    had_value_ = existing != nullptr;
  }

  void TearDown() override {
    if (had_value_) {
      ::setenv("NEURONXCC_VERSION", saved_value_.c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv("NEURONXCC_VERSION");
    }
  }

  std::string saved_value_;
  bool had_value_ = false;
};

TEST_F(GetCompilerVersionTest, ReturnsEnvVarWhenSet) {
  ::setenv("NEURONXCC_VERSION", "2.18.123", /*overwrite=*/1);
  EXPECT_EQ(GetCompilerVersion(), "2.18.123");
}

TEST_F(GetCompilerVersionTest, ReturnsEmptyWhenUnset) {
  ::unsetenv("NEURONXCC_VERSION");
  EXPECT_EQ(GetCompilerVersion(), "");
}

TEST_F(GetCompilerVersionTest, ReturnsEmptyWhenSetToEmptyString) {
  ::setenv("NEURONXCC_VERSION", "", /*overwrite=*/1);
  EXPECT_EQ(GetCompilerVersion(), "");
}

// --- IsHloContentKeyEnabled tests ---

class IsHloContentKeyEnabledTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* existing = std::getenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO");
    saved_value_ = existing ? std::string(existing) : "";
    had_value_ = existing != nullptr;
  }

  void TearDown() override {
    if (had_value_) {
      ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", saved_value_.c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO");
    }
  }

  std::string saved_value_;
  bool had_value_ = false;
};

TEST_F(IsHloContentKeyEnabledTest, TrueWhenUnset) {
  // Content addressing is the default. An unset variable must not fall back to the
  // legacy key, which breaks on any source or version change.
  ::unsetenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO");
  EXPECT_TRUE(IsHloContentKeyEnabled());
}

TEST_F(IsHloContentKeyEnabledTest, TrueWhenSetToOne) {
  ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "1", /*overwrite=*/1);
  EXPECT_TRUE(IsHloContentKeyEnabled());
}

TEST_F(IsHloContentKeyEnabledTest, FalseWhenSetToZero) {
  ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "0", /*overwrite=*/1);
  EXPECT_FALSE(IsHloContentKeyEnabled());
}

TEST_F(IsHloContentKeyEnabledTest, TrueForNonZeroStrings) {
  // Strict opt-out: only "0" disables. This keeps the safe key for a typo such as
  // "false", which would otherwise silently select the legacy key.
  ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "false", /*overwrite=*/1);
  EXPECT_TRUE(IsHloContentKeyEnabled());
  ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "no", /*overwrite=*/1);
  EXPECT_TRUE(IsHloContentKeyEnabled());
  ::setenv("TORCH_NEURONX_NEFF_KEY_FROM_HLO", "", /*overwrite=*/1);
  EXPECT_TRUE(IsHloContentKeyEnabled());
}

class GetHloCacheModeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const char* existing = std::getenv("TORCH_NEURONX_HLO_CACHE");
    had_value_ = existing != nullptr;
    if (had_value_) saved_value_ = existing;
  }

  void TearDown() override {
    if (had_value_) {
      ::setenv("TORCH_NEURONX_HLO_CACHE", saved_value_.c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv("TORCH_NEURONX_HLO_CACHE");
    }
  }

  std::string saved_value_;
  bool had_value_ = false;
};

TEST_F(GetHloCacheModeTest, ReadHintWhenUnset) {
  ::unsetenv("TORCH_NEURONX_HLO_CACHE");
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kReadHint);
}

TEST_F(GetHloCacheModeTest, ParsesEachMode) {
  ::setenv("TORCH_NEURONX_HLO_CACHE", "read_hint", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kReadHint);
  ::setenv("TORCH_NEURONX_HLO_CACHE", "read_hlo", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kReadHlo);
  ::setenv("TORCH_NEURONX_HLO_CACHE", "off", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kOff);
}

// "1" and "0" are the values of the old on/off flag.
TEST_F(GetHloCacheModeTest, AcceptsTheOldValues) {
  ::setenv("TORCH_NEURONX_HLO_CACHE", "1", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kReadHint);
  ::setenv("TORCH_NEURONX_HLO_CACHE", "0", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kOff);
}

// hlo_cache.py also turns the cache off for an unknown value, so the two languages agree.
TEST_F(GetHloCacheModeTest, OffForAnUnknownValue) {
  ::setenv("TORCH_NEURONX_HLO_CACHE", "true", /*overwrite=*/1);
  EXPECT_EQ(GetHloCacheMode(), HloCacheMode::kOff);
}

}  // namespace
}  // namespace at::neuron::utils
