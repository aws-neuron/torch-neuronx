#include "PlatformUtils.h"

#include <c10/util/Exception.h>

#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "torch_neuronx/csrc/core/utils/Environment.h"

// Include Neuron Runtime headers
extern "C" {
#include <nrt/nrt.h>
}

namespace at::neuron {
namespace utils {

namespace {

// Platform configuration for Neuron compilation.
// Contains target architecture and logical core settings for each instance type.
struct PlatformConfig {
  std::string target;
  std::string logical_cores;
};

// Queries NRT for instance information. Throws on failure.
nrt_instance_info_t QueryInstanceInfo() {
  nrt_instance_info_t info{};
  NRT_STATUS status = nrt_get_instance_info(&info, sizeof(info));
  if (status != NRT_SUCCESS) {
    throw std::runtime_error("Failed to get Neuron instance information. Status: " +
                             std::to_string(status));
  }
  return info;
}

// Maps NRT instance family to a readable instance type name.
std::string FamilyToInstanceType(uint32_t family) {
  switch (family) {
    case NRT_INSTANCE_TRN1:
      return "trn1";
    case NRT_INSTANCE_TRN1N:
      return "trn1n";
    case NRT_INSTANCE_INF1:
      return "inf1";
    case NRT_INSTANCE_INF2:
      return "inf2";
    case NRT_INSTANCE_TRN2:
      return "trn2";
    case NRT_INSTANCE_TRN2N:
      return "trn2n";
    case NRT_INSTANCE_TRN2U:
      return "trn2u";
    case NRT_INSTANCE_TRN3:
      return "trn3";
    case NRT_INSTANCE_TRN3PDS98:
      return "trn3u";
    case NRT_INSTANCE_TRN3EN:
      return "trn3en";
    default:
      throw std::runtime_error(
          "Unknown Neuron instance family: " + std::to_string(family) +
          ". This version of torch-neuronx may need to be updated to support this device.");
  }
}

// Gets the platform configuration for the given instance type.
const PlatformConfig& GetPlatformConfigFor(const std::string& instance_type) {
  static const std::unordered_map<std::string, PlatformConfig> platform_configs = {
      {"inf1", {"inf1", "1"}},  {"trn1", {"trn1", "1"}}, {"trn1n", {"trn1", "1"}},
      {"inf2", {"trn1", "1"}},  {"trn2", {"trn2", "2"}}, {"trn2n", {"trn2", "2"}},
      {"trn2u", {"trn2", "2"}}, {"trn3", {"trn3", "2"}}, {"trn3u", {"trn3", "2"}},
      {"trn3en", {"trn3", "2"}}};

  auto it = platform_configs.find(instance_type);
  if (it == platform_configs.end()) {
    throw std::runtime_error(
        "Unknown instance type: " + instance_type +
        ". Supported types: inf1, trn1, trn1n, inf2, trn2, trn2n, trn2u, trn3, trn3u, trn3en");
  }
  return it->second;
}

}  // namespace

std::string GetInstanceType() { return FamilyToInstanceType(QueryInstanceInfo().family); }

std::string GetPlatformTarget() {
  auto env_target = GetEnv("NEURON_PLATFORM_TARGET_OVERRIDE");
  if (env_target && !env_target->empty()) {
    return *env_target;
  }
  const auto info = QueryInstanceInfo();
  std::string instance_type = FamilyToInstanceType(info.family);
  return GetPlatformConfigFor(instance_type).target;
}

std::string GetLogicalNeuronCores() {
  // Check environment variable override first
  if (auto env_lnc = GetEnv("NEURON_LOGICAL_NC_CONFIG")) {
    return *env_lnc;
  }
  return GetPlatformConfigFor(GetInstanceType()).logical_cores;
}

double GetVncHbmLimitScale() {
  int default_lnc = 0;
  int active_lnc = 0;
  try {
    default_lnc = std::stoi(GetPlatformConfigFor(GetInstanceType()).logical_cores);
  } catch (const std::exception& e) {
    // Unknown instance: warn, then keep 1.0. A silent 1.0 would over-report 2x
    // at a reduced LNC.
    TORCH_WARN_ONCE(
        "GetVncHbmLimitScale: unknown Neuron instance type. total_memory and free HBM are not "
        "scaled to the active LNC, so they may be too high at a reduced LNC. Add the instance "
        "type to PlatformUtils. Detail: ",
        e.what());
    return 1.0;
  }
  try {
    active_lnc = std::stoi(GetLogicalNeuronCores());
  } catch (const std::exception&) {
    return 1.0;
  }
  // Scale only when the active LNC is below the default; above-default is unsupported.
  if (default_lnc <= 0 || active_lnc <= 0 || active_lnc >= default_lnc) {
    return 1.0;
  }
  return static_cast<double>(active_lnc) / static_cast<double>(default_lnc);
}

std::string GetCompilerVersion() { return GetEnv("NEURONXCC_VERSION").value_or(""); }

bool IsHloContentKeyEnabled() { return GetEnv("TORCH_NEURONX_NEFF_KEY_FROM_HLO") != "0"; }

HloCacheMode GetHloCacheMode() {
  const auto v = GetEnv("TORCH_NEURONX_HLO_CACHE");
  if (!v) return HloCacheMode::kReadHint;
  const std::string& mode = *v;
  if (mode == "read_hint" || mode == "1") return HloCacheMode::kReadHint;
  if (mode == "read_hlo") return HloCacheMode::kReadHlo;
  return HloCacheMode::kOff;
}

}  // namespace utils
}  // namespace at::neuron
