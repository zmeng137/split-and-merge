#include "platform/generic_mpi_hardware_identity.h"

#include "platform/generic_mpi_identity_hash.h"

#if defined(__linux__)
#include <sys/utsname.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace sam::platform {
namespace {

std::string_view Trim(std::string_view value) noexcept {
  while (!value.empty() && std::isspace(
                               static_cast<unsigned char>(value.front()))) {
    value.remove_prefix(1);
  }
  while (!value.empty() && std::isspace(
                               static_cast<unsigned char>(value.back()))) {
    value.remove_suffix(1);
  }
  return value;
}

std::string Lower(const std::string_view value) {
  std::string result(value);
  std::transform(result.begin(), result.end(), result.begin(),
                 [](const unsigned char item) {
                   return static_cast<char>(std::tolower(item));
                 });
  return result;
}

std::string CanonicalFeatureList(const std::string_view value) {
  std::istringstream input{std::string(value)};
  std::vector<std::string> features;
  for (std::string item; input >> item;) features.push_back(std::move(item));
  std::sort(features.begin(), features.end());
  features.erase(std::unique(features.begin(), features.end()),
                 features.end());
  std::string result;
  for (const auto &feature : features) {
    if (!result.empty()) result.push_back(' ');
    result += feature;
  }
  return result;
}

std::map<std::string, std::string> StableCpuFacts(
    const std::string_view cpuinfo) {
  constexpr std::array<std::string_view, 14> kKeys{
      "vendor_id",       "cpu family",       "model",
      "model name",      "stepping",         "microcode",
      "flags",           "features",         "cpu implementer",
      "cpu architecture", "cpu variant",      "cpu part",
      "cpu revision",    "isa"};
  std::map<std::string, std::string> result;
  std::istringstream lines{std::string(cpuinfo)};
  for (std::string line; std::getline(lines, line);) {
    const auto separator = line.find(':');
    if (separator == std::string::npos) continue;
    const std::string key = Lower(Trim(std::string_view(line).substr(
        0, separator)));
    if (std::find(kKeys.begin(), kKeys.end(), key) == kKeys.end() ||
        result.find(key) != result.end()) {
      continue;
    }
    std::string value(Trim(std::string_view(line).substr(separator + 1)));
    if (key == "flags" || key == "features") {
      value = CanonicalFeatureList(value);
    }
    if (!value.empty()) result.emplace(key, std::move(value));
  }
  return result;
}

}  // namespace

std::string ComputeGenericMpiHardwareIdentity(
    const std::string_view machine, const std::string_view cpuinfo) {
  const std::string canonical_machine = Lower(Trim(machine));
  const auto facts = StableCpuFacts(cpuinfo);
  if (canonical_machine.empty() || facts.empty()) return "unknown";
  std::uint64_t hash = internal::kFnvOffset;
  internal::HashString("sam.generic-mpi.hardware.v2", &hash);
  internal::HashString(canonical_machine, &hash);
  for (const auto &[key, value] : facts) {
    internal::HashString(key, &hash);
    internal::HashString(value, &hash);
  }
  std::ostringstream identity;
  identity << "linux-cpu-fnv-" << std::hex << std::setw(16)
           << std::setfill('0') << hash;
  return identity.str();
}

std::string DiscoverGenericMpiHardwareIdentity() {
#if defined(__linux__)
  struct utsname system_name {};
  if (::uname(&system_name) != 0) return "unknown";
  std::ifstream input("/proc/cpuinfo");
  if (!input) return "unknown";
  std::ostringstream cpuinfo;
  cpuinfo << input.rdbuf();
  if (!input.good() && !input.eof()) return "unknown";
  return ComputeGenericMpiHardwareIdentity(system_name.machine,
                                           cpuinfo.str());
#else
  return "unknown";
#endif
}

}  // namespace sam::platform
