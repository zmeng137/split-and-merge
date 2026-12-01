#include "measurement/measurement_contracts.h"

#include "local/local_errors.h"

#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <string_view>

namespace sam::measurement {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

struct ObservableName final {
  std::string_view name;
  ObservableKind kind;
};

constexpr std::array<ObservableName, 13> kObservableNames{{
    {"sx", ObservableKind::kSx},
    {"sy", ObservableKind::kSy},
    {"sz", ObservableKind::kSz},
    {"sxx", ObservableKind::kSxx},
    {"sxy", ObservableKind::kSxy},
    {"sxz", ObservableKind::kSxz},
    {"syx", ObservableKind::kSyx},
    {"syy", ObservableKind::kSyy},
    {"syz", ObservableKind::kSyz},
    {"szx", ObservableKind::kSzx},
    {"szy", ObservableKind::kSzy},
    {"szz", ObservableKind::kSzz},
    {"s_dot_s", ObservableKind::kSDotS},
}};

[[noreturn]] void Invalid(const char *message) {
  throw sam::local::LocalInputError(message);
}

ObservableKind ParseObservable(const std::string &name) {
  for (const auto &entry : kObservableNames) {
    if (entry.name == name) return entry.kind;
  }
  Invalid("Stage 7 observable name is unsupported");
}

void RequireAllowedKeys(const nlohmann::ordered_json &object,
                        const std::set<std::string> &allowed,
                        const char *message) {
  for (const auto &entry : object.items()) {
    if (allowed.count(entry.key()) == 0) Invalid(message);
  }
}

std::uint64_t ParseNonnegativeInteger(const nlohmann::ordered_json &value,
                                      const char *message) {
  if (value.is_number_unsigned()) return value.get<std::uint64_t>();
  if (value.is_number_integer()) {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value >= 0) return static_cast<std::uint64_t>(signed_value);
  }
  Invalid(message);
}

std::vector<std::string> ParseStrings(const nlohmann::ordered_json &document,
                                      const char *key) {
  if (!document.contains(key)) return {};
  const auto &array = document.at(key);
  if (!array.is_array()) Invalid("Stage 7 bitstring list must be an array");
  std::vector<std::string> result;
  result.reserve(array.size());
  for (const auto &value : array) {
    if (!value.is_string()) {
      Invalid("Stage 7 bitstring list contains a non-string value");
    }
    result.push_back(value.get<std::string>());
  }
  return result;
}

void HashByte(std::uint64_t *hash, const std::uint8_t value) noexcept {
  *hash = (*hash ^ value) * kFnvPrime;
}

void HashU64(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<std::uint8_t>((value >> shift) & 0xffU));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashU64(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

}  // namespace

MeasurementRequest ParseMeasurementRequest(
    const nlohmann::ordered_json &document) {
  if (!document.is_object() ||
      document.value("schema", std::string{}) != kMeasurementRequestSchema) {
    Invalid("Stage 7 request schema is invalid");
  }
  RequireAllowedKeys(document,
                     {"schema", "observables", "probability_bitstrings",
                      "xeb_samples", "sampling", "observable_site_ids"},
                     "Stage 7 request contains an unknown field");

  MeasurementRequest result;
  if (document.contains("observable_site_ids")) {
    const auto &sites = document.at("observable_site_ids");
    if (!sites.is_array() || sites.empty()) Invalid("observable_site_ids must be a nonempty array");
    result.observable_site_ids.emplace();
    std::set<std::size_t> unique;
    for (const auto &value : sites) {
      const auto site = ParseNonnegativeInteger(value, "observable site must be a nonnegative integer");
      if (site > std::numeric_limits<std::size_t>::max() ||
          !unique.insert(static_cast<std::size_t>(site)).second)
        Invalid("observable site is duplicated or not representable");
      result.observable_site_ids->push_back(static_cast<std::size_t>(site));
    }
  }
  if (document.contains("observables")) {
    const auto &observables = document.at("observables");
    if (!observables.is_array()) {
      Invalid("Stage 7 observables must be an array");
    }
    std::set<std::pair<ObservableKind, bool>> unique;
    for (const auto &value : observables) {
      bool connected = false;
      std::string name;
      if (value.is_string()) {
        name = value.get<std::string>();
      } else if (value.is_object()) {
        RequireAllowedKeys(value, {"kind", "connected"},
                           "Stage 7 observable contains an unknown field");
        if (!value.contains("kind") || !value.at("kind").is_string())
          Invalid("Stage 7 observable kind must be a string");
        name = value.at("kind").get<std::string>();
        if (value.contains("connected")) {
          if (!value.at("connected").is_boolean())
            Invalid("Stage 7 connected must be a boolean");
          connected = value.at("connected").get<bool>();
          if (name == "sx" || name == "sy" || name == "sz")
            Invalid("Stage 7 connected requires a correlator");
        }
      } else {
        Invalid("Stage 7 observable must be a string or object");
      }
      const auto kind = ParseObservable(name);
      if (!unique.insert({kind, connected}).second) {
        Invalid("Stage 7 observable is duplicated");
      }
      result.observables.push_back(kind);
      result.observable_connected.push_back(connected);
    }
  }
  result.probability_bitstrings =
      ParseStrings(document, "probability_bitstrings");
  result.xeb_samples = ParseStrings(document, "xeb_samples");

  if (document.contains("sampling")) {
    const auto &sampling = document.at("sampling");
    if (!sampling.is_object()) Invalid("Stage 7 sampling must be an object");
    RequireAllowedKeys(sampling, {"shots", "seed"},
                       "Stage 7 sampling contains an unknown field");
    if (!sampling.contains("shots")) {
      Invalid("Stage 7 sampling shots must be an unsigned integer");
    }
    const auto shots64 = ParseNonnegativeInteger(
        sampling.at("shots"),
        "Stage 7 sampling shots must be an unsigned integer");
    if (shots64 == 0 || shots64 > std::numeric_limits<std::size_t>::max()) {
      Invalid("Stage 7 sampling shots must be positive and representable");
    }
    std::optional<std::uint64_t> seed;
    if (sampling.contains("seed")) {
      seed = ParseNonnegativeInteger(
          sampling.at("seed"),
          "Stage 7 sampling seed must be an unsigned integer");
    }
    result.sampling = SamplingRequest{static_cast<std::size_t>(shots64), seed};
  }

  if (result.observables.empty() && result.probability_bitstrings.empty() &&
      result.xeb_samples.empty() && !result.sampling.has_value()) {
    Invalid("Stage 7 request selects no measurement");
  }
  return result;
}

std::uint64_t MeasurementRequestFingerprint(
    const MeasurementRequest &request) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, kMeasurementRequestSchema);
  HashU64(&hash, request.observables.size());
  for (const auto kind : request.observables) {
    HashString(&hash, ObservableKindName(kind));
  }
  HashU64(&hash, request.probability_bitstrings.size());
  for (const auto &value : request.probability_bitstrings) {
    HashString(&hash, value);
  }
  HashU64(&hash, request.xeb_samples.size());
  for (const auto &value : request.xeb_samples) HashString(&hash, value);
  HashByte(&hash, request.sampling.has_value() ? 1 : 0);
  if (request.sampling.has_value()) {
    HashU64(&hash, request.sampling->shots);
    HashByte(&hash, request.sampling->seed.has_value() ? 1 : 0);
    if (request.sampling->seed.has_value()) {
      HashU64(&hash, *request.sampling->seed);
    }
  }
  // Preserve the identity of existing requests which omit the optional subset.
  if (request.observable_site_ids.has_value()) {
    HashString(&hash, "observable_site_ids");
    HashU64(&hash, request.observable_site_ids->size());
    for (const auto site : *request.observable_site_ids) HashU64(&hash, site);
  }
  // Explicit false and omitted flags keep the historical identity unchanged.
  for (std::size_t i = 0; i < request.observable_connected.size(); ++i) {
    if (request.observable_connected[i]) {
      HashString(&hash, "connected");
      HashU64(&hash, i);
    }
  }
  return hash;
}

const char *MeasurementCompletionStatusName(
    const bool completed_with_warnings) noexcept {
  return completed_with_warnings ? "CompletedWithWarnings" : "Complete";
}

const char *ObservableKindName(const ObservableKind kind) noexcept {
  for (const auto &entry : kObservableNames) {
    if (entry.kind == kind) return entry.name.data();
  }
  return "invalid";
}

nlohmann::ordered_json ToJson(const ComplexValue &value) {
  if (!std::isfinite(value.real) || !std::isfinite(value.imag)) {
    throw sam::local::NumericalFailure(
        "Stage 7 complex result is nonfinite");
  }
  return {{"real", value.real}, {"imag", value.imag}};
}

}  // namespace sam::measurement
