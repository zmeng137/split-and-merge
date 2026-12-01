#ifndef SAM_MEASUREMENT_MEASUREMENT_CONTRACTS_H_
#define SAM_MEASUREMENT_MEASUREMENT_CONTRACTS_H_

#include "json.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::measurement {

inline constexpr char kMeasurementRequestSchema[] =
    "sam.measurement_request.v1";

enum class SpinComponent { kX, kY, kZ };

enum class ObservableKind {
  kSx,
  kSy,
  kSz,
  kSxx,
  kSxy,
  kSxz,
  kSyx,
  kSyy,
  kSyz,
  kSzx,
  kSzy,
  kSzz,
  kSDotS,
};

struct SamplingRequest final {
  std::size_t shots;
  std::optional<std::uint64_t> seed;
};

struct MeasurementRequest final {
  std::vector<ObservableKind> observables;
  std::vector<std::string> probability_bitstrings;
  std::vector<std::string> xeb_samples;
  std::optional<SamplingRequest> sampling;
  // Optional explicit subset for smoke runs; omission preserves all-site output.
  std::optional<std::vector<std::size_t>> observable_site_ids = std::nullopt;
  // Empty means all legacy/raw observables; otherwise one flag per kind.
  std::vector<bool> observable_connected = {};
};

struct ComplexValue final {
  double real;
  double imag;
};

/// Converts one parsed request document into the immutable Stage 7 contract.
MeasurementRequest ParseMeasurementRequest(
    const nlohmann::ordered_json &document);

/// Returns the rank-independent request identity, including input order.
std::uint64_t MeasurementRequestFingerprint(
    const MeasurementRequest &request) noexcept;

/// Returns the canonical successful Stage 7 status name.
const char *MeasurementCompletionStatusName(
    bool completed_with_warnings) noexcept;

const char *ObservableKindName(ObservableKind kind) noexcept;
nlohmann::ordered_json ToJson(const ComplexValue &value);

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_MEASUREMENT_CONTRACTS_H_
