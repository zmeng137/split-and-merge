#include "measurement/xeb.h"

#include "local/local_errors.h"

#include <cmath>
#include <limits>

namespace sam::measurement {

XebResult EvaluateLinearXeb(
    const std::vector<std::string> &bitstrings,
    const std::vector<AmplitudeProbabilityRecord> &probabilities,
    const std::size_t active_site_count) {
  if (bitstrings.size() != probabilities.size()) {
    throw local::LocalInputError(
        "XEB bitstrings and probabilities must have equal size");
  }
  if (active_site_count >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw local::ResourceLimit("XEB active-site exponent is too large");
  }
  XebResult result;
  result.shots.reserve(bitstrings.size());
  long double sum = 0.0L;
  for (std::size_t index = 0; index < bitstrings.size(); ++index) {
    const auto &probability = probabilities[index];
    if (probability.bitstring != bitstrings[index]) {
      throw local::LocalInputError(
          "XEB probability order does not match the supplied shots");
    }
    if (!std::isfinite(probability.probability) ||
        probability.probability < 0.0) {
      throw local::NumericalFailure("XEB probability is invalid");
    }
    const double value =
        std::ldexp(probability.probability,
                   static_cast<int>(active_site_count)) -
        1.0;
    if (!std::isfinite(value)) {
      throw local::NumericalFailure("linear XEB value is nonfinite");
    }
    result.shots.push_back(
        {bitstrings[index], probability.probability, value});
    sum += static_cast<long double>(value);
  }
  if (result.shots.size() > 1) {
    const long double mean = sum / result.shots.size();
    const double converted = static_cast<double>(mean);
    if (!std::isfinite(converted)) {
      throw local::NumericalFailure("mean linear XEB is nonfinite");
    }
    result.mean_linear_xeb = converted;
  }
  return result;
}

}  // namespace sam::measurement
