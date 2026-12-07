#ifndef SAM_MEASUREMENT_XEB_H_
#define SAM_MEASUREMENT_XEB_H_

#include "measurement/amplitude_probability.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace sam::measurement {

struct XebShotRecord final {
  std::string bitstring;
  double probability;
  double linear_xeb;
};

struct XebResult final {
  std::vector<XebShotRecord> shots;
  std::optional<double> mean_linear_xeb;
};

XebResult EvaluateLinearXeb(
    const std::vector<std::string> &bitstrings,
    const std::vector<AmplitudeProbabilityRecord> &probabilities,
    std::size_t active_site_count);

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_XEB_H_
