#ifndef SAM_APP_SAM_STAGE6_PRODUCT_OPTIONS_H_
#define SAM_APP_SAM_STAGE6_PRODUCT_OPTIONS_H_

#include <cstddef>
#include <optional>
#include <string>

namespace sam::app {

/// Normalized Stage 6 retention controls shared by file and job frontends.
struct SamStage6RetentionOptions final {
  std::string kind;
  std::optional<double> truncation_tolerance;
  std::optional<std::size_t> maximum_bond_dimension;
};

}  // namespace sam::app

#endif  // SAM_APP_SAM_STAGE6_PRODUCT_OPTIONS_H_
