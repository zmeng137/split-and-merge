#ifndef SAM_DISTRIBUTED_MPS_OUTPUT_POLICY_H_
#define SAM_DISTRIBUTED_MPS_OUTPUT_POLICY_H_

#include <cstddef>
#include <cstdint>

namespace sam::distributed {

/// Controls publication of intermediate MPS checkpoints.
///
/// The final normalized MPS is a separate mandatory product for every policy.
enum class MpsOutputPolicy : std::uint8_t {
  kFull = 0,
  kFinal = 1,
  kInterval = 2,
  // Publish every layer, retiring its predecessor only after durable success.
  kLatest = 3,
};

/// Returns whether an intermediate layer checkpoint is published.
inline bool PublishesLayerCheckpoint(const MpsOutputPolicy policy,
                                     const std::size_t every_layers,
                                     const std::size_t completed_layers,
                                     const std::size_t total_layers) noexcept {
  switch (policy) {
    case MpsOutputPolicy::kFull:
    case MpsOutputPolicy::kLatest:
      return true;
    case MpsOutputPolicy::kFinal:
      return false;
    case MpsOutputPolicy::kInterval:
      return every_layers > 0 && completed_layers < total_layers &&
             completed_layers % every_layers == 0;
  }
  return false;
}

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_MPS_OUTPUT_POLICY_H_
