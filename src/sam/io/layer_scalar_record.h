#ifndef SAM_DISTRIBUTED_LAYER_SCALAR_RECORD_H_
#define SAM_DISTRIBUTED_LAYER_SCALAR_RECORD_H_

#include <cstddef>
#include <cstdint>

namespace sam::distributed {
/** @brief Immutable, tensor-free diagnostics for one successfully completed layer.
 *
 * The producer fills this value from replicated end-state metadata and all new
 * truncation journal events, including regroup events. Discarded-weight sums
 * are diagnostics, not a physical infidelity or a final wavefunction error.
 */
struct LayerScalarRecord {
  std::size_t completed_layer_count = 0;
  std::size_t actual_max_chi = 0;
  std::size_t peak_retained_chi = 0;
  std::size_t truncation_count = 0;
  double discarded_weight_sum = 0.0;
  double discarded_weight_max = 0.0;
  double cumulative_discarded_weight_sum = 0.0;
  bool hit_rank_cap = false;
  bool tolerance_satisfied = true;
  /** @brief Compute time for this completed layer, excluding later output drain. */
  std::uint64_t layer_compute_nanoseconds = 0;
  /** @brief Wall time since this run started, including earlier I/O and gate waits. */
  std::uint64_t elapsed_nanoseconds = 0;
};
}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_LAYER_SCALAR_RECORD_H_
