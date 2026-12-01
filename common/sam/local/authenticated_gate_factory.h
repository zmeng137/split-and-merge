#ifndef SAM_LOCAL_AUTHENTICATED_GATE_FACTORY_H_
#define SAM_LOCAL_AUTHENTICATED_GATE_FACTORY_H_

#include "contracts/circuit_ir.h"
#include "local/dense_block_state.h"
#include "local/fixed_partition_layer_schedule.h"

#include <cstddef>

namespace sam::local {

/**
 * @brief Sole factory for immutable tasks authenticated from CircuitIR.
 *
 * This class performs no numerical gate execution and selects no compute
 * backend.
 */
class FixedPartitionTaskFactory {
 public:
  static FixedPartitionLayerSchedule BuildSchedule(
      const CircuitIR &ir, std::size_t layer_index,
      const DenseBlockMps &state);
  static CrossBlockGatePlan BuildCrossPlan(
      const FixedPartitionLayerSchedule &schedule);
};

}  // namespace sam::local

#endif  // SAM_LOCAL_AUTHENTICATED_GATE_FACTORY_H_
