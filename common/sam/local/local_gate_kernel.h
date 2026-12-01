#ifndef SAM_LOCAL_LOCAL_GATE_KERNEL_H_
#define SAM_LOCAL_LOCAL_GATE_KERNEL_H_

#include "contracts/sam_types.h"

#include <cstddef>

namespace sam::local {

class DenseBlockTensor;

struct KernelExecutionPolicy {
  std::size_t threads = 1;
};

/**
 * @brief Apply one input-major 2x2 factor in place.
 *
 * This is a low-level layer-executor primitive; @p local_site is a local bit
 * position, not a global physical-site identifier.  It provides no strong
 * exception guarantee: the block may already be partially modified.  If it
 * throws NumericalFailure, the caller must mark the owning DenseBlockMps
 * tainted and must neither continue its evolution nor publish it as a formal
 * result.
 */
void ApplyOneSiteGate(DenseBlockTensor *block, std::size_t local_site,
                      const Matrix2 &gate, KernelExecutionPolicy policy);

/**
 * @brief Apply one input-major ordered 4x4 factor in place.
 *
 * This is a low-level layer-executor primitive.  The @p local_i/@p local_j
 * order is semantically significant and is never normalized.  It provides no
 * strong exception guarantee: the block may already be partially modified.  If
 * it throws NumericalFailure, the caller must mark the owning DenseBlockMps
 * tainted and must neither continue its evolution nor publish it as a formal
 * result.
 */
void ApplyTwoSiteGate(DenseBlockTensor *block, std::size_t local_i,
                      std::size_t local_j, const Matrix4 &gate,
                      KernelExecutionPolicy policy);

}  // namespace sam::local

#endif  // SAM_LOCAL_LOCAL_GATE_KERNEL_H_
