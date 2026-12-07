#ifndef SAM_LOCAL_REGROUPING_TENSOR_OPS_H_
#define SAM_LOCAL_REGROUPING_TENSOR_OPS_H_

#include "mps/local/dense_block_state.h"

#include <cstddef>
#include <memory>

namespace sam::local {

/// Copies one detached regroup tensor with a new refinement block ID.
DenseBlockTensor CopyRegroupBlock(
    const DenseBlockTensor &source, std::size_t block_id,
    const std::shared_ptr<MemoryLedger> &ledger);

/// Copies one detached Schmidt spectrum for a regroup successor.
SchmidtBond CopyRegroupBond(
    const SchmidtBond &source,
    const std::shared_ptr<MemoryLedger> &ledger);

/// Multiplies the left virtual axis by its adjacent Schmidt spectrum before a
/// split SVD. Strict-rank truncation may explicitly retain zero channels.
/// With allow_zero, inverse restoration uses zero on the null space.
DenseBlockTensor AbsorbLeftSchmidtForRegroup(
    const DenseBlockTensor &source, const SchmidtBond &bond,
    const std::shared_ptr<MemoryLedger> &ledger, bool allow_zero = false);

/// Restores a stored Gamma after a split of Lambda*Gamma.
void RemoveLeftSchmidtForRegroup(DenseBlockTensor *left,
                                 const SchmidtBond &bond, bool allow_zero = false);

}  // namespace sam::local

#endif  // SAM_LOCAL_REGROUPING_TENSOR_OPS_H_
