#ifndef SAM_DISTRIBUTED_PERSISTENT_TENSOR_MERGE_H_
#define SAM_DISTRIBUTED_PERSISTENT_TENSOR_MERGE_H_

#include "distributed/distributed_gemm_backend.h"
#include "distributed/persistent_matrix_redistribution.h"
#include "distributed/persistent_tensor_layout.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::distributed {

#if defined(SAM_PERSISTENT_TENSOR_MERGE_TEST_HOOKS)
namespace test_support {
void BeforePersistentTensorMergeEntry();
}
#endif

/// Fully authenticated split-fragment merge request. The target seed layout
/// represents the output placement at generation `successor_generation - 1`;
/// inverse redistribution publishes its exact successor without gathering.
struct PersistentTensorMergeRequest {
  std::shared_ptr<const MatrixViewPlanV1> left_matrix_view;
  std::shared_ptr<const MatrixViewPlanV1> right_matrix_view;
  std::shared_ptr<const PersistentTensorLayoutV1> target_seed_layout;
  std::shared_ptr<const MatrixViewPlanV1> target_matrix_view;
  std::shared_ptr<const std::vector<double>> middle_lambda;
  PersistentRedistributionOperationInput left_operation;
  PersistentRedistributionOperationInput right_operation;
  PersistentRedistributionOperationInput target_operation;
  PersistentRedistributionLimits redistribution_limits;
  std::size_t gemm_per_rank_budget_bytes;
  std::uint64_t successor_generation;
  std::size_t control_base_phase_ordinal;
};

/// Consumes authenticated matrices in the requested left/right conventions.
/// Applies the middle Lambda once and returns the merged Gamma matrix with
/// successor-generation semantic identity. No inverse redistribution occurs.
/// Callers must not reuse either operand after the call, including on failure.
PersistentDistributedMatrix ExecutePersistentMatrixMerge(
    PersistentDistributedMatrix &&left,
    PersistentDistributedMatrix &&right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

/// Computes C[(a,p),(q,c)] = sum_b A[(a,p),b] Lambda[b] B[b,(q,c)]
/// with persistent rank-local operands and output throughout.
PersistentDistributedTensor ExecutePersistentTensorMerge(
    const PersistentDistributedTensorView &left,
    const PersistentDistributedTensorView &right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

PersistentDistributedTensor ExecutePersistentTensorMerge(
    const PersistentDistributedTensor &left,
    const PersistentDistributedTensor &right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

/// Same merge with ownership transfer for temporary split fragments. Their
/// rank-local payload leases are released immediately after redistribution;
/// callers must not use either input after the call, including on failure.
PersistentDistributedTensor ExecutePersistentTensorMergeConsuming(
    PersistentDistributedTensor &&left,
    PersistentDistributedTensor &&right,
    const PersistentTensorMergeRequest &request,
    const DistributedGemmBackend &gemm_backend,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_TENSOR_MERGE_H_
