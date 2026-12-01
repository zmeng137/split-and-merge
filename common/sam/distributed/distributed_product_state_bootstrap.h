#ifndef SAM_DISTRIBUTED_DISTRIBUTED_PRODUCT_STATE_BOOTSTRAP_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_PRODUCT_STATE_BOOTSTRAP_H_

#include "contracts/circuit_ir.h"
#include "distributed/distributed_block_mps.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sam::distributed {

/// One contiguous physical-basis slice assigned to a logical rank.
struct DistributedProductShardAssignment final {
  std::size_t shard_id;
  std::size_t block_id;
  std::size_t basis_begin;
  std::size_t basis_count;
  std::size_t owner_logical_rank;
};

/// Runtime ownership plan; it is deliberately absent from physical identity.
struct DistributedProductStateBootstrapPlan final {
  std::string process_group_id;
  std::vector<std::size_t> runtime_to_logical_rank;
  std::vector<DistributedProductShardAssignment> shards;
};

/// Computes the canonical partition fingerprint bound to ordered local LSBs.
std::uint64_t ComputeDistributedBootstrapPartitionFingerprint(
    const std::string &circuit_fingerprint,
    std::uint64_t partition_generation,
    const std::vector<DistributedPartitionBlockInput> &ordered_blocks) noexcept;

/// Move-only bootstrapped state plus rank-independent and runtime identities.
class DistributedProductStateBootstrapResult final {
 public:
  DistributedProductStateBootstrapResult(
      DistributedProductStateBootstrapResult &&) noexcept = default;
  DistributedProductStateBootstrapResult &operator=(
      DistributedProductStateBootstrapResult &&) noexcept = default;
  DistributedProductStateBootstrapResult(
      const DistributedProductStateBootstrapResult &) = delete;
  DistributedProductStateBootstrapResult &operator=(
      const DistributedProductStateBootstrapResult &) = delete;

  const DistributedBlockMps &state() const noexcept;
  DistributedBlockMps ReleaseState() && noexcept;
  std::uint64_t canonical_state_identity() const noexcept;
  std::uint64_t execution_plan_fingerprint() const noexcept;

 private:
  DistributedProductStateBootstrapResult(
      DistributedBlockMps state, std::uint64_t canonical_state_identity,
      std::uint64_t execution_plan_fingerprint) noexcept;
  friend DistributedProductStateBootstrapResult BuildDistributedProductState(
      const CircuitIR &, DistributedPartitionIdentityInput,
      const DistributedProductStateBootstrapPlan &, std::size_t,
      const std::shared_ptr<sam::local::MemoryLedger> &);

  DistributedBlockMps state_;
  std::uint64_t canonical_state_identity_;
  std::uint64_t execution_plan_fingerprint_;
};

/// Builds generation-zero `|initial_bitstring>` without invoking MPI.
DistributedProductStateBootstrapResult BuildDistributedProductState(
    const CircuitIR &circuit, DistributedPartitionIdentityInput partition,
    const DistributedProductStateBootstrapPlan &plan,
    std::size_t runtime_rank,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_PRODUCT_STATE_BOOTSTRAP_H_
