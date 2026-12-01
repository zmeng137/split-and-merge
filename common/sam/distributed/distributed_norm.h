#ifndef SAM_DISTRIBUTED_DISTRIBUTED_NORM_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_NORM_H_

#include "distributed/distributed_publication_types.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::distributed {

/// Runtime transfer tiling and scientific tolerance controls; not checkpoint
/// metadata. output_tile_elements is a deprecated compatibility field: it is
/// validated and fingerprinted but does not tile the matrixized contraction.
struct DistributedNormOptions {
  std::size_t output_tile_elements;
  std::size_t transfer_tile_elements;
  double imaginary_absolute_tolerance;
  double imaginary_relative_tolerance;
};

/// Canonical rank-three shape for one ordered block tensor.
struct CanonicalNormBlockShape {
  std::size_t block_id;
  std::size_t chi_left;
  std::size_t physical_dimension;
  std::size_t chi_right;
};

/// Communication/contraction strategy selected independently for each block.
enum class DistributedNormBlockExecutionKind : std::uint8_t {
  kOwnerGather = 0,
  kPhysicalSlicePartial = 1,
};

/// Immutable arithmetic graph plus a separate runtime-placement binding.
class DistributedNormPlan final {
 public:
  DistributedNormPlan(const DistributedNormPlan &) = default;
  DistributedNormPlan &operator=(const DistributedNormPlan &) = default;
  DistributedNormPlan(DistributedNormPlan &&) noexcept = default;
  DistributedNormPlan &operator=(DistributedNormPlan &&) noexcept = default;

  std::uint64_t arithmetic_fingerprint() const noexcept;
  std::uint64_t runtime_fingerprint() const noexcept;
  const std::vector<CanonicalNormBlockShape> &block_shapes() const noexcept;
  const std::vector<DistributedNormBlockExecutionKind> &
  block_execution_kinds() const noexcept;
  const DistributedNormOptions &options() const noexcept;

 private:
  DistributedNormPlan(std::uint64_t snapshot_fingerprint,
                      std::uint64_t generation,
                      std::uint64_t process_group_fingerprint,
                      std::size_t logical_rank, std::size_t logical_size,
                      std::uint64_t arithmetic_fingerprint,
                      std::uint64_t runtime_fingerprint,
                      std::vector<CanonicalNormBlockShape> block_shapes,
                      std::vector<DistributedNormBlockExecutionKind>
                          block_execution_kinds,
                      DistributedNormOptions options);
  friend DistributedNormPlan PlanDistributedNorm(
      const CommittedGenerationSnapshot &, const DistributedNormOptions &,
      CollectiveTransport &,
      sam::benchmark::PerformanceProfileRecorder *);
  friend DistributedNormPlan PlanMemoryBoundedDistributedNorm(
      const CommittedGenerationSnapshot &, const DistributedNormOptions &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);
  friend VerifiedDistributedNorm ComputeDistributedNorm(
      const CommittedGenerationSnapshot &, const DistributedNormPlan &,
      CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);

  std::uint64_t snapshot_fingerprint_;
  std::uint64_t generation_;
  std::uint64_t process_group_fingerprint_;
  std::size_t logical_rank_;
  std::size_t logical_size_;
  std::uint64_t arithmetic_fingerprint_;
  std::uint64_t runtime_fingerprint_;
  std::vector<CanonicalNormBlockShape> block_shapes_;
  std::vector<DistributedNormBlockExecutionKind> block_execution_kinds_;
  DistributedNormOptions options_;
};

/// Builds the fixed arithmetic graph and validates its runtime binding.
DistributedNormPlan PlanDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &options,
    CollectiveTransport &transport,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

/// Selects the largest transfer tile that fits every rank's live headroom.
DistributedNormPlan PlanMemoryBoundedDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormOptions &preferred_options,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

/// Executes the fixed graph and returns authority only for a finite positive norm.
VerifiedDistributedNorm ComputeDistributedNorm(
    const CommittedGenerationSnapshot &snapshot,
    const DistributedNormPlan &plan, CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

#if defined(SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS) && \
    SAM_STAGE3C_PUBLICATION_TYPES_TEST_HOOKS == 1
namespace detail {
/// Test-only rank-local planning allocation injector.
class DistributedNormTestPeer final {
 public:
  static void FailShapeAllocationAfter(
      std::size_t successful_calls) noexcept;
};
}  // namespace detail
#endif

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_NORM_H_
