#ifndef SAM_DISTRIBUTED_PERSISTENT_REGROUP_OPERATIONS_H_
#define SAM_DISTRIBUTED_PERSISTENT_REGROUP_OPERATIONS_H_

#include "distributed/collective_replicated_regroup.h"
#include "distributed/persistent_tensor_layout.h"
#include "distributed/persistent_matrix_redistribution.h"
#include "local/regrouping_plan.h"
#include "local/local_errors.h"
#include <utility>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace sam::distributed {

/// Optional execution geometry; absence preserves the existing SAM selection.
struct RegroupKernelLayout final {
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile;
};

/// A borrowed formal tensor or an owned unpublished candidate. Move-only.
struct PersistentRegroupFragment final {
  std::optional<PersistentDistributedTensor> owned;
  std::optional<PersistentDistributedTensorView> borrowed;
  std::optional<PersistentDistributedMatrix> matrix;

  PersistentRegroupFragment(PersistentRegroupFragment &&) noexcept = default;
  PersistentRegroupFragment &operator=(PersistentRegroupFragment &&) noexcept = default;
  PersistentRegroupFragment(const PersistentRegroupFragment &) = delete;
  PersistentRegroupFragment &operator=(const PersistentRegroupFragment &) = delete;

  static PersistentRegroupFragment Borrow(PersistentDistributedTensorView view) {
    return PersistentRegroupFragment(std::nullopt, std::move(view));
  }
  static PersistentRegroupFragment Own(PersistentDistributedTensor tensor) {
    return PersistentRegroupFragment(std::move(tensor), std::nullopt);
  }
  static PersistentRegroupFragment OwnMatrix(PersistentDistributedMatrix value) {
    return PersistentRegroupFragment(std::move(value));
  }
  /// Immutable metadata only; planning does not allocate a view or scan payload.
  const PersistentTensorLayoutV1& Layout() const {
    if(unsigned(owned.has_value())+unsigned(borrowed.has_value())+unsigned(matrix.has_value())!=1)
      throw sam::local::InternalFault("persistent regroup fragment ownership is invalid");
    if(matrix) return matrix->source_layout();
    return owned ? owned->layout() : borrowed->layout();
  }
  PersistentDistributedTensorView View() const {
    (void)Layout();
    if(matrix) throw sam::local::InternalFault("matrix fragment is not a canonical tensor view");
    if (owned.has_value()) {
      return BuildPersistentDistributedTensorView(*owned);
    }

    return *borrowed;
  }

 private:
  explicit PersistentRegroupFragment(PersistentDistributedMatrix value)
      : matrix(std::move(value)) {}
  PersistentRegroupFragment(std::optional<PersistentDistributedTensor> owned_value,
           std::optional<PersistentDistributedTensorView> borrowed_value)
      : owned(std::move(owned_value)), borrowed(std::move(borrowed_value)) {}
};


/// Owned results of the ordered cuts inside one source block.
struct PersistentRegroupSplitResult final {
  std::vector<PersistentDistributedTensor> fragments;
  std::vector<LeasedBuffer<double>> boundaries;
  std::vector<RegroupSvdEvidence> evidence;
};

/// Matrix-backed private refinement; no canonical tensor payload is duplicated.
struct PersistentRegroupMatrixSplitResult final {
  std::vector<PersistentRegroupFragment> fragments;
  std::vector<LeasedBuffer<double>> boundaries;
  std::vector<RegroupSvdEvidence> evidence;
};

PersistentRegroupMatrixSplitResult ExecutePersistentRegroupMatrixSplitChain(
    const PersistentDistributedTensorView&, const std::vector<std::size_t>&,
    const std::vector<double>*, std::size_t,
    const CollectiveReplicatedRegroupOptions&, const DistributedSvdBackend&,
    CollectiveTransport&, const std::shared_ptr<sam::local::MemoryLedger>&,
    sam::benchmark::PerformanceProfileRecorder* = nullptr,
    const std::optional<RegroupKernelLayout>& = std::nullopt);

PersistentRegroupFragment ExecutePersistentRegroupMatrixMerge(
    PersistentRegroupFragment, PersistentRegroupFragment,
    const std::vector<double>&, std::size_t,
    const CollectiveReplicatedRegroupOptions&, const DistributedGemmBackend&,
    CollectiveTransport&, const std::shared_ptr<sam::local::MemoryLedger>&,
    const std::optional<RegroupKernelLayout>& = std::nullopt);

/// Consume a transient operand or read a formal tensor. Compatible matrices
/// move their lease; other matrices route directly to the requested view.
PersistentDistributedMatrix MatricizePersistentRegroupFragment(
    PersistentRegroupFragment, const PersistentMatrixRedistributionPlan&,
    const std::shared_ptr<sam::local::MemoryLedger>&, CollectiveTransport&);

/// Runs the existing split mathematics without committing a formal MPS.
/// Source and optional preceding lambda remain borrowed until return.
PersistentRegroupSplitResult ExecutePersistentRegroupSplitChain(
    const PersistentDistributedTensorView& source,
    const std::vector<std::size_t>& segment_widths,
    const std::vector<double>* preceding_lambda,
    std::size_t first_evidence_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedSvdBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    sam::benchmark::PerformanceProfileRecorder* performance_profile = nullptr,
    const std::optional<RegroupKernelLayout>& kernel_layout = std::nullopt);

/// Reuses SAM's ordered Gamma-Lambda-Gamma fusion; owned candidates are consumed.
PersistentDistributedTensor ExecutePersistentRegroupMerge(
    PersistentRegroupFragment left, PersistentRegroupFragment right,
    const std::vector<double>& middle_lambda, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    const DistributedGemmBackend& backend, CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    const std::optional<RegroupKernelLayout>& kernel_layout = std::nullopt);

/// Uses the existing bounded redistribution; source remains borrowed.
PersistentDistributedTensor RelayoutPersistentRegroupTensor(
    const PersistentDistributedTensorView& source,
    const PersistentTensorLayoutV1& target_layout, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger);

/// Consumes unpublished storage; equivalent packing moves its resident lease.
/// Borrowed formal storage remains unchanged and is copied if ownership is needed.
PersistentDistributedTensor RelayoutPersistentRegroupFragment(
    PersistentRegroupFragment source,
    const PersistentTensorLayoutV1& target_layout, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger);

/// Selects a physical-axis final layout using the existing checked placement.
PersistentDistributedTensor PlacePersistentRegroupFragment(
    PersistentRegroupFragment source, std::size_t operation_index,
    const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& transport,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger);

/// Uncommitted results in logical target/refinement/evidence order.
struct PersistentRegroupTaskResults final {
  std::vector<PersistentDistributedTensor> targets;
  std::vector<LeasedBuffer<double>> boundaries;
  std::vector<RegroupSvdEvidence> evidence;
};

/** Optional orchestration seam. Mathematics and formal commit remain in SAM.
 * Implementations complete all communication before return and coordinate
 * failures across their groups/world. Sources remain immutable until commit.
 */
class PersistentRegroupTaskExecutor {
 public:
  virtual ~PersistentRegroupTaskExecutor() = default;
  virtual std::uint64_t fingerprint() const noexcept = 0;
  virtual const char* backend_identity() const noexcept = 0;
  virtual PersistentRegroupTaskResults Execute(
      const DistributedBlockMps& state,
      const MaterializedColumnPartition& target_partition,
      const sam::local::RegroupingPlan& plan,
      const CollectiveReplicatedRegroupOptions& options,
      CollectiveTransport& world,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger,
      sam::benchmark::PerformanceProfileRecorder* performance_profile) = 0;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_REGROUP_OPERATIONS_H_
