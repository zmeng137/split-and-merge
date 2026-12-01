#ifndef SAM_DISTRIBUTED_PERSISTENT_MATRIX_REDISTRIBUTION_H_
#define SAM_DISTRIBUTED_PERSISTENT_MATRIX_REDISTRIBUTION_H_

#include "distributed/block_cyclic_matrix_layout.h"
#include "distributed/collective_transcript.h"
#include "distributed/persistent_tensor_layout.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

namespace sam::distributed {

struct PersistentRedistributionOperationInput {
  std::uint64_t process_group_fingerprint;
  std::uint64_t event_id;
  std::size_t base_phase_ordinal;
  std::size_t logical_rank;
};

struct PersistentRedistributionLimits {
  std::size_t process_group_size;
  std::size_t maximum_message_elements;
  std::size_t maximum_route_metadata_bytes;
  std::size_t maximum_round_count;
  std::shared_ptr<sam::local::MemoryLedger> metadata_ledger;
  /// Planner-selected bounded transcript window. Callers leave the default;
  /// planning overwrites it from live memory headroom.
  std::size_t maximum_inflight_frames = 1;
  /// Caller placement admission ceiling for plan metadata plus execution
  /// workspace. This local resource limit does not change routing identity.
  std::size_t maximum_workspace_bytes = std::numeric_limits<std::size_t>::max();
  /// Planner-selected peer-stream framing. Coordinates remain in the
  /// authenticated route cursor; wire offsets address that peer's stream.
  /// Callers leave the default; planning overwrites it.
  bool packed_peer_frames = false;
};

/// Exact stage-pool claims consumed by one redistribution execution. The
/// candidate claim becomes the returned payload; workspace is temporary.
struct PersistentRedistributionReservation {
  sam::local::MemoryReservation candidate;
  sam::local::MemoryReservation workspace;
};

/// Optional caller-owned evidence from one completed transcript attempt.
/// Execution writes it before returning or publishing a distributed failure;
/// the pointer is never retained.
struct PersistentRedistributionExecutionObservation {
  FixedTranscriptBatchStatistics batch;
};

enum class PersistentRedistributionDirection : std::uint8_t {
  kTensorToMatrix = 0,
  kMatrixToTensor = 1,
};

struct PersistentMatrixRoute {
  std::size_t source_rank;
  std::size_t destination_rank;
  std::size_t source_tile_ordinal;
  std::size_t source_offset;
  std::size_t destination_offset;
  std::size_t element_count;
};

struct PersistentMatrixPeerSummary {
  std::size_t outbound_route_count;
  std::size_t inbound_route_count;
  std::size_t outbound_frame_count;
  std::size_t inbound_frame_count;
  std::size_t outbound_element_count;
  std::size_t inbound_element_count;
  std::size_t outbound_byte_count;
  std::size_t inbound_byte_count;
};

enum class PersistentMatrixRouteCursorState : std::uint8_t {
  kRoute = 0,
  kEnd = 1,
  kInvariantFailure = 2,
};

namespace detail {
struct PersistentMatrixRedistributionStorage;
class PersistentDistributedMatrixExclusiveAccess;
class PersistentFactorizationMatrixAccess;
class PersistentMatrixInverseOwnershipAccess;
class PersistentTensorMergeMatrixAccess;
}

class PersistentDistributedMatrix;

class PersistentMatrixRouteCursor final {
 public:
  PersistentMatrixRouteCursor(const PersistentMatrixRouteCursor &) noexcept =
      default;
  PersistentMatrixRouteCursor &operator=(
      const PersistentMatrixRouteCursor &) noexcept = default;
  PersistentMatrixRouteCursor(PersistentMatrixRouteCursor &&) noexcept =
      default;
  PersistentMatrixRouteCursor &operator=(
      PersistentMatrixRouteCursor &&) noexcept = default;
  void Reset() noexcept;
  PersistentMatrixRouteCursorState Next(PersistentMatrixRoute *route) noexcept;
  std::size_t yielded_route_count() const noexcept;

 private:
  PersistentMatrixRouteCursor(
      std::shared_ptr<const detail::PersistentMatrixRedistributionStorage>
          storage,
      std::size_t source_rank, std::size_t destination_rank) noexcept;
  friend class PersistentMatrixRedistributionPlan;
  friend PersistentMatrixRouteCursor BuildPersistentMatrixRouteCursor(
      const class PersistentMatrixRedistributionPlan &, std::size_t,
      std::size_t);

  std::shared_ptr<const detail::PersistentMatrixRedistributionStorage> storage_;
  std::size_t source_rank_ = 0;
  std::size_t destination_rank_ = 0;
  std::size_t source_tile_count_ = 0;
  std::size_t next_tile_ordinal_ = 0;
  std::size_t next_tile_element_ = 0;
  std::size_t current_tile_yz_ = 0;
  std::size_t yielded_ = 0;
  PersistentTensorTileRange current_tile_{};
  PersistentMatrixRoute pending_route_{};
  bool current_tile_valid_ = false;
  bool pending_route_valid_ = false;
  bool finished_ = false;
  bool cursor_valid_ = true;
  bool invariant_failure_ = false;
};

class PersistentMatrixRedistributionPlan final {
 public:
  PersistentMatrixRedistributionPlan(
      const PersistentMatrixRedistributionPlan &) noexcept = default;
  PersistentMatrixRedistributionPlan &operator=(
      const PersistentMatrixRedistributionPlan &) noexcept = default;
  PersistentMatrixRedistributionPlan(
      PersistentMatrixRedistributionPlan &&other) noexcept;
  PersistentMatrixRedistributionPlan &operator=(
      PersistentMatrixRedistributionPlan &&other) noexcept;

  bool ready() const noexcept;
  const DistributedFailureRecord &local_preflight_status() const noexcept;
  const PersistentTensorLayoutV1 &source_layout() const;
  const MatrixViewPlanV1 &matrix_view() const;
  const BlockCyclicMatrixLayoutV1 &matrix_layout() const;
  const PersistentRedistributionOperationInput &operation() const noexcept;
  const PersistentRedistributionLimits &limits() const noexcept;
  const PersistentMatrixPeerSummary &peer_summary(
      PersistentRedistributionDirection direction,
      std::size_t peer_rank) const;
  std::size_t local_route_count(
      PersistentRedistributionDirection direction) const noexcept;
  std::size_t local_frame_count(
      PersistentRedistributionDirection direction) const noexcept;
  std::size_t local_element_count(
      PersistentRedistributionDirection direction) const noexcept;
  std::size_t local_byte_count(
      PersistentRedistributionDirection direction) const noexcept;
  std::size_t charged_metadata_bytes() const noexcept;
  std::size_t execution_workspace_bytes() const noexcept;
  /// Native transport element storage admitted when this immutable plan formed.
  std::size_t native_window_storage_bytes() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t common_fingerprint() const noexcept;
  std::uint64_t local_fingerprint() const noexcept;
  std::uint64_t provider_contract_fingerprint(
      PersistentRedistributionDirection direction) const noexcept;
  std::uint64_t schedule_fingerprint(
      PersistentRedistributionDirection direction) const noexcept;
  std::uint64_t base_phase_ordinal(
      PersistentRedistributionDirection direction) const noexcept;

 private:
  explicit PersistentMatrixRedistributionPlan(
      std::shared_ptr<const detail::PersistentMatrixRedistributionStorage>
          storage) noexcept;
  PersistentMatrixRedistributionPlan(
      PersistentRedistributionOperationInput operation,
      PersistentRedistributionLimits limits,
      DistributedFailureRecord status, std::size_t charged_metadata_bytes,
      std::size_t execution_workspace_bytes,
      std::uint64_t source_generation, std::uint64_t common_fingerprint,
      std::uint64_t local_fingerprint,
      std::uint64_t forward_provider_fingerprint,
      std::uint64_t inverse_provider_fingerprint,
      std::uint64_t forward_schedule_fingerprint,
      std::uint64_t inverse_schedule_fingerprint) noexcept;
  friend PersistentMatrixRedistributionPlan PlanPersistentTensorToMatrix(
      const PersistentTensorLayoutV1 &, const MatrixViewPlanV1 &,
      PersistentRedistributionOperationInput, PersistentRedistributionLimits,
      const CollectiveTransport *);
  friend PersistentMatrixRouteCursor BuildPersistentMatrixRouteCursor(
      const PersistentMatrixRedistributionPlan &, std::size_t, std::size_t);
  friend PersistentMatrixRedistributionPlan PlanPersistentMatrixRoutes(
      const PersistentTensorLayoutV1 &, const MatrixViewPlanV1 &,
      PersistentRedistributionOperationInput, PersistentRedistributionLimits,
      const CollectiveTransport *, const PersistentMatrixRedistributionPlan *);
  friend class PersistentDistributedMatrix;
  friend class detail::PersistentMatrixInverseOwnershipAccess;
  friend PersistentDistributedTensor ExecuteMatrixToPersistentTensor(
      const PersistentDistributedMatrix &,
      const PersistentMatrixRedistributionPlan &, std::uint64_t,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &,
      std::optional<PersistentRedistributionReservation>,
      PersistentRedistributionExecutionObservation *);
  std::shared_ptr<const detail::PersistentMatrixRedistributionStorage> storage_;
  PersistentRedistributionOperationInput inline_operation_{};
  PersistentRedistributionLimits inline_limits_{};
  std::optional<DistributedFailureRecord> inline_status_;
  std::size_t inline_charged_metadata_bytes_ = 0;
  std::size_t inline_execution_workspace_bytes_ = 0;
  std::uint64_t inline_source_generation_ = 0;
  std::uint64_t inline_common_fingerprint_ = 0;
  std::uint64_t inline_local_fingerprint_ = 0;
  std::uint64_t inline_forward_provider_fingerprint_ = 0;
  std::uint64_t inline_inverse_provider_fingerprint_ = 0;
  std::uint64_t inline_forward_schedule_fingerprint_ = 0;
  std::uint64_t inline_inverse_schedule_fingerprint_ = 0;
};

/// The optional transport is queried locally and never retained. Without a
/// certified estimate, planning uses the legacy standalone W=1 policy.
PersistentMatrixRedistributionPlan PlanPersistentTensorToMatrix(
    const PersistentTensorLayoutV1 &source,
    const MatrixViewPlanV1 &destination,
    PersistentRedistributionOperationInput operation,
    PersistentRedistributionLimits limits,
    const CollectiveTransport *transport = nullptr);

PersistentMatrixRouteCursor BuildPersistentMatrixRouteCursor(
    const PersistentMatrixRedistributionPlan &plan,
    std::size_t source_rank, std::size_t destination_rank);

std::size_t PersistentMatrixRouteFrameCount(
    const PersistentMatrixRoute &route,
    std::size_t maximum_message_elements);

PersistentMatrixRoute PersistentMatrixRouteFrameAt(
    const PersistentMatrixRoute &route,
    std::size_t maximum_message_elements,
    std::size_t frame_ordinal);

class PersistentDistributedMatrix final {
 public:
  PersistentDistributedMatrix(const PersistentDistributedMatrix &) = delete;
  PersistentDistributedMatrix &operator=(const PersistentDistributedMatrix &) =
      delete;
  PersistentDistributedMatrix(PersistentDistributedMatrix &&other) noexcept;
  PersistentDistributedMatrix &operator=(
      PersistentDistributedMatrix &&other) noexcept;

  const BlockCyclicMatrixLayoutV1 &layout() const noexcept;
  const MatrixViewPlanV1 &matrix_view() const noexcept;
  const PersistentMatrixRedistributionPlan &redistribution_plan() const
      noexcept;
  const PersistentTensorLayoutV1 &source_layout() const noexcept;
  const PersistentMpsTensorIdentity &source_identity() const noexcept;
  std::uint64_t source_generation() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t process_group_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  BlockCyclicMatrixLocalShapeV1 local_shape() const noexcept;
  PersistentMatrixStorageOrder local_storage_order() const noexcept;
  std::uint64_t common_plan_fingerprint() const noexcept;
  std::uint64_t local_plan_fingerprint() const noexcept;
  std::uint64_t local_payload_digest() const noexcept;
  const LeasedBuffer<sam::Complex> &local_payload() const noexcept;

 private:
  PersistentDistributedMatrix(PersistentMatrixRedistributionPlan plan,
                              LeasedBuffer<sam::Complex> payload,
                              std::uint64_t digest,
                              std::shared_ptr<sam::local::MemoryLedger>
                                  resident_ledger) noexcept;
  friend PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
      const PersistentDistributedTensor &,
      const PersistentMatrixRedistributionPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &,
      std::optional<PersistentRedistributionReservation>,
      PersistentRedistributionExecutionObservation *);
  friend PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
      const PersistentDistributedTensorView &,
      const PersistentMatrixRedistributionPlan &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &,
      std::optional<PersistentRedistributionReservation>,
      PersistentRedistributionExecutionObservation *);
  friend PersistentDistributedTensor ExecuteMatrixToPersistentTensor(
      const PersistentDistributedMatrix &,
      const PersistentMatrixRedistributionPlan &, std::uint64_t,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &,
      std::optional<PersistentRedistributionReservation>,
      PersistentRedistributionExecutionObservation *);
  friend class detail::PersistentDistributedMatrixExclusiveAccess;
  friend class detail::PersistentFactorizationMatrixAccess;
  friend class detail::PersistentMatrixInverseOwnershipAccess;
  friend class detail::PersistentTensorMergeMatrixAccess;
  friend PersistentDistributedMatrix
  BuildPersistentDistributedMatrixFromProviderResult(
      const PersistentMatrixRedistributionPlan &,
      const std::vector<sam::Complex> &,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend PersistentDistributedMatrix
  BuildPersistentDistributedMatrixFromProviderResult(
      const PersistentMatrixRedistributionPlan &,
      std::vector<sam::Complex> &&,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::local::MemoryReservation);
  friend PersistentDistributedMatrix
  BuildPersistentDistributedMatrixFromProviderResult(
      const PersistentMatrixRedistributionPlan &,
      LeasedBuffer<sam::Complex> &&,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend PersistentDistributedMatrix RebindPersistentDistributedMatrixPlan(
      PersistentDistributedMatrix &&,
      const PersistentMatrixRedistributionPlan &);

  friend PersistentDistributedMatrix ExecutePersistentMatrixToMatrix(
      const PersistentDistributedMatrix &source,
      const PersistentMatrixRedistributionPlan &target_plan,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      CollectiveTransport &transport);
  friend PersistentDistributedMatrix RebindPersistentDistributedMatrixOwners(
      PersistentDistributedMatrix &&source,
      const PersistentMatrixRedistributionPlan &target_plan,
      const std::vector<std::size_t> &source_world_ranks,
      const std::vector<std::size_t> &target_world_ranks);

  PersistentMatrixRedistributionPlan plan_;
  LeasedBuffer<sam::Complex> local_payload_;
  std::uint64_t local_payload_digest_;
  std::shared_ptr<sam::local::MemoryLedger> resident_ledger_;
};

PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
    const PersistentDistributedTensor &source,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation =
        std::nullopt,
    PersistentRedistributionExecutionObservation *observation = nullptr);

PersistentDistributedMatrix ExecutePersistentTensorToMatrix(
    const PersistentDistributedTensorView &source,
    const PersistentMatrixRedistributionPlan &plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation =
        std::nullopt,
    PersistentRedistributionExecutionObservation *observation = nullptr);

/// Redistributes the same immutable tensor directly between two matrix views.
/// Uses bounded peer frames with no intermediate tensor or gathered payload.
/// Output metadata is the canonical target tensor-to-matrix plan. Source data
/// is borrowed and preserved; both plans must describe the same transport domain.
PersistentDistributedMatrix ExecutePersistentMatrixToMatrix(
    const PersistentDistributedMatrix &source,
    const PersistentMatrixRedistributionPlan &target_plan,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

/// Moves a payload between communicator metadata only after proving that each
/// matrix owner names the same world rank and the coordinate convention agrees.
/// Empty maps mean logical ranks are already world ranks. No collective occurs;
/// the caller must agree local failures before subsequent communication.
PersistentDistributedMatrix RebindPersistentDistributedMatrixOwners(
    PersistentDistributedMatrix &&source,
    const PersistentMatrixRedistributionPlan &target_plan,
    const std::vector<std::size_t> &source_world_ranks,
    const std::vector<std::size_t> &target_world_ranks);

/// Adopts one validated rank-local provider matrix into the Task-4B inverse
/// path. The payload remains sharded and is never gathered.
PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    const std::vector<sam::Complex> &local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    std::vector<sam::Complex> &&local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    sam::local::MemoryReservation reservation);

PersistentDistributedMatrix BuildPersistentDistributedMatrixFromProviderResult(
    const PersistentMatrixRedistributionPlan &plan,
    LeasedBuffer<sam::Complex> &&local_payload,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Reuses an already distributed matrix payload under an equivalent
/// block-cyclic geometry for a different tensor inverse plan. No payload is
/// copied and no communication is performed.
PersistentDistributedMatrix RebindPersistentDistributedMatrixPlan(
    PersistentDistributedMatrix &&source,
    const PersistentMatrixRedistributionPlan &target_plan);

PersistentDistributedTensor ExecuteMatrixToPersistentTensor(
    const PersistentDistributedMatrix &local_matrix,
    const PersistentMatrixRedistributionPlan &inverse_plan,
    std::uint64_t successor_generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<PersistentRedistributionReservation> reservation =
        std::nullopt,
    PersistentRedistributionExecutionObservation *observation = nullptr);

/// Inverse redistribution for an exclusively owned transient matrix. When the
/// rank-local matrix and tensor element counts match, the matrix allocation is
/// reused as the tensor allocation; only remote outbound elements are staged.
/// The matrix is consumed on success and may also be consumed on failure.
PersistentDistributedTensor ExecuteMatrixToPersistentTensorConsuming(
    PersistentDistributedMatrix &&local_matrix,
    const PersistentMatrixRedistributionPlan &inverse_plan,
    std::uint64_t successor_generation,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_MATRIX_REDISTRIBUTION_H_
