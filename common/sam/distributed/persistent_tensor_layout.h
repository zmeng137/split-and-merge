#ifndef SAM_DISTRIBUTED_PERSISTENT_TENSOR_LAYOUT_H_
#define SAM_DISTRIBUTED_PERSISTENT_TENSOR_LAYOUT_H_

#include "distributed/leased_buffer.h"
#include "distributed/persistent_mps_identity.h"
#include "distributed/tensor_shard.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sam::distributed {

namespace detail {
class PersistentTensorMergeOwnedTensorAccess;
}

enum class PersistentPlacementKind { kLocal, kDistributed };

/// Controls how many ranks a feasible distributed tensor should occupy.
enum class PersistentRankCountPolicy {
  kMaximizeParallelism,
  kMinimizeCommunication,
};

/// Restricts which tensor axes a distributed placement may partition.
enum class PersistentTensorPartitionPolicy {
  kAnyAxis,
  kPhysicalAxisOnly,
};

/// One disjoint source interval used to score same-owner retained bytes.
struct PersistentTensorPlacementSourceRange {
  std::size_t owner_rank;
  std::array<std::size_t, 3> begin;
  std::array<std::size_t, 3> extent;
};

struct PersistentTensorPlacementRequest {
  PersistentMpsTensorIdentity identity;
  TensorShape global_shape;
  std::string process_group_id;
  std::vector<std::size_t> rank_order;
  std::vector<std::size_t> per_rank_usable_bytes;
  std::vector<std::size_t> per_rank_non_tensor_stage_bytes;
  std::size_t complete_stage_peak_bytes;
  bool input_is_already_distributed;
  bool next_stage_local_feasible;
  /// Bytes already resident on each rank that are useful to this tensor.
  std::vector<std::size_t> per_rank_affinity_bytes{};
  /// Optional disjoint source ranges for candidate-slot-aware affinity.
  std::vector<PersistentTensorPlacementSourceRange> per_rank_source_ranges{};
  /// Optional independent hard headroom. Both vectors are supplied together.
  std::vector<std::size_t> per_rank_available_resident_bytes{};
  std::vector<std::size_t> per_rank_available_workspace_bytes{};
  /// Optional stage overhead indexed by active rank count; index zero is 0.
  std::vector<std::size_t> per_active_rank_resident_stage_bytes{};
  std::vector<std::size_t> per_active_rank_workspace_stage_bytes{};
  /// Workspace paid by every transport member, including inactive ranks.
  std::size_t all_rank_workspace_stage_bytes = 0;
  PersistentRankCountPolicy rank_count_policy =
      PersistentRankCountPolicy::kMaximizeParallelism;
  PersistentTensorPartitionPolicy partition_policy =
      PersistentTensorPartitionPolicy::kAnyAxis;
};

struct PersistentTensorTileCoordinate {
  std::array<std::size_t, 3> tile_index;
};

struct PersistentTensorTileRange {
  PersistentTensorTileCoordinate coordinate;
  std::array<std::size_t, 3> begin;
  std::array<std::size_t, 3> extent;
  std::size_t element_count;
  std::size_t owner_rank;
  std::size_t local_payload_offset;
};

/// Compact formula-only V1 layout; it owns no tile manifest.
class PersistentTensorLayoutV1 {
 public:
  PersistentTensorLayoutV1(const PersistentTensorLayoutV1 &) = default;
  PersistentTensorLayoutV1 &operator=(const PersistentTensorLayoutV1 &) =
      default;
  PersistentTensorLayoutV1(PersistentTensorLayoutV1 &&) = delete;
  PersistentTensorLayoutV1 &operator=(PersistentTensorLayoutV1 &&) = delete;

  const std::string &version() const noexcept;
  PersistentPlacementKind placement_kind() const noexcept;
  const PersistentMpsTensorIdentity &identity() const noexcept;
  const TensorShape &global_shape() const noexcept;
  const std::array<std::size_t, 3> &tile_shape() const noexcept;
  const std::array<std::size_t, 3> &tile_counts() const noexcept;
  const std::array<std::size_t, 3> &process_grid() const noexcept;
  const std::string &process_group_id() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  /// Returns rank_order().size() when the logical rank is not in this group.
  std::size_t process_slot_for_rank(std::size_t logical_rank) const;
  std::size_t total_tile_count() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  static PersistentTensorLayoutV1 Create(
      PersistentPlacementKind placement_kind,
      const PersistentMpsTensorIdentity &identity,
      const TensorShape &global_shape,
      std::array<std::size_t, 3> tile_shape,
      std::array<std::size_t, 3> process_grid,
      std::string process_group_id, std::vector<std::size_t> rank_order);
  PersistentTensorLayoutV1(
      PersistentPlacementKind placement_kind,
      const PersistentMpsTensorIdentity &identity,
      const TensorShape &global_shape,
      std::array<std::size_t, 3> tile_shape,
      std::array<std::size_t, 3> tile_counts,
      std::array<std::size_t, 3> process_grid,
      std::string process_group_id, std::vector<std::size_t> rank_order,
      std::size_t total_tile_count, std::uint64_t fingerprint);
  friend PersistentTensorLayoutV1 BuildPersistentTensorLayoutV1(
      const class PersistentTensorPlacementPlan &);
  friend PersistentTensorLayoutV1 BuildExplicitPersistentTensorLayoutForTest(
      PersistentMpsTensorIdentity, TensorShape,
      std::array<std::size_t, 3>, std::array<std::size_t, 3>, std::string,
      std::vector<std::size_t>);
  friend PersistentTensorLayoutV1 BuildCanonicalPersistentTensorLayoutV1(
      PersistentMpsTensorIdentity, TensorShape,
      std::array<std::size_t, 3>, std::array<std::size_t, 3>, std::string,
      std::vector<std::size_t>);
  friend PersistentTensorLayoutV1 BuildPersistentTensorLayoutSuccessorV1(
      const PersistentTensorLayoutV1 &, std::uint64_t);

  std::string version_;
  PersistentPlacementKind placement_kind_;
  PersistentMpsTensorIdentity identity_;
  TensorShape global_shape_;
  std::array<std::size_t, 3> tile_shape_;
  std::array<std::size_t, 3> tile_counts_;
  std::array<std::size_t, 3> process_grid_;
  std::string process_group_id_;
  std::vector<std::size_t> rank_order_;
  std::unordered_map<std::size_t, std::size_t> process_slot_by_rank_;
  std::size_t total_tile_count_;
  std::uint64_t fingerprint_;
};

/// Immutable result of automatic local-versus-distributed planning.
class PersistentTensorPlacementPlan {
 public:
  PersistentTensorPlacementPlan(const PersistentTensorPlacementPlan &) =
      default;
  PersistentTensorPlacementPlan &operator=(
      const PersistentTensorPlacementPlan &) = default;
  PersistentTensorPlacementPlan(PersistentTensorPlacementPlan &&) = delete;
  PersistentTensorPlacementPlan &operator=(PersistentTensorPlacementPlan &&) =
      delete;

  PersistentPlacementKind placement_kind() const noexcept;
  const PersistentMpsTensorIdentity &identity() const noexcept;
  const TensorShape &global_shape() const noexcept;
  const std::string &process_group_id() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  const std::array<std::size_t, 3> &tile_shape() const noexcept;
  const std::array<std::size_t, 3> &process_grid() const noexcept;
  std::size_t complete_stage_peak_bytes() const noexcept;
  std::size_t local_owner_rank() const;
  std::uint64_t fingerprint() const noexcept;

 private:
  PersistentTensorPlacementPlan(
      PersistentPlacementKind placement_kind,
      const PersistentMpsTensorIdentity &identity,
      const TensorShape &global_shape, std::string process_group_id,
      std::vector<std::size_t> rank_order,
      std::array<std::size_t, 3> tile_shape,
      std::array<std::size_t, 3> process_grid,
      std::size_t complete_stage_peak_bytes, std::size_t local_owner_rank,
      std::uint64_t fingerprint);
  friend PersistentTensorPlacementPlan PlanPersistentTensorPlacement(
      PersistentTensorPlacementRequest);

  PersistentPlacementKind placement_kind_;
  PersistentMpsTensorIdentity identity_;
  TensorShape global_shape_;
  std::string process_group_id_;
  std::vector<std::size_t> rank_order_;
  std::array<std::size_t, 3> tile_shape_;
  std::array<std::size_t, 3> process_grid_;
  std::size_t complete_stage_peak_bytes_;
  std::size_t local_owner_rank_;
  std::uint64_t fingerprint_;
};

PersistentTensorPlacementPlan PlanPersistentTensorPlacement(
    PersistentTensorPlacementRequest request);

PersistentTensorLayoutV1 BuildPersistentTensorLayoutV1(
    const PersistentTensorPlacementPlan &plan);

/// Builds one exact formula layout selected by an authenticated production
/// planner. Grid cardinality, rank order, shape, and tile coverage are checked.
PersistentTensorLayoutV1 BuildCanonicalPersistentTensorLayoutV1(
    PersistentMpsTensorIdentity identity, TensorShape global_shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::string process_group_id,
    std::vector<std::size_t> rank_order);

/// Test/backend qualification entry point with explicit grid and tile values.
PersistentTensorLayoutV1 BuildExplicitPersistentTensorLayoutForTest(
    PersistentMpsTensorIdentity identity, TensorShape global_shape,
    std::array<std::size_t, 3> tile_shape,
    std::array<std::size_t, 3> process_grid,
    std::string process_group_id,
    std::vector<std::size_t> rank_order);

PersistentTensorTileRange LocatePersistentTensorTile(
    const PersistentTensorLayoutV1 &layout,
    PersistentTensorTileCoordinate coordinate);

std::size_t PersistentLocalTensorTileCount(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank);

PersistentTensorTileRange PersistentLocalTensorTileAt(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    std::size_t local_tile_ordinal);

struct PersistentTensorElementLocationV1 {
  std::size_t owner_rank;
  std::size_t global_tile_ordinal;
  std::size_t local_tile_ordinal;
  std::size_t tile_element_offset;
  std::size_t local_payload_offset;
};

bool TryLocatePersistentTensorElementV1(
    const PersistentTensorLayoutV1 &layout,
    std::array<std::size_t, 3> coordinate,
    PersistentTensorElementLocationV1 *location) noexcept;

PersistentTensorElementLocationV1 LocatePersistentTensorElementV1(
    const PersistentTensorLayoutV1 &layout,
    std::array<std::size_t, 3> coordinate);

PersistentTensorLayoutV1 BuildPersistentTensorLayoutSuccessorV1(
    const PersistentTensorLayoutV1 &source,
    std::uint64_t successor_generation);

/// One rank's exact packed payload bound to the immutable formula layout.
class PersistentDistributedTensor {
 public:
  PersistentDistributedTensor(const PersistentDistributedTensor &) = delete;
  PersistentDistributedTensor &operator=(const PersistentDistributedTensor &) =
      delete;
  PersistentDistributedTensor(PersistentDistributedTensor &&other) noexcept;
  PersistentDistributedTensor &operator=(
      PersistentDistributedTensor &&other) noexcept;

  const PersistentTensorLayoutV1 &layout() const noexcept;
  std::size_t logical_rank() const noexcept;
  const LeasedBuffer<sam::Complex> &local_payload() const noexcept;
  LeasedBuffer<sam::Complex> &local_payload() noexcept;

 private:
  PersistentDistributedTensor(
      const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
      LeasedBuffer<sam::Complex> canonical_local_payload);
  friend PersistentDistributedTensor BuildPersistentDistributedTensor(
      const PersistentTensorLayoutV1 &, std::size_t,
      LeasedBuffer<sam::Complex>);
  friend class detail::PersistentTensorMergeOwnedTensorAccess;

  std::shared_ptr<const PersistentTensorLayoutV1> layout_;
  std::size_t logical_rank_;
  LeasedBuffer<sam::Complex> local_payload_;
};

/// Immutable read view. Borrowed payloads must outlive the view; an owned
/// bridge payload retains its memory lease across copies and owner rebinding.
class PersistentDistributedTensorView final {
 public:
  const PersistentTensorLayoutV1 &layout() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;

 private:
  PersistentDistributedTensorView(
      const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
      const std::vector<sam::Complex> &canonical_local_payload);
  friend PersistentDistributedTensorView BuildPersistentDistributedTensorView(
      const PersistentTensorLayoutV1 &, std::size_t,
      const std::vector<sam::Complex> &);
  friend PersistentDistributedTensorView BuildPersistentDistributedTensorView(
      const PersistentTensorLayoutV1 &, std::size_t, LeasedBuffer<sam::Complex>);
  friend PersistentDistributedTensorView RebindPersistentTensorReadView(
      const PersistentDistributedTensorView &, const PersistentTensorLayoutV1 &,
      std::size_t);

  std::shared_ptr<const PersistentTensorLayoutV1> layout_;
  std::size_t logical_rank_;
  const std::vector<sam::Complex> *local_payload_;
  std::shared_ptr<const LeasedBuffer<sam::Complex>> owned_payload_;
};

PersistentDistributedTensor BuildPersistentDistributedTensor(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    LeasedBuffer<sam::Complex> canonical_local_payload);

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    const std::vector<sam::Complex> &canonical_local_payload);

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentDistributedTensor &source);

PersistentDistributedTensorView BuildPersistentDistributedTensorView(
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank,
    LeasedBuffer<sam::Complex> canonical_local_payload);

// The caller authenticates any change in rank numbering and packing first.
PersistentDistributedTensorView RebindPersistentTensorReadView(
    const PersistentDistributedTensorView &source,
    const PersistentTensorLayoutV1 &layout, std::size_t logical_rank);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_TENSOR_LAYOUT_H_
