#ifndef SAM_DISTRIBUTED_ACTIVE_BITS_FACTORIZATION_PLAN_H_
#define SAM_DISTRIBUTED_ACTIVE_BITS_FACTORIZATION_PLAN_H_
#include "distributed/matrix_view_plan.h"
#include "distributed/execution_layout.h"
namespace sam::distributed {
enum class ActiveBitsVirtualBondPlacement { kOrthogonalFactor, kCore };
struct ActiveBitsFactorizationInput final {
  std::uint64_t source_layout_fingerprint;
  std::uint64_t source_identity_fingerprint;
  std::uint64_t source_generation;
  std::size_t source_block_id;
  FactorizationSide side;
  /// Entry i is the source local position placed in active-register bit i.
  std::vector<std::size_t> ordered_active_positions;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::vector<std::size_t> rank_order;
  // kCore gives Q only spectator physical indices. Both old virtual bonds
  // remain in R/L, so changing cuts or left-Lambda weighting cannot place an
  // old contracted bond inside an otherwise spectator-only Q.
  ActiveBitsVirtualBondPlacement virtual_bond_placement =
      ActiveBitsVirtualBondPlacement::kOrthogonalFactor;
};
/// Exact metadata-only active/spectator factorization; changes no logical partition.
/// Unselected local positions retain their original low-bit-first logical order.
class ActiveBitsFactorizationPlan final {
 public:
  static ActiveBitsFactorizationPlan Create(
      const PersistentTensorLayoutV1& source, ActiveBitsFactorizationInput input);
  const MatrixViewPlanV1& matrix_view() const noexcept { return view_; }
  const FactorizationLayout& factorization_layout() const noexcept { return layout_; }
  const std::vector<std::size_t>& active_positions() const noexcept { return active_; }
  const std::vector<std::size_t>& spectator_positions() const noexcept { return spectators_; }
  std::size_t active_extent() const noexcept { return active_extent_; }
  std::size_t spectator_extent() const noexcept { return spectator_extent_; }
  std::uint64_t fingerprint() const noexcept { return fingerprint_; }
  /// Reject a stale or differently ordered view before using external storage.
  void ValidateMatrixView(const MatrixViewPlanV1& candidate) const;
 private:
  ActiveBitsFactorizationPlan(const MatrixViewPlanV1& view,
      const FactorizationLayout& layout, std::vector<std::size_t> active,
      std::vector<std::size_t> spectators, std::size_t active_extent,
      std::size_t spectator_extent, std::uint64_t fingerprint);
  MatrixViewPlanV1 view_;
  FactorizationLayout layout_;
  std::vector<std::size_t> active_, spectators_;
  std::size_t active_extent_, spectator_extent_;
  std::uint64_t fingerprint_;
};
}  // namespace sam::distributed
#endif
