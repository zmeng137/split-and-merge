#ifndef SAM_DISTRIBUTED_BACK_TRANSFORM_OUTPUT_LAYOUT_H_
#define SAM_DISTRIBUTED_BACK_TRANSFORM_OUTPUT_LAYOUT_H_

#include "distributed/execution_layout.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sam::distributed {

struct BackTransformOutputLayout {
  std::size_t left_bond = 0;
  std::size_t active_extent = 0;
  std::size_t right_bond = 0;

  bool enabled() const noexcept { return active_extent != 0; }
};

namespace detail {

inline void BackTransformOutputRequire(bool condition, const char* message) {
  if (!condition) throw local::LocalInputError(message);
}

inline void BackTransformOutputHashWord(std::uint64_t* hash,
                                        std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(255);
    *hash *= UINT64_C(1099511628211);
  }
}

}  // namespace detail

/// Validates the complete provider-output geometry. Only the spectator matrix
/// axis may be distributed; its process coordinate starts at zero and cycles
/// through rank_order by global spectator-tile ordinal.
inline void ValidateBackTransformOutputLayout(
    const BackTransformOutputLayout& layout, FactorizationSide side,
    std::array<std::size_t, 2> output_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t>& rank_order, std::size_t logical_rank) {
  using detail::BackTransformOutputRequire;
  BackTransformOutputRequire(layout.left_bond != 0 &&
                                 layout.active_extent != 0 &&
                                 layout.right_bond != 0,
                             "back-transform output tensor dimensions must be positive");
  const auto core = local::CheckedMultiply(
      {layout.left_bond, layout.active_extent, layout.right_bond});
  BackTransformOutputRequire(output_shape[0] != 0 && output_shape[1] != 0,
                             "back-transform output matrix dimensions must be positive");
  (void)local::CheckedMultiply({output_shape[0], output_shape[1]});
  BackTransformOutputRequire(tile_shape[0] != 0 && tile_shape[1] != 0,
                             "back-transform output tile dimensions must be positive");
  BackTransformOutputRequire(!rank_order.empty(),
                             "back-transform output owner cycle is empty");

  const bool left = side == FactorizationSide::kLeftBoundaryQr;
  const bool right = side == FactorizationSide::kRightBoundaryLq;
  BackTransformOutputRequire(left || right,
                             "back-transform output side is not QR or LQ");
  BackTransformOutputRequire(
      left ? output_shape[1] == core : output_shape[0] == core,
      "back-transform output core dimension differs from tensor geometry");
  BackTransformOutputRequire(
      left ? process_grid == std::array<std::size_t, 2>{rank_order.size(), 1}
           : process_grid == std::array<std::size_t, 2>{1, rank_order.size()},
      "back-transform output grid must distribute only the spectator axis");

  bool local_rank_found = false;
  for (std::size_t i = 0; i < rank_order.size(); ++i) {
    local_rank_found = local_rank_found || rank_order[i] == logical_rank;
    for (std::size_t j = 0; j < i; ++j) {
      BackTransformOutputRequire(
          rank_order[j] != rank_order[i],
          "back-transform output owner cycle contains duplicate ranks");
    }
  }
  BackTransformOutputRequire(local_rank_found,
                             "back-transform output logical rank is not an owner");
}

class BackTransformOutputPlan final {
 public:
  static BackTransformOutputPlan Create(
      const BackTransformOutputLayout& layout, FactorizationSide side,
      std::array<std::size_t, 2> output_shape,
      std::array<std::size_t, 2> process_grid,
      std::array<std::size_t, 2> tile_shape,
      const std::vector<std::size_t>& rank_order, std::size_t logical_rank) {
    ValidateBackTransformOutputLayout(layout, side, output_shape, process_grid,
                                      tile_shape, rank_order, logical_rank);

    BackTransformOutputPlan plan;
    plan.layout_ = layout;
    plan.left_ = side == FactorizationSide::kLeftBoundaryQr;
    plan.core_extent_ = local::CheckedMultiply(
        {layout.left_bond, layout.active_extent, layout.right_bond});
    plan.spectator_extent_ = output_shape[plan.left_ ? 0 : 1];
    plan.spectator_tile_ = tile_shape[plan.left_ ? 0 : 1];
    plan.owner_count_ = rank_order.size();
    while (rank_order[plan.owner_slot_] != logical_rank) ++plan.owner_slot_;

    const std::size_t global_piece_count =
        1 + (plan.spectator_extent_ - 1) / plan.spectator_tile_;
    if (plan.owner_slot_ < global_piece_count) {
      plan.piece_count_ =
          1 + (global_piece_count - 1 - plan.owner_slot_) /
                  plan.owner_count_;
      plan.local_spectator_extent_ =
          local::CheckedMultiply({plan.piece_count_, plan.spectator_tile_});
      const std::size_t last_ordinal =
          local::CheckedAdd({plan.owner_slot_,
                             local::CheckedMultiply(
                                 {plan.piece_count_ - 1, plan.owner_count_})});
      if (last_ordinal == global_piece_count - 1) {
        const std::size_t last_begin =
            local::CheckedMultiply({last_ordinal, plan.spectator_tile_});
        const std::size_t last_extent = plan.spectator_extent_ - last_begin;
        plan.local_spectator_extent_ -= plan.spectator_tile_ - last_extent;
      }
    }
    plan.element_count_ = local::CheckedMultiply(
        {plan.local_spectator_extent_, plan.core_extent_});

    std::uint64_t hash = UINT64_C(1469598103934665603);
    detail::BackTransformOutputHashWord(&hash, UINT64_C(0x42544f55544c5931));
    detail::BackTransformOutputHashWord(
        &hash, static_cast<std::uint64_t>(side));
    detail::BackTransformOutputHashWord(&hash, layout.left_bond);
    detail::BackTransformOutputHashWord(&hash, layout.active_extent);
    detail::BackTransformOutputHashWord(&hash, layout.right_bond);
    for (const auto extent : output_shape)
      detail::BackTransformOutputHashWord(&hash, extent);
    for (const auto extent : process_grid)
      detail::BackTransformOutputHashWord(&hash, extent);
    for (const auto extent : tile_shape)
      detail::BackTransformOutputHashWord(&hash, extent);
    detail::BackTransformOutputHashWord(&hash, rank_order.size());
    for (const auto rank : rank_order)
      detail::BackTransformOutputHashWord(&hash, rank);
    plan.fingerprint_ = hash == 0 ? 1 : hash;
    return plan;
  }

  std::size_t piece_count() const noexcept { return piece_count_; }

  std::size_t piece_elements(std::size_t piece) const {
    return local::CheckedMultiply({PieceExtent(piece), core_extent_});
  }

  std::size_t piece_ordinal(std::size_t piece) const {
    detail::BackTransformOutputRequire(
        piece < piece_count_, "back-transform output piece is out of range");
    return local::CheckedAdd(
        {owner_slot_, local::CheckedMultiply({piece, owner_count_})});
  }

  std::size_t element_count() const noexcept { return element_count_; }

  /// Maps [left bond, spectator within piece, active, right bond] to the
  /// compact row-major rank-local matrix returned to the child packer.
  std::size_t CompactOffset(std::size_t piece,
                            std::size_t piece_element) const {
    const auto coordinate = DecodePieceElement(piece, piece_element);
    if (left_) {
      return local::CheckedAdd(
          {local::CheckedMultiply({coordinate.local_spectator, core_extent_}),
           coordinate.core});
    }
    return local::CheckedAdd(
        {local::CheckedMultiply(
             {coordinate.core, local_spectator_extent_}),
         coordinate.local_spectator});
  }

  /// Maps the same physical element to native local ScaLAPACK column-major
  /// storage. The left leading dimension remains one on an empty rank, though
  /// no element can be requested there.
  std::size_t NativeOffset(std::size_t piece,
                           std::size_t piece_element) const {
    const auto coordinate = DecodePieceElement(piece, piece_element);
    if (left_) {
      return local::CheckedAdd(
          {coordinate.local_spectator,
           local::CheckedMultiply(
               {coordinate.core,
                std::max<std::size_t>(1, local_spectator_extent_)})});
    }
    return local::CheckedAdd(
        {coordinate.core,
         local::CheckedMultiply(
             {coordinate.local_spectator, core_extent_})});
  }

  std::uint64_t fingerprint() const noexcept { return fingerprint_; }
  std::size_t metadata_capacity_bytes() const noexcept { return sizeof(*this); }

 private:
  struct DecodedCoordinate {
    std::size_t local_spectator;
    std::size_t core;
  };

  std::size_t PieceExtent(std::size_t piece) const {
    const std::size_t ordinal = piece_ordinal(piece);
    const std::size_t begin =
        local::CheckedMultiply({ordinal, spectator_tile_});
    return std::min(spectator_tile_, spectator_extent_ - begin);
  }

  DecodedCoordinate DecodePieceElement(std::size_t piece,
                                       std::size_t piece_element) const {
    const std::size_t extent = PieceExtent(piece);
    detail::BackTransformOutputRequire(
        piece_element < local::CheckedMultiply({extent, core_extent_}),
        "back-transform output piece element is out of range");

    const std::size_t right = piece_element % layout_.right_bond;
    std::size_t quotient = piece_element / layout_.right_bond;
    const std::size_t active = quotient % layout_.active_extent;
    quotient /= layout_.active_extent;
    const std::size_t spectator_within_piece = quotient % extent;
    const std::size_t left = quotient / extent;
    const std::size_t core = local::CheckedAdd(
        {local::CheckedMultiply(
             {local::CheckedAdd(
                  {local::CheckedMultiply({left, layout_.active_extent}),
                   active}),
              layout_.right_bond}),
         right});
    const std::size_t local_spectator = local::CheckedAdd(
        {local::CheckedMultiply({piece, spectator_tile_}),
         spectator_within_piece});
    return {local_spectator, core};
  }

  BackTransformOutputLayout layout_{};
  std::size_t spectator_extent_ = 0;
  std::size_t spectator_tile_ = 0;
  std::size_t core_extent_ = 0;
  std::size_t owner_count_ = 0;
  std::size_t owner_slot_ = 0;
  std::size_t piece_count_ = 0;
  std::size_t local_spectator_extent_ = 0;
  std::size_t element_count_ = 0;
  std::uint64_t fingerprint_ = 0;
  bool left_ = false;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_BACK_TRANSFORM_OUTPUT_LAYOUT_H_
