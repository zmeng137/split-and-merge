#ifndef SAM_DISTRIBUTED_GATE_ORBIT_GEOMETRY_H_
#define SAM_DISTRIBUTED_GATE_ORBIT_GEOMETRY_H_

#include "distributed/tensor_shard.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <limits>

namespace sam::distributed {

/// Half-open compressed-coordinate interval. Empty intersections are canonical.
struct GateOrbitInterval {
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t size() const noexcept { return end - begin; }
};
using GateOrbitBox = std::array<GateOrbitInterval, 3>;

inline GateOrbitInterval IntersectGateOrbit(GateOrbitInterval a,
                                           GateOrbitInterval b) noexcept {
  const auto begin = std::max(a.begin, b.begin);
  return {begin, std::max(begin, std::min(a.end, b.end))};
}

inline GateOrbitBox IntersectGateOrbit(const GateOrbitBox &a,
                                       const GateOrbitBox &b) noexcept {
  return {IntersectGateOrbit(a[0], b[0]), IntersectGateOrbit(a[1], b[1]),
          IntersectGateOrbit(a[2], b[2])};
}

/// Exact counting geometry for one/two-bit gates on rank-three tensor shards.
/// Fixed-basis physical coordinates are monotone in their spectator ordinal.
/// No tensor values or per-element ownership tables are stored or inspected.
class GateOrbitGeometry final {
 public:
  GateOrbitGeometry(std::array<std::size_t, 3> shape, std::size_t first_bit,
                    std::size_t second_bit, std::size_t basis_count)
      : shape_(shape), bases_(basis_count) {
    constexpr auto digits = std::numeric_limits<std::size_t>::digits;
    if ((bases_ != 2 && bases_ != 4) || shape[0] == 0 || shape[2] == 0 ||
        shape[1] < bases_ || (shape[1] & (shape[1] - 1)) != 0 ||
        first_bit >= digits || (std::size_t{1} << first_bit) >= shape[1] ||
        (bases_ == 4 && (second_bit >= digits || first_bit == second_bit ||
                        (std::size_t{1} << second_bit) >= shape[1]))) {
      throw local::LocalInputError("invalid gate orbit geometry");
    }
    const auto first = std::size_t{1} << first_bit;
    const auto second = bases_ == 4 ? std::size_t{1} << second_bit : 0;
    masks_ = bases_ == 4 ? std::array<std::size_t, 4>{0, second, first, first | second}
                        : std::array<std::size_t, 4>{0, first, 0, 0};
    low_bit_ = bases_ == 2 ? first_bit : std::min(first_bit, second_bit);
    high_bit_ = bases_ == 2 ? first_bit : std::max(first_bit, second_bit);
    low_mask_ = (std::size_t{1} << low_bit_) - 1;
    high_mask_ = (std::size_t{1} << high_bit_) - 1;
    fixed_mask_ = first | second;
    spectator_extent_ = shape[1] / bases_;
    groups_ = local::CheckedMultiply({shape[0], spectator_extent_, shape[2]});
  }

  std::size_t group_count() const noexcept { return groups_; }
  std::size_t basis_count() const noexcept { return bases_; }

  /// Number of fixed-basis physical coordinates strictly below physical.
  std::size_t LowerBound(std::size_t physical, std::size_t basis) const {
    if (basis >= bases_ || physical > shape_[1])
      throw local::LocalInputError("gate orbit projection is out of bounds");
    if (physical == shape_[1]) return spectator_extent_;
    const auto compressed = Compress(physical);
    const auto mismatch = (physical ^ masks_[basis]) & fixed_mask_;
    if (mismatch == 0) return compressed;
    // The highest unequal fixed bit decides the entire lower free-bit suffix.
    // Count that suffix in one step instead of binary-searching expanded bits.
    const auto decisive = (mismatch & (std::size_t{1} << high_bit_)) ? high_bit_ : low_bit_;
    const auto free_below = decisive - (bases_ == 4 && decisive == high_bit_ ? 1 : 0);
    const auto prefix = compressed >> free_below;
    return (prefix + ((physical >> decisive) & 1U)) << free_below;
  }

  std::array<std::size_t, 3> Coordinate(std::size_t group, std::size_t basis) const {
    if (group >= groups_ || basis >= bases_)
      throw local::LocalInputError("gate coordinate exceeds tensor");
    const auto spectator = group / shape_[2] % spectator_extent_;
    const auto physical = Expand(spectator) | masks_[basis];
    return {group / shape_[2] / spectator_extent_, physical, group % shape_[2]};
  }

  /// Jump directly to the next box coordinate, without walking absent groups.
  std::size_t Next(const GateOrbitBox &box, std::size_t begin, std::size_t end) const {
    if (begin > end || end > groups_)
      throw local::LocalInputError("gate cursor bounds exceed tensor");
    if (begin == end || box[0].size() == 0 || box[1].size() == 0 || box[2].size() == 0)
      return end;
    auto l = begin / shape_[2] / spectator_extent_;
    auto s = begin / shape_[2] % spectator_extent_;
    auto r = begin % shape_[2];
    if (l < box[0].begin) { l = box[0].begin; s = box[1].begin; r = box[2].begin; }
    if (s < box[1].begin) { s = box[1].begin; r = box[2].begin; }
    if (r < box[2].begin) r = box[2].begin;
    if (r >= box[2].end) { ++s; r = box[2].begin; }
    if (s >= box[1].end) { ++l; s = box[1].begin; r = box[2].begin; }
    if (l >= box[0].end) return end;
    const auto next = (l * spectator_extent_ + s) * shape_[2] + r;
    return std::min(next, end);
  }

  /// Compressed boundary corresponding to a destination-local output prefix.
  std::size_t OutputBound(const TensorIndexRange &range, std::size_t offset,
                          std::size_t basis) const {
    if (offset > range.element_count())
      throw local::LocalInputError("gate cursor output offset exceeds shard");
    const auto l = range.begin()[0] + offset / range.extent()[2] / range.extent()[1];
    if (l == shape_[0]) return groups_;
    const auto p = range.begin()[1] + offset / range.extent()[2] % range.extent()[1];
    const auto r = range.begin()[2] + offset % range.extent()[2];
    const auto s = LowerBound(p, basis);
    const auto exact = LowerBound(p + 1, basis) != s;
    return std::min(groups_, (l * spectator_extent_ + s) * shape_[2] + (exact ? r : 0));
  }

  GateOrbitBox Project(const TensorIndexRange &range, std::size_t basis) const {
    if (range.begin().size() != 3 || range.extent().size() != 3)
      throw local::LocalInputError("gate orbit requires rank-three shard ranges");
    GateOrbitBox box;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const auto end = local::CheckedAdd({range.begin()[axis], range.extent()[axis]});
      if (end > shape_[axis]) throw local::LocalInputError("gate orbit shard exceeds shape");
      box[axis] = {range.begin()[axis], end};
    }
    box[1] = {LowerBound(box[1].begin, basis), LowerBound(box[1].end, basis)};
    return box;
  }

  std::size_t Count(const GateOrbitBox &box, std::size_t begin,
                    std::size_t count) const {
    if (begin > groups_ || count > groups_ - begin)
      throw local::LocalInputError("gate orbit panel exceeds tensor");
    return Prefix(box, begin + count) - Prefix(box, begin);
  }

  /// First intersecting group; caller must have established a nonzero count.
  std::size_t First(const GateOrbitBox &box, std::size_t begin,
                    std::size_t count) const {
    if (Count(box, begin, count) == 0)
      throw local::InternalFault("empty gate orbit has no first group");
    const auto base = Prefix(box, begin);
    std::size_t lo = begin, hi = begin + count - 1;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (Prefix(box, mid + 1) > base) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }

  /// Counts outputs in destination-local order, retaining multiplicity per basis.
  std::size_t CountOutputs(const GateOrbitBox &box, std::size_t basis,
                           const TensorIndexRange &destination,
                           std::size_t begin, std::size_t count) const {
    if (begin > destination.element_count() || count > destination.element_count() - begin)
      throw local::LocalInputError("gate output panel exceeds destination");
    return OutputPrefix(box, basis, destination, begin + count) -
           OutputPrefix(box, basis, destination, begin);
  }

 private:
  std::size_t Expand(std::size_t value) const noexcept {
    value = (value & low_mask_) | ((value & ~low_mask_) << 1);
    if (bases_ == 4) value = (value & high_mask_) | ((value & ~high_mask_) << 1);
    return value;
  }
  std::size_t Compress(std::size_t value) const noexcept {
    if (bases_ == 4) value = (value & high_mask_) | ((value >> 1) & ~high_mask_);
    return (value & low_mask_) | ((value >> 1) & ~low_mask_);
  }
  static std::size_t Below(GateOrbitInterval range, std::size_t limit) noexcept {
    return limit <= range.begin ? 0 : std::min(limit, range.end) - range.begin;
  }
  static bool Contains(GateOrbitInterval range, std::size_t value) noexcept {
    return value >= range.begin && value < range.end;
  }
  static std::size_t Volume(const GateOrbitBox &box) {
    return local::CheckedMultiply({box[0].size(), box[1].size(), box[2].size()});
  }
  std::size_t Prefix(const GateOrbitBox &box, std::size_t limit) const {
    if (limit == groups_) return Volume(box);
    const auto r = limit % shape_[2];
    const auto s = limit / shape_[2] % spectator_extent_;
    const auto l = limit / shape_[2] / spectator_extent_;
    auto result = local::CheckedMultiply({Below(box[0], l), box[1].size(), box[2].size()});
    if (Contains(box[0], l)) {
      result = local::CheckedAdd({result, local::CheckedMultiply({Below(box[1], s), box[2].size()})});
      if (Contains(box[1], s)) result = local::CheckedAdd({result, Below(box[2], r)});
    }
    return result;
  }
  std::size_t OutputPrefix(const GateOrbitBox &requested, std::size_t basis,
                           const TensorIndexRange &destination, std::size_t limit) const {
    const auto box = IntersectGateOrbit(requested, Project(destination, basis));
    if (limit == destination.element_count()) return Volume(box);
    const auto &begin = destination.begin();
    const auto &extent = destination.extent();
    const auto r = begin[2] + limit % extent[2];
    const auto p = begin[1] + limit / extent[2] % extent[1];
    const auto l = begin[0] + limit / extent[2] / extent[1];
    const auto before = LowerBound(p, basis), after = LowerBound(p + 1, basis);
    auto result = local::CheckedMultiply({Below(box[0], l), box[1].size(), box[2].size()});
    if (Contains(box[0], l)) {
      result = local::CheckedAdd({result, local::CheckedMultiply({Below(box[1], before), box[2].size()})});
      if (after != before && Contains(box[1], before))
        result = local::CheckedAdd({result, Below(box[2], r)});
    }
    return result;
  }

  std::array<std::size_t, 3> shape_;
  std::size_t bases_, spectator_extent_ = 0, groups_ = 0;
  std::size_t low_bit_ = 0, high_bit_ = 0, low_mask_ = 0, high_mask_ = 0, fixed_mask_ = 0;
  std::array<std::size_t, 4> masks_{};
};

}  // namespace sam::distributed
#endif  // SAM_DISTRIBUTED_GATE_ORBIT_GEOMETRY_H_
