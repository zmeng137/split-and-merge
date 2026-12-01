#ifndef SAM_DISTRIBUTED_PHYSICAL_ENDPOINT_MAP_H_
#define SAM_DISTRIBUTED_PHYSICAL_ENDPOINT_MAP_H_

#include "local/local_errors.h"

#include <cstddef>

namespace sam::distributed::detail {

/// Checked bijection between one block physical index and endpoint/spectator.
///
/// Physical indices use the existing SAM convention: local position zero is
/// the least-significant bit. The map owns no table and performs no allocation.
class PhysicalEndpointMap final {
 public:
  PhysicalEndpointMap(std::size_t physical_extent,
                      std::size_t target_local_position)
      : physical_extent_(physical_extent),
        target_local_position_(target_local_position) {
    if (physical_extent_ < 2 ||
        (physical_extent_ & (physical_extent_ - 1)) != 0) {
      throw sam::local::LocalInputError(
          "physical endpoint extent must be a power of two");
    }
    std::size_t extent = physical_extent_;
    while (extent > 1) {
      ++bit_count_;
      extent >>= 1;
    }
    if (target_local_position_ >= bit_count_) {
      throw sam::local::LocalInputError(
          "physical endpoint target position is out of range");
    }
    target_bit_ = std::size_t{1} << target_local_position_;
    low_mask_ = target_bit_ - 1;
  }

  std::size_t physical_extent() const noexcept { return physical_extent_; }
  std::size_t spectator_extent() const noexcept {
    return physical_extent_ / 2;
  }
  std::size_t bit_count() const noexcept { return bit_count_; }
  std::size_t target_local_position() const noexcept {
    return target_local_position_;
  }

  /// Maximal spectator-index run whose deposited physical indices are adjacent.
  std::size_t contiguous_run_extent() const noexcept { return target_bit_; }

  std::size_t EndpointBit(std::size_t physical_index) const {
    RequirePhysical(physical_index);
    return (physical_index >> target_local_position_) & 1U;
  }

  std::size_t SpectatorIndex(std::size_t physical_index) const {
    RequirePhysical(physical_index);
    return (physical_index & low_mask_) |
           ((physical_index >> 1) & ~low_mask_);
  }

  std::size_t PhysicalIndex(std::size_t spectator_index,
                            std::size_t endpoint_bit) const {
    if (spectator_index >= spectator_extent() || endpoint_bit >= 2) {
      throw sam::local::LocalInputError(
          "physical endpoint inverse coordinate is out of range");
    }
    return (spectator_index & low_mask_) |
           (endpoint_bit << target_local_position_) |
           ((spectator_index & ~low_mask_) << 1);
  }

  /// Visits bounded runs of one endpoint with consecutive spectator indices.
  /// Arguments are physical start, spectator start, endpoint, count, stride.
  template <class Visitor>
  void VisitSliceRuns(std::size_t begin, std::size_t count,
                      Visitor visitor) const {
    if (begin >= physical_extent_ || count == 0 ||
        count > physical_extent_ - begin) {
      throw sam::local::LocalInputError("physical endpoint slice is out of range");
    }
    const auto end = begin + count;
    if (target_bit_ == 1) {
      for (std::size_t endpoint = 0; endpoint < 2; ++endpoint) {
        const auto first = begin + (EndpointBit(begin) != endpoint ? 1 : 0);
        if (first < end) {
          visitor(first, SpectatorIndex(first), endpoint,
                  (end - first + 1) / 2, std::size_t{2});
        }
      }
      return;
    }
    for (auto cursor = begin; cursor < end;) {
      const auto remaining = target_bit_ - (cursor & low_mask_);
      const auto length = end - cursor < remaining ? end - cursor : remaining;
      visitor(cursor, SpectatorIndex(cursor), EndpointBit(cursor), length,
              std::size_t{1});
      cursor += length;
    }
  }

 private:
  void RequirePhysical(std::size_t physical_index) const {
    if (physical_index >= physical_extent_) {
      throw sam::local::LocalInputError(
          "physical endpoint coordinate is out of range");
    }
  }

  std::size_t physical_extent_;
  std::size_t target_local_position_;
  std::size_t bit_count_ = 0;
  std::size_t target_bit_ = 0;
  std::size_t low_mask_ = 0;
};

}  // namespace sam::distributed::detail

#endif  // SAM_DISTRIBUTED_PHYSICAL_ENDPOINT_MAP_H_
