#ifndef SAM_DISTRIBUTED_PERSISTENT_MATRIX_PEER_STREAM_H_
#define SAM_DISTRIBUTED_PERSISTENT_MATRIX_PEER_STREAM_H_

#include "distributed/persistent_matrix_redistribution.h"
#include <algorithm>
#include <limits>
#include <utility>

namespace sam::distributed::detail {

/// A bounded frame is a slice of one authenticated directed peer stream,
/// not necessarily one contiguous tensor/matrix range. No route table or
/// tensor-sized buffer is retained. The last frame can be visited again
/// without rescanning its prefix (transport callbacks may repeat a request).
class PersistentMatrixPeerStream final {
 public:
  PersistentMatrixPeerStream(PersistentMatrixRouteCursor cursor,
                             std::size_t elements)
      : cursor_(std::move(cursor)), checkpoint_(cursor_), elements_(elements) {}

  bool ValidateAndReset() noexcept {
    cursor_.Reset();
    PersistentMatrixRoute route{};
    std::size_t count = 0;
    for (;;) {
      const auto state = cursor_.Next(&route);
      if (state == PersistentMatrixRouteCursorState::kEnd) break;
      if (state != PersistentMatrixRouteCursorState::kRoute ||
          route.element_count == 0 || count > elements_ ||
          route.element_count > elements_ - count) return Fail();
      count += route.element_count;
    }
    if (count != elements_) return Fail();
    Reset();
    return true;
  }

  template <class Visitor>
  bool Visit(std::size_t prefix, std::size_t count, Visitor visitor) noexcept {
    if (failed_ || prefix > elements_ || count > elements_ - prefix)
      return Fail();
    if (checkpoint_valid_ && prefix == checkpoint_prefix_) {
      cursor_ = checkpoint_;
      route_ = checkpoint_route_;
      used_ = checkpoint_used_;
      next_ = prefix;
    } else if (prefix < next_) {
      Reset();
    }
    if (prefix > next_ &&
        !Consume(prefix - next_, [](const PersistentMatrixRoute &,
                                    std::size_t) { return true; }))
      return false;
    checkpoint_ = cursor_;
    checkpoint_route_ = route_;
    checkpoint_used_ = used_;
    checkpoint_prefix_ = prefix;
    checkpoint_valid_ = true;
    return Consume(count, visitor);
  }

  bool invariant_failure() const noexcept { return failed_; }

 private:
  bool Fail() noexcept { failed_ = true; return false; }
  void Reset() noexcept {
    cursor_.Reset();
    route_ = {};
    used_ = next_ = 0;
    checkpoint_valid_ = false;
  }
  template <class Visitor>
  bool Consume(std::size_t count, Visitor visitor) noexcept {
    std::size_t copied = 0;
    while (copied < count) {
      if (used_ == route_.element_count) {
        if (cursor_.Next(&route_) != PersistentMatrixRouteCursorState::kRoute ||
            route_.element_count == 0) return Fail();
        used_ = 0;
      }
      if (used_ > route_.element_count) return Fail();
      const auto take = std::min(count - copied, route_.element_count - used_);
      auto piece = route_;
      if (used_ > std::numeric_limits<std::size_t>::max() - piece.source_offset ||
          used_ > std::numeric_limits<std::size_t>::max() - piece.destination_offset ||
          next_ > elements_ || take > elements_ - next_) return Fail();
      piece.source_offset += used_;
      piece.destination_offset += used_;
      piece.element_count = take;
      if (!visitor(piece, copied)) return Fail();
      copied += take;
      used_ += take;
      next_ += take;
    }
    return true;
  }
  PersistentMatrixRouteCursor cursor_, checkpoint_;
  std::size_t elements_;
  PersistentMatrixRoute route_{}, checkpoint_route_{};
  std::size_t used_ = 0, next_ = 0;
  std::size_t checkpoint_used_ = 0, checkpoint_prefix_ = 0;
  bool checkpoint_valid_ = false, failed_ = false;
};

}  // namespace sam::distributed::detail
#endif
