#ifndef SAM_DISTRIBUTED_ROUTE_PLANNING_MEMORY_H_
#define SAM_DISTRIBUTED_ROUTE_PLANNING_MEMORY_H_

#include "local/memory_budget.h"
#include "local/local_errors.h"
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace sam::distributed {
class RoutePlanningMemoryScope;
inline thread_local RoutePlanningMemoryScope *active_route_memory = nullptr;

/// Conservative occurrence-lifetime accounting for routing vector growth.
/// Old allocations stay charged until exit, including reallocation overlap.
/// A missing cap preserves the original route planning behavior.
class RoutePlanningMemoryScope {
 public:
  RoutePlanningMemoryScope(std::optional<std::size_t> cap,
      std::shared_ptr<sam::local::MemoryLedger> ledger) noexcept
      : previous_(active_route_memory), cap_(cap), ledger_(std::move(ledger)) {
    active_route_memory = this;
  }
  RoutePlanningMemoryScope(const RoutePlanningMemoryScope &) = delete;
  RoutePlanningMemoryScope &operator=(const RoutePlanningMemoryScope &) = delete;
  ~RoutePlanningMemoryScope() {
    active_route_memory = previous_;
    while (claims_) {
      auto next = std::move(claims_->next);
      claims_.reset();
      claims_ = std::move(next);
    }
  }
  bool enabled() const noexcept { return cap_.has_value(); }
  std::size_t reserved_bytes() const noexcept { return reserved_; }
  std::size_t ReservedFor(const std::shared_ptr<sam::local::MemoryLedger> &ledger) const noexcept {
    return ledger == ledger_ ? reserved_ : 0;
  }
  void SetNumericalAllowance(std::size_t bytes) {
    if (bytes < numerical_) bytes = numerical_;
    CheckAdditional(bytes, reserved_);
    numerical_ = bytes;
  }
  void ReserveGrowth(std::size_t bytes) {
    if (!cap_) return;
    const auto charge = sam::local::CheckedAdd({bytes, sizeof(Claim)});
    const auto next_reserved = sam::local::CheckedAdd({reserved_, charge});
    CheckAdditional(numerical_, next_reserved);
    if (!ledger_) throw sam::local::LocalInputError("route metadata ledger is absent");
    auto reservation = ledger_->ReserveWorkspace(charge);
    auto next = std::make_unique<Claim>(std::move(reservation));
    next->next = std::move(claims_);
    claims_ = std::move(next);
    reserved_ = next_reserved;
  }
 private:
  struct Claim {
    explicit Claim(sam::local::MemoryReservation value) noexcept
        : reservation(std::move(value)) {}
    sam::local::MemoryReservation reservation;
    std::unique_ptr<Claim> next;
  };
  void CheckAdditional(std::size_t numerical, std::size_t metadata) const {
    if (cap_ && (metadata > *cap_ || numerical > *cap_ - metadata)) {
      throw sam::local::ResourceLimit("routing metadata exceeds frozen temporary allowance");
    }
  }
  RoutePlanningMemoryScope *previous_;
  std::optional<std::size_t> cap_;
  std::shared_ptr<sam::local::MemoryLedger> ledger_;
  std::unique_ptr<Claim> claims_;
  std::size_t reserved_ = 0, numerical_ = 0;
};

inline void SetRouteNumericalAllowance(std::size_t bytes) {
  if (active_route_memory) active_route_memory->SetNumericalAllowance(bytes);
}

inline std::size_t RoutePlanningWorkspaceBytes(
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) noexcept {
  return active_route_memory ? active_route_memory->ReservedFor(ledger) : 0;
}

template <class T>
void AppendRouteMetadata(std::vector<T> *values, const T &value) {
  auto *scope = active_route_memory;
  if (scope && scope->enabled() && values->size() == values->capacity()) {
    const auto capacity = values->capacity() == 0 ? std::size_t{1}
        : sam::local::CheckedMultiply({values->capacity(), std::size_t{2}});
    if (capacity > values->max_size()) {
      throw sam::local::ResourceLimit("routing metadata exceeds vector capacity");
    }
    scope->ReserveGrowth(sam::local::CheckedMultiply({capacity, sizeof(T)}));
    values->reserve(capacity);
    if (values->capacity() != capacity) {
      throw sam::local::InternalFault("routing metadata allocator changed reserved capacity");
    }
  }
  values->push_back(value);
}
}  // namespace sam::distributed
#endif
