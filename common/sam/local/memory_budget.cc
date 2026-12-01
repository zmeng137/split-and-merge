#include "local/memory_budget.h"

#include "local/local_errors.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>

namespace sam::local {
namespace detail {

class MemoryReservationPoolState final
    : public std::enable_shared_from_this<MemoryReservationPoolState> {
 public:
  explicit MemoryReservationPoolState(MemoryReservation backing)
      : backing_(std::move(backing)) {}

  MemoryReservation Claim(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes > backing_.bytes_ - borrowed_bytes_) {
      throw ResourceLimit("memory reservation pool capacity exceeded");
    }
    borrowed_bytes_ += bytes;
    return MemoryReservation(shared_from_this(), backing_.kind_, bytes);
  }

  void Return(std::size_t bytes) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes > borrowed_bytes_) {
      borrowed_bytes_ = 0;
      return;
    }
    borrowed_bytes_ -= bytes;
  }

  MemoryReservation Detach(std::size_t bytes, MemoryKind kind) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (kind != backing_.kind_ || bytes > borrowed_bytes_) {
      throw InternalFault("memory reservation pool detach is inconsistent");
    }
    auto detached = backing_.SplitDirect(bytes);
    borrowed_bytes_ -= bytes;
    return detached;
  }

  std::size_t capacity_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backing_.bytes_;
  }

  std::size_t available_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backing_.bytes_ - borrowed_bytes_;
  }

  MemoryKind kind() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backing_.kind_;
  }

  bool BelongsTo(const std::shared_ptr<MemoryLedger> &ledger) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backing_.ledger_.get() == ledger.get();
  }

 private:
  mutable std::mutex mutex_;
  MemoryReservation backing_;
  std::size_t borrowed_bytes_ = 0;
};

}  // namespace detail

namespace {

void ReserveChecked(std::size_t *used, std::size_t limit, std::size_t bytes) {
  if (bytes > limit - *used) {
    throw ResourceLimit("local memory budget exceeded");
  }
  *used += bytes;
}

}  // namespace

MemoryReservation::MemoryReservation(std::shared_ptr<MemoryLedger> ledger,
                                     MemoryKind kind, std::size_t bytes)
    : ledger_(std::move(ledger)), kind_(kind), bytes_(bytes) {}

MemoryReservation::MemoryReservation(
    std::shared_ptr<detail::MemoryReservationPoolState> pool_state,
    MemoryKind kind, std::size_t bytes)
    : pool_state_(std::move(pool_state)), kind_(kind), bytes_(bytes) {}

MemoryReservation::MemoryReservation(MemoryReservation &&other) noexcept
    : ledger_(std::move(other.ledger_)),
      pool_state_(std::move(other.pool_state_)),
      kind_(other.kind_),
      bytes_(other.bytes_) {
  other.bytes_ = 0;
}

MemoryReservation &MemoryReservation::operator=(
    MemoryReservation &&other) noexcept {
  if (this != &other) {
    Release();
    ledger_ = std::move(other.ledger_);
    pool_state_ = std::move(other.pool_state_);
    kind_ = other.kind_;
    bytes_ = other.bytes_;
    other.bytes_ = 0;
  }
  return *this;
}

MemoryReservation::~MemoryReservation() { Release(); }

MemoryKind MemoryReservation::kind() const noexcept { return kind_; }

std::size_t MemoryReservation::bytes() const noexcept { return bytes_; }

bool MemoryReservation::pooled() const noexcept {
  return pool_state_ != nullptr;
}

bool MemoryReservation::BelongsTo(
    const std::shared_ptr<MemoryLedger> &ledger) const noexcept {
  if (pool_state_ != nullptr) return pool_state_->BelongsTo(ledger);
  return ledger_ != nullptr && ledger_.get() == ledger.get();
}

MemoryReservation MemoryReservation::SplitDirect(std::size_t bytes) {
  if (pool_state_ != nullptr || ledger_ == nullptr || bytes > bytes_) {
    throw InternalFault("direct memory reservation split is invalid");
  }
  bytes_ -= bytes;
  return MemoryReservation(ledger_, kind_, bytes);
}

void MemoryReservation::MakePersistent() {
  if (pool_state_ == nullptr) return;
  auto direct = pool_state_->Detach(bytes_, kind_);
  pool_state_.reset();
  bytes_ = 0;
  *this = std::move(direct);
}

void MemoryReservation::Reclassify(MemoryKind target_kind) {
  if (target_kind == kind_) return;
  MakePersistent();
  if (ledger_ == nullptr) {
    throw InternalFault("memory reservation reclassification is unbound");
  }
  ledger_->Reclassify(kind_, target_kind, bytes_);
  kind_ = target_kind;
}

void MemoryReservation::Release() noexcept {
  if (pool_state_ != nullptr && bytes_ != 0) {
    pool_state_->Return(bytes_);
  } else if (ledger_ != nullptr && bytes_ != 0) {
    ledger_->Release(kind_, bytes_);
  }
  bytes_ = 0;
  ledger_.reset();
  pool_state_.reset();
}

MemoryReservationPool::MemoryReservationPool(
    std::shared_ptr<detail::MemoryReservationPoolState> state) noexcept
    : state_(std::move(state)) {}

MemoryReservationPool MemoryReservationPool::Create(
    MemoryReservation backing) {
  if (backing.pooled()) {
    throw LocalInputError("memory reservation pool cannot wrap a pooled claim");
  }
  return MemoryReservationPool(
      std::make_shared<detail::MemoryReservationPoolState>(
          std::move(backing)));
}

MemoryReservation MemoryReservationPool::Claim(std::size_t bytes) {
  if (state_ == nullptr) {
    throw LocalInputError("memory reservation pool is empty");
  }
  return state_->Claim(bytes);
}

std::size_t MemoryReservationPool::capacity_bytes() const noexcept {
  return state_ == nullptr ? 0 : state_->capacity_bytes();
}

std::size_t MemoryReservationPool::available_bytes() const noexcept {
  return state_ == nullptr ? 0 : state_->available_bytes();
}

MemoryKind MemoryReservationPool::kind() const noexcept {
  return state_ == nullptr ? MemoryKind::kResident : state_->kind();
}

std::shared_ptr<MemoryLedger> MemoryLedger::Create(LocalMemoryBudget budget) {
  return std::shared_ptr<MemoryLedger>(new MemoryLedger(budget));
}

MemoryLedger::MemoryLedger(LocalMemoryBudget budget) : budget_(budget) {}

MemoryReservation MemoryLedger::ReserveResident(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (budget_.max_total_bytes.has_value() &&
      (workspace_bytes_ > *budget_.max_total_bytes ||
       resident_bytes_ > *budget_.max_total_bytes - workspace_bytes_ ||
       bytes > *budget_.max_total_bytes - workspace_bytes_ - resident_bytes_)) {
    throw ResourceLimit("memory budget exceeded");
  }
  const auto next_total = CheckedAdd({resident_bytes_, workspace_bytes_, bytes});
  ReserveChecked(&resident_bytes_, budget_.max_tensor_bytes, bytes);
  peak_total_bytes_ = std::max(peak_total_bytes_, next_total);
  return MemoryReservation(shared_from_this(), MemoryKind::kResident, bytes);
}

MemoryReservation MemoryLedger::ReserveWorkspace(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (budget_.max_total_bytes.has_value() &&
      (resident_bytes_ > *budget_.max_total_bytes ||
       workspace_bytes_ > *budget_.max_total_bytes - resident_bytes_ ||
       bytes > *budget_.max_total_bytes - resident_bytes_ - workspace_bytes_)) {
    throw ResourceLimit("memory budget exceeded");
  }
  const auto next_total = CheckedAdd({resident_bytes_, workspace_bytes_, bytes});
  ReserveChecked(&workspace_bytes_, budget_.max_workspace_bytes, bytes);
  peak_total_bytes_ = std::max(peak_total_bytes_, next_total);
  return MemoryReservation(shared_from_this(), MemoryKind::kWorkspace, bytes);
}

std::size_t MemoryLedger::resident_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return resident_bytes_;
}

std::size_t MemoryLedger::workspace_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return workspace_bytes_;
}

std::size_t MemoryLedger::peak_total_bytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return peak_total_bytes_;
}

MemoryHeadroom MemoryLedger::available_headroom() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (resident_bytes_ > budget_.max_tensor_bytes ||
      workspace_bytes_ > budget_.max_workspace_bytes) {
    throw InternalFault("memory ledger usage exceeds its budget");
  }
  std::optional<std::size_t> available_total;
  if (budget_.max_total_bytes.has_value()) {
    if (workspace_bytes_ > *budget_.max_total_bytes ||
        resident_bytes_ > *budget_.max_total_bytes - workspace_bytes_) {
      throw InternalFault("memory ledger usage exceeds its total budget");
    }
    available_total =
        *budget_.max_total_bytes - workspace_bytes_ - resident_bytes_;
  }
  return {budget_.max_tensor_bytes - resident_bytes_,
          budget_.max_workspace_bytes - workspace_bytes_, available_total};
}

void MemoryLedger::Reclassify(MemoryKind source_kind, MemoryKind target_kind,
                              std::size_t bytes) {
  if (source_kind == target_kind) return;
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t *source = source_kind == MemoryKind::kResident
                            ? &resident_bytes_
                            : &workspace_bytes_;
  std::size_t *target = target_kind == MemoryKind::kResident
                            ? &resident_bytes_
                            : &workspace_bytes_;
  const std::size_t target_limit =
      target_kind == MemoryKind::kResident ? budget_.max_tensor_bytes
                                           : budget_.max_workspace_bytes;
  if (bytes > *source) {
    throw InternalFault("memory reservation source charge is missing");
  }
  if (*target > target_limit || bytes > target_limit - *target) {
    throw ResourceLimit("memory reclassification target budget exceeded");
  }
  *source -= bytes;
  *target += bytes;
}

void MemoryLedger::Release(MemoryKind kind, std::size_t bytes) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t *used = kind == MemoryKind::kResident ? &resident_bytes_
                                                     : &workspace_bytes_;
  if (bytes > *used) {
    *used = 0;
    return;
  }
  *used -= bytes;
}

std::size_t CheckedPowerOfTwo(std::size_t exponent) {
  if (exponent >= std::numeric_limits<std::size_t>::digits) {
    throw ResourceLimit("power-of-two size overflows size_t");
  }
  return std::size_t{1} << exponent;
}

std::size_t CheckedMultiply(std::initializer_list<std::size_t> factors) {
  std::size_t product = 1;
  for (const std::size_t factor : factors) {
    if (factor != 0 && product > std::numeric_limits<std::size_t>::max() / factor) {
      throw ResourceLimit("size product overflows size_t");
    }
    product *= factor;
  }
  return product;
}

std::size_t CheckedAdd(std::initializer_list<std::size_t> terms) {
  std::size_t sum = 0;
  for (const std::size_t term : terms) {
    if (term > std::numeric_limits<std::size_t>::max() - sum) {
      throw ResourceLimit("size sum overflows size_t");
    }
    sum += term;
  }
  return sum;
}

}  // namespace sam::local
