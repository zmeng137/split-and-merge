#ifndef SAM_DISTRIBUTED_LEASED_BUFFER_H_
#define SAM_DISTRIBUTED_LEASED_BUFFER_H_

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace sam::distributed {

template <typename T>
struct ReleasedLeasedBuffer final {
  sam::local::MemoryReservation reservation;
  std::vector<T> values;
};

/// A move-only contiguous buffer whose memory lease precedes allocation.
template <typename T>
class LeasedBuffer {
 public:
  LeasedBuffer(std::shared_ptr<sam::local::MemoryLedger> ledger,
               std::size_t element_count,
               sam::local::MemoryKind kind = sam::local::MemoryKind::kResident)
      : reservation_(Reserve(ledger, element_count, kind)),
        values_(element_count) {}

  LeasedBuffer(sam::local::MemoryReservation reservation,
               std::size_t element_count)
      : reservation_(Adopt(std::move(reservation), element_count)),
        values_(element_count) {}

  LeasedBuffer(sam::local::MemoryReservation reservation,
               std::vector<T> values)
      : reservation_(AdoptVector(std::move(reservation), values)),
        values_(std::move(values)) {}

  LeasedBuffer(const LeasedBuffer &) = delete;
  LeasedBuffer &operator=(const LeasedBuffer &) = delete;

  LeasedBuffer(LeasedBuffer &&other) noexcept
      : reservation_(std::move(other.reservation_)),
        values_(std::move(other.values_)) {
    other.values_.clear();
  }

  LeasedBuffer &operator=(LeasedBuffer &&other) noexcept {
    if (this != &other) {
      // Destroy the old allocation while its old lease is still accounted.
      std::vector<T>().swap(values_);
      values_ = std::move(other.values_);
      other.values_.clear();
      reservation_ = std::move(other.reservation_);
    }
    return *this;
  }

  std::size_t size() const noexcept { return values_.size(); }
  bool empty() const noexcept { return values_.empty(); }
  T *data() noexcept { return values_.data(); }
  const T *data() const noexcept { return values_.data(); }
  std::vector<T> &values() noexcept { return values_; }
  const std::vector<T> &values() const noexcept { return values_; }
  void MakePersistent() { reservation_.MakePersistent(); }
  bool BelongsTo(
      const std::shared_ptr<sam::local::MemoryLedger> &ledger) const noexcept {
    return reservation_.BelongsTo(ledger);
  }
  sam::local::MemoryKind memory_kind() const noexcept {
    return reservation_.kind();
  }
  std::size_t reserved_bytes() const noexcept { return reservation_.bytes(); }
  ReleasedLeasedBuffer<T> ReleaseStorage() && noexcept {
    return {std::move(reservation_), std::move(values_)};
  }
  T &operator[](std::size_t index) noexcept { return values_[index]; }
  const T &operator[](std::size_t index) const noexcept {
    return values_[index];
  }
  typename std::vector<T>::iterator begin() noexcept { return values_.begin(); }
  typename std::vector<T>::iterator end() noexcept { return values_.end(); }
  typename std::vector<T>::const_iterator begin() const noexcept {
    return values_.begin();
  }
  typename std::vector<T>::const_iterator end() const noexcept {
    return values_.end();
  }

 private:
  static sam::local::MemoryReservation Adopt(
      sam::local::MemoryReservation reservation,
      std::size_t element_count) {
    const auto bytes =
        sam::local::CheckedMultiply({element_count, sizeof(T)});
    if (reservation.bytes() != bytes) {
      throw sam::local::LocalInputError(
          "leased buffer reservation byte count is inconsistent");
    }
    return reservation;
  }

  static sam::local::MemoryReservation AdoptVector(
      sam::local::MemoryReservation reservation,
      const std::vector<T> &values) {
    const auto bytes =
        sam::local::CheckedMultiply({values.capacity(), sizeof(T)});
    if (reservation.bytes() != bytes) {
      throw sam::local::LocalInputError(
          "leased buffer vector capacity is not fully reserved");
    }
    return reservation;
  }

  static sam::local::MemoryReservation Reserve(
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      std::size_t element_count, sam::local::MemoryKind kind) {
    if (ledger == nullptr) {
      throw sam::local::LocalInputError(
          "leased buffer requires a memory ledger");
    }
    const auto bytes =
        sam::local::CheckedMultiply({element_count, sizeof(T)});
    switch (kind) {
      case sam::local::MemoryKind::kResident:
        return ledger->ReserveResident(bytes);
      case sam::local::MemoryKind::kWorkspace:
        return ledger->ReserveWorkspace(bytes);
    }
    throw sam::local::LocalInputError("leased buffer has unknown memory kind");
  }

  // Declaration order is intentional: reserve before vector allocation.
  sam::local::MemoryReservation reservation_;
  std::vector<T> values_;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_LEASED_BUFFER_H_
