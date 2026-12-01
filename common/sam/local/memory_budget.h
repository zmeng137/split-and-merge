#ifndef SAM_LOCAL_MEMORY_BUDGET_H_
#define SAM_LOCAL_MEMORY_BUDGET_H_

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>

namespace sam::local {

namespace detail {
class MemoryReservationPoolState;
}

struct LocalMemoryBudget {
  std::size_t max_tensor_bytes;
  std::size_t max_workspace_bytes;
  /// Optional hard cap over resident and workspace bytes combined.
  std::optional<std::size_t> max_total_bytes = std::nullopt;
};

struct MemoryHeadroom {
  std::size_t available_resident_bytes;
  std::size_t available_workspace_bytes;
  std::optional<std::size_t> available_total_bytes = std::nullopt;
};

enum class MemoryKind { kResident, kWorkspace };

class MemoryLedger;

class MemoryReservation {
 public:
  MemoryReservation(MemoryReservation &&other) noexcept;
  MemoryReservation &operator=(MemoryReservation &&other) noexcept;
  MemoryReservation(const MemoryReservation &) = delete;
  MemoryReservation &operator=(const MemoryReservation &) = delete;
  ~MemoryReservation();

  MemoryKind kind() const noexcept;
  std::size_t bytes() const noexcept;
  bool pooled() const noexcept;
  bool BelongsTo(const std::shared_ptr<MemoryLedger> &ledger) const noexcept;
  /// Converts a pooled claim into an independent direct reservation without
  /// changing the ledger's charged byte count.
  void MakePersistent();
  /// Atomically moves this charge between resident and workspace accounting.
  /// Pooled claims are detached first; the combined ledger charge is unchanged.
  void Reclassify(MemoryKind target_kind);

 private:
  friend class MemoryLedger;
  friend class MemoryReservationPool;
  friend class detail::MemoryReservationPoolState;

  MemoryReservation(std::shared_ptr<MemoryLedger> ledger, MemoryKind kind,
                    std::size_t bytes);
  MemoryReservation(
      std::shared_ptr<detail::MemoryReservationPoolState> pool_state,
      MemoryKind kind, std::size_t bytes);
  MemoryReservation SplitDirect(std::size_t bytes);
  void Release() noexcept;

  std::shared_ptr<MemoryLedger> ledger_;
  std::shared_ptr<detail::MemoryReservationPoolState> pool_state_;
  MemoryKind kind_ = MemoryKind::kResident;
  std::size_t bytes_ = 0;
};

/// One admitted direct reservation whose capacity can be reused by
/// non-overlapping transaction phases.
class MemoryReservationPool {
 public:
  static MemoryReservationPool Create(MemoryReservation backing);

  MemoryReservation Claim(std::size_t bytes);
  std::size_t capacity_bytes() const noexcept;
  std::size_t available_bytes() const noexcept;
  MemoryKind kind() const noexcept;

 private:
  explicit MemoryReservationPool(
      std::shared_ptr<detail::MemoryReservationPoolState> state) noexcept;

  std::shared_ptr<detail::MemoryReservationPoolState> state_;
};

class MemoryLedger : public std::enable_shared_from_this<MemoryLedger> {
 public:
  static std::shared_ptr<MemoryLedger> Create(LocalMemoryBudget budget);

  MemoryReservation ReserveResident(std::size_t bytes);
  MemoryReservation ReserveWorkspace(std::size_t bytes);
  std::size_t resident_bytes() const;
  std::size_t workspace_bytes() const;
  /// Highest simultaneous resident and workspace charge, including live pools.
  std::size_t peak_total_bytes() const;
  MemoryHeadroom available_headroom() const;

 private:
  friend class MemoryReservation;

  explicit MemoryLedger(LocalMemoryBudget budget);
  void Reclassify(MemoryKind source_kind, MemoryKind target_kind,
                  std::size_t bytes);
  void Release(MemoryKind kind, std::size_t bytes) noexcept;

  LocalMemoryBudget budget_;
  mutable std::mutex mutex_;
  std::size_t resident_bytes_ = 0;
  std::size_t workspace_bytes_ = 0;
  std::size_t peak_total_bytes_ = 0;
};

std::size_t CheckedPowerOfTwo(std::size_t exponent);
std::size_t CheckedMultiply(std::initializer_list<std::size_t> factors);
std::size_t CheckedAdd(std::initializer_list<std::size_t> terms);

}  // namespace sam::local

#endif  // SAM_LOCAL_MEMORY_BUDGET_H_
