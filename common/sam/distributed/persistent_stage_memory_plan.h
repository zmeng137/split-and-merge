#ifndef SAM_DISTRIBUTED_PERSISTENT_STAGE_MEMORY_PLAN_H_
#define SAM_DISTRIBUTED_PERSISTENT_STAGE_MEMORY_PLAN_H_

#include "distributed/collective_transport.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sam::distributed {

/// Per-rank live memory for one explicit transaction phase.
struct PersistentStageRankMemory {
  std::size_t already_charged_resident_bytes;
  std::size_t new_resident_bytes;
  std::size_t new_workspace_bytes;
  std::size_t simultaneous_peak_bytes;
};

/// Immutable admission plan over named transaction phases and logical ranks.
class PersistentStageMemoryPlan final {
 public:
  std::size_t phase_count() const noexcept;
  std::size_t logical_size() const noexcept;
  const PersistentStageRankMemory &phase_rank_memory(
      std::size_t phase, std::size_t logical_rank) const;
  const PersistentStageRankMemory &rank_peak(
      std::size_t logical_rank) const;
  std::size_t per_rank_budget_bytes(std::size_t logical_rank) const;
  std::uint64_t fingerprint() const noexcept;

 private:
  PersistentStageMemoryPlan(
      std::vector<std::vector<PersistentStageRankMemory>> phase_rank_memory,
      std::vector<std::size_t> per_rank_budget_bytes,
      std::vector<PersistentStageRankMemory> rank_peaks,
      std::uint64_t fingerprint) noexcept;
  friend PersistentStageMemoryPlan BuildPersistentStageMemoryPlan(
      std::vector<std::vector<PersistentStageRankMemory>>,
      std::vector<std::size_t>);

  std::vector<std::vector<PersistentStageRankMemory>> phase_rank_memory_;
  std::vector<std::size_t> per_rank_budget_bytes_;
  std::vector<PersistentStageRankMemory> rank_peaks_;
  std::uint64_t fingerprint_;
};

/// Move-only pair of admission leases adopted by the stage transaction.
class PersistentStageReservation final {
 public:
  PersistentStageReservation(PersistentStageReservation &&) noexcept = default;
  PersistentStageReservation &operator=(
      PersistentStageReservation &&) noexcept = default;
  PersistentStageReservation(const PersistentStageReservation &) = delete;
  PersistentStageReservation &operator=(
      const PersistentStageReservation &) = delete;

  std::size_t resident_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;
  std::size_t available_resident_bytes() const noexcept;
  std::size_t available_workspace_bytes() const noexcept;
  sam::local::MemoryReservation ClaimResident(std::size_t bytes);
  sam::local::MemoryReservation ClaimWorkspace(std::size_t bytes);

 private:
  PersistentStageReservation(
      std::optional<sam::local::MemoryReservationPool> resident,
      std::optional<sam::local::MemoryReservationPool> workspace,
      std::size_t resident_bytes, std::size_t workspace_bytes) noexcept;
  friend PersistentStageReservation ReservePersistentStageMemory(
      const PersistentStageMemoryPlan &, std::size_t,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      CollectiveTransport &);

  std::optional<sam::local::MemoryReservationPool> resident_;
  std::optional<sam::local::MemoryReservationPool> workspace_;
  std::size_t resident_bytes_;
  std::size_t workspace_bytes_;
};

/// Returns the exact algebraic upper bound min(chi*d, matrix rows, columns).
std::size_t BoundPersistentNextBondDimension(
    std::size_t current_chi, std::size_t physical_dimension,
    std::size_t matrix_rows, std::size_t matrix_columns);

PersistentStageMemoryPlan BuildPersistentStageMemoryPlan(
    std::vector<std::vector<PersistentStageRankMemory>> phase_rank_memory,
    std::vector<std::size_t> per_rank_budget_bytes);

PersistentStageReservation ReservePersistentStageMemory(
    const PersistentStageMemoryPlan &plan, std::size_t process_slot,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PERSISTENT_STAGE_MEMORY_PLAN_H_
