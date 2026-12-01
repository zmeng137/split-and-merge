#include "distributed/persistent_stage_memory_plan.h"

#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kEvent = UINT64_C(0x505354474d454d31);
constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kFnvPrime;
  }
}

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

std::uint64_t Fingerprint(
    const std::vector<std::vector<PersistentStageRankMemory>> &phases,
    const std::vector<std::size_t> &budgets) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashWord(UINT64_C(0x707374676d656d31), &hash);
  HashWord(phases.size(), &hash);
  HashWord(budgets.size(), &hash);
  for (const auto budget : budgets) HashWord(budget, &hash);
  for (const auto &phase : phases) {
    HashWord(phase.size(), &hash);
    for (const auto &rank : phase) {
      HashWord(rank.already_charged_resident_bytes, &hash);
      HashWord(rank.new_resident_bytes, &hash);
      HashWord(rank.new_workspace_bytes, &hash);
      HashWord(rank.simultaneous_peak_bytes, &hash);
    }
  }
  return Nonzero(hash);
}

DistributedFailureRecord FailureForCurrentException(
    std::size_t rank) noexcept {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource, rank,
                                   kEvent, 0);
  } catch (const std::bad_alloc &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource, rank,
                                   kEvent, 0);
  } catch (const sam::local::LocalInputError &) {
    return BuildDistributedFailure(DistributedFailureCode::kShape, rank,
                                   kEvent, 0);
  } catch (...) {
    return BuildDistributedFailure(DistributedFailureCode::kBackend, rank,
                                   kEvent, 0);
  }
}

[[noreturn]] void ThrowFailure(const DistributedFailureRecord &failure) {
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "persistent stage memory admission failed");
    case DistributedFailureCode::kShape:
    case DistributedFailureCode::kProtocolMismatch:
      throw sam::local::LocalInputError(
          "persistent stage memory protocol failed");
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          "persistent stage memory nonfinite failure");
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kTransportFatal:
      throw sam::local::InternalFault(
          "persistent stage memory backend failure");
    case DistributedFailureCode::kNone:
      break;
  }
  throw sam::local::InternalFault(
      "persistent stage memory invalid failure");
}

}  // namespace

PersistentStageMemoryPlan::PersistentStageMemoryPlan(
    std::vector<std::vector<PersistentStageRankMemory>> phase_rank_memory,
    std::vector<std::size_t> per_rank_budget_bytes,
    std::vector<PersistentStageRankMemory> rank_peaks,
    std::uint64_t fingerprint) noexcept
    : phase_rank_memory_(std::move(phase_rank_memory)),
      per_rank_budget_bytes_(std::move(per_rank_budget_bytes)),
      rank_peaks_(std::move(rank_peaks)),
      fingerprint_(fingerprint) {}

std::size_t PersistentStageMemoryPlan::phase_count() const noexcept {
  return phase_rank_memory_.size();
}

std::size_t PersistentStageMemoryPlan::logical_size() const noexcept {
  return rank_peaks_.size();
}

const PersistentStageRankMemory &
PersistentStageMemoryPlan::phase_rank_memory(std::size_t phase,
                                             std::size_t logical_rank) const {
  if (phase >= phase_count() || logical_rank >= logical_size()) {
    throw sam::local::LocalInputError(
        "persistent stage memory coordinate is invalid");
  }
  return phase_rank_memory_[phase][logical_rank];
}

const PersistentStageRankMemory &PersistentStageMemoryPlan::rank_peak(
    std::size_t logical_rank) const {
  if (logical_rank >= logical_size()) {
    throw sam::local::LocalInputError(
        "persistent stage memory rank is invalid");
  }
  return rank_peaks_[logical_rank];
}

std::size_t PersistentStageMemoryPlan::per_rank_budget_bytes(
    std::size_t logical_rank) const {
  if (logical_rank >= logical_size()) {
    throw sam::local::LocalInputError(
        "persistent stage memory budget rank is invalid");
  }
  return per_rank_budget_bytes_[logical_rank];
}

std::uint64_t PersistentStageMemoryPlan::fingerprint() const noexcept {
  return fingerprint_;
}

PersistentStageReservation::PersistentStageReservation(
    std::optional<sam::local::MemoryReservationPool> resident,
    std::optional<sam::local::MemoryReservationPool> workspace,
    std::size_t resident_bytes, std::size_t workspace_bytes) noexcept
    : resident_(std::move(resident)),
      workspace_(std::move(workspace)),
      resident_bytes_(resident_bytes),
      workspace_bytes_(workspace_bytes) {}

std::size_t PersistentStageReservation::resident_bytes() const noexcept {
  return resident_bytes_;
}

std::size_t PersistentStageReservation::workspace_bytes() const noexcept {
  return workspace_bytes_;
}

std::size_t PersistentStageReservation::available_resident_bytes() const
    noexcept {
  return resident_.has_value() ? resident_->available_bytes() : 0;
}

std::size_t PersistentStageReservation::available_workspace_bytes() const
    noexcept {
  return workspace_.has_value() ? workspace_->available_bytes() : 0;
}

sam::local::MemoryReservation PersistentStageReservation::ClaimResident(
    std::size_t bytes) {
  if (!resident_.has_value()) {
    throw sam::local::LocalInputError(
        "persistent stage resident reservation is unavailable");
  }
  return resident_->Claim(bytes);
}

sam::local::MemoryReservation PersistentStageReservation::ClaimWorkspace(
    std::size_t bytes) {
  if (!workspace_.has_value()) {
    throw sam::local::LocalInputError(
        "persistent stage workspace reservation is unavailable");
  }
  return workspace_->Claim(bytes);
}

std::size_t BoundPersistentNextBondDimension(
    std::size_t current_chi, std::size_t physical_dimension,
    std::size_t matrix_rows, std::size_t matrix_columns) {
  if (physical_dimension == 0) {
    throw sam::local::LocalInputError(
        "persistent stage physical dimension must be positive");
  }
  const auto grown =
      sam::local::CheckedMultiply({current_chi, physical_dimension});
  return std::min({grown, matrix_rows, matrix_columns});
}

PersistentStageMemoryPlan BuildPersistentStageMemoryPlan(
    std::vector<std::vector<PersistentStageRankMemory>> phase_rank_memory,
    std::vector<std::size_t> per_rank_budget_bytes) {
  if (phase_rank_memory.empty() || per_rank_budget_bytes.empty()) {
    throw sam::local::LocalInputError(
        "persistent stage memory plan must be nonempty");
  }
  const std::size_t logical_size = per_rank_budget_bytes.size();
  std::vector<PersistentStageRankMemory> peaks(
      logical_size, {0, 0, 0, 0});
  for (const auto &phase : phase_rank_memory) {
    if (phase.size() != logical_size) {
      throw sam::local::LocalInputError(
          "persistent stage memory phase width is inconsistent");
    }
    for (std::size_t rank = 0; rank < logical_size; ++rank) {
      const auto &entry = phase[rank];
      const auto exact_peak = sam::local::CheckedAdd(
          {entry.already_charged_resident_bytes, entry.new_resident_bytes,
           entry.new_workspace_bytes});
      if (exact_peak != entry.simultaneous_peak_bytes) {
        throw sam::local::LocalInputError(
            "persistent stage simultaneous peak is inconsistent");
      }
      if (entry.simultaneous_peak_bytes > per_rank_budget_bytes[rank]) {
        throw sam::local::ResourceLimit(
            "persistent stage rank exceeds its memory budget");
      }
      auto &peak = peaks[rank];
      peak.already_charged_resident_bytes = std::max(
          peak.already_charged_resident_bytes,
          entry.already_charged_resident_bytes);
      peak.new_resident_bytes =
          std::max(peak.new_resident_bytes, entry.new_resident_bytes);
      peak.new_workspace_bytes =
          std::max(peak.new_workspace_bytes, entry.new_workspace_bytes);
      peak.simultaneous_peak_bytes = std::max(
          peak.simultaneous_peak_bytes, entry.simultaneous_peak_bytes);
    }
  }
  const auto fingerprint = Fingerprint(phase_rank_memory,
                                       per_rank_budget_bytes);
  return PersistentStageMemoryPlan(
      std::move(phase_rank_memory), std::move(per_rank_budget_bytes),
      std::move(peaks), fingerprint);
}

PersistentStageReservation ReservePersistentStageMemory(
    const PersistentStageMemoryPlan &plan, std::size_t process_slot,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  std::optional<sam::local::MemoryReservationPool> resident;
  std::optional<sam::local::MemoryReservationPool> workspace;
  std::exception_ptr local_exception;
  auto local_status = NoDistributedFailure();
  std::size_t resident_bytes = 0;
  std::size_t workspace_bytes = 0;
  try {
    if (process_slot >= plan.logical_size() || ledger == nullptr ||
        transport.logical_size() != plan.logical_size()) {
      throw sam::local::LocalInputError(
          "persistent stage reservation binding is invalid");
    }
    const auto &peak = plan.rank_peak(process_slot);
    if (ledger->resident_bytes() <
        peak.already_charged_resident_bytes) {
      throw sam::local::ResourceLimit(
          "persistent stage source resident charge is missing");
    }
    resident_bytes = peak.new_resident_bytes;
    workspace_bytes = peak.new_workspace_bytes;
    resident.emplace(sam::local::MemoryReservationPool::Create(
        ledger->ReserveResident(resident_bytes)));
    workspace.emplace(sam::local::MemoryReservationPool::Create(
        ledger->ReserveWorkspace(workspace_bytes)));
  } catch (...) {
    local_exception = std::current_exception();
    local_status = FailureForCurrentException(transport.logical_rank());
  }

  const auto key = BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), plan.fingerprint(), kEvent, 0,
       0});
  const auto agreed = transport.Agree(key, local_status);
  if (!agreed.ok()) {
    resident.reset();
    workspace.reset();
    if (transport.logical_size() == 1 && local_exception != nullptr) {
      std::rethrow_exception(local_exception);
    }
    ThrowFailure(agreed);
  }
  return PersistentStageReservation(std::move(resident),
                                    std::move(workspace), resident_bytes,
                                    workspace_bytes);
}

}  // namespace sam::distributed
