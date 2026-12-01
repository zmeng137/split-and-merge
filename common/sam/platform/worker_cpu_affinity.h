#ifndef SAM_PLATFORM_WORKER_CPU_AFFINITY_H_
#define SAM_PLATFORM_WORKER_CPU_AFFINITY_H_

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "local/local_errors.h"

#if defined(__linux__)
#include <sched.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#endif

namespace sam::platform {

inline std::vector<std::size_t> ReadCurrentThreadCpuMask() {
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0 || CPU_COUNT(&mask) == 0) {
    throw sam::local::InternalFault("thread CPU mask is unavailable");
  }
  std::vector<std::size_t> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &mask)) cpus.push_back(static_cast<std::size_t>(cpu));
  }
  return cpus;
#else
  throw sam::local::InternalFault("worker CPU affinity requires Linux");
#endif
}

/// Observe a bounded live OpenMP team, without running a numerical kernel.
/// Storage is allocated before entry; no exception may cross an OpenMP region.
/// This observes the configured runtime, and never changes its thread settings.
inline std::vector<std::vector<std::size_t>> ObserveOpenmpCpuMasks(
    std::size_t threads) {
  if (threads == 0 || threads > static_cast<std::size_t>(
          std::numeric_limits<int>::max())) {
    throw sam::local::LocalInputError("OpenMP CPU role count is invalid");
  }
#if defined(__linux__) && defined(_OPENMP)
  const auto caller = ReadCurrentThreadCpuMask();
  std::vector<cpu_set_t> masks(threads);
  std::vector<int> errors(threads, 0);
  int actual = 0;
  const auto requested = static_cast<int>(threads);
#pragma omp parallel num_threads(requested) shared(masks, errors, actual)
  {
    const auto index = static_cast<std::size_t>(omp_get_thread_num());
#pragma omp single
    { actual = omp_get_num_threads(); }
    CPU_ZERO(&masks[index]);
    errors[index] = sched_getaffinity(0, sizeof(cpu_set_t), &masks[index]);
  }
  if (ReadCurrentThreadCpuMask() != caller) {
    cpu_set_t restore;
    CPU_ZERO(&restore);
    for (const auto cpu : caller) CPU_SET(static_cast<int>(cpu), &restore);
    if (sched_setaffinity(0, sizeof(restore), &restore) != 0 ||
        ReadCurrentThreadCpuMask() != caller) {
      throw sam::local::InternalFault("OpenMP observation could not restore caller CPU mask");
    }
    throw sam::local::InternalFault("OpenMP observation changed caller CPU mask; restored original mask");
  }
  if (actual != requested) {
    throw sam::local::LocalInputError("observed OpenMP team count differs from selection");
  }
  std::vector<std::vector<std::size_t>> result(threads);
  for (std::size_t index = 0; index < threads; ++index) {
    if (errors[index] != 0 || CPU_COUNT(&masks[index]) == 0) {
      throw sam::local::InternalFault("OpenMP worker CPU mask is unavailable");
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &masks[index])) {
        result[index].push_back(static_cast<std::size_t>(cpu));
      }
    }
  }
  return result;
#else
  if (threads != 1) {
    throw sam::local::LocalInputError("selected CPU roles require OpenMP team observation");
  }
  return {ReadCurrentThreadCpuMask()};
#endif
}

/// Immutable rank-local CPU roles. The runtime owns this value until all
/// consumers join. Ordinary workers are scalar and occupy distinct slots.
/// Gate-wave callers use the scalar-phase selector below. The older general
/// constructor remains available for callers with independent team authority.
class WorkerCpuRoleReservation final {
 public:
  WorkerCpuRoleReservation(
      std::vector<std::size_t> reservation, std::vector<std::size_t> caller,
      std::size_t blas_threads, std::size_t ordinary_workers,
      const std::vector<std::vector<std::size_t>> &blas_masks,
      bool exclude_complete_masks = false)
      : reservation_(std::move(reservation)), caller_(std::move(caller)) {
    ValidateIds(reservation_);
    ValidateSubset(caller_);
    if (blas_threads == 0 || blas_masks.size() != blas_threads) {
      throw sam::local::LocalInputError("observed BLAS CPU role count is invalid");
    }
    std::vector<std::size_t> occupied;
    for (const auto &mask : blas_masks) {
      ValidateSubset(mask);
      // T1 with an unbound main thread retains natural caller scheduling.
      // Its broad permission mask is not a simultaneous CPU demand.
      const auto &role = blas_threads == 1 && !exclude_complete_masks ? std::vector<std::size_t>{mask.front()}
                                          : mask;
      for (const auto cpu : role) {
        if (std::find(occupied.begin(), occupied.end(), cpu) != occupied.end()) {
          throw sam::local::LocalInputError("observed BLAS CPU role masks overlap");
        }
        occupied.push_back(cpu);
      }
    }
    for (const auto cpu : reservation_) {
      if (std::find(occupied.begin(), occupied.end(), cpu) == occupied.end()) {
        worker_cpus_.push_back(cpu);
      }
    }
    if (ordinary_workers > worker_cpus_.size()) {
      throw sam::local::LocalInputError("CPU reservation is insufficient for BLAS and ordinary workers");
    }
    worker_cpus_.resize(ordinary_workers);
  }

  std::size_t worker_cpu(std::size_t slot) const {
    if (slot >= worker_cpus_.size()) {
      throw sam::local::LocalInputError("ordinary worker slot exceeds admitted concurrency");
    }
    return worker_cpus_[slot];
  }
  const std::vector<std::size_t> &caller_mask() const noexcept { return caller_; }

 private:
  static void ValidateIds(const std::vector<std::size_t> &cpus) {
    if (cpus.empty() || !std::is_sorted(cpus.begin(), cpus.end()) ||
        std::adjacent_find(cpus.begin(), cpus.end()) != cpus.end()
#if defined(__linux__)
        || cpus.back() >= CPU_SETSIZE
#endif
        ) {
      throw sam::local::LocalInputError("CPU role IDs are invalid");
    }
  }
  void ValidateSubset(const std::vector<std::size_t> &cpus) const {
    ValidateIds(cpus);
    if (!std::includes(reservation_.begin(), reservation_.end(),
                       cpus.begin(), cpus.end())) {
      throw sam::local::LocalInputError("CPU role mask escaped reservation");
    }
  }
  std::vector<std::size_t> reservation_;
  std::vector<std::size_t> caller_;
  std::vector<std::size_t> worker_cpus_;
};

/// Selection authority is checked independently from role construction.
/// Disabled modes do not inspect any rank-local authority or observation.
inline std::optional<WorkerCpuRoleReservation> SelectManualWorkerCpuRoles(
    bool complete_context, bool manual_selection, std::size_t blas_threads,
    std::size_t ordinary_workers, bool local_affinity_disjoint,
    const std::optional<std::vector<std::size_t>> &observed,
    const std::vector<std::size_t> &authenticated,
    const std::vector<std::size_t> &caller,
    const std::vector<std::vector<std::size_t>> &blas_masks) {
  if (!complete_context || !manual_selection) return std::nullopt;
  if (!local_affinity_disjoint || !observed || *observed != authenticated) {
    throw sam::local::LocalInputError("manual worker reservation is invalid");
  }
  return WorkerCpuRoleReservation(*observed, caller, blas_threads,
                                  ordinary_workers, blas_masks);
}

/// A gate-wave phase uses only scalar kernels on both caller and workers;
/// all workers join before any later backend operation. Numerical SVD/GEMM
/// phases retain the selected T and may reuse these CPUs after that join.
/// Thus this authority needs the actual caller mask, not a guessed BLAS pool.
inline std::optional<WorkerCpuRoleReservation> SelectManualGateWorkerCpuRoles(
    bool complete_context, bool manual_selection, std::size_t selected_threads,
    std::size_t ordinary_workers, bool local_affinity_disjoint,
    const std::optional<std::vector<std::size_t>> &observed,
    const std::vector<std::size_t> &authenticated,
    const std::vector<std::size_t> &caller) {
  if (!complete_context || !manual_selection) return std::nullopt;
  if (!local_affinity_disjoint || !observed || *observed != authenticated ||
      selected_threads == 0 || selected_threads > authenticated.size()) {
    throw sam::local::LocalInputError("manual gate worker reservation is invalid");
  }
  return WorkerCpuRoleReservation(*observed, caller, 1, ordinary_workers,
                                  {caller}, true);
}

/// Called only inside an ordinary worker. Its parent/caller is never rebound.
inline void ApplyWorkerCpuRole(const WorkerCpuRoleReservation *roles,
                               std::size_t slot) {
  if (roles == nullptr) return;
  const auto cpu = roles->worker_cpu(slot);
  if (ReadCurrentThreadCpuMask() != roles->caller_mask()) {
    throw sam::local::InternalFault("worker inherited CPU mask differs from admitted caller");
  }
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(static_cast<int>(cpu), &mask);
  if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
    throw sam::local::InternalFault("worker CPU affinity setter failed");
  }
  if (ReadCurrentThreadCpuMask() != std::vector<std::size_t>{cpu}) {
    throw sam::local::InternalFault("worker CPU affinity readback mismatch");
  }
#endif
}

/// Compatibility adapter for existing T1 callers. New production selection
/// uses SelectManualWorkerCpuRoles to account for every admitted role.
/// Select only complete-context manual T1 authority. Returned storage is
/// borrowed from observed and must outlive all plans and their joined workers.
/// Disabled modes do not inspect or grant authority to either CPU vector.
inline const std::vector<std::size_t> *SelectManualT1WorkerCpuReservation(
    bool complete_context, bool manual_selection, std::size_t blas_threads,
    bool local_affinity_disjoint,
    const std::optional<std::vector<std::size_t>> &observed,
    const std::vector<std::size_t> &authenticated) {
  if (!complete_context || !manual_selection || blas_threads != 1) {
    return nullptr;
  }
  if (!local_affinity_disjoint || !observed || observed->empty() ||
      *observed != authenticated ||
      !std::is_sorted(observed->begin(), observed->end()) ||
      std::adjacent_find(observed->begin(), observed->end()) != observed->end()) {
    throw sam::local::LocalInputError("manual T1 worker reservation is invalid");
  }
  return &*observed;
}

/// Apply a caller-validated rank reservation to this ordinary worker only.
/// A null policy preserves existing behavior. An already full inherited mask
/// has no spare CPU and retains natural scheduling. Every narrowed mask stays
/// within the reservation, and setter/readback failures propagate to the
/// executor's worker exception handler; this function never changes the caller.
inline void ApplyWorkerCpuReservation(
    const std::vector<std::size_t> *reservation) {
  if (reservation == nullptr) return;
#if defined(__linux__)
  if (reservation->empty() ||
      !std::is_sorted(reservation->begin(), reservation->end()) ||
      std::adjacent_find(reservation->begin(), reservation->end()) !=
          reservation->end() ||
      reservation->back() >= CPU_SETSIZE) {
    throw sam::local::InternalFault("worker CPU reservation IDs are invalid");
  }
  cpu_set_t inherited;
  CPU_ZERO(&inherited);
  if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0 ||
      CPU_COUNT(&inherited) == 0) {
    throw sam::local::InternalFault("worker inherited CPU mask is unavailable");
  }
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &inherited) &&
        !std::binary_search(reservation->begin(), reservation->end(),
                            static_cast<std::size_t>(cpu))) {
      throw sam::local::InternalFault("worker inherited mask escaped reservation");
    }
  }
  cpu_set_t remaining;
  CPU_ZERO(&remaining);
  for (const auto cpu : *reservation) {
    if (!CPU_ISSET(static_cast<int>(cpu), &inherited)) {
      CPU_SET(static_cast<int>(cpu), &remaining);
    }
  }
  if (CPU_COUNT(&remaining) == 0) return;
  if (sched_setaffinity(0, sizeof(remaining), &remaining) != 0) {
    throw sam::local::InternalFault("worker CPU affinity setter failed");
  }
  cpu_set_t actual;
  CPU_ZERO(&actual);
  if (sched_getaffinity(0, sizeof(actual), &actual) != 0 ||
      !CPU_EQUAL(&actual, &remaining)) {
    throw sam::local::InternalFault("worker CPU affinity readback mismatch");
  }
#else
  throw sam::local::InternalFault("worker CPU affinity requires Linux");
#endif
}

/// Checked compatibility adapter; old callers keep their T1 scheduling, while
/// new callers provide a complete immutable policy and an admitted worker slot.
inline void ApplyOrdinaryWorkerCpuPolicy(
    const WorkerCpuRoleReservation *roles,
    const std::vector<std::size_t> *legacy_reservation, std::size_t slot) {
  if (roles != nullptr && legacy_reservation != nullptr) {
    throw sam::local::LocalInputError("worker CPU policies are mutually exclusive");
  }
  if (roles != nullptr) {
    ApplyWorkerCpuRole(roles, slot);
  } else {
    ApplyWorkerCpuReservation(legacy_reservation);
  }
}

}  // namespace sam::platform

#endif  // SAM_PLATFORM_WORKER_CPU_AFFINITY_H_
