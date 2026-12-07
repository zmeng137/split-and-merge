#ifndef SAM_PLATFORM_MANUAL_RANK_THREAD_BUDGET_H_
#define SAM_PLATFORM_MANUAL_RANK_THREAD_BUDGET_H_

#include "profiling/generic_mpi_runtime_profile.h"

#include <stdexcept>

namespace sam::platform {

/// Bind an explicit BLAS count to already observed, disjoint rank affinity.
/// One caller/worker CPU remains available; this is user intent, not tuning.
inline RankThreadBudgetSelection SelectManualRankThreadBudget(
    const RankThreadBudget &observed, const std::size_t threads) {
  if (!observed.local_affinity_disjoint || threads == 0 ||
      threads >= observed.affinity_cpu_count) {
    throw std::invalid_argument("manual BLAS threads exceed rank affinity");
  }
  RankThreadBudget budget{observed.affinity_cpu_count, threads, 1, 1, 0,
                          true, UINT64_C(14695981039346656037)};
  for (const auto value : {budget.affinity_cpu_count, threads,
                           budget.panel_compute_workers,
                           budget.fully_local_workers}) {
    budget.fingerprint ^= static_cast<std::uint64_t>(value);
    budget.fingerprint *= UINT64_C(1099511628211);
  }
  if (budget.fingerprint == 0) budget.fingerprint = 1;
  return {budget, ThreadSelectionMode::kManual, ThreadSelectionStatus::kManual,
          "manual:" + std::to_string(threads), "explicit-ddr-thread-count",
          std::nullopt, threads, std::nullopt};
}

}  // namespace sam::platform

#endif
