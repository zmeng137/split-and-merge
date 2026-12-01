#ifndef SAM_PLATFORM_THREAD_BUDGET_SELECTOR_H_
#define SAM_PLATFORM_THREAD_BUDGET_SELECTOR_H_

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "platform/thread_qualification_catalog.h"

namespace sam::platform {

/// User-selected authority for one job-wide thread decision.
enum class ThreadSelectionMode { kAuto, kManual };

/// Explicit selection intent supplied by the launcher.
struct ThreadSelectionIntent final {
  ThreadSelectionMode mode;
  std::optional<std::size_t> manual_threads;
};

/// Exact runtime facts required to select one job-wide thread budget.
struct ThreadSelectionRequest final {
  std::string provider_identity;
  std::string backend_build_identity;
  std::string validation_manifest_identity;
  std::string hardware_identity;
  std::size_t node_count;
  std::size_t world_ranks;
  std::vector<std::size_t> ranks_per_node;
  std::array<std::size_t, 2> process_grid;
  std::size_t affinity_cpu_count;
  std::string affinity_layout_sha256;
  std::string environment_profile_sha256;
  std::vector<ThreadKernelClass> required_kernels;

  ThreadSelectionRequest(
      std::string provider, std::string build, std::string validation,
      std::string hardware, std::size_t nodes, std::size_t ranks,
      std::vector<std::size_t> ranks_by_node,
      std::array<std::size_t, 2> grid, std::size_t affinity,
      std::string affinity_layout, std::string environment_profile,
      std::vector<ThreadKernelClass> kernels)
      : provider_identity(std::move(provider)),
        backend_build_identity(std::move(build)),
        validation_manifest_identity(std::move(validation)),
        hardware_identity(std::move(hardware)),
        node_count(nodes),
        world_ranks(ranks),
        ranks_per_node(std::move(ranks_by_node)),
        process_grid(grid),
        affinity_cpu_count(affinity),
        affinity_layout_sha256(std::move(affinity_layout)),
        environment_profile_sha256(std::move(environment_profile)),
        required_kernels(std::move(kernels)) {}

  /// Source-compatible constructor for catalog-v1 callers.
  ThreadSelectionRequest(
      std::string provider, std::string build, std::string validation,
      std::string hardware, std::size_t nodes, std::size_t ranks,
      std::vector<std::size_t> ranks_by_node,
      std::array<std::size_t, 2> grid, std::size_t affinity,
      std::string affinity_layout, std::vector<ThreadKernelClass> kernels)
      : ThreadSelectionRequest(
            std::move(provider), std::move(build), std::move(validation),
            std::move(hardware), nodes, ranks, std::move(ranks_by_node), grid,
            affinity, std::move(affinity_layout), {}, std::move(kernels)) {}
};

enum class ThreadSelectionStatus {
  kQualified,
  kManual,
  kSafeAffinityFallback
};

/// Selected common budget and its exact authority identity.
struct ThreadBudgetSelection final {
  QualifiedThreadBudget budget;
  ThreadSelectionMode requested_mode;
  ThreadSelectionStatus status;
  std::string selection_identity;
  std::string reason;
  std::optional<std::string> catalog_sha256;
  std::optional<std::size_t> manual_threads;
  std::optional<std::size_t> fallback_threads;

  ThreadBudgetSelection(
      QualifiedThreadBudget selected_budget, ThreadSelectionMode mode,
      ThreadSelectionStatus selected_status, std::string identity,
      std::string selection_reason,
      std::optional<std::string> selected_catalog_sha256,
      std::optional<std::size_t> selected_manual_threads,
      std::optional<std::size_t> selected_fallback_threads)
      : budget(selected_budget),
        requested_mode(mode),
        status(selected_status),
        selection_identity(std::move(identity)),
        reason(std::move(selection_reason)),
        catalog_sha256(std::move(selected_catalog_sha256)),
        manual_threads(selected_manual_threads),
        fallback_threads(selected_fallback_threads) {}

  /// Source-compatible constructor for catalog-v1 launch-plan fixtures.
  ThreadBudgetSelection(QualifiedThreadBudget selected_budget,
                        ThreadSelectionStatus selected_status,
                        std::string identity, std::string selection_reason)
      : ThreadBudgetSelection(
            selected_budget, ThreadSelectionMode::kAuto, selected_status,
            std::move(identity), std::move(selection_reason), std::nullopt,
            std::nullopt,
            selected_status == ThreadSelectionStatus::kSafeAffinityFallback
                ? std::optional<std::size_t>{1}
                : std::nullopt) {}
};

/**
 * Selects only exact records from a verified catalog.
 *
 * Missing coverage returns a one-BLAS-thread fallback.  The fallback retains
 * one panel/local worker only when the caller has already verified disjoint
 * rank-local affinity.  This pure function performs no benchmark or hardware
 * brand inference.
 */
ThreadBudgetSelection SelectThreadBudget(
    const ThreadSelectionRequest &request,
    const ThreadSelectionIntent &intent,
    const VerifiedThreadQualificationCatalog *catalog,
    bool verified_local_affinity_disjoint);

/// Catalog-v1 compatibility overload; equivalent to explicit auto mode.
ThreadBudgetSelection SelectThreadBudget(
    const ThreadSelectionRequest &request,
    const VerifiedThreadQualificationCatalog *catalog,
    bool verified_local_affinity_disjoint);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_THREAD_BUDGET_SELECTOR_H_
