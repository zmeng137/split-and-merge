#include "platform/thread_budget_selector.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "contracts/sha256.h"
#include "json.hpp"

namespace sam::platform {
namespace {

using OrderedJson = nlohmann::ordered_json;

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("thread budget selection: " + message);
}

std::vector<ThreadKernelClass> ProductionKernels() {
  return {ThreadKernelClass::kPzgesvd, ThreadKernelClass::kPzgemm,
          ThreadKernelClass::kWithinBlockArithmetic,
          ThreadKernelClass::kNorm};
}

std::size_t KernelOrdinal(const ThreadKernelClass kernel) {
  switch (kernel) {
    case ThreadKernelClass::kPzgesvd:
      return 0;
    case ThreadKernelClass::kPzgemm:
      return 1;
    case ThreadKernelClass::kWithinBlockArithmetic:
      return 2;
    case ThreadKernelClass::kNorm:
      return 3;
  }
  Invalid("unknown kernel class");
}

std::vector<ThreadKernelClass> ValidateRequest(
    const ThreadSelectionRequest &request) {
  if (request.provider_identity.empty() ||
      request.backend_build_identity.empty() ||
      request.validation_manifest_identity.empty() ||
      request.hardware_identity.empty() || request.node_count == 0 ||
      request.world_ranks == 0 ||
      request.ranks_per_node.size() != request.node_count ||
      request.process_grid[0] == 0 || request.process_grid[1] == 0 ||
      request.affinity_cpu_count == 0) {
    Invalid("request is incomplete");
  }
  try {
    if (sam::Sha256Hex(
            sam::ParseSha256Hex(request.affinity_layout_sha256)) !=
        request.affinity_layout_sha256) {
      Invalid("affinity layout digest is not canonical lowercase SHA-256");
    }
  } catch (const std::invalid_argument &) {
    Invalid("affinity layout digest is not canonical lowercase SHA-256");
  }
  if (!request.environment_profile_sha256.empty()) {
    try {
      if (sam::Sha256Hex(
              sam::ParseSha256Hex(request.environment_profile_sha256)) !=
          request.environment_profile_sha256) {
        Invalid(
            "environment profile digest is not canonical lowercase SHA-256");
      }
    } catch (const std::invalid_argument &) {
      Invalid(
          "environment profile digest is not canonical lowercase SHA-256");
    }
  }
  std::size_t rank_sum = 0;
  for (const auto ranks : request.ranks_per_node) {
    if (ranks == 0 || ranks > request.world_ranks - rank_sum) {
      Invalid("ranks_per_node is inconsistent");
    }
    rank_sum += ranks;
  }
  if (rank_sum != request.world_ranks ||
      request.process_grid[0] >
          request.world_ranks / request.process_grid[1] ||
      request.process_grid[0] * request.process_grid[1] !=
          request.world_ranks) {
    Invalid("process topology is inconsistent");
  }

  auto kernels = request.required_kernels;
  std::sort(kernels.begin(), kernels.end(), [](const auto left,
                                                const auto right) {
    return KernelOrdinal(left) < KernelOrdinal(right);
  });
  const auto production = ProductionKernels();
  if (kernels != production) {
    Invalid("required kernel set is not the complete production set");
  }
  return kernels;
}

bool SameKey(const ThreadQualificationKey &key,
             const ThreadSelectionRequest &request,
             const ThreadKernelClass kernel) {
  return key.provider_identity == request.provider_identity &&
         key.backend_build_identity == request.backend_build_identity &&
         key.validation_manifest_identity ==
             request.validation_manifest_identity &&
         key.hardware_identity == request.hardware_identity &&
         key.node_count == request.node_count &&
         key.world_ranks == request.world_ranks &&
         key.ranks_per_node == request.ranks_per_node &&
         key.process_grid == request.process_grid &&
         key.affinity_cpu_count == request.affinity_cpu_count &&
         key.affinity_layout_sha256 == request.affinity_layout_sha256 &&
         key.kernel_class == kernel;
}

bool SameJobWideKey(const JobWideThreadQualificationKey &key,
                    const ThreadSelectionRequest &request) {
  return key.provider_identity == request.provider_identity &&
         key.backend_build_identity == request.backend_build_identity &&
         key.validation_manifest_identity ==
             request.validation_manifest_identity &&
         key.hardware_identity == request.hardware_identity &&
         key.node_count == request.node_count &&
         key.world_ranks == request.world_ranks &&
         key.ranks_per_node == request.ranks_per_node &&
         key.process_grid == request.process_grid &&
         key.affinity_cpu_count == request.affinity_cpu_count &&
         key.affinity_layout_sha256 == request.affinity_layout_sha256 &&
         key.environment_profile_sha256 ==
             request.environment_profile_sha256;
}

const char *StatusName(const ThreadSelectionStatus status) {
  switch (status) {
    case ThreadSelectionStatus::kQualified:
      return "qualified";
    case ThreadSelectionStatus::kManual:
      return "manual";
    case ThreadSelectionStatus::kSafeAffinityFallback:
      return "safe-affinity-fallback";
  }
  Invalid("unknown selection status");
}

std::string SelectionIdentity(const ThreadSelectionRequest &request,
                              const QualifiedThreadBudget &budget,
                              const ThreadSelectionStatus status,
                              const std::vector<std::uint64_t> &fingerprints,
                              const std::string &catalog_sha256) {
  OrderedJson value = OrderedJson::object();
  value["provider_identity"] = request.provider_identity;
  value["backend_build_identity"] = request.backend_build_identity;
  value["validation_manifest_identity"] =
      request.validation_manifest_identity;
  value["hardware_identity"] = request.hardware_identity;
  value["node_count"] = request.node_count;
  value["world_ranks"] = request.world_ranks;
  value["ranks_per_node"] = request.ranks_per_node;
  value["process_grid"] = request.process_grid;
  value["affinity_cpu_count"] = request.affinity_cpu_count;
  value["affinity_layout_sha256"] = request.affinity_layout_sha256;
  value["environment_profile_sha256"] =
      request.environment_profile_sha256;
  value["required_kernels"] = OrderedJson::array();
  for (const auto kernel : ProductionKernels()) {
    value["required_kernels"].push_back(KernelOrdinal(kernel));
  }
  value["blas_threads"] = budget.blas_threads;
  value["panel_compute_workers"] = budget.panel_compute_workers;
  value["fully_local_workers"] = budget.fully_local_workers;
  value["progress_threads"] = budget.progress_threads;
  value["status"] = StatusName(status);
  value["qualification_fingerprints"] = fingerprints;
  value["catalog_sha256"] = catalog_sha256;
  const std::string bytes = value.dump();
  const std::string digest = sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t *>(bytes.data()), bytes.size()));
  return std::string(StatusName(status)) + ":" + digest;
}

ThreadBudgetSelection Fallback(const ThreadSelectionRequest &request,
                               const bool disjoint,
                               const std::string &reason) {
  const std::size_t workers =
      disjoint && request.affinity_cpu_count >= 2 ? 1U : 0U;
  const QualifiedThreadBudget budget{1, workers, workers, 0};
  return {budget, ThreadSelectionMode::kAuto,
          ThreadSelectionStatus::kSafeAffinityFallback,
          SelectionIdentity(request, budget,
                            ThreadSelectionStatus::kSafeAffinityFallback, {},
                            {}),
          reason, std::nullopt, std::nullopt, std::size_t{1}};
}

ThreadBudgetSelection Manual(const ThreadSelectionRequest &request,
                             const std::size_t threads,
                             const bool disjoint) {
  if (threads == 0 || threads >= request.affinity_cpu_count) {
    Invalid("manual BLAS threads must reserve one affinity CPU");
  }
  const std::size_t auxiliary = disjoint ? 1U : 0U;
  return {{threads, auxiliary, auxiliary, 0},
          ThreadSelectionMode::kManual,
          ThreadSelectionStatus::kManual,
          "manual:" + std::to_string(threads),
          "user-selected-thread-count",
          std::nullopt,
          threads,
          std::nullopt};
}

ThreadBudgetSelection SelectV1(
    const ThreadSelectionRequest &request,
    const VerifiedThreadQualificationCatalog &catalog,
    const std::vector<ThreadKernelClass> &kernels) {
  std::vector<const ThreadQualificationRecord *> selected;
  selected.reserve(kernels.size());
  for (const auto kernel : kernels) {
    const ThreadQualificationRecord *match = nullptr;
    for (const auto &record : catalog.records()) {
      if (!SameKey(record.key, request, kernel)) continue;
      if (match != nullptr) Invalid("verified catalog contains an ambiguous key");
      match = &record;
    }
    if (match == nullptr) {
      return Fallback(request, true,
                      "thread qualification catalog lacks an exact kernel");
    }
    if (kernel == ThreadKernelClass::kWithinBlockArithmetic &&
        match->budget.blas_threads >= request.affinity_cpu_count) {
      Invalid("within-block BLAS threads overlap the MPI control thread");
    }
    selected.push_back(match);
  }

  QualifiedThreadBudget budget{
      std::numeric_limits<std::size_t>::max(),
      std::numeric_limits<std::size_t>::max(),
      std::numeric_limits<std::size_t>::max(), 0};
  std::vector<std::uint64_t> fingerprints;
  fingerprints.reserve(selected.size());
  for (const auto *record : selected) {
    budget.blas_threads =
        std::min(budget.blas_threads, record->budget.blas_threads);
    budget.panel_compute_workers = std::min(
        budget.panel_compute_workers, record->budget.panel_compute_workers);
    budget.fully_local_workers = std::min(
        budget.fully_local_workers, record->budget.fully_local_workers);
    budget.progress_threads =
        std::min(budget.progress_threads, record->budget.progress_threads);
    fingerprints.push_back(record->qualification_fingerprint);
  }
  return {budget,
          ThreadSelectionMode::kAuto,
          ThreadSelectionStatus::kQualified,
          SelectionIdentity(request, budget, ThreadSelectionStatus::kQualified,
                            fingerprints, catalog.sha256()),
          "all production kernels have exact qualified records",
          catalog.sha256(),
          std::nullopt,
          std::nullopt};
}

ThreadBudgetSelection SelectV2(
    const ThreadSelectionRequest &request,
    const VerifiedThreadQualificationCatalog &catalog) {
  const JobWideThreadQualificationRecord *match = nullptr;
  for (const auto &record : catalog.job_wide_records()) {
    if (!SameJobWideKey(record.key, request)) continue;
    if (match != nullptr) {
      Invalid("verified catalog contains an ambiguous job-wide key");
    }
    match = &record;
  }
  if (match == nullptr) {
    return Fallback(request, true,
                    "thread qualification catalog lacks an exact job-wide "
                    "record");
  }
  if (match->budget.blas_threads >= request.affinity_cpu_count) {
    Invalid("qualified BLAS threads overlap the MPI control thread");
  }
  return {match->budget,
          ThreadSelectionMode::kAuto,
          ThreadSelectionStatus::kQualified,
          SelectionIdentity(request, match->budget,
                            ThreadSelectionStatus::kQualified, {},
                            catalog.sha256()),
          "job-wide catalog record exactly matches the live environment",
          catalog.sha256(),
          std::nullopt,
          std::nullopt};
}

}  // namespace

ThreadBudgetSelection SelectThreadBudget(
    const ThreadSelectionRequest &request,
    const ThreadSelectionIntent &intent,
    const VerifiedThreadQualificationCatalog *catalog,
    const bool verified_local_affinity_disjoint) {
  const auto kernels = ValidateRequest(request);
  if (intent.mode == ThreadSelectionMode::kManual) {
    if (!intent.manual_threads.has_value()) {
      Invalid("manual mode lacks a thread count");
    }
    return Manual(request, *intent.manual_threads,
                  verified_local_affinity_disjoint);
  }
  if (intent.mode != ThreadSelectionMode::kAuto) {
    Invalid("unknown selection mode");
  }
  if (intent.manual_threads.has_value()) {
    Invalid("automatic mode carries a manual thread count");
  }
  if (!verified_local_affinity_disjoint) {
    return Fallback(request, false, "rank-local affinity is not disjoint");
  }
  if (catalog == nullptr) {
    return Fallback(request, true, "thread qualification catalog is absent");
  }
  switch (catalog->schema()) {
    case ThreadQualificationCatalogSchema::kV1:
      return SelectV1(request, *catalog, kernels);
    case ThreadQualificationCatalogSchema::kV2:
      return SelectV2(request, *catalog);
  }
  Invalid("unknown catalog schema");
}

ThreadBudgetSelection SelectThreadBudget(
    const ThreadSelectionRequest &request,
    const VerifiedThreadQualificationCatalog *catalog,
    const bool verified_local_affinity_disjoint) {
  return SelectThreadBudget(
      request, {ThreadSelectionMode::kAuto, std::nullopt}, catalog,
      verified_local_affinity_disjoint);
}

}  // namespace sam::platform
