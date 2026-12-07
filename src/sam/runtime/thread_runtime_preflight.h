#ifndef SAM_PLATFORM_THREAD_RUNTIME_PREFLIGHT_H_
#define SAM_PLATFORM_THREAD_RUNTIME_PREFLIGHT_H_

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "profiling/generic_mpi_runtime_profile.h"

namespace sam::platform {

class VerifiedCompleteProductPlatformContext;

/// Exact preflight paths. The schema/status verifier decides which optional
/// evidence is permitted; path presence never grants execution authority.
struct ThreadRuntimePreflightPaths final {
  std::filesystem::path platform_context_path;
  std::filesystem::path launch_plan_path;
  std::optional<std::filesystem::path> environment_profile_path;
  std::optional<std::filesystem::path> thread_context_path;
  std::optional<std::filesystem::path> catalog_path;
};

/// Live allocation fields that can be checked independently of catalog data.
struct ObservedRankAffinityAssignment final {
  std::size_t scheduler_node_index;
  std::size_t local_rank;
  std::size_t numa_id;
  std::vector<std::size_t> cpu_ids;
};

/// Exact documents consumed by the fail-closed runtime preflight.
struct ThreadRuntimePreflightDocuments final {
  std::string platform_context_document;
  std::string launch_plan_document;
  std::optional<std::string> environment_profile_document;
  std::optional<std::string> thread_context_document;
  std::optional<std::string> catalog_document;
};

/// Identities and live observations supplied by the already-verified runtime.
struct ThreadRuntimePreflightExpectation final {
  std::string provider_identity;
  std::string backend_build_identity;
  std::string sam_qualification_manifest;
  std::string complete_context_fingerprint;
  std::string hardware_identity;
  std::array<std::size_t, 2> process_grid;
  std::vector<ObservedRankAffinityAssignment> observed_assignments;
  std::string environment_profile_sha256;
  std::map<std::string, std::string> environment;
};

/// Opaque authority produced only after documents, live layout, and environment
/// all agree. It authorizes thread selection, not the product backend itself.
class VerifiedThreadRuntimePreflight final {
 public:
  VerifiedThreadRuntimePreflight(const VerifiedThreadRuntimePreflight &) =
      default;
  VerifiedThreadRuntimePreflight &operator=(
      const VerifiedThreadRuntimePreflight &) = default;
  VerifiedThreadRuntimePreflight(VerifiedThreadRuntimePreflight &&) noexcept =
      default;
  VerifiedThreadRuntimePreflight &operator=(
      VerifiedThreadRuntimePreflight &&) noexcept = default;

  const RankThreadBudgetSelection &selection() const noexcept;
  const std::string &base_context_fingerprint() const noexcept;
  const std::string &thread_context_fingerprint() const noexcept;
  const std::string &catalog_sha256() const noexcept;
  const std::string &catalog_schema() const noexcept;
  const std::string &catalog_qualification_identity() const noexcept;
  const std::string &environment_profile_sha256() const noexcept;
  const std::string &affinity_layout_sha256() const noexcept;
  const std::array<std::size_t, 2> &process_grid() const noexcept;
  const std::map<std::string, std::string> &environment() const noexcept;
  const std::string &launch_plan_sha256() const noexcept;
  const std::string &complete_context_fingerprint() const noexcept;
  /// Canonical serialization of the full selection and evidence authority.
  const std::string &canonical_authority() const noexcept;

  /// Rejects backend identity drift detected after backend construction.
  void RequireBackendIdentities(
      const std::string &provider_identity,
      const std::string &backend_build_identity,
      const std::string &validation_identity) const;

 private:
  VerifiedThreadRuntimePreflight(
      RankThreadBudgetSelection selection,
      std::string expected_provider_identity,
      std::string expected_backend_build_identity,
      std::string base_context_fingerprint,
      std::string thread_context_fingerprint, std::string catalog_sha256,
      std::string catalog_schema,
      std::string catalog_qualification_identity,
      std::string environment_profile_sha256,
      std::string affinity_layout_sha256,
      std::array<std::size_t, 2> process_grid,
      std::map<std::string, std::string> environment,
      std::string launch_plan_sha256,
      std::string complete_context_fingerprint);

  RankThreadBudgetSelection selection_;
  std::string expected_provider_identity_;
  std::string expected_backend_build_identity_;
  std::string base_context_fingerprint_;
  std::string thread_context_fingerprint_;
  std::string catalog_sha256_;
  std::string catalog_schema_;
  std::string catalog_qualification_identity_;
  std::string environment_profile_sha256_;
  std::string affinity_layout_sha256_;
  std::array<std::size_t, 2> process_grid_;
  std::map<std::string, std::string> environment_;
  std::string launch_plan_sha256_;
  std::string complete_context_fingerprint_;
  std::string canonical_authority_;

  friend VerifiedThreadRuntimePreflight
  VerifyThreadRuntimePreflightDocuments(
      const ThreadRuntimePreflightDocuments &,
      const ThreadRuntimePreflightExpectation &);
};

/// Pure verifier used by the MPI wrapper and focused regression tests.
VerifiedThreadRuntimePreflight VerifyThreadRuntimePreflightDocuments(
    const ThreadRuntimePreflightDocuments &documents,
    const ThreadRuntimePreflightExpectation &expectation);

/// Reads identical absolute inputs on every rank and binds them to the live,
/// already-verified complete platform placement before backend construction.
VerifiedThreadRuntimePreflight RunCollectiveThreadRuntimePreflight(
    MPI_Comm world, const ThreadRuntimePreflightPaths &paths,
    const VerifiedCompleteProductPlatformContext &complete_context,
    const GenericMpiRuntimeProfile &runtime_profile);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_THREAD_RUNTIME_PREFLIGHT_H_
