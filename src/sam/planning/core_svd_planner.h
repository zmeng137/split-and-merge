#ifndef SAM_RESOURCE_CORE_SVD_PLANNER_H_
#define SAM_RESOURCE_CORE_SVD_PLANNER_H_

#include "planning/core_svd_backend_registry.h"
#include "planning/factorization_resource_planner.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::resource {

/// Stable reason why a resource candidate is not executable by a backend.
enum class CoreSvdPlanningRejectionCode {
  kNone,
  kResourceRejected,
  kCapabilityMissing,
  kBackendNotVerified,
};

class CoreSvdPlan;

/// Returns the best executable candidate for one exact backend placement.
std::optional<std::size_t> BestExecutableCoreSvdCandidateIndex(
    const CoreSvdPlan &plan, CoreSvdPlacement placement);

/// Returns a copy of plan bound to one executable canonical candidate.
/// @throws sam::local::LocalInputError when the index is not executable and
/// canonical for plan.
CoreSvdPlan BindCoreSvdCandidate(const CoreSvdPlan &plan,
                                 std::size_t canonical_enumeration_index);

/// Immutable executable-backend classification of one resource candidate.
class CoreSvdPlanningCandidate {
 public:
  CoreSvdPlanningCandidate(const CoreSvdPlanningCandidate &) = default;
  CoreSvdPlanningCandidate &operator=(const CoreSvdPlanningCandidate &) =
      default;
  CoreSvdPlanningCandidate(CoreSvdPlanningCandidate &&) = delete;
  CoreSvdPlanningCandidate &operator=(CoreSvdPlanningCandidate &&) = delete;

  /// Returns the complete Stage 2B3A resource-candidate snapshot.
  const FactorizationResourceCandidate &resource() const noexcept;
  /// Returns the owned matching capability, or nullptr when it was missing.
  const CoreSvdBackendCapability *capability() const noexcept;
  /// Returns true only for resource-feasible, platform-verified candidates.
  bool executable() const noexcept;
  /// Returns the stable rejection classification.
  CoreSvdPlanningRejectionCode rejection_code() const noexcept;
  /// Returns the fixed diagnostic detail, empty for executable candidates.
  const std::string &rejection_detail() const noexcept;

 private:
  CoreSvdPlanningCandidate(
      const FactorizationResourceCandidate &resource,
      std::optional<CoreSvdBackendCapability> capability, bool executable,
      CoreSvdPlanningRejectionCode rejection_code,
      std::string rejection_detail);
  friend CoreSvdPlan PlanCoreSvd(
      const sam::local::FactorizationProblem &, const ResourceEnvelope &,
      const CertifiedMappingTable &, const CoreSvdBackendRegistry &);

  FactorizationResourceCandidate resource_;
  std::optional<CoreSvdBackendCapability> capability_;
  bool executable_;
  CoreSvdPlanningRejectionCode rejection_code_;
  std::string rejection_detail_;
};

/// Immutable pure plan selecting a verified local or distributed core SVD.
class CoreSvdPlan {
 public:
  CoreSvdPlan(const CoreSvdPlan &) = default;
  CoreSvdPlan &operator=(const CoreSvdPlan &) = default;
  CoreSvdPlan(CoreSvdPlan &&) = delete;
  CoreSvdPlan &operator=(CoreSvdPlan &&) = delete;

  /// Returns the exact factorization problem evaluated.
  const sam::local::FactorizationProblem &problem() const noexcept;
  /// Returns the resource-inventory version bound by this plan.
  const std::string &inventory_version() const noexcept;
  /// Returns the resource-inventory fingerprint bound by this plan.
  std::uint64_t inventory_fingerprint() const noexcept;
  /// Returns the scheduler-allocation version bound by this plan.
  const std::string &allocation_version() const noexcept;
  /// Returns the certified mapping-table version bound by this plan.
  const std::string &mapping_table_version() const noexcept;
  /// Returns the backend-registry version bound by this plan.
  const std::string &registry_version() const noexcept;
  /// Returns all canonical candidates, including every rejection.
  const std::vector<CoreSvdPlanningCandidate> &candidates() const noexcept;
  /// Returns the selected canonical enumeration index, if any.
  std::optional<std::size_t> selected_index() const noexcept;

  /// Returns the selected executable candidate.
  /// @throws sam::local::ResourceLimit when no candidate is executable.
  const CoreSvdPlanningCandidate &selected() const;
  /// Returns the selected capability's placement.
  /// @throws sam::local::ResourceLimit when no candidate is executable.
  CoreSvdPlacement placement() const;
  /// Returns the selected capability's opaque backend identifier.
  /// @throws sam::local::ResourceLimit when no candidate is executable.
  const std::string &backend_id() const;

 private:
  CoreSvdPlan(
      sam::local::FactorizationProblem problem,
      std::string inventory_version, std::uint64_t inventory_fingerprint,
      std::string allocation_version,
      std::string mapping_table_version, std::string score_unit,
      std::string registry_version,
      std::vector<CoreSvdPlanningCandidate> candidates,
      std::optional<std::size_t> selected_index);
  friend CoreSvdPlan PlanCoreSvd(
      const sam::local::FactorizationProblem &, const ResourceEnvelope &,
      const CertifiedMappingTable &, const CoreSvdBackendRegistry &);
  friend CoreSvdPlan BindCoreSvdCandidate(const CoreSvdPlan &,
                                          std::size_t);
  friend std::string DescribeCoreSvdPlan(const CoreSvdPlan &);

  sam::local::FactorizationProblem problem_;
  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::string allocation_version_;
  std::string mapping_table_version_;
  std::string score_unit_;
  std::string registry_version_;
  std::vector<CoreSvdPlanningCandidate> candidates_;
  std::optional<std::size_t> selected_index_;
};

/// Filters one existing certified resource evaluation by backend readiness.
///
/// This pure function executes no MPI, allocation, redistribution, or
/// numerical backend. Interface-only capabilities remain non-executable.
CoreSvdPlan PlanCoreSvd(
    const sam::local::FactorizationProblem &problem,
    const ResourceEnvelope &resources,
    const CertifiedMappingTable &mapping_table,
    const CoreSvdBackendRegistry &backend_registry);

/// Returns a locale-independent, length-prefixed v1 plan description.
std::string DescribeCoreSvdPlan(const CoreSvdPlan &plan);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_CORE_SVD_PLANNER_H_
