#include "resource/core_svd_planner.h"

#include "local/local_errors.h"

#include <locale>
#include <sstream>
#include <tuple>
#include <utility>

namespace sam::resource {
namespace {

void AppendOpaque(std::ostringstream &output, const std::string &value) {
  output << value.size() << ':' << value;
}

int RejectionOrdinal(CoreSvdPlanningRejectionCode code) {
  switch (code) {
    case CoreSvdPlanningRejectionCode::kNone:
      return 0;
    case CoreSvdPlanningRejectionCode::kResourceRejected:
      return 1;
    case CoreSvdPlanningRejectionCode::kCapabilityMissing:
      return 2;
    case CoreSvdPlanningRejectionCode::kBackendNotVerified:
      return 3;
  }
  throw sam::local::InternalFault("unknown core SVD planning rejection code");
}

int PlacementOrdinal(CoreSvdPlacement placement) {
  switch (placement) {
    case CoreSvdPlacement::kLocalNode:
      return 0;
    case CoreSvdPlacement::kDistributed:
      return 1;
  }
  throw sam::local::InternalFault("unknown core SVD placement");
}

int ReadinessOrdinal(CoreSvdBackendReadiness readiness) {
  switch (readiness) {
    case CoreSvdBackendReadiness::kInterfaceOnly:
      return 0;
    case CoreSvdBackendReadiness::kPlatformVerified:
      return 1;
  }
  throw sam::local::InternalFault("unknown core SVD backend readiness");
}

using SelectionKey =
    std::tuple<std::uint64_t, std::size_t, std::size_t, std::size_t,
               std::size_t>;

SelectionKey CandidateSelectionKey(const CoreSvdPlanningCandidate &candidate) {
  const auto &resource = candidate.resource();
  const auto *cost = resource.estimate().cost();
  const auto peak = resource.max_per_rank_peak_bytes();
  const auto communication = resource.estimate().total_communication_bytes();
  if (cost == nullptr || !peak || !communication) {
    throw sam::local::InternalFault(
        "executable core SVD candidate lacks a certified selection field");
  }
  return SelectionKey{cost->total_cost_ticks(), *peak, *communication,
                      resource.request().active_ranks(),
                      resource.enumeration_index()};
}

}  // namespace

CoreSvdPlanningCandidate::CoreSvdPlanningCandidate(
    const FactorizationResourceCandidate &resource,
    std::optional<CoreSvdBackendCapability> capability, bool executable,
    CoreSvdPlanningRejectionCode rejection_code, std::string rejection_detail)
    : resource_(resource),
      capability_(capability),
      executable_(executable),
      rejection_code_(rejection_code),
      rejection_detail_(std::move(rejection_detail)) {}

const FactorizationResourceCandidate &CoreSvdPlanningCandidate::resource()
    const noexcept {
  return resource_;
}
const CoreSvdBackendCapability *CoreSvdPlanningCandidate::capability()
    const noexcept {
  return capability_ ? &*capability_ : nullptr;
}
bool CoreSvdPlanningCandidate::executable() const noexcept {
  return executable_;
}
CoreSvdPlanningRejectionCode CoreSvdPlanningCandidate::rejection_code()
    const noexcept {
  return rejection_code_;
}
const std::string &CoreSvdPlanningCandidate::rejection_detail()
    const noexcept {
  return rejection_detail_;
}

CoreSvdPlan::CoreSvdPlan(
    sam::local::FactorizationProblem problem, std::string inventory_version,
    std::uint64_t inventory_fingerprint, std::string allocation_version,
    std::string mapping_table_version,
    std::string score_unit, std::string registry_version,
    std::vector<CoreSvdPlanningCandidate> candidates,
    std::optional<std::size_t> selected_index)
    : problem_(problem),
      inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocation_version_(std::move(allocation_version)),
      mapping_table_version_(std::move(mapping_table_version)),
      score_unit_(std::move(score_unit)),
      registry_version_(std::move(registry_version)),
      candidates_(std::move(candidates)),
      selected_index_(selected_index) {}

const sam::local::FactorizationProblem &CoreSvdPlan::problem() const noexcept {
  return problem_;
}
const std::string &CoreSvdPlan::inventory_version() const noexcept {
  return inventory_version_;
}
std::uint64_t CoreSvdPlan::inventory_fingerprint() const noexcept {
  return inventory_fingerprint_;
}
const std::string &CoreSvdPlan::allocation_version() const noexcept {
  return allocation_version_;
}
const std::string &CoreSvdPlan::mapping_table_version() const noexcept {
  return mapping_table_version_;
}
const std::string &CoreSvdPlan::registry_version() const noexcept {
  return registry_version_;
}
const std::vector<CoreSvdPlanningCandidate> &CoreSvdPlan::candidates()
    const noexcept {
  return candidates_;
}
std::optional<std::size_t> CoreSvdPlan::selected_index() const noexcept {
  return selected_index_;
}
const CoreSvdPlanningCandidate &CoreSvdPlan::selected() const {
  if (!selected_index_) {
    throw sam::local::ResourceLimit("no executable core SVD candidate");
  }
  if (*selected_index_ >= candidates_.size() ||
      candidates_[*selected_index_].resource().enumeration_index() !=
          *selected_index_ ||
      !candidates_[*selected_index_].executable()) {
    throw sam::local::InternalFault("invalid selected core SVD candidate");
  }
  return candidates_[*selected_index_];
}
CoreSvdPlacement CoreSvdPlan::placement() const {
  const auto *capability = selected().capability();
  if (capability == nullptr) {
    throw sam::local::InternalFault(
        "selected core SVD candidate has no capability");
  }
  return capability->placement();
}
const std::string &CoreSvdPlan::backend_id() const {
  const auto *capability = selected().capability();
  if (capability == nullptr) {
    throw sam::local::InternalFault(
        "selected core SVD candidate has no capability");
  }
  return capability->backend_id();
}

CoreSvdPlan PlanCoreSvd(
    const sam::local::FactorizationProblem &problem,
    const ResourceEnvelope &resources,
    const CertifiedMappingTable &mapping_table,
    const CoreSvdBackendRegistry &backend_registry) {
  const auto evaluation =
      EvaluateFactorizationResources(problem, resources, mapping_table);
  std::vector<CoreSvdPlanningCandidate> candidates;
  candidates.reserve(evaluation.candidates().size());

  std::optional<SelectionKey> selected_key;
  std::optional<std::size_t> selected_index;

  for (const auto &resource : evaluation.candidates()) {
    const auto *found = backend_registry.Find(
        resource.request().mapping_id(), resource.request().layout_version());
    std::optional<CoreSvdBackendCapability> capability;
    if (found != nullptr) capability.emplace(*found);

    bool executable = false;
    auto rejection_code = CoreSvdPlanningRejectionCode::kNone;
    std::string rejection_detail;
    if (!resource.model_feasible()) {
      rejection_code = CoreSvdPlanningRejectionCode::kResourceRejected;
      rejection_detail = resource.rejection_detail();
    } else if (found == nullptr) {
      rejection_code = CoreSvdPlanningRejectionCode::kCapabilityMissing;
      rejection_detail = "certified mapping has no backend capability";
    } else if (found->readiness() !=
               CoreSvdBackendReadiness::kPlatformVerified) {
      rejection_code = CoreSvdPlanningRejectionCode::kBackendNotVerified;
      rejection_detail = "backend capability is not platform verified";
    } else {
      executable = true;
    }

    const CoreSvdPlanningCandidate candidate(
        resource, capability, executable, rejection_code,
        std::move(rejection_detail));
    candidates.push_back(candidate);

    if (!executable) continue;
    const auto key = CandidateSelectionKey(candidate);
    if (!selected_key || key < *selected_key) {
      selected_key = key;
      selected_index = resource.enumeration_index();
    }
  }

  return CoreSvdPlan(
      problem, evaluation.inventory_version(),
      evaluation.inventory_fingerprint(), evaluation.allocation_version(),
      evaluation.mapping_table_version(), evaluation.score_unit(),
      backend_registry.version(), std::move(candidates), selected_index);
}

std::optional<std::size_t> BestExecutableCoreSvdCandidateIndex(
    const CoreSvdPlan &plan, CoreSvdPlacement placement) {
  std::optional<SelectionKey> selected_key;
  std::optional<std::size_t> selected_index;
  for (const auto &candidate : plan.candidates()) {
    const auto *capability = candidate.capability();
    if (!candidate.executable() || capability == nullptr ||
        capability->placement() != placement) {
      continue;
    }
    const auto key = CandidateSelectionKey(candidate);
    if (!selected_key || key < *selected_key) {
      selected_key = key;
      selected_index = candidate.resource().enumeration_index();
    }
  }
  return selected_index;
}

CoreSvdPlan BindCoreSvdCandidate(const CoreSvdPlan &plan,
                                 std::size_t canonical_enumeration_index) {
  if (canonical_enumeration_index >= plan.candidates_.size()) {
    throw sam::local::LocalInputError(
        "core SVD candidate index is outside the canonical plan");
  }
  const auto &candidate = plan.candidates_[canonical_enumeration_index];
  if (candidate.resource().enumeration_index() !=
      canonical_enumeration_index) {
    throw sam::local::LocalInputError(
        "core SVD candidate index is not canonical for this plan");
  }
  if (!candidate.executable() || candidate.capability() == nullptr) {
    throw sam::local::LocalInputError(
        "core SVD candidate is not executable");
  }
  return CoreSvdPlan(
      plan.problem_, plan.inventory_version_, plan.inventory_fingerprint_,
      plan.allocation_version_, plan.mapping_table_version_, plan.score_unit_,
      plan.registry_version_, plan.candidates_, canonical_enumeration_index);
}

std::string DescribeCoreSvdPlan(const CoreSvdPlan &plan) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "schema=sam.resource.core-svd-plan.v1;\n"
         << "inventory_version=";
  AppendOpaque(output, plan.inventory_version_);
  output << ";\ninventory_fingerprint=" << plan.inventory_fingerprint_
         << ";\nallocation_version=";
  AppendOpaque(output, plan.allocation_version_);
  output << ";\nmapping_table_version=";
  AppendOpaque(output, plan.mapping_table_version_);
  output << ";\nscore_unit=";
  AppendOpaque(output, plan.score_unit_);
  output << ";\nregistry_version=";
  AppendOpaque(output, plan.registry_version_);
  output << ";\nproblem=" << plan.problem_.rows() << ','
         << plan.problem_.columns() << ',' << plan.problem_.dmax() << ','
         << plan.problem_.rank_upper_bound() << ";\ncandidates="
         << plan.candidates_.size() << ";\nselected=";
  if (plan.selected_index_) {
    output << *plan.selected_index_;
  } else {
    output << "none";
  }
  output << ";\n";

  for (const auto &candidate : plan.candidates_) {
    const auto &resource = candidate.resource();
    const auto *capability = candidate.capability();
    output << "candidate{enumeration_index=" << resource.enumeration_index()
           << ";model_feasible=" << (resource.model_feasible() ? 1 : 0)
           << ";capability_present=" << (capability != nullptr ? 1 : 0)
           << ";backend_id=";
    AppendOpaque(output,
                 capability == nullptr ? std::string() :
                                         capability->backend_id());
    output << ";mapping_id=";
    AppendOpaque(output, resource.request().mapping_id());
    output << ";layout_version=";
    AppendOpaque(output, resource.request().layout_version());
    output << ";readiness=";
    if (capability == nullptr) {
      output << "absent";
    } else {
      output << ReadinessOrdinal(capability->readiness());
    }
    output << ";placement=";
    if (capability == nullptr) {
      output << "absent";
    } else {
      output << PlacementOrdinal(capability->placement());
    }
    output << ";executable=" << (candidate.executable() ? 1 : 0)
           << ";rejection_code="
           << RejectionOrdinal(candidate.rejection_code())
           << ";rejection_detail=";
    AppendOpaque(output, candidate.rejection_detail());
    output << ";cost=";
    const auto *cost = resource.estimate().cost();
    if (cost == nullptr) {
      output << "absent";
    } else {
      output << cost->total_cost_ticks();
    }
    output << ";peak=";
    const auto peak = resource.max_per_rank_peak_bytes();
    if (peak) {
      output << *peak;
    } else {
      output << "absent";
    }
    output << ";communication=";
    const auto communication =
        resource.estimate().total_communication_bytes();
    if (communication) {
      output << *communication;
    } else {
      output << "absent";
    }
    output << ";active_ranks=" << resource.request().active_ranks()
           << ";}\n";
  }
  return output.str();
}

}  // namespace sam::resource
