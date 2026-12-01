#include "resource/factorization_resource_planner.h"

#include "local/local_errors.h"

#include <algorithm>
#include <iomanip>
#include <locale>
#include <sstream>
#include <tuple>
#include <utility>

namespace sam::resource {
namespace {

std::size_t MethodOrder(sam::local::ExactFactorizationMethod method) {
  switch (method) {
    case sam::local::ExactFactorizationMethod::kDirectSvd:
      return 0;
    case sam::local::ExactFactorizationMethod::kQrCoreSvd:
      return 1;
    case sam::local::ExactFactorizationMethod::kLqCoreSvd:
      return 2;
  }
  throw sam::local::InternalFault(
      "certified resource candidate has unknown factorization method");
}

std::size_t TierOrder(MemoryTier tier) {
  switch (tier) {
    case MemoryTier::kHbm:
      return 0;
    case MemoryTier::kDdr:
      return 1;
  }
  throw sam::local::InternalFault(
      "certified resource candidate has unknown memory tier");
}

std::size_t PhaseOrder(FactorizationPhase phase) {
  switch (phase) {
    case FactorizationPhase::kDirectSvd:
      return 0;
    case FactorizationPhase::kQr:
      return 1;
    case FactorizationPhase::kLq:
      return 2;
    case FactorizationPhase::kCoreSvd:
      return 3;
    case FactorizationPhase::kBackTransform:
      return 4;
  }
  throw sam::local::InternalFault(
      "certified resource candidate has unknown factorization phase");
}

std::size_t SupportOrder(MappingSupport support) {
  switch (support) {
    case MappingSupport::kCertified:
      return 0;
    case MappingSupport::kUnsupported:
      return 1;
  }
  throw sam::local::InternalFault(
      "certified resource candidate has unknown mapping support");
}

std::size_t ProvenanceOrder(MappingEstimateProvenance provenance) {
  switch (provenance) {
    case MappingEstimateProvenance::kBackendQuery:
      return 0;
    case MappingEstimateProvenance::kVersionedHardUpperBound:
      return 1;
    case MappingEstimateProvenance::kTestFixture:
      return 2;
  }
  throw sam::local::InternalFault(
      "certified resource candidate has unknown estimate provenance");
}

std::size_t ResourceRejectionOrder(ResourceRejectionCode code) {
  switch (code) {
    case ResourceRejectionCode::kNone:
      return 0;
    case ResourceRejectionCode::kRankLimit:
      return 1;
    case ResourceRejectionCode::kGridOverrideMismatch:
      return 2;
    case ResourceRejectionCode::kThreadLimit:
      return 3;
    case ResourceRejectionCode::kMemoryTierUnavailable:
      return 4;
    case ResourceRejectionCode::kMappingUnsupported:
      return 5;
    case ResourceRejectionCode::kPerRankMemoryLimit:
      return 6;
  }
  throw sam::local::InternalFault(
      "resource candidate has unknown rejection code");
}

void AppendOpaque(std::ostringstream &output, const std::string &bytes) {
  output << bytes.size() << ':';
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void AppendOptionalSize(std::ostringstream &output,
                        std::optional<std::size_t> value) {
  if (value) {
    output << *value;
  } else {
    output << "absent";
  }
}

void AppendCandidate(std::ostringstream &output,
                     const FactorizationResourceCandidate &candidate) {
  const auto &request = candidate.request();
  const auto grid = request.process_grid();
  output << "candidate{enumeration_index=" << candidate.enumeration_index()
         << ";model_feasible=" << (candidate.model_feasible() ? 1 : 0)
         << ";rejection_code="
         << ResourceRejectionOrder(candidate.rejection_code())
         << ";rejection_detail=";
  AppendOpaque(output, candidate.rejection_detail());
  output << ";max_per_rank_peak_bytes=";
  AppendOptionalSize(output, candidate.max_per_rank_peak_bytes());
  output << ";method=" << MethodOrder(request.method())
         << ";active_ranks=" << request.active_ranks()
         << ";grid=" << grid[0] << ',' << grid[1]
         << ";tier=" << TierOrder(request.memory_tier())
         << ";mapping_id=";
  AppendOpaque(output, request.mapping_id());
  output << ";layout_version=";
  AppendOpaque(output, request.layout_version());
  output << ";phases=" << request.thread_plan().phases().size() << ':';
  for (std::size_t index = 0;
       index < request.thread_plan().phases().size(); ++index) {
    if (index != 0) output << ',';
    const auto &phase = request.thread_plan().phases()[index];
    output << '(' << PhaseOrder(phase.phase) << ',' << phase.executor_threads
           << ',' << phase.blas_threads << ')';
  }
  const auto &estimate = candidate.estimate();
  output << ";estimate_support=" << SupportOrder(estimate.support())
         << ";estimate_provenance="
         << ProvenanceOrder(estimate.provenance())
         << ";estimate_total_cost_ticks=";
  if (const auto *cost = estimate.cost()) {
    output << cost->total_cost_ticks();
  } else {
    output << "absent";
  }
  output << ";estimate_total_communication_bytes=";
  AppendOptionalSize(output, estimate.total_communication_bytes());
  output << ";}\n";
}

}  // namespace

FactorizationResourceCandidate::FactorizationResourceCandidate(
    const FactorizationMappingEstimate &estimate, bool model_feasible,
    ResourceRejectionCode rejection_code, std::string rejection_detail,
    std::optional<std::size_t> max_per_rank_peak_bytes,
    std::size_t enumeration_index)
    : estimate_(estimate),
      model_feasible_(model_feasible),
      rejection_code_(rejection_code),
      rejection_detail_(std::move(rejection_detail)),
      max_per_rank_peak_bytes_(max_per_rank_peak_bytes),
      enumeration_index_(enumeration_index) {}

const FactorizationMappingRequest &FactorizationResourceCandidate::request()
    const noexcept {
  return estimate_.request();
}
bool FactorizationResourceCandidate::model_feasible() const noexcept {
  return model_feasible_;
}
ResourceRejectionCode FactorizationResourceCandidate::rejection_code()
    const noexcept {
  return rejection_code_;
}
const std::string &FactorizationResourceCandidate::rejection_detail()
    const noexcept {
  return rejection_detail_;
}
const FactorizationMappingEstimate &FactorizationResourceCandidate::estimate()
    const noexcept {
  return estimate_;
}
std::optional<std::size_t>
FactorizationResourceCandidate::max_per_rank_peak_bytes() const noexcept {
  return max_per_rank_peak_bytes_;
}
std::size_t FactorizationResourceCandidate::enumeration_index()
    const noexcept {
  return enumeration_index_;
}

FactorizationResourceEvaluation::FactorizationResourceEvaluation(
    sam::local::FactorizationProblem problem,
    std::string inventory_version, std::uint64_t inventory_fingerprint,
    std::string allocation_version, std::string mapping_table_version,
    std::string score_unit,
    std::vector<FactorizationResourceCandidate> candidates,
    std::optional<std::size_t> selected_index)
    : problem_(std::move(problem)),
      inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocation_version_(std::move(allocation_version)),
      mapping_table_version_(std::move(mapping_table_version)),
      score_unit_(std::move(score_unit)),
      candidates_(std::move(candidates)),
      selected_index_(selected_index) {}

const sam::local::FactorizationProblem &
FactorizationResourceEvaluation::problem() const noexcept {
  return problem_;
}
const std::string &FactorizationResourceEvaluation::inventory_version()
    const noexcept {
  return inventory_version_;
}
std::uint64_t FactorizationResourceEvaluation::inventory_fingerprint()
    const noexcept {
  return inventory_fingerprint_;
}
const std::string &FactorizationResourceEvaluation::allocation_version()
    const noexcept {
  return allocation_version_;
}
const std::string &FactorizationResourceEvaluation::mapping_table_version()
    const noexcept {
  return mapping_table_version_;
}
const std::string &FactorizationResourceEvaluation::score_unit()
    const noexcept {
  return score_unit_;
}
const std::vector<FactorizationResourceCandidate> &
FactorizationResourceEvaluation::candidates() const noexcept {
  return candidates_;
}
std::optional<std::size_t>
FactorizationResourceEvaluation::selected_index() const noexcept {
  return selected_index_;
}

FactorizationResourceEvaluation EvaluateFactorizationResources(
    const sam::local::FactorizationProblem &problem,
    const ResourceEnvelope &resources,
    const CertifiedMappingTable &mapping_table) {
  auto records = mapping_table.RecordsFor(problem);
  if (records.size() > kMaxCertifiedMappingRecords) {
    throw sam::local::InternalFault(
        "certified mapping table returned too many matching records");
  }

  std::vector<FactorizationResourceCandidate> candidates;
  candidates.reserve(records.size());
  using SelectionKey =
      std::tuple<std::uint64_t, std::size_t, std::size_t, std::size_t,
                 std::size_t>;
  std::optional<SelectionKey> best_key;
  std::optional<std::size_t> selected_index;
  for (std::size_t index = 0; index < records.size(); ++index) {
    const auto &estimate = records[index];
    std::optional<std::size_t> peak;
    if (!estimate.per_rank_memory().empty()) {
      peak = 0;
      for (const auto &memory : estimate.per_rank_memory()) {
        peak = std::max(*peak, memory.peak_live_bytes());
      }
    }

    ResourceRejectionCode rejection_code = ResourceRejectionCode::kNone;
    std::string rejection_detail;
    const auto &request = estimate.request();
    if (request.active_ranks() > resources.active_rank_cap()) {
      rejection_code = ResourceRejectionCode::kRankLimit;
      rejection_detail = "active ranks exceed resolved limit";
    } else if (resources.process_grid().has_value() &&
               request.process_grid() != *resources.process_grid()) {
      rejection_code = ResourceRejectionCode::kGridOverrideMismatch;
      rejection_detail =
          "process grid differs from resolved override";
    } else {
      try {
        ValidateThreadPlanFits(request.thread_plan(), resources);
      } catch (const sam::local::ResourceLimit &) {
        rejection_code = ResourceRejectionCode::kThreadLimit;
        rejection_detail = "thread plan exceeds resolved limits";
      }
    }

    const auto tier_quota = request.memory_tier() == MemoryTier::kHbm
                                ? resources.hbm_bytes_per_rank()
                                : resources.ddr_bytes_per_rank();
    if (rejection_code == ResourceRejectionCode::kNone && tier_quota == 0) {
      rejection_code = ResourceRejectionCode::kMemoryTierUnavailable;
      rejection_detail = "requested memory tier is unavailable";
    }
    if (rejection_code == ResourceRejectionCode::kNone &&
        estimate.support() == MappingSupport::kUnsupported) {
      rejection_code = ResourceRejectionCode::kMappingUnsupported;
      rejection_detail = "mapping is explicitly unsupported";
    }
    if (rejection_code == ResourceRejectionCode::kNone &&
        *peak > tier_quota) {
      rejection_code = ResourceRejectionCode::kPerRankMemoryLimit;
      rejection_detail =
          "per-rank peak exceeds resolved memory limit";
    }

    const bool model_feasible =
        rejection_code == ResourceRejectionCode::kNone;
    FactorizationResourceCandidate candidate(
        estimate, model_feasible, rejection_code, std::move(rejection_detail),
        peak, index);
    if (model_feasible) {
      const SelectionKey key{
          candidate.estimate().cost()->total_cost_ticks(),
          *candidate.max_per_rank_peak_bytes(),
          *candidate.estimate().total_communication_bytes(),
          candidate.request().active_ranks(), candidate.enumeration_index()};
      if (!best_key || key < *best_key) {
        best_key = key;
        selected_index = index;
      }
    }
    candidates.push_back(candidate);
  }
  return FactorizationResourceEvaluation(
      problem, resources.inventory_version(), resources.inventory_fingerprint(),
      resources.allocation_version(), mapping_table.version(),
      mapping_table.score_unit(), std::move(candidates), selected_index);
}

FactorizationResourceCandidate RequireSelectedCandidate(
    const FactorizationResourceEvaluation &evaluation) {
  if (!evaluation.selected_index()) {
    std::ostringstream detail;
    detail.imbue(std::locale::classic());
    detail << "no model-feasible factorization resource candidate: "
           << "inventory_version=" << evaluation.inventory_version()
           << ",inventory_fingerprint="
           << evaluation.inventory_fingerprint()
           << ",allocation_version=" << evaluation.allocation_version()
           << ",mapping_table_version="
           << evaluation.mapping_table_version()
           << ",score_unit=" << evaluation.score_unit()
           << ",rows=" << evaluation.problem().rows()
           << ",columns=" << evaluation.problem().columns()
           << ",dmax=" << evaluation.problem().dmax()
           << ",rank_upper_bound="
           << evaluation.problem().rank_upper_bound()
           << ",candidates=" << evaluation.candidates().size();
    throw sam::local::ResourceLimit(detail.str());
  }
  return evaluation.candidates().at(*evaluation.selected_index());
}

std::string DescribeFactorizationResourceEvaluation(
    const FactorizationResourceEvaluation &evaluation) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "schema=sam.resource.factorization-resource-evaluation.v1;\n"
         << "inventory_version=";
  AppendOpaque(output, evaluation.inventory_version());
  output << ";\ninventory_fingerprint=" << std::hex << std::nouppercase
         << std::setw(16) << std::setfill('0')
         << evaluation.inventory_fingerprint() << std::dec
         << std::setfill(' ') << ";\nallocation_version=";
  AppendOpaque(output, evaluation.allocation_version());
  output << ";\nmapping_table_version=";
  AppendOpaque(output, evaluation.mapping_table_version());
  output << ";\nscore_unit=";
  AppendOpaque(output, evaluation.score_unit());
  output << ";\nproblem=" << evaluation.problem().rows() << ','
         << evaluation.problem().columns() << ','
         << evaluation.problem().dmax() << ','
         << evaluation.problem().rank_upper_bound()
         << ";\ncandidates=" << evaluation.candidates().size()
         << ";\nselected=";
  if (evaluation.selected_index()) {
    output << *evaluation.selected_index();
  } else {
    output << "none";
  }
  output << ";\n";
  for (const auto &candidate : evaluation.candidates()) {
    AppendCandidate(output, candidate);
  }
  return output.str();
}

}  // namespace sam::resource
