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

}  // namespace sam::resource
