#include "resource/factorization_mapping_estimator.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "resource/checked_arithmetic.h"

#include <algorithm>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <utility>

namespace sam::resource {
namespace {

int MethodOrder(sam::local::ExactFactorizationMethod method) {
  switch (method) {
    case sam::local::ExactFactorizationMethod::kDirectSvd:
      return 0;
    case sam::local::ExactFactorizationMethod::kQrCoreSvd:
      return 1;
    case sam::local::ExactFactorizationMethod::kLqCoreSvd:
      return 2;
  }
  throw sam::local::LocalInputError("unknown exact factorization method");
}

int TierOrder(MemoryTier tier) {
  switch (tier) {
    case MemoryTier::kHbm:
      return 0;
    case MemoryTier::kDdr:
      return 1;
  }
  throw sam::local::LocalInputError("unknown mapping memory tier");
}

int PhaseOrder(FactorizationPhase phase) {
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
  throw sam::local::LocalInputError("unknown factorization phase");
}

int SupportOrder(MappingSupport support) {
  switch (support) {
    case MappingSupport::kCertified:
      return 0;
    case MappingSupport::kUnsupported:
      return 1;
  }
  throw sam::local::LocalInputError("unknown mapping support");
}

int RejectionOrder(MappingRejectionCode code) {
  switch (code) {
    case MappingRejectionCode::kNone:
      return 0;
    case MappingRejectionCode::kBackendUnsupported:
      return 1;
    case MappingRejectionCode::kInvalidGrid:
      return 2;
    case MappingRejectionCode::kInvalidThreadPlan:
      return 3;
    case MappingRejectionCode::kInvalidMemoryTier:
      return 4;
  }
  throw sam::local::LocalInputError("unknown mapping rejection code");
}

int ProvenanceOrder(MappingEstimateProvenance provenance) {
  switch (provenance) {
    case MappingEstimateProvenance::kBackendQuery:
      return 0;
    case MappingEstimateProvenance::kVersionedHardUpperBound:
      return 1;
    case MappingEstimateProvenance::kTestFixture:
      return 2;
  }
  throw sam::local::LocalInputError("unknown mapping estimate provenance");
}

class MappingCapacityPreflight {
 public:
  explicit MappingCapacityPreflight(std::size_t record_count) {
    if (record_count > kMaxCertifiedMappingRecords) {
      throw sam::local::ResourceLimit(
          "certified mapping record count exceeds limit");
    }
  }

  void AddLogicalRankEntries(std::size_t count) {
    AddBounded(count, kMaxCertifiedMappingLogicalRankEntries,
               "certified mapping logical-rank entry count", &entries_);
  }

  void AddOpaqueStringBytes(std::size_t count) {
    AddBounded(count, kMaxCertifiedMappingOpaqueStringBytes,
               "certified mapping opaque string byte count", &opaque_bytes_);
  }

 private:
  static void AddBounded(std::size_t value, std::size_t limit,
                         const char *name, std::size_t *total) {
    if (value > std::numeric_limits<std::size_t>::max() - *total) {
      throw sam::local::ResourceLimit(std::string(name) + " overflows size_t");
    }
    *total += value;
    if (*total > limit) {
      throw sam::local::ResourceLimit(std::string(name) + " exceeds limit");
    }
  }

  std::size_t entries_ = 0;
  std::size_t opaque_bytes_ = 0;
};

template <typename T>
int CompareValues(const T &left, const T &right) {
  if (left < right) return -1;
  if (right < left) return 1;
  return 0;
}

int CompareOpaqueBytes(const std::string &left, const std::string &right) {
  const std::size_t common = std::min(left.size(), right.size());
  for (std::size_t i = 0; i < common; ++i) {
    const auto left_byte = static_cast<unsigned char>(left[i]);
    const auto right_byte = static_cast<unsigned char>(right[i]);
    if (left_byte < right_byte) return -1;
    if (right_byte < left_byte) return 1;
  }
  return CompareValues(left.size(), right.size());
}

void ValidateMappingRequestFields(
    const sam::local::FactorizationProblem &problem,
    sam::local::ExactFactorizationMethod method,
    std::size_t active_ranks,
    const std::array<std::size_t, 2> &process_grid,
    MemoryTier memory_tier,
    const FactorizationThreadPlan &thread_plan,
    const std::string &mapping_id,
    const std::string &layout_version) {
  ValidateFactorizationThreadPlanStructure(thread_plan);
  MethodOrder(method);
  TierOrder(memory_tier);
  const auto legal_methods = sam::local::EnumerateShapeLegalMethods(problem);
  if (std::find(legal_methods.begin(), legal_methods.end(), method) ==
      legal_methods.end()) {
    throw sam::local::LocalInputError(
        "factorization method is illegal for the matrix shape");
  }
  if (active_ranks == 0 || process_grid[0] == 0 || process_grid[1] == 0) {
    throw sam::local::LocalInputError(
        "mapping rank count and process-grid dimensions must be positive");
  }
  if (sam::local::CheckedMultiply({process_grid[0], process_grid[1]}) !=
      active_ranks) {
    throw sam::local::LocalInputError(
        "mapping process-grid product must equal active ranks");
  }
  if (thread_plan.method() != method) {
    throw sam::local::LocalInputError(
        "mapping method and thread-plan method differ");
  }
  if (mapping_id.empty() || layout_version.empty()) {
    throw sam::local::LocalInputError(
        "mapping and layout identifiers must be non-empty");
  }
}

void ValidateMappingRequestFields(const FactorizationMappingRequest &request) {
  ValidateMappingRequestFields(
      request.problem(), request.method(), request.active_ranks(),
      request.process_grid(), request.memory_tier(), request.thread_plan(),
      request.mapping_id(), request.layout_version());
}

void ValidateRecordContract(const MappingRecordInput &record) {
  SupportOrder(record.support);
  RejectionOrder(record.rejection_code);
  ProvenanceOrder(record.provenance);
  const bool has_memory = record.per_rank_memory.has_value();
  const bool has_cost = record.cost.has_value();
  const bool has_messages = record.total_communication_messages.has_value();
  const bool has_bytes = record.total_communication_bytes.has_value();
  if (record.support == MappingSupport::kCertified) {
    if (record.rejection_code != MappingRejectionCode::kNone ||
        !record.rejection_detail.empty() || !has_memory || !has_cost ||
        !has_messages || !has_bytes) {
      throw sam::local::LocalInputError(
          "certified mapping record has an inconsistent result contract");
    }
    if (record.per_rank_memory->size() != record.request.active_ranks()) {
      throw sam::local::LocalInputError(
          "certified mapping memory count must equal active ranks");
    }
    return;
  }
  if (record.rejection_code == MappingRejectionCode::kNone ||
      record.rejection_detail.empty() || has_memory || has_cost ||
      has_messages || has_bytes) {
    throw sam::local::LocalInputError(
        "unsupported mapping record has an inconsistent rejection contract");
  }
}

int CompareRequests(const FactorizationMappingRequest &left,
                    const FactorizationMappingRequest &right) {
  const auto &left_problem = left.problem();
  const auto &right_problem = right.problem();
  int result = CompareValues(left_problem.rows(), right_problem.rows());
  if (result != 0) return result;
  result = CompareValues(left_problem.columns(), right_problem.columns());
  if (result != 0) return result;
  result = CompareValues(left_problem.dmax(), right_problem.dmax());
  if (result != 0) return result;
  result = CompareValues(left_problem.rank_upper_bound(),
                         right_problem.rank_upper_bound());
  if (result != 0) return result;
  result = CompareValues(MethodOrder(left.method()), MethodOrder(right.method()));
  if (result != 0) return result;
  result = CompareValues(left.active_ranks(), right.active_ranks());
  if (result != 0) return result;
  const auto left_grid = left.process_grid();
  const auto right_grid = right.process_grid();
  result = CompareValues(left_grid[0], right_grid[0]);
  if (result != 0) return result;
  result = CompareValues(left_grid[1], right_grid[1]);
  if (result != 0) return result;
  result = CompareValues(TierOrder(left.memory_tier()),
                         TierOrder(right.memory_tier()));
  if (result != 0) return result;
  result = CompareOpaqueBytes(left.mapping_id(), right.mapping_id());
  if (result != 0) return result;
  result = CompareOpaqueBytes(left.layout_version(), right.layout_version());
  if (result != 0) return result;
  const auto &left_phases = left.thread_plan().phases();
  const auto &right_phases = right.thread_plan().phases();
  const std::size_t common = std::min(left_phases.size(), right_phases.size());
  for (std::size_t i = 0; i < common; ++i) {
    result = CompareValues(PhaseOrder(left_phases[i].phase),
                           PhaseOrder(right_phases[i].phase));
    if (result != 0) return result;
    result = CompareValues(left_phases[i].executor_threads,
                           right_phases[i].executor_threads);
    if (result != 0) return result;
    result = CompareValues(left_phases[i].blas_threads,
                           right_phases[i].blas_threads);
    if (result != 0) return result;
  }
  return CompareValues(left_phases.size(), right_phases.size());
}

bool SameProblem(const sam::local::FactorizationProblem &left,
                 const sam::local::FactorizationProblem &right) {
  return left.rows() == right.rows() &&
         left.columns() == right.columns() &&
         left.dmax() == right.dmax() &&
         left.rank_upper_bound() == right.rank_upper_bound();
}

void AppendOpaque(std::ostringstream &output, const std::string &bytes) {
  output << bytes.size() << ':';
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void AppendRecord(std::ostringstream &output,
                  const FactorizationMappingEstimate &record) {
  const auto &request = record.request();
  const auto &problem = request.problem();
  const auto grid = request.process_grid();
  output << "record{problem=" << problem.rows() << ',' << problem.columns()
         << ',' << problem.dmax() << ',' << problem.rank_upper_bound()
         << ";method=" << MethodOrder(request.method())
         << ";active_ranks=" << request.active_ranks()
         << ";grid=" << grid[0] << ',' << grid[1]
         << ";tier=" << TierOrder(request.memory_tier())
         << ";mapping_id=";
  AppendOpaque(output, request.mapping_id());
  output << ";layout_version=";
  AppendOpaque(output, request.layout_version());
  output << ";phases=" << request.thread_plan().phases().size() << ':';
  for (std::size_t i = 0; i < request.thread_plan().phases().size(); ++i) {
    if (i != 0) output << ',';
    const auto &phase = request.thread_plan().phases()[i];
    output << '(' << PhaseOrder(phase.phase) << ',' << phase.executor_threads
           << ',' << phase.blas_threads << ')';
  }
  output << ";support=" << SupportOrder(record.support())
         << ";rejection_code=" << RejectionOrder(record.rejection_code())
         << ";rejection_detail=";
  AppendOpaque(output, record.rejection_detail());
  output << ";provenance=" << ProvenanceOrder(record.provenance());
  if (record.support() == MappingSupport::kUnsupported) {
    output << ";per_rank_memory=absent;cost=absent;"
              "total_communication_messages=absent;"
              "total_communication_bytes=absent;}\n";
    return;
  }
  output << ";per_rank_memory=" << record.per_rank_memory().size() << ":[";
  for (std::size_t i = 0; i < record.per_rank_memory().size(); ++i) {
    if (i != 0) output << ',';
    const auto &memory = record.per_rank_memory()[i];
    output << '(' << memory.input_resident_bytes() << ','
           << memory.output_resident_bytes() << ','
           << memory.factorization_workspace_bytes() << ','
           << memory.replicated_bytes() << ','
           << memory.communication_send_bytes() << ','
           << memory.communication_receive_bytes() << ','
           << memory.rollback_commit_bytes() << ','
           << memory.peak_live_bytes() << ')';
  }
  const auto *cost = record.cost();
  output << "];cost=(" << cost->compute_ticks() << ','
         << cost->communication_ticks() << ',' << cost->memory_tier_ticks()
         << ',' << cost->orchestration_ticks() << ','
         << cost->total_cost_ticks() << ")"
         << ";total_communication_messages="
         << *record.total_communication_messages()
         << ";total_communication_bytes="
         << *record.total_communication_bytes() << ";}\n";
}

}  // namespace

PerRankMemoryBreakdown::PerRankMemoryBreakdown(
    std::size_t input_resident_bytes,
    std::size_t output_resident_bytes,
    std::size_t factorization_workspace_bytes,
    std::size_t replicated_bytes,
    std::size_t communication_send_bytes,
    std::size_t communication_receive_bytes,
    std::size_t rollback_commit_bytes,
    std::size_t peak_live_bytes)
    : input_resident_bytes_(input_resident_bytes),
      output_resident_bytes_(output_resident_bytes),
      factorization_workspace_bytes_(factorization_workspace_bytes),
      replicated_bytes_(replicated_bytes),
      communication_send_bytes_(communication_send_bytes),
      communication_receive_bytes_(communication_receive_bytes),
      rollback_commit_bytes_(rollback_commit_bytes),
      peak_live_bytes_(peak_live_bytes) {}

std::size_t PerRankMemoryBreakdown::input_resident_bytes() const noexcept {
  return input_resident_bytes_;
}
std::size_t PerRankMemoryBreakdown::output_resident_bytes() const noexcept {
  return output_resident_bytes_;
}
std::size_t PerRankMemoryBreakdown::factorization_workspace_bytes()
    const noexcept {
  return factorization_workspace_bytes_;
}
std::size_t PerRankMemoryBreakdown::replicated_bytes() const noexcept {
  return replicated_bytes_;
}
std::size_t PerRankMemoryBreakdown::communication_send_bytes() const noexcept {
  return communication_send_bytes_;
}
std::size_t PerRankMemoryBreakdown::communication_receive_bytes()
    const noexcept {
  return communication_receive_bytes_;
}
std::size_t PerRankMemoryBreakdown::rollback_commit_bytes() const noexcept {
  return rollback_commit_bytes_;
}
std::size_t PerRankMemoryBreakdown::peak_live_bytes() const noexcept {
  return peak_live_bytes_;
}

IntegerCostBreakdown::IntegerCostBreakdown(
    std::uint64_t compute_ticks, std::uint64_t communication_ticks,
    std::uint64_t memory_tier_ticks, std::uint64_t orchestration_ticks,
    std::uint64_t total_cost_ticks)
    : compute_ticks_(compute_ticks),
      communication_ticks_(communication_ticks),
      memory_tier_ticks_(memory_tier_ticks),
      orchestration_ticks_(orchestration_ticks),
      total_cost_ticks_(total_cost_ticks) {}

std::uint64_t IntegerCostBreakdown::compute_ticks() const noexcept {
  return compute_ticks_;
}
std::uint64_t IntegerCostBreakdown::communication_ticks() const noexcept {
  return communication_ticks_;
}
std::uint64_t IntegerCostBreakdown::memory_tier_ticks() const noexcept {
  return memory_tier_ticks_;
}
std::uint64_t IntegerCostBreakdown::orchestration_ticks() const noexcept {
  return orchestration_ticks_;
}
std::uint64_t IntegerCostBreakdown::total_cost_ticks() const noexcept {
  return total_cost_ticks_;
}

FactorizationMappingRequest::FactorizationMappingRequest(
    sam::local::FactorizationProblem problem,
    sam::local::ExactFactorizationMethod method,
    std::size_t active_ranks,
    std::array<std::size_t, 2> process_grid,
    MemoryTier memory_tier,
    FactorizationThreadPlan thread_plan,
    std::string mapping_id,
    std::string layout_version)
    : problem_(std::move(problem)),
      method_(method),
      active_ranks_(active_ranks),
      process_grid_(process_grid),
      memory_tier_(memory_tier),
      thread_plan_(std::move(thread_plan)),
      mapping_id_(std::move(mapping_id)),
      layout_version_(std::move(layout_version)) {}

const sam::local::FactorizationProblem &FactorizationMappingRequest::problem()
    const noexcept {
  return problem_;
}
sam::local::ExactFactorizationMethod FactorizationMappingRequest::method()
    const noexcept {
  return method_;
}
std::size_t FactorizationMappingRequest::active_ranks() const noexcept {
  return active_ranks_;
}
std::array<std::size_t, 2> FactorizationMappingRequest::process_grid()
    const noexcept {
  return process_grid_;
}
MemoryTier FactorizationMappingRequest::memory_tier() const noexcept {
  return memory_tier_;
}
const FactorizationThreadPlan &FactorizationMappingRequest::thread_plan()
    const noexcept {
  return thread_plan_;
}
const std::string &FactorizationMappingRequest::mapping_id() const noexcept {
  return mapping_id_;
}
const std::string &FactorizationMappingRequest::layout_version()
    const noexcept {
  return layout_version_;
}

FactorizationMappingRequest BuildFactorizationMappingRequest(
    const sam::local::FactorizationProblem &problem,
    sam::local::ExactFactorizationMethod method,
    std::size_t active_ranks,
    std::array<std::size_t, 2> process_grid,
    MemoryTier memory_tier,
    const FactorizationThreadPlan &thread_plan,
    std::string mapping_id,
    std::string layout_version) {
  ValidateMappingRequestFields(
      problem, method, active_ranks, process_grid, memory_tier, thread_plan,
      mapping_id, layout_version);
  return FactorizationMappingRequest(
      problem, method, active_ranks, process_grid, memory_tier, thread_plan,
      std::move(mapping_id), std::move(layout_version));
}

FactorizationMappingEstimate::FactorizationMappingEstimate(
    FactorizationMappingRequest request,
    MappingSupport support,
    MappingRejectionCode rejection_code,
    std::string rejection_detail,
    MappingEstimateProvenance provenance,
    std::vector<PerRankMemoryBreakdown> per_rank_memory,
    std::optional<IntegerCostBreakdown> cost,
    std::optional<std::size_t> total_communication_messages,
    std::optional<std::size_t> total_communication_bytes)
    : request_(std::move(request)),
      support_(support),
      rejection_code_(rejection_code),
      rejection_detail_(std::move(rejection_detail)),
      provenance_(provenance),
      per_rank_memory_(std::move(per_rank_memory)),
      cost_(std::move(cost)),
      total_communication_messages_(total_communication_messages),
      total_communication_bytes_(total_communication_bytes) {}

const FactorizationMappingRequest &FactorizationMappingEstimate::request()
    const noexcept {
  return request_;
}
MappingSupport FactorizationMappingEstimate::support() const noexcept {
  return support_;
}
MappingRejectionCode FactorizationMappingEstimate::rejection_code()
    const noexcept {
  return rejection_code_;
}
const std::string &FactorizationMappingEstimate::rejection_detail()
    const noexcept {
  return rejection_detail_;
}
MappingEstimateProvenance FactorizationMappingEstimate::provenance()
    const noexcept {
  return provenance_;
}
const std::vector<PerRankMemoryBreakdown> &
FactorizationMappingEstimate::per_rank_memory() const noexcept {
  return per_rank_memory_;
}
const IntegerCostBreakdown *FactorizationMappingEstimate::cost()
    const noexcept {
  return cost_ ? &*cost_ : nullptr;
}
std::optional<std::size_t>
FactorizationMappingEstimate::total_communication_messages() const noexcept {
  return total_communication_messages_;
}
std::optional<std::size_t>
FactorizationMappingEstimate::total_communication_bytes() const noexcept {
  return total_communication_bytes_;
}

CertifiedMappingTable::CertifiedMappingTable(
    std::string version, std::string score_unit,
    std::vector<FactorizationMappingEstimate> records)
    : version_(std::move(version)),
      score_unit_(std::move(score_unit)),
      records_(std::move(records)) {}

const std::string &CertifiedMappingTable::version() const noexcept {
  return version_;
}
const std::string &CertifiedMappingTable::score_unit() const noexcept {
  return score_unit_;
}
const std::vector<FactorizationMappingEstimate> &
CertifiedMappingTable::records() const noexcept {
  return records_;
}

std::vector<FactorizationMappingEstimate> CertifiedMappingTable::RecordsFor(
    const sam::local::FactorizationProblem &problem) const {
  std::vector<FactorizationMappingEstimate> matches;
  for (const auto &record : records_) {
    const auto &candidate = record.request().problem();
    if (SameProblem(candidate, problem)) {
      matches.push_back(record);
    }
  }
  return matches;
}

CertifiedMappingTable BuildCertifiedMappingTable(
    std::string version, std::string score_unit,
    std::vector<MappingRecordInput> records) {
  MappingCapacityPreflight preflight(records.size());
  preflight.AddOpaqueStringBytes(version.size());
  preflight.AddOpaqueStringBytes(score_unit.size());
  for (const auto &record : records) {
    if (record.per_rank_memory) {
      preflight.AddLogicalRankEntries(record.per_rank_memory->size());
    }
    preflight.AddOpaqueStringBytes(record.request.mapping_id().size());
    preflight.AddOpaqueStringBytes(record.request.layout_version().size());
    preflight.AddOpaqueStringBytes(record.rejection_detail.size());
  }

  if (version.empty() || score_unit.empty()) {
    throw sam::local::LocalInputError(
        "mapping table version and score unit must be non-empty");
  }
  for (const auto &record : records) {
    ValidateMappingRequestFields(record.request);
    ValidateRecordContract(record);
  }

  std::vector<std::size_t> canonical_order(records.size());
  std::iota(canonical_order.begin(), canonical_order.end(), std::size_t{0});
  std::sort(canonical_order.begin(), canonical_order.end(),
            [&records](std::size_t left, std::size_t right) {
              return CompareRequests(records[left].request,
                                     records[right].request) < 0;
            });
  for (std::size_t i = 1; i < canonical_order.size(); ++i) {
    if (CompareRequests(records[canonical_order[i - 1]].request,
                        records[canonical_order[i]].request) == 0) {
      throw sam::local::LocalInputError(
          "duplicate exact certified mapping key");
    }
  }

  std::vector<FactorizationMappingEstimate> certified_records;
  certified_records.reserve(records.size());
  for (const std::size_t index : canonical_order) {
    auto &record = records[index];
    std::vector<PerRankMemoryBreakdown> per_rank_memory;
    std::optional<IntegerCostBreakdown> cost;
    if (record.support == MappingSupport::kCertified) {
      per_rank_memory.reserve(record.per_rank_memory->size());
      for (const auto &raw : *record.per_rank_memory) {
        const auto peak = sam::local::CheckedAdd(
            {raw.input_resident_bytes, raw.output_resident_bytes,
             raw.factorization_workspace_bytes, raw.replicated_bytes,
             raw.communication_send_bytes, raw.communication_receive_bytes,
             raw.rollback_commit_bytes});
        PerRankMemoryBreakdown memory(
            raw.input_resident_bytes, raw.output_resident_bytes,
            raw.factorization_workspace_bytes, raw.replicated_bytes,
            raw.communication_send_bytes, raw.communication_receive_bytes,
            raw.rollback_commit_bytes, peak);
        per_rank_memory.push_back(std::move(memory));
      }
      const auto total_cost = CheckedAddU64(
          {record.cost->compute_ticks, record.cost->communication_ticks,
           record.cost->memory_tier_ticks,
           record.cost->orchestration_ticks});
      IntegerCostBreakdown checked_cost(
          record.cost->compute_ticks, record.cost->communication_ticks,
          record.cost->memory_tier_ticks, record.cost->orchestration_ticks,
          total_cost);
      cost = std::move(checked_cost);
    }
    FactorizationMappingEstimate estimate(
        std::move(record.request), record.support, record.rejection_code,
        std::move(record.rejection_detail), record.provenance,
        std::move(per_rank_memory), std::move(cost),
        record.total_communication_messages, record.total_communication_bytes);
    certified_records.push_back(estimate);
  }
  return CertifiedMappingTable(std::move(version), std::move(score_unit),
                               std::move(certified_records));
}

std::string DescribeCertifiedMappingTable(
    const CertifiedMappingTable &table) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "schema=sam.resource.certified-mapping-table.v1;\nversion=";
  AppendOpaque(output, table.version());
  output << ";\nscore_unit=";
  AppendOpaque(output, table.score_unit());
  output << ";\nrecords=" << table.records().size() << ";\n";
  for (const auto &record : table.records()) AppendRecord(output, record);
  return output.str();
}

#ifdef SAM_FACTORIZATION_MAPPING_ESTIMATOR_TEST_HOOKS
namespace test_support {

void ValidateCertifiedMappingCapacityCounts(
    std::size_t record_count,
    std::initializer_list<std::size_t> logical_rank_entry_counts,
    std::initializer_list<std::size_t> opaque_string_byte_counts) {
  MappingCapacityPreflight preflight(record_count);
  for (const auto count : logical_rank_entry_counts) {
    preflight.AddLogicalRankEntries(count);
  }
  for (const auto count : opaque_string_byte_counts) {
    preflight.AddOpaqueStringBytes(count);
  }
}

}  // namespace test_support
#endif

}  // namespace sam::resource
