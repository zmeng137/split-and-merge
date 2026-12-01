#ifndef SAM_RESOURCE_FACTORIZATION_MAPPING_ESTIMATOR_H_
#define SAM_RESOURCE_FACTORIZATION_MAPPING_ESTIMATOR_H_

#include "local/factorization_method_catalog.h"
#include "resource/thread_mapping.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace sam::resource {

/// Memory capacity class used by one exact certified mapping.
enum class MemoryTier {
  /// High-bandwidth memory only.
  kHbm,
  /// Capacity DDR memory only.
  kDdr,
};

/// Whether a mapping key has a certified estimate or an explicit rejection.
enum class MappingSupport {
  /// The exact key has a complete certified upper-bound record.
  kCertified,
  /// The exact key is explicitly unsupported by the record producer.
  kUnsupported,
};

/// Stable reason codes for an unsupported exact mapping key.
enum class MappingRejectionCode {
  /// No rejection; valid only for certified records.
  kNone,
  /// The selected backend routine or variant is unsupported.
  kBackendUnsupported,
  /// The exact process grid is unsupported.
  kInvalidGrid,
  /// The exact phase-specific thread plan is unsupported.
  kInvalidThreadPlan,
  /// The exact memory tier is unsupported.
  kInvalidMemoryTier,
};

/// Provenance of one exact mapping estimate or rejection.
enum class MappingEstimateProvenance {
  /// Produced by a versioned backend workspace/cost query.
  kBackendQuery,
  /// Produced by a versioned conservative hard upper bound.
  kVersionedHardUpperBound,
  /// Produced only by a deterministic correctness-test fixture.
  kTestFixture,
};

/// Raw simultaneous-live memory classes for one logical rank, in bytes.
///
/// The caller supplies one record per logical rank in process-grid row-major
/// order. Opaque backend workspace is a per-rank field and must never be
/// divided by the active-rank count.
struct PerRankMemoryBreakdownInput {
  std::size_t input_resident_bytes;
  std::size_t output_resident_bytes;
  std::size_t factorization_workspace_bytes;
  std::size_t replicated_bytes;
  std::size_t communication_send_bytes;
  std::size_t communication_receive_bytes;
  std::size_t rollback_commit_bytes;
};

/// Raw deterministic integer cost components for one complete mapping.
struct IntegerCostBreakdownInput {
  std::uint64_t compute_ticks;
  std::uint64_t communication_ticks;
  std::uint64_t memory_tier_ticks;
  std::uint64_t orchestration_ticks;
};

struct MappingRecordInput;
class CertifiedMappingTable;

/// Immutable checked per-rank memory upper bound, in bytes.
///
/// The peak is the checked sum of all seven simultaneously-live fields. This
/// is a model-feasibility certificate, not proof of executable allocation.
class PerRankMemoryBreakdown {
 public:
  std::size_t input_resident_bytes() const noexcept;
  std::size_t output_resident_bytes() const noexcept;
  std::size_t factorization_workspace_bytes() const noexcept;
  std::size_t replicated_bytes() const noexcept;
  std::size_t communication_send_bytes() const noexcept;
  std::size_t communication_receive_bytes() const noexcept;
  std::size_t rollback_commit_bytes() const noexcept;
  std::size_t peak_live_bytes() const noexcept;

 private:
  PerRankMemoryBreakdown(
      std::size_t input_resident_bytes,
      std::size_t output_resident_bytes,
      std::size_t factorization_workspace_bytes,
      std::size_t replicated_bytes,
      std::size_t communication_send_bytes,
      std::size_t communication_receive_bytes,
      std::size_t rollback_commit_bytes,
      std::size_t peak_live_bytes);
  friend CertifiedMappingTable BuildCertifiedMappingTable(
      std::string, std::string, std::vector<MappingRecordInput>);

  std::size_t input_resident_bytes_;
  std::size_t output_resident_bytes_;
  std::size_t factorization_workspace_bytes_;
  std::size_t replicated_bytes_;
  std::size_t communication_send_bytes_;
  std::size_t communication_receive_bytes_;
  std::size_t rollback_commit_bytes_;
  std::size_t peak_live_bytes_;
};

/// Immutable checked integer cost for one complete mapping.
///
/// Cost ticks are opaque units named by the containing table's score unit.
class IntegerCostBreakdown {
 public:
  std::uint64_t compute_ticks() const noexcept;
  std::uint64_t communication_ticks() const noexcept;
  std::uint64_t memory_tier_ticks() const noexcept;
  std::uint64_t orchestration_ticks() const noexcept;
  std::uint64_t total_cost_ticks() const noexcept;

 private:
  IntegerCostBreakdown(
      std::uint64_t compute_ticks,
      std::uint64_t communication_ticks,
      std::uint64_t memory_tier_ticks,
      std::uint64_t orchestration_ticks,
      std::uint64_t total_cost_ticks);
  friend CertifiedMappingTable BuildCertifiedMappingTable(
      std::string, std::string, std::vector<MappingRecordInput>);

  std::uint64_t compute_ticks_;
  std::uint64_t communication_ticks_;
  std::uint64_t memory_tier_ticks_;
  std::uint64_t orchestration_ticks_;
  std::uint64_t total_cost_ticks_;
};

/// Hard defensive record-count limit checked before reserve or sort.
inline constexpr std::size_t kMaxCertifiedMappingRecords = 1'000'000;

/// Hard full-table limit on present raw logical-rank memory entries.
inline constexpr std::size_t kMaxCertifiedMappingLogicalRankEntries =
    1'000'000;

/// Hard full-table limit on opaque string payload bytes.
inline constexpr std::size_t kMaxCertifiedMappingOpaqueStringBytes =
    64ULL * 1024ULL * 1024ULL;

#ifdef SAM_FACTORIZATION_MAPPING_ESTIMATOR_TEST_HOOKS
namespace test_support {

/// Exercises the production capacity accumulator without allocating at caps.
///
/// This focused-test hook is absent from ordinary production declarations.
void ValidateCertifiedMappingCapacityCounts(
    std::size_t record_count,
    std::initializer_list<std::size_t> logical_rank_entry_counts,
    std::initializer_list<std::size_t> opaque_string_byte_counts);

}  // namespace test_support
#endif

/// Immutable exact key for one certified factorization mapping.
///
/// The key owns the full problem, method, grid, memory tier, thread plan, and
/// opaque mapping/layout identifiers. It does not perform a backend probe and
/// does not prove the mapping is executable.
class FactorizationMappingRequest {
 public:
  const sam::local::FactorizationProblem &problem() const noexcept;
  sam::local::ExactFactorizationMethod method() const noexcept;
  std::size_t active_ranks() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  MemoryTier memory_tier() const noexcept;
  const FactorizationThreadPlan &thread_plan() const noexcept;
  const std::string &mapping_id() const noexcept;
  const std::string &layout_version() const noexcept;

 private:
  FactorizationMappingRequest(
      sam::local::FactorizationProblem problem,
      sam::local::ExactFactorizationMethod method,
      std::size_t active_ranks,
      std::array<std::size_t, 2> process_grid,
      MemoryTier memory_tier,
      FactorizationThreadPlan thread_plan,
      std::string mapping_id,
      std::string layout_version);
  friend FactorizationMappingRequest BuildFactorizationMappingRequest(
      const sam::local::FactorizationProblem &,
      sam::local::ExactFactorizationMethod,
      std::size_t, std::array<std::size_t, 2>, MemoryTier,
      const FactorizationThreadPlan &, std::string, std::string);

  sam::local::FactorizationProblem problem_;
  sam::local::ExactFactorizationMethod method_;
  std::size_t active_ranks_;
  std::array<std::size_t, 2> process_grid_;
  MemoryTier memory_tier_;
  FactorizationThreadPlan thread_plan_;
  std::string mapping_id_;
  std::string layout_version_;
};

/// Validates and owns one exact mapping key.
///
/// @throws sam::local::LocalInputError for unknown enums, a shape-illegal
/// method, zero or inconsistent ranks/grid, mismatched thread-plan method, or
/// empty opaque identifiers.
/// @throws sam::local::ResourceLimit if the process-grid product overflows.
FactorizationMappingRequest BuildFactorizationMappingRequest(
    const sam::local::FactorizationProblem &problem,
    sam::local::ExactFactorizationMethod method,
    std::size_t active_ranks,
    std::array<std::size_t, 2> process_grid,
    MemoryTier memory_tier,
    const FactorizationThreadPlan &thread_plan,
    std::string mapping_id,
    std::string layout_version);

/// Raw input for one exact certified or unsupported mapping key.
struct MappingRecordInput {
  FactorizationMappingRequest request;
  MappingSupport support;
  MappingRejectionCode rejection_code;
  std::string rejection_detail;
  MappingEstimateProvenance provenance;
  std::optional<std::vector<PerRankMemoryBreakdownInput>> per_rank_memory;
  std::optional<IntegerCostBreakdownInput> cost;
  std::optional<std::size_t> total_communication_messages;
  std::optional<std::size_t> total_communication_bytes;
};

/// Immutable certified estimate or explicit unsupported result.
class FactorizationMappingEstimate {
 public:
  /// Copies a complete certified estimate without weakening its invariants.
  FactorizationMappingEstimate(const FactorizationMappingEstimate &) = default;
  FactorizationMappingEstimate &operator=(
      const FactorizationMappingEstimate &) = default;

  /// Certified estimates deliberately have no public moved-from state.
  FactorizationMappingEstimate(FactorizationMappingEstimate &&) = delete;
  FactorizationMappingEstimate &operator=(FactorizationMappingEstimate &&) =
      delete;

  const FactorizationMappingRequest &request() const noexcept;
  MappingSupport support() const noexcept;
  MappingRejectionCode rejection_code() const noexcept;
  const std::string &rejection_detail() const noexcept;
  MappingEstimateProvenance provenance() const noexcept;
  const std::vector<PerRankMemoryBreakdown> &per_rank_memory() const noexcept;
  const IntegerCostBreakdown *cost() const noexcept;
  std::optional<std::size_t> total_communication_messages() const noexcept;
  std::optional<std::size_t> total_communication_bytes() const noexcept;

 private:
  FactorizationMappingEstimate(
      FactorizationMappingRequest request,
      MappingSupport support,
      MappingRejectionCode rejection_code,
      std::string rejection_detail,
      MappingEstimateProvenance provenance,
      std::vector<PerRankMemoryBreakdown> per_rank_memory,
      std::optional<IntegerCostBreakdown> cost,
      std::optional<std::size_t> total_communication_messages,
      std::optional<std::size_t> total_communication_bytes);
  friend CertifiedMappingTable BuildCertifiedMappingTable(
      std::string, std::string, std::vector<MappingRecordInput>);

  FactorizationMappingRequest request_;
  MappingSupport support_;
  MappingRejectionCode rejection_code_;
  std::string rejection_detail_;
  MappingEstimateProvenance provenance_;
  std::vector<PerRankMemoryBreakdown> per_rank_memory_;
  std::optional<IntegerCostBreakdown> cost_;
  std::optional<std::size_t> total_communication_messages_;
  std::optional<std::size_t> total_communication_bytes_;
};

/// Immutable canonical table of exact, versioned mapping records.
///
/// Records are sorted by the documented exact-key total order. This table is
/// an offline model-feasibility input, not a live estimator or execution
/// certificate.
class CertifiedMappingTable {
 public:
  /// Copies a complete certified table without weakening its invariants.
  CertifiedMappingTable(const CertifiedMappingTable &) = default;
  CertifiedMappingTable &operator=(const CertifiedMappingTable &) = default;

  /// Certified tables deliberately have no public moved-from state.
  CertifiedMappingTable(CertifiedMappingTable &&) = delete;
  CertifiedMappingTable &operator=(CertifiedMappingTable &&) = delete;

  const std::string &version() const noexcept;
  const std::string &score_unit() const noexcept;

  /// Returns canonical-order copies whose full problem key matches exactly.
  std::vector<FactorizationMappingEstimate> RecordsFor(
      const sam::local::FactorizationProblem &problem) const;

  /// Returns all records in canonical exact-key order.
  const std::vector<FactorizationMappingEstimate> &records() const noexcept;

 private:
  CertifiedMappingTable(
      std::string version, std::string score_unit,
      std::vector<FactorizationMappingEstimate> records);
  friend CertifiedMappingTable BuildCertifiedMappingTable(
      std::string, std::string, std::vector<MappingRecordInput>);

  std::string version_;
  std::string score_unit_;
  std::vector<FactorizationMappingEstimate> records_;
};

/// Validates raw records and builds a canonical immutable exact-mapping table.
///
/// Certified records require all four estimate fields; unsupported records
/// require none. Per-rank memory is row-major and its seven live fields are
/// checked without dividing workspace by active ranks.
///
/// @throws sam::local::LocalInputError for invalid raw contracts, unknown
/// enums, duplicate exact keys, or inconsistent per-rank counts.
/// @throws sam::local::ResourceLimit for capacity or checked-sum overflow.
CertifiedMappingTable BuildCertifiedMappingTable(
    std::string version, std::string score_unit,
    std::vector<MappingRecordInput> records);

/// Returns a locale-independent canonical byte description of the table.
///
/// The exact v1 grammar uses classic-locale unsigned decimal fields and
/// length-prefixed opaque payloads. Payloads are emitted without transcoding
/// or escaping, may contain separators, NUL, or LF, and make no UTF-8 claim.
std::string DescribeCertifiedMappingTable(
    const CertifiedMappingTable &table);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_FACTORIZATION_MAPPING_ESTIMATOR_H_
