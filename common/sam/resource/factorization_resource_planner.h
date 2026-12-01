#ifndef SAM_RESOURCE_FACTORIZATION_RESOURCE_PLANNER_H_
#define SAM_RESOURCE_FACTORIZATION_RESOURCE_PLANNER_H_

#include "local/factorization_method_catalog.h"
#include "resource/factorization_mapping_estimator.h"
#include "resource/resource_inventory.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sam::resource {

/// Stable reason why an exact certified mapping is not model-feasible.
enum class ResourceRejectionCode {
  kNone,
  kRankLimit,
  kGridOverrideMismatch,
  kThreadLimit,
  kMemoryTierUnavailable,
  kMappingUnsupported,
  kPerRankMemoryLimit,
};

class FactorizationResourceEvaluation;

/// Immutable evaluation of one canonical certified mapping record.
///
/// This object owns its estimate and therefore never references the source
/// table. Model feasibility is a resource-model result, not proof that an MPI
/// placement or backend execution exists.
class FactorizationResourceCandidate {
 public:
  /// Copies the complete immutable candidate snapshot.
  FactorizationResourceCandidate(
      const FactorizationResourceCandidate &) = default;
  FactorizationResourceCandidate &operator=(
      const FactorizationResourceCandidate &) = default;
  /// Destructive moves are forbidden so moved-from snapshots cannot escape.
  FactorizationResourceCandidate(FactorizationResourceCandidate &&) = delete;
  FactorizationResourceCandidate &operator=(
      FactorizationResourceCandidate &&) = delete;

  /// Returns the complete exact mapping request owned by the estimate.
  const FactorizationMappingRequest &request() const noexcept;
  /// Returns whether the request satisfies the resolved resource model.
  bool model_feasible() const noexcept;
  /// Returns the stable resource-rejection code.
  ResourceRejectionCode rejection_code() const noexcept;
  /// Returns the fixed diagnostic detail for the rejection code.
  const std::string &rejection_detail() const noexcept;
  /// Returns the owned certified or explicitly unsupported estimate.
  const FactorizationMappingEstimate &estimate() const noexcept;
  /// Returns the largest certified per-rank peak, or absent if unsupported.
  std::optional<std::size_t> max_per_rank_peak_bytes() const noexcept;
  /// Returns the zero-based position in canonical enumeration order.
  std::size_t enumeration_index() const noexcept;

 private:
  FactorizationResourceCandidate(
      const FactorizationMappingEstimate &estimate, bool model_feasible,
      ResourceRejectionCode rejection_code, std::string rejection_detail,
      std::optional<std::size_t> max_per_rank_peak_bytes,
      std::size_t enumeration_index);
  friend FactorizationResourceEvaluation EvaluateFactorizationResources(
      const sam::local::FactorizationProblem &, const ResourceEnvelope &,
      const CertifiedMappingTable &);

  FactorizationMappingEstimate estimate_;
  bool model_feasible_;
  ResourceRejectionCode rejection_code_;
  std::string rejection_detail_;
  std::optional<std::size_t> max_per_rank_peak_bytes_;
  std::size_t enumeration_index_;
};

/// Immutable complete resource evaluation for one factorization problem.
///
/// Candidates preserve the certified table's canonical order, including
/// rejected records. The selected index is absent when no record is
/// model-feasible; this does not execute MPI, allocate memory, or run a
/// factorization backend.
class FactorizationResourceEvaluation {
 public:
  /// Copies the complete immutable evaluation snapshot.
  FactorizationResourceEvaluation(
      const FactorizationResourceEvaluation &) = default;
  FactorizationResourceEvaluation &operator=(
      const FactorizationResourceEvaluation &) = default;
  /// Destructive moves are forbidden so moved-from snapshots cannot escape.
  FactorizationResourceEvaluation(FactorizationResourceEvaluation &&) = delete;
  FactorizationResourceEvaluation &operator=(
      FactorizationResourceEvaluation &&) = delete;

  /// Returns the exact factorization problem evaluated.
  const sam::local::FactorizationProblem &problem() const noexcept;
  /// Returns the source inventory version.
  const std::string &inventory_version() const noexcept;
  /// Returns the source inventory fingerprint.
  std::uint64_t inventory_fingerprint() const noexcept;
  /// Returns the scheduler allocation version.
  const std::string &allocation_version() const noexcept;
  /// Returns the immutable mapping-table version.
  const std::string &mapping_table_version() const noexcept;
  /// Returns the mapping table's opaque integer score unit.
  const std::string &score_unit() const noexcept;
  /// Returns every canonical record evaluation, including rejections.
  const std::vector<FactorizationResourceCandidate> &candidates()
      const noexcept;
  /// Returns the selected candidate's enumeration index, if any.
  std::optional<std::size_t> selected_index() const noexcept;

 private:
  FactorizationResourceEvaluation(
      sam::local::FactorizationProblem problem,
      std::string inventory_version,
      std::uint64_t inventory_fingerprint,
      std::string allocation_version,
      std::string mapping_table_version,
      std::string score_unit,
      std::vector<FactorizationResourceCandidate> candidates,
      std::optional<std::size_t> selected_index);
  friend FactorizationResourceEvaluation EvaluateFactorizationResources(
      const sam::local::FactorizationProblem &, const ResourceEnvelope &,
      const CertifiedMappingTable &);

  sam::local::FactorizationProblem problem_;
  std::string inventory_version_;
  std::uint64_t inventory_fingerprint_;
  std::string allocation_version_;
  std::string mapping_table_version_;
  std::string score_unit_;
  std::vector<FactorizationResourceCandidate> candidates_;
  std::optional<std::size_t> selected_index_;
};

/// Evaluates every exact matching certified table record in canonical order.
///
/// The table is trusted as an immutable certification boundary. The only
/// defensive table check rejects a matching-record count above
/// kMaxCertifiedMappingRecords with sam::local::InternalFault. Rejected
/// candidates remain in the returned vector with contiguous indices.
///
/// @throws sam::local::InternalFault if the certified table violates its
/// public record-count cap.
FactorizationResourceEvaluation EvaluateFactorizationResources(
    const sam::local::FactorizationProblem &problem,
    const ResourceEnvelope &resources,
    const CertifiedMappingTable &mapping_table);

/// Returns an owned copy of the selected model-feasible candidate.
///
/// @throws sam::local::ResourceLimit when no candidate was selected. The
/// diagnostic includes all resource/table versions, the inventory
/// fingerprint, complete problem shape, and candidate count.
FactorizationResourceCandidate RequireSelectedCandidate(
    const FactorizationResourceEvaluation &evaluation);

/// Returns the exact locale-independent v1 byte description.
///
/// Opaque string payloads are length-prefixed and emitted without escaping or
/// transcoding. Numeric fields are integer-only. The description reports
/// model feasibility and must not be interpreted as executable placement.
std::string DescribeFactorizationResourceEvaluation(
    const FactorizationResourceEvaluation &evaluation);

}  // namespace sam::resource

#endif  // SAM_RESOURCE_FACTORIZATION_RESOURCE_PLANNER_H_
