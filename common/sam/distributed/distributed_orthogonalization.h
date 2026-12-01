#ifndef SAM_DISTRIBUTED_DISTRIBUTED_ORTHOGONALIZATION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_ORTHOGONALIZATION_H_

#include "distributed/distributed_svd_backend.h"
#include "distributed/back_transform_output_layout.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sam::distributed {

/// Whether a transport-specific TSQR/TSLQ provider may execute.
enum class OrthogonalizationReadiness { kInterfaceOnly, kPlatformVerified };

/// Storage selected for the small triangular factor.
enum class TriangularFactorStorage { kReplicated, kBlockCyclic };

/// One deterministic edge in the TSQR/TSLQ reduction tree.
struct ReductionTreeEdge {
  std::size_t level;
  std::size_t ordinal;
  std::size_t receiver_rank;
  std::size_t sender_rank;
};

/// Exact per-rank peak-memory components reported by one provider.
struct OrthogonalizationResourceEstimate {
  std::size_t resident_bytes_per_rank;
  std::size_t temporary_bytes_per_rank;
  std::size_t communication_staging_bytes_per_rank;
  std::size_t implicit_factor_bytes_per_rank;
  std::size_t triangular_factor_bytes_per_rank;
  std::size_t back_transform_staging_bytes_per_rank;
  std::size_t safety_reserve_bytes_per_rank;
  std::size_t total_peak_bytes_per_rank;
};

/// Provider-internal, simultaneously-live storage for one retained-factor
/// Apply. The returned row-major result belongs to the outer candidate and is
/// intentionally not duplicated here.
struct OrthogonalizationApplyResourceEstimate {
  std::size_t implicit_conversion_bytes;
  std::size_t input_conversion_bytes;
  std::size_t output_work_bytes;
  std::size_t total_staging_bytes;
};

/// Provider request derived entirely from immutable layout metadata.
struct OrthogonalizationEstimateRequest {
  FactorizationSide side;
  std::array<std::size_t, 2> global_shape;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::size_t world_size;
  std::size_t tree_edge_count;
  std::size_t maximum_input_elements_per_rank;
  std::size_t maximum_implicit_elements_per_rank;
  std::size_t maximum_triangular_elements_per_rank;
  std::size_t per_rank_budget_bytes;
  std::vector<std::size_t> rank_order;
  std::vector<std::size_t> input_elements_per_rank;
  std::vector<std::size_t> implicit_elements_per_rank;
  std::vector<std::size_t> triangular_elements_per_rank;
};

/// Immutable provider declaration. Names are opaque metadata, not branches.
struct OrthogonalizationCapabilities {
  std::string backend_id;
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  OrthogonalizationReadiness readiness;
  bool supports_tsqr;
  bool supports_tslq;
  bool supports_implicit_apply;
  bool supports_exact_workspace_estimate;
};

class DistributedOrthogonalizationResult;
class RankLocalBackTransformInput;

/// Immutable deterministic TSQR/TSLQ execution decision shared by all ranks.
class OrthogonalizationPlan {
 public:
  OrthogonalizationPlan(const OrthogonalizationPlan &) = default;
  OrthogonalizationPlan &operator=(const OrthogonalizationPlan &) = default;
  OrthogonalizationPlan(OrthogonalizationPlan &&) = delete;
  OrthogonalizationPlan &operator=(OrthogonalizationPlan &&) = delete;

  const std::string &backend_id() const noexcept;
  const std::string &provider_version() const noexcept;
  const std::string &build_manifest() const noexcept;
  const std::string &validation_manifest() const noexcept;
  FactorizationSide side() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t input_layout_fingerprint() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  std::array<std::size_t, 2> tile_shape() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  const std::vector<ReductionTreeEdge> &reduction_tree() const noexcept;
  TriangularFactorStorage triangular_storage() const noexcept;
  std::array<std::size_t, 2> implicit_shape() const noexcept;
  std::array<std::size_t, 2> triangular_shape() const noexcept;
  const std::vector<std::size_t> &input_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &implicit_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &triangular_elements_per_rank()
      const noexcept;
  std::size_t per_rank_budget_bytes() const noexcept;
  const OrthogonalizationResourceEstimate &estimate() const noexcept;
  const std::vector<OrthogonalizationResourceEstimate> &rank_estimates()
      const noexcept;
  std::size_t process_slot(std::size_t logical_rank) const;
  std::uint64_t fingerprint() const noexcept;

 private:
  OrthogonalizationPlan(
      OrthogonalizationCapabilities capabilities,
      const FactorizationLayout &layout,
      std::vector<ReductionTreeEdge> reduction_tree,
      TriangularFactorStorage triangular_storage,
      std::array<std::size_t, 2> implicit_shape,
      std::array<std::size_t, 2> triangular_shape,
      std::vector<std::size_t> input_elements_per_rank,
      std::vector<std::size_t> implicit_elements_per_rank,
      std::vector<std::size_t> triangular_elements_per_rank,
      std::size_t per_rank_budget_bytes,
      OrthogonalizationResourceEstimate estimate,
      std::vector<OrthogonalizationResourceEstimate> rank_estimates,
      std::uint64_t fingerprint);
  friend class DistributedOrthogonalizationBackend;

  OrthogonalizationCapabilities capabilities_;
  FactorizationSide side_;
  std::string process_group_id_;
  std::uint64_t input_layout_fingerprint_;
  std::array<std::size_t, 2> global_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::vector<ReductionTreeEdge> reduction_tree_;
  TriangularFactorStorage triangular_storage_;
  std::array<std::size_t, 2> implicit_shape_;
  std::array<std::size_t, 2> triangular_shape_;
  std::vector<std::size_t> input_elements_per_rank_;
  std::vector<std::size_t> implicit_elements_per_rank_;
  std::vector<std::size_t> triangular_elements_per_rank_;
  std::size_t per_rank_budget_bytes_;
  OrthogonalizationResourceEstimate estimate_;
  std::vector<OrthogonalizationResourceEstimate> rank_estimates_;
  std::uint64_t fingerprint_;
};

/// Rank-local implicit orthogonal-factor payload; never a complete Q.
class DistributedImplicitOrthogonalFactor {
 public:
  DistributedImplicitOrthogonalFactor(
      DistributedImplicitOrthogonalFactor &&) noexcept = default;
  DistributedImplicitOrthogonalFactor &operator=(
      DistributedImplicitOrthogonalFactor &&) noexcept = default;
  DistributedImplicitOrthogonalFactor(
      const DistributedImplicitOrthogonalFactor &) = delete;
  DistributedImplicitOrthogonalFactor &operator=(
      const DistributedImplicitOrthogonalFactor &) = delete;

  std::uint64_t plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  DistributedImplicitOrthogonalFactor(
      std::uint64_t plan_fingerprint, std::size_t logical_rank,
      std::array<std::size_t, 2> global_shape,
      std::vector<sam::Complex> local_payload, std::uint64_t checksum);
  friend class DistributedOrthogonalizationResult;
  friend DistributedOrthogonalizationResult
  BuildDistributedOrthogonalizationResult(
      const OrthogonalizationPlan &, std::size_t,
      std::vector<sam::Complex>, std::vector<sam::Complex>);

  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  std::array<std::size_t, 2> global_shape_;
  std::vector<sam::Complex> local_payload_;
  std::uint64_t checksum_;
};

/// Rank-local or explicitly replicated triangular R/L factor.
class DistributedTriangularFactor {
 public:
  DistributedTriangularFactor(DistributedTriangularFactor &&) noexcept =
      default;
  DistributedTriangularFactor &operator=(DistributedTriangularFactor &&)
      noexcept = default;
  DistributedTriangularFactor(const DistributedTriangularFactor &) = delete;
  DistributedTriangularFactor &operator=(
      const DistributedTriangularFactor &) = delete;

  std::uint64_t plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::string &process_group_id() const noexcept;
  FactorizationSide side() const noexcept;
  TriangularFactorStorage storage() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;
  std::uint64_t checksum() const noexcept;

 private:
  DistributedTriangularFactor(
      std::uint64_t plan_fingerprint, std::size_t logical_rank,
      std::string process_group_id, FactorizationSide side,
      TriangularFactorStorage storage,
      std::array<std::size_t, 2> global_shape,
      std::vector<sam::Complex> local_payload, std::uint64_t checksum);
  friend class DistributedOrthogonalizationResult;
  friend DistributedOrthogonalizationResult
  BuildDistributedOrthogonalizationResult(
      const OrthogonalizationPlan &, std::size_t,
      std::vector<sam::Complex>, std::vector<sam::Complex>);

  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  std::string process_group_id_;
  FactorizationSide side_;
  TriangularFactorStorage storage_;
  std::array<std::size_t, 2> global_shape_;
  std::vector<sam::Complex> local_payload_;
  std::uint64_t checksum_;
};

/// One rank's validated implicit and triangular factor pair.
class DistributedOrthogonalizationResult {
 public:
  DistributedOrthogonalizationResult(
      DistributedOrthogonalizationResult &&) noexcept = default;
  DistributedOrthogonalizationResult &operator=(
      DistributedOrthogonalizationResult &&) noexcept = default;
  DistributedOrthogonalizationResult(
      const DistributedOrthogonalizationResult &) = delete;
  DistributedOrthogonalizationResult &operator=(
      const DistributedOrthogonalizationResult &) = delete;

  const std::string &backend_id() const noexcept;
  const DistributedImplicitOrthogonalFactor &implicit_factor() const noexcept;
  const DistributedTriangularFactor &triangular_factor() const noexcept;
  std::vector<sam::Complex> TakeImplicitLocalPayload() noexcept;
  std::vector<sam::Complex> TakeTriangularLocalPayload() noexcept;

 private:
  DistributedOrthogonalizationResult(
      std::string backend_id,
      DistributedImplicitOrthogonalFactor implicit_factor,
      DistributedTriangularFactor triangular_factor);
  friend DistributedOrthogonalizationResult
  BuildDistributedOrthogonalizationResult(
      const OrthogonalizationPlan &, std::size_t,
      std::vector<sam::Complex>, std::vector<sam::Complex>);

  std::string backend_id_;
  DistributedImplicitOrthogonalFactor implicit_factor_;
  DistributedTriangularFactor triangular_factor_;
};

/// Non-owning shape-complete input to one synchronous implicit-factor apply.
///
/// The payload remains owned by the caller and must outlive the provider call.
/// Global shapes are required even when this rank owns zero local elements, so
/// a block-cyclic provider never has to infer matrix descriptors from a local
/// vector length.
class RankLocalBackTransformInput {
 public:
  std::uint64_t plan_fingerprint() const noexcept;
  std::array<std::size_t, 2> input_global_shape() const noexcept;
  std::array<std::size_t, 2> output_global_shape() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;
  std::size_t expected_output_elements() const noexcept;
  BackTransformOutputLayout output_layout() const noexcept { return output_layout_; }

 private:
  RankLocalBackTransformInput(
      std::uint64_t plan_fingerprint,
      std::array<std::size_t, 2> input_global_shape,
      std::array<std::size_t, 2> output_global_shape,
      std::size_t logical_rank,
      const std::vector<sam::Complex> *local_payload,
      std::size_t expected_output_elements, BackTransformOutputLayout);
  friend RankLocalBackTransformInput BuildRankLocalBackTransformInput(
      const OrthogonalizationPlan &, std::size_t,
      std::array<std::size_t, 2>, std::array<std::size_t, 2>,
      const std::vector<sam::Complex> &, BackTransformOutputLayout);

  std::uint64_t plan_fingerprint_;
  std::array<std::size_t, 2> input_global_shape_;
  std::array<std::size_t, 2> output_global_shape_;
  std::size_t logical_rank_;
  const std::vector<sam::Complex> *local_payload_;
  std::size_t expected_output_elements_;
  BackTransformOutputLayout output_layout_;
};

/// Validated rank-local output of applying one implicit orthogonal factor.
class RankLocalBackTransformResult {
 public:
  RankLocalBackTransformResult(RankLocalBackTransformResult &&) noexcept =
      default;
  RankLocalBackTransformResult &operator=(RankLocalBackTransformResult &&)
      noexcept = default;
  RankLocalBackTransformResult(const RankLocalBackTransformResult &) = delete;
  RankLocalBackTransformResult &operator=(
      const RankLocalBackTransformResult &) = delete;

  std::uint64_t plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &local_payload() const;
  BackTransformOutputLayout output_layout() const noexcept { return output_layout_; }
  const std::vector<std::vector<sam::Complex>>& output_pieces() const noexcept { return output_pieces_; }
  std::size_t local_element_count() const;
  std::vector<std::vector<sam::Complex>> TakeOutputPieces() && noexcept;
  std::uint64_t checksum() const noexcept;
  // Moves the allocation without copying; invalidates plan/checksum and empties this result.
  std::vector<sam::Complex> TakeLocalPayload() && noexcept;

 private:
  RankLocalBackTransformResult(
      std::uint64_t plan_fingerprint, std::size_t logical_rank,
      std::vector<sam::Complex> local_payload, std::uint64_t checksum);
  friend RankLocalBackTransformResult BuildRankLocalBackTransformResult(
      const OrthogonalizationPlan &, std::size_t,
      std::vector<sam::Complex>, std::size_t);

  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  std::vector<sam::Complex> local_payload_;
  std::uint64_t checksum_;
  BackTransformOutputLayout output_layout_{};
  std::vector<std::vector<sam::Complex>> output_pieces_;
  friend RankLocalBackTransformResult BuildPackedRankLocalBackTransformResult(
      const OrthogonalizationPlan&, std::size_t, std::array<std::size_t,2>,
      std::vector<std::vector<sam::Complex>>, BackTransformOutputLayout);
};

using OrthogonalizationEstimateFunction =
    std::function<OrthogonalizationResourceEstimate(
        const OrthogonalizationEstimateRequest &)>;
using OrthogonalizationFactorizeFunction =
    std::function<DistributedOrthogonalizationResult(
        const DistributedMatrixShardView &, const OrthogonalizationPlan &)>;
using OrthogonalizationApplyFunction =
    std::function<RankLocalBackTransformResult(
        const DistributedImplicitOrthogonalFactor &,
        const RankLocalBackTransformInput &, const OrthogonalizationPlan &)>;
using OrthogonalizationRankMemoryFunction =
    std::function<std::vector<OrthogonalizationResourceEstimate>(
        const OrthogonalizationEstimateRequest &)>;
using OrthogonalizationApplyMemoryFunction =
    std::function<std::vector<OrthogonalizationApplyResourceEstimate>(
        const OrthogonalizationPlan &, std::array<std::size_t, 2>,
        std::array<std::size_t, 2>)>;

struct OrthogonalizationProviderFunctions {
  OrthogonalizationEstimateFunction estimate;
  OrthogonalizationFactorizeFunction factorize;
  OrthogonalizationApplyFunction apply;
  OrthogonalizationRankMemoryFunction rank_memory = {};
  OrthogonalizationApplyMemoryFunction apply_memory = {};
  bool supports_physical_output = false;
};

class DistributedOrthogonalizationBackend;
// Non-forgeable readiness authority for one synchronous Apply. The backend,
// plan, Q and input must remain alive and immutable until this token is consumed.
class ValidatedOrthogonalizationApplyInput final {
 public:
  ValidatedOrthogonalizationApplyInput(ValidatedOrthogonalizationApplyInput&&) noexcept;
  ValidatedOrthogonalizationApplyInput& operator=(ValidatedOrthogonalizationApplyInput&&) noexcept;
  ValidatedOrthogonalizationApplyInput(const ValidatedOrthogonalizationApplyInput&)=delete;
  ValidatedOrthogonalizationApplyInput& operator=(const ValidatedOrthogonalizationApplyInput&)=delete;
 private:
  ValidatedOrthogonalizationApplyInput(const DistributedOrthogonalizationBackend*,
      const DistributedImplicitOrthogonalFactor*,const RankLocalBackTransformInput*,
      const OrthogonalizationPlan*) noexcept;
  friend class DistributedOrthogonalizationBackend;
  const DistributedOrthogonalizationBackend* backend_;
  const DistributedImplicitOrthogonalFactor* implicit_;
  const RankLocalBackTransformInput* input_;
  const OrthogonalizationPlan* plan_;
};
/// Common provider-neutral TSQR/TSLQ wrapper.
class DistributedOrthogonalizationBackend {
 public:
  DistributedOrthogonalizationBackend(
      DistributedOrthogonalizationBackend &&) noexcept = default;
  DistributedOrthogonalizationBackend &operator=(
      DistributedOrthogonalizationBackend &&) noexcept = default;
  DistributedOrthogonalizationBackend(
      const DistributedOrthogonalizationBackend &) = delete;
  DistributedOrthogonalizationBackend &operator=(
      const DistributedOrthogonalizationBackend &) = delete;

  const OrthogonalizationCapabilities &capabilities() const noexcept;
  bool supports_physical_output() const noexcept { return functions_.supports_physical_output; }
  OrthogonalizationPlan Plan(
      const FactorizationLayout &layout,
      TriangularFactorStorage triangular_storage,
      std::size_t per_rank_budget_bytes) const;
  DistributedOrthogonalizationResult Factorize(
      const DistributedMatrixShardView &matrix,
      const OrthogonalizationPlan &plan) const;
  /// Validation-only half used before a rank-wide readiness consensus.
  void ValidateFactorizationInput(
      const DistributedMatrixShardView &matrix,
      const OrthogonalizationPlan &plan) const;
  /// Provider half used only after all ranks passed local preparation.
  DistributedOrthogonalizationResult FactorizePrepared(
      const DistributedMatrixShardView &matrix,
      const OrthogonalizationPlan &plan) const;
  /// Invokes the provider once even when this rank has an empty input or
  /// expects an empty output; collective providers require identical call
  /// order on every participating rank.
  RankLocalBackTransformResult Apply(
      const DistributedImplicitOrthogonalFactor &implicit_factor,
      const RankLocalBackTransformInput &input,
      const OrthogonalizationPlan &plan) const;
  // Local readiness only; no provider or collective entry.
  ValidatedOrthogonalizationApplyInput ValidateApplyInput(
      const DistributedImplicitOrthogonalFactor&,
      const RankLocalBackTransformInput&,const OrthogonalizationPlan&) const;
  // Consumes readiness from this exact backend after the caller's agreement.
  RankLocalBackTransformResult ApplyPrepared(ValidatedOrthogonalizationApplyInput) const;
  /// Returns exact provider-internal Apply staging for every logical rank.
  std::vector<OrthogonalizationApplyResourceEstimate> RankApplyMemory(
      const OrthogonalizationPlan &plan,
      std::array<std::size_t, 2> input_global_shape,
      std::array<std::size_t, 2> output_global_shape) const;

 private:
  DistributedOrthogonalizationBackend(
      OrthogonalizationCapabilities capabilities,
      OrthogonalizationProviderFunctions functions);
  friend DistributedOrthogonalizationBackend
  BuildDistributedOrthogonalizationBackend(
      OrthogonalizationCapabilities, OrthogonalizationProviderFunctions);

  OrthogonalizationCapabilities capabilities_;
  OrthogonalizationProviderFunctions functions_;
};

std::vector<ReductionTreeEdge> BuildDeterministicReductionTree(
    const std::vector<std::size_t> &rank_order);

DistributedOrthogonalizationResult BuildDistributedOrthogonalizationResult(
    const OrthogonalizationPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_implicit,
    std::vector<sam::Complex> local_triangular);

RankLocalBackTransformResult BuildRankLocalBackTransformResult(
    const OrthogonalizationPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_payload,
    std::size_t expected_output_elements);

RankLocalBackTransformInput BuildRankLocalBackTransformInput(
    const OrthogonalizationPlan &plan, std::size_t logical_rank,
    std::array<std::size_t, 2> input_global_shape,
    std::array<std::size_t, 2> output_global_shape,
    const std::vector<sam::Complex> &local_payload,
    BackTransformOutputLayout output_layout = {});

std::uint64_t ComputeBackTransformPiecesChecksum(const std::vector<std::vector<sam::Complex>>&);
RankLocalBackTransformResult BuildPackedRankLocalBackTransformResult(
    const OrthogonalizationPlan&, std::size_t, std::array<std::size_t,2>,
    std::vector<std::vector<sam::Complex>>, BackTransformOutputLayout);

DistributedOrthogonalizationBackend
BuildDistributedOrthogonalizationBackend(
    OrthogonalizationCapabilities capabilities,
    OrthogonalizationProviderFunctions functions);

DistributedOrthogonalizationBackend
BuildInterfaceOnlyDistributedOrthogonalizationBackend(
    std::string backend_id, std::string provider_version,
    std::string build_manifest);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_ORTHOGONALIZATION_H_
