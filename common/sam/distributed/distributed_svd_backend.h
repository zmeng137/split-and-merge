#ifndef SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACKEND_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACKEND_H_

#include "distributed/execution_layout.h"
#include "distributed/leased_buffer.h"
#include "local/exact_factorization.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sam::distributed {

/// Requested distributed provider exists but has not passed a platform gate.
class DistributedBackendUnavailable : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Logical provider family behind a distributed core-SVD adapter.
enum class DistributedSvdProviderKind {
  kScalapack,
  kSlate,
  kNativeMpiKml,
  kCustom,
};

/// Platform-validation state of one distributed provider.
enum class DistributedSvdReadiness { kInterfaceOnly, kPlatformVerified };

/// Integer ABI required by the distributed provider.
enum class DistributedSvdIntegerAbi { kLp64, kIlp64 };

/// Lifetime contract for the provider input matrix.
enum class DistributedSvdInputLifetime {
  kBorrowed,
  kConsumedAfterProviderCopy,
};

/// Explicit guard for legacy arrays keyed directly by logical rank ID.
enum class LegacySvdRankIndexingGuard : std::uint8_t {
  kRequireCompactZeroBased = 0,
  kOpaqueRankToProcessSlot = 1,
};

/// Immutable capability declaration validated before planning or execution.
struct DistributedSvdCapabilities {
  DistributedSvdProviderKind kind;
  std::string backend_id;
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  DistributedSvdReadiness readiness;
  DistributedSvdIntegerAbi integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  bool supports_economy_complex_svd;
  bool supports_block_cyclic_layout;
  bool supports_exact_workspace_estimate;
};

/// Conservative per-rank decomposition of one provider's simultaneous peak.
///
/// `temporary_bytes_per_rank` is the temporary storage simultaneously live at
/// the selected peak after accounting for the separately charged resident and
/// output components.  Providers with disjoint execution and output-conversion
/// phases must report the larger phase, not the sum of both phases.
struct DistributedSvdResourceEstimate {
  std::size_t resident_bytes_per_rank;
  std::size_t temporary_bytes_per_rank;
  std::size_t output_bytes_per_rank;
  std::size_t communication_staging_bytes_per_rank;
  std::size_t safety_reserve_bytes_per_rank;
  std::size_t total_peak_bytes_per_rank;
};

/// Provider input for a deterministic resource estimate shared by all ranks.
struct DistributedSvdEstimateRequest {
  std::array<std::size_t, 2> global_shape;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::size_t world_size;
  std::size_t maximum_input_elements_per_rank;
  std::size_t maximum_u_elements_per_rank;
  std::size_t maximum_vh_elements_per_rank;
  std::size_t per_rank_budget_bytes;
  DistributedSvdInputLifetime input_lifetime =
      DistributedSvdInputLifetime::kBorrowed;
  /// Zero requests all vectors; the spectrum is always complete.
  std::size_t maximum_vector_rank = 0;
};

/// Non-owning rank-local input. Layout and payload must outlive a synchronous
/// Plan/Factorize call; the backend never stores this view.
class DistributedMatrixShardView {
 public:
  DistributedMatrixShardView(const DistributedMatrixShardView &) = delete;
  DistributedMatrixShardView &operator=(const DistributedMatrixShardView &) =
      delete;
  DistributedMatrixShardView(DistributedMatrixShardView &&) = delete;
  DistributedMatrixShardView &operator=(DistributedMatrixShardView &&) =
      delete;

  const FactorizationLayout &layout() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &local_payload() const noexcept;
  const std::shared_ptr<const std::vector<sam::Complex>> &
  shared_payload_owner() const noexcept;

 private:
  DistributedMatrixShardView(
      const FactorizationLayout *layout, std::size_t logical_rank,
      const std::vector<sam::Complex> *local_payload,
      std::shared_ptr<const std::vector<sam::Complex>> shared_payload_owner);
  friend DistributedMatrixShardView BuildDistributedMatrixShardView(
      const FactorizationLayout &, std::size_t,
      const std::vector<sam::Complex> &);
  friend DistributedMatrixShardView BuildDistributedMatrixShardView(
      const FactorizationLayout &, std::size_t,
      std::shared_ptr<const std::vector<sam::Complex>>);

  const FactorizationLayout *layout_;
  std::size_t logical_rank_;
  const std::vector<sam::Complex> *local_payload_;
  std::shared_ptr<const std::vector<sam::Complex>> shared_payload_owner_;
};

/// Immutable provider/layout/resource decision used identically by all ranks.
class DistributedSvdExecutionPlan {
 public:
  DistributedSvdExecutionPlan(const DistributedSvdExecutionPlan &) = default;
  DistributedSvdExecutionPlan &operator=(
      const DistributedSvdExecutionPlan &) = default;
  DistributedSvdExecutionPlan(DistributedSvdExecutionPlan &&) noexcept = default;
  DistributedSvdExecutionPlan &operator=(DistributedSvdExecutionPlan &&) noexcept =
      default;

  const std::string &backend_id() const noexcept;
  const std::string &provider_version() const noexcept;
  const std::string &build_manifest() const noexcept;
  const std::string &validation_manifest() const noexcept;
  const std::string &process_group_id() const noexcept;
  std::uint64_t input_layout_fingerprint() const noexcept;
  std::array<std::size_t, 2> global_shape() const noexcept;
  std::array<std::size_t, 2> process_grid() const noexcept;
  std::array<std::size_t, 2> tile_shape() const noexcept;
  const std::vector<std::size_t> &rank_order() const noexcept;
  std::size_t full_rank() const noexcept;
  std::size_t vector_rank() const noexcept;
  const std::vector<std::size_t> &input_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &u_elements_per_rank() const noexcept;
  const std::vector<std::size_t> &vh_elements_per_rank() const noexcept;
  std::size_t per_rank_budget_bytes() const noexcept;
  DistributedSvdInputLifetime input_lifetime() const noexcept;
  const DistributedSvdResourceEstimate &estimate() const noexcept;
  std::size_t process_slot(std::size_t logical_rank) const;
  LegacySvdRankIndexingGuard rank_indexing_guard() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedSvdExecutionPlan(
      DistributedSvdCapabilities capabilities,
      const FactorizationLayout &layout,
      std::vector<std::size_t> input_elements_per_rank,
      std::vector<std::size_t> u_elements_per_rank,
      std::vector<std::size_t> vh_elements_per_rank,
      std::size_t per_rank_budget_bytes,
      DistributedSvdResourceEstimate estimate,
      LegacySvdRankIndexingGuard guard,
      DistributedSvdInputLifetime input_lifetime,
      std::size_t vector_rank, std::uint64_t fingerprint);
  friend class DistributedSvdBackend;

  DistributedSvdCapabilities capabilities_;
  std::string process_group_id_;
  std::uint64_t input_layout_fingerprint_;
  std::array<std::size_t, 2> global_shape_;
  std::array<std::size_t, 2> process_grid_;
  std::array<std::size_t, 2> tile_shape_;
  std::vector<std::size_t> rank_order_;
  std::size_t full_rank_;
  std::size_t vector_rank_;
  std::vector<std::size_t> input_elements_per_rank_;
  std::vector<std::size_t> u_elements_per_rank_;
  std::vector<std::size_t> vh_elements_per_rank_;
  std::size_t per_rank_budget_bytes_;
  DistributedSvdResourceEstimate estimate_;
  LegacySvdRankIndexingGuard rank_indexing_guard_;
  DistributedSvdInputLifetime input_lifetime_;
  std::uint64_t fingerprint_;
};

/// Rank-local distributed SVD output plus one replicated singular spectrum.
class DistributedSvdResult {
 public:
  DistributedSvdResult(DistributedSvdResult &&) noexcept = default;
  DistributedSvdResult &operator=(DistributedSvdResult &&) noexcept = default;
  DistributedSvdResult(const DistributedSvdResult &) = delete;
  DistributedSvdResult &operator=(const DistributedSvdResult &) = delete;

  const std::string &backend_id() const noexcept;
  std::uint64_t plan_fingerprint() const noexcept;
  std::size_t logical_rank() const noexcept;
  /// Number of leading vector columns/rows; singular_values remains full rank.
  std::size_t vector_rank() const noexcept;
  const std::vector<sam::Complex> &local_u() const noexcept;
  const std::vector<double> &singular_values() const noexcept;
  const std::vector<sam::Complex> &local_vh() const noexcept;
  std::vector<sam::Complex> TakeLocalU() noexcept;
  std::vector<double> TakeSingularValues() noexcept;
  std::vector<sam::Complex> TakeLocalVh() noexcept;
  std::uint64_t local_u_checksum() const noexcept;
  std::uint64_t local_vh_checksum() const noexcept;

 private:
  DistributedSvdResult(
      std::string backend_id, std::uint64_t plan_fingerprint,
      std::size_t logical_rank, std::vector<sam::Complex> local_u,
      std::vector<double> singular_values,
      std::vector<sam::Complex> local_vh,
      std::uint64_t local_u_checksum, std::uint64_t local_vh_checksum,
      std::size_t vector_rank);
  friend DistributedSvdResult BuildDistributedSvdResult(
      const DistributedSvdExecutionPlan &, std::size_t,
      std::vector<sam::Complex>, std::vector<double>,
      std::vector<sam::Complex>, LegacySvdRankIndexingGuard);

  std::string backend_id_;
  std::uint64_t plan_fingerprint_;
  std::size_t logical_rank_;
  std::size_t vector_rank_;
  std::vector<sam::Complex> local_u_;
  std::vector<double> singular_values_;
  std::vector<sam::Complex> local_vh_;
  std::uint64_t local_u_checksum_;
  std::uint64_t local_vh_checksum_;
};

using DistributedSvdEstimateFunction =
    std::function<DistributedSvdResourceEstimate(
        const DistributedSvdEstimateRequest &)>;
using DistributedSvdFactorizeFunction =
    std::function<DistributedSvdResult(
        const DistributedMatrixShardView &,
        const DistributedSvdExecutionPlan &)>;
using DistributedSvdConsumingFactorizeFunction =
    std::function<DistributedSvdResult(
        LeasedBuffer<sam::Complex>, std::size_t,
        const DistributedSvdExecutionPlan &)>;

/// Function seam implemented by a platform-specific adapter translation unit.
struct DistributedSvdProviderFunctions {
  DistributedSvdEstimateFunction estimate;
  DistributedSvdFactorizeFunction factorize;
  DistributedSvdConsumingFactorizeFunction factorize_consuming = {};
  bool supports_leading_vectors = false;
};

/// Validated common wrapper for every distributed provider implementation.
class DistributedSvdBackend {
 public:
  DistributedSvdBackend(DistributedSvdBackend &&) noexcept = default;
  DistributedSvdBackend &operator=(DistributedSvdBackend &&) noexcept =
      default;
  DistributedSvdBackend(const DistributedSvdBackend &) = delete;
  DistributedSvdBackend &operator=(const DistributedSvdBackend &) = delete;

  const DistributedSvdCapabilities &capabilities() const noexcept;
  /// Install a subgroup preparation consensus and a frozen provider peak limit.
  /// The callback receives nullptr on local success, otherwise the captured
  /// exception; it must throw on every rank if any member failed. It runs after
  /// all local request allocations, before any provider estimate collective,
  /// then again after estimate validation and result construction. Return moves
  /// the agreed result without allocation.
  /// Configure identically on members before planning; omission keeps legacy
  /// behavior. An installed limit applies to borrowed and consuming estimates.
  void SetPlanningGuard(std::size_t maximum_peak_bytes,
                        std::function<void(std::exception_ptr)> agreement);

  bool supports_consuming_factorization() const noexcept;
  bool supports_leading_vectors() const noexcept;
  DistributedSvdExecutionPlan Plan(const FactorizationLayout &layout,
                                   std::size_t per_rank_budget_bytes,
                                   LegacySvdRankIndexingGuard guard =
                                       LegacySvdRankIndexingGuard::
                                           kRequireCompactZeroBased,
                                   DistributedSvdInputLifetime input_lifetime =
                                       DistributedSvdInputLifetime::
                                           kBorrowed,
                                   std::size_t maximum_vector_rank = 0) const;
  DistributedSvdResult Factorize(
      const DistributedMatrixShardView &matrix,
      const DistributedSvdExecutionPlan &plan,
      sam::local::ActualSvdCallObserver &observer) const;
  /// Validation-only half used before a rank-wide readiness consensus.
  void ValidateFactorizationInput(
      const DistributedMatrixShardView &matrix,
      const DistributedSvdExecutionPlan &plan) const;
  /// Provider half used only after all ranks passed local preparation.
  DistributedSvdResult FactorizePrepared(
      const DistributedMatrixShardView &matrix,
      const DistributedSvdExecutionPlan &plan,
      sam::local::ActualSvdCallObserver &observer) const;
  DistributedSvdResult FactorizePreparedConsuming(
      LeasedBuffer<sam::Complex> matrix, std::size_t logical_rank,
      const DistributedSvdExecutionPlan &plan,
      sam::local::ActualSvdCallObserver &observer) const;

 private:
  DistributedSvdResult ValidateFactorizationResult(
      DistributedSvdResult result, std::size_t logical_rank,
      const DistributedSvdExecutionPlan &plan,
      sam::local::ActualSvdCallObserver &observer) const;
  DistributedSvdBackend(DistributedSvdCapabilities capabilities,
                        DistributedSvdProviderFunctions functions);
  friend DistributedSvdBackend BuildDistributedSvdBackend(
      DistributedSvdCapabilities, DistributedSvdProviderFunctions);

  DistributedSvdCapabilities capabilities_;
  DistributedSvdProviderFunctions functions_;
  std::size_t maximum_planned_peak_bytes_ = 0;
  std::function<void(std::exception_ptr)> planning_agreement_;
};

/// Canonical owning dispatch set keyed by opaque backend ID.
class DistributedSvdBackendSet {
 public:
  DistributedSvdBackendSet(DistributedSvdBackendSet &&) noexcept = default;
  DistributedSvdBackendSet &operator=(DistributedSvdBackendSet &&) noexcept =
      default;
  DistributedSvdBackendSet(const DistributedSvdBackendSet &) = delete;
  DistributedSvdBackendSet &operator=(const DistributedSvdBackendSet &) =
      delete;

  const std::vector<std::unique_ptr<DistributedSvdBackend>> &backends()
      const noexcept;
  const DistributedSvdBackend *Find(std::string_view backend_id)
      const noexcept;

 private:
  explicit DistributedSvdBackendSet(
      std::vector<std::unique_ptr<DistributedSvdBackend>> backends);
  friend DistributedSvdBackendSet BuildDistributedSvdBackendSet(
      std::vector<std::unique_ptr<DistributedSvdBackend>>);

  std::vector<std::unique_ptr<DistributedSvdBackend>> backends_;
};

/// Compact rank-local shape for one two-dimensional block-cyclic matrix.
struct BlockCyclicLocalMatrixShape {
  std::size_t rows;
  std::size_t columns;
};

/// One global matrix coordinate mapped to its owning rank-local payload.
struct BlockCyclicElementLocation {
  std::size_t logical_rank;
  std::size_t local_element_offset;
};

/// Maps one logical rank to its compact local row and column counts.
BlockCyclicLocalMatrixShape BuildBlockCyclicLocalMatrixShape(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank);

/// Locates one global matrix element in the compact row-major local payload
/// owned by its block-cyclic process-grid coordinate.
BlockCyclicElementLocation LocateBlockCyclicElement(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order, std::size_t global_row,
    std::size_t global_column);

std::size_t BlockCyclicLocalElementCount(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order,
    std::size_t logical_rank);

DistributedMatrixShardView BuildDistributedMatrixShardView(
    const FactorizationLayout &layout, std::size_t logical_rank,
    const std::vector<sam::Complex> &local_payload);

/// Owning zero-copy view for providers with nested callback lifetimes.
DistributedMatrixShardView BuildDistributedMatrixShardView(
    const FactorizationLayout &layout, std::size_t logical_rank,
    std::shared_ptr<const std::vector<sam::Complex>> local_payload);

DistributedSvdResult BuildDistributedSvdResult(
    const DistributedSvdExecutionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh);

/// Explicit-mode overload retained for boundary validation and negative tests.
DistributedSvdResult BuildDistributedSvdResult(
    const DistributedSvdExecutionPlan &plan, std::size_t logical_rank,
    std::vector<sam::Complex> local_u,
    std::vector<double> singular_values,
    std::vector<sam::Complex> local_vh,
    LegacySvdRankIndexingGuard guard);

DistributedSvdBackend BuildDistributedSvdBackend(
    DistributedSvdCapabilities capabilities,
    DistributedSvdProviderFunctions functions);

DistributedSvdBackend BuildScalapackDistributedSvdBackend(
    std::string provider_version, std::string build_manifest);
DistributedSvdBackend BuildSlateDistributedSvdBackend(
    std::string provider_version, std::string build_manifest);
DistributedSvdBackend BuildNativeMpiKmlDistributedSvdBackend(
    std::string provider_version, std::string build_manifest);
/// Build a platform-validated custom adapter, including a future native
/// MPI+KML implementation, without exposing vendor symbols to this boundary.
DistributedSvdBackend BuildCustomDistributedSvdBackend(
    DistributedSvdCapabilities capabilities,
    DistributedSvdProviderFunctions functions);

DistributedSvdBackendSet BuildDistributedSvdBackendSet(
    std::vector<std::unique_ptr<DistributedSvdBackend>> backends);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_SVD_BACKEND_H_
