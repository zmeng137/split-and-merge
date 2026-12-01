#ifndef SAM_DISTRIBUTED_PRODUCT_OCCURRENCE_PLANNING_H_
#define SAM_DISTRIBUTED_PRODUCT_OCCURRENCE_PLANNING_H_

#include "distributed/adaptive_core_svd_orchestrator.h"
#include "distributed/distributed_publication_types.h"
#include "local/truncation_policy.h"
#include "resource/core_svd_backend_registry.h"
#include "resource/factorization_mapping_estimator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sam::local {
class CrossBlockGateTask;
}

namespace sam::distributed {

class DistributedBlockMps;
class FixedPartitionBackendFactory;

/// Portable layout and retention choices for one product occurrence.
///
/// Circuit and partition input validation belongs to the product input
/// template. This value controls only the already-authenticated numerical
/// occurrence.
struct ProductOccurrencePlanningConfig {
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::vector<std::size_t> rank_order;
  std::size_t local_root_logical_rank;
  std::size_t maximum_chunk_elements;
  std::optional<sam::local::TruncationConfig> truncation;
  DistributedPublicationClass publication_class;
  /// When present, resolve dmax from each occurrence's actual full rank.
  /// Mutually exclusive with `truncation`.
  std::optional<double> tolerance_only_reference = std::nullopt;
};

/// Move-only current-generation geometry prepared without MPI/backend calls.
class ProductOccurrenceGeometry final {
 public:
  ProductOccurrenceGeometry(ProductOccurrenceGeometry &&) noexcept;
  ProductOccurrenceGeometry &operator=(ProductOccurrenceGeometry &&) noexcept;
  ProductOccurrenceGeometry(const ProductOccurrenceGeometry &) = delete;
  ProductOccurrenceGeometry &operator=(const ProductOccurrenceGeometry &) =
      delete;
  ~ProductOccurrenceGeometry();

  std::uint64_t state_generation() const noexcept;
  std::size_t world_size() const noexcept;
  std::size_t full_rank() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::size_t left_target_local_position() const noexcept;
  std::size_t right_target_local_position() const noexcept;
  const sam::resource::CrossBlockFactorizationShape &shape() const noexcept;
  const GateLayout &left_gate_layout() const noexcept;
  const GateLayout &right_gate_layout() const noexcept;
  const FactorizationLayout &left_factorization_layout() const noexcept;
  const FactorizationLayout &right_factorization_layout() const noexcept;
  const FactorizationLayout &core_layout() const noexcept;
  const GateLayout &left_successor_prototype() const noexcept;
  const GateLayout &right_successor_prototype() const noexcept;
  const std::vector<double> &middle_lambda() const noexcept;

  /// Copies the immutable geometry into the existing Stage 3 input value.
  AdaptiveOccurrencePlanInput BuildPlanInput() const;

 private:
  class Impl;
  explicit ProductOccurrenceGeometry(std::unique_ptr<Impl> impl);
  friend ProductOccurrenceGeometry PrepareProductOccurrenceGeometry(
      const sam::local::CrossBlockGateTask &, const DistributedBlockMps &,
      const ProductOccurrencePlanningConfig &);
  std::unique_ptr<Impl> impl_;
};

/// Derives exact current-state geometry without entering MPI or a backend.
ProductOccurrenceGeometry PrepareProductOccurrenceGeometry(
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state,
    const ProductOccurrencePlanningConfig &config);

/// Move-only complete input/mapping/registry bundle for one occurrence.
class PreparedProductOccurrence final {
 public:
  PreparedProductOccurrence(PreparedProductOccurrence &&) noexcept;
  PreparedProductOccurrence &operator=(PreparedProductOccurrence &&) noexcept;
  PreparedProductOccurrence(const PreparedProductOccurrence &) = delete;
  PreparedProductOccurrence &operator=(const PreparedProductOccurrence &) =
      delete;
  ~PreparedProductOccurrence();

  const AdaptiveOccurrencePlanInput &input() const noexcept;
  const sam::resource::CertifiedMappingTable &mappings() const noexcept;
  const sam::resource::CoreSvdBackendRegistry &registry() const noexcept;
  std::uint64_t geometry_fingerprint() const noexcept;
  std::uint64_t fingerprint() const noexcept;

  /// Transfers the single-use Stage 3 logical input exactly once.
  AdaptiveOccurrencePlanInput TakeInput();

 private:
  class Impl;
  explicit PreparedProductOccurrence(std::unique_ptr<Impl> impl);
  friend PreparedProductOccurrence BuildPreparedProductOccurrence(
      const ProductOccurrenceGeometry &, const FixedPartitionBackendFactory &,
      std::size_t);
  std::unique_ptr<Impl> impl_;
};

/// Runs exact local and, when present, distributed backend workspace queries.
/// Distributed provider queries may be collective; callers must first agree
/// the geometry/request fingerprint on every rank.
PreparedProductOccurrence BuildPreparedProductOccurrence(
    const ProductOccurrenceGeometry &geometry,
    const FixedPartitionBackendFactory &backends,
    std::size_t per_rank_budget_bytes);

/// Convenience entry for single-rank callers. Multi-rank product execution
/// must use the two-step API so it can agree geometry before backend queries.
PreparedProductOccurrence PrepareProductOccurrence(
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state,
    const ProductOccurrencePlanningConfig &config,
    const FixedPartitionBackendFactory &backends,
    std::size_t per_rank_budget_bytes);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PRODUCT_OCCURRENCE_PLANNING_H_
