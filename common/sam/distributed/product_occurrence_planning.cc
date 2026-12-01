#include "distributed/product_occurrence_planning.h"

#include "distributed/tolerance_only_reference_run.h"

#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_svd_backend.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "local/cross_block_gate_plan.h"
#include "local/factorization_method_catalog.h"
#include "local/lapack_factorization_backend.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "resource/cross_block_factorization_shape.h"
#include "resource/thread_mapping.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace sam::distributed {
#if defined(SAM_WORLD_PLANNING_TEST_HOOKS)
namespace test_support { void BeforeProductLocalQuery(); }
#endif
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::string_view kScheduleVersion =
    "sam.product-occurrence.schedule.v1";
constexpr std::string_view kGateLayoutVersion =
    "sam.product-occurrence.gate-layout.v1";
constexpr std::string_view kFactorizationLayoutVersion =
    "sam.product-occurrence.factorization-layout.v1";
constexpr std::string_view kCoreLayoutVersion =
    "sam.product-occurrence.core-layout.v1";
constexpr std::string_view kLocalBackendId = "local-lapack";
constexpr std::string_view kDistributedBackendId =
    "netlib-scalapack-pzgesvd";
constexpr std::string_view kLocalMappingId =
    "sam.product-occurrence.local-direct-svd.v1";
constexpr std::string_view kDistributedMappingId =
    "sam.product-occurrence.distributed-direct-svd.v1";
constexpr std::string_view kLocalMappingLayoutVersion =
    "sam.product-occurrence.local-layout.v1";
constexpr std::string_view kDistributedMappingLayoutVersion =
    "sam.product-occurrence.block-cyclic-layout.v1";

void HashU64(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int byte = 0; byte < 8; ++byte) {
    *hash ^= static_cast<std::uint8_t>(value >> (8U * byte));
    *hash *= kFnvPrime;
  }
}

void HashString(std::uint64_t *hash, std::string_view value) noexcept {
  HashU64(hash, value.size());
  for (const char byte : value) {
    *hash ^= static_cast<unsigned char>(byte);
    *hash *= kFnvPrime;
  }
}

std::uint64_t DoubleBits(double value) noexcept {
  static_assert(sizeof(value) == sizeof(std::uint64_t));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) noexcept {
  HashU64(hash, values.size());
  for (const auto value : values) HashU64(hash, value);
}

std::uint64_t SuccessorGeneration(std::uint64_t generation) {
  if (generation == std::numeric_limits<std::uint64_t>::max()) {
    throw sam::local::ResourceLimit(
        "product occurrence generation is not incrementable");
  }
  return generation + 1;
}

std::vector<LogicalTensorShard> ShardsForBlock(
    const DistributedBlockMps &state, std::size_t block_id) {
  std::vector<LogicalTensorShard> shards;
  for (const auto &shard : state.manifest()) {
    if (shard.block_id() == block_id) shards.push_back(shard);
  }
  if (shards.empty()) {
    throw sam::local::LocalInputError(
        "product occurrence block is absent from the manifest");
  }
  return shards;
}

TensorShape ShapeForBlock(const std::vector<LogicalTensorShard> &shards) {
  return TensorShape(shards.front().global_shape());
}

const DistributedSchmidtBond &FindMiddleBond(
    const DistributedBlockMps &state, std::size_t left_block_id,
    std::size_t right_block_id) {
  const DistributedSchmidtBond *found = nullptr;
  for (const auto &bond : state.bonds()) {
    if (bond.left_block_id() == left_block_id &&
        bond.right_block_id() == right_block_id) {
      if (found != nullptr) {
        throw sam::local::InternalFault(
            "product occurrence middle bond is duplicated");
      }
      found = &bond;
    }
  }
  if (found == nullptr) {
    throw sam::local::LocalInputError(
        "product occurrence middle bond is absent");
  }
  return *found;
}

std::size_t NextWorkspaceBlockId(const DistributedBlockMps &state) {
  std::size_t maximum = 0;
  for (const auto &shard : state.manifest()) {
    maximum = std::max(maximum, shard.block_id());
  }
  if (maximum == std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "product occurrence workspace block id is unavailable");
  }
  return maximum + 1;
}

GateLayout BuildSuccessorPrototype(
    const GateLayout &source, const std::size_t bond_axis,
    const std::size_t full_rank, const std::uint64_t generation) {
  std::vector<LogicalTensorShard> successors;
  successors.reserve(source.shards().size());
  for (const auto &shard : source.shards()) {
    const auto &shape = shard.global_shape();
    const auto &range = shard.logical_range();
    if (shape.rank() != 3 || bond_axis >= shape.rank() ||
        range.begin().at(bond_axis) != 0 ||
        range.extent().at(bond_axis) != shape.extents().at(bond_axis)) {
      throw sam::local::LocalInputError(
          "product occurrence does not support partitioned bond axes");
    }
    auto extents = shape.extents();
    auto begin = range.begin();
    auto extent = range.extent();
    extents.at(bond_axis) = full_rank;
    extent.at(bond_axis) = full_rank;
    const auto successor_shape =
        BuildTensorShape(std::move(extents), DistributedScalarType::kComplex128);
    const auto successor = BuildLogicalTensorShard(
        {shard.shard_id(), shard.block_id(), generation, successor_shape,
         BuildTensorIndexRange(successor_shape, std::move(begin),
                               std::move(extent)),
         shard.process_group_id(), shard.owner_rank(), 0});
    successors.push_back(successor);
  }
  return BuildGateLayout(std::string(kGateLayoutVersion),
                         source.process_group_id(), source.world_size(),
                         std::move(successors), true);
}

struct ProductEvents final {
  std::uint64_t local_gather;
  FixedPartitionScheduleEvents common;
};

ProductEvents BuildEvents(const DistributedBlockMps &state,
                          const sam::local::CrossBlockGateTask &task,
                          std::uint64_t partition_fingerprint) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.product-occurrence.events.v1");
  HashString(&hash, state.source_circuit_fingerprint());
  HashU64(&hash, partition_fingerprint);
  HashU64(&hash, state.state_generation());
  HashU64(&hash, task.layer_index());
  HashU64(&hash, task.gate_ordinal());
  HashU64(&hash, task.left_block_id());
  HashU64(&hash, task.right_block_id());
  const std::uint64_t base = (hash & ~UINT64_C(63)) == 0
                                 ? UINT64_C(64)
                                 : (hash & ~UINT64_C(63));
  return {base + 6,
          FixedPartitionScheduleEvents{
              base + 1, base + 2, base + 3, base + 4, base + 5,
              std::nullopt, base + 7, base + 8, base + 9, base + 10,
              base + 11, base + 12, base + 13, base + 14, base + 15}};
}

sam::resource::FactorizationThreadPlan DirectSvdThreadPlan() {
  return sam::resource::BuildFactorizationThreadPlan(
      sam::local::ExactFactorizationMethod::kDirectSvd,
      {{sam::resource::FactorizationPhase::kDirectSvd, 1, 1}});
}

std::uint64_t WorkUnits(const sam::local::FactorizationProblem &problem) {
  static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t));
  return static_cast<std::uint64_t>(sam::local::CheckedMultiply(
      {problem.rows(), problem.columns(), problem.rank_upper_bound()}));
}

sam::resource::MappingRecordInput CertifiedRecord(
    const sam::local::FactorizationProblem &problem,
    std::size_t active_ranks, std::array<std::size_t, 2> grid,
    std::string mapping_id, std::string layout_version,
    std::vector<sam::resource::PerRankMemoryBreakdownInput> per_rank_memory,
    std::uint64_t orchestration_ticks, std::size_t messages,
    std::size_t communication_bytes) {
  return {sam::resource::BuildFactorizationMappingRequest(
              problem, sam::local::ExactFactorizationMethod::kDirectSvd,
              active_ranks, grid, sam::resource::MemoryTier::kDdr,
              DirectSvdThreadPlan(), std::move(mapping_id),
              std::move(layout_version)),
          sam::resource::MappingSupport::kCertified,
          sam::resource::MappingRejectionCode::kNone,
          "",
          sam::resource::MappingEstimateProvenance::kBackendQuery,
          std::move(per_rank_memory),
          sam::resource::IntegerCostBreakdownInput{
              WorkUnits(problem), 0, 0, orchestration_ticks},
          messages,
          communication_bytes};
}

std::uint64_t RegistryFingerprint(
    const sam::resource::CoreSvdBackendRegistry &registry) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.product-occurrence.registry.v1");
  HashString(&hash, registry.version());
  HashU64(&hash, registry.capabilities().size());
  for (const auto &entry : registry.capabilities()) {
    HashString(&hash, entry.backend_id());
    HashString(&hash, entry.mapping_id());
    HashString(&hash, entry.layout_version());
    HashU64(&hash, static_cast<std::uint64_t>(entry.placement()));
    HashU64(&hash, static_cast<std::uint64_t>(entry.readiness()));
  }
  return hash;
}

}  // namespace

class ProductOccurrenceGeometry::Impl final {
 public:
  Impl(std::uint64_t state_generation_value, std::size_t world_size_value,
       std::size_t full_rank_value, std::uint64_t fingerprint_value,
       ProductOccurrencePlanningConfig config_value,
       std::uint64_t partition_fingerprint_value, ProductEvents events_value,
       std::size_t left_target_local_position_value,
       std::size_t right_target_local_position_value,
       const sam::resource::CrossBlockFactorizationShape &shape_value,
       const GateLayout &left_gate_value, const GateLayout &right_gate_value,
       const FactorizationLayout &left_factor_value,
       const FactorizationLayout &right_factor_value,
       const FactorizationLayout &core_value,
       const GateLayout &left_successor_value,
       const GateLayout &right_successor_value,
       std::vector<double> middle_lambda_value)
      : state_generation(state_generation_value),
        world_size(world_size_value),
        full_rank(full_rank_value),
        fingerprint(fingerprint_value),
        config(std::move(config_value)),
        partition_fingerprint(partition_fingerprint_value),
        events(events_value),
        left_target_local_position(left_target_local_position_value),
        right_target_local_position(right_target_local_position_value),
        shape(shape_value),
        left_gate(left_gate_value),
        right_gate(right_gate_value),
        left_factor(left_factor_value),
        right_factor(right_factor_value),
        core(core_value),
        left_successor(left_successor_value),
        right_successor(right_successor_value),
        middle_lambda(std::move(middle_lambda_value)) {}

  std::uint64_t state_generation;
  std::size_t world_size;
  std::size_t full_rank;
  std::uint64_t fingerprint;
  ProductOccurrencePlanningConfig config;
  std::uint64_t partition_fingerprint;
  ProductEvents events;
  std::size_t left_target_local_position;
  std::size_t right_target_local_position;
  sam::resource::CrossBlockFactorizationShape shape;
  GateLayout left_gate;
  GateLayout right_gate;
  FactorizationLayout left_factor;
  FactorizationLayout right_factor;
  FactorizationLayout core;
  GateLayout left_successor;
  GateLayout right_successor;
  std::vector<double> middle_lambda;
};

ProductOccurrenceGeometry::ProductOccurrenceGeometry(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
ProductOccurrenceGeometry::ProductOccurrenceGeometry(
    ProductOccurrenceGeometry &&) noexcept = default;
ProductOccurrenceGeometry &ProductOccurrenceGeometry::operator=(
    ProductOccurrenceGeometry &&) noexcept = default;
ProductOccurrenceGeometry::~ProductOccurrenceGeometry() = default;

std::uint64_t ProductOccurrenceGeometry::state_generation() const noexcept {
  return impl_->state_generation;
}
std::size_t ProductOccurrenceGeometry::world_size() const noexcept {
  return impl_->world_size;
}
std::size_t ProductOccurrenceGeometry::full_rank() const noexcept {
  return impl_->full_rank;
}
std::uint64_t ProductOccurrenceGeometry::fingerprint() const noexcept {
  return impl_->fingerprint;
}
std::size_t ProductOccurrenceGeometry::left_target_local_position()
    const noexcept {
  return impl_->left_target_local_position;
}
std::size_t ProductOccurrenceGeometry::right_target_local_position()
    const noexcept {
  return impl_->right_target_local_position;
}
const sam::resource::CrossBlockFactorizationShape &
ProductOccurrenceGeometry::shape() const noexcept {
  return impl_->shape;
}
const GateLayout &ProductOccurrenceGeometry::left_gate_layout() const noexcept {
  return impl_->left_gate;
}
const GateLayout &ProductOccurrenceGeometry::right_gate_layout() const noexcept {
  return impl_->right_gate;
}
const FactorizationLayout &
ProductOccurrenceGeometry::left_factorization_layout() const noexcept {
  return impl_->left_factor;
}
const FactorizationLayout &
ProductOccurrenceGeometry::right_factorization_layout() const noexcept {
  return impl_->right_factor;
}
const FactorizationLayout &ProductOccurrenceGeometry::core_layout()
    const noexcept {
  return impl_->core;
}
const GateLayout &ProductOccurrenceGeometry::left_successor_prototype()
    const noexcept {
  return impl_->left_successor;
}
const GateLayout &ProductOccurrenceGeometry::right_successor_prototype()
    const noexcept {
  return impl_->right_successor;
}
const std::vector<double> &ProductOccurrenceGeometry::middle_lambda()
    const noexcept {
  return impl_->middle_lambda;
}

AdaptiveOccurrencePlanInput ProductOccurrenceGeometry::BuildPlanInput() const {
  return BuildAdaptiveOccurrencePlanInput(AdaptiveOccurrencePlanInputSource{
      std::string(kScheduleVersion), impl_->partition_fingerprint,
      impl_->config.local_root_logical_rank,
      impl_->config.maximum_chunk_elements,
      impl_->left_target_local_position,
      impl_->right_target_local_position, impl_->events.local_gather,
      impl_->events.common, &impl_->shape, &impl_->left_gate,
      &impl_->right_gate, &impl_->left_factor, &impl_->right_factor,
      &impl_->core, &impl_->left_successor, &impl_->right_successor,
      impl_->middle_lambda, impl_->config.truncation, 0,
      impl_->config.publication_class});
}

ProductOccurrenceGeometry PrepareProductOccurrenceGeometry(
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state,
    const ProductOccurrencePlanningConfig &config) {
  if (!state.formal_bound() || state.partition_identity() == nullptr ||
      state.world_size() == 0 || config.maximum_chunk_elements == 0 ||
      config.local_root_logical_rank >= state.world_size() ||
      (config.truncation.has_value() &&
       config.tolerance_only_reference.has_value())) {
    throw sam::local::LocalInputError(
        "product occurrence state/configuration is incomplete");
  }
  const auto &partition = *state.partition_identity();
  const auto &blocks = partition.ordered_blocks();
  if (task.right_block_index() != task.left_block_index() + 1 ||
      task.left_block_index() >= blocks.size() ||
      task.right_block_index() >= blocks.size() ||
      blocks[task.left_block_index()].block_id != task.left_block_id() ||
      blocks[task.right_block_index()].block_id != task.right_block_id() ||
      blocks[task.left_block_index()].physical_site_ids.empty() ||
      blocks[task.right_block_index()].physical_site_ids.empty()) {
    throw sam::local::LocalInputError(
        "product occurrence task does not match the formal partition");
  }
  const sam::local::EndpointBinding *left_endpoint = nullptr;
  const sam::local::EndpointBinding *right_endpoint = nullptr;
  for (const auto *endpoint :
       {&task.first_endpoint(), &task.second_endpoint()}) {
    if (endpoint->side() == sam::local::BlockSide::kLeft) {
      left_endpoint = endpoint;
    } else if (endpoint->side() == sam::local::BlockSide::kRight) {
      right_endpoint = endpoint;
    }
  }
  const auto &left_sites =
      blocks[task.left_block_index()].physical_site_ids;
  const auto &right_sites =
      blocks[task.right_block_index()].physical_site_ids;
  if (left_endpoint == nullptr || right_endpoint == nullptr ||
      left_endpoint->local_position() >= left_sites.size() ||
      right_endpoint->local_position() >= right_sites.size() ||
      left_sites[left_endpoint->local_position()] != left_endpoint->site() ||
      right_sites[right_endpoint->local_position()] !=
          right_endpoint->site()) {
    throw sam::local::LocalInputError(
        "product occurrence endpoints do not match their block axes");
  }
  if (sam::local::CheckedMultiply(
          {config.process_grid[0], config.process_grid[1]}) !=
          state.world_size() ||
      config.rank_order.size() != state.world_size()) {
    throw sam::local::LocalInputError(
        "product occurrence process grid does not match the state");
  }

  const auto left_shards = ShardsForBlock(state, task.left_block_id());
  const auto right_shards = ShardsForBlock(state, task.right_block_id());
  const auto left_shape = ShapeForBlock(left_shards);
  const auto right_shape = ShapeForBlock(right_shards);
  if (left_shape.rank() != 3 || right_shape.rank() != 3 ||
      left_shape.extents()[1] != sam::local::CheckedPowerOfTwo(
                                     blocks[task.left_block_index()]
                                         .physical_site_ids.size()) ||
      right_shape.extents()[1] != sam::local::CheckedPowerOfTwo(
                                      blocks[task.right_block_index()]
                                          .physical_site_ids.size()) ||
      left_shape.extents()[2] != right_shape.extents()[0]) {
    throw sam::local::LocalInputError(
        "product occurrence block shapes do not match the partition/bond");
  }
  const auto &middle =
      FindMiddleBond(state, task.left_block_id(), task.right_block_id());
  if (middle.state_generation() != state.state_generation() ||
      middle.singular_values().size() != left_shape.extents()[2]) {
    throw sam::local::LocalInputError(
        "product occurrence Schmidt spectrum does not match the state");
  }
  for (const double value : middle.singular_values()) {
    if (!std::isfinite(value) || value < 0.0) {
      throw sam::local::NumericalFailure(
          "product occurrence Schmidt spectrum is invalid");
    }
  }

  const auto shape = sam::resource::BuildCrossBlockFactorizationShape(
      blocks[task.left_block_index()].physical_site_ids.size(),
      blocks[task.right_block_index()].physical_site_ids.size(),
      left_shape.extents()[0], left_shape.extents()[2],
      right_shape.extents()[2]);
  const auto left_gate = BuildGateLayout(
      std::string(kGateLayoutVersion), state.process_group_id(),
      state.world_size(), left_shards, true);
  const auto right_gate = BuildGateLayout(
      std::string(kGateLayoutVersion), state.process_group_id(),
      state.world_size(), right_shards, true);
  const auto left_factor = BuildFactorizationLayout(
      std::string(kFactorizationLayoutVersion), state.process_group_id(),
      task.left_block_id(), left_shape,
      FactorizationSide::kLeftBoundaryQr, config.process_grid,
      config.tile_shape, config.rank_order);
  const auto right_factor = BuildFactorizationLayout(
      std::string(kFactorizationLayoutVersion), state.process_group_id(),
      task.right_block_id(), right_shape,
      FactorizationSide::kRightBoundaryLq, config.process_grid,
      config.tile_shape, config.rank_order);
  const auto core_source_shape = BuildTensorShape(
      {shape.core_rows(), 2, shape.right_thin_rank()},
      DistributedScalarType::kComplex128);
  const auto core = BuildFactorizationLayout(
      std::string(kCoreLayoutVersion), state.process_group_id(),
      NextWorkspaceBlockId(state), core_source_shape,
      FactorizationSide::kLeftBoundaryQr, config.process_grid,
      config.tile_shape, config.rank_order);
  if (core.global_matrix_shape() !=
      std::array<std::size_t, 2>{shape.core_rows(),
                                 shape.core_columns()}) {
    throw sam::local::InternalFault(
        "product occurrence core layout shape is inconsistent");
  }
  const auto full_rank =
      std::min(shape.core_rows(), shape.core_columns());
  auto resolved_config = config;
  if (resolved_config.tolerance_only_reference.has_value()) {
    resolved_config.truncation = ResolveToleranceOnlyReferenceConfig(
        {*resolved_config.tolerance_only_reference}, full_rank);
  }
  const auto successor_generation =
      SuccessorGeneration(state.state_generation());
  const auto left_successor = BuildSuccessorPrototype(
      left_gate, 2, full_rank, successor_generation);
  const auto right_successor = BuildSuccessorPrototype(
      right_gate, 0, full_rank, successor_generation);
  const auto events = BuildEvents(state, task, partition.partition_fingerprint());

  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.product-occurrence.geometry.v2");
  HashString(&fingerprint, state.source_circuit_fingerprint());
  HashU64(&fingerprint, partition.partition_fingerprint());
  HashU64(&fingerprint, state.state_generation());
  HashU64(&fingerprint, task.layer_index());
  HashU64(&fingerprint, task.gate_ordinal());
  HashU64(&fingerprint, task.left_block_id());
  HashU64(&fingerprint, task.right_block_id());
  HashU64(&fingerprint, left_endpoint->local_position());
  HashU64(&fingerprint, right_endpoint->local_position());
  for (const auto &value : task.matrix()) {
    HashU64(&fingerprint, DoubleBits(value.real()));
    HashU64(&fingerprint, DoubleBits(value.imag()));
  }
  HashU64(&fingerprint, left_gate.fingerprint());
  HashU64(&fingerprint, right_gate.fingerprint());
  HashU64(&fingerprint, left_factor.fingerprint());
  HashU64(&fingerprint, right_factor.fingerprint());
  HashU64(&fingerprint, core.fingerprint());
  HashU64(&fingerprint, left_successor.fingerprint());
  HashU64(&fingerprint, right_successor.fingerprint());
  HashU64(&fingerprint, middle.checksum());
  HashU64(&fingerprint, resolved_config.local_root_logical_rank);
  HashU64(&fingerprint, resolved_config.maximum_chunk_elements);
  HashU64(&fingerprint, resolved_config.truncation.has_value() ? 1 : 0);
  if (resolved_config.truncation) {
    HashU64(&fingerprint, resolved_config.truncation->dmax);
    HashU64(&fingerprint,
            DoubleBits(resolved_config.truncation->trunc_tol));
  }
  HashU64(&fingerprint,
          resolved_config.tolerance_only_reference.has_value() ? 1 : 0);
  HashU64(&fingerprint,
          static_cast<std::uint64_t>(resolved_config.publication_class));
  HashU64(&fingerprint, resolved_config.process_grid[0]);
  HashU64(&fingerprint, resolved_config.process_grid[1]);
  HashU64(&fingerprint, resolved_config.tile_shape[0]);
  HashU64(&fingerprint, resolved_config.tile_shape[1]);
  HashSizes(&fingerprint, resolved_config.rank_order);

  return ProductOccurrenceGeometry(std::make_unique<
      ProductOccurrenceGeometry::Impl>(
      state.state_generation(), state.world_size(), full_rank, fingerprint,
      std::move(resolved_config), partition.partition_fingerprint(), events,
      left_endpoint->local_position(), right_endpoint->local_position(), shape,
      left_gate,
      right_gate, left_factor, right_factor, core, left_successor,
      right_successor, middle.singular_values()));
}

class PreparedProductOccurrence::Impl final {
 public:
  Impl(AdaptiveOccurrencePlanInput input_value,
       const sam::resource::CertifiedMappingTable &mappings_value,
       const sam::resource::CoreSvdBackendRegistry &registry_value,
       std::uint64_t geometry_fingerprint_value,
       std::uint64_t fingerprint_value)
      : input(std::move(input_value)),
        mappings(mappings_value),
        registry(registry_value),
        geometry_fingerprint(geometry_fingerprint_value),
        fingerprint(fingerprint_value) {}

  std::optional<AdaptiveOccurrencePlanInput> input;
  sam::resource::CertifiedMappingTable mappings;
  sam::resource::CoreSvdBackendRegistry registry;
  std::uint64_t geometry_fingerprint;
  std::uint64_t fingerprint;
};

PreparedProductOccurrence::PreparedProductOccurrence(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
PreparedProductOccurrence::PreparedProductOccurrence(
    PreparedProductOccurrence &&) noexcept = default;
PreparedProductOccurrence &PreparedProductOccurrence::operator=(
    PreparedProductOccurrence &&) noexcept = default;
PreparedProductOccurrence::~PreparedProductOccurrence() = default;

const AdaptiveOccurrencePlanInput &PreparedProductOccurrence::input()
    const noexcept {
  return *impl_->input;
}
const sam::resource::CertifiedMappingTable &
PreparedProductOccurrence::mappings() const noexcept {
  return impl_->mappings;
}
const sam::resource::CoreSvdBackendRegistry &
PreparedProductOccurrence::registry() const noexcept {
  return impl_->registry;
}
std::uint64_t PreparedProductOccurrence::geometry_fingerprint()
    const noexcept {
  return impl_->geometry_fingerprint;
}
std::uint64_t PreparedProductOccurrence::fingerprint() const noexcept {
  return impl_->fingerprint;
}
AdaptiveOccurrencePlanInput PreparedProductOccurrence::TakeInput() {
  if (!impl_->input.has_value()) {
    throw sam::local::InternalFault(
        "prepared product occurrence input was already consumed");
  }
  auto result = std::move(*impl_->input);
  impl_->input.reset();
  return result;
}

PreparedProductOccurrence BuildPreparedProductOccurrence(
    const ProductOccurrenceGeometry &geometry,
    const FixedPartitionBackendFactory &backends,
    std::size_t per_rank_budget_bytes) {
  std::optional<sam::local::FactorizationProblem> prepared_problem;
  std::size_t local_peak = 0;
  std::uint64_t query_identity = kFnvOffset;
  std::exception_ptr failure;
  try {
#if defined(SAM_WORLD_PLANNING_TEST_HOOKS)
    test_support::BeforeProductLocalQuery();
#endif
    if (per_rank_budget_bytes == 0) {
      throw sam::local::LocalInputError(
          "product occurrence per-rank budget must be positive");
    }
    prepared_problem.emplace(sam::local::BuildFactorizationProblem(
        geometry.shape().core_rows(), geometry.shape().core_columns(),
        geometry.full_rank()));
    const auto& problem = *prepared_problem;
    const auto *local = backends.FindLocalCoreSvd(kLocalBackendId);
    if (local == nullptr) {
      throw sam::local::LocalInputError(
          "product occurrence local LAPACK backend is unavailable");
    }
    sam::local::LapackExactFactorizationBackend local_exact(*local);
    local_peak = local_exact.PeakWorkspaceBytes(
        sam::local::ExactFactorizationMethod::kDirectSvd, problem.rows(),
        problem.columns());

    HashString(&query_identity, "sam.product-occurrence.backend-query.v1");
    const auto &local_descriptor = local->descriptor();
    HashString(&query_identity, kLocalBackendId);
    HashU64(&query_identity,
            static_cast<std::uint64_t>(local_descriptor.kind));
    HashString(&query_identity, local_descriptor.name);
    HashU64(&query_identity,
            static_cast<std::uint64_t>(local_descriptor.integer_abi));
    HashU64(&query_identity, local_descriptor.complex128_bytes);
    HashU64(&query_identity, local_descriptor.complex128_alignment);
    HashU64(&query_identity,
            local_descriptor.supports_thin_complex_svd ? 1 : 0);
    HashU64(&query_identity,
            local_descriptor.supports_thin_complex_qr ? 1 : 0);
    HashU64(&query_identity, local_peak);

  } catch (...) {
    failure = std::current_exception();
  }
  backends.AgreePlanningPreparation(failure);
  const auto& problem = *prepared_problem;
  // Agree all local LAPACK preparation before the distributed provider query.
  // Mapping/registry allocations below are caught by the caller agreement.
  const auto *distributed =
      backends.FindDistributedCoreSvd(kDistributedBackendId);
  std::unique_ptr<DistributedSvdExecutionPlan> distributed_plan;
  if (distributed != nullptr) {
    const auto plan =
        distributed->Plan(geometry.core_layout(), per_rank_budget_bytes);
    distributed_plan =
        std::make_unique<DistributedSvdExecutionPlan>(plan);
  }

  std::vector<sam::resource::MappingRecordInput> records;
  records.push_back(CertifiedRecord(
      problem, 1, {1, 1}, std::string(kLocalMappingId),
      std::string(kLocalMappingLayoutVersion),
      {{0, 0, local_peak, 0, 0, 0, 0}}, 1, 0, 0));
  std::vector<sam::resource::CoreSvdBackendCapabilityInput> capabilities;
  capabilities.push_back(
      {std::string(kLocalBackendId), std::string(kLocalMappingId),
       std::string(kLocalMappingLayoutVersion),
       sam::resource::CoreSvdPlacement::kLocalNode,
       sam::resource::CoreSvdBackendReadiness::kPlatformVerified});

  if (distributed != nullptr && distributed_plan != nullptr) {
    const auto &plan = *distributed_plan;
    const auto &descriptor = distributed->capabilities();
    HashU64(&query_identity, 1);
    HashU64(&query_identity, static_cast<std::uint64_t>(descriptor.kind));
    HashString(&query_identity, descriptor.backend_id);
    HashString(&query_identity, descriptor.provider_version);
    HashString(&query_identity, descriptor.build_manifest);
    HashString(&query_identity, descriptor.validation_manifest);
    HashU64(&query_identity,
            static_cast<std::uint64_t>(descriptor.readiness));
    HashU64(&query_identity,
            static_cast<std::uint64_t>(descriptor.integer_abi));
    HashU64(&query_identity, descriptor.complex128_bytes);
    HashU64(&query_identity, descriptor.complex128_alignment);
    HashU64(&query_identity,
            descriptor.supports_economy_complex_svd ? 1 : 0);
    HashU64(&query_identity,
            descriptor.supports_block_cyclic_layout ? 1 : 0);
    HashU64(&query_identity,
            descriptor.supports_exact_workspace_estimate ? 1 : 0);
    HashU64(&query_identity, plan.fingerprint());
    HashU64(&query_identity, plan.estimate().resident_bytes_per_rank);
    HashU64(&query_identity, plan.estimate().temporary_bytes_per_rank);
    HashU64(&query_identity, plan.estimate().output_bytes_per_rank);
    HashU64(&query_identity,
            plan.estimate().communication_staging_bytes_per_rank);
    HashU64(&query_identity,
            plan.estimate().safety_reserve_bytes_per_rank);
    HashU64(&query_identity, plan.estimate().total_peak_bytes_per_rank);
    std::vector<sam::resource::PerRankMemoryBreakdownInput> memory(
        geometry.world_size(),
        {0, 0, plan.estimate().total_peak_bytes_per_rank, 0, 0, 0, 0});
    records.push_back(CertifiedRecord(
        problem, geometry.world_size(), geometry.core_layout().process_grid(),
        std::string(kDistributedMappingId),
        std::string(kDistributedMappingLayoutVersion), std::move(memory),
        geometry.world_size(), 0, 0));
    capabilities.push_back(
        {std::string(kDistributedBackendId),
         std::string(kDistributedMappingId),
         std::string(kDistributedMappingLayoutVersion),
         sam::resource::CoreSvdPlacement::kDistributed,
         sam::resource::CoreSvdBackendReadiness::kPlatformVerified});
  } else {
    HashU64(&query_identity, 0);
  }

  const auto mappings = sam::resource::BuildCertifiedMappingTable(
      "sam.product-occurrence.mapping-table.v1", "integer-work-units",
      std::move(records));
  const auto registry = sam::resource::BuildCoreSvdBackendRegistry(
      "sam.product-occurrence.registry.v1", std::move(capabilities));
  std::uint64_t fingerprint = kFnvOffset;
  HashString(&fingerprint, "sam.product-occurrence.prepared.v1");
  HashU64(&fingerprint, geometry.fingerprint());
  HashU64(&fingerprint, query_identity);
  HashString(&fingerprint,
             sam::resource::DescribeCertifiedMappingTable(mappings));
  HashU64(&fingerprint, RegistryFingerprint(registry));
  return PreparedProductOccurrence(
      std::make_unique<PreparedProductOccurrence::Impl>(
          geometry.BuildPlanInput(), mappings, registry,
          geometry.fingerprint(), fingerprint));
}

PreparedProductOccurrence PrepareProductOccurrence(
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state,
    const ProductOccurrencePlanningConfig &config,
    const FixedPartitionBackendFactory &backends,
    std::size_t per_rank_budget_bytes) {
  const auto geometry = PrepareProductOccurrenceGeometry(task, state, config);
  return BuildPreparedProductOccurrence(geometry, backends,
                                        per_rank_budget_bytes);
}

}  // namespace sam::distributed
