#include "distributed/fixed_partition_execution_schedule.h"

#include "local/factorization_method_catalog.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint8_t value, std::uint64_t *hash) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}
void HashU64(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}
void HashSize(std::size_t value, std::uint64_t *hash) noexcept {
  HashU64(static_cast<std::uint64_t>(value), hash);
}
void HashString(const std::string &value, std::uint64_t *hash) noexcept {
  HashSize(value.size(), hash);
  for (const unsigned char byte : value) HashByte(byte, hash);
}

std::vector<std::size_t> GroupRankOrder(std::size_t size) {
  std::vector<std::size_t> result(size);
  for (std::size_t rank = 0; rank < size; ++rank) result[rank] = rank;
  return result;
}

bool SameTensorShape(const TensorShape &left, const TensorShape &right) {
  return left.scalar_type() == right.scalar_type() &&
         left.extents() == right.extents();
}

void RequireGateAndFactorizationBinding(
    const GateLayout &gate_layout, const FactorizationLayout &factorization,
    FactorizationSide side, const std::string &process_group_id,
    std::size_t group_size, const std::vector<std::size_t> &rank_order,
    std::array<std::size_t, 2> expected_shape) {
  if (gate_layout.process_group_id() != process_group_id ||
      gate_layout.world_size() != group_size || gate_layout.shards().empty() ||
      factorization.process_group_id() != process_group_id ||
      factorization.side() != side ||
      factorization.rank_order() != rank_order ||
      factorization.source_block_id() != gate_layout.shards().front().block_id()
      || !SameTensorShape(factorization.source_tensor_shape(),
                          gate_layout.shards().front().global_shape()) ||
      factorization.global_matrix_shape() != expected_shape) {
    throw sam::local::LocalInputError(
        "gate and factorization layouts do not match the fixed partition");
  }
}

void RequireRedistributionBinding(
    const RedistributionPlan &plan, const GateLayout &source,
    const FactorizationLayout &destination, std::uint64_t event_id,
    const std::string &process_group_id) {
  if (plan.process_group_id() != process_group_id ||
      plan.source_layout_fingerprint() != source.fingerprint() ||
      plan.destination_layout_fingerprint() != destination.fingerprint() ||
      plan.completion_event_id() != event_id) {
    throw sam::local::LocalInputError(
        "redistribution plan does not match the schedule layouts");
  }
}

void RequireEvents(const FixedPartitionScheduleEvents &events,
                   sam::resource::CoreSvdPlacement placement) {
  std::vector<std::uint64_t> order{
      events.left_redistribution,
      events.right_redistribution,
      events.left_orthogonalization,
      events.right_orthogonalization,
      events.core_construction};
  if (placement == sam::resource::CoreSvdPlacement::kLocalNode) {
    if (!events.local_core_gather) {
      throw sam::local::LocalInputError(
          "local core SVD requires an ordered gather event");
    }
    order.push_back(*events.local_core_gather);
  } else if (placement == sam::resource::CoreSvdPlacement::kDistributed) {
    if (events.local_core_gather) {
      throw sam::local::LocalInputError(
          "distributed core SVD must not contain a local gather event");
    }
  } else {
    throw sam::local::InternalFault("unknown core SVD placement");
  }
  order.insert(order.end(),
               {events.core_svd,
                events.left_back_transform,
                events.right_back_transform,
                events.left_reverse_redistribution,
                events.right_reverse_redistribution,
                events.candidate_construction,
                events.manifest_exchange,
                events.candidate_agreement,
                events.commit_ready});
  for (std::size_t index = 1; index < order.size(); ++index) {
    if (order[index - 1] >= order[index]) {
      throw sam::local::LocalInputError(
          "fixed-partition schedule event order is invalid");
    }
  }
}

std::size_t TierBudget(const sam::resource::FactorizationMappingRequest &request,
                       const sam::resource::ResourceEnvelope &resources) {
  switch (request.memory_tier()) {
    case sam::resource::MemoryTier::kHbm:
      if (resources.hbm_bytes_per_rank() == 0) {
        throw sam::local::ResourceLimit(
            "selected HBM mapping has no normalized HBM budget");
      }
      return resources.hbm_bytes_per_rank();
    case sam::resource::MemoryTier::kDdr:
      return resources.ddr_bytes_per_rank();
    default:
      throw sam::local::InternalFault("unknown selected memory tier");
  }
}

}  // namespace

LocalCoreGatherPlan LocalCoreGatherPlan::Build(
    const CoreConstructionPlan &core_plan, std::size_t root_logical_rank,
    std::size_t max_chunk_elements, std::uint64_t completion_event_id) {
  const auto global_shape = core_plan.core_shape();
  const auto process_grid = core_plan.process_grid();
  const auto tile_shape = core_plan.tile_shape();
  const auto &rank_order = core_plan.rank_order();
  const auto &source_sizes = core_plan.core_elements_per_rank();
  const std::size_t expected_total = sam::local::CheckedMultiply(
      {global_shape[0], global_shape[1]});
  std::vector<std::vector<bool>> source_seen;
  source_seen.reserve(source_sizes.size());
  for (const std::size_t source_size : source_sizes) {
    source_seen.emplace_back(source_size, false);
  }
  std::vector<bool> destination_seen(expected_total, false);
  std::vector<CoreGatherChunk> chunks;
  std::size_t total = 0;
  std::size_t ordinal = 0;
  for (std::size_t row = 0; row < global_shape[0]; ++row) {
    for (std::size_t column = 0; column < global_shape[1]; ++column) {
      const auto source = LocateBlockCyclicElement(
          global_shape, process_grid, tile_shape, rank_order, row, column);
      const std::size_t destination = sam::local::CheckedAdd(
          {sam::local::CheckedMultiply({row, global_shape[1]}), column});
      if (source.logical_rank >= source_seen.size() ||
          source.local_element_offset >=
              source_seen[source.logical_rank].size() ||
          destination_seen[destination] ||
          source_seen[source.logical_rank][source.local_element_offset]) {
        throw sam::local::InternalFault(
            "local core gather coordinate coverage is inconsistent");
      }
      destination_seen[destination] = true;
      source_seen[source.logical_rank][source.local_element_offset] = true;
      total = sam::local::CheckedAdd({total, std::size_t{1}});

      bool extend = false;
      if (!chunks.empty()) {
        const auto &previous = chunks.back();
        extend = previous.source_logical_rank == source.logical_rank &&
                 previous.destination_logical_rank == root_logical_rank &&
                 previous.element_count < max_chunk_elements &&
                 previous.source_element_offset <=
                     std::numeric_limits<std::size_t>::max() -
                         previous.element_count &&
                 previous.destination_element_offset <=
                     std::numeric_limits<std::size_t>::max() -
                         previous.element_count &&
                 previous.source_element_offset + previous.element_count ==
                     source.local_element_offset &&
                 previous.destination_element_offset + previous.element_count ==
                     destination;
      }
      if (extend) {
        ++chunks.back().element_count;
      } else {
        chunks.push_back({source.logical_rank, root_logical_rank,
                          source.local_element_offset, 1, ordinal++,
                          destination});
      }
    }
  }
  if (total != expected_total ||
      std::find(destination_seen.begin(), destination_seen.end(), false) !=
          destination_seen.end()) {
    throw sam::local::InternalFault(
        "local core gather does not cover every global destination");
  }
  for (const auto &rank_seen : source_seen) {
    if (std::find(rank_seen.begin(), rank_seen.end(), false) !=
        rank_seen.end()) {
      throw sam::local::InternalFault(
          "local core gather does not consume every local source element");
    }
  }
  return LocalCoreGatherPlan(root_logical_rank, max_chunk_elements,
                             std::move(chunks), total,
                             completion_event_id);
}

LocalCoreGatherPlan::LocalCoreGatherPlan(
    std::size_t root_logical_rank, std::size_t max_chunk_elements,
    std::vector<CoreGatherChunk> chunks, std::size_t total_elements,
    std::uint64_t completion_event_id)
    : root_logical_rank_(root_logical_rank),
      max_chunk_elements_(max_chunk_elements),
      chunks_(std::move(chunks)),
      total_elements_(total_elements),
      completion_event_id_(completion_event_id) {}

std::size_t LocalCoreGatherPlan::root_logical_rank() const noexcept {
  return root_logical_rank_;
}
std::size_t LocalCoreGatherPlan::max_chunk_elements() const noexcept {
  return max_chunk_elements_;
}
const std::vector<CoreGatherChunk> &LocalCoreGatherPlan::chunks()
    const noexcept {
  return chunks_;
}
std::size_t LocalCoreGatherPlan::total_elements() const noexcept {
  return total_elements_;
}
std::uint64_t LocalCoreGatherPlan::completion_event_id() const noexcept {
  return completion_event_id_;
}

class FixedPartitionExecutionSchedule::Impl {
 public:
  Impl(FixedPartitionExecutionScheduleInput input,
       ProcessGroupPlacement placement,
       sam::resource::CoreSvdPlacement core_svd_placement,
       std::string core_svd_backend_id, std::size_t per_rank_budget_bytes,
       RedistributionPlan left_redistribution,
       RedistributionPlan right_redistribution,
       const OrthogonalizationPlan &left_orthogonalization,
       const OrthogonalizationPlan &right_orthogonalization,
       const CoreConstructionPlan &core_construction,
       std::optional<LocalCoreGatherPlan> local_core_gather,
       const DistributedSvdExecutionPlan *distributed_svd_plan,
       std::uint64_t fingerprint)
      : input_(std::move(input)),
        placement_(placement),
        core_svd_placement_(core_svd_placement),
        core_svd_backend_id_(std::move(core_svd_backend_id)),
        per_rank_budget_bytes_(per_rank_budget_bytes),
        left_redistribution_(std::move(left_redistribution)),
        right_redistribution_(std::move(right_redistribution)),
        left_orthogonalization_(left_orthogonalization),
        right_orthogonalization_(right_orthogonalization),
        core_construction_(core_construction),
        local_core_gather_(std::move(local_core_gather)),
        distributed_svd_plan_(distributed_svd_plan == nullptr
                                  ? std::nullopt
                                  : std::optional<DistributedSvdExecutionPlan>(
                                        *distributed_svd_plan)),
        fingerprint_(fingerprint) {}

  FixedPartitionExecutionScheduleInput input_;
  ProcessGroupPlacement placement_;
  sam::resource::CoreSvdPlacement core_svd_placement_;
  std::string core_svd_backend_id_;
  std::size_t per_rank_budget_bytes_;
  RedistributionPlan left_redistribution_;
  RedistributionPlan right_redistribution_;
  OrthogonalizationPlan left_orthogonalization_;
  OrthogonalizationPlan right_orthogonalization_;
  CoreConstructionPlan core_construction_;
  std::optional<LocalCoreGatherPlan> local_core_gather_;
  std::optional<DistributedSvdExecutionPlan> distributed_svd_plan_;
  std::uint64_t fingerprint_;
};

FixedPartitionExecutionSchedule::FixedPartitionExecutionSchedule(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
FixedPartitionExecutionSchedule::FixedPartitionExecutionSchedule(
    FixedPartitionExecutionSchedule &&) noexcept = default;
FixedPartitionExecutionSchedule::~FixedPartitionExecutionSchedule() = default;

const std::string &FixedPartitionExecutionSchedule::schedule_version()
    const noexcept { return impl_->input_.schedule_version; }
const std::string &FixedPartitionExecutionSchedule::circuit_fingerprint()
    const noexcept { return impl_->input_.circuit_fingerprint; }
std::uint64_t FixedPartitionExecutionSchedule::partition_fingerprint()
    const noexcept { return impl_->input_.partition_fingerprint; }
std::uint64_t FixedPartitionExecutionSchedule::state_generation()
    const noexcept { return impl_->input_.state_generation; }
std::size_t FixedPartitionExecutionSchedule::layer_ordinal() const noexcept {
  return impl_->input_.layer_ordinal;
}
std::size_t FixedPartitionExecutionSchedule::gate_ordinal() const noexcept {
  return impl_->input_.gate_ordinal;
}
const ProcessGroupPlacement &FixedPartitionExecutionSchedule::placement()
    const noexcept { return impl_->placement_; }
const std::vector<std::size_t> &
FixedPartitionExecutionSchedule::svd_participant_logical_ranks()
    const noexcept { return impl_->input_.svd_participant_logical_ranks; }
sam::resource::CoreSvdPlacement
FixedPartitionExecutionSchedule::core_svd_placement() const noexcept {
  return impl_->core_svd_placement_;
}
const std::string &FixedPartitionExecutionSchedule::core_svd_backend_id()
    const noexcept { return impl_->core_svd_backend_id_; }
std::size_t FixedPartitionExecutionSchedule::per_rank_budget_bytes()
    const noexcept { return impl_->per_rank_budget_bytes_; }
const RedistributionPlan &
FixedPartitionExecutionSchedule::left_redistribution() const noexcept {
  return impl_->left_redistribution_;
}
const RedistributionPlan &
FixedPartitionExecutionSchedule::right_redistribution() const noexcept {
  return impl_->right_redistribution_;
}
const OrthogonalizationPlan &
FixedPartitionExecutionSchedule::left_orthogonalization() const noexcept {
  return impl_->left_orthogonalization_;
}
const OrthogonalizationPlan &
FixedPartitionExecutionSchedule::right_orthogonalization() const noexcept {
  return impl_->right_orthogonalization_;
}
const CoreConstructionPlan &
FixedPartitionExecutionSchedule::core_construction() const noexcept {
  return impl_->core_construction_;
}
const LocalCoreGatherPlan *
FixedPartitionExecutionSchedule::local_core_gather() const noexcept {
  return impl_->local_core_gather_ ? &*impl_->local_core_gather_ : nullptr;
}
const DistributedSvdExecutionPlan *
FixedPartitionExecutionSchedule::distributed_svd_plan() const noexcept {
  return impl_->distributed_svd_plan_ ? &*impl_->distributed_svd_plan_ : nullptr;
}
const FixedPartitionScheduleEvents &FixedPartitionExecutionSchedule::events()
    const noexcept { return impl_->input_.events; }
std::uint64_t FixedPartitionExecutionSchedule::fingerprint() const noexcept {
  return impl_->fingerprint_;
}

FixedPartitionExecutionSchedule BuildFixedPartitionExecutionSchedule(
    FixedPartitionExecutionScheduleInput input,
    const sam::resource::CoreSvdPlan &core_svd_plan,
    const sam::resource::ResourceEnvelope &resources,
    const ProcessGroupPlacement &placement,
    const sam::resource::CrossBlockFactorizationShape &shape,
    const GateLayout &left_gate_layout,
    const GateLayout &right_gate_layout,
    const FactorizationLayout &left_factorization_layout,
    const FactorizationLayout &right_factorization_layout,
    const FactorizationLayout &core_layout,
    RedistributionPlan left_redistribution,
    RedistributionPlan right_redistribution,
    const std::vector<double> &middle_lambda,
    const sam::Matrix4 &gate,
    const FixedPartitionBackendFactory &backends) {
  if (input.schedule_version.empty() || input.circuit_fingerprint.empty() ||
      input.partition_fingerprint == 0 || input.max_chunk_elements == 0 ||
      placement.ranks().empty() ||
      core_svd_plan.inventory_version() != resources.inventory_version() ||
      core_svd_plan.inventory_fingerprint() !=
          resources.inventory_fingerprint() ||
      core_svd_plan.allocation_version() != resources.allocation_version() ||
      placement.inventory_version() != resources.inventory_version() ||
      placement.inventory_fingerprint() != resources.inventory_fingerprint() ||
      placement.allocation_version() != resources.allocation_version()) {
    throw sam::local::LocalInputError(
        "fixed-partition schedule resource provenance is invalid");
  }
  const auto &selected = core_svd_plan.selected();
  const auto &mapping = selected.resource().request();
  if (mapping.method() != sam::local::ExactFactorizationMethod::kDirectSvd ||
      core_svd_plan.problem().rows() != shape.core_rows() ||
      core_svd_plan.problem().columns() != shape.core_columns() ||
      mapping.process_grid()[0] == 0 || mapping.process_grid()[1] == 0 ||
      sam::local::CheckedMultiply(
          {mapping.process_grid()[0], mapping.process_grid()[1]}) !=
          mapping.active_ranks()) {
    throw sam::local::LocalInputError(
        "selected core SVD mapping does not match the cross-block core");
  }
  const std::size_t budget = TierBudget(mapping, resources);
  if (!selected.resource().max_per_rank_peak_bytes() ||
      *selected.resource().max_per_rank_peak_bytes() > budget) {
    throw sam::local::ResourceLimit(
        "selected core SVD mapping exceeds the bound resource budget");
  }

  std::vector<std::size_t> participants =
      input.svd_participant_logical_ranks;
  std::sort(participants.begin(), participants.end());
  if (participants.size() != mapping.active_ranks() ||
      std::adjacent_find(participants.begin(), participants.end()) !=
          participants.end() ||
      (!participants.empty() && participants.back() >= placement.ranks().size())) {
    throw sam::local::LocalInputError(
        "core SVD participant subset does not match selected mapping");
  }
  for (const auto rank : participants) {
    const auto &placed = placement.ranks()[rank];
    const std::size_t quota = mapping.memory_tier() ==
                                      sam::resource::MemoryTier::kHbm
                                  ? placed.hbm_quota_bytes()
                                  : placed.ddr_quota_bytes();
    if (quota < budget) {
      throw sam::local::LocalInputError(
          "placed rank quota is smaller than normalized budget");
    }
  }

  const auto group_order = GroupRankOrder(placement.ranks().size());
  const std::array<std::size_t, 2> left_shape{
      shape.left_matrix_rows(), shape.left_matrix_columns()};
  const std::array<std::size_t, 2> right_shape{
      shape.right_matrix_rows(), shape.right_matrix_columns()};
  const std::array<std::size_t, 2> core_shape{
      shape.core_rows(), shape.core_columns()};
  RequireGateAndFactorizationBinding(
      left_gate_layout, left_factorization_layout,
      FactorizationSide::kLeftBoundaryQr, placement.process_group_id(),
      placement.ranks().size(), group_order, left_shape);
  RequireGateAndFactorizationBinding(
      right_gate_layout, right_factorization_layout,
      FactorizationSide::kRightBoundaryLq, placement.process_group_id(),
      placement.ranks().size(), group_order, right_shape);
  if (core_layout.process_group_id() != placement.process_group_id() ||
      core_layout.rank_order() != group_order ||
      core_layout.global_matrix_shape() != core_shape ||
      left_factorization_layout.process_grid() != core_layout.process_grid() ||
      right_factorization_layout.process_grid() != core_layout.process_grid()) {
    throw sam::local::LocalInputError(
        "core layout does not match the owning process group");
  }
  RequireEvents(input.events, core_svd_plan.placement());
  RequireRedistributionBinding(
      left_redistribution, left_gate_layout, left_factorization_layout,
      input.events.left_redistribution, placement.process_group_id());
  RequireRedistributionBinding(
      right_redistribution, right_gate_layout, right_factorization_layout,
      input.events.right_redistribution, placement.process_group_id());

  const auto left_plan = backends.orthogonalization().Plan(
      left_factorization_layout, TriangularFactorStorage::kBlockCyclic, budget);
  const auto right_plan = backends.orthogonalization().Plan(
      right_factorization_layout, TriangularFactorStorage::kBlockCyclic,
      budget);
  const auto core_plan = backends.core_construction().Plan(
      shape, left_plan, right_plan, middle_lambda, gate, core_layout, budget);

  std::optional<LocalCoreGatherPlan> gather;
  const DistributedSvdExecutionPlan *distributed_plan_pointer = nullptr;
  std::optional<DistributedSvdExecutionPlan> distributed_plan;
  if (core_svd_plan.placement() ==
      sam::resource::CoreSvdPlacement::kLocalNode) {
    if (mapping.active_ranks() != 1 || mapping.process_grid() !=
            std::array<std::size_t, 2>{1, 1} ||
        backends.FindLocalCoreSvd(core_svd_plan.backend_id()) == nullptr) {
      throw sam::local::LocalInputError(
          "local core SVD route has no exact local backend binding");
    }
    gather = LocalCoreGatherPlan::Build(
        core_plan, input.svd_participant_logical_ranks.front(),
        input.max_chunk_elements, *input.events.local_core_gather);
    const std::size_t expected_total = sam::local::CheckedMultiply(
        {shape.core_rows(), shape.core_columns()});
    if (gather->total_elements() != expected_total) {
      throw sam::local::InternalFault(
          "local core gather does not cover the complete core");
    }
  } else if (core_svd_plan.placement() ==
             sam::resource::CoreSvdPlacement::kDistributed) {
    if (input.svd_participant_logical_ranks != group_order ||
        mapping.process_grid() != core_layout.process_grid()) {
      throw sam::local::LocalInputError(
          "distributed core SVD must cover the complete core layout");
    }
    const auto *backend =
        backends.FindDistributedCoreSvd(core_svd_plan.backend_id());
    if (backend == nullptr) {
      throw sam::local::LocalInputError(
          "distributed core SVD route has no exact backend binding");
    }
    const auto planned = backend->Plan(core_layout, budget);
    distributed_plan.emplace(planned);
    distributed_plan_pointer = &*distributed_plan;
  } else {
    throw sam::local::InternalFault("unknown core SVD placement");
  }

  std::uint64_t fingerprint = kFnvOffset;
  HashString("sam.fixed_partition_execution_schedule.v2", &fingerprint);
  HashString(input.schedule_version, &fingerprint);
  HashString(input.circuit_fingerprint, &fingerprint);
  HashU64(input.partition_fingerprint, &fingerprint);
  HashU64(input.state_generation, &fingerprint);
  HashSize(input.layer_ordinal, &fingerprint);
  HashSize(input.gate_ordinal, &fingerprint);
  HashU64(placement.fingerprint(), &fingerprint);
  HashString(sam::resource::DescribeCoreSvdPlan(core_svd_plan),
             &fingerprint);
  HashString(core_svd_plan.registry_version(), &fingerprint);
  HashString(mapping.mapping_id(), &fingerprint);
  HashString(mapping.layout_version(), &fingerprint);
  HashString(core_svd_plan.backend_id(), &fingerprint);
  HashSize(static_cast<std::size_t>(core_svd_plan.placement()), &fingerprint);
  HashSize(budget, &fingerprint);
  HashSize(input.svd_participant_logical_ranks.size(), &fingerprint);
  for (const auto rank : input.svd_participant_logical_ranks) {
    HashSize(rank, &fingerprint);
  }
  HashSize(input.max_chunk_elements, &fingerprint);
  HashU64(left_redistribution.source_layout_fingerprint(), &fingerprint);
  HashU64(left_redistribution.destination_layout_fingerprint(), &fingerprint);
  HashU64(right_redistribution.source_layout_fingerprint(), &fingerprint);
  HashU64(right_redistribution.destination_layout_fingerprint(), &fingerprint);
  HashU64(left_redistribution.fingerprint(), &fingerprint);
  HashU64(right_redistribution.fingerprint(), &fingerprint);
  HashU64(left_plan.fingerprint(), &fingerprint);
  HashU64(right_plan.fingerprint(), &fingerprint);
  HashU64(core_plan.fingerprint(), &fingerprint);
  if (gather) {
    HashSize(gather->root_logical_rank(), &fingerprint);
    HashSize(gather->max_chunk_elements(), &fingerprint);
    HashSize(gather->total_elements(), &fingerprint);
    HashSize(gather->chunks().size(), &fingerprint);
    for (const auto &chunk : gather->chunks()) {
      HashSize(chunk.source_logical_rank, &fingerprint);
      HashSize(chunk.destination_logical_rank, &fingerprint);
      HashSize(chunk.source_element_offset, &fingerprint);
      HashSize(chunk.destination_element_offset, &fingerprint);
      HashSize(chunk.element_count, &fingerprint);
      HashSize(chunk.ordinal, &fingerprint);
    }
  }
  if (distributed_plan) HashU64(distributed_plan->fingerprint(), &fingerprint);
  HashU64(input.events.left_redistribution, &fingerprint);
  HashU64(input.events.right_redistribution, &fingerprint);
  HashU64(input.events.left_orthogonalization, &fingerprint);
  HashU64(input.events.right_orthogonalization, &fingerprint);
  HashU64(input.events.core_construction, &fingerprint);
  HashU64(input.events.local_core_gather.value_or(0), &fingerprint);
  HashU64(input.events.core_svd, &fingerprint);
  HashU64(input.events.left_back_transform, &fingerprint);
  HashU64(input.events.right_back_transform, &fingerprint);
  HashU64(input.events.left_reverse_redistribution, &fingerprint);
  HashU64(input.events.right_reverse_redistribution, &fingerprint);
  HashU64(input.events.candidate_construction, &fingerprint);
  HashU64(input.events.manifest_exchange, &fingerprint);
  HashU64(input.events.candidate_agreement, &fingerprint);
  HashU64(input.events.commit_ready, &fingerprint);

  return FixedPartitionExecutionSchedule(std::make_unique<
      FixedPartitionExecutionSchedule::Impl>(
      std::move(input), placement, core_svd_plan.placement(),
      core_svd_plan.backend_id(), budget, std::move(left_redistribution),
      std::move(right_redistribution), left_plan, right_plan, core_plan,
      std::move(gather), distributed_plan_pointer, fingerprint));
}

}  // namespace sam::distributed
