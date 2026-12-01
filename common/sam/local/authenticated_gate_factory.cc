#include "local/authenticated_gate_factory.h"

#include "local/local_errors.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sam::local {
namespace {

std::size_t BlockId(const DenseBlockMps &state,
                    const SiteLocation &location) {
  return state.block(location.block_index).block_id();
}

bool AreAdjacent(const std::size_t first, const std::size_t second) noexcept {
  const std::size_t left = std::min(first, second);
  const std::size_t right = std::max(first, second);
  return right - left == 1;
}

}  // namespace

FixedPartitionLayerSchedule FixedPartitionTaskFactory::BuildSchedule(
    const CircuitIR &ir, std::size_t layer_index, const DenseBlockMps &state) {
  CircuitIR authenticated;
  try {
    authenticated = ValidateCircuitIRObject(ir);
  } catch (const std::invalid_argument &error) {
    throw LocalInputError(error.what());
  }
  if (layer_index >= authenticated.layers.size()) {
    throw LocalInputError("requested layer index is outside the CircuitIR");
  }
  if (state.source_circuit_fingerprint() != authenticated.fingerprint ||
      state.partition_identity().circuit_fingerprint() !=
          authenticated.fingerprint) {
    throw LocalInputError(
        "fixed partition schedule circuit fingerprint mismatch");
  }

  // Canonical validation may sort arrays. Traverse the authenticated caller's
  // original occurrence vectors instead.
  const EntanglingLayer &layer = ir.layers[layer_index];
  std::vector<FixedPartitionTask> tasks;
  tasks.reserve(layer.fused_two_site_gates.size() +
                layer.unfused_one_site_gates.size());
  std::size_t cross_task_count = 0;

  for (std::size_t ordinal = 0;
       ordinal < layer.fused_two_site_gates.size(); ++ordinal) {
    const TwoSiteGate &gate = layer.fused_two_site_gates[ordinal];
    const SiteLocation first = state.LocateSite(gate.sites.first);
    const SiteLocation second = state.LocateSite(gate.sites.second);
    if (first.block_index == second.block_index) {
      tasks.emplace_back(AuthenticatedLocalTwoSiteTask(
          layer_index, ordinal, first.block_index, BlockId(state, first),
          EndpointBinding(gate.sites.first, BlockSide::kLeft,
                          first.local_position),
          EndpointBinding(gate.sites.second, BlockSide::kLeft,
                          second.local_position),
          gate.fused_matrix));
      continue;
    }
    if (!AreAdjacent(first.block_index, second.block_index)) {
      throw LocalInputError(
          "cross-block gate endpoints must occupy adjacent blocks");
    }
    const std::size_t left = std::min(first.block_index, second.block_index);
    const std::size_t right = std::max(first.block_index, second.block_index);
    tasks.emplace_back(CrossBlockGateTask(
        layer_index, ordinal, left, right, state.block(left).block_id(),
        state.block(right).block_id(),
        EndpointBinding(
            gate.sites.first,
            first.block_index == left ? BlockSide::kLeft : BlockSide::kRight,
            first.local_position),
        EndpointBinding(gate.sites.second,
                        second.block_index == left ? BlockSide::kLeft
                                                   : BlockSide::kRight,
                        second.local_position),
        gate.fused_matrix));
    ++cross_task_count;
  }

  for (std::size_t ordinal = 0;
       ordinal < layer.unfused_one_site_gates.size(); ++ordinal) {
    const OneSiteGate &gate = layer.unfused_one_site_gates[ordinal];
    const SiteLocation location = state.LocateSite(gate.site);
    tasks.emplace_back(AuthenticatedLocalOneSiteTask(
        layer_index, ordinal, location.block_index, BlockId(state, location),
        EndpointBinding(gate.site, BlockSide::kLeft,
                        location.local_position),
        gate.matrix));
  }

  return FixedPartitionLayerSchedule(
      authenticated.fingerprint, layer_index, state.partition_identity(),
      std::move(tasks), cross_task_count);
}

CrossBlockGatePlan FixedPartitionTaskFactory::BuildCrossPlan(
    const FixedPartitionLayerSchedule &schedule) {
  std::vector<CrossBlockGateTask> cross_tasks;
  cross_tasks.reserve(schedule.cross_task_count());
  for (const FixedPartitionTask &task : schedule.tasks()) {
    if (const auto *cross = std::get_if<CrossBlockGateTask>(&task)) {
      cross_tasks.push_back(*cross);
    }
  }
  if (cross_tasks.size() != schedule.cross_task_count()) {
    throw InternalFault("fixed partition cross-task count is inconsistent");
  }
  return CrossBlockGatePlan(
      schedule.circuit_fingerprint(), schedule.layer_index(),
      schedule.partition_identity(), std::move(cross_tasks));
}

}  // namespace sam::local
