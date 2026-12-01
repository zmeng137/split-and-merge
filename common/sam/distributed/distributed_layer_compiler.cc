#include "distributed/distributed_layer_compiler.h"
#include "contracts/json_no_allocation_teardown.h"

#include "contracts/gate_matrix.h"
#include "contracts/sha256.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "distributed/distributed_logical_layer_tasks.h"
namespace sam::distributed {
namespace {
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    HashByte(hash, byte);
  }
}

void HashDouble(std::uint64_t *hash, double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  HashWord(hash, bits);
}

void ValidateContext(const DistributedLayerCompilerContext &context) {
  if (context.capability_snapshot_fingerprint == 0 ||
      context.route_policy_fingerprint == 0 ||
      context.memory_policy_fingerprint == 0 ||
      context.publication_policy_fingerprint == 0 ||
      context.max_cross_block_occurrences != 1) {
    throw sam::local::LocalInputError(
        "distributed layer compiler context is not qualified");
  }
}

void HashRetention(std::uint64_t *hash,
                   const runner::RetentionPolicy &policy) noexcept {
  HashWord(hash, policy.index());
  std::visit(
      [hash](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, runner::ToleranceOnlyRetention>) {
          HashDouble(hash, value.trunc_tol);
        } else if constexpr (
            std::is_same_v<T, runner::ToleranceWithCapRetention>) {
          HashDouble(hash, value.trunc_tol);
          HashWord(hash, value.chi_max);
        }
      },
      policy);
}

void HashNormSchedule(std::uint64_t *hash,
                      const runner::NormSchedule &schedule) noexcept {
  HashWord(hash, schedule.index());
  std::visit(
      [hash](const auto &value) {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, runner::SelectedLayers>) {
          HashWord(hash, value.layer_ordinals.size());
          for (const std::size_t layer : value.layer_ordinals) {
            HashWord(hash, layer);
          }
        } else if constexpr (std::is_same_v<T, runner::EveryKLayers>) {
          HashWord(hash, value.k);
        }
      },
      schedule);
}

std::uint64_t PlanFingerprint(
    const CircuitIR &circuit, std::size_t layer_ordinal,
    std::uint64_t source_generation, std::uint64_t partition_fingerprint,
    const std::vector<DistributedPlannedTask> &tasks,
    const std::vector<DistributedExecutionWave> &waves,
    const runner::RetentionPolicy &retention,
    const runner::NormSchedule &norm,
    const DistributedLayerCompilerContext &context,
    const std::vector<CompiledOperationReceipt> &compiled_operations,
    bool bind_stage6_lineage) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-layer-plan.v1");
  HashString(&hash, circuit.fingerprint);
  HashWord(&hash, layer_ordinal);
  HashWord(&hash, source_generation);
  HashWord(&hash, partition_fingerprint);
  HashWord(&hash, context.capability_snapshot_fingerprint);
  HashWord(&hash, context.route_policy_fingerprint);
  HashWord(&hash, context.memory_policy_fingerprint);
  HashWord(&hash, context.publication_policy_fingerprint);
  HashWord(&hash, context.max_cross_block_occurrences);
  HashRetention(&hash, retention);
  HashNormSchedule(&hash, norm);
  HashWord(&hash, tasks.size());
  for (const auto &task : tasks) {
    HashWord(&hash, task.fingerprint());
  }
  HashWord(&hash, waves.size());
  for (const auto &wave : waves) {
    HashWord(&hash, wave.fingerprint());
  }
  if (bind_stage6_lineage) {
    HashString(&hash, "sam.stage6.compiled-lineage.v1");
    HashWord(&hash, compiled_operations.size());
    for (const auto &operation : compiled_operations) {
      HashString(&hash, operation.operation_id);
      HashWord(&hash, static_cast<std::uint8_t>(operation.kind));
      HashWord(&hash, operation.source_gate_ids.size());
      for (const std::string &id : operation.source_gate_ids) {
        HashString(&hash, id);
      }
      HashWord(&hash, operation.ordered_sites.size());
      for (const std::size_t site : operation.ordered_sites) {
        HashWord(&hash, site);
      }
      HashString(&hash, operation.matrix_sha256);
      HashWord(&hash, operation.wave_ordinal.has_value());
      if (operation.wave_ordinal.has_value()) {
        HashWord(&hash, *operation.wave_ordinal);
      }
      HashWord(&hash, operation.task_ordinal.has_value());
      if (operation.task_ordinal.has_value()) {
        HashWord(&hash, *operation.task_ordinal);
      }
      HashString(&hash, operation.fusion_order);
      HashWord(&hash, operation.skip_reason.has_value());
      if (operation.skip_reason.has_value()) {
        HashString(&hash, *operation.skip_reason);
      }
    }
  }
  return hash;
}

} // namespace

DistributedLayerPlan DistributedLayerCompiler::Compile(
    const CircuitIR& circuit,std::size_t layer_ordinal,const DistributedBlockMps& state,
    runner::RetentionPolicy retention_policy,runner::NormSchedule norm_schedule,
    const DistributedLayerCompilerContext& context,const CircuitLoweringLineage* lineage) {
  if(!state.formal_bound() || state.partition_identity()==nullptr)
    throw sam::local::LocalInputError("distributed layer compiler input identity is invalid");
  return CompileMetadata(circuit,layer_ordinal,state.source_circuit_fingerprint(),
      state.partition_identity()->ordered_blocks(),state.state_generation(),
      state.partition_identity()->fingerprint(),std::move(retention_policy),std::move(norm_schedule),context,lineage);
}
DistributedLayerPlan DistributedLayerCompiler::CompileMetadata(
    const CircuitIR& circuit,std::size_t layer_ordinal,const std::string& source_circuit_fingerprint,
    const std::vector<DistributedPartitionBlockInput>& blocks,
    std::uint64_t source_generation,std::uint64_t partition_fingerprint,
    runner::RetentionPolicy retention_policy,runner::NormSchedule norm_schedule,
    const DistributedLayerCompilerContext& context,const CircuitLoweringLineage* lowering_lineage) {
  CircuitIR authenticated;
  sam::ScopedOwnedJsonTeardown teardown(authenticated.provenance);
  try {
    authenticated = ValidateCircuitIRObject(circuit);
  } catch (const std::invalid_argument &error) {
    throw sam::local::LocalInputError(error.what());
  }
  std::optional<CircuitLoweringLineage> authenticated_lineage;
  if (lowering_lineage != nullptr) {
    try {
      authenticated_lineage =
          ValidateCircuitLoweringLineage(*lowering_lineage, authenticated);
    } catch (const std::invalid_argument &error) {
      throw sam::local::LocalInputError(error.what());
    }
  }
  ValidateContext(context);
  if (layer_ordinal >= authenticated.layers.size() ||
      source_circuit_fingerprint != authenticated.fingerprint ||
      blocks.empty()) {
    throw sam::local::LocalInputError(
        "distributed layer compiler input identity is invalid");
  }
  retention_policy =
      runner::ValidateRetentionPolicy(std::move(retention_policy));
  norm_schedule = runner::CanonicalizeNormSchedule(
      std::move(norm_schedule), authenticated.layers.size());
  const auto* layer_lineage=authenticated_lineage?&authenticated_lineage->layers.at(layer_ordinal):nullptr;
  auto lowered=LowerMetadata(circuit,layer_ordinal,blocks,source_generation,partition_fingerprint,layer_lineage);
  const auto fingerprint=PlanFingerprint(authenticated,layer_ordinal,source_generation,partition_fingerprint,
      lowered.tasks,lowered.waves,retention_policy,norm_schedule,context,lowered.operations,authenticated_lineage.has_value());
  CompiledLayerReceipt receipt{layer_ordinal,authenticated.fingerprint,fingerprint,std::move(lowered.operations)};
  return DistributedLayerPlan(authenticated.fingerprint,layer_ordinal,source_generation,partition_fingerprint,
      std::move(lowered.tasks),std::move(lowered.waves),std::move(retention_policy),std::move(norm_schedule),
      context.max_cross_block_occurrences,fingerprint,std::move(receipt));
}
std::size_t DistributedLayerCompiler::MetadataStorageBytes(const DistributedLayerPlan& p) {
  auto n=sam::local::CheckedAdd({sizeof(p),detail::LogicalLayerStorageBytes(p.canonical_tasks_,p.waves_,p.compiled_receipt_.operations),
      p.circuit_fingerprint_.capacity(),p.compiled_receipt_.circuit_fingerprint.capacity()});
  if(const auto* selected=std::get_if<runner::SelectedLayers>(&p.norm_schedule_))
    n=sam::local::CheckedAdd({n,sam::local::CheckedMultiply({selected->layer_ordinals.capacity(),sizeof(std::size_t)})});
  return n;
}
} // namespace sam::distributed
