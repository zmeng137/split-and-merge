#include "distributed/native_resident_flow.h"
#include "distributed/distributed_circuit_runner.h"

#include "benchmark/compute_probe.h"
#include "benchmark/performance_profile.h"
#include "distributed/collective_transport.h"
#include "distributed/collective_replicated_regroup.h"
#include "distributed/persistent_regroup_operations.h"
#include "benchmark/live_probe.h"
#include "distributed/distributed_checkpoint.h"
#include "distributed/distributed_checkpoint_io.h"
#include "distributed/distributed_layer_session.h"
#include "distributed/distributed_norm.h"
#include "distributed/distributed_publication.h"
#include "distributed/fixed_partition_backend_factory.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift != 64; shift += 8) {
    HashByte(hash,
             static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) HashByte(hash, byte);
}

void HashDouble(std::uint64_t *hash, double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  HashWord(hash, bits);
}

std::uint64_t DomainFingerprint(const char *domain) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, domain);
  return hash;
}

std::uint64_t RunnerEvent(const char *domain, std::size_t ordinal) noexcept {
  std::uint64_t hash = DomainFingerprint(domain);
  HashWord(&hash, ordinal);
  return hash;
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
          if (value.fixed_rank) HashWord(hash,UINT64_C(0x424f4e444f4e4c59));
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

void HashLoweringLineage(std::uint64_t *hash,
                         const CircuitLoweringLineage *lineage) noexcept {
  if (lineage == nullptr) return;
  HashString(hash, "sam.stage6.runner-lowering-lineage.v1");
  HashString(hash, lineage->source_resolved_fingerprint);
  HashString(hash, lineage->transport_circuit_fingerprint);
  HashWord(hash, lineage->layers.size());
  for (const auto &layer : lineage->layers) {
    HashWord(hash, layer.transport_layer_index);
    HashWord(hash, layer.logical_entangling_layer_id.has_value());
    if (layer.logical_entangling_layer_id.has_value()) {
      HashString(hash, *layer.logical_entangling_layer_id);
    }
    HashWord(hash, layer.synthetic_terminal);
    for (const auto &site : layer.one_site_sources) {
      HashWord(hash, site.site);
      for (const std::string &id : site.source_gate_ids) {
        HashString(hash, id);
      }
    }
    for (const auto &edge : layer.two_site_sources) {
      HashWord(hash, edge.sites.first);
      HashWord(hash, edge.sites.second);
      HashString(hash, edge.source_gate_id);
      HashString(hash, edge.source_name);
      HashWord(hash, edge.synthetic_identity);
    }
  }
}

void HashDynamicPartitionSchedule(
    std::uint64_t *hash, const DistributedRunOptions &options) noexcept {
  if (options.dynamic_partition_schedule == nullptr) return;
  HashString(hash, "sam.runner.dynamic-partition.v1");
  HashString(hash, options.dynamic_partition_schedule->fingerprint);
  HashWord(hash, options.regroup_memory_bytes_per_rank);
  HashWord(hash, options.regroup_transfer_tile_elements);
  if (options.regroup_task_executor != nullptr) {
    HashString(hash, "sam.runner.regroup-task-executor.v1");
    HashWord(hash, options.regroup_task_executor->fingerprint());
  }
}

std::uint64_t ConfigurationFingerprint(
    const CircuitIR &circuit, const DistributedRunOptions &options,
    const runner::RetentionPolicy &retention,
    const runner::NormSchedule &norm_schedule) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-circuit-runner.configuration.v1");
  HashString(&hash, circuit.fingerprint);
  if (options.mps_output != MpsOutputPolicy::kFull) {
    HashString(&hash, "sam.runner.mps-output.v1");
    HashWord(&hash, static_cast<std::uint64_t>(options.mps_output));
    HashWord(&hash, options.mps_every_layers);
  }
  if (options.scalar_output_enabled) {
    HashString(&hash, "sam.runner.layer-scalars.v1");
  }
  if (options.native_resident_flow)
    HashString(&hash, "sam.runner.native-resident-flow.v1");
  if (!options.native_final_checkpoint_directory.empty()) {
    HashString(&hash, "sam.runner.native-final-checkpoint.v1");
    HashWord(&hash, options.native_checkpoint_options.chunk_bytes);
    HashWord(&hash, options.native_checkpoint_options.maximum_metadata_bytes);
    HashWord(&hash, options.native_checkpoint_options.strict_readback ? 1 : 0);
  }
  if (options.final_state_consumer)
    HashString(&hash, "sam.runner.final-state-consumer.v1");
  HashWord(&hash, options.runner_configuration_fingerprint);
  HashWord(&hash, options.runtime_fingerprint);
  HashWord(&hash, options.compiler_context.capability_snapshot_fingerprint);
  HashWord(&hash, options.compiler_context.route_policy_fingerprint);
  HashWord(&hash, options.compiler_context.memory_policy_fingerprint);
  HashWord(&hash, options.compiler_context.publication_policy_fingerprint);
  HashWord(&hash, options.compiler_context.max_cross_block_occurrences);
  HashWord(&hash, options.layer_executor_options.maximum_panel_elements);
  HashWord(&hash, options.layer_executor_options.panel_compute_workers);
  HashWord(&hash, options.layer_executor_options.fully_local_workers);
  HashWord(&hash, options.layer_executor_options.panel_slot_count);
  HashWord(
      &hash,
      options.layer_executor_options.hard_memory_budget_bytes_per_rank);
  HashWord(&hash, options.layer_executor_options.event_id_base);
  HashWord(&hash,
           options.final_normalization_options.norm_options.output_tile_elements);
  HashWord(
      &hash,
      options.final_normalization_options.norm_options.transfer_tile_elements);
  HashDouble(
      &hash,
      options.final_normalization_options.norm_options
          .imaginary_absolute_tolerance);
  HashDouble(
      &hash,
      options.final_normalization_options.norm_options
          .imaginary_relative_tolerance);
  HashWord(&hash,
           options.final_normalization_options.verify_after_commit ? 1U : 0U);
  HashWord(&hash, options.native_offset_max);
  HashWord(&hash, options.readback_tile_bytes);
  HashRetention(&hash, retention);
  HashNormSchedule(&hash, norm_schedule);
  HashLoweringLineage(&hash, options.lowering_lineage);
  HashDynamicPartitionSchedule(&hash, options);
  HashWord(&hash, options.gate != nullptr ? 1U : 0U);
  if (options.gate != nullptr) {
    HashWord(&hash, options.gate->configuration_fingerprint());
  }
  return hash;
}

std::uint64_t ElapsedNanoseconds(const std::uint64_t begin,
                                 const std::uint64_t end) noexcept {
  return end >= begin ? end - begin : 0;
}

char PatternLetter(const Pattern pattern) {
  switch (pattern) {
    case Pattern::A:
      return 'A';
    case Pattern::B:
      return 'B';
    case Pattern::C:
      return 'C';
    case Pattern::D:
      return 'D';
  }
  throw sam::local::InternalFault("runner reached an unknown pattern");
}

bool MatchesCandidate(const DistributedBlockMps &state,
                      const MaterializedColumnPartition &candidate) {
  if (!state.formal_bound() || state.partition_identity() == nullptr) {
    return false;
  }
  const auto &blocks = state.partition_identity()->ordered_blocks();
  if (blocks.size() != candidate.ordered_blocks.size()) return false;
  for (std::size_t index = 0; index < blocks.size(); ++index) {
    if (blocks.at(index).physical_site_ids !=
        candidate.ordered_blocks.at(index)) {
      return false;
    }
  }
  return true;
}

struct DynamicRegroupRetention final {
  double truncation_tolerance;
  std::optional<std::size_t> chi_max;
  bool fixed_rank = false;
};

DynamicRegroupRetention ResolveDynamicRegroupRetention(
    const runner::RetentionPolicy &retention) {
  return std::visit(
      [](const auto &value) -> DynamicRegroupRetention {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, runner::ToleranceOnlyRetention>) {
          return {value.trunc_tol, std::nullopt};
        } else if constexpr (
            std::is_same_v<T, runner::ToleranceWithCapRetention>) {
          return {value.trunc_tol, value.chi_max, value.fixed_rank};
        }
        throw sam::local::LocalInputError(
            "dynamic regroup requires tolerance retention");
      },
      retention);
}

void ValidateDynamicSchedule(const CircuitIR &circuit,
                             const DistributedRunOptions &options,
                             const runner::RetentionPolicy &retention) {
  if (options.dynamic_partition_schedule == nullptr) return;
  const auto &schedule = *options.dynamic_partition_schedule;
  if (schedule.fingerprint.empty() || schedule.candidates.empty() ||
      schedule.layers.size() != circuit.layers.size() ||
      options.regroup_memory_bytes_per_rank == 0 ||
      options.regroup_transfer_tile_elements == 0) {
    throw sam::local::LocalInputError(
        "runner dynamic partition options are incomplete");
  }
  static_cast<void>(ResolveDynamicRegroupRetention(retention));
  std::size_t transitions = 0;
  for (std::size_t layer = 0; layer < schedule.layers.size(); ++layer) {
    const auto &choice = schedule.layers.at(layer);
    if (choice.layer_ordinal != layer ||
        choice.candidate_index >= schedule.candidates.size() ||
        choice.transition_before_layer !=
            (layer > 0 &&
             choice.candidate_index !=
                 schedule.layers.at(layer - 1).candidate_index)) {
      throw sam::local::LocalInputError(
          "runner dynamic partition schedule is inconsistent");
    }
    transitions += static_cast<std::size_t>(choice.transition_before_layer);
  }
  if (transitions != schedule.transition_count) {
    throw sam::local::LocalInputError(
        "runner dynamic partition transition count is stale");
  }
}

CollectiveOperationKey RunnerKey(const CollectiveTransport &transport,
                                 std::uint64_t configuration_fingerprint,
                                 std::uint64_t event_id,
                                 std::uint64_t phase,
                                 std::uint64_t generation) {
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), configuration_fingerprint,
       event_id, phase, generation});
}

DistributedFailureRecord LocalFailure(DistributedFailureCode code,
                                      const CollectiveTransport &transport,
                                      std::uint64_t event,
                                      std::uint64_t phase) {
  return BuildDistributedFailure(code, transport.logical_rank(), event, phase);
}

[[noreturn]] void ThrowAgreedFailure(const DistributedFailureRecord &failure,
                                     const char *message) {
  if (failure.code() == DistributedFailureCode::kResource) {
    throw sam::local::ResourceLimit(message);
  }
  throw sam::local::InternalFault(message);
}

void AgreeLocalPreparation(CollectiveTransport &transport,
                           std::uint64_t configuration_fingerprint,
                           std::uint64_t event, std::uint64_t phase,
                           std::uint64_t generation,
                           const DistributedFailureRecord &local,
                           const char *message) {
  const auto agreed = transport.Agree(
      RunnerKey(transport, configuration_fingerprint, event, phase,
                generation),
      local);
  if (!agreed.ok()) ThrowAgreedFailure(agreed, message);
}

DistributedFailureRecord StatusForCurrentException(
    const CollectiveTransport &transport, std::uint64_t event,
    std::uint64_t phase) noexcept {
  try {
    throw;
  } catch (const std::bad_alloc &) {
    return LocalFailure(DistributedFailureCode::kResource, transport, event,
                        phase);
  } catch (const sam::local::ResourceLimit &) {
    return LocalFailure(DistributedFailureCode::kResource, transport, event,
                        phase);
  } catch (...) {
    return LocalFailure(DistributedFailureCode::kProtocolMismatch, transport,
                        event, phase);
  }
}

void AgreeConfigurationIdentity(CollectiveTransport &transport,
                                std::uint64_t identity) {
  const std::uint64_t event =
      DomainFingerprint("sam.distributed-circuit-runner.entry.v1");
  const std::uint64_t common =
      DomainFingerprint("sam.distributed-circuit-runner.common.v1");
  std::optional<FixedMetadataWords> local_words;
  auto status = NoDistributedFailure();
  try {
    local_words.emplace(FixedMetadataWords{identity});
  } catch (...) {
    status = StatusForCurrentException(transport, event, 0);
  }
  AgreeLocalPreparation(transport, common, event, 0, 0, status,
                        "runner configuration preparation failed");

  std::optional<FixedMetadataWords> gathered;
  status = NoDistributedFailure();
  try {
    gathered.emplace(transport.ExchangeFixedWords(
        RunnerKey(transport, common, event, 1, 0), *local_words, 1));
    if (gathered->size() != transport.logical_size()) {
      throw sam::local::InternalFault(
          "runner configuration metadata width is invalid");
    }
    for (const std::uint64_t value : *gathered) {
      if (value != identity) {
        throw sam::local::InternalFault(
            "runner configuration differs across ranks");
      }
    }
  } catch (...) {
    status = StatusForCurrentException(transport, event, 2);
  }
  AgreeLocalPreparation(transport, common, event, 2, 0, status,
                        "runner configuration agreement failed");
}

std::uint64_t CheckpointFingerprint(
    const CheckpointChecksumRecord &checksums,
    std::uint64_t generation) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-circuit-runner.checkpoint.v1");
  HashWord(&hash, generation);
  for (const std::uint8_t byte : checksums.header_sha256) HashByte(&hash, byte);
  for (const std::uint8_t byte : checksums.payload_sha256) HashByte(&hash, byte);
  return hash;
}

struct PreparedRunState final {
  PreparedRunState(DistributedBlockMps next_state,
                   std::size_t next_completed_layer_count,
                   std::uint64_t next_checkpoint_fingerprint,
                   std::uint64_t next_last_layer_fingerprint,
                   std::vector<TruncationJournalRecord> next_journal,
                   ToleranceWarningAnchor next_warning_anchor)
      : state(std::move(next_state)),
        completed_layer_count(next_completed_layer_count),
        checkpoint_fingerprint(next_checkpoint_fingerprint),
        last_layer_fingerprint(next_last_layer_fingerprint),
        journal(std::move(next_journal)),
        warning_anchor(std::move(next_warning_anchor)) {}

  DistributedBlockMps state;
  std::size_t completed_layer_count;
  std::uint64_t checkpoint_fingerprint;
  std::optional<std::uint64_t> memory_state_fingerprint;
  std::uint64_t last_layer_fingerprint;
  std::vector<TruncationJournalRecord> journal;
  ToleranceWarningAnchor warning_anchor;
};

PreparedRunState BuildInitialState(const CircuitIR &circuit,
                                   const DistributedRunOptions &options,
                                   CollectiveTransport &transport) {
  return std::visit(
      [&](const auto &source) -> PreparedRunState {
        using T = std::decay_t<decltype(source)>;
        if constexpr (std::is_same_v<T, DistributedBootstrapRunSource>) {
          auto bootstrap = BuildDistributedProductState(
              circuit, source.partition, source.bootstrap,
              transport.logical_rank(), options.ledger);
          const std::uint64_t anchor = bootstrap.canonical_state_identity();
          return PreparedRunState(
              std::move(bootstrap).ReleaseState(), 0, anchor, 0, {},
              NoToleranceWarningAnchor{});
        } else {
          if (source.checkpoint_io == nullptr || source.placement == nullptr) {
            throw sam::local::LocalInputError(
                "runner resume source is incomplete");
          }
          auto recovered = RecoverDistributedCheckpointV2(
              *source.checkpoint_io, *source.placement, transport,
              options.ledger, options.performance_profile);
          if (recovered.header.identity.source_circuit_fingerprint !=
                  circuit.fingerprint ||
              recovered.header.identity.runner_configuration_fingerprint !=
                  options.runner_configuration_fingerprint ||
              recovered.header.identity.completed_layer_count >
                  circuit.layers.size() ||
              std::holds_alternative<AppliedNormalizationRecord>(
                  recovered.header.normalization)) {
            throw sam::local::LocalInputError(
                "runner resume checkpoint is incompatible or already final");
          }
          return PreparedRunState(
              std::move(recovered.state),
              recovered.header.identity.completed_layer_count,
              CheckpointFingerprint(recovered.header.checksums,
                                    recovered.header.generation),
              recovered.header.identity.final_layer_fingerprint,
              std::move(recovered.header.truncation_journal),
              std::move(recovered.header.warning_anchor));
        }
      },
      options.source);
}

std::uint64_t MemoryStateFingerprint(const PreparedRunState& source,
    std::uint64_t configuration, std::size_t completed_layer) noexcept {
  auto hash = DomainFingerprint("sam.runner.committed-memory-state.v1");
  HashWord(&hash, configuration);
  HashWord(&hash, completed_layer);
  HashWord(&hash, source.state.state_generation());
  HashWord(&hash, source.state.partition_identity()->fingerprint());
  HashWord(&hash, static_cast<std::uint64_t>(source.state.storage_kind()));
  HashWord(&hash, source.state.storage_fingerprint());
  return hash == 0 ? 1 : hash;
}

LayerScalarRecord SummarizeLayer(const DistributedBlockMps& state,
    const std::vector<TruncationJournalRecord>& journal, std::size_t first,
    std::size_t completed_layer, double cumulative) {
  LayerScalarRecord result;
  result.completed_layer_count = completed_layer;
  result.actual_max_chi = 1;
  for (const auto& bond : state.bonds()) {
    result.actual_max_chi = std::max(result.actual_max_chi,
                                   bond.singular_values().size());
  }
  result.peak_retained_chi = result.actual_max_chi;
  result.truncation_count = journal.size() - first;
  for (std::size_t i = first; i < journal.size(); ++i) {
    const auto& event = journal[i];
    if (!std::isfinite(event.relative_discarded_weight) ||
        event.relative_discarded_weight < 0) {
      throw sam::local::InternalFault("nonfinite or negative truncation diagnostic");
    }
    result.peak_retained_chi = std::max(result.peak_retained_chi, event.retained_rank);
    result.discarded_weight_sum += event.relative_discarded_weight;
    result.discarded_weight_max = std::max(result.discarded_weight_max,
                                          event.relative_discarded_weight);
    result.hit_rank_cap = result.hit_rank_cap || event.hit_rank_cap;
    result.tolerance_satisfied = result.tolerance_satisfied && event.tolerance_satisfied;
  }
  result.cumulative_discarded_weight_sum = cumulative + result.discarded_weight_sum;
  if (!std::isfinite(result.cumulative_discarded_weight_sum)) {
    throw sam::local::InternalFault("nonfinite cumulative truncation diagnostic");
  }
  return result;
}

NormEvidence ObserveNormIfRequested(
    DistributedBlockMps &state, const runner::NormSchedule &schedule,
    std::size_t layer_ordinal, std::size_t layer_count,
    const DistributedFinalNormalizationOptions &normalization,
    CollectiveTransport &transport,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CommittedGenerationSnapshot *snapshot,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  // The final normalization transaction owns the one mandatory final norm.
  // Layer observations are additive diagnostics and must not duplicate it.
  if (layer_ordinal + 1 == layer_count ||
      !runner::IsNormObservationLayer(schedule, layer_ordinal, layer_count)) {
    return NotEvaluatedForGeneration{state.state_generation()};
  }
  const auto plan = PlanDistributedNorm(
      *snapshot, normalization.norm_options, transport, performance_profile);
  const auto norm = ComputeDistributedNorm(*snapshot, plan, transport, ledger,
                                           performance_profile);
  return VerifiedNormEvidence{
      norm.generation(), norm.snapshot_fingerprint(),
      norm.arithmetic_fingerprint(), norm.norm2(), norm.imaginary_residual()};
}

DistributedCheckpointV2PublicationInput BuildPublicationInput(
    const CircuitIR &circuit, const DistributedRunOptions &options,
    const DistributedBlockMps &state, std::size_t completed_layer_count,
    std::uint64_t layer_fingerprint,
    const std::vector<TruncationJournalRecord> &journal,
    const NormEvidence &norm_evidence,
    const NormalizationRecord &normalization,
    const ToleranceWarningAnchor &warning_anchor,
    const CollectiveTransport &transport) {
  std::uint64_t circuit_identity = kFnvOffset;
  HashString(&circuit_identity, circuit.fingerprint);
  return {
      {circuit_identity, circuit.fingerprint, completed_layer_count,
       layer_fingerprint, options.runner_configuration_fingerprint},
      journal,
      {layer_fingerprint,
       options.compiler_context.capability_snapshot_fingerprint,
       state.partition_identity()->partition_fingerprint(),
       options.runtime_fingerprint,
       transport.logical_size()},
      norm_evidence,
      normalization,
      warning_anchor,
      options.native_offset_max,
      options.readback_tile_bytes,
      {options.ledger, options.readback_tile_bytes, 2,
       options.layer_executor_options.panel_compute_workers}};
}

}  // namespace

DistributedRunResult::DistributedRunResult(
    DistributedBlockMps state, std::size_t completed_layer_count,
    std::vector<VerifiedDistributedCheckpointV2Receipt> layer_receipts,
    VerifiedDistributedCheckpointV2Receipt final_receipt,
    std::vector<TruncationJournalRecord> truncation_journal,
    NormEvidence norm_evidence, NormalizationRecord normalization,
    ToleranceWarningAnchor warning_anchor,
    std::vector<CompiledLayerReceipt> compiled_layer_receipts,
    std::vector<CollectiveReplicatedRegroupReceipt>
        regroup_receipts,
    std::optional<NativeCheckpointV1Receipt> native_final_receipt) noexcept
    : state_(std::move(state)),
      completed_layer_count_(completed_layer_count),
      layer_receipts_(std::move(layer_receipts)),
      final_receipt_(std::move(final_receipt)),
      native_final_receipt_(std::move(native_final_receipt)),
      truncation_journal_(std::move(truncation_journal)),
      norm_evidence_(std::move(norm_evidence)),
      normalization_(std::move(normalization)),
      warning_anchor_(std::move(warning_anchor)),
      compiled_layer_receipts_(std::move(compiled_layer_receipts)),
      regroup_receipts_(std::move(regroup_receipts)) {}

const DistributedBlockMps &DistributedRunResult::state() const noexcept {
  return state_;
}

DistributedBlockMps DistributedRunResult::ReleaseState() && noexcept {
  return std::move(state_);
}

std::size_t DistributedRunResult::completed_layer_count() const noexcept {
  return completed_layer_count_;
}

const std::vector<VerifiedDistributedCheckpointV2Receipt> &
DistributedRunResult::layer_receipts() const noexcept {
  return layer_receipts_;
}

const VerifiedDistributedCheckpointV2Receipt &
DistributedRunResult::final_receipt() const noexcept {
  return final_receipt_;
}

const std::vector<TruncationJournalRecord> &
DistributedRunResult::truncation_journal() const noexcept {
  return truncation_journal_;
}

const NormEvidence &DistributedRunResult::norm_evidence() const noexcept {
  return norm_evidence_;
}

const NormalizationRecord &DistributedRunResult::normalization()
    const noexcept {
  return normalization_;
}

const ToleranceWarningAnchor &DistributedRunResult::warning_anchor()
    const noexcept {
  return warning_anchor_;
}

const std::vector<CompiledLayerReceipt> &
DistributedRunResult::compiled_layer_receipts() const noexcept {
  return compiled_layer_receipts_;
}

const std::vector<CollectiveReplicatedRegroupReceipt> &
DistributedRunResult::regroup_receipts() const noexcept {
  return regroup_receipts_;
}

DistributedRunResult RunDistributedCircuit(
    const CircuitIR &circuit, const DistributedRunOptions &options,
    FixedPartitionBackendFactory &backends, CollectiveTransport &transport,
    DistributedCheckpointIo &checkpoint_io) {
  std::optional<sam::benchmark::ScopedPerformanceRegion> preparation_profile;
  if (options.performance_profile != nullptr) {
    preparation_profile.emplace(
        options.performance_profile,
        sam::benchmark::PerformanceRegion::kRunnerPreparation);
  }
  const std::uint64_t entry_event =
      DomainFingerprint("sam.distributed-circuit-runner.prepare.v1");
  std::optional<CircuitIR> authenticated;
  std::optional<runner::RetentionPolicy> retention;
  std::optional<runner::NormSchedule> norm_schedule;
  std::optional<DynamicRegroupRetention> dynamic_regroup_retention;
  auto local_status = NoDistributedFailure();
  try {
    if (options.occurrence_executor_factory == nullptr ||
        (options.mps_output != MpsOutputPolicy::kFinal &&
         options.layer_checkpoint_targets == nullptr) ||
        (options.mps_output != MpsOutputPolicy::kFull &&
         options.mps_output != MpsOutputPolicy::kFinal &&
         options.mps_output != MpsOutputPolicy::kInterval &&
         options.mps_output != MpsOutputPolicy::kLatest) ||
        ((options.mps_output == MpsOutputPolicy::kInterval) !=
         (options.mps_every_layers != 0)) ||
        (options.gate != nullptr && options.mps_output != MpsOutputPolicy::kFull) ||
        (options.scalar_observer != nullptr && !options.scalar_output_enabled) ||
        options.ledger == nullptr ||
        options.runner_configuration_fingerprint == 0 ||
        options.runtime_fingerprint == 0 || options.native_offset_max == 0 ||
        options.readback_tile_bytes == 0 || circuit.layers.empty() ||
        (options.gate != nullptr &&
         options.gate->configuration_fingerprint() == 0) ||
        transport.logical_size() == 0 ||
        transport.logical_rank() >= transport.logical_size()) {
      throw sam::local::LocalInputError("runner options are incomplete");
    }
    authenticated.emplace(ValidateCircuitIRObject(circuit));
    if (options.lowering_lineage != nullptr) {
      static_cast<void>(ValidateCircuitLoweringLineage(
          *options.lowering_lineage, *authenticated));
    }
    retention.emplace(
        runner::ValidateRetentionPolicy(options.retention_policy));
    norm_schedule.emplace(runner::CanonicalizeNormSchedule(
        options.norm_schedule, authenticated->layers.size()));
    ValidateDynamicSchedule(*authenticated, options, *retention);
    if (options.dynamic_partition_schedule != nullptr) {
      dynamic_regroup_retention.emplace(
          ResolveDynamicRegroupRetention(*retention));
    }
  } catch (...) {
    local_status = StatusForCurrentException(transport, entry_event, 0);
  }
  AgreeLocalPreparation(
      transport, DomainFingerprint("sam.distributed-circuit-runner.common.v1"),
      entry_event, 0, 0, local_status, "runner input preparation failed");

  const std::uint64_t configuration =
      ConfigurationFingerprint(*authenticated, options, *retention,
                               *norm_schedule);
  AgreeConfigurationIdentity(transport, configuration);

  std::optional<PreparedRunState> prepared;
  local_status = NoDistributedFailure();
  try {
    prepared.emplace(BuildInitialState(*authenticated, options, transport));
  } catch (...) {
    local_status = StatusForCurrentException(transport, entry_event, 3);
  }
  AgreeLocalPreparation(transport, configuration, entry_event, 3, 0,
                        local_status, "runner initial state failed");
  auto source = std::move(*prepared);

  local_status = NoDistributedFailure();
  try {
    if (options.dynamic_partition_schedule != nullptr) {
      const auto &schedule = *options.dynamic_partition_schedule;
      const std::size_t expected_layer =
          source.completed_layer_count == 0
              ? 0
              : std::min(source.completed_layer_count - 1,
                         schedule.layers.size() - 1);
      const auto candidate =
          schedule.layers.at(expected_layer).candidate_index;
      if (!MatchesCandidate(source.state,
                            schedule.candidates.at(candidate))) {
        throw sam::local::LocalInputError(
            "runner source layout does not match the dynamic schedule");
      }
    }
  } catch (...) {
    local_status = StatusForCurrentException(transport, entry_event, 5);
  }
  AgreeLocalPreparation(transport, configuration, entry_event, 5,
                        source.state.state_generation(), local_status,
                        "runner dynamic source validation failed");

  const std::size_t first_layer = source.completed_layer_count;
  const std::size_t layer_count = authenticated->layers.size();
  if (auto *compute_probe = sam::benchmark::ActiveComputeProbe();
      compute_probe != nullptr) {
    const auto &metadata = compute_probe->metadata();
    compute_probe->SetProcessGroupIdentity(transport.process_group_fingerprint());
    const FixedMetadataWords local_words{
        static_cast<std::uint64_t>(metadata.source_layer),
        static_cast<std::uint64_t>(metadata.target_layer)};
    const auto key = BuildCollectiveOperationKey(
        {transport.process_group_fingerprint(), configuration, entry_event,
         UINT64_C(0x434f4d50524f4245), source.state.state_generation()});
    const auto gathered = transport.ExchangeFixedWords(key, local_words, 2);
    bool agreed = gathered.size() == transport.logical_size() * 2 &&
                  metadata.source_layer == first_layer &&
                  metadata.target_layer == first_layer + 1;
    for (std::size_t offset = 0; offset + 1 < gathered.size(); offset += 2) {
      agreed = agreed && gathered[offset] == local_words[0] &&
               gathered[offset + 1] == local_words[1];
    }
    if (!agreed) {
      throw sam::local::LocalInputError(
          "compute probe source/target configuration differs across ranks");
    }
  }
  std::vector<DistributedCheckpointIo *> layer_targets;
  std::vector<VerifiedDistributedCheckpointV2Receipt> layer_receipts;
  std::vector<CompiledLayerReceipt> compiled_layer_receipts;
  std::vector<CollectiveReplicatedRegroupReceipt> regroup_receipts;
  std::unique_ptr<DistributedLazyPublishingOccurrenceExecutor> cross_executor;
  local_status = NoDistributedFailure();
  try {
    layer_targets.assign(layer_count - first_layer, nullptr);
    layer_receipts.reserve(layer_count - first_layer);
    compiled_layer_receipts.reserve(layer_count - first_layer);
    if (options.dynamic_partition_schedule != nullptr) {
      regroup_receipts.reserve(
          options.dynamic_partition_schedule->transition_count);
    }
    // The compiler limit bounds concurrent cross occurrences, not the total
    // per layer. Each remaining two-site gate can produce one journal record;
    // count all of them so this bound also covers dynamic partition choices.
    std::size_t maximum_new_journal_records = 0;
    for (std::size_t layer = first_layer; layer < layer_count; ++layer) {
      maximum_new_journal_records = sam::local::CheckedAdd(
          {maximum_new_journal_records,
           authenticated->layers.at(layer).fused_two_site_gates.size()});
    }
    std::size_t maximum_regroup_journal_records = 0;
    if (options.dynamic_partition_schedule != nullptr) {
      const auto &schedule = *options.dynamic_partition_schedule;
      for (std::size_t layer = first_layer; layer < layer_count; ++layer) {
        const auto &choice = schedule.layers.at(layer);
        if (!choice.transition_before_layer) continue;
        const auto &target = schedule.candidates.at(choice.candidate_index);
        maximum_regroup_journal_records = sam::local::CheckedAdd(
            {maximum_regroup_journal_records,
             target.ordered_blocks.size() - 1});
      }
    }
    source.journal.reserve(sam::local::CheckedAdd(
        {source.journal.size(), maximum_new_journal_records,
         maximum_regroup_journal_records}));
    if (options.scalar_observer != nullptr &&
        !options.scalar_observer->Prepare(layer_count - first_layer,
                                         source.journal.capacity())) {
      throw sam::local::LocalInputError("cannot prepare asynchronous scalar output");
    }
    for (std::size_t layer = first_layer; layer < layer_count; ++layer) {
      if (!PublishesLayerCheckpoint(options.mps_output, options.mps_every_layers,
                                   layer + 1, layer_count)) continue;
      auto &target =
          options.layer_checkpoint_targets->ForCompletedLayer(layer + 1);
      if ((options.mps_output == MpsOutputPolicy::kLatest &&
           !target.SupportsPublishedRetirement()) ||
          !target.SupportsExclusiveTempNoReplaceAndDirectorySync() ||
          target.request_identity() == 0 || &target == &checkpoint_io) {
        throw sam::local::LocalInputError(
            "runner layer checkpoint target is invalid");
      }
      for (const auto *prior : layer_targets) {
        if (prior != nullptr && (prior == &target ||
            prior->request_identity() == target.request_identity())) {
          throw sam::local::LocalInputError(
              "runner checkpoint targets must be unique");
        }
      }
      layer_targets[layer - first_layer] = &target;
    }
    if (!checkpoint_io.SupportsExclusiveTempNoReplaceAndDirectorySync() ||
        checkpoint_io.request_identity() == 0) {
      throw sam::local::LocalInputError(
          "runner final checkpoint target is invalid");
    }
    for (const auto *target : layer_targets) {
      if (target != nullptr && target->request_identity() == checkpoint_io.request_identity()) {
        throw sam::local::LocalInputError(
            "runner final checkpoint target must be unique");
      }
    }
    cross_executor = options.occurrence_executor_factory->Build(
        backends, transport, options.ledger, options.performance_profile);
    if (cross_executor == nullptr) {
      throw sam::local::InternalFault(
          "runner occurrence executor factory returned null");
    }
  } catch (...) {
    local_status = StatusForCurrentException(transport, entry_event, 4);
  }
  AgreeLocalPreparation(transport, configuration, entry_event, 4,
                        source.state.state_generation(), local_status,
                        "runner runtime preparation failed");
  preparation_profile.reset();
  const auto run_started = sam::benchmark::SteadyClockNanoseconds();
  double cumulative_discarded_weight = 0;
  for (const auto& record : source.journal) {
    cumulative_discarded_weight += record.relative_discarded_weight;
  }
  bool scalar_output_failed = false;
  DistributedCheckpointIo* previous_checkpoint = nullptr;
  const auto retire_previous = [&](std::uint64_t event) {
    if (previous_checkpoint == nullptr) return;
    const auto status = transport.logical_rank() == 0 &&
                        !previous_checkpoint->RetirePublished()
        ? LocalFailure(DistributedFailureCode::kProtocolMismatch, transport, event, 22)
        : NoDistributedFailure();
    AgreeLocalPreparation(transport, configuration, event, 22,
        source.state.state_generation(), status, "runner checkpoint retirement failed");
  };

  for (std::size_t layer = first_layer; layer < layer_count; ++layer) {
    const sam::benchmark::ScopedCircuitLayer observed_layer(layer);
    const auto milestone = [&](const char *event) {
      if (auto *probe = sam::benchmark::ActiveComputeProbe(); probe != nullptr)
        probe->Milestone(event, layer + 1);
      if (options.performance_profile != nullptr)
        options.performance_profile->LiveMilestone(event, layer + 1);
    };
    const std::size_t journal_begin = source.journal.size();
    const bool publish_layer = layer_targets[layer - first_layer] != nullptr;
    milestone("layer_start");
    const std::uint64_t layer_started =
        sam::benchmark::SteadyClockNanoseconds();
    std::optional<sam::benchmark::ScopedPerformanceRegion>
        layer_execution_profile;
    if (options.performance_profile != nullptr) {
      layer_execution_profile.emplace(
          options.performance_profile,
          sam::benchmark::PerformanceRegion::kLayerExecution);
    }
    const std::uint64_t layer_event =
        RunnerEvent("sam.distributed-circuit-runner.layer.v1", layer);
    if (options.dynamic_partition_schedule != nullptr) {
      const auto &choice =
          options.dynamic_partition_schedule->layers.at(layer);
      if (choice.transition_before_layer) {
        const auto *math = backends.FindLocalCoreSvd("local-lapack");
        const auto *distributed_math =
            transport.logical_size() > 1
                ? backends.FindDistributedCoreSvd(
                      kBlockDistributedRegroupSvdBackend)
                : nullptr;
        const auto *distributed_gemm =
            transport.logical_size() > 1 ? backends.gemm() : nullptr;
        local_status = NoDistributedFailure();
        try {
          if (!options.native_resident_flow && math == nullptr) {
            throw sam::local::InternalFault(
                "dynamic regroup local backend is unavailable");
          }
          if (!options.native_resident_flow && transport.logical_size() > 1 && distributed_math == nullptr) {
            throw DistributedBackendUnavailable(
                "dynamic regroup distributed SVD backend is unavailable");
          }
          if (!options.native_resident_flow && transport.logical_size() > 1 && distributed_gemm == nullptr) {
            throw DistributedBackendUnavailable(
                "dynamic regroup distributed GEMM backend is unavailable");
          }
        } catch (...) {
          local_status = StatusForCurrentException(transport, layer_event, 10);
        }
        AgreeLocalPreparation(
            transport, configuration, layer_event, 10,
            source.state.state_generation(), local_status,
            "runner dynamic regroup backend preparation failed");
        if (!dynamic_regroup_retention.has_value()) {
          throw sam::local::InternalFault(
              "dynamic regroup retention disappeared after preparation");
        }
        CollectiveReplicatedRegroupOptions regroup_options{
            layer, PatternLetter(authenticated->layers.at(layer).pattern),
            dynamic_regroup_retention->truncation_tolerance,
            options.regroup_memory_bytes_per_rank,
            options.regroup_transfer_tile_elements,
            RegroupVectorTransferProtocol::kFixedTranscriptBatch};
        regroup_options.chi_max = dynamic_regroup_retention->chi_max;
        regroup_options.fixed_rank = dynamic_regroup_retention->fixed_rank;
        regroup_options.task_executor = options.regroup_task_executor;
        milestone("regroup_start");
        auto receipt = options.native_resident_flow
            ? options.native_resident_flow->Regroup(&source.state,
                options.dynamic_partition_schedule->candidates.at(choice.candidate_index),
                regroup_options, transport, options.ledger, options.performance_profile)
            : ExecuteCollectiveRegroup(
            &source.state,
            options.dynamic_partition_schedule->candidates.at(
                choice.candidate_index),
            regroup_options,
            *math, distributed_math, distributed_gemm, transport,
            options.ledger, options.performance_profile);
        milestone("regroup_end");
        for (const auto &evidence : receipt.svd_evidence) {
          if (evidence.event_index >= kRegroupTruncationOccurrenceBase) {
            throw sam::local::InternalFault(
                "dynamic regroup emitted an unrepresentable event index");
          }
          const TruncationJournalRecord record{
              layer,
              MakeRegroupTruncationOccurrenceOrdinal(evidence.event_index),
              evidence.full_rank,
              evidence.retained_rank,
              evidence.relative_discarded_weight,
              evidence.tolerance_satisfied,
              evidence.hit_rank_cap,
              evidence.fingerprint};
          source.journal.push_back(record);
          source.warning_anchor =
              AdvanceToleranceWarningAnchors(source.warning_anchor, record);
        }
        regroup_receipts.push_back(std::move(receipt));
      }
      if (!MatchesCandidate(
              source.state,
              options.dynamic_partition_schedule->candidates.at(
                  choice.candidate_index))) {
        throw sam::local::InternalFault(
            "runner dynamic regroup did not install the scheduled layout");
      }
    }
    std::optional<DistributedLayerPlan> plan;
    std::optional<DistributedLayerSession> session;
    local_status = NoDistributedFailure();
    {
      sam::benchmark::ScopedPerformanceRegion compilation_profile(
          options.performance_profile,
          sam::benchmark::PerformanceRegion::kLayerCompilation);
      try {
        if (scalar_output_failed || (options.scalar_observer != nullptr &&
                                    !options.scalar_observer->healthy())) {
          throw sam::local::InternalFault("asynchronous layer scalar output failed");
        }
        plan.emplace(DistributedLayerCompiler::Compile(
            *authenticated, layer, source.state, *retention, *norm_schedule,
            options.compiler_context, options.lowering_lineage));
        session.emplace(BeginDistributedLayerSession(
            {layer, source.state.state_generation(),
             source.checkpoint_fingerprint, source.memory_state_fingerprint},
            *plan, source.state));
      } catch (...) {
        local_status = StatusForCurrentException(transport, layer_event, 0);
      }
    }
    AgreeLocalPreparation(transport, configuration, layer_event, 0,
                          source.state.state_generation(), local_status,
                          "runner layer planning failed");

    milestone("execution_start");
    sam::benchmark::ObserveLiveAffinity("main_execution");
    auto layer_options = options.layer_executor_options;
    if (options.native_resident_flow)
      layer_options.native_contained_layer_executor = options.native_resident_flow;
    ExecuteDistributedLayer(&source.state, *plan, &*session, *cross_executor,
                            transport, options.ledger,
                            layer_options,
                            options.performance_profile);
    if (session->status() !=
            runner::DistributedLayerSessionStatus::kLayerComplete ||
        session->completed_occurrence_prefix() != plan->task_count()) {
      throw sam::local::InternalFault(
          "runner layer did not complete its immutable plan");
    }
    layer_execution_profile.reset();
    milestone("execution_end");

    if (auto *compute_probe = sam::benchmark::ActiveComputeProbe();
        compute_probe != nullptr &&
        compute_probe->ShouldStopAfterExecution(layer + 1)) {
      compute_probe->Milestone("diagnostic_stop_before_checkpoint", layer + 1);
      const auto stop_key = BuildCollectiveOperationKey(
          {transport.process_group_fingerprint(), configuration, layer_event,
           UINT64_C(0x53544f504245464f),
           source.state.state_generation()});
      const auto stop_status = transport.Agree(stop_key, NoDistributedFailure());
      if (!stop_status.ok()) {
        throw sam::local::InternalFault(
            "compute probe stop agreement failed");
      }
      throw sam::benchmark::DiagnosticStop(
          compute_probe->metadata().source_layer,
          compute_probe->metadata().target_layer);
    }

    std::optional<DistributedCheckpointV2PublicationInput> publication;
    // Keep the canonical owner alive until its snapshot has released its lease.
    std::optional<DistributedBlockMps> canonical_observation;
    std::optional<CommittedGenerationSnapshot> snapshot;
    const bool observe = publish_layer || (layer + 1 != layer_count &&
        runner::IsNormObservationLayer(*norm_schedule, layer, layer_count));
    if (observe && source.state.native_storage()) {
      if (!options.native_resident_flow)
        throw sam::local::InternalFault("native observation materializer is unavailable");
      canonical_observation.emplace(options.native_resident_flow->MaterializeCanonical(
          source.state, transport, options.ledger, layer_event + 31));
      local_status = NoDistributedFailure();
      const auto& copy = *canonical_observation;
      if (copy.storage_kind() != DistributedMpsStorageKind::kCanonicalShards ||
          !copy.formal_bound() || copy.state_generation() != source.state.state_generation() ||
          copy.partition_identity()->fingerprint() != source.state.partition_identity()->fingerprint() ||
          copy.logical_rank() != source.state.logical_rank() || copy.world_size() != source.state.world_size() ||
          copy.memory_ledger() != options.ledger)
        local_status = BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
            transport.logical_rank(), layer_event, 31);
      AgreeLocalPreparation(transport, configuration, layer_event, 31,
          source.state.state_generation(), local_status, "native observation identity mismatch");
    }
    auto& observation_state = canonical_observation ? *canonical_observation : source.state;
    if (observe) snapshot.emplace(BindCommittedGenerationSnapshot(observation_state, transport));
    const NormEvidence norm_evidence = ObserveNormIfRequested(
        observation_state, *norm_schedule, layer, layer_count,
        options.final_normalization_options, transport, options.ledger,
        snapshot.has_value() ? &*snapshot : nullptr, options.performance_profile);
    std::optional<LayerScalarRecord> scalar_record;
    local_status = NoDistributedFailure();
    try {
      for (const auto &diagnostic : session->diagnostics()) {
        if (diagnostic.kind !=
            DistributedLayerTaskKind::kCrossBlockTwoSite) {
          continue;
        }
        const TruncationJournalRecord record{
            layer,
            diagnostic.occurrence_ordinal,
            diagnostic.full_rank,
            diagnostic.retained_rank,
            diagnostic.relative_discarded_weight,
            diagnostic.tolerance_satisfied,
            diagnostic.hit_rank_cap,
            diagnostic.retention_decision_fingerprint};
        source.journal.push_back(record);
        source.warning_anchor =
            AdvanceToleranceWarningAnchors(source.warning_anchor, record);
      }
      if (options.scalar_output_enabled) {
        scalar_record.emplace(SummarizeLayer(source.state, source.journal,
            journal_begin, layer + 1, cumulative_discarded_weight));
      }
      if (publish_layer) publication.emplace(BuildPublicationInput(
          *authenticated, options, observation_state, layer + 1,
          plan->fingerprint(), source.journal, norm_evidence,
          NotNormalizedForGeneration{source.state.state_generation()},
          source.warning_anchor, transport));
    } catch (...) {
      local_status = StatusForCurrentException(transport, layer_event, 1);
    }
    AgreeLocalPreparation(transport, configuration, layer_event, 1,
                          source.state.state_generation(), local_status,
                          "runner layer publication preparation failed");
    const std::uint64_t checkpoint_started =
        sam::benchmark::SteadyClockNanoseconds();
    if (scalar_record.has_value()) {
      scalar_record->layer_compute_nanoseconds = ElapsedNanoseconds(layer_started, checkpoint_started);
      scalar_record->elapsed_nanoseconds = ElapsedNanoseconds(run_started, checkpoint_started);
      cumulative_discarded_weight = scalar_record->cumulative_discarded_weight_sum;
      if (options.scalar_observer != nullptr) {
        scalar_output_failed = !options.scalar_observer->OnCompletedLayer(
            *scalar_record, source.journal.empty() ? nullptr : source.journal.data() + journal_begin,
            source.journal.size() - journal_begin);
      }
    }
    if (publish_layer) {
      milestone("checkpoint_start");
      sam::benchmark::ScopedPerformanceRegion checkpoint_profile(
          options.performance_profile, sam::benchmark::PerformanceRegion::kLayerCheckpoint);
      auto receipt = PublishDistributedCheckpointV2(
          *snapshot, std::move(*publication), transport,
          *layer_targets[layer - first_layer], options.performance_profile);
      source.checkpoint_fingerprint = CheckpointFingerprint(receipt.checksums, receipt.generation);
      source.memory_state_fingerprint.reset();
      layer_receipts.push_back(std::move(receipt));
      if (options.mps_output == MpsOutputPolicy::kLatest) {
        retire_previous(layer_event);
        previous_checkpoint = layer_targets[layer - first_layer];
      }
      milestone("checkpoint_end");
    } else {
      source.checkpoint_fingerprint = 0;
      source.memory_state_fingerprint = MemoryStateFingerprint(source, configuration, layer + 1);
    }
    const std::uint64_t checkpoint_finished = sam::benchmark::SteadyClockNanoseconds();
    source.completed_layer_count = layer + 1;
    source.last_layer_fingerprint = plan->fingerprint();
    compiled_layer_receipts.push_back(plan->compiled_receipt());
    std::size_t local_occurrences = 0;
    std::size_t distributed_occurrences = 0;
    for (const auto &diagnostic : session->diagnostics()) {
      if (diagnostic.kind !=
          DistributedLayerTaskKind::kCrossBlockTwoSite) {
        continue;
      }
      if (diagnostic.selected_placement ==
          sam::resource::CoreSvdPlacement::kLocalNode) {
        ++local_occurrences;
      } else if (diagnostic.selected_placement ==
                 sam::resource::CoreSvdPlacement::kDistributed) {
        ++distributed_occurrences;
      }
    }
    const DistributedRunObservation layer_observation{
        publish_layer ? DistributedRunObservationPhase::kLayerPublished
                      : DistributedRunObservationPhase::kLayerComputed,
        layer + 1,
        source.state.state_generation(),
        plan->fingerprint(),
        local_occurrences,
        distributed_occurrences,
        options.ledger->resident_bytes(),
        options.ledger->workspace_bytes(),
        ElapsedNanoseconds(layer_started, checkpoint_started),
        publish_layer ? ElapsedNanoseconds(checkpoint_started, checkpoint_finished) : 0,
        ElapsedNanoseconds(layer_started, checkpoint_finished),
        options.runtime_fingerprint};
    if (options.observer != nullptr) {
      options.observer->OnCompletedPhase(layer_observation);
    }
    milestone("layer_end");
    if (options.gate != nullptr) {
      local_status = options.gate->PublishReady(layer_observation)
                         ? NoDistributedFailure()
                         : LocalFailure(
                               DistributedFailureCode::kProtocolMismatch,
                               transport, layer_event, 20);
      AgreeLocalPreparation(transport, configuration, layer_event, 20,
                            source.state.state_generation(), local_status,
                            "runner layer gate ready publication failed");
      local_status = options.gate->WaitForRelease(layer_observation)
                         ? NoDistributedFailure()
                         : LocalFailure(
                               DistributedFailureCode::kProtocolMismatch,
                               transport, layer_event, 21);
      AgreeLocalPreparation(transport, configuration, layer_event, 21,
                            source.state.state_generation(), local_status,
                            "runner layer gate release failed");
    }
  }

  const bool native_final = source.state.native_storage() &&
      !options.native_final_checkpoint_directory.empty();
  if (source.state.native_storage() && !native_final) {
    if (!options.native_resident_flow)
      throw sam::local::InternalFault("native final materializer is unavailable");
    auto canonical = options.native_resident_flow->MaterializeCanonical(
        source.state, transport, options.ledger, UINT64_C(0x4e415446494e414c));
    InstallCanonicalNativeMaterialization(&source.state, std::move(canonical),
        transport, UINT64_C(0x4e415446494e434d));
  }
  const auto normalized = [&]() {
    sam::benchmark::ScopedPerformanceRegion norm_profile(
        options.performance_profile,
        sam::benchmark::PerformanceRegion::kFinalNorm);
    if (native_final)
      return options.native_resident_flow->RightNormalizeFinal(
          &source.state, transport, options.ledger, UINT64_C(0x4e41545249474854));
    return NormalizeFinalDistributedMps(
        &source.state, options.final_normalization_options, transport,
        options.ledger, options.performance_profile);
  }();
  if (options.observer != nullptr) {
    options.observer->OnCompletedPhase(
        {DistributedRunObservationPhase::kFinalNormalized, layer_count,
         source.state.state_generation(), source.last_layer_fingerprint, 0, 0,
         options.ledger->resident_bytes(), options.ledger->workspace_bytes(),
         0, 0, 0, options.runtime_fingerprint});
  }
  auto final_snapshot = BindCommittedGenerationSnapshot(source.state, transport);
  std::optional<DistributedCheckpointV2PublicationInput> final_publication;
  const std::uint64_t final_event =
      DomainFingerprint("sam.distributed-circuit-runner.final.v1");
  local_status = NoDistributedFailure();
  try {
    const bool scalar_finished = options.scalar_observer == nullptr ||
                                 options.scalar_observer->Finish();
    if (scalar_output_failed || !scalar_finished) {
      throw sam::local::InternalFault("asynchronous layer scalar output failed");
    }
    final_publication.emplace(BuildPublicationInput(
        *authenticated, options, source.state, layer_count,
        source.last_layer_fingerprint, source.journal,
        normalized.norm_evidence, normalized.normalization,
        source.warning_anchor, transport));
  } catch (...) {
    local_status = StatusForCurrentException(transport, final_event, 0);
  }
  AgreeLocalPreparation(transport, configuration, final_event, 0,
                        source.state.state_generation(), local_status,
                        "runner final publication preparation failed");
  std::optional<NativeCheckpointV1Receipt> native_final_receipt;
  auto final_receipt = [&]() -> VerifiedDistributedCheckpointV2Receipt {
    sam::benchmark::ScopedPerformanceRegion checkpoint_profile(
        options.performance_profile,
        sam::benchmark::PerformanceRegion::kFinalCheckpoint);
    if (native_final) {
      auto writer = NativeCheckpointV1Write::Begin(final_snapshot,
          *final_publication, options.native_final_checkpoint_directory,
          options.native_checkpoint_options, transport, options.ledger);
      std::exception_ptr consumer_error;
      try {
        if (options.final_state_consumer)
          options.final_state_consumer(final_snapshot, writer.header(),
              compiled_layer_receipts, transport, options.ledger);
      } catch (...) { consumer_error = std::current_exception(); }
      // Always join/publish the checkpoint even when measurement fails.
      native_final_receipt.emplace(writer.Finish(transport));
      auto consumer_status = NoDistributedFailure();
      if (consumer_error)
        consumer_status = LocalFailure(DistributedFailureCode::kBackend,
            transport, final_event, 1);
      try {
        AgreeLocalPreparation(transport, configuration, final_event, 1,
            source.state.state_generation(), consumer_status,
            "final state consumer failed; completed checkpoint retained");
      } catch (...) {
        if (consumer_error) std::rethrow_exception(consumer_error);
        throw;
      }
      return {false, source.state.state_generation(), 0, 0, {}};
    }
    return PublishDistributedCheckpointV2(
        final_snapshot, std::move(*final_publication), transport,
        checkpoint_io, options.performance_profile);
  }();
  retire_previous(final_event);
  if (options.observer != nullptr) {
    options.observer->OnCompletedPhase(
        {DistributedRunObservationPhase::kFinalPublished, layer_count,
         source.state.state_generation(), source.last_layer_fingerprint, 0, 0,
         options.ledger->resident_bytes(), options.ledger->workspace_bytes(),
         0, 0, 0, options.runtime_fingerprint});
  }

  return DistributedRunResult(
      std::move(source.state), layer_count, std::move(layer_receipts),
      std::move(final_receipt), std::move(source.journal),
      normalized.norm_evidence, normalized.normalization,
      std::move(source.warning_anchor),
      std::move(compiled_layer_receipts), std::move(regroup_receipts),
      std::move(native_final_receipt));
}

}  // namespace sam::distributed
