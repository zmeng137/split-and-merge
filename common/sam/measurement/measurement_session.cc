#include "measurement/measurement_session.h"

#include "distributed/distributed_norm.h"
#include "local/local_errors.h"
#include "measurement/amplitude_probability.h"
#include "measurement/distributed_transfer.h"
#include "measurement/spin_observables.h"
#include "measurement/xeb.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <utility>

namespace sam::measurement {
namespace {

nlohmann::ordered_json TruncationJson(
    const TruncationDiagnostics &diagnostics) {
  nlohmann::ordered_json layers = nlohmann::ordered_json::array();
  for (const auto &layer : diagnostics.layers) {
    nlohmann::ordered_json events = nlohmann::ordered_json::array();
    for (const auto &event : layer.events) {
      nlohmann::ordered_json value{
          {"event_kind", TruncationEventKindName(event.kind)},
          {"layer_ordinal", event.layer_ordinal},
          {"occurrence_ordinal", event.occurrence_ordinal},
          {"physical_gate_sites", nullptr},
          {"left_block_id", nullptr},
          {"right_block_id", nullptr},
          {"regroup_bond_ordinal", nullptr},
          {"full_rank", event.full_rank},
          {"chi", event.chi},
          {"relative_discarded_weight", event.relative_discarded_weight},
          {"retained_weight", event.retained_weight},
          {"tolerance_satisfied", event.tolerance_satisfied},
          {"hit_rank_cap", event.hit_rank_cap},
          {"evidence_fingerprint", event.evidence_fingerprint}};
      if (event.physical_gate_sites.has_value()) {
        value["physical_gate_sites"] =
            {event.physical_gate_sites->at(0),
             event.physical_gate_sites->at(1)};
      }
      if (event.left_block_id.has_value()) {
        value["left_block_id"] = *event.left_block_id;
      }
      if (event.right_block_id.has_value()) {
        value["right_block_id"] = *event.right_block_id;
      }
      if (event.regroup_bond_ordinal.has_value()) {
        value["regroup_bond_ordinal"] = *event.regroup_bond_ordinal;
      }
      events.push_back(std::move(value));
    }
    layers.push_back(
        {{"layer_ordinal", layer.layer_ordinal},
         {"svd_count", layer.svd_count},
         {"truncated_bond_count", layer.truncated_bond_count},
         {"retained_weight", layer.retained_weight},
         {"cumulative_retained_weight", layer.cumulative_retained_weight},
         {"events", std::move(events)}});
  }
  return {{"semantic_label", diagnostics.semantic_label},
          {"layers", std::move(layers)},
          {"final_retained_weight", diagnostics.final_retained_weight},
          {"final_estimated_error", diagnostics.final_estimated_error}};
}

nlohmann::ordered_json ProbabilityJson(
    const std::vector<AmplitudeProbabilityRecord> &records) {
  nlohmann::ordered_json result = nlohmann::ordered_json::array();
  for (const auto &record : records) {
    result.push_back({{"bitstring", record.bitstring},
                      {"amplitude", ToJson(record.amplitude)},
                      {"probability", record.probability}});
  }
  return result;
}

nlohmann::ordered_json ObservableJson(
    const std::vector<ObservableResult> &observables) {
  nlohmann::ordered_json result = nlohmann::ordered_json::array();
  for (const auto &observable : observables) {
    nlohmann::ordered_json one_site = nlohmann::ordered_json::array();
    for (const auto &record : observable.one_site) {
      one_site.push_back(
          {{"site_id", record.site_id}, {"value", ToJson(record.value)}});
    }
    nlohmann::ordered_json correlators = nlohmann::ordered_json::array();
    for (const auto &record : observable.correlators) {
      correlators.push_back({{"target_site_id", record.target_site_id},
                             {"reference_site_id", record.reference_site_id},
                             {"value", ToJson(record.value)}});
    }
    result.push_back({{"kind", ObservableKindName(observable.kind)},
                      {"one_site", std::move(one_site)},
                      {"correlators", std::move(correlators)}});
    if (observable.connected) result.back()["connected"] = true;
  }
  return result;
}

nlohmann::ordered_json XebJson(const XebResult &xeb) {
  nlohmann::ordered_json shots = nlohmann::ordered_json::array();
  for (const auto &shot : xeb.shots) {
    shots.push_back({{"bitstring", shot.bitstring},
                     {"probability", shot.probability},
                     {"linear_xeb", shot.linear_xeb}});
  }
  nlohmann::ordered_json result{{"shots", std::move(shots)}};
  if (xeb.mean_linear_xeb.has_value()) {
    result["mean_linear_xeb"] = *xeb.mean_linear_xeb;
  } else {
    result["mean_linear_xeb"] = nullptr;
  }
  return result;
}

std::vector<AmplitudeProbabilityRecord> ExpandProbabilities(
    const std::vector<std::string> &ordered,
    const std::map<std::string, AmplitudeProbabilityRecord> &records) {
  std::vector<AmplitudeProbabilityRecord> result;
  result.reserve(ordered.size());
  for (const auto &bitstring : ordered) {
    const auto found = records.find(bitstring);
    if (found == records.end()) {
      throw local::InternalFault("probability cache lost a requested bitstring");
    }
    result.push_back(found->second);
  }
  return result;
}

nlohmann::ordered_json ParallelValueJson(
    const SamplingParallelValue &value) {
  if (value.kind == SamplingParallelValueKind::kAuto) return "auto";
  return value.explicit_value;
}

nlohmann::ordered_json SamplingExecutionJson(
    const SamplingResult::ExecutionEvidence &execution) {
  const auto &plan = execution.plan;
  return {{"schema", "sam.sampling_execution.v1"},
          {"origin",
           plan.request.origin == SamplingParallelismOrigin::kLegacySerial
               ? "legacy_serial"
               : "configured"},
          {"requested_batch_size",
           ParallelValueJson(plan.requested_batch_size)},
          {"requested_threads_per_rank",
           ParallelValueJson(plan.requested_threads_per_rank)},
          {"planned_batch_size", plan.planned_batch_size},
          {"planned_threads_per_rank", plan.planned_threads_per_rank},
          {"distributed_numerical_backend",plan.distributed_numerical_backend},
          {"observed_threads_scope",plan.distributed_numerical_backend ?
              "packing_workers; not measured BLAS threads":"sampling_workers"},
          {"observed_threads_per_rank",
           execution.observed_threads_per_rank},
          {"workspace_bytes_per_rank", plan.workspace_bytes_per_rank},
          {"batch_count", plan.batch_count},
          {"final_batch_size", plan.final_batch_size},
          {"request_fingerprint", plan.request_fingerprint},
          {"plan_fingerprint", plan.plan_fingerprint},
          {"execution_fingerprint", execution.execution_fingerprint}};
}

}  // namespace

MeasurementRunResult RunMeasurementSession(
    const MeasurementRequest &request, const MeasurementSnapshot &snapshot,
    const TransferOptions &options,
    const SamplingRuntimeRequest &sampling_runtime,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  if (ledger == nullptr) {
    throw local::LocalInputError("measurement session requires a memory ledger");
  }
  // Snapshot construction binds normalized evidence to verified immutable data.
  // General-MPS sampling still constructs its required contraction environments.
  constexpr double norm2 = 1.0;
  constexpr std::size_t norm_tile_elements = 0;

  auto bound_options=options;
  bound_options.verified_norm_squared=norm2;
  DistributedTransfer transfer(snapshot, bound_options, transport, ledger,
                               performance_profile);
  const auto truncation = BuildTruncationDiagnostics(
      snapshot.header(), snapshot.compiled_execution());

  std::vector<std::string> unique_bitstrings;
  std::map<std::string, bool> seen;
  for (const auto &bitstring : request.probability_bitstrings) {
    if (seen.emplace(bitstring, true).second) {
      unique_bitstrings.push_back(bitstring);
    }
  }
  for (const auto &bitstring : request.xeb_samples) {
    if (seen.emplace(bitstring, true).second) {
      unique_bitstrings.push_back(bitstring);
    }
  }
  std::vector<ContractionQuery> queries;
  const auto amplitude_plan = AppendAmplitudeQueries(
      unique_bitstrings, transfer, &queries);
  const auto &observable_sites = request.observable_site_ids.has_value() ?
      *request.observable_site_ids : transfer.bit_order_site_ids();
  for (const auto site : observable_sites) {
    const auto &all_sites = transfer.bit_order_site_ids();
    if (std::find(all_sites.begin(), all_sites.end(), site) == all_sites.end())
      throw local::LocalInputError("observable site is absent from the measured state");
  }
  const auto spin_plan = AppendSpinObservableQueries(
      request.observables, observable_sites, &queries, request.observable_connected);
  if(request.sampling.has_value()) transfer.OwnedRightEnvironments();
  const bool fixed_environments=transfer.PrepareFixedEnvironments(queries,
      sampling_runtime.rank_capacities.size()==transport.logical_size() ?
          sampling_runtime.rank_capacities[transport.logical_rank()].available_workspace_bytes : 0);
  const auto contractions = transfer.ContractBatch(
      queries, sampling_runtime.rank_capacities);
  const auto unique_records = DecodeAmplitudeQueries(
      amplitude_plan, contractions.values, norm2);
  std::map<std::string, AmplitudeProbabilityRecord> probability_cache;
  for (const auto &record : unique_records) {
    probability_cache.emplace(record.bitstring, record);
  }
  const auto probability_records =
      ExpandProbabilities(request.probability_bitstrings, probability_cache);
  const auto xeb_probability_records =
      ExpandProbabilities(request.xeb_samples, probability_cache);
  const auto observables = DecodeSpinObservableQueries(
      spin_plan, contractions.values, norm2,
      [&](const sam::Complex value) { return transfer.RequireHermitian(value); });
  const auto xeb = EvaluateLinearXeb(request.xeb_samples,
                                     xeb_probability_records,
                                     snapshot.bit_order_site_ids().size());

  std::optional<SamplingResult> sampling;
  if (request.sampling.has_value()) {
    sampling = SampleBorn(*request.sampling, sampling_runtime, snapshot,
                          transfer, transport);
  }
  nlohmann::ordered_json sampling_summary = nullptr;
  if (sampling.has_value()) {
    sampling_summary = {{"shots", sampling->bitstrings.size()},
                        {"effective_seed", sampling->effective_seed},
                        {"rng_version", sampling->rng_version}};
  }
  nlohmann::ordered_json scientific{
      {"schema", "sam.measurement_result.v1"},
      {"source_bundle_sha256", snapshot.source_bundle_sha256()},
      {"source_provenance", snapshot.source_provenance()},
      {"request_fingerprint", MeasurementRequestFingerprint(request)},
      {"bit_order_site_ids", snapshot.bit_order_site_ids()},
      {"operator_convention", "spin_half"},
      {"measured_norm2", norm2},
      {"observables", ObservableJson(observables)},
      {"probabilities", ProbabilityJson(probability_records)},
      {"xeb", XebJson(xeb)},
      {"sampling", std::move(sampling_summary)},
      {"truncation", TruncationJson(truncation)}};
  nlohmann::ordered_json execution_runtime{
      {"norm_transfer_tile_elements",
       norm_tile_elements},
      {"norm_evidence_origin", snapshot.resident() ? "native_final_preparation" : "checkpoint_normalization"},
      {"sampling_execution", nullptr}};
  const auto &ce = contractions.execution;
  execution_runtime["contraction_execution"] = {
      {"query_count", ce.query_count},
      {"batch_count", ce.batch_count},
      {"mixed_batch_count", ce.mixed_batch_count},
      {"maximum_batch_size", ce.maximum_batch_size},
      {"unique_block_contractions", ce.unique_block_contractions},
      {"right_environment_closures", ce.right_environment_closures},
      {"physical_slice_fetches", ce.physical_slice_fetches},
      {"workspace_bytes_per_rank", ce.workspace_bytes_per_rank},
      {"planned_threads_per_rank", ce.planned_threads_per_rank},
      {"observed_threads_per_rank", ce.observed_threads_per_rank},
      {"distributed_numerical_backend",ce.distributed_numerical_backend},
      {"numerical_scope",ce.query_count ?
          "backend cumulative; includes shared right-environment preparation and earlier backend calls":"not applicable; no fixed queries"},
      {"observed_threads_scope",ce.distributed_numerical_backend?"packing_workers; not measured BLAS threads":"query_workers"},
      {"pzgemm_calls",ce.numerical.pzgemm_calls},
      {"physical_panels",ce.numerical.panels},
      {"explicit_remote_sent_bytes",ce.numerical.remote_sent_bytes},
      {"native_layout_changes",ce.numerical.layout_changes},
      {"route_frames",ce.numerical.route_frames},
      {"scatter_route_frames",ce.numerical.scatter_route_frames},
      {"gather_route_frames",ce.numerical.gather_route_frames},
      {"redistribution_frames",ce.numerical.redistribution_frames},
      {"boundary_imports",ce.numerical.boundary_imports},
      {"boundary_exports",ce.numerical.boundary_exports},
      {"execution_order", request.sampling.has_value() ?
          "shared_environments_then_mixed_fixed_queries_then_sampling" :
          (fixed_environments?"shared_environments_then_mixed_fixed_queries":"mixed_fixed_queries_only")}};
  if (sampling.has_value()) {
    execution_runtime["sampling_execution"] =
        SamplingExecutionJson(sampling->execution);
  }
  return {std::move(scientific), std::move(sampling),
          std::move(execution_runtime), truncation, norm2,
          snapshot.source_had_warnings()};
}

MeasurementRunResult RunMeasurementSession(
    const MeasurementRequest &request, const MeasurementSnapshot &snapshot,
    const TransferOptions &options,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const SamplingRankCapacity compatible_capacity{
      1, std::numeric_limits<std::size_t>::max(), false};
  const SamplingRuntimeRequest compatible_runtime{
      LegacySerialSamplingParallelism(),
      std::vector<SamplingRankCapacity>(transport.logical_size(),
                                        compatible_capacity)};
  return RunMeasurementSession(request, snapshot, options, compatible_runtime,
                               transport, ledger, performance_profile);
}

}  // namespace sam::measurement
