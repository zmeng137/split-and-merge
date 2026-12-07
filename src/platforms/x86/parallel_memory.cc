#include "platforms/x86/parallel_memory.h"

#include "profiling/profile_memory.h"
#include "mps/local/regrouping_plan.h"
#include "planning/scientific_geometry.h"
#include "core/checked_arithmetic.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sam::x86 {
namespace {
using U = std::uint64_t;
using Json = nlohmann::ordered_json;
using resource::CheckedAddU64;
using resource::CheckedMultiplyU64;
using planning::Widths;
constexpr U kRanks = 8;
constexpr U kProviderReserve = 4096;  // SamGenericMpiBackendBuilder.
constexpr U kMeasurementReserve = 16384;  // MpiMeasurementBackend.
constexpr U kMiB = U{1} << 20;
U Add(std::initializer_list<U> values) { return CheckedAddU64(values); }
U Mul(std::initializer_list<U> values) { return CheckedMultiplyU64(values); }
U ComplexBytes(U elements) { return Mul({16, elements}); }
void Require(bool value, const char* message) {
  if (!value) throw std::invalid_argument(message);
}

struct Geometry {
  U elements = 0;
  U bond_elements = 0;
  U maximum_tensor = 0;
  U maximum_physical = 0;
  U maximum_bond = 1;
};

Geometry Layout(const Widths& widths, std::size_t sites, U chi) {
  Geometry result;
  std::size_t begin = 0;
  for (const auto width : widths) {
    Require(width && width <= sites - begin, "invalid parallel memory partition");
    const auto left = planning::BondBound(begin, sites, chi);
    const auto right = planning::BondBound(begin + width, sites, chi);
    const auto physical = planning::PhysicalDimension(width);
    const auto elements = Mul({left, physical, right});
    result.elements = Add({result.elements, elements});
    result.maximum_tensor = std::max(result.maximum_tensor, elements);
    result.maximum_physical = std::max(result.maximum_physical, physical);
    result.maximum_bond = std::max({result.maximum_bond, left, right});
    begin += width;
    if (begin != sites) result.bond_elements = Add({result.bond_elements, right});
  }
  Require(begin == sites, "parallel memory partition does not cover circuit");
  return result;
}

// Reference ScaLAPACK SRC/pzgesvd.f, LWMIN/RWORK calculation (427--442).
// Replace every NUMROC by its global extent and NB/MB by 128. All terms
// are monotone; this bounds all attained smaller shapes and tiles, not just
// a query at one upper shape. IA=JA=1 throughout the product provider.
// The same bound covers k-by-k reduced and rank-zero small-core queries.
U SvdLibraryWorkspace(U m, U n) {
  const U k = std::min(m, n), large = std::max(m, n), nb = 128;
  const auto gebrd = Add({Mul({nb, Add({m, n, 1})}), n});
  const auto qln = Add({std::max(Mul({nb, nb - 1}) / 2,
                                   Mul({Add({k, m}), nb})), Mul({nb, nb})});
  const auto prt = Add({std::max(Mul({nb, nb - 1}) / 2,
                                   Mul({Add({k, n}), nb})), Mul({nb, nb})});
  const auto bdtosvd = Add({Mul({k, Add({m, n})}),
                           std::max({U{1}, Mul({4, k}), qln, prt})});
  const auto complex_work = Add({1, Mul({2, large}),
                                 std::max({m, large, gebrd, bdtosvd})});
  // PZGEQRF/PZGELQF and PZUNGQR/PZUNGLQ use NB*(MP+NQ+NB).
  const auto orthogonal_work = Mul({nb, Add({m, n, nb})});
  return Add({ComplexBytes(std::max(complex_work, orthogonal_work)),
              Mul({8, Add({1, Mul({4, large})})})});
}

U SplitScratch(U m, U n) {
  const auto k = std::min(m, n);
  const auto a = Mul({m, n});
  const auto factors = Add({Mul({m, k}), Mul({k, n})});
  // Persistent slice: current tensor, matrix, provider ABI input/factors,
  // public full factors, retained factors, inverse tensor outputs. Six sets
  // also cover the bounded small-core provider's extra input/factor set.
  // QR/LQ uses two square core buffers and tau; account four square buffers
  // across conversion/backtransform. No truncation discount for full factors.
  return Add({ComplexBytes(Add({Mul({6, a}), Mul({6, factors}),
                                Mul({4, k, k}), Mul({2, Add({m, n, 128})})})),
              Mul({64, k}), Mul({2, SvdLibraryWorkspace(m, n)}),
              kProviderReserve});
}

U MergeScratch(U m, U n, U k) {
  const auto matrices = Add({Mul({m, k}), Mul({k, n}), Mul({m, n})});
  // Source tensors, redistributed operands, provider ABI operands/output,
  // public output and its inverse/placement copy. Global counts bound every
  // local NUMROC, including max(1, local_rows) empty-rank leading dimensions.
  return Add({ComplexBytes(Mul({6, matrices})), Mul({32, k}), kProviderReserve});
}

struct MeasurementBound {
  U bytes = 0;
  U batch = 0;
  U queries = 0;
  U output = 0;
};

MeasurementBound Measurement(const app::SamJobRequest& job, const Geometry& g) {
  const U sites = job.circuit.num_sites;
  const U b = g.maximum_bond, d = g.maximum_physical;
  const auto square = Mul({b, b});
  MeasurementBound result;
  if (!job.measurement.enabled) return result;
  const auto& request = job.measurement.request;
  // Each kind is bounded by S dot S: three components for every ordered
  // pair, plus three distinct one-point components per site when connected.
  // The appender deduplicates the one-point dependencies across pairs.
  result.queries = Add({1, request.probability_bitstrings.size(),
      request.xeb_samples.size(), Mul({3, request.observables.size(),
                                      Add({Mul({sites, sites}), sites})})});
  const U shots = request.sampling ? request.sampling->shots : 0;
  if (shots) {
    const auto& batch = job.measurement.sampling_parallelism.batch_size;
    result.batch = std::min(shots, batch.kind == measurement::SamplingParallelValueKind::kExplicit
        ? U(batch.explicit_value) : U(INT_MAX) / 2);
    Require(result.batch > 0, "parallel memory sampling batch must be positive");
    const auto& threads = job.measurement.sampling_parallelism.threads_per_rank;
    Require(threads.kind != measurement::SamplingParallelValueKind::kExplicit ||
                threads.explicit_value == 1, "x86 parallel sampling requires one thread per rank");
  }
  // DistributedTransfer::EvaluateContractions caps the default fixed-query
  // batch to four times the worker count (one in this deployment).
  const U slots = std::max({U{1}, std::min(U{4}, result.queries), result.batch});
  // Native measurement Panel() may select the entire physical block with
  // ample headroom. Bound that maximum, not the budget-dependent minimum.
  // Covers bra/ket panels, redistributed/native/public matrices, query caches,
  // prefixes, probabilities and reduction buffers. Backend Base/Panel use
  // 64*(l*l+r*r), 512*l*r, 128*batch*r and cached-input native matrices.
  const auto query_cache = Mul({slots, Add({Mul({32, square}), 1024})});
  const auto backend_base = Add({Mul({128, square}), Mul({4, kMeasurementReserve}),
                                 Mul({kRanks, 256}), Mul({64, slots, b}), query_cache});
  const auto backend_unit = Add({Mul({512, square}), Mul({128, slots, b}),
                                 Mul({16, Add({slots, 4}), square})});
  const auto panels = Add({backend_base, Mul({d, backend_unit})});
  // All fixed-query prefixes and immutable right environments can persist
  // across blocks. The result vectors retain all requested output records.
  // Prefix cache limit is queries*blocks. Each entry holds one chi^2
  // boundary, <=3*N+2 key words, and <=256 bytes of map/control overhead.
  const auto cache_entry = Add({ComplexBytes(square), Mul({8, Add({Mul({3, sites}), 2})}), 256});
  const auto environments = Add({Mul({result.queries, sites, cache_entry}),
      Mul({16, sites, square}), Mul({slots, Add({Mul({160, square}), 2048})})});
  // Output strings, vector entries, JSON result values and serialization
  // coexist; eight bytes per input bit plus 512 bytes per record covers the
  // representations retained by the integrated Stage 7 session.
  result.output = Mul({Add({shots, result.queries}), Add({Mul({8, sites}), 512})});
  result.bytes = Add({panels, environments, result.output,
                     Mul({4, kMeasurementReserve})});
  return result;
}
}  // namespace

Json BuildParallelCircuitMemory(const app::SamJobRequest& job) {
  Require(job.stage6.regroup_mode == "parallel", "parallel memory model requires parallel regroup mode");
  Require(job.circuit.num_sites && job.circuit.num_sites <= 27,
          "x86 parallel memory model supports 1 through 27 sites");
  planning::ValidateCircuitOperationModel(job);
  const auto topology = planning::ReadCircuitTopology(job);
  Require(!topology.partitions.empty(), "parallel memory topology is empty");
  const auto sites = job.circuit.num_sites;
  const U chi = job.stage6.retention.maximum_bond_dimension.value_or(0);
  Geometry maximum;
  U layout_peak = 0, gate_peak = 0, regroup_peak = 0, split_peak = 0, merge_peak = 0;
  U maximum_refinement = 0, maximum_transition_live = 0;
  bool has_gates = false, has_two_site_gates = false;
  for (const auto& layer : job.circuit.layers) {
    has_two_site_gates = has_two_site_gates || !layer.fused_two_site_gates.empty();
    has_gates = has_gates || !layer.one_site_gates.empty() ||
        !layer.unfused_one_site_gates.empty() || !layer.fused_two_site_gates.empty();
  }
  for (const auto& widths : topology.partitions) {
    const auto g = Layout(widths, sites, chi);
    maximum.elements = std::max(maximum.elements, g.elements);
    maximum.bond_elements = std::max(maximum.bond_elements, g.bond_elements);
    maximum.maximum_tensor = std::max(maximum.maximum_tensor, g.maximum_tensor);
    maximum.maximum_bond = std::max(maximum.maximum_bond, g.maximum_bond);
    maximum.maximum_physical = std::max(maximum.maximum_physical, g.maximum_physical);
    const auto resident = Add({ComplexBytes(g.elements), Mul({8, g.bond_elements})});
    layout_peak = std::max(layout_peak, resident);
    if (has_gates) {
      // Physical-only production placement uses ceil(d/active) tiles, hence
      // <=8 shards/block. Shared spectator gather/scatter can visit every
      // source/destination shard pair. The smallest admitted panel is4096
      // scalars (1024 groups of four), never one scalar. Bound all pairs and
      // shard-end rounding independently of which layout is selected.
      const auto panels = Mul({kRanks, kRanks, Add({(g.elements + 4095) / 4096, widths.size()})});
      // Per panel:128-byte panel, <=8 80-byte routes, 17 bytes/route transcript
      // indices, 512-byte provider control, 320-byte batch arrays and152-byte
      // aggregate. Doubling covers growth/preparation overlap (<4096 bytes).
      const auto control = Mul({4096, panels});
      // Automatic gate planning can select2^20 scalars even for tiny tensors.
      // Executor resize() uses that configured capacity, not useful elements:
      // two staging slots, two transformed slots and one transfer vector.
      const auto staging = ComplexBytes(Mul({has_two_site_gates ? U{5} : U{3}, U{1} << 20}));
      gate_peak = std::max(gate_peak, Add({Mul({2, resident}), control, staging}));
    }
  }
  for (const auto& transition : topology.transitions) {
    const auto& source = transition.first;
    const auto& target = transition.second;
    const auto plan = local::BuildRegroupingPlan(source, target);
    const auto s = Layout(source, sites, chi);
    const auto f = Layout(plan.refinement_partition(), sites, chi);
    const auto t = Layout(target, sites, chi);
    maximum_refinement = std::max(maximum_refinement, ComplexBytes(f.elements));
    // Original state survives until publication; refined tensors and target
    // publication may coexist. A second target covers multi-piece sealing.
    const auto live = Add({ComplexBytes(Add({s.elements, f.elements, Mul({2, t.elements})})),
        Mul({32, Add({s.bond_elements, f.bond_elements, t.bond_elements})})});
    maximum_transition_live = std::max(maximum_transition_live, live);
    U scratch = 0;
    std::size_t begin = 0;
    for (const auto& chain : plan.source_splits()) {
      const auto width = source.at(chain.source_block_index);
      std::size_t cursor = begin;
      for (std::size_t i = 0; i + 1 < chain.refinement_segments.size(); ++i) {
        const auto part = chain.refinement_segments[i];
        const auto shape = planning::SplitShape(planning::BondBound(cursor, sites, chi),
            part, begin + width - cursor - part, planning::BondBound(begin + width, sites, chi));
        const auto bytes = SplitScratch(shape.m, shape.n);
        split_peak = std::max(split_peak, bytes);
        scratch = std::max(scratch, bytes);
        cursor += part;
      }
      begin += width;
    }
    begin = 0;
    for (std::size_t b = 0; b < plan.target_merges().size(); ++b) {
      const auto& chain = plan.target_merges()[b];
      const auto& parts = plan.refinement_partition();
      std::size_t prefix = parts.at(chain.refinement_begin);
      for (std::size_t i = 1; i < chain.refinement_count; ++i) {
        const auto part = parts.at(chain.refinement_begin + i);
        const auto shape = planning::MergeShape(planning::BondBound(begin, sites, chi), prefix,
            part, planning::BondBound(begin + prefix + part, sites, chi),
            planning::BondBound(begin + prefix, sites, chi));
        const auto bytes = MergeScratch(shape.m, shape.n, shape.k);
        merge_peak = std::max(merge_peak, bytes);
        scratch = std::max(scratch, bytes);
        prefix += part;
      }
      begin += target.at(b);
    }
    // Placement bridges, source/target matrix conversions and immutable
    // routing plans are covered even if a whole tensor lands on one rank.
    const auto placement = Add({ComplexBytes(Mul({4, std::max({s.maximum_tensor,
        f.maximum_tensor, t.maximum_tensor})})), kMiB, Mul({kRanks, U{1} << 16})});
    regroup_peak = std::max(regroup_peak, Add({live, std::max(scratch, placement)}));
  }
  // Fixed-transcript redistribution windows have a 4 MiB ceiling. Allow
  // three coexisting immutable plans/windows and process-wide descriptors.
  // Checkpoint publication/readback may retain source, serialization and
  // decoded payload concurrently; no assumption about a lucky owner mapping.
  const U routing = Add({Mul({3, 4, kMiB}), Mul({65536, Add({sites, kRanks, 1})})});
  // Distributed product readback tiles are1 MiB. Allow simultaneous encode
  // and readback tiles; variable manifest/journal controls are in metadata.
  const U checkpoint = Add({Mul({4, layout_peak}), Mul({2, kMiB})});
  const auto measure = Measurement(job, maximum);
  const U norm = Add({Mul({1024, maximum.maximum_tensor}),
      Mul({128, Add({sites, 1}), maximum.maximum_bond, maximum.maximum_bond}),
      Mul({4, kMeasurementReserve})});
  const U observation = Add({checkpoint, norm, measure.bytes});
  // Count retained job/schedule/journal controls by workload, excluding
  // canonical_document because it contains the mutable admission budgets.
  U operations = 0;
  for (const auto& layer : job.circuit.layers)
    operations = Add({operations, layer.one_site_gates.size(), layer.unfused_one_site_gates.size(),
                      layer.fused_two_site_gates.size()});
  const U serialized_metadata = Add({job.circuit_document.dump().size(),
      job.partition_document.dump().size(), job.measurement.request_document.dump().size(),
      job.job_id.size(), job.circuit.provenance.dump().size()});
  // Input syntax trees, normalized records and serialization can coexist.
  // These documents contain scientific content only, never execution quotas.
  const U metadata = Add({Mul({16, serialized_metadata}), Mul({4096, Add({1, sites, operations,
      Mul({job.circuit.layers.size(), Add({sites, 1})}),
      Mul({topology.partitions.size(), Add({sites, 1})})})})});
  const U numeric_peak = Add({std::max({layout_peak, gate_peak, regroup_peak, observation}),
                             routing, metadata, kProviderReserve});
  const auto profile = job.stage6.performance_profile_enabled
      ? benchmark::ProfileMemoryEnvelope(kRanks,
          job.stage6.performance_profile_interval_capacity.value_or(benchmark::kMaxExclusiveIntervalCapacity))
      : benchmark::ProfileMemoryBound{};
  // Interval storage survives numerical execution and post-finalize Analyze.
  // Detail publication can overlap resident tensors. Analyze scratch and
  // publication trees are separate phases, so take their maximum.
  const U peak = Add({profile.interval_storage_bytes, profile.counter_snapshot_bytes,
      std::max(Add({numeric_peak, profile.publication_workspace_bytes}),
               profile.analysis_workspace_bytes)});
  return {{"model_version", "sam.x86.parallel-memory.v1"},
      {"memory_estimate_kind", "persistent-parallel-conservative-lifetime-envelope"},
      {"memory_status", "NOT_VERIFIED"},
      {"rank_peak_bytes", std::vector<U>(kRanks, peak)},
      {"node_peak_bytes", std::vector<U>{Mul({kRanks, peak})}},
      {"components", {{"max_layout_bytes", layout_peak},
          {"max_refinement_bytes", maximum_refinement},
          {"max_transition_live_bytes", maximum_transition_live},
          {"max_split_scratch_bytes", split_peak}, {"max_merge_scratch_bytes", merge_peak},
          {"gate_phase_bytes", gate_peak}, {"regroup_phase_bytes", regroup_peak},
          {"checkpoint_bytes", checkpoint}, {"norm_workspace_bytes", norm},
          {"measurement_workspace_bytes", measure.bytes},
          {"measurement_batch_upper_bound", measure.batch},
          {"measurement_query_upper_bound", measure.queries},
          {"measurement_output_bytes", measure.output},
          {"routing_allowance_bytes", routing}, {"metadata_allowance_bytes", metadata},
          {"profile_interval_capacity", profile.interval_capacity},
          {"profile_interval_storage_bytes", profile.interval_storage_bytes},
          {"profile_analysis_workspace_bytes", profile.analysis_workspace_bytes},
          {"profile_counter_snapshot_bytes", profile.counter_snapshot_bytes},
          {"profile_publication_workspace_bytes", profile.publication_workspace_bytes},
          {"provider_safety_reserve_bytes", kProviderReserve}}},
      {"basis", {{"runtime", "persistent-sharded-regroup-v1"},
          {"rank_mapping", "all-capacity-dependent-physical-axis-placements"},
          {"node_aggregation", "sum-of-eight-independent-rank-envelopes"},
          {"svd_workspace", "Netlib-PZGESVD-global-dimension-upper-bound-NB128-plus-QR-LQ"},
          {"measurement_panels", "full-physical-block-and-maximum-requested-batch"},
          {"profiling", job.stage6.performance_profile_interval_capacity
              ? "frozen-interval-capacity-and-compact-publication"
              : "supported-maximum-interval-capacity-and-compact-publication"},
          {"scope", "modeled-live-allocations-including-explicit-library-workspace-and-safety-reserves"},
          {"unmeasured", {"MPI-runtime-internal-allocations", "allocator-retention", "process-RSS", "node-cgroup-peak"}}}}};
}

void RequireParallelCircuitMemory(const Json& estimate, U rank_ceiling, U node_ceiling) {
  Require(estimate.is_object() && estimate.contains("rank_peak_bytes") &&
      estimate.contains("node_peak_bytes"), "parallel memory estimate is missing rank/node peaks");
  const auto& ranks = estimate.at("rank_peak_bytes");
  const auto& nodes = estimate.at("node_peak_bytes");
  Require(ranks.is_array() && ranks.size() == kRanks && nodes.is_array() && nodes.size() == 1,
          "parallel memory estimate requires eight rank peaks and one node peak");
  U total = 0;
  for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
    Require(ranks.at(rank).is_number_unsigned() && ranks.at(rank).get<U>() > 0,
            "parallel memory rank peak must be a positive unsigned integer");
    const auto peak = ranks.at(rank).get<U>();
    if (peak > rank_ceiling)
      throw std::invalid_argument("parallel memory rank " + std::to_string(rank) +
          " peak " + std::to_string(peak) + " exceeds rank ceiling " + std::to_string(rank_ceiling));
    total = Add({total, peak});
  }
  Require(nodes.at(0).is_number_unsigned() && nodes.at(0).get<U>() > 0,
          "parallel memory node peak must be a positive unsigned integer");
  Require(nodes.at(0).get<U>() == total, "parallel memory node peak differs from rank envelope sum");
  if (total > node_ceiling)
    throw std::invalid_argument("parallel memory node peak " + std::to_string(total) +
        " exceeds node ceiling " + std::to_string(node_ceiling));
}
}  // namespace sam::x86
