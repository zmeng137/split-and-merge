#include "circuit_compiler.h"

#include "core/deterministic_rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace sam {
namespace {

[[noreturn]] void InputError(const std::string &message) {
  throw ExperimentSpecError(ExperimentSpecErrorCode::kInputError, message);
}

std::size_t PatternIndex(Pattern pattern) {
  const std::size_t index = static_cast<std::size_t>(pattern);
  if (index >= 4) {
    InputError("pattern value is outside A-D");
  }
  return index;
}

std::string DataVersion(const ExperimentSpec &spec) {
  switch (spec.mode) {
    case ExperimentMode::kAlternatingGridRcs:
      return "alternating_grid_rcs-v1";
    case ExperimentMode::kCustomAbcd:
      return "custom_abcd-v1";
    case ExperimentMode::kSycamore2019:
    case ExperimentMode::kZuchongzhi3_83q:
      if (spec.preset.has_value()) {
        return spec.preset->version;
      }
      InputError("paper preset descriptor is missing");
  }
  InputError("experiment mode is invalid");
}

bool SamePhysicalEdge(const OrderedEdge &left, const OrderedEdge &right) {
  return UndirectedEdgeKey(left) == UndirectedEdgeKey(right);
}

bool IsPhysicalEdge(const Topology &topology, const OrderedEdge &edge) {
  return std::any_of(topology.physical_edges.begin(),
                     topology.physical_edges.end(),
                     [&edge](const OrderedEdge &candidate) {
                       return SamePhysicalEdge(candidate, edge);
                     });
}

void ValidateGateSpec(const TwoSiteGateSpec &gate) {
  if (gate.kind == "fsim") {
    if (!gate.theta.has_value() || !gate.phi.has_value()) {
      InputError("fSim gate requires theta and phi");
    }
    if (!std::isfinite(*gate.theta) || !std::isfinite(*gate.phi)) {
      InputError("fSim theta and phi must be finite");
    }
    if (MaxAbsDifference(gate.matrix, MakeFSim(*gate.theta, *gate.phi)) >
        1e-13) {
      InputError("fSim parameters disagree with the gate matrix");
    }
  } else if (gate.kind == "explicit_4x4") {
    if (gate.theta.has_value() || gate.phi.has_value()) {
      InputError("explicit_4x4 gate must not contain theta or phi");
    }
  } else {
    InputError("unsupported two-site gate kind");
  }
  ValidateUnitary(gate.matrix, 1e-12);
}

const Matrix2 &OneSiteMatrix(std::size_t choice,
                             const std::array<Matrix2, 3> &matrices) {
  if (choice >= matrices.size()) {
    throw std::logic_error("one-site gate choice is invalid");
  }
  return matrices[choice];
}

const char *OneSiteName(std::size_t choice) {
  constexpr std::array<const char *, 3> kNames{{"sqrtX", "sqrtY", "sqrtW"}};
  if (choice >= kNames.size()) {
    throw std::logic_error("one-site gate choice is invalid");
  }
  return kNames[choice];
}

std::size_t ChooseOneSiteGate(std::uint64_t draw,
                              std::optional<std::size_t> previous) {
  if (!previous.has_value()) {
    return static_cast<std::size_t>(draw % 3U);
  }
  std::array<std::size_t, 2> alternatives{};
  std::size_t next = 0;
  for (std::size_t choice = 0; choice < 3; ++choice) {
    if (choice != *previous) {
      alternatives[next++] = choice;
    }
  }
  return alternatives[static_cast<std::size_t>(draw & 1U)];
}

void ValidateCompileInput(const ExperimentSpec &spec) {
  if (spec.schema != "sam.experiment.v1") {
    InputError("unsupported experiment schema");
  }
  if (spec.cycles == 0 || spec.pattern_sequence.empty()) {
    InputError("circuit must contain a positive number of layers and patterns");
  }
  if (spec.random.generator_version != kCounterRngGeneratorVersion) {
    InputError("unsupported deterministic RNG version");
  }
  if (spec.one_site_gate_set != "google_sqrt_xyw_v1") {
    InputError("unsupported one-site gate set");
  }
  if (!spec.topology.has_value()) {
    InputError("materializable experiment has no topology");
  }
  std::set<std::pair<std::size_t, std::size_t>> edge_override_keys;
  for (const EdgeGateOverride &override : spec.edge_overrides) {
    if (!IsPhysicalEdge(*spec.topology, override.sites)) {
      InputError("edge override targets a nonphysical edge");
    }
    if (!edge_override_keys.insert(UndirectedEdgeKey(override.sites)).second) {
      InputError("duplicate undirected edge override");
    }
  }
  std::set<std::pair<
      std::size_t, std::pair<std::size_t, std::size_t>>>
      cycle_override_keys;
  for (const CycleEdgeGateOverride &override : spec.cycle_edge_overrides) {
    if (!IsPhysicalEdge(*spec.topology, override.sites)) {
      InputError("cycle-edge override targets a nonphysical edge");
    }
    if (!cycle_override_keys
             .insert({override.layer, UndirectedEdgeKey(override.sites)})
             .second) {
      InputError("duplicate layer and undirected edge cycle override");
    }
  }
  try {
    ValidateTopology(*spec.topology);
    ValidateGateSpec(spec.two_site_gate);
    for (const auto &gate : spec.pattern_gate_overrides) {
      if (gate.has_value()) {
        ValidateGateSpec(*gate);
      }
    }
    for (const EdgeGateOverride &override : spec.edge_overrides) {
      ValidateGateSpec(override.gate);
    }
    for (const CycleEdgeGateOverride &override : spec.cycle_edge_overrides) {
      ValidateGateSpec(override.gate);
    }
  } catch (const std::invalid_argument &error) {
    InputError(error.what());
  }
  if (spec.num_sites != spec.topology->num_sites) {
    InputError("experiment and topology site counts differ");
  }
  if (spec.initial_state.has_value()) {
    if (spec.initial_state->size() != spec.num_sites ||
        spec.initial_state->find_first_not_of("01") != std::string::npos) {
      InputError("initial bitstring does not match the topology");
    }
  }
}

bool IsActive(const Topology &topology, Pattern pattern,
              const OrderedEdge &sites) {
  const auto &matching = topology.matchings[PatternIndex(pattern)];
  return std::any_of(matching.begin(), matching.end(),
                     [&sites](const OrderedEdge &edge) {
                       return SamePhysicalEdge(edge, sites);
                     });
}

void ValidateCycleOverrides(const ExperimentSpec &spec) {
  for (const CycleEdgeGateOverride &override : spec.cycle_edge_overrides) {
    if (override.layer >= spec.cycles) {
      InputError("cycle-edge override layer is out of range");
    }
    const Pattern pattern =
        spec.pattern_sequence[override.layer % spec.pattern_sequence.size()];
    if (!IsActive(*spec.topology, pattern, override.sites)) {
      InputError("cycle-edge override targets an edge inactive in its layer");
    }
  }
}

std::uint64_t CheckedAdd(std::uint64_t left, std::uint64_t right,
                         const char *what) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    InputError(std::string("circuit volume overflow while adding ") + what);
  }
  return left + right;
}

std::uint64_t CheckedMultiply(std::uint64_t left, std::uint64_t right,
                              const char *what) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    InputError(std::string("circuit volume overflow while multiplying ") +
               what);
  }
  return left * right;
}

std::uint64_t SizeAsU64(std::size_t value, const char *what) {
  if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
    if (value > std::numeric_limits<std::uint64_t>::max()) {
      InputError(std::string("circuit volume exceeds uint64 for ") + what);
    }
  }
  return static_cast<std::uint64_t>(value);
}

struct EffectiveGate {
  OrderedEdge sites;
  const TwoSiteGateSpec *gate;
};

EffectiveGate ResolveGate(const ExperimentSpec &spec, std::size_t layer,
                          Pattern pattern, const OrderedEdge &matching_edge) {
  EffectiveGate effective{matching_edge, &spec.two_site_gate};
  const auto &pattern_override = spec.pattern_gate_overrides[PatternIndex(pattern)];
  if (pattern_override.has_value()) {
    effective.gate = &*pattern_override;
  }
  for (const EdgeGateOverride &override : spec.edge_overrides) {
    if (SamePhysicalEdge(override.sites, matching_edge)) {
      effective = {override.sites, &override.gate};
      break;
    }
  }
  for (const CycleEdgeGateOverride &override : spec.cycle_edge_overrides) {
    if (override.layer == layer &&
        SamePhysicalEdge(override.sites, matching_edge)) {
      effective = {override.sites, &override.gate};
      break;
    }
  }
  return effective;
}

}  // namespace

CircuitVolumeEstimate EstimateCircuitVolume(const ExperimentSpec &spec) {
  if (!spec.topology.has_value()) {
    InputError("circuit volume requires a materialized topology");
  }
  if (spec.cycles == 0 || spec.pattern_sequence.empty()) {
    InputError("circuit volume requires positive layers and patterns");
  }

  const std::uint64_t cycles = SizeAsU64(spec.cycles, "cycles");
  const std::uint64_t pattern_count =
      SizeAsU64(spec.pattern_sequence.size(), "pattern count");
  const std::uint64_t sites = SizeAsU64(spec.num_sites, "site count");
  const std::uint64_t complete_repetitions = cycles / pattern_count;
  const std::uint64_t prefix = cycles % pattern_count;

  std::uint64_t selected = 0;
  std::uint64_t fused = 0;
  std::uint64_t unfused = 0;
  for (std::size_t position = 0; position < spec.pattern_sequence.size();
       ++position) {
    const std::uint64_t occurrences = CheckedAdd(
        complete_repetitions, position < prefix ? 1U : 0U,
        "pattern occurrences");
    const std::size_t pattern_index = PatternIndex(spec.pattern_sequence[position]);
    const std::uint64_t matching_size = SizeAsU64(
        spec.topology->matchings[pattern_index].size(), "matching size");
    const std::uint64_t fused_sites =
        CheckedMultiply(2U, matching_size, "fused sites");
    if (fused_sites > sites) {
      InputError("matching uses more sites than the topology contains");
    }
    selected = CheckedAdd(
        selected, CheckedMultiply(occurrences, sites, "selected gates"),
        "selected gates");
    fused = CheckedAdd(
        fused,
        CheckedMultiply(occurrences, matching_size, "fused gates"),
        "fused gates");
    unfused = CheckedAdd(
        unfused,
        CheckedMultiply(occurrences, sites - fused_sites, "unfused gates"),
        "unfused gates");
  }

  const std::uint64_t gate_records =
      CheckedAdd(CheckedAdd(selected, fused, "gate records"), unfused,
                 "gate records");
  if (gate_records > kMaxMaterializedGateRecords) {
    InputError("circuit exceeds the materialized gate-record limit");
  }

  constexpr std::uint64_t kBaseBytes = 4096;
  constexpr std::uint64_t kTopologySiteBytes = 128;
  constexpr std::uint64_t kTopologyEdgeBytes = 64;
  constexpr std::uint64_t kLayerBytes = 256;
  constexpr std::uint64_t kOneSiteGateBytes = 512;
  constexpr std::uint64_t kFusedSourceGateBytes = 4096;

  std::uint64_t matching_edges = 0;
  for (const auto &matching : spec.topology->matchings) {
    matching_edges = CheckedAdd(matching_edges, SizeAsU64(matching.size(),
                                                          "matching edges"),
                                "matching edges");
  }
  const std::uint64_t topology_edges = CheckedAdd(
      SizeAsU64(spec.topology->physical_edges.size(), "physical edges"),
      matching_edges, "topology edges");

  std::uint64_t bytes = kBaseBytes;
  bytes = CheckedAdd(bytes,
                     CheckedMultiply(sites, kTopologySiteBytes,
                                     "topology site bytes"),
                     "canonical bytes");
  bytes = CheckedAdd(bytes,
                     CheckedMultiply(topology_edges, kTopologyEdgeBytes,
                                     "topology edge bytes"),
                     "canonical bytes");
  bytes = CheckedAdd(
      bytes, CheckedMultiply(cycles, kLayerBytes, "layer bytes"),
      "canonical bytes");
  bytes = CheckedAdd(
      bytes,
      CheckedMultiply(selected, kOneSiteGateBytes, "selected gate bytes"),
      "canonical bytes");
  bytes = CheckedAdd(
      bytes,
      CheckedMultiply(unfused, kOneSiteGateBytes, "unfused gate bytes"),
      "canonical bytes");
  bytes = CheckedAdd(
      bytes,
      CheckedMultiply(fused, kFusedSourceGateBytes, "fused gate bytes"),
      "canonical bytes");
  if (bytes > kMaxEstimatedCanonicalIrBytes) {
    InputError("circuit exceeds the estimated canonical-IR byte limit");
  }

  return {static_cast<std::size_t>(selected),
          static_cast<std::size_t>(fused),
          static_cast<std::size_t>(unfused), bytes};
}

void ValidateMaterializableExperiment(const ExperimentSpec &spec) {
  ValidateCompileInput(spec);
  ValidateCycleOverrides(spec);
  (void)EstimateCircuitVolume(spec);
}

CircuitIR CompileCircuit(const ExperimentSpec &spec) {
  if (spec.mode == ExperimentMode::kSycamore2019 ||
      spec.mode == ExperimentMode::kZuchongzhi3_83q) {
    throw ExperimentSpecError(
        ExperimentSpecErrorCode::kPresetDatasetUnavailable,
        "paper preset data package is unavailable in Stage 1");
  }
  ValidateMaterializableExperiment(spec);

  const std::string data_version = DataVersion(spec);
  CircuitIR ir;
  ir.schema = kCircuitIrSchema;
  ir.num_sites = spec.num_sites;
  ir.initial_bitstring =
      spec.initial_state.value_or(std::string(spec.num_sites, '0'));
  ir.topology = *spec.topology;
  ir.provenance = nlohmann::ordered_json{
      {"data_version", data_version},
      {"generator_version", spec.random.generator_version},
      {"master_seed", spec.random.master_seed},
      {"circuit_instance", spec.random.circuit_instance}};
  ir.fingerprint_algorithm = kCircuitFingerprintAlgorithm;

  const std::array<Matrix2, 3> one_site_matrices{
      {MakeSqrtX(), MakeSqrtY(), MakeSqrtW()}};
  std::vector<std::optional<std::size_t>> previous(spec.num_sites);
  ir.layers.reserve(spec.cycles);

  for (std::size_t layer_index = 0; layer_index < spec.cycles;
       ++layer_index) {
    EntanglingLayer layer;
    layer.layer_index = layer_index;
    layer.pattern =
        spec.pattern_sequence[layer_index % spec.pattern_sequence.size()];
    layer.one_site_gates.reserve(spec.num_sites);

    for (std::size_t site = 0; site < spec.num_sites; ++site) {
      const std::uint64_t draw = DeterministicDraw(
          {spec.random.master_seed, data_version,
           spec.random.circuit_instance, spec.pattern_sequence.size(),
           layer_index, site, 0, spec.random.generator_version});
      const std::size_t choice = ChooseOneSiteGate(draw, previous[site]);
      previous[site] = choice;
      layer.one_site_gates.push_back(
          {site, OneSiteName(choice), OneSiteMatrix(choice, one_site_matrices)});
    }

    std::vector<bool> fused_site(spec.num_sites, false);
    const auto &matching = ir.topology.matchings[PatternIndex(layer.pattern)];
    layer.fused_two_site_gates.reserve(matching.size());
    for (const OrderedEdge &matching_edge : matching) {
      const EffectiveGate effective =
          ResolveGate(spec, layer_index, layer.pattern, matching_edge);
      const Matrix2 &left = layer.one_site_gates[effective.sites.first].matrix;
      const Matrix2 &right = layer.one_site_gates[effective.sites.second].matrix;
      layer.fused_two_site_gates.push_back(
          {effective.sites, effective.gate->kind, effective.gate->theta,
           effective.gate->phi, effective.gate->matrix,
           FuseSingleSiteThenTwoSite(left, right, effective.gate->matrix)});
      fused_site[effective.sites.first] = true;
      fused_site[effective.sites.second] = true;
    }
    for (const OneSiteGate &gate : layer.one_site_gates) {
      if (!fused_site[gate.site]) {
        layer.unfused_one_site_gates.push_back(gate);
      }
    }
    ir.layers.push_back(std::move(layer));
  }

  ir.fingerprint = ComputePhysicalFingerprint(ir);
  return ir;
}

}  // namespace sam
