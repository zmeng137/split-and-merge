#include "experiment/circuit_ir_v2_adapter.h"

#include "contracts/deterministic_rng.h"
#include "contracts/gate_matrix.h"
#include "experiment/circuit_materializer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam {
namespace {

using nlohmann::ordered_json;

Matrix2 MultiplyInputMajor(const Matrix2 &first, const Matrix2 &second) {
  Matrix2 result{};
  for (std::size_t input = 0; input < 2; ++input) {
    for (std::size_t output = 0; output < 2; ++output) {
      for (std::size_t middle = 0; middle < 2; ++middle) {
        result[Matrix2Index(input, output)] +=
            first[Matrix2Index(input, middle)] *
            second[Matrix2Index(middle, output)];
      }
    }
  }
  return result;
}

std::uint64_t ProvenanceUint64(const ordered_json &provenance,
                               const char *key) {
  if (!provenance.contains(key) ||
      !provenance.at(key).is_number_unsigned()) {
    return 0;
  }
  return provenance.at(key).get<std::uint64_t>();
}

struct AccumulatorState {
  Matrix2 matrix = MakeIdentity2();
  std::vector<std::string> source_gate_ids;
  std::string last_source_name = "I2";
};

OneSiteGate TransportOneSite(std::size_t site,
                             const AccumulatorState &accumulator) {
  std::string name;
  if (accumulator.matrix == MakeIdentity2()) {
    name = "I2";
  } else if (accumulator.source_gate_ids.size() == 1) {
    name = accumulator.last_source_name;
  } else {
    name = "stage6_accumulated_2x2";
  }
  return {site, std::move(name), accumulator.matrix};
}

struct SourceTwoSite {
  std::string gate_id;
  std::string name;
  ordered_json parameters;
  Matrix4 matrix;
};

SourceTwoSite SyntheticIdentity(const std::string &layer_id,
                                const OrderedEdge &edge) {
  return {layer_id + "/edge:" + std::to_string(edge.first) + ":" +
              std::to_string(edge.second),
          "I4", ordered_json::object(), MakeIdentity4()};
}

TwoSiteGate TransportTwoSite(const OrderedEdge &edge,
                             const SourceTwoSite &source,
                             const Matrix2 &left, const Matrix2 &right) {
  TwoSiteGate result;
  result.sites = edge;
  result.source_kind = "explicit_4x4";
  if (source.name == "fSim" && source.parameters.contains("theta") &&
      source.parameters.contains("phi")) {
    result.source_kind = "fsim";
    result.source_theta = source.parameters.at("theta").get<double>();
    result.source_phi = source.parameters.at("phi").get<double>();
  }
  result.source_matrix = source.matrix;
  result.fused_matrix = FuseSingleSiteThenTwoSite(left, right, source.matrix);
  return result;
}

const ResolvedTwoSiteGate &GateForEdge(
    const ResolvedEntanglingLayer &layer, const OrderedEdge &edge) {
  const auto found = std::find_if(
      layer.gates.begin(), layer.gates.end(),
      [&edge](const ResolvedTwoSiteGate &gate) {
        return gate.sites == edge;
      });
  if (found == layer.gates.end()) {
    throw std::logic_error("validated resolved matching lost an edge");
  }
  return *found;
}

const OneSiteLoweringLineage &SiteLineage(
    const TransportLayerLoweringLineage &lineage, std::size_t site) {
  const auto found = std::find_if(
      lineage.one_site_sources.begin(), lineage.one_site_sources.end(),
      [site](const OneSiteLoweringLineage &source) {
        return source.site == site;
      });
  if (found == lineage.one_site_sources.end()) {
    throw std::invalid_argument("v2 adaptation lost one-site lineage");
  }
  return *found;
}

bool JsonEquivalent(const ordered_json &left, const ordered_json &right) {
  return nlohmann::json::parse(left.dump()) ==
         nlohmann::json::parse(right.dump());
}

void EmitBarrier(const ResolvedCircuit &resolved,
                 const ResolvedEntanglingLayer *logical_entangling,
                 bool synthetic_terminal,
                 std::vector<AccumulatorState> *accumulators,
                 CircuitIR *transport, CircuitLoweringLineage *lineage) {
  const std::size_t transport_index = transport->layers.size();
  const Pattern pattern = logical_entangling == nullptr
                              ? Pattern::A
                              : logical_entangling->pattern;
  const std::string carrier_layer_id =
      logical_entangling == nullptr
          ? "synthetic-terminal-" + std::to_string(transport_index)
          : logical_entangling->layer_id;

  EntanglingLayer layer;
  layer.layer_index = transport_index;
  layer.pattern = pattern;
  layer.one_site_gates.reserve(resolved.topology.num_sites);
  TransportLayerLoweringLineage layer_lineage;
  layer_lineage.transport_layer_index = transport_index;
  if (logical_entangling != nullptr) {
    layer_lineage.logical_entangling_layer_id =
        logical_entangling->layer_id;
  }
  layer_lineage.synthetic_terminal = synthetic_terminal;
  for (std::size_t site = 0; site < resolved.topology.num_sites; ++site) {
    layer.one_site_gates.push_back(
        TransportOneSite(site, (*accumulators)[site]));
    layer_lineage.one_site_sources.push_back(
        {site, (*accumulators)[site].source_gate_ids});
  }

  std::vector<bool> fused_site(resolved.topology.num_sites, false);
  const auto &matching =
      resolved.topology.matchings[static_cast<std::size_t>(pattern)];
  for (const OrderedEdge &edge : matching) {
    std::optional<SourceTwoSite> synthetic;
    const SourceTwoSite *source = nullptr;
    if (logical_entangling == nullptr) {
      synthetic = SyntheticIdentity(carrier_layer_id, edge);
      source = &*synthetic;
    } else {
      const ResolvedTwoSiteGate &logical =
          GateForEdge(*logical_entangling, edge);
      synthetic = SourceTwoSite{logical.gate_id, logical.name,
                                logical.parameters, logical.matrix};
      source = &*synthetic;
    }
    layer.fused_two_site_gates.push_back(TransportTwoSite(
        edge, *source, (*accumulators)[edge.first].matrix,
        (*accumulators)[edge.second].matrix));
    fused_site[edge.first] = true;
    fused_site[edge.second] = true;
    layer_lineage.two_site_sources.push_back(
        {edge, source->gate_id, source->name,
         logical_entangling == nullptr});
  }
  for (std::size_t site = 0; site < resolved.topology.num_sites; ++site) {
    if (!fused_site[site]) {
      layer.unfused_one_site_gates.push_back(layer.one_site_gates[site]);
    }
  }
  transport->layers.push_back(std::move(layer));
  lineage->layers.push_back(std::move(layer_lineage));

  for (AccumulatorState &accumulator : *accumulators) {
    accumulator = AccumulatorState{};
  }
}

}  // namespace

CircuitIrV2Adaptation AdaptResolvedCircuitToV2(
    const ResolvedCircuit &authenticated_circuit) {
  const ResolvedCircuit resolved =
      ValidateResolvedCircuitObject(authenticated_circuit);
  // Direct matrices are already lowered. Build lineage without multiplying
  // gates again; validation still authenticates the full source relationship.
  if (resolved.provenance.contains("frozen_circuit_ir_v2")) {
    auto frozen = ParseAndValidateCircuitIR(
        resolved.provenance.at("frozen_circuit_ir_v2"));
    const auto expected = MaterializeDirectCircuitIrV2(frozen);
    if (expected.fingerprint != resolved.fingerprint) {
      throw std::invalid_argument("frozen circuit is detached from resolved source");
    }
    CircuitLoweringLineage direct_lineage;
    direct_lineage.source_resolved_fingerprint = resolved.fingerprint;
    direct_lineage.transport_circuit_fingerprint = frozen.fingerprint;
    for (std::size_t index = 0; index < frozen.layers.size(); ++index) {
      const auto& singles = std::get<ResolvedOneSiteLayer>(resolved.layers[2 * index]);
      const auto& entangling = std::get<ResolvedEntanglingLayer>(resolved.layers[2 * index + 1]);
      TransportLayerLoweringLineage layer{index, entangling.layer_id, false, {}, {}};
      for (const auto& gate : singles.gates) {
        layer.one_site_sources.push_back({gate.site, {gate.gate_id}});
      }
      for (const auto& edge : resolved.topology.matchings[static_cast<std::size_t>(entangling.pattern)]) {
        const auto& gate = GateForEdge(entangling, edge);
        layer.two_site_sources.push_back({gate.sites, gate.gate_id, gate.name, false});
      }
      direct_lineage.layers.push_back(std::move(layer));
    }
    direct_lineage = ValidateCircuitLoweringLineage(direct_lineage, frozen);
    auto receipt = CircuitLoweringLineageToJson(direct_lineage);
    return {std::move(frozen), std::move(direct_lineage), std::move(receipt)};
  }
  CircuitIR transport;
  transport.schema = kCircuitIrSchema;
  transport.num_sites = resolved.topology.num_sites;
  transport.initial_bitstring = resolved.initial_bitstring;
  transport.topology = resolved.topology;
  transport.provenance =
      {{"data_version", "sam.stage6-resolved-adapter-v1"},
       {"generator_version", kCounterRngGeneratorVersion},
       {"master_seed", ProvenanceUint64(resolved.provenance, "master_seed")},
       {"circuit_instance",
        ProvenanceUint64(resolved.provenance, "circuit_instance")}};
  transport.fingerprint_algorithm = kCircuitFingerprintAlgorithm;

  std::vector<AccumulatorState> accumulators(resolved.topology.num_sites);
  CircuitLoweringLineage lineage;
  lineage.source_resolved_fingerprint = resolved.fingerprint;
  bool trailing_one_site_layer = false;
  for (const ResolvedLayer &logical_layer : resolved.layers) {
    if (const auto *singles =
            std::get_if<ResolvedOneSiteLayer>(&logical_layer)) {
      for (const ResolvedOneSiteGate &gate : singles->gates) {
        AccumulatorState &accumulator = accumulators[gate.site];
        // Input-major storage composes old*new, representing physical
        // U_acc <- U_new*U_acc in column-vector notation.
        accumulator.matrix =
            MultiplyInputMajor(accumulator.matrix, gate.matrix);
        accumulator.source_gate_ids.push_back(gate.gate_id);
        accumulator.last_source_name = gate.name;
      }
      trailing_one_site_layer = true;
      continue;
    }
    const auto &entangling =
        std::get<ResolvedEntanglingLayer>(logical_layer);
    EmitBarrier(resolved, &entangling, false, &accumulators, &transport,
                &lineage);
    trailing_one_site_layer = false;
  }
  if (trailing_one_site_layer || transport.layers.empty()) {
    EmitBarrier(resolved, nullptr, true, &accumulators, &transport,
                &lineage);
  }

  transport.fingerprint = ComputePhysicalFingerprint(transport);
  transport = ValidateCircuitIRObject(transport);
  lineage.transport_circuit_fingerprint = transport.fingerprint;
  lineage = ValidateCircuitLoweringLineage(lineage, transport);
  ordered_json receipt = CircuitLoweringLineageToJson(lineage);
  return {std::move(transport), std::move(lineage), std::move(receipt)};
}

void ValidateCircuitIrV2Adaptation(
    const ResolvedCircuit &authenticated_circuit,
    const CircuitIrV2Adaptation &adaptation) {
  const ResolvedCircuit resolved =
      ValidateResolvedCircuitObject(authenticated_circuit);
  const CircuitIR transport = ValidateCircuitIRObject(adaptation.circuit_ir);
  const CircuitLoweringLineage lineage = ValidateCircuitLoweringLineage(
      adaptation.lowering_lineage, transport);
  if (lineage.source_resolved_fingerprint != resolved.fingerprint) {
    throw std::invalid_argument(
        "v2 adaptation is detached from the resolved circuit");
  }
  const CircuitIrV2Adaptation expected = AdaptResolvedCircuitToV2(resolved);
  if (!JsonEquivalent(ToCanonicalJson(transport, true),
                      ToCanonicalJson(expected.circuit_ir, true))) {
    throw std::invalid_argument(
        "v2 transport content differs from deterministic source lowering");
  }

  std::vector<std::vector<std::string>> pending(resolved.topology.num_sites);
  std::size_t transport_index = 0;
  bool trailing_one_site = false;
  const auto validate_barrier =
      [&](const ResolvedEntanglingLayer *logical, bool synthetic_terminal) {
        if (transport_index >= lineage.layers.size()) {
          throw std::invalid_argument("v2 adaptation has too few barriers");
        }
        const auto &barrier = lineage.layers[transport_index];
        const bool logical_id_matches =
            logical == nullptr
                ? !barrier.logical_entangling_layer_id.has_value()
                : barrier.logical_entangling_layer_id == logical->layer_id;
        if (barrier.synthetic_terminal != synthetic_terminal ||
            !logical_id_matches) {
          throw std::invalid_argument(
              "v2 adaptation barrier is detached from logical chronology");
        }
        for (std::size_t site = 0; site < pending.size(); ++site) {
          if (SiteLineage(barrier, site).source_gate_ids != pending[site]) {
            throw std::invalid_argument(
                "v2 adaptation one-site lineage is detached from source gates");
          }
        }

        const Pattern pattern = logical == nullptr ? Pattern::A
                                                   : logical->pattern;
        const auto &matching = resolved.topology.matchings[
            static_cast<std::size_t>(pattern)];
        if (barrier.two_site_sources.size() != matching.size()) {
          throw std::invalid_argument(
              "v2 adaptation two-site lineage has the wrong cardinality");
        }
        for (std::size_t edge_index = 0; edge_index < matching.size();
             ++edge_index) {
          const OrderedEdge edge = matching[edge_index];
          const auto &source = barrier.two_site_sources[edge_index];
          if (!(source.sites == edge)) {
            throw std::invalid_argument(
                "v2 adaptation two-site lineage changed ordered endpoints");
          }
          if (logical == nullptr) {
            const std::string expected_id =
                "synthetic-terminal-" + std::to_string(transport_index) +
                "/edge:" + std::to_string(edge.first) + ":" +
                std::to_string(edge.second);
            if (!source.synthetic_identity || source.source_name != "I4" ||
                source.source_gate_id != expected_id) {
              throw std::invalid_argument(
                  "v2 adaptation synthetic terminal lineage is invalid");
            }
          } else {
            const auto &gate = GateForEdge(*logical, edge);
            if (source.synthetic_identity ||
                source.source_gate_id != gate.gate_id ||
                source.source_name != gate.name) {
              throw std::invalid_argument(
                  "v2 adaptation two-site lineage is detached from source gate");
            }
          }
        }
        for (auto &ids : pending) ids.clear();
        ++transport_index;
      };

  for (const ResolvedLayer &layer : resolved.layers) {
    if (const auto *singles = std::get_if<ResolvedOneSiteLayer>(&layer)) {
      for (const auto &gate : singles->gates) {
        pending[gate.site].push_back(gate.gate_id);
      }
      trailing_one_site = true;
      continue;
    }
    validate_barrier(&std::get<ResolvedEntanglingLayer>(layer), false);
    trailing_one_site = false;
  }
  if (trailing_one_site || transport.layers.empty()) {
    validate_barrier(nullptr, true);
  }
  if (transport_index != transport.layers.size()) {
    throw std::invalid_argument("v2 adaptation has extra transport barriers");
  }
  const ordered_json expected_receipt = CircuitLoweringLineageToJson(lineage);
  if (!JsonEquivalent(adaptation.lowering_receipt, expected_receipt)) {
    throw std::invalid_argument(
        "v2 adaptation JSON receipt differs from typed lineage");
  }
}

}  // namespace sam
