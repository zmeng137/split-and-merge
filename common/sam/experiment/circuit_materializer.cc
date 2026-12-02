#include "experiment/circuit_materializer.h"

#include "experiment/gate_resolver.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sam {
namespace {

using EdgeKey = std::pair<std::size_t, std::size_t>;
using nlohmann::ordered_json;

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("cannot materialize Stage 6 circuit: " +
                              message);
}

ordered_json MatrixJson(const Matrix4 &matrix) {
  ordered_json result = ordered_json::array();
  for (const Complex value : matrix) {
    result.push_back(ordered_json::array(
        {value.real() == 0.0 ? 0.0 : value.real(),
         value.imag() == 0.0 ? 0.0 : value.imag()}));
  }
  return result;
}

std::string EdgeLocation(const OrderedEdge &edge) {
  return "edge:" + std::to_string(edge.first) + ":" +
         std::to_string(edge.second);
}

std::string DirectTwoSiteName(const TwoSiteGate &gate) {
  if (gate.source_kind == "fsim") return "fSim";
  if (gate.source_kind == "explicit_4x4") {
    return gate.source_matrix == MakeIdentity4() ? "I4" : "explicit_4x4";
  }
  Invalid("authenticated CircuitIR contains an unknown source gate kind");
}

ordered_json DirectTwoSiteParameters(const TwoSiteGate &gate) {
  if (gate.source_kind == "fsim") {
    return {{"theta", *gate.source_theta}, {"phi", *gate.source_phi}};
  }
  return ordered_json::object();
}

}  // namespace

Topology BuildTrimmedAlternatingGridTopology(
    const CustomTopologySpec &spec) {
  return BuildTrimmedAlternatingGridTopology(
      spec.tall_height, spec.width, spec.trim_rightmost_bottom);
}

ResolvedCircuit MaterializeDirectCircuitIrV2(
    const CircuitIR &authenticated_ir) {
  const CircuitIR ir = ValidateCircuitIRObject(authenticated_ir);
  ResolvedCircuit result;
  result.schema = kResolvedCircuitSchema;
  result.initial_bitstring = ir.initial_bitstring;
  result.topology = ir.topology;

  for (const EntanglingLayer &source_layer : ir.layers) {
    const std::string prefix =
        "v2/layer/" + std::to_string(source_layer.layer_index);
    ResolvedOneSiteLayer singles;
    singles.layer_id = prefix + "/one-site";
    singles.gates.reserve(source_layer.one_site_gates.size());
    for (const OneSiteGate &gate : source_layer.one_site_gates) {
      singles.gates.push_back(
          {singles.layer_id + "/site/" + std::to_string(gate.site),
           gate.site,
           ((gate.name == "stage6_accumulated_2x2" || gate.name == "Rx" || gate.name == "Ry" || gate.name == "Rz" || gate.name == "Rn") ? "explicit_2x2" : gate.name),
           ordered_json::object(),
           gate.matrix,
           {{"mode", "direct_circuit_ir_v2"},
            {"source_layer_index", source_layer.layer_index},
            {"source_role", "selected_one_site_gate"}}});
    }
    result.layers.push_back(std::move(singles));

    ResolvedEntanglingLayer entangling;
    entangling.layer_id = prefix + "/entangling";
    entangling.pattern = source_layer.pattern;
    entangling.gates.reserve(source_layer.fused_two_site_gates.size());
    for (const TwoSiteGate &gate : source_layer.fused_two_site_gates) {
      entangling.gates.push_back(
          {entangling.layer_id + "/" + EdgeLocation(gate.sites),
           gate.sites,
           DirectTwoSiteName(gate),
           DirectTwoSiteParameters(gate),
           gate.source_matrix,
           {{"mode", "direct_circuit_ir_v2"},
            {"source_layer_index", source_layer.layer_index},
            {"source_role", "two_site_source_gate"},
            {"v2_fused_matrix", MatrixJson(gate.fused_matrix)}}});
    }
    result.layers.push_back(std::move(entangling));
  }

  result.provenance =
      {{"source_mode", "direct_circuit_ir_v2"},
       {"source_schema", ir.schema},
       {"source_fingerprint", ir.fingerprint},
       {"source_fingerprint_algorithm", ir.fingerprint_algorithm},
       {"source_provenance", ir.provenance},
       {"frozen_circuit_ir_v2", ToCanonicalJson(ir, true)}};
  result.fingerprint_algorithm = kResolvedCircuitFingerprintAlgorithm;
  result.fingerprint = ComputeResolvedCircuitFingerprint(result);
  return ValidateResolvedCircuitObject(result);
}

}  // namespace sam
