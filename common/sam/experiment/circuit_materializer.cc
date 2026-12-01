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

GateDefinition IdentityDefinition(std::size_t arity) {
  GateDefinition definition;
  definition.name = arity == 1 ? "I2" : "I4";
  return definition;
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

ordered_json SeededReceipt(const SeededCatalogPolicy &policy,
                           const GateResolutionContext &context,
                           std::size_t arity, std::size_t selected) {
  return {{"mode", "seeded_random_from_finite_catalog"},
          {"policy_version", policy.policy_version},
          {"catalog_sha256",
           ComputeGateCatalogFingerprint(policy, arity)},
          {"selected_index", selected},
          {"master_seed", context.master_seed},
          {"circuit_instance", context.circuit_instance},
          {"layer_id", context.layer_id},
          {"location_id", context.location_id},
          {"purpose", context.purpose}};
}

ResolvedOneSiteGate MaterializeOneSite(
    const GateAssignmentPolicy &policy, const CustomCircuitSource &source,
    const std::string &layer_id, std::size_t site) {
  const std::string gate_id =
      layer_id + "/site/" + std::to_string(site);
  if (const auto *explicit_policy =
          std::get_if<ExplicitGatePolicy>(&policy)) {
    const auto override = std::find_if(
        explicit_policy->one_site_overrides.begin(),
        explicit_policy->one_site_overrides.end(),
        [site](const OneSiteGateAssignment &assignment) {
          return assignment.site == site;
        });
    if (override != explicit_policy->one_site_overrides.end()) {
      return ResolveOneSiteGate(override->gate, gate_id, site,
                                {{"mode", "explicit"},
                                 {"assignment", "override"}});
    }
    if (explicit_policy->default_gate.has_value()) {
      return ResolveOneSiteGate(*explicit_policy->default_gate, gate_id, site,
                                {{"mode", "explicit"},
                                 {"assignment", "default"}});
    }
    return ResolveOneSiteGate(IdentityDefinition(1), gate_id, site,
                              {{"mode", "explicit"},
                               {"assignment", "omitted_identity"}});
  }

  const auto &seeded = std::get<SeededCatalogPolicy>(policy);
  if (!source.master_seed.has_value()) {
    Invalid("validated seeded policy lost its master_seed");
  }
  GateResolutionContext context{*source.master_seed,
                                source.circuit_instance,
                                layer_id,
                                "site:" + std::to_string(site),
                                "one_site_gate"};
  const std::size_t selected = SelectCatalogIndex(seeded, context, 1);
  return ResolveOneSiteGate(seeded.catalog[selected], gate_id, site,
                            SeededReceipt(seeded, context, 1, selected));
}

ResolvedTwoSiteGate MaterializeTwoSite(
    const GateAssignmentPolicy &policy, const CustomCircuitSource &source,
    const std::string &layer_id, const OrderedEdge &edge) {
  const std::string gate_id = layer_id + "/" + EdgeLocation(edge);
  if (const auto *explicit_policy =
          std::get_if<ExplicitGatePolicy>(&policy)) {
    const auto override = std::find_if(
        explicit_policy->two_site_overrides.begin(),
        explicit_policy->two_site_overrides.end(),
        [&edge](const TwoSiteGateAssignment &assignment) {
          return assignment.sites == edge;
        });
    if (override != explicit_policy->two_site_overrides.end()) {
      return ResolveTwoSiteGate(override->gate, gate_id, edge,
                                {{"mode", "explicit"},
                                 {"assignment", "override"}});
    }
    if (explicit_policy->default_gate.has_value()) {
      return ResolveTwoSiteGate(*explicit_policy->default_gate, gate_id, edge,
                                {{"mode", "explicit"},
                                 {"assignment", "default"}});
    }
    return ResolveTwoSiteGate(IdentityDefinition(2), gate_id, edge,
                              {{"mode", "explicit"},
                               {"assignment", "omitted_identity"}});
  }

  const auto &seeded = std::get<SeededCatalogPolicy>(policy);
  if (!source.master_seed.has_value()) {
    Invalid("validated seeded policy lost its master_seed");
  }
  GateResolutionContext context{*source.master_seed,
                                source.circuit_instance,
                                layer_id,
                                EdgeLocation(edge),
                                "two_site_gate"};
  const std::size_t selected = SelectCatalogIndex(seeded, context, 2);
  return ResolveTwoSiteGate(seeded.catalog[selected], gate_id, edge,
                            SeededReceipt(seeded, context, 2, selected));
}

void RejectOffMatchingOverrides(const ExplicitGatePolicy &policy,
                                const std::vector<OrderedEdge> &matching,
                                const std::string &layer_id) {
  std::set<EdgeKey> expected;
  for (const OrderedEdge &edge : matching) {
    expected.insert({edge.first, edge.second});
  }
  for (const TwoSiteGateAssignment &assignment : policy.two_site_overrides) {
    if (expected.count(
            {assignment.sites.first, assignment.sites.second}) == 0) {
      Invalid(layer_id + " contains an off-matching or reversed override");
    }
  }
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

ResolvedCircuit MaterializeCustomCircuit(
    const CustomCircuitSource &source) {
  ValidateStage6CircuitSource(Stage6CircuitSource{source});
  ResolvedCircuit result;
  result.schema = kResolvedCircuitSchema;
  result.initial_bitstring = source.initial_bitstring;
  result.topology = BuildTrimmedAlternatingGridTopology(source.topology);

  for (const CustomCircuitLayer &layer : source.layers) {
    if (const auto *singles = std::get_if<CustomOneSiteLayer>(&layer)) {
      ResolvedOneSiteLayer resolved;
      resolved.layer_id = singles->layer_id;
      resolved.gates.reserve(result.topology.num_sites);
      for (std::size_t site = 0; site < result.topology.num_sites; ++site) {
        resolved.gates.push_back(MaterializeOneSite(
            singles->policy, source, singles->layer_id, site));
      }
      result.layers.push_back(std::move(resolved));
      continue;
    }

    const auto &entangling = std::get<CustomEntanglingLayer>(layer);
    const auto &matching = result.topology.matchings[
        static_cast<std::size_t>(entangling.pattern)];
    if (const auto *explicit_policy =
            std::get_if<ExplicitGatePolicy>(&entangling.policy)) {
      RejectOffMatchingOverrides(*explicit_policy, matching,
                                 entangling.layer_id);
    }
    ResolvedEntanglingLayer resolved;
    resolved.layer_id = entangling.layer_id;
    resolved.pattern = entangling.pattern;
    resolved.gates.reserve(matching.size());
    for (const OrderedEdge &edge : matching) {
      resolved.gates.push_back(MaterializeTwoSite(
          entangling.policy, source, entangling.layer_id, edge));
    }
    result.layers.push_back(std::move(resolved));
  }

  result.provenance =
      {{"source_mode", "custom"},
       {"topology",
        {{"tall_height", source.topology.tall_height},
         {"width", source.topology.width},
         {"trim_rightmost_bottom",
          source.topology.trim_rightmost_bottom}}},
       {"master_seed", source.master_seed.has_value()
                           ? ordered_json(*source.master_seed)
                           : ordered_json(nullptr)},
       {"circuit_instance", source.circuit_instance},
       {"gate_resolver_version", kStage6GateResolverVersion}};
  result.fingerprint_algorithm = kResolvedCircuitFingerprintAlgorithm;
  result.fingerprint = ComputeResolvedCircuitFingerprint(result);
  return ValidateResolvedCircuitObject(result);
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
