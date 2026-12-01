#include "contracts/circuit_lowering_lineage.h"

#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam {
namespace {

void RequireNewSourceId(const std::string &id, std::set<std::string> *seen) {
  if (id.empty() || !seen->insert(id).second) {
    throw std::invalid_argument(
        "lowering lineage source gate IDs must be nonempty and unique");
  }
}

}  // namespace

CircuitLoweringLineage ValidateCircuitLoweringLineage(
    const CircuitLoweringLineage &lineage,
    const CircuitIR &authenticated_transport) {
  if (lineage.source_resolved_fingerprint.empty() ||
      lineage.transport_circuit_fingerprint !=
          authenticated_transport.fingerprint ||
      lineage.layers.size() != authenticated_transport.layers.size()) {
    throw std::invalid_argument(
        "lowering lineage is not bound to the authenticated transport");
  }

  std::set<std::string> seen_source_ids;
  for (std::size_t layer_index = 0; layer_index < lineage.layers.size();
       ++layer_index) {
    const auto &source = lineage.layers[layer_index];
    const auto &transport = authenticated_transport.layers[layer_index];
    if (source.transport_layer_index != layer_index ||
        source.one_site_sources.size() !=
            authenticated_transport.num_sites ||
        source.two_site_sources.size() !=
            transport.fused_two_site_gates.size() ||
        (source.synthetic_terminal &&
         source.logical_entangling_layer_id.has_value()) ||
        (!source.synthetic_terminal &&
         !source.logical_entangling_layer_id.has_value())) {
      throw std::invalid_argument("lowering lineage layer cover is invalid");
    }

    std::vector<bool> covered(authenticated_transport.num_sites, false);
    for (const auto &site_source : source.one_site_sources) {
      if (site_source.site >= authenticated_transport.num_sites ||
          covered[site_source.site]) {
        throw std::invalid_argument(
            "lowering lineage one-site cover is invalid");
      }
      covered[site_source.site] = true;
      for (const std::string &id : site_source.source_gate_ids) {
        RequireNewSourceId(id, &seen_source_ids);
      }
    }
    for (const bool present : covered) {
      if (!present) {
        throw std::invalid_argument(
            "lowering lineage one-site cover is incomplete");
      }
    }

    for (std::size_t edge_index = 0;
         edge_index < source.two_site_sources.size(); ++edge_index) {
      const auto &edge_source = source.two_site_sources[edge_index];
      if (!(edge_source.sites ==
            transport.fused_two_site_gates[edge_index].sites) ||
          edge_source.source_name.empty()) {
        throw std::invalid_argument(
            "lowering lineage two-site cover is invalid");
      }
      RequireNewSourceId(edge_source.source_gate_id, &seen_source_ids);
    }
  }
  return lineage;
}

nlohmann::ordered_json CircuitLoweringLineageToJson(
    const CircuitLoweringLineage &lineage) {
  using nlohmann::ordered_json;
  ordered_json layers = ordered_json::array();
  for (const auto &layer : lineage.layers) {
    ordered_json site_sources = ordered_json::array();
    for (const auto &site : layer.one_site_sources) {
      site_sources.push_back({{"site", site.site},
                              {"source_gate_ids", site.source_gate_ids}});
    }
    ordered_json edge_sources = ordered_json::array();
    for (const auto &edge : layer.two_site_sources) {
      edge_sources.push_back(
          {{"sites", ordered_json::array({edge.sites.first,
                                           edge.sites.second})},
           {"source_gate_id", edge.source_gate_id},
           {"source_name", edge.source_name},
           {"synthetic_identity", edge.synthetic_identity}});
    }
    layers.push_back(
        {{"transport_layer_index", layer.transport_layer_index},
         {"logical_entangling_layer_id",
          layer.logical_entangling_layer_id.has_value()
              ? ordered_json(*layer.logical_entangling_layer_id)
              : ordered_json(nullptr)},
         {"synthetic_terminal", layer.synthetic_terminal},
         {"one_site_sources", std::move(site_sources)},
         {"two_site_sources", std::move(edge_sources)}});
  }
  return {{"schema", kCircuitIrV2LoweringReceiptSchema},
          {"source_resolved_fingerprint",
           lineage.source_resolved_fingerprint},
          {"transport_circuit_fingerprint",
           lineage.transport_circuit_fingerprint},
          {"physical_accumulation_order", "U_acc=U_new*U_acc"},
          {"input_major_storage_composition",
           "stored_acc=stored_acc*stored_new"},
          {"layers", std::move(layers)}};
}

}  // namespace sam
