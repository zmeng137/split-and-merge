#ifndef SAM_CONTRACTS_CIRCUIT_LOWERING_LINEAGE_H_
#define SAM_CONTRACTS_CIRCUIT_LOWERING_LINEAGE_H_

#include "circuit_ir.h"

#include "json.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace sam {

inline constexpr char kCircuitIrV2LoweringReceiptSchema[] =
    "sam.circuit_ir_v2_lowering_receipt.v1";

struct OneSiteLoweringLineage {
  std::size_t site;
  std::vector<std::string> source_gate_ids;
};

struct TwoSiteLoweringLineage {
  OrderedEdge sites;
  std::string source_gate_id;
  std::string source_name;
  bool synthetic_identity;
};

struct TransportLayerLoweringLineage {
  std::size_t transport_layer_index;
  std::optional<std::string> logical_entangling_layer_id;
  bool synthetic_terminal;
  std::vector<OneSiteLoweringLineage> one_site_sources;
  std::vector<TwoSiteLoweringLineage> two_site_sources;
};

/// Typed source-to-transport mapping consumed by the real Stage 5 compiler.
struct CircuitLoweringLineage {
  std::string source_resolved_fingerprint;
  std::string transport_circuit_fingerprint;
  std::vector<TransportLayerLoweringLineage> layers;
};

/// Validates that lineage is an exact cover of the authenticated v2 transport.
CircuitLoweringLineage ValidateCircuitLoweringLineage(
    const CircuitLoweringLineage &lineage,
    const CircuitIR &authenticated_transport);

/// Emits the canonical public lowering receipt without re-inferring lineage.
nlohmann::ordered_json CircuitLoweringLineageToJson(
    const CircuitLoweringLineage &lineage);

}  // namespace sam

#endif  // SAM_CONTRACTS_CIRCUIT_LOWERING_LINEAGE_H_
