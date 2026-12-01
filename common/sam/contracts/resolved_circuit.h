#ifndef SAM_CONTRACTS_RESOLVED_CIRCUIT_H_
#define SAM_CONTRACTS_RESOLVED_CIRCUIT_H_

#include "gate_matrix.h"
#include "topology.h"

#include "json.hpp"

#include <cstddef>
#include <string>
#include <variant>
#include <vector>

namespace sam {

inline constexpr char kResolvedCircuitSchema[] =
    "sam.resolved_circuit.v1";
inline constexpr char kResolvedCircuitFingerprintAlgorithm[] =
    "fnv1a64-canonical-resolved-circuit-v1";

struct ResolvedOneSiteGate {
  std::string gate_id;
  std::size_t site;
  std::string name;
  nlohmann::ordered_json parameters;
  Matrix2 matrix;
  nlohmann::ordered_json resolution_receipt;
};

struct ResolvedTwoSiteGate {
  std::string gate_id;
  OrderedEdge sites;
  std::string name;
  nlohmann::ordered_json parameters;
  Matrix4 matrix;
  nlohmann::ordered_json resolution_receipt;
};

struct ResolvedOneSiteLayer {
  std::string layer_id;
  std::vector<ResolvedOneSiteGate> gates;
};

struct ResolvedEntanglingLayer {
  std::string layer_id;
  Pattern pattern;
  std::vector<ResolvedTwoSiteGate> gates;
};

using ResolvedLayer =
    std::variant<ResolvedOneSiteLayer, ResolvedEntanglingLayer>;

/// Chronological logical circuit before execution-oriented gate fusion.
struct ResolvedCircuit {
  std::string schema;
  std::string initial_bitstring;
  Topology topology;
  std::vector<ResolvedLayer> layers;
  nlohmann::ordered_json provenance;
  std::string fingerprint_algorithm;
  std::string fingerprint;
};

/// Emits stable fields, sorted covers, matrix order, and basis conventions.
nlohmann::ordered_json ToCanonicalJson(const ResolvedCircuit &circuit,
                                       bool include_fingerprint);

/// Computes the logical-circuit fingerprint from canonical bytes.
std::string ComputeResolvedCircuitFingerprint(
    const ResolvedCircuit &circuit);

/// Validates an in-memory public resolved circuit and its fingerprint.
ResolvedCircuit ValidateResolvedCircuitObject(
    const ResolvedCircuit &circuit);

}  // namespace sam

#endif  // SAM_CONTRACTS_RESOLVED_CIRCUIT_H_
