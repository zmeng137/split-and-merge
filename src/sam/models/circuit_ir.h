#ifndef SAM_CONTRACTS_CIRCUIT_IR_H_
#define SAM_CONTRACTS_CIRCUIT_IR_H_

#include "gate_matrix.h"
#include "topology.h"

#include "json.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace sam {

inline constexpr char kCircuitIrSchema[] = "sam.circuit_ir.v2";
inline constexpr char kCircuitFingerprintAlgorithm[] =
    "fnv1a64-canonical-json-v2";

struct OneSiteGate {
  std::size_t site;
  std::string name;
  Matrix2 matrix;
};

struct TwoSiteGate {
  OrderedEdge sites;
  std::string source_kind;
  std::optional<double> source_theta;
  std::optional<double> source_phi;
  Matrix4 source_matrix;
  Matrix4 fused_matrix;
};

struct EntanglingLayer {
  std::size_t layer_index;
  Pattern pattern;
  std::vector<OneSiteGate> one_site_gates;
  std::vector<TwoSiteGate> fused_two_site_gates;
  std::vector<OneSiteGate> unfused_one_site_gates;
};

/// Materialized physical circuit independent of execution resources.
struct CircuitIR {
  std::string schema;
  std::size_t num_sites;
  std::string initial_bitstring;
  Topology topology;
  std::vector<EntanglingLayer> layers;
  nlohmann::ordered_json provenance;
  std::string fingerprint_algorithm;
  std::string fingerprint;
};

/// Emits fields in the stable circuit contract order.
nlohmann::ordered_json ToCanonicalJson(const CircuitIR &ir,
                                       bool include_fingerprint);

/// Computes the stable physical fingerprint from canonical JSON bytes.
std::string ComputePhysicalFingerprint(const CircuitIR &ir);

/// Strictly parses, validates, and authenticates a canonical physical IR.
CircuitIR ParseAndValidateCircuitIR(const nlohmann::json &input);

/// Strictly validates an in-memory public IR through the canonical v2 parser.
CircuitIR ValidateCircuitIRObject(const CircuitIR &ir);

}  // namespace sam

#endif  // SAM_CONTRACTS_CIRCUIT_IR_H_
