#include "contracts/resolved_circuit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sam {
namespace {

using nlohmann::ordered_json;

inline constexpr std::size_t kMaxResolvedGateRecords = 1000000;

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("invalid ResolvedCircuit: " + message);
}

double CanonicalDouble(double value, const std::string &context) {
  if (!std::isfinite(value)) Invalid(context + " must be finite");
  return value == 0.0 ? 0.0 : value;
}

ordered_json CanonicalJsonValue(const ordered_json &value,
                                const std::string &context) {
  if (value.is_object()) {
    std::vector<std::string> keys;
    keys.reserve(value.size());
    for (auto item = value.begin(); item != value.end(); ++item) {
      keys.push_back(item.key());
    }
    std::sort(keys.begin(), keys.end());
    ordered_json result = ordered_json::object();
    for (const std::string &key : keys) {
      result[key] =
          CanonicalJsonValue(value.at(key), context + "." + key);
    }
    return result;
  }
  if (value.is_array()) {
    ordered_json result = ordered_json::array();
    for (std::size_t index = 0; index < value.size(); ++index) {
      result.push_back(CanonicalJsonValue(
          value.at(index), context + "[" + std::to_string(index) + "]"));
    }
    return result;
  }
  if (value.is_number_float()) {
    return CanonicalDouble(value.get<double>(), context);
  }
  if (value.is_null() || value.is_boolean() || value.is_string() ||
      value.is_number_integer() || value.is_number_unsigned()) {
    return value;
  }
  Invalid(context + " contains an unsupported JSON value");
}

ordered_json ComplexJson(const Complex &value,
                         const std::string &context) {
  return ordered_json::array(
      {CanonicalDouble(value.real(), context + ".real"),
       CanonicalDouble(value.imag(), context + ".imag")});
}

template <std::size_t Size>
ordered_json MatrixJson(const std::array<Complex, Size> &matrix,
                        const std::string &context) {
  ordered_json result = ordered_json::array();
  for (std::size_t index = 0; index < matrix.size(); ++index) {
    result.push_back(
        ComplexJson(matrix[index], context + "[" + std::to_string(index) + "]"));
  }
  return result;
}

ordered_json EdgeJson(const OrderedEdge &edge) {
  return ordered_json::array({edge.first, edge.second});
}

char PatternLetter(Pattern pattern) {
  switch (pattern) {
    case Pattern::A:
      return 'A';
    case Pattern::B:
      return 'B';
    case Pattern::C:
      return 'C';
    case Pattern::D:
      return 'D';
  }
  Invalid("pattern is outside A-D");
}

std::size_t PatternIndex(Pattern pattern) {
  return static_cast<std::size_t>(PatternLetter(pattern) - 'A');
}

ordered_json TopologyJson(const Topology &topology) {
  std::vector<SiteCoordinate> coordinates = topology.coordinates;
  std::sort(coordinates.begin(), coordinates.end(),
            [](const SiteCoordinate &left, const SiteCoordinate &right) {
              return left.site < right.site;
            });
  const auto edge_order = [](const OrderedEdge &left,
                             const OrderedEdge &right) {
    return std::tie(left.first, left.second) <
           std::tie(right.first, right.second);
  };

  ordered_json coordinate_json = ordered_json::array();
  for (const SiteCoordinate &coordinate : coordinates) {
    coordinate_json.push_back({{"site", coordinate.site},
                               {"column", coordinate.column},
                               {"row", coordinate.row}});
  }

  std::vector<OrderedEdge> physical_edges = topology.physical_edges;
  std::sort(physical_edges.begin(), physical_edges.end(), edge_order);
  ordered_json physical_json = ordered_json::array();
  for (const OrderedEdge &edge : physical_edges) {
    physical_json.push_back(EdgeJson(edge));
  }

  ordered_json matchings = ordered_json::object();
  for (std::size_t pattern = 0; pattern < topology.matchings.size();
       ++pattern) {
    std::vector<OrderedEdge> edges = topology.matchings[pattern];
    std::sort(edges.begin(), edges.end(), edge_order);
    ordered_json edge_json = ordered_json::array();
    for (const OrderedEdge &edge : edges) edge_json.push_back(EdgeJson(edge));
    matchings[std::string(1, static_cast<char>('A' + pattern))] =
        std::move(edge_json);
  }

  return {{"num_sites", topology.num_sites},
          {"coordinates", std::move(coordinate_json)},
          {"physical_edges", std::move(physical_json)},
          {"matchings", std::move(matchings)}};
}

ordered_json OneSiteGateJson(const ResolvedOneSiteGate &gate) {
  return {{"gate_id", gate.gate_id},
          {"arity", 1},
          {"site", gate.site},
          {"name", gate.name},
          {"parameters",
           CanonicalJsonValue(gate.parameters, gate.gate_id + ".parameters")},
          {"matrix", MatrixJson(gate.matrix, gate.gate_id + ".matrix")},
          {"resolution_receipt",
           CanonicalJsonValue(gate.resolution_receipt,
                              gate.gate_id + ".resolution_receipt")}};
}

ordered_json TwoSiteGateJson(const ResolvedTwoSiteGate &gate) {
  return {{"gate_id", gate.gate_id},
          {"arity", 2},
          {"sites", EdgeJson(gate.sites)},
          {"name", gate.name},
          {"parameters",
           CanonicalJsonValue(gate.parameters, gate.gate_id + ".parameters")},
          {"matrix", MatrixJson(gate.matrix, gate.gate_id + ".matrix")},
          {"resolution_receipt",
           CanonicalJsonValue(gate.resolution_receipt,
                              gate.gate_id + ".resolution_receipt")}};
}

ordered_json LayerJson(const ResolvedLayer &layer) {
  if (const auto *singles = std::get_if<ResolvedOneSiteLayer>(&layer)) {
    std::vector<ResolvedOneSiteGate> gates = singles->gates;
    std::sort(gates.begin(), gates.end(),
              [](const ResolvedOneSiteGate &left,
                 const ResolvedOneSiteGate &right) {
                return left.site < right.site;
              });
    ordered_json gate_json = ordered_json::array();
    for (const ResolvedOneSiteGate &gate : gates) {
      gate_json.push_back(OneSiteGateJson(gate));
    }
    return {{"kind", "one_site"},
            {"layer_id", singles->layer_id},
            {"gates", std::move(gate_json)}};
  }

  const auto &entangling = std::get<ResolvedEntanglingLayer>(layer);
  std::vector<ResolvedTwoSiteGate> gates = entangling.gates;
  std::sort(gates.begin(), gates.end(),
            [](const ResolvedTwoSiteGate &left,
               const ResolvedTwoSiteGate &right) {
              return std::tie(left.sites.first, left.sites.second) <
                     std::tie(right.sites.first, right.sites.second);
            });
  ordered_json gate_json = ordered_json::array();
  for (const ResolvedTwoSiteGate &gate : gates) {
    gate_json.push_back(TwoSiteGateJson(gate));
  }
  return {{"kind", "entangling"},
          {"layer_id", entangling.layer_id},
          {"pattern", std::string(1, PatternLetter(entangling.pattern))},
          {"gates", std::move(gate_json)}};
}

void ValidateNonemptyId(const std::string &value,
                        const std::string &context) {
  if (value.empty()) Invalid(context + " must be nonempty");
}

void ValidateGateJson(const ordered_json &parameters,
                      const ordered_json &receipt,
                      const std::string &context) {
  if (!parameters.is_object()) Invalid(context + ".parameters must be an object");
  if (!receipt.is_object()) {
    Invalid(context + ".resolution_receipt must be an object");
  }
  (void)CanonicalJsonValue(parameters, context + ".parameters");
  (void)CanonicalJsonValue(receipt, context + ".resolution_receipt");
}

void RequireParameterKeys(const ordered_json &parameters,
                          const std::set<std::string> &expected,
                          const std::string &context) {
  if (parameters.size() != expected.size()) {
    Invalid(context + " has missing or extraneous parameters");
  }
  for (auto item = parameters.begin(); item != parameters.end(); ++item) {
    if (expected.count(item.key()) == 0) {
      Invalid(context + " has an unknown parameter " + item.key());
    }
  }
}

double ParameterDouble(const ordered_json &parameters, const char *name,
                       const std::string &context) {
  if (!parameters.contains(name) || !parameters.at(name).is_number()) {
    Invalid(context + "." + name + " must be numeric");
  }
  return CanonicalDouble(parameters.at(name).get<double>(),
                         context + "." + name);
}

double MaxAbsDifference2(const Matrix2 &left, const Matrix2 &right) {
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    result = std::max(result, std::abs(left[index] - right[index]));
  }
  return result;
}

void RequireMatrix(const Matrix2 &actual, const Matrix2 &expected,
                   const std::string &context) {
  if (MaxAbsDifference2(actual, expected) > 1e-13) {
    Invalid(context + " parameters/name disagree with its matrix");
  }
}

void RequireMatrix(const Matrix4 &actual, const Matrix4 &expected,
                   const std::string &context) {
  if (MaxAbsDifference(actual, expected) > 1e-13) {
    Invalid(context + " parameters/name disagree with its matrix");
  }
}

void ValidateOneSiteSemantics(const ResolvedOneSiteGate &gate) {
  const std::array<std::pair<const char *, Matrix2>, 10> fixed{{
      {"I2", MakeIdentity2()}, {"X", MakeX()},       {"Y", MakeY()},
      {"Z", MakeZ()},           {"H", MakeH()},       {"S", MakeS()},
      {"T", MakeT()},           {"sqrtX", MakeSqrtX()},
      {"sqrtY", MakeSqrtY()},   {"sqrtW", MakeSqrtW()}}};
  const auto found = std::find_if(
      fixed.begin(), fixed.end(), [&gate](const auto &entry) {
        return gate.name == entry.first;
      });
  if (found != fixed.end()) {
    RequireParameterKeys(gate.parameters, {}, gate.gate_id);
    RequireMatrix(gate.matrix, found->second, gate.gate_id);
    return;
  }
  if (gate.name == "Rx" || gate.name == "Ry" || gate.name == "Rz") {
    RequireParameterKeys(gate.parameters, {"theta"}, gate.gate_id);
    const double theta =
        ParameterDouble(gate.parameters, "theta", gate.gate_id);
    std::array<double, 3> axis{};
    if (gate.name == "Rx") axis = {1.0, 0.0, 0.0};
    if (gate.name == "Ry") axis = {0.0, 1.0, 0.0};
    if (gate.name == "Rz") axis = {0.0, 0.0, 1.0};
    RequireMatrix(gate.matrix, MakeRotation(axis, theta), gate.gate_id);
    return;
  }
  if (gate.name == "Rn") {
    RequireParameterKeys(gate.parameters, {"axis", "theta"}, gate.gate_id);
    const ordered_json &axis_json = gate.parameters.at("axis");
    if (!axis_json.is_array() || axis_json.size() != 3) {
      Invalid(gate.gate_id + ".axis must have three components");
    }
    std::array<double, 3> axis{};
    for (std::size_t index = 0; index < axis.size(); ++index) {
      if (!axis_json.at(index).is_number()) {
        Invalid(gate.gate_id + ".axis components must be numeric");
      }
      axis[index] = CanonicalDouble(axis_json.at(index).get<double>(),
                                    gate.gate_id + ".axis");
    }
    const double axis_norm =
        std::hypot(std::hypot(axis[0], axis[1]), axis[2]);
    if (!std::isfinite(axis_norm) || std::abs(axis_norm - 1.0) > 1e-13) {
      Invalid(gate.gate_id + ".axis must be normalized");
    }
    const double theta =
        ParameterDouble(gate.parameters, "theta", gate.gate_id);
    RequireMatrix(gate.matrix, MakeRotation(axis, theta), gate.gate_id);
    return;
  }
  if (gate.name == "explicit_2x2") {
    RequireParameterKeys(gate.parameters, {}, gate.gate_id);
    return;
  }
  Invalid(gate.gate_id + " has an unsupported one-site gate name");
}

void ValidateTwoSiteSemantics(const ResolvedTwoSiteGate &gate) {
  const std::array<std::pair<const char *, Matrix4>, 5> fixed{{
      {"I4", MakeIdentity4()}, {"CZ", MakeCZ()},       {"CNOT", MakeCNOT()},
      {"SWAP", MakeSWAP()},   {"iSWAP", MakeISwap()}}};
  const auto found = std::find_if(
      fixed.begin(), fixed.end(), [&gate](const auto &entry) {
        return gate.name == entry.first;
      });
  if (found != fixed.end()) {
    RequireParameterKeys(gate.parameters, {}, gate.gate_id);
    RequireMatrix(gate.matrix, found->second, gate.gate_id);
    return;
  }
  if (gate.name == "fSim") {
    RequireParameterKeys(gate.parameters, {"phi", "theta"}, gate.gate_id);
    const double theta =
        ParameterDouble(gate.parameters, "theta", gate.gate_id);
    const double phi =
        ParameterDouble(gate.parameters, "phi", gate.gate_id);
    RequireMatrix(gate.matrix, MakeFSim(theta, phi), gate.gate_id);
    return;
  }
  if (gate.name == "explicit_4x4") {
    RequireParameterKeys(gate.parameters, {}, gate.gate_id);
    return;
  }
  Invalid(gate.gate_id + " has an unsupported two-site gate name");
}

void ValidateOneSiteGate(const ResolvedOneSiteGate &gate,
                         std::size_t num_sites) {
  ValidateNonemptyId(gate.gate_id, "one-site gate_id");
  if (gate.site >= num_sites) Invalid("one-site gate is out of range");
  if (gate.name.empty() || gate.name == "I" || gate.name == "I4") {
    Invalid("one-site gate has an invalid name");
  }
  ValidateGateJson(gate.parameters, gate.resolution_receipt, gate.gate_id);
  try {
    ValidateFinite(gate.matrix, gate.gate_id);
    ValidateUnitary(gate.matrix, 1e-12);
  } catch (const std::invalid_argument &error) {
    Invalid(error.what());
  }
  ValidateOneSiteSemantics(gate);
}

void ValidateTwoSiteGate(const ResolvedTwoSiteGate &gate,
                         std::size_t num_sites) {
  ValidateNonemptyId(gate.gate_id, "two-site gate_id");
  if (gate.sites.first >= num_sites || gate.sites.second >= num_sites ||
      gate.sites.first == gate.sites.second) {
    Invalid("two-site gate has invalid endpoints");
  }
  if (gate.name.empty() || gate.name == "I" || gate.name == "I2") {
    Invalid("two-site gate has an invalid name");
  }
  ValidateGateJson(gate.parameters, gate.resolution_receipt, gate.gate_id);
  try {
    ValidateFinite(gate.matrix, gate.gate_id);
    ValidateUnitary(gate.matrix, 1e-12);
  } catch (const std::invalid_argument &error) {
    Invalid(error.what());
  }
  ValidateTwoSiteSemantics(gate);
}

bool IsLowerHexFingerprint(const std::string &value) {
  return value.size() == 16U &&
         std::all_of(value.begin(), value.end(), [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

}  // namespace

ordered_json ToCanonicalJson(const ResolvedCircuit &circuit,
                             bool include_fingerprint) {
  ordered_json layers = ordered_json::array();
  for (const ResolvedLayer &layer : circuit.layers) {
    layers.push_back(LayerJson(layer));
  }
  const ordered_json ordering{
      {"site_order", "ascending_site_id"},
      {"initial_bitstring", "character_index_equals_site_id"},
      {"two_site_basis", ordered_json::array({"00", "01", "10", "11"})},
      {"matrix_storage", "input_major_flat_complex_pairs"}};
  ordered_json result{
      {"schema", circuit.schema},
      {"num_sites", circuit.topology.num_sites},
      {"initial_bitstring", circuit.initial_bitstring},
      {"ordering", ordering},
      {"topology", TopologyJson(circuit.topology)},
      {"layers", std::move(layers)},
      {"provenance", CanonicalJsonValue(circuit.provenance, "provenance")},
      {"fingerprint_algorithm", circuit.fingerprint_algorithm}};
  if (include_fingerprint) result["fingerprint"] = circuit.fingerprint;
  return result;
}

std::string ComputeResolvedCircuitFingerprint(
    const ResolvedCircuit &circuit) {
  constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t hash = kFnvOffset;
  const std::string bytes = ToCanonicalJson(circuit, false).dump();
  for (const unsigned char byte : bytes) hash = (hash ^ byte) * kFnvPrime;
  std::ostringstream output;
  output << std::hex << std::nouppercase << std::setfill('0')
         << std::setw(16) << hash;
  return output.str();
}

ResolvedCircuit ValidateResolvedCircuitObject(
    const ResolvedCircuit &circuit) {
  if (circuit.schema != kResolvedCircuitSchema) Invalid("unsupported schema");
  try {
    ValidateTopology(circuit.topology);
  } catch (const std::invalid_argument &error) {
    Invalid(error.what());
  }
  if (circuit.initial_bitstring.size() != circuit.topology.num_sites ||
      circuit.initial_bitstring.find_first_not_of("01") != std::string::npos) {
    Invalid("initial_bitstring must contain one bit per site");
  }
  if (circuit.layers.empty()) Invalid("layers must be nonempty");
  if (!circuit.provenance.is_object()) Invalid("provenance must be an object");
  (void)CanonicalJsonValue(circuit.provenance, "provenance");

  std::set<std::string> layer_ids;
  std::set<std::string> gate_ids;
  std::size_t gate_count = 0;
  for (const ResolvedLayer &layer : circuit.layers) {
    if (const auto *singles = std::get_if<ResolvedOneSiteLayer>(&layer)) {
      ValidateNonemptyId(singles->layer_id, "one-site layer_id");
      if (!layer_ids.insert(singles->layer_id).second) {
        Invalid("layer_id values must be unique");
      }
      if (singles->gates.size() != circuit.topology.num_sites) {
        Invalid("one-site layer must exactly cover active sites");
      }
      std::vector<bool> covered(circuit.topology.num_sites, false);
      for (const ResolvedOneSiteGate &gate : singles->gates) {
        ValidateOneSiteGate(gate, circuit.topology.num_sites);
        if (covered[gate.site]) Invalid("one-site layer contains a duplicate site");
        covered[gate.site] = true;
        if (!gate_ids.insert(gate.gate_id).second) {
          Invalid("gate_id values must be globally unique");
        }
      }
      if (singles->gates.size() > kMaxResolvedGateRecords - gate_count) {
        Invalid("resolved circuit exceeds the gate-record limit");
      }
      gate_count += singles->gates.size();
    } else {
      const auto &entangling = std::get<ResolvedEntanglingLayer>(layer);
      ValidateNonemptyId(entangling.layer_id, "entangling layer_id");
      if (!layer_ids.insert(entangling.layer_id).second) {
        Invalid("layer_id values must be unique");
      }
      const auto &expected =
          circuit.topology.matchings[PatternIndex(entangling.pattern)];
      if (entangling.gates.size() != expected.size()) {
        Invalid("entangling layer must exactly cover its ordered matching");
      }
      std::set<std::pair<std::size_t, std::size_t>> expected_edges;
      for (const OrderedEdge &edge : expected) {
        expected_edges.insert({edge.first, edge.second});
      }
      std::set<std::pair<std::size_t, std::size_t>> actual_edges;
      for (const ResolvedTwoSiteGate &gate : entangling.gates) {
        ValidateTwoSiteGate(gate, circuit.topology.num_sites);
        if (!actual_edges.insert({gate.sites.first, gate.sites.second}).second) {
          Invalid("entangling layer contains a duplicate ordered edge");
        }
        if (!gate_ids.insert(gate.gate_id).second) {
          Invalid("gate_id values must be globally unique");
        }
      }
      if (actual_edges != expected_edges) {
        Invalid("entangling layer contains an off-matching or reversed edge");
      }
      if (entangling.gates.size() >
          kMaxResolvedGateRecords - gate_count) {
        Invalid("resolved circuit exceeds the gate-record limit");
      }
      gate_count += entangling.gates.size();
    }
  }

  if (circuit.fingerprint_algorithm !=
      kResolvedCircuitFingerprintAlgorithm) {
    Invalid("unsupported fingerprint algorithm");
  }
  if (!IsLowerHexFingerprint(circuit.fingerprint)) {
    Invalid("fingerprint must be 16 lowercase hexadecimal digits");
  }
  if (ComputeResolvedCircuitFingerprint(circuit) != circuit.fingerprint) {
    Invalid("fingerprint does not match canonical logical content");
  }
  return circuit;
}

}  // namespace sam
