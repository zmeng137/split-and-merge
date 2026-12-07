#include "circuit_ir.h"

#include "core/deterministic_rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sam {
namespace {

using nlohmann::json;
using nlohmann::ordered_json;

[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("invalid CircuitIR: " + message);
}

void CheckKeys(const json &value, const std::set<std::string> &allowed,
               const std::string &context) {
  if (!value.is_object()) {
    Invalid(context + " must be an object");
  }
  for (auto item = value.begin(); item != value.end(); ++item) {
    if (allowed.count(item.key()) == 0) {
      Invalid(context + " contains unknown field " + item.key());
    }
  }
  for (const std::string &key : allowed) {
    if (!value.contains(key)) {
      Invalid(context + " is missing field " + key);
    }
  }
}

std::size_t ParseSize(const json &value, const std::string &context) {
  if (!value.is_number_unsigned()) {
    Invalid(context + " must be an unsigned integer");
  }
  try {
    return value.get<std::size_t>();
  } catch (const json::exception &) {
    Invalid(context + " is outside size_t range");
  }
}

std::uint64_t ParseUint64(const json &value, const std::string &context) {
  if (!value.is_number_unsigned()) {
    Invalid(context + " must be an unsigned integer");
  }
  try {
    return value.get<std::uint64_t>();
  } catch (const json::exception &) {
    Invalid(context + " is outside uint64 range");
  }
}

std::string ParseString(const json &value, const std::string &context) {
  if (!value.is_string()) {
    Invalid(context + " must be a string");
  }
  return value.get<std::string>();
}

double ParseDouble(const json &value, const std::string &context) {
  if (!value.is_number()) {
    Invalid(context + " must be numeric");
  }
  const double result = value.get<double>();
  if (!std::isfinite(result)) {
    Invalid(context + " must be finite");
  }
  return result == 0.0 ? 0.0 : result;
}

double NormalizeZero(double value) {
  if (!std::isfinite(value)) {
    Invalid("matrix contains a non-finite component");
  }
  return value == 0.0 ? 0.0 : value;
}

ordered_json ComplexJson(const Complex &value) {
  return ordered_json::array(
      {NormalizeZero(value.real()), NormalizeZero(value.imag())});
}

template <std::size_t Size>
ordered_json MatrixJson(const std::array<Complex, Size> &matrix) {
  ordered_json result = ordered_json::array();
  for (const Complex &value : matrix) {
    result.push_back(ComplexJson(value));
  }
  return result;
}

Complex ParseComplex(const json &value, const std::string &context) {
  if (!value.is_array() || value.size() != 2) {
    Invalid(context + " must be [real,imag]");
  }
  return {ParseDouble(value.at(0), context + ".real"),
          ParseDouble(value.at(1), context + ".imag")};
}

template <std::size_t Size>
std::array<Complex, Size> ParseMatrix(const json &value,
                                      const std::string &context) {
  if (!value.is_array() || value.size() != Size) {
    Invalid(context + " has the wrong flat matrix shape");
  }
  std::array<Complex, Size> result{};
  for (std::size_t index = 0; index < Size; ++index) {
    result[index] = ParseComplex(value.at(index),
                                 context + "[" + std::to_string(index) + "]");
  }
  return result;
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
  Invalid("pattern value is outside A-D");
}

Pattern ParsePattern(const json &value, const std::string &context) {
  const std::string text = ParseString(value, context);
  if (text.size() != 1 || text[0] < 'A' || text[0] > 'D') {
    Invalid(context + " must be one of A, B, C, or D");
  }
  return static_cast<Pattern>(text[0] - 'A');
}

ordered_json EdgeJson(const OrderedEdge &edge) {
  return ordered_json::array({edge.first, edge.second});
}

OrderedEdge ParseEdge(const json &value, const std::string &context) {
  if (!value.is_array() || value.size() != 2) {
    Invalid(context + " must contain two ordered endpoints");
  }
  return {ParseSize(value.at(0), context + "[0]"),
          ParseSize(value.at(1), context + "[1]")};
}

ordered_json TopologyJson(const Topology &topology) {
  std::vector<SiteCoordinate> sorted_coordinates = topology.coordinates;
  std::sort(sorted_coordinates.begin(), sorted_coordinates.end(),
            [](const SiteCoordinate &left, const SiteCoordinate &right) {
              return left.site < right.site;
            });
  const auto edge_order = [](const OrderedEdge &left,
                             const OrderedEdge &right) {
    return std::tie(left.first, left.second) <
           std::tie(right.first, right.second);
  };

  ordered_json coordinates = ordered_json::array();
  for (const SiteCoordinate &coordinate : sorted_coordinates) {
    coordinates.push_back({{"site", coordinate.site},
                           {"column", coordinate.column},
                           {"row", coordinate.row}});
  }
  std::vector<OrderedEdge> sorted_physical_edges = topology.physical_edges;
  std::sort(sorted_physical_edges.begin(), sorted_physical_edges.end(),
            edge_order);
  ordered_json physical_edges = ordered_json::array();
  for (const OrderedEdge &edge : sorted_physical_edges) {
    physical_edges.push_back(EdgeJson(edge));
  }
  ordered_json matchings;
  for (std::size_t pattern = 0; pattern < 4; ++pattern) {
    std::vector<OrderedEdge> sorted_matching = topology.matchings[pattern];
    std::sort(sorted_matching.begin(), sorted_matching.end(), edge_order);
    ordered_json edges = ordered_json::array();
    for (const OrderedEdge &edge : sorted_matching) {
      edges.push_back(EdgeJson(edge));
    }
    matchings[std::string(1, static_cast<char>('A' + pattern))] =
        std::move(edges);
  }
  return {{"num_sites", topology.num_sites},
          {"coordinates", std::move(coordinates)},
          {"physical_edges", std::move(physical_edges)},
          {"matchings", std::move(matchings)}};
}

Topology ParseTopology(const json &value) {
  CheckKeys(value, {"num_sites", "coordinates", "physical_edges", "matchings"},
            "topology");
  Topology topology;
  topology.num_sites = ParseSize(value.at("num_sites"), "topology.num_sites");
  const json &coordinates = value.at("coordinates");
  if (!coordinates.is_array()) {
    Invalid("topology.coordinates must be an array");
  }
  for (std::size_t index = 0; index < coordinates.size(); ++index) {
    const json &coordinate = coordinates.at(index);
    CheckKeys(coordinate, {"site", "column", "row"},
              "topology.coordinate");
    topology.coordinates.push_back(
        {ParseSize(coordinate.at("site"), "coordinate.site"),
         ParseSize(coordinate.at("column"), "coordinate.column"),
         ParseSize(coordinate.at("row"), "coordinate.row")});
  }
  const json &physical_edges = value.at("physical_edges");
  if (!physical_edges.is_array()) {
    Invalid("topology.physical_edges must be an array");
  }
  for (std::size_t index = 0; index < physical_edges.size(); ++index) {
    topology.physical_edges.push_back(
        ParseEdge(physical_edges.at(index), "topology.physical_edge"));
  }
  const json &matchings = value.at("matchings");
  CheckKeys(matchings, {"A", "B", "C", "D"}, "topology.matchings");
  for (std::size_t pattern = 0; pattern < 4; ++pattern) {
    const std::string name(1, static_cast<char>('A' + pattern));
    const json &edges = matchings.at(name);
    if (!edges.is_array()) {
      Invalid("topology matching must be an array");
    }
    for (std::size_t index = 0; index < edges.size(); ++index) {
      topology.matchings[pattern].push_back(
          ParseEdge(edges.at(index), "topology.matching edge"));
    }
  }
  try {
    ValidateTopology(topology);
  } catch (const std::invalid_argument &error) {
    Invalid(error.what());
  }
  return topology;
}

ordered_json OneSiteGateJson(const OneSiteGate &gate) {
  return {{"site", gate.site},
          {"name", gate.name},
          {"matrix", MatrixJson(gate.matrix)}};
}

ordered_json TwoSiteGateJson(const TwoSiteGate &gate) {
  ordered_json source{{"kind", gate.source_kind},
                      {"theta", gate.source_theta.has_value()
                                    ? ordered_json(*gate.source_theta)
                                    : ordered_json(nullptr)},
                      {"phi", gate.source_phi.has_value()
                                  ? ordered_json(*gate.source_phi)
                                  : ordered_json(nullptr)},
                      {"matrix", MatrixJson(gate.source_matrix)}};
  return {{"sites", EdgeJson(gate.sites)},
          {"source_gate", std::move(source)},
          {"fused_matrix", MatrixJson(gate.fused_matrix)}};
}

OneSiteGate ParseOneSiteGate(const json &value, const std::string &context) {
  CheckKeys(value, {"site", "name", "matrix"}, context);
  OneSiteGate gate{ParseSize(value.at("site"), context + ".site"),
                   ParseString(value.at("name"), context + ".name"),
                   ParseMatrix<4>(value.at("matrix"), context + ".matrix")};
  const std::array<std::pair<const char *, Matrix2>, 10> builtins{{
      {"I2", MakeIdentity2()}, {"X", MakeX()},       {"Y", MakeY()},
      {"Z", MakeZ()},           {"H", MakeH()},       {"S", MakeS()},
      {"T", MakeT()},           {"sqrtX", MakeSqrtX()},
      {"sqrtY", MakeSqrtY()},   {"sqrtW", MakeSqrtW()}}};
  const auto expected = std::find_if(
      builtins.begin(), builtins.end(), [&gate](const auto &entry) {
        return gate.name == entry.first;
      });
  if (expected != builtins.end()) {
    if (gate.matrix != expected->second) {
      Invalid(context + " disagrees with its exact fixed one-site gate");
    }
    return gate;
  }
  const std::array<const char *, 6> matrix_authoritative{{
      "Rx", "Ry", "Rz", "Rn", "explicit_2x2",
      "stage6_accumulated_2x2"}};
  if (std::find(matrix_authoritative.begin(), matrix_authoritative.end(),
                gate.name) == matrix_authoritative.end()) {
    Invalid(context + " has an unsupported one-site gate name");
  }
  try {
    ValidateUnitary(gate.matrix, 1e-12);
  } catch (const std::invalid_argument &error) {
    Invalid(context + ": " + error.what());
  }
  return gate;
}

TwoSiteGate ParseTwoSiteGate(const json &value, const std::string &context) {
  CheckKeys(value, {"sites", "source_gate", "fused_matrix"}, context);
  const json &source = value.at("source_gate");
  CheckKeys(source, {"kind", "theta", "phi", "matrix"},
            context + ".source_gate");
  TwoSiteGate gate;
  gate.sites = ParseEdge(value.at("sites"), context + ".sites");
  gate.source_kind =
      ParseString(source.at("kind"), context + ".source_gate.kind");
  if (!source.at("theta").is_null()) {
    gate.source_theta =
        ParseDouble(source.at("theta"), context + ".source_gate.theta");
  }
  if (!source.at("phi").is_null()) {
    gate.source_phi =
        ParseDouble(source.at("phi"), context + ".source_gate.phi");
  }
  gate.source_matrix = ParseMatrix<16>(
      source.at("matrix"), context + ".source_gate.matrix");
  gate.fused_matrix = ParseMatrix<16>(
      value.at("fused_matrix"), context + ".fused_matrix");

  if (gate.source_kind == "fsim") {
    if (!gate.source_theta.has_value() || !gate.source_phi.has_value()) {
      Invalid(context + " fSim source requires theta and phi");
    }
    if (MaxAbsDifference(gate.source_matrix,
                         MakeFSim(*gate.source_theta, *gate.source_phi)) >
        1e-13) {
      Invalid(context + " fSim parameters disagree with source matrix");
    }
  } else if (gate.source_kind == "explicit_4x4") {
    if (gate.source_theta.has_value() || gate.source_phi.has_value()) {
      Invalid(context + " explicit source requires null theta and phi");
    }
  } else {
    Invalid(context + " has an unsupported source gate kind");
  }
  try {
    ValidateUnitary(gate.source_matrix, 1e-12);
    ValidateUnitary(gate.fused_matrix, 1e-12);
  } catch (const std::invalid_argument &error) {
    Invalid(context + ": " + error.what());
  }
  return gate;
}

template <typename Gate, typename Parser>
std::vector<Gate> ParseGateArray(const json &value, const std::string &context,
                                 Parser parser) {
  if (!value.is_array()) {
    Invalid(context + " must be an array");
  }
  std::vector<Gate> result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    result.push_back(parser(value.at(index),
                            context + "[" + std::to_string(index) + "]"));
  }
  return result;
}

EntanglingLayer ParseLayer(const json &value, std::size_t expected_index) {
  CheckKeys(value,
            {"layer_index", "pattern", "one_site_gates",
             "fused_two_site_gates", "unfused_one_site_gates"},
            "layer");
  EntanglingLayer layer;
  layer.layer_index = ParseSize(value.at("layer_index"), "layer.layer_index");
  if (layer.layer_index != expected_index) {
    Invalid("layer indices must be consecutive from zero");
  }
  layer.pattern = ParsePattern(value.at("pattern"), "layer.pattern");
  layer.one_site_gates = ParseGateArray<OneSiteGate>(
      value.at("one_site_gates"), "layer.one_site_gates", ParseOneSiteGate);
  layer.fused_two_site_gates = ParseGateArray<TwoSiteGate>(
      value.at("fused_two_site_gates"), "layer.fused_two_site_gates",
      ParseTwoSiteGate);
  layer.unfused_one_site_gates = ParseGateArray<OneSiteGate>(
      value.at("unfused_one_site_gates"), "layer.unfused_one_site_gates",
      ParseOneSiteGate);
  return layer;
}

void ValidateLayerCoverage(const CircuitIR &ir,
                           const EntanglingLayer &layer) {
  if (layer.one_site_gates.size() != ir.num_sites) {
    Invalid("each layer must select exactly one gate for every site");
  }
  std::vector<const OneSiteGate *> selected(ir.num_sites, nullptr);
  for (const OneSiteGate &gate : layer.one_site_gates) {
    if (gate.site >= ir.num_sites || selected[gate.site] != nullptr) {
      Invalid("one-site gate coverage is duplicate or out of range");
    }
    selected[gate.site] = &gate;
  }

  const auto &matching =
      ir.topology.matchings[static_cast<std::size_t>(layer.pattern)];
  std::set<std::pair<std::size_t, std::size_t>> expected_edges;
  for (const OrderedEdge &edge : matching) {
    expected_edges.insert(UndirectedEdgeKey(edge));
  }
  std::set<std::pair<std::size_t, std::size_t>> actual_edges;
  std::vector<bool> consumed(ir.num_sites, false);
  for (const TwoSiteGate &gate : layer.fused_two_site_gates) {
    const auto key = UndirectedEdgeKey(gate.sites);
    if (expected_edges.count(key) == 0 || !actual_edges.insert(key).second) {
      Invalid("fused gates do not exactly cover the active matching");
    }
    if (gate.sites.first >= ir.num_sites || gate.sites.second >= ir.num_sites ||
        consumed[gate.sites.first] || consumed[gate.sites.second]) {
      Invalid("fused gate endpoints are invalid or repeated");
    }
    const Matrix4 expected = FuseSingleSiteThenTwoSite(
        selected[gate.sites.first]->matrix, selected[gate.sites.second]->matrix,
        gate.source_matrix);
    if (MaxAbsDifference(expected, gate.fused_matrix) > 1e-13) {
      Invalid("fused matrix disagrees with selected and source gates");
    }
    consumed[gate.sites.first] = true;
    consumed[gate.sites.second] = true;
  }
  if (actual_edges != expected_edges) {
    Invalid("fused gates do not exactly cover the active matching");
  }

  std::set<std::size_t> unfused;
  for (const OneSiteGate &gate : layer.unfused_one_site_gates) {
    if (gate.site >= ir.num_sites || consumed[gate.site] ||
        !unfused.insert(gate.site).second) {
      Invalid("unfused gate coverage is duplicate, consumed, or out of range");
    }
    if (selected[gate.site]->name != gate.name ||
        selected[gate.site]->matrix != gate.matrix) {
      Invalid("unfused gate differs from its selected one-site gate");
    }
  }
  for (std::size_t site = 0; site < ir.num_sites; ++site) {
    if (consumed[site] == (unfused.count(site) != 0)) {
      Invalid("each selected gate must be fused or unfused exactly once");
    }
  }
}

ordered_json LayerJson(const EntanglingLayer &layer) {
  std::vector<OneSiteGate> selected = layer.one_site_gates;
  std::vector<OneSiteGate> unfused = layer.unfused_one_site_gates;
  std::vector<TwoSiteGate> fused = layer.fused_two_site_gates;
  const auto one_site_order = [](const OneSiteGate &left,
                                 const OneSiteGate &right) {
    return left.site < right.site;
  };
  const auto two_site_order = [](const TwoSiteGate &left,
                                 const TwoSiteGate &right) {
    return std::tie(left.sites.first, left.sites.second) <
           std::tie(right.sites.first, right.sites.second);
  };
  std::sort(selected.begin(), selected.end(), one_site_order);
  std::sort(unfused.begin(), unfused.end(), one_site_order);
  std::sort(fused.begin(), fused.end(), two_site_order);

  ordered_json selected_json = ordered_json::array();
  for (const OneSiteGate &gate : selected) {
    selected_json.push_back(OneSiteGateJson(gate));
  }
  ordered_json fused_json = ordered_json::array();
  for (const TwoSiteGate &gate : fused) {
    fused_json.push_back(TwoSiteGateJson(gate));
  }
  ordered_json unfused_json = ordered_json::array();
  for (const OneSiteGate &gate : unfused) {
    unfused_json.push_back(OneSiteGateJson(gate));
  }
  return {{"layer_index", layer.layer_index},
          {"pattern", std::string(1, PatternLetter(layer.pattern))},
          {"one_site_gates", std::move(selected_json)},
          {"fused_two_site_gates", std::move(fused_json)},
          {"unfused_one_site_gates", std::move(unfused_json)}};
}

void ValidateProvenance(const ordered_json &provenance) {
  const json value = provenance;
  CheckKeys(value,
            {"data_version", "generator_version", "master_seed",
             "circuit_instance"},
            "provenance");
  if (ParseString(value.at("data_version"), "provenance.data_version").empty()) {
    Invalid("provenance.data_version must be nonempty");
  }
  if (ParseString(value.at("generator_version"),
                  "provenance.generator_version") !=
      kCounterRngGeneratorVersion) {
    Invalid("provenance generator version is unsupported");
  }
  (void)ParseUint64(value.at("master_seed"), "provenance.master_seed");
  (void)ParseUint64(value.at("circuit_instance"),
                    "provenance.circuit_instance");
}

bool IsLowerHexFingerprint(const std::string &value) {
  return value.size() == 16 &&
         std::all_of(value.begin(), value.end(), [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

}  // namespace

ordered_json ToCanonicalJson(const CircuitIR &ir, bool include_fingerprint) {
  ordered_json layers = ordered_json::array();
  for (const EntanglingLayer &layer : ir.layers) {
    layers.push_back(LayerJson(layer));
  }
  const ordered_json provenance{
      {"data_version", ir.provenance.at("data_version")},
      {"generator_version", ir.provenance.at("generator_version")},
      {"master_seed", ir.provenance.at("master_seed")},
      {"circuit_instance", ir.provenance.at("circuit_instance")}};
  ordered_json result{{"schema", ir.schema},
                      {"num_sites", ir.num_sites},
                      {"initial_bitstring", ir.initial_bitstring},
                      {"topology", TopologyJson(ir.topology)},
                      {"layers", std::move(layers)},
                      {"provenance", provenance},
                      {"fingerprint_algorithm", ir.fingerprint_algorithm}};
  if (include_fingerprint) {
    result["fingerprint"] = ir.fingerprint;
  }
  return result;
}

std::string ComputePhysicalFingerprint(const CircuitIR &ir) {
  constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t hash = kFnvOffset;
  const std::string bytes = ToCanonicalJson(ir, false).dump();
  for (const unsigned char byte : bytes) {
    hash = (hash ^ byte) * kFnvPrime;
  }
  std::ostringstream output;
  output << std::hex << std::nouppercase << std::setfill('0')
         << std::setw(16) << hash;
  return output.str();
}

CircuitIR ParseAndValidateCircuitIR(const json &input) {
  CheckKeys(input,
            {"schema", "num_sites", "initial_bitstring", "topology", "layers",
             "provenance", "fingerprint_algorithm", "fingerprint"},
            "CircuitIR");
  CircuitIR ir;
  ir.schema = ParseString(input.at("schema"), "schema");
  if (ir.schema == "sam.circuit_ir.v1") {
    Invalid("sam.circuit_ir.v1 is obsolete; regenerate it from the experiment descriptor");
  }
  if (ir.schema != kCircuitIrSchema) {
    Invalid("unsupported schema");
  }
  ir.num_sites = ParseSize(input.at("num_sites"), "num_sites");
  ir.initial_bitstring =
      ParseString(input.at("initial_bitstring"), "initial_bitstring");
  if (ir.initial_bitstring.size() != ir.num_sites ||
      ir.initial_bitstring.find_first_not_of("01") != std::string::npos) {
    Invalid("initial_bitstring must contain one binary digit per site");
  }
  ir.topology = ParseTopology(input.at("topology"));
  if (ir.topology.num_sites != ir.num_sites) {
    Invalid("topology and IR site counts differ");
  }
  const json &layers = input.at("layers");
  if (!layers.is_array() || layers.empty()) {
    Invalid("layers must be a nonempty array");
  }
  ir.layers.reserve(layers.size());
  for (std::size_t index = 0; index < layers.size(); ++index) {
    ir.layers.push_back(ParseLayer(layers.at(index), index));
  }
  if (!input.at("provenance").is_object()) {
    Invalid("provenance must be an object");
  }
  const ordered_json parsed_provenance = input.at("provenance");
  ValidateProvenance(parsed_provenance);
  ir.provenance = ordered_json{
      {"data_version", input.at("provenance").at("data_version")},
      {"generator_version", input.at("provenance").at("generator_version")},
      {"master_seed", input.at("provenance").at("master_seed")},
      {"circuit_instance", input.at("provenance").at("circuit_instance")}};
  ir.fingerprint_algorithm = ParseString(
      input.at("fingerprint_algorithm"), "fingerprint_algorithm");
  if (ir.fingerprint_algorithm != kCircuitFingerprintAlgorithm) {
    Invalid("unsupported fingerprint algorithm");
  }
  ir.fingerprint = ParseString(input.at("fingerprint"), "fingerprint");
  if (!IsLowerHexFingerprint(ir.fingerprint)) {
    Invalid("fingerprint must contain 16 lowercase hexadecimal digits");
  }

  const bool stage6_transport =
      ir.provenance.at("data_version") == "sam.stage6-resolved-adapter-v1";
  std::vector<std::string> previous_gate(ir.num_sites);
  for (const EntanglingLayer &layer : ir.layers) {
    ValidateLayerCoverage(ir, layer);
    for (const OneSiteGate &gate : layer.one_site_gates) {
      if (!stage6_transport && !previous_gate[gate.site].empty() &&
          previous_gate[gate.site] == gate.name) {
        Invalid("one-site gates repeat on adjacent layers");
      }
      previous_gate[gate.site] = gate.name;
    }
  }
  if (ComputePhysicalFingerprint(ir) != ir.fingerprint) {
    Invalid("fingerprint does not match canonical physical content");
  }
  return ir;
}

CircuitIR ValidateCircuitIRObject(const CircuitIR &ir) {
  try {
    ValidateProvenance(ir.provenance);
    nlohmann::ordered_json candidate = ToCanonicalJson(ir, true);
    candidate["provenance"] = ir.provenance;
    return ParseAndValidateCircuitIR(candidate);
  } catch (const nlohmann::json::exception &error) {
    Invalid(error.what());
  }
}

}  // namespace sam
