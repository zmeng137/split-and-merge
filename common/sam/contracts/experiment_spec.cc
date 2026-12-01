#include "contracts/experiment_spec.h"

#include "contracts/gate_matrix.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

namespace sam {
namespace {

using json = nlohmann::json;
using EdgeKey = std::pair<std::size_t, std::size_t>;

[[noreturn]] void InputError(const std::string &message) {
  throw ExperimentSpecError(ExperimentSpecErrorCode::kInputError, message);
}

void RequireObject(const json &value, std::string_view context) {
  if (!value.is_object()) {
    InputError(std::string(context) + " must be an object");
  }
}

void RejectUnknown(const json &value, const std::set<std::string> &allowed,
                   std::string_view context) {
  RequireObject(value, context);
  for (const auto &item : value.items()) {
    if (allowed.count(item.key()) == 0) {
      InputError(std::string(context) + " contains unknown key '" +
                 item.key() + "'");
    }
  }
}

const json &RequireField(const json &object, const char *key,
                         std::string_view context) {
  const auto found = object.find(key);
  if (found == object.end()) {
    InputError(std::string(context) + " requires key '" + key + "'");
  }
  return *found;
}

std::string ParseString(const json &value, std::string_view context) {
  if (!value.is_string()) {
    InputError(std::string(context) + " must be a string");
  }
  return value.get<std::string>();
}

std::uint64_t ParseUint64(const json &value, std::string_view context) {
  if (!value.is_number_integer()) {
    InputError(std::string(context) + " must be a nonnegative integer");
  }
  if (value.is_number_unsigned()) {
    return value.get<std::uint64_t>();
  }
  const std::int64_t parsed = value.get<std::int64_t>();
  if (parsed < 0) {
    InputError(std::string(context) + " must be a nonnegative integer");
  }
  return static_cast<std::uint64_t>(parsed);
}

std::size_t ParseSize(const json &value, std::string_view context,
                      bool require_positive) {
  const std::uint64_t parsed = ParseUint64(value, context);
  if (require_positive && parsed == 0) {
    InputError(std::string(context) + " must be positive");
  }
  if (parsed > std::numeric_limits<std::size_t>::max()) {
    InputError(std::string(context) + " exceeds size_t");
  }
  return static_cast<std::size_t>(parsed);
}

double ParseFiniteNumber(const json &value, std::string_view context) {
  if (!value.is_number()) {
    InputError(std::string(context) + " must be a number");
  }
  const double parsed = value.get<double>();
  if (!std::isfinite(parsed)) {
    InputError(std::string(context) + " must be finite");
  }
  return parsed;
}

Pattern ParsePattern(char letter) {
  switch (letter) {
    case 'A':
      return Pattern::A;
    case 'B':
      return Pattern::B;
    case 'C':
      return Pattern::C;
    case 'D':
      return Pattern::D;
    default:
      InputError(std::string("invalid pattern letter '") + letter + "'");
  }
}

std::size_t PatternIndex(char letter) {
  switch (letter) {
    case 'A':
      return 0;
    case 'B':
      return 1;
    case 'C':
      return 2;
    case 'D':
      return 3;
    default:
      InputError(std::string("invalid pattern key '") + letter + "'");
  }
}

std::vector<Pattern> ParsePatternSequence(const json &value,
                                          std::string *text) {
  *text = ParseString(value, "pattern_sequence");
  if (text->empty()) {
    InputError("pattern_sequence must not be empty");
  }
  std::vector<Pattern> patterns;
  patterns.reserve(text->size());
  for (char letter : *text) {
    patterns.push_back(ParsePattern(letter));
  }
  return patterns;
}

ExperimentMode ParseMode(const json &value) {
  const std::string mode = ParseString(value, "mode");
  if (mode == "alternating_grid_rcs") {
    return ExperimentMode::kAlternatingGridRcs;
  }
  if (mode == "custom_abcd") {
    return ExperimentMode::kCustomAbcd;
  }
  if (mode == "sycamore_2019") {
    return ExperimentMode::kSycamore2019;
  }
  if (mode == "zuchongzhi3_83q") {
    return ExperimentMode::kZuchongzhi3_83q;
  }
  InputError("mode is not a recognized Stage 1 experiment mode");
}

OrderedEdge ParseEdge(const json &value, std::size_t num_sites,
                      std::string_view context) {
  if (!value.is_array() || value.size() != 2) {
    InputError(std::string(context) + " must contain exactly two site IDs");
  }
  const std::size_t first = ParseSize(value[0], context, false);
  const std::size_t second = ParseSize(value[1], context, false);
  if (first >= num_sites || second >= num_sites) {
    InputError(std::string(context) + " contains an out-of-range site ID");
  }
  if (first == second) {
    InputError(std::string(context) + " must not be a self-edge");
  }
  return {first, second};
}

TwoSiteGateSpec ParseGate(const json &value, std::string_view context) {
  RequireObject(value, context);
  const std::string kind =
      ParseString(RequireField(value, "kind", context),
                  std::string(context) + ".kind");
  TwoSiteGateSpec gate;
  gate.kind = kind;
  if (kind == "fsim") {
    RejectUnknown(value, {"kind", "theta", "phi"}, context);
    gate.theta = ParseFiniteNumber(RequireField(value, "theta", context),
                                   std::string(context) + ".theta");
    gate.phi = ParseFiniteNumber(RequireField(value, "phi", context),
                                 std::string(context) + ".phi");
    gate.matrix = MakeFSim(*gate.theta, *gate.phi);
    return gate;
  }
  if (kind == "explicit_4x4") {
    RejectUnknown(value, {"kind", "elements"}, context);
    const json &elements = RequireField(value, "elements", context);
    if (!elements.is_array() || elements.size() != 16) {
      InputError(std::string(context) +
                 ".elements must contain exactly 16 complex values");
    }
    for (std::size_t index = 0; index < elements.size(); ++index) {
      const json &element = elements[index];
      if (!element.is_array() || element.size() != 2) {
        InputError(std::string(context) +
                   ".elements entries must be [real,imag]");
      }
      gate.matrix[index] =
          Complex{ParseFiniteNumber(element[0], "complex real part"),
                  ParseFiniteNumber(element[1], "complex imaginary part")};
    }
    try {
      ValidateUnitary(gate.matrix, 1e-12);
    } catch (const std::invalid_argument &error) {
      InputError(std::string(context) + ": " + error.what());
    }
    return gate;
  }
  InputError(std::string(context) + " has unsupported gate kind '" + kind +
             "'");
}

RandomSpec ParseRandom(const json &value) {
  RejectUnknown(value,
                {"master_seed", "circuit_instance", "generator_version"},
                "random");
  RandomSpec result;
  result.master_seed =
      ParseUint64(RequireField(value, "master_seed", "random"),
                  "random.master_seed");
  result.circuit_instance =
      ParseUint64(RequireField(value, "circuit_instance", "random"),
                  "random.circuit_instance");
  result.generator_version =
      ParseString(RequireField(value, "generator_version", "random"),
                  "random.generator_version");
  if (result.generator_version != "splitmix64-counter-v1") {
    InputError("random.generator_version is unsupported");
  }
  return result;
}

NumericsSpec ParseNumerics(const json &value) {
  RejectUnknown(value, {"chi_max", "trunc_tol"}, "numerics");
  NumericsSpec result;
  result.chi_max = ParseSize(RequireField(value, "chi_max", "numerics"),
                             "numerics.chi_max", true);
  result.trunc_tol =
      ParseFiniteNumber(RequireField(value, "trunc_tol", "numerics"),
                        "numerics.trunc_tol");
  if (result.trunc_tol < 0.0 || result.trunc_tol >= 1.0) {
    InputError("numerics.trunc_tol must be in [0,1)");
  }
  return result;
}

ResourceSpec ParseResources(const json &value) {
  RejectUnknown(value,
                {"mode", "nodes", "world_ranks", "ranks_per_node",
                 "threads_per_rank", "blas_threads", "progress_threads",
                 "hbm_budget_per_rank", "ddr_budget_per_rank",
                 "svd_process_grid"},
                "resources");
  ResourceSpec result;
  result.mode = ParseString(RequireField(value, "mode", "resources"),
                            "resources.mode");
  if (result.mode != "auto" && result.mode != "override" &&
      result.mode != "expert") {
    InputError("resources.mode must be auto, override, or expert");
  }

  const auto parse_optional_size = [&](const char *key,
                                       std::optional<std::size_t> *target) {
    if (value.contains(key)) {
      *target = ParseSize(value.at(key), std::string("resources.") + key, true);
    }
  };
  parse_optional_size("nodes", &result.nodes);
  parse_optional_size("world_ranks", &result.world_ranks);
  parse_optional_size("ranks_per_node", &result.ranks_per_node);
  parse_optional_size("threads_per_rank", &result.threads_per_rank);
  parse_optional_size("blas_threads", &result.blas_threads);
  parse_optional_size("progress_threads", &result.progress_threads);

  const auto parse_budget = [&](const char *key,
                                std::optional<double> *target) {
    if (!value.contains(key)) {
      return;
    }
    const double parsed =
        ParseFiniteNumber(value.at(key), std::string("resources.") + key);
    if (parsed <= 0.0) {
      InputError(std::string("resources.") + key + " must be positive");
    }
    *target = parsed;
  };
  parse_budget("hbm_budget_per_rank", &result.hbm_budget_per_rank);
  parse_budget("ddr_budget_per_rank", &result.ddr_budget_per_rank);

  if (value.contains("svd_process_grid")) {
    const json &grid = value.at("svd_process_grid");
    if (!grid.is_array() || grid.size() != 2) {
      InputError("resources.svd_process_grid must contain two dimensions");
    }
    result.svd_process_grid =
        std::array<std::size_t, 2>{ParseSize(grid[0], "svd_process_grid", true),
                                   ParseSize(grid[1], "svd_process_grid", true)};
  }
  return result;
}

GeometrySpec ParseGeometry(const json &value) {
  RejectUnknown(value,
                {"tall_column_height", "width", "trim_rightmost_bottom"},
                "geometry");
  GeometrySpec result;
  result.tall_column_height =
      ParseSize(RequireField(value, "tall_column_height", "geometry"),
                "geometry.tall_column_height", true);
  result.width = ParseSize(RequireField(value, "width", "geometry"),
                           "geometry.width", true);
  if (value.contains("trim_rightmost_bottom")) {
    result.trim_rightmost_bottom =
        ParseSize(value.at("trim_rightmost_bottom"),
                  "geometry.trim_rightmost_bottom", false);
  }
  return result;
}

Topology ParseCustomTopology(const json &input, std::size_t num_sites) {
  Topology topology;
  topology.num_sites = num_sites;
  topology.coordinates.reserve(num_sites);
  for (std::size_t site = 0; site < num_sites; ++site) {
    topology.coordinates.push_back({site, site, 0});
  }

  const json &physical_edges =
      RequireField(input, "topology_edges", "custom_abcd");
  if (!physical_edges.is_array()) {
    InputError("topology_edges must be an array");
  }
  for (const json &edge : physical_edges) {
    topology.physical_edges.push_back(
        ParseEdge(edge, num_sites, "topology_edges entry"));
  }

  const json &matchings = RequireField(input, "matchings", "custom_abcd");
  RejectUnknown(matchings, {"A", "B", "C", "D"}, "matchings");
  constexpr std::array<char, 4> kLetters{{'A', 'B', 'C', 'D'}};
  for (std::size_t pattern = 0; pattern < kLetters.size(); ++pattern) {
    const std::string key(1, kLetters[pattern]);
    const json &matching = RequireField(matchings, key.c_str(), "matchings");
    if (!matching.is_array()) {
      InputError("matching " + key + " must be an array");
    }
    for (const json &edge : matching) {
      topology.matchings[pattern].push_back(
          ParseEdge(edge, num_sites, "matching " + key + " edge"));
    }
  }
  try {
    ValidateTopology(topology);
  } catch (const std::invalid_argument &error) {
    InputError(std::string("custom topology: ") + error.what());
  }
  return topology;
}

bool IsPhysicalEdge(const Topology &topology, const OrderedEdge &edge) {
  const EdgeKey key = UndirectedEdgeKey(edge);
  return std::any_of(topology.physical_edges.begin(),
                     topology.physical_edges.end(),
                     [&](const OrderedEdge &candidate) {
                       return UndirectedEdgeKey(candidate) == key;
                     });
}

void ParsePatternGateOverrides(const json &input, ExperimentSpec *spec) {
  if (!input.contains("pattern_gate_overrides")) {
    return;
  }
  const json &overrides = input.at("pattern_gate_overrides");
  RejectUnknown(overrides, {"A", "B", "C", "D"},
                "pattern_gate_overrides");
  for (const auto &item : overrides.items()) {
    const char letter = item.key().front();
    spec->pattern_gate_overrides[PatternIndex(letter)] =
        ParseGate(item.value(), "pattern_gate_overrides." + item.key());
  }
}

void ParseEdgeOverrides(const json &input, ExperimentSpec *spec) {
  if (!input.contains("edge_overrides") &&
      !input.contains("cycle_edge_overrides")) {
    return;
  }
  if (!spec->topology.has_value()) {
    InputError("edge overrides require a materialized topology");
  }

  if (input.contains("edge_overrides")) {
    const json &overrides = input.at("edge_overrides");
    if (!overrides.is_array()) {
      InputError("edge_overrides must be an array");
    }
    std::set<EdgeKey> keys;
    for (const json &override_value : overrides) {
      RejectUnknown(override_value, {"sites", "gate"},
                    "edge_overrides entry");
      EdgeGateOverride parsed;
      parsed.sites = ParseEdge(
          RequireField(override_value, "sites", "edge_overrides entry"),
          spec->num_sites, "edge_overrides.sites");
      if (!IsPhysicalEdge(*spec->topology, parsed.sites)) {
        InputError("edge override targets a nonphysical edge");
      }
      if (!keys.insert(UndirectedEdgeKey(parsed.sites)).second) {
        InputError("edge override key is duplicated");
      }
      parsed.gate = ParseGate(
          RequireField(override_value, "gate", "edge_overrides entry"),
          "edge_overrides.gate");
      spec->edge_overrides.push_back(std::move(parsed));
    }
  }

  if (input.contains("cycle_edge_overrides")) {
    const json &overrides = input.at("cycle_edge_overrides");
    if (!overrides.is_array()) {
      InputError("cycle_edge_overrides must be an array");
    }
    std::set<std::pair<std::size_t, EdgeKey>> keys;
    for (const json &override_value : overrides) {
      RejectUnknown(override_value, {"layer", "sites", "gate"},
                    "cycle_edge_overrides entry");
      CycleEdgeGateOverride parsed;
      parsed.layer =
          ParseSize(RequireField(override_value, "layer",
                                 "cycle_edge_overrides entry"),
                    "cycle_edge_overrides.layer", false);
      if (parsed.layer >= spec->cycles) {
        InputError("cycle-edge override layer is out of range");
      }
      parsed.sites = ParseEdge(
          RequireField(override_value, "sites",
                       "cycle_edge_overrides entry"),
          spec->num_sites, "cycle_edge_overrides.sites");
      if (!IsPhysicalEdge(*spec->topology, parsed.sites)) {
        InputError("cycle-edge override targets a nonphysical edge");
      }
      if (!keys.insert({parsed.layer, UndirectedEdgeKey(parsed.sites)}).second) {
        InputError("cycle-edge override key is duplicated");
      }
      parsed.gate = ParseGate(
          RequireField(override_value, "gate",
                       "cycle_edge_overrides entry"),
          "cycle_edge_overrides.gate");
      spec->cycle_edge_overrides.push_back(std::move(parsed));
    }
  }
}

PresetDescriptor DescriptorFor(ExperimentMode mode) {
  if (mode == ExperimentMode::kSycamore2019) {
    return {"sycamore_2019", "paper-2019-descriptor-v1", "ABCDCDAB", false,
            "descriptor_only"};
  }
  if (mode == ExperimentMode::kZuchongzhi3_83q) {
    return {"zuchongzhi3_83q", "paper-2024-descriptor-v1", "ABCDCDBA",
            false, "descriptor_only"};
  }
  throw std::logic_error("mode has no preset descriptor");
}

ExperimentSpec ParseImpl(const json &input) {
  RejectUnknown(
      input,
      {"schema", "mode", "geometry", "num_sites", "topology_edges",
       "matchings", "cycles", "pattern_sequence", "initial_state", "random",
       "one_site_gate_set", "two_site_gate", "pattern_gate_overrides",
       "edge_overrides", "cycle_edge_overrides", "numerics", "resources"},
      "experiment");

  ExperimentSpec spec;
  spec.schema = ParseString(RequireField(input, "schema", "experiment"),
                            "schema");
  if (spec.schema != "sam.experiment.v1") {
    InputError("schema must be sam.experiment.v1");
  }
  spec.mode = ParseMode(RequireField(input, "mode", "experiment"));
  spec.cycles = ParseSize(RequireField(input, "cycles", "experiment"),
                          "cycles", true);

  std::string pattern_text;
  spec.pattern_sequence = ParsePatternSequence(
      RequireField(input, "pattern_sequence", "experiment"), &pattern_text);

  if (spec.mode == ExperimentMode::kAlternatingGridRcs) {
    if (input.contains("num_sites") || input.contains("topology_edges") ||
        input.contains("matchings")) {
      InputError("alternating_grid_rcs rejects custom topology fields");
    }
    spec.geometry =
        ParseGeometry(RequireField(input, "geometry", "alternating_grid_rcs"));
    try {
      spec.topology = BuildTrimmedAlternatingGridTopology(
          spec.geometry->tall_column_height, spec.geometry->width,
          spec.geometry->trim_rightmost_bottom);
    } catch (const std::invalid_argument &error) {
      InputError(std::string("geometry: ") + error.what());
    }
    spec.num_sites = spec.topology->num_sites;
  } else if (spec.mode == ExperimentMode::kCustomAbcd) {
    if (input.contains("geometry")) {
      InputError("custom_abcd rejects geometry");
    }
    spec.num_sites = ParseSize(
        RequireField(input, "num_sites", "custom_abcd"), "num_sites", true);
    if (spec.num_sites > kMaxTopologySites) {
      InputError("custom topology exceeds kMaxTopologySites");
    }
    spec.topology = ParseCustomTopology(input, spec.num_sites);
  } else {
    if (input.contains("geometry") || input.contains("num_sites") ||
        input.contains("topology_edges") || input.contains("matchings")) {
      InputError("paper presets reject inline topology fields");
    }
    spec.preset = DescriptorFor(spec.mode);
    if (pattern_text != spec.preset->pattern_sequence) {
      InputError("paper preset pattern_sequence conflicts with its descriptor");
    }
  }

  if (input.contains("initial_state")) {
    if (spec.num_sites == 0) {
      InputError("descriptor-only preset cannot validate an initial_state");
    }
    const std::string bits = ParseString(input.at("initial_state"),
                                         "initial_state");
    if (bits.size() != spec.num_sites ||
        !std::all_of(bits.begin(), bits.end(),
                     [](char bit) { return bit == '0' || bit == '1'; })) {
      InputError("initial_state must be an exact-length binary bitstring");
    }
    spec.initial_state = bits;
  } else if (spec.num_sites != 0) {
    spec.initial_state = std::string(spec.num_sites, '0');
  }

  spec.random =
      ParseRandom(RequireField(input, "random", "experiment"));
  spec.one_site_gate_set =
      ParseString(RequireField(input, "one_site_gate_set", "experiment"),
                  "one_site_gate_set");
  if (spec.one_site_gate_set != "google_sqrt_xyw_v1") {
    InputError("one_site_gate_set is unsupported");
  }
  spec.two_site_gate =
      ParseGate(RequireField(input, "two_site_gate", "experiment"),
                "two_site_gate");
  spec.numerics =
      ParseNumerics(RequireField(input, "numerics", "experiment"));
  spec.resources =
      ParseResources(RequireField(input, "resources", "experiment"));
  ParsePatternGateOverrides(input, &spec);
  ParseEdgeOverrides(input, &spec);
  return spec;
}

}  // namespace

ExperimentSpecError::ExperimentSpecError(ExperimentSpecErrorCode code,
                                         const std::string &message)
    : std::runtime_error(message), code_(code) {}

ExperimentSpec ParseExperimentSpec(const nlohmann::json &input) {
  try {
    return ParseImpl(input);
  } catch (const ExperimentSpecError &) {
    throw;
  } catch (const nlohmann::json::exception &error) {
    throw ExperimentSpecError(ExperimentSpecErrorCode::kInputError,
                              std::string("invalid JSON value: ") + error.what());
  } catch (const std::invalid_argument &error) {
    throw ExperimentSpecError(ExperimentSpecErrorCode::kInputError,
                              error.what());
  } catch (const std::out_of_range &error) {
    throw ExperimentSpecError(ExperimentSpecErrorCode::kInputError,
                              error.what());
  } catch (const std::length_error &error) {
    throw ExperimentSpecError(
        ExperimentSpecErrorCode::kInternalFault,
        std::string("unexpected allocation length failure: ") + error.what());
  } catch (const std::bad_alloc &error) {
    throw ExperimentSpecError(
        ExperimentSpecErrorCode::kInternalFault,
        std::string("unexpected allocation failure: ") + error.what());
  } catch (const std::logic_error &error) {
    throw ExperimentSpecError(ExperimentSpecErrorCode::kInternalFault,
                              std::string("internal contract fault: ") +
                                  error.what());
  }
}

}  // namespace sam
