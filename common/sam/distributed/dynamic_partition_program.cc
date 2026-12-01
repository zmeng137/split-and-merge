#include "distributed/dynamic_partition_program.h"

#include "contracts/topology.h"
#include "contracts/json_no_allocation_teardown.h"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sam::distributed {
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
namespace {void (*teardown_observer)(bool) noexcept=nullptr;}
void SetDynamicPartitionJsonTeardownObserverForTest(void (*observer)(bool) noexcept) noexcept {teardown_observer=observer;}
#endif
namespace {
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
struct JsonTeardownProbe final {
  bool armed=false;
  void Arm() noexcept {armed=true;if(teardown_observer)teardown_observer(true);}
  ~JsonTeardownProbe() noexcept {if(armed && teardown_observer)teardown_observer(false);}
};
#endif

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

std::string Fingerprint(const std::string &bytes) {
  std::uint64_t hash = kFnvOffset;
  for (const unsigned char byte : bytes) {
    hash = (hash ^ byte) * kFnvPrime;
  }
  std::ostringstream result;
  result << std::hex << std::setfill('0') << std::setw(16) << hash;
  return result.str();
}

void RequireExactKeys(const nlohmann::ordered_json &document,
                      const std::unordered_set<std::string> &expected,
                      const char *context) {
  if (!document.is_object() || document.size() != expected.size()) {
    throw std::invalid_argument(std::string(context) +
                                " must have the canonical object shape");
  }
  for (const auto &entry : document.items()) {
    if (expected.count(entry.key()) == 0) {
      throw std::invalid_argument(std::string(context) +
                                  " contains an unknown field");
    }
  }
}

std::size_t ParseJsonSize(const nlohmann::ordered_json &value,
                          const char *context) {
  if (!value.is_number_unsigned()) {
    throw std::invalid_argument(std::string(context) +
                                " must be an unsigned integer");
  }
  return value.get<std::size_t>();
}

char PatternLetter(const Pattern pattern) {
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
  throw std::logic_error("unknown circuit pattern");
}

std::vector<std::vector<std::size_t>> BuildColumns(
    const Topology &topology) {
  ValidateTopology(topology);
  std::size_t column_count = 0;
  for (const SiteCoordinate &coordinate : topology.coordinates) {
    if (coordinate.column == std::numeric_limits<std::size_t>::max()) {
      throw std::invalid_argument("topology column index overflows");
    }
    column_count = std::max(column_count, coordinate.column + 1);
  }
  if (column_count == 0) {
    throw std::invalid_argument("topology has no materializable columns");
  }

  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> keyed(
      column_count);
  for (const SiteCoordinate &coordinate : topology.coordinates) {
    keyed.at(coordinate.column).push_back({coordinate.row, coordinate.site});
  }

  std::vector<std::vector<std::size_t>> columns(column_count);
  for (std::size_t column = 0; column < column_count; ++column) {
    if (keyed.at(column).empty()) {
      throw std::invalid_argument(
          "topology columns must be contiguous and non-empty");
    }
    std::sort(keyed.at(column).begin(), keyed.at(column).end());
    for (const auto &[row, site] : keyed.at(column)) {
      static_cast<void>(row);
      columns.at(column).push_back(site);
    }
  }
  return columns;
}

std::vector<std::vector<std::size_t>> BuildRows(const Topology &topology) {
  ValidateTopology(topology);
  // Odd columns are physically displaced by half a vertical lattice spacing.
  // Sorting coordinate.row alone would combine two different physical rows.
  std::map<std::size_t, std::vector<std::pair<std::size_t, std::size_t>>> keyed;
  for (const auto &coordinate : topology.coordinates) {
    const auto parity = coordinate.column % 2;
    if (coordinate.row >
        (std::numeric_limits<std::size_t>::max() - parity) / 2) {
      throw std::invalid_argument("topology physical row index overflows");
    }
    keyed[2 * coordinate.row + parity].push_back(
        {coordinate.column, coordinate.site});
  }
  std::vector<std::vector<std::size_t>> rows;
  rows.reserve(keyed.size());
  // Count nonempty physical rows: trimmed and one-column geometries may have
  // missing bands. Every surviving site retains its public circuit site ID.
  for (auto &[band, sites] : keyed) {
    static_cast<void>(band);
    std::sort(sites.begin(), sites.end());
    std::vector<std::size_t> row;
    row.reserve(sites.size());
    for (const auto &[column, site] : sites) {
      static_cast<void>(column);
      row.push_back(site);
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

nlohmann::ordered_json CandidateJson(
    const MaterializedColumnPartition &candidate,
    const bool include_fingerprint) {
  nlohmann::ordered_json document{
      {"name", candidate.name},
      {candidate.unit == PartitionUnit::kRows ? "row_spans" : "column_spans",
       candidate.column_spans},
      {"site_order", candidate.site_order},
      {"ordered_blocks", candidate.ordered_blocks}};
  if (include_fingerprint) {
    document["fingerprint"] = candidate.fingerprint;
  }
  return document;
}

MaterializedColumnPartition MaterializeCandidate(
    const ColumnPartitionCandidateInput &input,
    const std::vector<std::vector<std::size_t>> &units,
    const std::size_t num_sites, const PartitionUnit unit) {
  const std::string dimension = unit == PartitionUnit::kRows ? "row" : "column";
  if (input.name.empty()) {
    throw std::invalid_argument("partition candidate name is empty");
  }
  if (input.column_spans.empty()) {
    throw std::invalid_argument("partition candidate " + input.name +
                                " has no " + dimension + " spans");
  }

  std::size_t described_units = 0;
  for (const std::size_t span : input.column_spans) {
    if (span == 0) {
      throw std::invalid_argument("partition candidate " + input.name +
                                  " contains a zero " + dimension + " span");
    }
    if (span > std::numeric_limits<std::size_t>::max() - described_units) {
      throw std::invalid_argument("partition candidate " + input.name +
                                  " " + dimension + " count overflows");
    }
    described_units += span;
  }
  if (described_units != units.size()) {
    throw std::invalid_argument("partition candidate " + input.name +
                                " does not cover every topology " + dimension);
  }

  MaterializedColumnPartition candidate;
  candidate.unit = unit;
  candidate.name = input.name;
  candidate.column_spans = input.column_spans;
  candidate.ordered_blocks.reserve(input.column_spans.size());

  std::size_t next_unit = 0;
  for (const std::size_t span : input.column_spans) {
    std::vector<std::size_t> block;
    for (std::size_t offset = 0; offset < span; ++offset) {
      const auto &sites = units.at(next_unit++);
      block.insert(block.end(), sites.begin(), sites.end());
    }
    candidate.site_order.insert(candidate.site_order.end(), block.begin(),
                                block.end());
    candidate.ordered_blocks.push_back(std::move(block));
  }
  if (candidate.site_order.size() != num_sites) {
    throw std::logic_error("materialized partition lost physical sites");
  }
  std::vector<bool> seen(num_sites, false);
  for (const std::size_t site : candidate.site_order) {
    if (site >= num_sites || seen.at(site)) {
      throw std::logic_error("materialized partition is not a site bijection");
    }
    seen.at(site) = true;
  }
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
  JsonTeardownProbe teardown_probe;
#endif
  auto fingerprint_document = CandidateJson(candidate, false);
  sam::ScopedOwnedJsonTeardown fingerprint_cleanup(fingerprint_document);
  candidate.fingerprint = Fingerprint(fingerprint_document.dump());
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
  teardown_probe.Arm();
#endif
  return candidate;
}

std::vector<std::size_t> SiteToBlock(
    const MaterializedColumnPartition &candidate, const std::size_t num_sites) {
  std::vector<std::size_t> result(num_sites,
                                  std::numeric_limits<std::size_t>::max());
  for (std::size_t block = 0; block < candidate.ordered_blocks.size(); ++block) {
    for (const std::size_t site : candidate.ordered_blocks.at(block)) {
      result.at(site) = block;
    }
  }
  return result;
}

bool ContainsLayer(const EntanglingLayer &layer,
                   const std::vector<std::size_t> &site_to_block) {
  for (const TwoSiteGate &gate : layer.fused_two_site_gates) {
    if (gate.source_kind == "explicit_4x4" &&
        gate.source_matrix == MakeIdentity4()) {
      continue;
    }
    if (gate.sites.first >= site_to_block.size() ||
        gate.sites.second >= site_to_block.size() ||
        site_to_block.at(gate.sites.first) !=
            site_to_block.at(gate.sites.second)) {
      return false;
    }
  }
  return true;
}

bool HasEffectiveTwoSiteGates(const EntanglingLayer &layer) {
  return std::any_of(
      layer.fused_two_site_gates.begin(), layer.fused_two_site_gates.end(),
      [](const TwoSiteGate &gate) {
        return gate.source_kind != "explicit_4x4" ||
               gate.source_matrix != MakeIdentity4();
      });
}

std::string NoCandidateMessage(
    const EntanglingLayer &layer,
    const std::vector<MaterializedColumnPartition> &candidates) {
  std::ostringstream message;
  message << "dynamic partition layer " << layer.layer_index << " pattern "
          << PatternLetter(layer.pattern)
          << " has effective two-site gates not contained by any candidate; "
             "gates=";
  std::size_t emitted_gate_count = 0;
  for (std::size_t index = 0; index < layer.fused_two_site_gates.size();
       ++index) {
    const auto &gate = layer.fused_two_site_gates.at(index);
    if (gate.source_kind == "explicit_4x4" &&
        gate.source_matrix == MakeIdentity4()) {
      continue;
    }
    if (emitted_gate_count != 0) message << ',';
    const OrderedEdge edge = gate.sites;
    message << '(' << edge.first << ',' << edge.second << ')';
    ++emitted_gate_count;
  }
  message << "; candidates=";
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    if (index != 0) message << ',';
    message << candidates.at(index).name << '[';
    for (std::size_t span = 0;
         span < candidates.at(index).column_spans.size(); ++span) {
      if (span != 0) message << ',';
      message << candidates.at(index).column_spans.at(span);
    }
    message << ']';
  }
  return message.str();
}

}  // namespace

nlohmann::ordered_json ToCanonicalJson(
    const DynamicPartitionSchedule &schedule,
    const bool include_fingerprint) {
  nlohmann::ordered_json candidates = nlohmann::ordered_json::array();
  for (const auto &candidate : schedule.candidates) {
    candidates.push_back(CandidateJson(candidate, true));
  }
  nlohmann::ordered_json layers = nlohmann::ordered_json::array();
  for (const auto &layer : schedule.layers) {
    layers.push_back({{"layer_ordinal", layer.layer_ordinal},
                      {"candidate_index", layer.candidate_index},
                      {"transition_before_layer",
                       layer.transition_before_layer}});
  }
  nlohmann::ordered_json document{
      {"schema", schedule.unit == PartitionUnit::kRows
                     ? "sam.dynamic_partition_schedule.v2"
                     : "sam.dynamic_partition_schedule.v1"},
      {"candidates", std::move(candidates)},
      {"layers", std::move(layers)},
      {"transition_count", schedule.transition_count}};
  // Preserve the exact legacy column representation and its fingerprints.
  if (schedule.unit == PartitionUnit::kRows) document["unit"] = "rows";
  if (include_fingerprint) {
    document["fingerprint"] = schedule.fingerprint;
  }
  return document;
}

DynamicPartitionSchedule BuildDynamicPartitionSchedule(
    const CircuitIR &circuit, const ColumnPartitionProgramInput &input) {
  if (circuit.num_sites != circuit.topology.num_sites) {
    throw std::invalid_argument(
        "circuit num_sites does not match topology for partition planning");
  }
  if (circuit.layers.empty()) {
    throw std::invalid_argument(
        "dynamic partition planning requires at least one circuit layer");
  }
  if (input.candidates.empty()) {
    throw std::invalid_argument(
        "dynamic partition planning requires at least one candidate");
  }

  if (input.unit != PartitionUnit::kColumns && input.unit != PartitionUnit::kRows)
    throw std::invalid_argument("unsupported partition unit");
  const auto units = input.unit == PartitionUnit::kRows
                         ? BuildRows(circuit.topology)
                         : BuildColumns(circuit.topology);
  DynamicPartitionSchedule schedule;
  schedule.unit = input.unit;
  schedule.candidates.reserve(input.candidates.size());
  std::set<std::string> names;
  for (const auto &candidate : input.candidates) {
    if (!names.insert(candidate.name).second) {
      throw std::invalid_argument("duplicate partition candidate name: " +
                                  candidate.name);
    }
    schedule.candidates.push_back(
        MaterializeCandidate(candidate, units, circuit.num_sites, input.unit));
  }

  const std::size_t layer_count = circuit.layers.size();
  const std::size_t candidate_count = schedule.candidates.size();
  std::vector<std::vector<bool>> valid(
      layer_count, std::vector<bool>(candidate_count, false));
  std::vector<std::vector<std::size_t>> site_to_block;
  site_to_block.reserve(candidate_count);
  for (const auto &candidate : schedule.candidates) {
    site_to_block.push_back(SiteToBlock(candidate, circuit.num_sites));
  }
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    bool any = !HasEffectiveTwoSiteGates(circuit.layers.at(layer));
    for (std::size_t candidate = 0; candidate < candidate_count; ++candidate) {
      valid.at(layer).at(candidate) =
          ContainsLayer(circuit.layers.at(layer), site_to_block.at(candidate));
      any = any || valid.at(layer).at(candidate);
    }
    if (!any) {
      throw std::invalid_argument(
          NoCandidateMessage(circuit.layers.at(layer), schedule.candidates));
    }
  }

  const std::size_t infinity = std::numeric_limits<std::size_t>::max() / 4;
  std::vector<std::vector<std::size_t>> cost(
      layer_count, std::vector<std::size_t>(candidate_count, 0));
  std::vector<std::vector<std::size_t>> next_choice(
      layer_count, std::vector<std::size_t>(candidate_count, 0));

  for (std::size_t layer = layer_count; layer-- > 1;) {
    const bool one_site_only =
        !HasEffectiveTwoSiteGates(circuit.layers.at(layer));
    for (std::size_t previous = 0; previous < candidate_count; ++previous) {
      std::size_t best_cost = infinity;
      std::size_t best_candidate = 0;
      for (std::size_t candidate = 0; candidate < candidate_count;
           ++candidate) {
        if (!valid.at(layer).at(candidate) ||
            (one_site_only && candidate != previous)) {
          continue;
        }
        const std::size_t suffix =
            layer + 1 < layer_count ? cost.at(layer + 1).at(candidate) : 0;
        const std::size_t candidate_cost =
            static_cast<std::size_t>(candidate != previous) + suffix;
        if (candidate_cost < best_cost) {
          best_cost = candidate_cost;
          best_candidate = candidate;
        }
      }
      if (best_cost == infinity) {
        throw std::logic_error("dynamic partition DP found no reachable state");
      }
      cost.at(layer).at(previous) = best_cost;
      next_choice.at(layer).at(previous) = best_candidate;
    }
  }

  std::size_t initial = 0;
  std::size_t initial_cost = infinity;
  for (std::size_t candidate = 0; candidate < candidate_count; ++candidate) {
    if (!valid.front().at(candidate)) continue;
    const std::size_t candidate_cost =
        layer_count > 1 ? cost.at(1).at(candidate) : 0;
    if (candidate_cost < initial_cost) {
      initial_cost = candidate_cost;
      initial = candidate;
    }
  }
  if (initial_cost == infinity) {
    throw std::logic_error("dynamic partition DP has no initial state");
  }

  schedule.layers.reserve(layer_count);
  std::size_t selected = initial;
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    if (layer > 0) {
      selected = next_choice.at(layer).at(selected);
    }
    const bool transition =
        layer > 0 && selected != schedule.layers.back().candidate_index;
    schedule.layers.push_back({layer, selected, transition});
    schedule.transition_count += static_cast<std::size_t>(transition);
  }
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
  JsonTeardownProbe teardown_probe;
#endif
  auto fingerprint_document = ToCanonicalJson(schedule, false);
  sam::ScopedOwnedJsonTeardown fingerprint_cleanup(fingerprint_document);
  schedule.fingerprint = Fingerprint(fingerprint_document.dump());
#if defined(SAM_DYNAMIC_PARTITION_JSON_TEST_HOOKS)
  teardown_probe.Arm();
#endif
  return schedule;
}

DynamicPartitionSchedule ParseDynamicPartitionSchedule(
    const nlohmann::ordered_json &document, const CircuitIR &circuit) {
  try {
    const bool rows = document.is_object() &&
        document.value("schema", std::string{}) == "sam.dynamic_partition_schedule.v2";
    RequireExactKeys(document,
                     rows ? std::unordered_set<std::string>{
                         "schema", "unit", "candidates", "layers", "transition_count", "fingerprint"}
                          : std::unordered_set<std::string>{
                         "schema", "candidates", "layers", "transition_count", "fingerprint"},
                     "dynamic partition schedule");
    if (!document.at("schema").is_string() ||
        document.at("schema").get<std::string>() !=
            (rows ? "sam.dynamic_partition_schedule.v2" : "sam.dynamic_partition_schedule.v1") ||
        (rows && document.at("unit") != "rows") ||
        !document.at("fingerprint").is_string() ||
        document.at("fingerprint").get<std::string>().empty() ||
        !document.at("candidates").is_array() ||
        document.at("candidates").empty() ||
        !document.at("layers").is_array()) {
      throw std::invalid_argument(
          "dynamic partition schedule header is invalid");
    }
    static_cast<void>(
        ParseJsonSize(document.at("transition_count"), "transition_count"));

    ColumnPartitionProgramInput input;
    input.unit = rows ? PartitionUnit::kRows : PartitionUnit::kColumns;
    const std::string span_key = rows ? "row_spans" : "column_spans";
    input.candidates.reserve(document.at("candidates").size());
    for (const auto &candidate : document.at("candidates")) {
      RequireExactKeys(candidate,
                       {"name", span_key, "site_order",
                        "ordered_blocks", "fingerprint"},
                       "dynamic partition candidate");
      if (!candidate.at("name").is_string() ||
          candidate.at("name").get<std::string>().empty() ||
          !candidate.at(span_key).is_array() ||
          candidate.at(span_key).empty()) {
        throw std::invalid_argument(
            "dynamic partition candidate header is invalid");
      }
      ColumnPartitionCandidateInput parsed;
      parsed.name = candidate.at("name").get<std::string>();
      parsed.column_spans.reserve(candidate.at(span_key).size());
      for (const auto &span : candidate.at(span_key)) {
        parsed.column_spans.push_back(ParseJsonSize(span, "partition span"));
      }
      input.candidates.push_back(std::move(parsed));
    }
    const DynamicPartitionSchedule rebuilt =
        BuildDynamicPartitionSchedule(circuit, input);
    const nlohmann::json rebuilt_value = ToCanonicalJson(rebuilt, true);
    const nlohmann::json supplied_value = document;
    if (rebuilt_value != supplied_value) {
      throw std::invalid_argument(
          "dynamic partition schedule differs from deterministic rebuild");
    }
    return rebuilt;
  } catch (const std::invalid_argument &) {
    throw;
  } catch (const std::exception &) {
    throw std::invalid_argument("dynamic partition schedule is malformed");
  }
}

}  // namespace sam::distributed
