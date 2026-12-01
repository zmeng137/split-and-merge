#include "experiment/qsim_source.h"
#include "experiment/qsim_text_parser.h"
#include "experiment/imported_topology.h"
#include "experiment/gate_resolver.h"
#include "experiment/circuit_ir_v2_adapter.h"
#include "contracts/sha256.h"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace sam {
namespace {
using nlohmann::ordered_json;
using Edge = std::pair<std::size_t, std::size_t>;
void Fields(const ordered_json& value, const std::set<std::string>& keys,
            const std::string& context) {
  if (!value.is_object()) throw std::invalid_argument(context + " must be an object");
  for (auto it = value.begin(); it != value.end(); ++it)
    if (!keys.count(it.key())) throw std::invalid_argument(context + " unknown field " + it.key());
  for (const auto& key : keys)
    if (!value.contains(key)) throw std::invalid_argument(context + " missing field " + key);
}
std::size_t Size(const ordered_json& value, const std::string& name) {
  if ((!value.is_number_unsigned() && !value.is_number_integer()) ||
      (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>() < 0))
    throw std::invalid_argument("qsim topology " + name + " must be an unsigned integer");
  const auto n = value.get<std::uint64_t>();
  if (n > kMaxQsimInteger || n > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("qsim topology " + name + " integer is out of range");
  return static_cast<std::size_t>(n);
}
Edge Key(std::size_t a, std::size_t b) { return {std::min(a,b), std::max(a,b)}; }
struct Moment {
  std::map<std::size_t,const QsimOperation*> singles;
  std::map<Edge,const QsimOperation*> pairs;
  std::optional<Pattern> pattern;
};
ordered_json Receipt(const QsimOperation* op) {
  if (!op) return {{"source_format", "qsim"}, {"assignment", "omitted_identity"}};
  ordered_json result{{"source_format", "qsim"}, {"source_line", op->source_line},
          {"time", op->time}, {"token", op->token},
          {"ordered_sites", op->original_sites.empty() ? op->sites : op->original_sites}};
  if (!op->original_sites.empty()) result["sam_ordered_sites"] = op->sites;
  return result;
}
GateDefinition Identity(std::size_t arity) {
  GateDefinition d; d.name = arity == 1 ? "I2" : "I4"; return d;
}
ResolvedTwoSiteGate ResolvePair(const QsimOperation* op, OrderedEdge edge,
                               const std::string& id) {
  auto definition = op ? op->gate : Identity(2);
  if (op && op->sites[0] != edge.first && definition.name == "CNOT") {
    // Canonical edge order changes basis, not physical control and target.
    const auto original = MakeCNOT();
    Matrix4 reversed{};
    const auto swap_bits = [](std::size_t n) { return ((n & 1U) << 1U) | (n >> 1U); };
    for (std::size_t input = 0; input < 4; ++input)
      for (std::size_t output = 0; output < 4; ++output)
        reversed[input*4+output] = original[swap_bits(input)*4+swap_bits(output)];
    definition = GateDefinition{};
    definition.name = "explicit_4x4";
    definition.matrix4 = reversed;
  }
  return ResolveTwoSiteGate(definition, id, edge, Receipt(op));
}
void Budget(std::size_t count, std::size_t* total) {
  if (count > kMaxQsimGateRecords - *total)
    RejectQsim("QSIM_EXPANSION_LIMIT", 0, "expanded logical/transport records exceed 1000000");
  *total += count;
}
}  // namespace

ResolvedCircuit MaterializeQsimSource(const ordered_json& document,
    const std::vector<std::size_t>& source_to_sam) {
  Fields(document, {"schema", "topology", "text"}, "qsim");
  if (!document.at("schema").is_string() || document.at("schema") != kQsimSourceSchema)
    throw std::invalid_argument("qsim schema must be sam.qsim.v1");
  if (!document.at("text").is_string()) throw std::invalid_argument("qsim text must be a string");
  const auto& text = document.at("text").get_ref<const std::string&>();
  if (text.size() > kMaxQsimTextBytes) RejectQsim("QSIM_TEXT_LIMIT", 0, "text exceeds 16 MiB");
  const auto& geometry = document.at("topology");
  Fields(geometry, {"tall_height", "width", "trim_rightmost_bottom"}, "qsim topology");
  const auto height = Size(geometry.at("tall_height"), "tall_height");
  const auto width = Size(geometry.at("width"), "width");
  const auto trim = Size(geometry.at("trim_rightmost_bottom"), "trim_rightmost_bottom");
  const auto count = CheckedAlternatingGridGeometry(height, width, trim).active_site_count;
  const auto ops = ParseQsimText(text, count, source_to_sam);
  auto topology = BuildTrimmedAlternatingGridTopology(height, width, trim);
  const auto edges = BuildImportedEdgeIndex(topology);
  std::map<std::uint64_t,Moment> moments;
  for (const auto& op : ops) {
    auto& moment = moments[op.time];
    if (op.sites.size() == 1) { moment.singles.emplace(op.sites[0], &op); continue; }
    const auto key = Key(op.sites[0], op.sites[1]);
    std::string location = "line="+std::to_string(op.source_line)+
      " time="+std::to_string(op.time)+" gate="+op.token;
    if (!op.original_sites.empty()) {
      location += " source_sites=";
      for (const auto site : op.original_sites) location += std::to_string(site)+",";
      location += " sam_sites=";
      for (const auto site : op.sites) location += std::to_string(site)+",";
    }
    ValidateImportedEdge(edges,op.sites[0],op.sites[1],moment.pattern,"QSIM",location);
    moment.pairs.emplace(key, &op);
  }
  // An empty gate list is the identity circuit, with one synthetic carrier.
  if (moments.empty()) moments.emplace(0, Moment{});
  std::size_t logical_records = 0, transport_records = 0;
  bool trailing_singles = false;
  for (const auto& [time, moment] : moments) {
    (void)time;
    const bool singles = !moment.singles.empty() || ops.empty();
    if (singles) Budget(count, &logical_records);
    if (moment.pattern) {
      const auto pairs = topology.matchings[static_cast<std::size_t>(*moment.pattern)].size();
      Budget(pairs, &logical_records);
      Budget(count, &transport_records);
      Budget(count - pairs, &transport_records);
    }
    trailing_singles = !moment.pattern;
  }
  if (trailing_singles) {
    Budget(count, &transport_records);
    Budget(count - topology.matchings[static_cast<std::size_t>(Pattern::A)].size(),
           &transport_records);
  }

  ResolvedCircuit resolved;
  resolved.schema = kResolvedCircuitSchema;
  resolved.initial_bitstring = std::string(count, '0');
  resolved.topology = std::move(topology);
  ordered_json source_moments = ordered_json::array();
  for (const auto& [time, moment] : moments) {
    const auto prefix = "qsim/time/" + std::to_string(time);
    const bool singles = !moment.singles.empty() || ops.empty();
    if (singles) {
      ResolvedOneSiteLayer layer{prefix + "/one", {}};
      layer.gates.reserve(count);
      for (std::size_t site = 0; site < count; ++site) {
        const auto found = moment.singles.find(site);
        const auto* op = found == moment.singles.end() ? nullptr : found->second;
        layer.gates.push_back(ResolveOneSiteGate(op ? op->gate : Identity(1),
            layer.layer_id + "/site/" + std::to_string(site), site, Receipt(op)));
      }
      resolved.layers.push_back(std::move(layer));
    }
    if (moment.pattern) {
      ResolvedEntanglingLayer layer{prefix + "/two", *moment.pattern, {}};
      for (const auto& edge : resolved.topology.matchings[static_cast<std::size_t>(*moment.pattern)]) {
        const auto found = moment.pairs.find(Key(edge.first, edge.second));
        const auto* op = found == moment.pairs.end() ? nullptr : found->second;
        layer.gates.push_back(ResolvePair(op, edge, layer.layer_id + "/edge/" +
            std::to_string(edge.first) + "/" + std::to_string(edge.second)));
      }
      resolved.layers.push_back(std::move(layer));
    }
    source_moments.push_back({{"time", time}, {"one_site_count", moment.singles.size()},
        {"two_site_count", moment.pairs.size()}, {"pattern", moment.pattern ?
            ordered_json(std::string(1, 'A' + static_cast<int>(*moment.pattern))) : ordered_json(nullptr)}});
  }
  ordered_json source_operations = ordered_json::array();
  for (const auto& op : ops) source_operations.push_back(Receipt(&op));
  resolved.provenance = {{"source_format", "qsim"}, {"source_schema", kQsimSourceSchema},
      {"text_sha256", Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()))},
      {"topology", {{"tall_height", height}, {"width", width},
                    {"trim_rightmost_bottom", trim}}},
      {"numbering", "row-major-zero-based"},
      {"initial_state", "all-zero"}, {"comment_semantics", "ignored"},
      {"source_moments", std::move(source_moments)}, {"source_operations", std::move(source_operations)}};
  if (!source_to_sam.empty()) resolved.provenance["source_to_sam"] = source_to_sam;
  resolved.fingerprint_algorithm = kResolvedCircuitFingerprintAlgorithm;
  resolved.fingerprint = ComputeResolvedCircuitFingerprint(resolved);
  return ValidateResolvedCircuitObject(resolved);
}

CompiledQsimSource CompileQsimSource(const ordered_json& document,
    const std::vector<std::size_t>& source_to_sam) {
  const auto resolved = MaterializeQsimSource(document, source_to_sam);
  auto adapted = AdaptResolvedCircuitToV2(resolved);
  ordered_json receipt{{"schema", "sam.qsim_import.v1"},
      {"source", resolved.provenance}, {"resolved_fingerprint", resolved.fingerprint},
      {"lowering", std::move(adapted.lowering_receipt)}};
  return {std::move(adapted.circuit_ir), std::move(receipt)};
}
}  // namespace sam
