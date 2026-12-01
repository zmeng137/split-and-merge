#include "experiment/qasm_source.h"
#include "experiment/qasm_text_parser.h"
#include "experiment/imported_topology.h"
#include "experiment/gate_resolver.h"
#include "experiment/circuit_ir_v2_adapter.h"
#include "contracts/sha256.h"
#include <numeric>
#include <set>

namespace sam {
namespace {
using Json = nlohmann::ordered_json;
constexpr std::size_t kMaxRecords = 1000000;
void Require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument("QASM_SOURCE: " + message);
}
std::size_t Size(const Json& value) {
  Require((value.is_number_unsigned() || value.is_number_integer()) &&
          !(value.is_number_integer() && value.get<std::int64_t>() < 0),
          "topology and site_order require nonnegative integers");
  const auto n = value.get<std::uint64_t>();
  Require(n <= kMaxTopologySites, "topology or site_order exceeds site limit");
  return static_cast<std::size_t>(n);
}
void Fields(const Json& value, const std::set<std::string>& allowed) {
  Require(value.is_object(), "expected an object");
  for (auto i = value.begin(); i != value.end(); ++i)
    Require(allowed.count(i.key()) != 0, "unknown field " + i.key());
}
GateDefinition Identity(std::size_t arity) {
  GateDefinition d;
  d.name = arity == 1 ? "I2" : "I4";
  return d;
}
std::string Option(const Json& source, const char* name, const char* fallback) {
  if (!source.contains(name)) return fallback;
  Require(source.at(name).is_string(), std::string(name) + " must be a string");
  return source.at(name).get<std::string>();
}
Json Receipt(const QasmOperation& op) {
  return {{"source_format","openqasm2"},{"source_line",op.source_line},
          {"token",op.token},{"source_sites",op.sites}};
}
}

CompiledQasmSource CompileQasmSource(const Json& source) {
  Fields(source,{"schema","text","topology","site_order","measurement_policy","u_convention"});
  Require(source.at("schema") == "sam.qasm.v1", "schema must be sam.qasm.v1");
  Require(source.at("text").is_string(), "text must be a string");
  const auto& text = source.at("text").get_ref<const std::string&>();
  const auto& geometry = source.at("topology");
  Fields(geometry,{"tall_height","width","trim_rightmost_bottom"});
  const auto height = Size(geometry.at("tall_height"));
  const auto width = Size(geometry.at("width"));
  const auto trim = Size(geometry.at("trim_rightmost_bottom"));
  auto topology = BuildTrimmedAlternatingGridTopology(height,width,trim);
  const auto policy = Option(source,"measurement_policy","reject");
  const auto convention = Option(source,"u_convention","qiskit");
  Require(policy == "reject" || policy == "defer-terminal", "unsupported measurement_policy");
  Require(convention == "qiskit" || convention == "paper-su2", "unsupported u_convention");
  const auto parsed = ParseQasmText(text,policy == "defer-terminal",convention == "paper-su2");
  Require(parsed.num_sites == topology.num_sites, "QASM_SITE_COUNT: qreg total differs from topology");
  std::vector<std::size_t> order(topology.num_sites);
  std::iota(order.begin(),order.end(),0);
  if (source.contains("site_order")) {
    const auto& values = source.at("site_order");
    Require(values.is_array() && values.size() == order.size(), "site_order must cover all qubits");
    std::set<std::size_t> seen;
    for (std::size_t i = 0; i < order.size(); ++i) {
      order[i] = Size(values[i]);
      Require(order[i] < order.size() && seen.insert(order[i]).second,
              "site_order must be a bijection onto SAM site IDs");
    }
  }
  const auto edges = BuildImportedEdgeIndex(topology);
  ResolvedCircuit resolved;
  resolved.schema = kResolvedCircuitSchema;
  resolved.initial_bitstring = std::string(topology.num_sites,'0');
  resolved.topology = topology;
  std::map<std::size_t,const QasmOperation*> singles;
  std::map<std::pair<std::size_t,std::size_t>,const QasmOperation*> doubles;
  std::set<std::size_t> occupied;
  std::optional<Pattern> pattern;
  std::size_t records = 0;
  const auto budget = [&](std::size_t n) {
    Require(n <= kMaxRecords - records,"expanded logical/transport records exceed 1000000");
    records += n;
  };
  Json operations = Json::array();
  std::size_t source_operands = 0;
  const auto flush = [&](bool barrier) {
    if (singles.empty() && doubles.empty()) return;
    const auto prefix = "qasm/layer/" + std::to_string(resolved.layers.size());
    if (!singles.empty()) {
      budget(topology.num_sites);
      ResolvedOneSiteLayer layer{prefix + "/one",{}};
      layer.gates.reserve(topology.num_sites);
      for (std::size_t site = 0; site < topology.num_sites; ++site) {
        const auto found = singles.find(site);
        const auto* op = found == singles.end() ? nullptr : found->second;
        layer.gates.push_back(ResolveOneSiteGate(op ? op->gate : Identity(1),
          prefix+"/one/"+std::to_string(site),site,op ? Receipt(*op) : Json{{"assignment","omitted_identity"}}));
      }
      resolved.layers.push_back(std::move(layer));
    }
    if (!doubles.empty() || barrier) {
      const auto active = pattern.value_or(Pattern::A);
      const auto& matching = topology.matchings[static_cast<std::size_t>(active)];
      // One transport record per site plus the complete logical matching.
      budget(topology.num_sites);
      budget(matching.size());
      budget(topology.num_sites - matching.size());
      ResolvedEntanglingLayer layer{prefix + "/two",active,{}};
      for (const auto& edge : matching) {
        const auto found = doubles.find(ImportedEdgeKey(edge.first,edge.second));
        const auto* op = found == doubles.end() ? nullptr : found->second;
        auto gate = op ? op->gate : Identity(2);
        if (op && order.at(op->sites[0]) != edge.first) {
          const auto original = ResolveTwoSiteGate(gate,"original",{op->sites[0],op->sites[1]},Receipt(*op)).matrix;
          Matrix4 reversed{};
          const auto swap = [](std::size_t i) { return ((i&1U)<<1U)|(i>>1U); };
          for (std::size_t in = 0; in < 4; ++in)
            for (std::size_t out = 0; out < 4; ++out)
              reversed[in*4+out] = original[swap(in)*4+swap(out)];
          gate = GateDefinition{}; gate.name = "explicit_4x4"; gate.matrix4 = reversed;
        }
        layer.gates.push_back(ResolveTwoSiteGate(gate,prefix+"/two/"+std::to_string(edge.first)+":"+
          std::to_string(edge.second),edge,op ? Receipt(*op) : Json{{"assignment","omitted_identity"}}));
      }
      resolved.layers.push_back(std::move(layer));
    }
    singles.clear(); doubles.clear(); occupied.clear(); pattern.reset();
  };
  for (const auto& op : parsed.operations) {
    Require(op.sites.size() <= kMaxRecords - source_operands,
            "cumulative source operand/provenance limit exceeded");
    source_operands += op.sites.size();
    auto receipt = Receipt(op);
    Json mapped = Json::array();
    for (auto site : op.sites) mapped.push_back(order.at(site));
    receipt["sam_sites"] = mapped;
    operations.push_back(std::move(receipt));
    if (op.barrier) { flush(true); continue; }
    Require(op.sites.size() == 1 || op.sites.size() == 2,"unsupported expanded gate arity");
    const auto first = order.at(op.sites[0]);
    if (op.sites.size() == 1) {
      if (!doubles.empty() || occupied.count(first)) flush(false);
      singles.emplace(first,&op); occupied.insert(first);
    } else {
      const auto second = order.at(op.sites[1]);
      std::optional<Pattern> candidate;
      const auto edge = ValidateImportedEdge(edges,first,second,candidate,"QASM",
        "line="+std::to_string(op.source_line)+" gate="+op.token);
      if ((pattern && *pattern != edge.pattern) || occupied.count(first) || occupied.count(second))
        flush(false);
      ValidateImportedEdge(edges,first,second,pattern,"QASM","line="+std::to_string(op.source_line));
      doubles.emplace(ImportedEdgeKey(first,second),&op);
      occupied.insert(first); occupied.insert(second);
    }
  }
  flush(false);
  // Reserve the adapter's synthetic final single-site carrier before expansion.
  if (resolved.layers.empty()) {
    budget(topology.num_sites);
    ResolvedOneSiteLayer layer{"qasm/empty",{}};
    for (std::size_t site = 0; site < topology.num_sites; ++site)
      layer.gates.push_back(ResolveOneSiteGate(Identity(1),"qasm/empty/"+std::to_string(site),site,
        Json{{"assignment","empty_circuit"}}));
    resolved.layers.push_back(std::move(layer));
  }
  if (std::holds_alternative<ResolvedOneSiteLayer>(resolved.layers.back())) {
    budget(topology.num_sites);
    budget(topology.num_sites - topology.matchings[0].size());
  }
  Json measurements = Json::array();
  for (const auto& m : parsed.measurements)
    measurements.push_back({{"source_line",m.source_line},{"source_site",m.site},
      {"sam_site",order.at(m.site)},{"classical_register",m.classical_register},
      {"classical_index",m.classical_index}});
  resolved.provenance = {{"source_format","openqasm2"},{"source_schema","sam.qasm.v1"},
    {"text_sha256",Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()),text.size()))},
    {"topology",{{"tall_height",height},{"width",width},{"trim_rightmost_bottom",trim}}},
    {"site_order",order},{"initial_state","all-zero"},
    {"measurement_policy",policy},{"u_convention",convention},
    {"terminal_measurements",measurements},{"state_semantics","before_terminal_measurements"},
    {"source_operations",std::move(operations)}};
  resolved.fingerprint_algorithm = kResolvedCircuitFingerprintAlgorithm;
  resolved.fingerprint = ComputeResolvedCircuitFingerprint(resolved);
  const auto adapted = AdaptResolvedCircuitToV2(ValidateResolvedCircuitObject(resolved));
  return {adapted.circuit_ir,{{"schema","sam.qasm_import.v1"},{"source",resolved.provenance},
    {"resolved_fingerprint",resolved.fingerprint},{"lowering",adapted.lowering_receipt}}};
}
}  // namespace sam
