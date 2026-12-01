#include "experiment/qsim_text_parser.h"
#include "contracts/gate_matrix.h"

#include <array>
#include <cmath>
#include <locale>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sam {
[[noreturn]] void RejectQsim(const std::string& code, std::size_t line,
                             const std::string& detail,
                             const QsimOperation* operation) {
  std::string message = code + " line=" + std::to_string(line);
  if (operation) message += " time=" + std::to_string(operation->time) +
                            " gate=" + operation->token;
  if (operation && !operation->original_sites.empty()) {
    message += " source_sites=";
    for (const auto site : operation->original_sites) message += std::to_string(site) + ",";
    message += " sam_sites=";
    for (const auto site : operation->sites) message += std::to_string(site) + ",";
  }
  throw std::invalid_argument(message + ": " + detail);
}
namespace {
bool Digit(char c) { return c >= '0' && c <= '9'; }
std::uint64_t Integer(std::string_view token, std::size_t line,
                      const QsimOperation* operation = nullptr) {
  std::uint64_t value = 0;
  if (token.empty()) RejectQsim("QSIM_INTEGER", line, "empty unsigned decimal", operation);
  for (const char c : token) {
    if (!Digit(c) || value > (kMaxQsimInteger - static_cast<unsigned>(c - '0')) / 10)
      RejectQsim("QSIM_INTEGER", line, "unsigned decimal exceeds safe integer range or is malformed: " + std::string(token), operation);
    value = value * 10 + static_cast<unsigned>(c - '0');
  }
  return value;
}
// Decimal/scientific syntax only. Do not accept locale commas, hex or NaN/Inf.
double Parameter(const std::string& token, const QsimOperation& op) {
  std::size_t at = 0, digits = 0;
  if (at < token.size() && (token[at] == '+' || token[at] == '-')) ++at;
  while (at < token.size() && Digit(token[at])) { ++at; ++digits; }
  if (at < token.size() && token[at] == '.') {
    ++at;
    while (at < token.size() && Digit(token[at])) { ++at; ++digits; }
  }
  bool valid = digits != 0;
  if (at < token.size() && (token[at] == 'e' || token[at] == 'E')) {
    ++at;
    if (at < token.size() && (token[at] == '+' || token[at] == '-')) ++at;
    const auto start = at;
    while (at < token.size() && Digit(token[at])) ++at;
    valid = valid && at != start;
  }
  std::istringstream input(token);
  input.imbue(std::locale::classic());
  double value = 0;
  input >> value;
  if (!valid || at != token.size() || !input || !input.eof() || !std::isfinite(value))
    RejectQsim("QSIM_PARAMETER", op.source_line, "expected finite decimal radians: " + token, &op);
  return value;
}
struct GateSpec { const char* name; std::size_t arity; std::size_t parameters; };
const std::map<std::string, GateSpec> kGates{
    {"id1", {"I2",1,0}}, {"h", {"H",1,0}}, {"x", {"X",1,0}},
    {"y", {"Y",1,0}}, {"z", {"Z",1,0}}, {"s", {"S",1,0}}, {"t", {"T",1,0}},
    {"x_1_2", {"explicit_2x2",1,0}}, {"y_1_2", {"explicit_2x2",1,0}},
    {"hz_1_2", {"explicit_2x2",1,0}}, {"rx", {"Rx",1,1}},
    {"ry", {"Ry",1,1}}, {"rz", {"Rz",1,1}}, {"rxy", {"Rn",1,2}},
    {"id2", {"I4",2,0}}, {"cz", {"CZ",2,0}}, {"cnot", {"CNOT",2,0}},
    {"is", {"iSWAP",2,0}}, {"fs", {"fSim",2,2}}};

GateDefinition Definition(const std::vector<std::string>& tokens,
                          const GateSpec& spec, const QsimOperation& op) {
  GateDefinition gate;
  gate.name = spec.name;
  if (spec.parameters) gate.theta = Parameter(tokens[2 + spec.arity], op);
  if (spec.parameters == 2) gate.phi = Parameter(tokens[3 + spec.arity], op);
  if (op.token == "rxy") {
    gate.axis = std::array<double,3>{std::cos(*gate.theta), std::sin(*gate.theta), 0.};
    gate.theta = *gate.phi;
    gate.phi.reset();
  }
  // qsim's square roots include exp(i*pi/4). SAM's sqrtX/Y/W are rotations
  // without that phase. Use exact qsim entries in SAM input-major storage.
  if (op.token == "x_1_2")
    gate.matrix2 = Matrix2{Complex{.5,.5}, Complex{.5,-.5}, Complex{.5,-.5}, Complex{.5,.5}};
  if (op.token == "y_1_2")
    gate.matrix2 = Matrix2{Complex{.5,.5}, Complex{.5,.5}, Complex{-.5,-.5}, Complex{.5,.5}};
  if (op.token == "hz_1_2")
    gate.matrix2 = Matrix2{Complex{.5,.5}, Complex{std::sqrt(.5),0}, Complex{0,-std::sqrt(.5)}, Complex{.5,.5}};
  return gate;
}
}  // namespace

std::vector<QsimOperation> ParseQsimText(const std::string& text,
    std::size_t expected_sites, const std::vector<std::size_t>& source_to_sam) {
  if (text.size() > kMaxQsimTextBytes)
    RejectQsim("QSIM_TEXT_LIMIT", 0, "text exceeds 16 MiB");
  if (expected_sites == 0 || expected_sites > kMaxTopologySites)
    RejectQsim("QSIM_SITE_COUNT", 0, "invalid expected site count");
  if (!source_to_sam.empty()) {
    if (source_to_sam.size() != expected_sites)
      RejectQsim("QSIM_SITE_MAPPING",0,"mapping size disagrees with topology");
    std::vector<bool> seen(expected_sites,false);
    for (const auto site : source_to_sam) {
      if (site >= expected_sites || seen[site])
        RejectQsim("QSIM_SITE_MAPPING",0,"mapping must be a bijection");
      seen[site] = true;
    }
  }
  std::istringstream input(text);
  input.imbue(std::locale::classic());
  std::string line;
  std::size_t number = 0;
  bool header = false;
  std::vector<std::optional<std::uint64_t>> last(expected_sites);
  std::vector<QsimOperation> result;
  while (std::getline(input, line)) {
    ++number;
    if (number == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
    const auto comment = line.find('#');
    if (comment != std::string::npos) line.resize(comment);
    std::istringstream fields(line);
    fields.imbue(std::locale::classic());
    std::vector<std::string> tokens;
    std::string token;
    while (fields >> token) {
      tokens.push_back(token);
      if (tokens.size() > 6) RejectQsim("QSIM_ARITY", number, "too many fields");
    }
    if (tokens.empty()) continue;
    if (!header) {
      if (tokens.size() != 1) RejectQsim("QSIM_HEADER", number, "header requires exactly one site count");
      if (Integer(tokens[0], number) != expected_sites)
        RejectQsim("QSIM_SITE_COUNT", number, "header disagrees with topology (expected " + std::to_string(expected_sites) + ")");
      header = true;
      continue;
    }
    if (tokens.size() < 2) RejectQsim("QSIM_ARITY", number, "missing time or gate token");
    QsimOperation op;
    op.source_line = number;
    op.token = tokens[1];
    op.time = Integer(tokens[0], number);
    const auto found = kGates.find(op.token);
    if (found == kGates.end()) RejectQsim("QSIM_UNSUPPORTED_GATE", number, "gate is outside sam.qsim.v1 whitelist", &op);
    const auto spec = found->second;
    if (tokens.size() != 2 + spec.arity + spec.parameters)
      RejectQsim("QSIM_ARITY", number, "wrong qubit/parameter count", &op);
    for (std::size_t j = 0; j < spec.arity; ++j) {
      const auto site = Integer(tokens[2+j], number, &op);
      if (site >= expected_sites) RejectQsim("QSIM_SITE_RANGE", number, "site " + std::to_string(site) + " is out of range", &op);
      op.sites.push_back(static_cast<std::size_t>(site));
    }
    if (!source_to_sam.empty()) {
      op.original_sites = op.sites;
      for (auto& site : op.sites) site = source_to_sam[site];
    }
    if (spec.arity == 2 && op.sites[0] == op.sites[1])
      RejectQsim("QSIM_SELF_EDGE", number, "two-site endpoints must differ", &op);
    for (std::size_t j = 0; j < op.sites.size(); ++j) {
      const auto site = op.sites[j];
      const auto source_site = op.original_sites.empty() ? site : op.original_sites[j];
      if (last[site] && *last[site] == op.time)
        RejectQsim("QSIM_SITE_CONFLICT", number, "site " + std::to_string(source_site) + " already occupied at this time", &op);
      if (last[site] && *last[site] > op.time)
        RejectQsim("QSIM_TIME_ORDER", number, "time decreases on site " + std::to_string(source_site), &op);
      last[site] = op.time;
    }
    op.gate = Definition(tokens, spec, op);
    if (result.size() == kMaxQsimGateRecords)
      RejectQsim("QSIM_GATE_LIMIT", number, "input gate count exceeds limit", &op);
    result.push_back(std::move(op));
  }
  if (!header) RejectQsim("QSIM_HEADER", 0, "missing site count");
  return result;
}
}  // namespace sam
