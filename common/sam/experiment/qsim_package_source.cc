#include "experiment/qsim_package_source.h"
#include "experiment/python_qubit_order.h"
#include "experiment/qsim_text_parser.h"
#include "contracts/sha256.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace sam {
namespace {
using nlohmann::ordered_json;
void Fields(const ordered_json& object, const std::set<std::string>& required,
            const std::set<std::string>& optional, const std::string& context) {
  if (!object.is_object()) throw std::invalid_argument(context + " must be an object");
  for (auto it = object.begin(); it != object.end(); ++it)
    if (!required.count(it.key()) && !optional.count(it.key()))
      throw std::invalid_argument(context + " unknown field " + it.key());
  for (const auto& key : required)
    if (!object.contains(key)) throw std::invalid_argument(context + " missing field " + key);
}
std::size_t Size(const ordered_json& value, const std::string& key) {
  if ((!value.is_number_integer() && !value.is_number_unsigned()) ||
      (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>() < 0))
    throw std::invalid_argument("qsim_package topology " + key + " must be an unsigned integer");
  const auto n = value.get<std::uint64_t>();
  if (n > kMaxQsimInteger || n > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("qsim_package topology " + key + " is out of range");
  return static_cast<std::size_t>(n);
}
struct Member { const std::string& name; const std::string& text; };
Member File(const ordered_json& value, const std::string& suffix, std::size_t& total) {
  Fields(value,{"name","text"},{},"qsim_package member");
  if (!value.at("name").is_string() || !value.at("text").is_string())
    throw std::invalid_argument("qsim_package member name and text must be strings");
  const auto& name = value.at("name").get_ref<const std::string&>();
  const auto& text = value.at("text").get_ref<const std::string&>();
  bool valid = name.size() > suffix.size() && name.size() <= 255 &&
               name.compare(name.size()-suffix.size(),suffix.size(),suffix) == 0;
  for (const unsigned char c : name)
    valid = valid && c >= 32 && c != 127 && c != '/' && c != '\\' && c != ':';
  if (!valid) RejectQsim("QSIM_PACKAGE_MEMBER",0,"expected basename ending in " + suffix);
  if (text.size() > kMaxQsimTextBytes || text.size() > 2*kMaxQsimTextBytes-total)
    RejectQsim("QSIM_PACKAGE_LIMIT",0,"member exceeds 16 MiB or package exceeds 32 MiB");
  total += text.size();
  return {name,text};
}
ordered_json FileReceipt(const Member& file, const std::string& role) {
  return {{"name",file.name}, {"role",role}, {"utf8_bytes",file.text.size()},
      {"sha256",Sha256Hex(ComputeSha256(
          reinterpret_cast<const std::uint8_t*>(file.text.data()),file.text.size()))}};
}
}  // namespace
CompiledQsimSource CompileQsimPackage(const ordered_json& document) {
  Fields(document,{"schema","topology","qsim","qubit_order"},{"qasm"},"qsim_package");
  if (!document.at("schema").is_string() || document.at("schema") != kQsimPackageSchema)
    throw std::invalid_argument("qsim_package schema must be sam.qsim_package.v1");
  std::size_t total = 0;
  const auto qsim = File(document.at("qsim"),".qsim",total);
  const auto python = File(document.at("qubit_order"),".py",total);
  ordered_json files{{"qsim",FileReceipt(qsim,"execution")},
                     {"qubit_order",FileReceipt(python,"static_coordinates")}};
  if (document.contains("qasm"))
    files["qasm"] = FileReceipt(File(document.at("qasm"),".qasm",total),"opaque_attachment");

  const auto& geometry = document.at("topology");
  Fields(geometry,{"tall_height","width","trim_rightmost_bottom"},{},"qsim_package topology");
  const auto height = Size(geometry.at("tall_height"),"tall_height");
  const auto width = Size(geometry.at("width"),"width");
  const auto trim = Size(geometry.at("trim_rightmost_bottom"),"trim_rightmost_bottom");
  const auto count = CheckedAlternatingGridGeometry(height,width,trim).active_site_count;
  std::vector<PythonQubitCoordinate> coordinates;
  try { coordinates = ParsePythonQubitOrder(python.text,count); }
  catch (const std::invalid_argument& e) {
    throw std::invalid_argument("member=" + python.name + " " + e.what());
  }
  const auto origin_row = std::min_element(coordinates.begin(),coordinates.end(),
      [](const auto& a, const auto& b) { return a.row < b.row; })->row;
  const auto origin_column = std::min_element(coordinates.begin(),coordinates.end(),
      [](const auto& a, const auto& b) { return a.column < b.column; })->column;
  const auto topology = BuildTrimmedAlternatingGridTopology(height,width,trim);
  std::map<std::pair<std::int64_t,std::int64_t>,std::size_t> canonical;
  for (const auto& site : topology.coordinates)
    canonical.emplace(std::make_pair(static_cast<std::int64_t>(site.row),
                                    static_cast<std::int64_t>(site.column)),site.site);
  std::vector<std::size_t> mapping;
  std::vector<bool> seen(count,false);
  for (const auto& coordinate : coordinates) {
    const auto found = canonical.find({coordinate.row-origin_row,coordinate.column-origin_column});
    if (found == canonical.end() || seen[found->second])
      RejectQsim("QSIM_PACKAGE_GEOMETRY",coordinate.source_line,
          "member=" + python.name + " source_site=" + std::to_string(mapping.size()) +
          " coordinate is duplicate or absent from the declared SAM network after translation");
    seen[found->second] = true;
    mapping.push_back(found->second);
  }
  ordered_json source{{"schema",kQsimSourceSchema}, {"topology",geometry}, {"text",qsim.text}};
  CompiledQsimSource result;
  try { result = CompileQsimSource(source,mapping); }
  catch (const std::invalid_argument& e) {
    throw std::invalid_argument("member=" + qsim.name + " " + e.what());
  }
  result.import_receipt["package"] = {{"schema",kQsimPackageSchema},
      {"files",std::move(files)}, {"coordinate_rule","sam-row-column-translation-only"},
      {"origin_row",origin_row}, {"origin_column",origin_column},
      {"source_to_sam",mapping}, {"python_execution",false},
      {"qasm_semantics",document.contains("qasm") ? "opaque_attachment_unvalidated" : "absent"}};
  return result;
}
}  // namespace sam
