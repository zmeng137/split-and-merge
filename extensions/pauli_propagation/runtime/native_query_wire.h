#ifndef SAM_MPO_MEASUREMENT_NATIVE_QUERY_WIRE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_QUERY_WIRE_H_
#include "native_operator_io.h"
#include "json.hpp"
#include <climits>

namespace sam::mpo_measurement::query_input {
using Json=nlohmann::ordered_json;
inline void Require(bool ok,const char* why){if(!ok)throw local::LocalInputError(why);}
inline bool IsBinary(const Json& task){
  if(!task.contains("format")||task.at("format")=="sam.spin_pauli_mpo.v1")return false;
  Require(task.at("format")=="sam.mpo.physical_binding.v1","unknown MPO query format");return true;
}
inline MpoQuery DecodePauli(std::string_view bytes,const std::string& pin){
  if(!pin.empty())Require(artifact::HashBytes(bytes)==ParseSha256Hex(pin),"development input SHA-256 differs");
  const auto doc=Json::parse(bytes);
  Require(doc.at("schema")=="sam.spin_pauli_mpo.v1","operator schema differs");
  MpoQuery q;
  for(const auto& spin:doc.at("spins"))q.spins.push_back({spin.at("left_dim").get<std::size_t>(),
        spin.at("right_dim").get<std::size_t>(),spin.at("coefficients").get<std::vector<double>>()});
  return q;
}
inline std::size_t Count(const Json& v){
  Require(v.is_number_unsigned()&&v.get<std::uint64_t>()<=INT64_MAX,"invalid physical query integer");
  return v.get<std::size_t>();
}
inline const std::string& String(const Json& v){return v.get_ref<const std::string&>();}
struct BinaryCommand {
  std::optional<local::MemoryReservation> lease;
  artifact::LogicalRequest request;
  std::filesystem::path base;
  std::string path;
  Sha256Digest pin;
  artifact::ReaderLimits limits;
};
// The caller already owns the authenticated command DOM. No expected field is
// read from the binding. Admit typed command construction before copying arrays.
inline BinaryCommand Command(const Json& task,const std::shared_ptr<local::MemoryLedger>& ledger){
  const auto& limits=task.at("limits");
  const artifact::ReaderLimits caps{{Count(limits.at("wire_bytes")),Count(limits.at("metadata_bytes"))},
                                   Count(limits.at("workspace_bytes"))};
  const auto& e=task.at("expected");
  const auto& order=e.at("physical_order");
  const auto& id=String(e.at("query_id"));
  const auto& base=String(task.at("artifact_base"));
  const auto& path=String(task.at("path"));
  Require(e.is_object()&&e.size()==11&&order.is_array()&&!order.empty()&&order.size()<=INT_MAX&&
     caps.metadata.wire_bytes&&caps.metadata.metadata_bytes&&caps.workspace_bytes,"invalid binary query command");
  const auto bytes=local::CheckedAdd({sizeof(BinaryCommand),4096,local::CheckedMultiply({24,base.size()}),
    local::CheckedMultiply({16,path.size()}),local::CheckedMultiply({4,id.size()}),
    local::CheckedMultiply({2,sizeof(std::size_t),order.size()})});
  if(bytes>caps.metadata.metadata_bytes)throw local::ResourceLimit("binary query authority exceeds metadata budget");
  BinaryCommand cmd{};
  cmd.lease.emplace(ledger->ReserveResident(bytes));
  cmd.base=std::filesystem::u8path(base);cmd.path=path;cmd.limits=caps;
  cmd.pin=artifact::Digest(String(task.at("sha256")));
  auto& r=cmd.request;
  const auto digest=[&](const char* key){return artifact::Digest(String(e.at(key)));};
  r.identity={digest("program_sha256"),digest("prefix_sha256"),digest("seed_sha256"),
              digest("compression_sha256"),digest("generation_sha256")};
  r.physical=digest("physical_sha256");r.source_operation=Count(e.at("source_operation"));
  r.source_step=Count(e.at("source_step"));r.target_step=Count(e.at("target_step"));r.query_id=id;
  r.physical_order.reserve(order.size());
  for(const auto& site:order)r.physical_order.push_back(Count(site));
  return cmd;
}
}
#endif
