#include "native_query_input.h"
#include "native_query_wire.h"
#include "native_operator_source.h"
#if !defined(SAM_MPO_LIVE_PRODUCT)
#include "io/sam_collective_file_io.h"
#endif
#include "mps/native/mpi_native_tensor_runtime.h"

namespace sam::mpo_measurement {
MpoQuery ReadPhysicalQuery(const platform::ScalapackNativeGemm& s,const nlohmann::ordered_json& task){
  std::optional<query_input::BinaryCommand> cmd;
  PhysicalSourceLocalPhase(s,[&]{
    query_input::Require(query_input::IsBinary(task),"live measurement requires a physical binding");
    cmd.emplace(query_input::Command(task,s.ledger()));
  });
  return {{},artifact::OpenPhysicalOperator(s,cmd->base,cmd->path,cmd->pin,cmd->request,cmd->limits,std::move(cmd->lease))};
}
#if !defined(SAM_MPO_LIVE_PRODUCT)
MpoQuery ReadQuery(const platform::ScalapackNativeGemm& s,const nlohmann::ordered_json& task){
  const auto comm=s.borrowed_communicator();
  int binary=0;
  PhysicalSourceLocalPhase(s,[&]{binary=query_input::IsBinary(task);});
  platform::native_runtime::Agree(comm,binary);
  if(binary)return ReadPhysicalQuery(s,task);
  std::string path,pin;
  PhysicalSourceLocalPhase(s,[&]{path=task.at("path").get<std::string>();pin=task.at("sha256").get<std::string>();});
  const auto bytes=app::ReadAgreedProductBytes(comm,path,nullptr,64u<<20);
  MpoQuery result;
  PhysicalSourceLocalPhase(s,[&]{
    result=query_input::DecodePauli({reinterpret_cast<const char*>(bytes.data()),bytes.size()},pin);
  });
  return result;
}
#endif
}
