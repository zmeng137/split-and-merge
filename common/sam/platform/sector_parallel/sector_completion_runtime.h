#pragma once
#include "sector_completion_plan.h"
#include "sector_completion_policy.h"

namespace sector_parallel {
struct CompletionTopology {
  const ScalapackNativeGemm* parent=nullptr;
  const void* identity=nullptr;
  std::optional<sam::local::MemoryReservation> lease;
  std::vector<S> node_by_rank,rank_total_bytes;
};
inline bool CompletionTopologyReusable(const ScalapackNativeGemm& world,
    const sam::platform::detail::NativeZnSectorExecutionContext* context){
  if(!context||!context->completion_topology)return false;
  const auto& cached=*std::static_pointer_cast<CompletionTopology>(context->completion_topology);
  return cached.parent==&world&&cached.identity==world.grid_identity();
}

// Only fixed topology and hard ceilings are cached. Live allocations continue
// to be admitted by each unchanged ledger on every numerical path.
inline std::shared_ptr<CompletionTopology> PrepareCompletionTopology(
    const ScalapackNativeGemm& world,
    sam::platform::detail::NativeZnSectorExecutionContext* context){
  const auto comm=world.borrowed_communicator();
  auto cached=context&&context->completion_topology?
      std::static_pointer_cast<CompletionTopology>(context->completion_topology):nullptr;
  // Reuse was included in Dispatch's existing configuration agreement.
  const bool reuse=CompletionTopologyReusable(world,context);
  if(reuse)return cached;
  std::shared_ptr<CompletionTopology> out;
  std::vector<std::uint64_t> gathered;
  std::array<char,MPI_MAX_PROCESSOR_NAME> local_name{};
  std::vector<std::array<char,MPI_MAX_PROCESSOR_NAME>> names;
  std::optional<sam::local::MemoryReservation> scratch;
  S ceiling=0;
  OwnerPhase(comm,[&]{
    const auto headroom=world.ledger()->available_headroom();
    Check(headroom.available_total_bytes.has_value(),"completion placement requires a finite numerical ledger total cap");
    ceiling=sam::local::CheckedAdd({world.ledger()->resident_bytes(),world.ledger()->workspace_bytes(),*headroom.available_total_bytes});
    Check(ceiling&&ceiling<std::numeric_limits<S>::max(),"completion ledger total cap must be positive and finite");
    out=std::make_shared<CompletionTopology>();out->parent=&world;out->identity=world.grid_identity();
    out->lease.emplace(world.ledger()->ReserveResident(sam::local::CheckedAdd({
        sizeof(CompletionTopology)+S{128},sam::local::CheckedMultiply({world.logical_size(),S{2},sizeof(S)})})));
    scratch.emplace(world.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({world.logical_size(),
        sizeof(std::uint64_t)+sizeof(local_name)})));
    out->node_by_rank.resize(world.logical_size());out->rank_total_bytes.resize(world.logical_size());
    gathered.resize(world.logical_size());names.resize(world.logical_size());
    int length=0;Mpi(MPI_Get_processor_name(local_name.data(),&length));
    Check(length>0&&length<MPI_MAX_PROCESSOR_NAME,"invalid MPI processor name");
  });
  // Gather full names before subgroup work. HMPI shared-domain discovery can
  // report asymmetric membership on this cluster after communicator changes.
  Mpi(MPI_Allgather(local_name.data(),MPI_MAX_PROCESSOR_NAME,MPI_CHAR,
      names.data(),MPI_MAX_PROCESSOR_NAME,MPI_CHAR,comm));
  const std::uint64_t local_ceiling=ceiling;
  Mpi(MPI_Allgather(&local_ceiling,1,MPI_UINT64_T,gathered.data(),1,MPI_UINT64_T,comm));
  OwnerPhase(comm,[&]{
    for(S r=0;r<world.logical_size();++r){
      Check(gathered[r]<=std::numeric_limits<S>::max(),
            "completion topology metadata overflows local size type");
      Check(names[r].front()&&names[r].back()==0,"invalid gathered processor name");
      const auto first=std::find(names.begin(),names.begin()+r,names[r]);
      out->node_by_rank[r]=S(std::distance(names.begin(),first));
      out->rank_total_bytes[r]=S(gathered[r]);
    }
  });
  if(context)context->completion_topology=out;
  return out;
}
}  // namespace sector_parallel
