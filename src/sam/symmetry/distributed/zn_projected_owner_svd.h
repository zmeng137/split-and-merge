#pragma once
#include "symmetry/zn_projected_core_limits.h"
#include "core/local_errors.h"
#include "parallel/scalapack_native_factorization.h"
#include "symmetry/distributed/zn_projected_core_policy.h"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace sam::platform::experimental {
template<class F> inline void OwnerPhase(MPI_Comm comm,F&& fn) {
  std::exception_ptr error;try{fn();}catch(...){error=std::current_exception();}
  int bad=error?1:0,any=0;MPI_Allreduce(&bad,&any,1,MPI_INT,MPI_MAX,comm);
  if(any){if(error)std::rethrow_exception(error);throw std::runtime_error("projected owner phase failed on another rank");}
}
inline NativeGemmMatrixView AllocateCollective(const ScalapackNativeGemm& s,
    std::array<std::size_t,2> shape,std::size_t tile){
  NativeGemmMatrixView result;
  OwnerPhase(s.borrowed_communicator(),[&]{result=AllocateNativeSvdMatrix(s,shape,tile);});
  return result;
}
inline std::size_t OwnerLocalCount(std::size_t n,std::size_t process,std::size_t processes,std::size_t tile) {
  const auto blocks=n/tile;return (blocks/processes)*tile+(process<blocks%processes?tile:0)+(process==blocks%processes?n%tile:0);
}
struct ZnProjectedSubgroupMemory {
  std::size_t resident=0,workspace=0,operation_workspace=0;
  bool admitted=true;
};
// Query the actual child grid without allocating a projected matrix. The
// returned conservative peak includes the existing bounded transfer buffers,
// subgroup metadata and full economy factors required before compaction.
inline ZnProjectedSubgroupMemory QueryZnProjectedSubgroupMemory(const ScalapackNativeGemm& parent,
    std::size_t width,std::size_t keep,std::size_t tile,ZnProjectedCoreSettings policy,
    std::size_t workspace_limit=std::numeric_limits<std::size_t>::max()) {
  using S=std::size_t;using local::CheckedAdd;using local::CheckedMultiply;
  const auto comm=parent.borrowed_communicator();
  policy=policy.Resolved(width,parent.grid());
  S count=0;std::array<S,2> grid{};
  OwnerPhase(comm,[&]{
    count=policy.CoreRanks(width,parent.logical_size());grid=policy.CoreGrid(width,parent.grid());
    if(!policy.ranks||!local::ZnProjectedCoreShapeFits(width,tile,grid,true))
      throw std::invalid_argument("projected subgroup workspace query has invalid geometry");
  });
  struct Runtime {
    std::optional<local::MemoryReservation> order_lease;
    std::vector<S> order;
    MPI_Comm child=MPI_COMM_NULL;
    std::optional<MpiProviderAssemblyHandle<ScalapackNativeGemm>> assembly;
    std::optional<ScalapackNativeGemm> session;
    ~Runtime(){session.reset();assembly.reset();if(child!=MPI_COMM_NULL)MPI_Comm_free(&child);}
  } runtime;
  const bool member=parent.logical_rank()<count;
  OwnerPhase(comm,[&]{
    runtime.order_lease.emplace(parent.ledger()->ReserveWorkspace(CheckedMultiply({count,sizeof(S)})));
    runtime.order.resize(count);
    if(runtime.order.capacity()!=count)throw local::ResourceLimit("projected subgroup order exceeds reserved memory");
    std::iota(runtime.order.begin(),runtime.order.end(),S{0});
  });
  if(MPI_Comm_split(comm,member?0:MPI_UNDEFINED,int(parent.logical_rank()),&runtime.child)!=MPI_SUCCESS)
    throw local::InternalFault("projected subgroup query communicator failed");
  OwnerPhase(comm,[&]{if(member){
    runtime.assembly.emplace(BuildScalapackNativeGemmForAssembly(runtime.child,grid,runtime.order,
        parent.ledger(),parent.safety_reserve_bytes()));
    runtime.session.emplace(runtime.assembly->TakeBackend());
  }});
  ZnProjectedSubgroupMemory result;S route=0,solve=0,order_bytes=0;
  // Finish all rank-local checked geometry before any selected member enters
  // a child collective. Otherwise one failed member could wait on the parent
  // while its peers were already inside the child workspace query.
  OwnerPhase(comm,[&]{
    try{route=PlanNativeCoreRouteWorkspace(parent.logical_size(),workspace_limit).operation_bytes;}
    catch(const local::LocalInputError&){result.admitted=false;}
    order_bytes=CheckedMultiply({count,sizeof(S)});
    if(member){
      const auto& child=*runtime.session;
      const auto matrix=[&](S m,S n){return CheckedMultiply({std::max<S>(1,
          child.LocalLayout({m,n},tile).storage_elements),sizeof(ScalapackComplex128)});};
      result.resident=CheckedAdd({ScalapackNativeGemm::MetadataResidentBytes(count),
          CheckedMultiply({3,matrix(width,width)}),matrix(width,keep),matrix(keep,width),
          CheckedMultiply({width,sizeof(double)})});
    }
  });
  OwnerPhase(comm,[&]{if(member)
    solve=QueryNativeDistributedSquareSvdWorkspace(*runtime.session,width,tile);
  });
  OwnerPhase(comm,[&]{
    result.operation_workspace=std::max(route,solve);
    result.admitted=result.admitted&&result.operation_workspace<=workspace_limit;
    result.workspace=CheckedAdd({order_bytes,result.operation_workspace});
  });
  return result;
}
// Only the small projected square core is gathered. Original large physical
// matrices and all range iterations stay distributed on the parent group.
// Gatherv/Scatterv avoid all-to-all metadata and per-element wire coordinates.
inline NativeSvdResult ProjectedOwnerCore(const ScalapackNativeGemm& parent,
    const NativeGemmMatrixView& input,std::size_t keep,std::size_t workspace_limit) {
  using S=std::size_t;using N=ScalapackComplex128;
  const auto comm=parent.borrowed_communicator();const S ranks=parent.logical_size(),rank=parent.logical_rank(),tile=input.tile;
  const S m=input.shape[0],n=input.shape[1],k=std::min(m,n);
  if(m!=n||!local::ZnProjectedCoreShapeFits(m,tile,parent.grid(),false)||!keep||keep>k||
      input.origin!=std::array<S,2>{0,0}||input.shape!=input.global_shape)
    throw std::invalid_argument("owner core must be a bounded origin-zero square");
  const S count=local::CheckedMultiply({m,n}),square=local::CheckedMultiply({count,sizeof(N)});
  std::optional<local::MemoryReservation> metadata;
  std::vector<int> counts,offsets;
  OwnerPhase(comm,[&]{metadata.emplace(parent.ledger()->ReserveWorkspace(local::CheckedMultiply({2,ranks,sizeof(int)})));
    counts.resize(ranks);offsets.resize(ranks);});
  std::optional<local::MemoryReservation> packed_lease;
  std::vector<N> packed;
  std::optional<MpiProviderAssemblyHandle<ScalapackNativeGemm>> assembly;
  std::optional<ScalapackNativeGemm> owner;
  NativeGemmMatrixView gathered;NativeSvdResult local_result,result;
  OwnerPhase(comm,[&]{
    const S spectrum=local::CheckedMultiply({k,sizeof(double)});
    const auto local_bytes=[&](S rows,S cols){
      return local::CheckedMultiply({std::max<S>(1,parent.LocalLayout({rows,cols},tile).storage_elements),sizeof(N)});
    };
    const S output=local::CheckedAdd({spectrum,local_bytes(m,keep),local_bytes(keep,n)});
    const auto room=parent.ledger()->available_headroom();
    const S total=room.available_total_bytes.value_or(std::numeric_limits<S>::max());
    if(output>room.available_resident_bytes||output>total)
      throw local::ResourceLimit("projected owner output exceeds live memory");
    if(rank==0){
      const S lapack=QueryNativeSingletonSquareSvdWorkspace(m);
      if(square>workspace_limit||lapack>workspace_limit)
        throw local::ResourceLimit("projected owner pack or LAPACK exceeds frozen workspace");
      const S metadata_bytes=ScalapackNativeGemm::MetadataResidentBytes(1);
      const S prefix=local::CheckedMultiply({m,keep,sizeof(N)});
      const S resident=local::CheckedAdd({metadata_bytes,spectrum,local::CheckedMultiply({3,square})});
      const S workspace=local::CheckedAdd({square,lapack,parent.safety_reserve_bytes()});
      const S compact_extra=(keep<k)?prefix:0;
      const S compact_resident=local::CheckedAdd({resident,compact_extra});
      const S scatter=local::CheckedAdd({metadata_bytes,output,spectrum,local::CheckedMultiply({2,prefix})});
      const S peak=std::max({local::CheckedAdd({resident,workspace}),
          local::CheckedAdd({compact_resident,workspace-lapack}),local::CheckedAdd({scatter,square})});
      if(std::max(compact_resident,scatter)>room.available_resident_bytes||
          workspace>room.available_workspace_bytes||peak>total)
        throw local::ResourceLimit("projected owner factors and workspace exceed live memory");
      packed_lease.emplace(parent.ledger()->ReserveWorkspace(square));packed.resize(count);
      assembly.emplace(BuildScalapackNativeGemmForAssembly(MPI_COMM_SELF,{1,1},{0},parent.ledger(),parent.safety_reserve_bytes()));
      owner.emplace(assembly->TakeBackend());gathered=AllocateNativeSvdMatrix(*owner,{m,n},tile);
    }
  });
  const auto geometry=[&](S rows,S columns){
    for(S slot=0;slot<ranks;++slot){
      const S pr=slot/parent.grid()[1],pc=slot%parent.grid()[1],peer=parent.rank_order()[slot];
      counts[peer]=static_cast<int>(OwnerLocalCount(rows,pr,parent.grid()[0],tile)*OwnerLocalCount(columns,pc,parent.grid()[1],tile));
    }
    int at=0;for(S r=0;r<ranks;++r){offsets[r]=at;at+=counts[r];}
  };
  const auto transfer_root=[&](const NativeGemmMatrixView& matrix,bool packing) {
    for(S slot=0;slot<ranks;++slot){
      const S pr=slot/parent.grid()[1],pc=slot%parent.grid()[1],peer=parent.rank_order()[slot];
      const S rows=OwnerLocalCount(matrix.shape[0],pr,parent.grid()[0],tile),cols=OwnerLocalCount(matrix.shape[1],pc,parent.grid()[1],tile);
      for(S j=0;j<cols;++j)for(S i=0;i<rows;++i){
        const S gi=(i/tile*parent.grid()[0]+pr)*tile+i%tile;
        const S gj=(j/tile*parent.grid()[1]+pc)*tile+j%tile;
        auto& value=packed[offsets[peer]+j*rows+i];
        auto& full=matrix.data[gj*matrix.leading_dimension+gi];
        if(packing)value=full;else full=value;
      }
    }
  };
  geometry(m,n);const auto local_layout=parent.LocalLayout(input.global_shape,tile);
  OwnerPhase(comm,[&]{if(counts[rank]&&input.leading_dimension!=local_layout.local_rows)throw std::runtime_error("owner gather requires compact local columns");});
  MPI_Datatype type;MPI_Type_contiguous(2,MPI_DOUBLE,&type);MPI_Type_commit(&type);N dummy{};
  MPI_Gatherv(input.data?input.data:&dummy,counts[rank],type,rank==0?packed.data():nullptr,counts.data(),offsets.data(),type,0,comm);
  OwnerPhase(comm,[&]{if(rank==0){transfer_root(gathered,false);local_result=FactorizeNativeSingletonLapack(*owner,gathered,keep,workspace_limit);gathered={};}});
  OwnerPhase(comm,[&]{result.spectrum_lease=std::make_shared<local::MemoryReservation>(parent.ledger()->ReserveResident(k*sizeof(double)));
    result.singular_values.resize(k);if(rank==0)result.singular_values=local_result.singular_values;});
  MPI_Bcast(result.singular_values.data(),static_cast<int>(k),MPI_DOUBLE,0,comm);
  result.u=AllocateCollective(parent,{m,keep},tile);result.vh=AllocateCollective(parent,{keep,n},tile);
  for(int which=0;which<2;++which){
    auto& target=which?result.vh:result.u;geometry(target.shape[0],target.shape[1]);
    OwnerPhase(comm,[&]{if(rank==0)transfer_root(which?local_result.vh:local_result.u,true);});
    MPI_Scatterv(rank==0?packed.data():nullptr,counts.data(),offsets.data(),type,target.data?target.data:&dummy,counts[rank],type,0,comm);
  }
  MPI_Type_free(&type);local_result={};owner.reset();assembly.reset();return result;
}
inline NativeSvdResult ProjectedSvdFastAgreed(const ScalapackNativeGemm& s,const NativeGemmMatrixView& b,
    std::size_t keep,std::size_t workspace_limit,std::size_t physical_rows,ZnProjectedCoreSettings policy) {
  const auto width=b.shape[0],ranks=s.logical_size();
  policy=policy.Resolved(width,s.grid());
  bool group=false;std::size_t core_ranks=1;std::array<std::size_t,2> core_grid{1,1};
  OwnerPhase(s.borrowed_communicator(),[&]{
    core_ranks=policy.CoreRanks(width,ranks);group=core_ranks>1;core_grid=policy.CoreGrid(width,s.grid());
    if(!keep||keep>width||width>b.shape[1]||!local::ZnQrLqShapeFits(width,b.shape[1],b.tile,s.grid())||
        !local::ZnProjectedCoreShapeFits(width,b.tile,group?core_grid:s.grid(),group))
      throw std::invalid_argument("projected core shape, workspace indices or retained prefix exceed backend limits");
  });
  auto orth=FactorizeScalapackNativeOrthogonalConsuming(s,b,NativeOrthogonalization::kLq,workspace_limit);
  const double begin=policy.trace?MPI_Wtime():0;
  NativeSvdResult core;
  if(policy.ranks){
    NativeCoreSvdLayout layout;layout.ranks=core_ranks;layout.grid=core_grid;layout.tile=b.tile;
    // Existing bounded routes keep the physical matrix on the parent and
    // coordinate failures before/after the selected ranks enter PZGESVD.
    core=FactorizeScalapackNativeBalancedSvdConsuming(s,orth.triangular,keep,workspace_limit,&layout);
  }else core=group?FactorizeScalapackNativeSvdConsuming(s,orth.triangular,keep,workspace_limit):
      ProjectedOwnerCore(s,orth.triangular,keep,workspace_limit);
  if(policy.trace){
    const double elapsed=MPI_Wtime()-begin;
    double maximum=0;
    if(MPI_Reduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,0,s.borrowed_communicator())!=MPI_SUCCESS)
      throw std::runtime_error("projected core timing reduction failed");
    if(!s.logical_rank()){
      const char* reason=policy.ranks?"subgroup":group?"group":!policy.group?"owner":ranks==1?"singleton":"width_lt_ranks";
      const auto grid=s.grid();
      std::fprintf(stderr,"[sam.zn_projected_core] mode=%s solver=%s reason=%s m=%zu n=%zu width=%zu keep=%zu parent_ranks=%zu parent_grid=%zux%zu core_ranks=%zu core_grid=%zux%zu tile=%zu seconds=%.12g\n",
          policy.group?"group":"owner",group?"PZGESVD":"ZGESDD",reason,physical_rows,b.shape[1],
          width,keep,ranks,grid[0],grid[1],core_ranks,core_grid[0],core_grid[1],b.tile,maximum);
      std::fflush(stderr);
    }
  }
  orth.triangular={};
  auto vh=AllocateCollective(s,{keep,b.shape[1]},b.tile);
  s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},core.vh,orth.q,{0,0},vh);
  core.vh=std::move(vh);return core;
}
inline NativeSvdResult ProjectedSvdFast(const ScalapackNativeGemm& s,const NativeGemmMatrixView& b,
    std::size_t keep,std::size_t workspace_limit) {
  return ProjectedSvdFastAgreed(s,b,keep,workspace_limit,b.shape[0],
      ReadZnProjectedCoreSettings(s.borrowed_communicator()));
}
} // namespace sam::platform::experimental
