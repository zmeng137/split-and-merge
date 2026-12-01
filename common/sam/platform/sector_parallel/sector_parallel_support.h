#pragma once
#include "precision_compare.h"
#include "sector_group_plan.h"
#include "platform/mpi_native_tensor_runtime.h"
#include "symmetry/zn_tensor_layout.h"
#include <algorithm>
#include <type_traits>

namespace sector_parallel {
using namespace precision_check;
using namespace sam::platform::experimental;

inline std::array<S,2> Grid(S ranks){
 S rows=static_cast<S>(std::sqrt(double(ranks)));
 while(ranks%rows)--rows;
 return {rows,ranks/rows};
}
inline S LocalCount(S n,S tile,S process,S processes){
 const S blocks=n/tile;
 return (blocks/processes)*tile+(process<blocks%processes?tile:0)+(process==blocks%processes?n%tile:0);
}
struct Packet {std::uint64_t offset;ScalapackComplex128 value;};
static_assert(sizeof(Packet)==24,"redistribution packet ABI changed");

// All world members participate. Only source/destination members have views.
// Explicit world-rank mapping avoids assuming that separate BLACS contexts
// share a process-number universe. The actual transfer is timed, not hidden.
inline void Redistribute(const ScalapackNativeGemm& world,
 const ScalapackNativeGemm* source,const NativeGemmMatrixView* a,
 std::array<S,2> shape,S tile,std::array<S,2> target_grid,S first_rank,
 NativeGemmMatrixView* target,bool to_parent=false,sam::platform::NativeTensorStatistics* statistics=nullptr){
 const auto comm=world.borrowed_communicator();const S size=world.logical_size();
 std::vector<int> counts,received,offsets,incoming,cursor;
 std::vector<Packet> send,recv;
 std::optional<sam::local::MemoryReservation> metadata,storage;
 const auto visit=[&](auto callback){
  if(!a)return;
  Check(source&&a->origin==std::array<S,2>{0,0}&&a->shape==shape,"redistribution source mismatch");
  auto l=source->LocalLayout(a->global_shape,tile);
  for(S j=0;j<l.local_columns;++j){
   const S col=GlobalIndex(j,l.process_column,source->grid()[1],tile);
   const S pc=(col/tile)%target_grid[1],lc=(col/(tile*target_grid[1]))*tile+col%tile;
   for(S i=0;i<l.local_rows;++i){
    const S row=GlobalIndex(i,l.process_row,source->grid()[0],tile);
    const S pr=(row/tile)%target_grid[0],lr=(row/(tile*target_grid[0]))*tile+row%tile;
    const S slot=pr*target_grid[1]+pc;
    const S rank=to_parent?world.rank_order()[slot]:first_rank+slot;
    Check(rank<size,"redistribution rank out of range");
    callback(rank,lc*std::max<S>(1,LocalCount(shape[0],tile,pr,target_grid[0]))+lr,a->data[j*a->leading_dimension+i]);
   }
  }
 };
 OwnerPhase(comm,[&]{metadata.emplace(world.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({size,S{5},sizeof(int)})));counts.resize(size);received.resize(size);offsets.resize(size);incoming.resize(size);visit([&](S rank,S,ScalapackComplex128){Check(counts[rank]<INT_MAX,"packet count overflow");++counts[rank];});});
 {
  const sam::platform::native_runtime::Measure timer(statistics?&statistics->redistribution_counts_exchange_seconds:nullptr);
  Mpi(MPI_Alltoall(counts.data(),1,MPI_INT,received.data(),1,MPI_INT,comm));
  if(statistics)++statistics->redistribution_counts_exchange_calls;
 }
 OwnerPhase(comm,[&]{
  S ns=0,nr=0;
  for(S r=0;r<size;++r){Check(ns<=INT_MAX&&nr<=INT_MAX,"packet displacement overflow");offsets[r]=int(ns);incoming[r]=int(nr);ns+=counts[r];nr+=received[r];}
  Check(ns<=INT_MAX&&nr<=INT_MAX,"packet total overflow");
  storage.emplace(world.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({sam::local::CheckedAdd({ns,nr}),sizeof(Packet)})));
  send.resize(ns);recv.resize(nr);cursor=offsets;
  visit([&](S rank,S index,ScalapackComplex128 z){send[cursor[rank]++]={index,z};});
 });
 MPI_Datatype datatype;Mpi(MPI_Type_contiguous(int(sizeof(Packet)),MPI_BYTE,&datatype));Mpi(MPI_Type_commit(&datatype));
 Packet dummy{};
 {
  const sam::platform::native_runtime::Measure timer(statistics?&statistics->redistribution_payload_exchange_seconds:nullptr);
  Mpi(MPI_Alltoallv(send.empty()?&dummy:send.data(),counts.data(),offsets.data(),datatype,
    recv.empty()?&dummy:recv.data(),received.data(),incoming.data(),datatype,comm));
  if(statistics)++statistics->redistribution_payload_exchange_calls;
 }
 if(statistics){
  statistics->owner_exchange_detail_available=true;
  ++statistics->redistribution_frames;
  for(S peer=0;peer<size;++peer)if(peer!=world.logical_rank()){
   statistics->redistribution_wire_sent_bytes+=S(counts[peer])*sizeof(Packet);
   statistics->redistribution_wire_received_bytes+=S(received[peer])*sizeof(Packet);
  }
 }
 Mpi(MPI_Type_free(&datatype));
 OwnerPhase(comm,[&]{
  Check(target||recv.empty(),"received matrix on non-member");
  for(const auto& x:recv){Check(x.offset<target->storage_elements,"redistribution offset out of range");target->data[x.offset]=x.value;}
 });
}

struct Groups {
 const ScalapackNativeGemm& world;
 S count,id=0;
 MPI_Comm comm=MPI_COMM_NULL;
 std::optional<ScalapackNativeGemm> backend;
 const ScalapackNativeGemm* local=nullptr;
 std::optional<sam::local::MemoryReservation> metadata_lease,input_metadata_lease,planning_metadata_lease;
 std::vector<S> planning_key;
 std::vector<S> row_cache_workspace_limits;
 std::vector<S> starts,sizes,assignment;
 std::vector<long double> loads;
 bool cyclic_assignment=false;
 std::vector<std::array<S,2>> grids;
 std::vector<NativeGemmMatrixView> input;
 double input_transfer_seconds=0;
 sam::platform::NativeTensorStatistics input_statistics;
 sam::platform::NativeTensorRoutePlan input_route_plan;
 S input_route_budget=0,input_route_legacy_frame=4096;
 double input_route_planning_seconds=0;
 // Production callers coordinate allocation before constructing communicators.
 Groups(const ScalapackNativeGemm& s,const std::vector<sam::platform::detail::SectorGridWork>& work,
        sam::platform::detail::SectorGroupRequest request):world(s),count(0){Plan(work,request);}
 // Standalone historical Z7 prototype.
 Groups(const ScalapackNativeGemm& s,S n):world(s),count(0){
  OwnerPhase(s.borrowed_communicator(),[&]{
   auto scratch=s.ledger()->ReserveWorkspace(7*sizeof(sam::platform::detail::SectorGridWork));
   Plan(std::vector<sam::platform::detail::SectorGridWork>(7),{n,n>1});
  });
  OwnerPhase(s.borrowed_communicator(),[&]{Initialize();});
 }
 void Plan(const std::vector<sam::platform::detail::SectorGridWork>& work,
           sam::platform::detail::SectorGroupRequest request){
  const auto& s=world;
  const S active=std::count_if(work.begin(),work.end(),[](const auto& v){return v.rows&&v.columns;});
  count=sam::platform::detail::ResolveSectorGroupCount(work.size(),active,s.logical_size(),request);
  metadata_lease.emplace(s.ledger()->ReserveResident(sam::local::CheckedAdd({sizeof(Groups),
      sam::local::CheckedMultiply({count,3*sizeof(S)+sizeof(std::array<S,2>)+sizeof(long double)}),
      sam::local::CheckedMultiply({work.size(),sizeof(S)})})));
  auto scratch=s.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({
      sam::local::CheckedAdd({work.size(),count}),S{2},sizeof(S)+sizeof(long double)}));
  auto plan=sam::platform::detail::PlanSectorGroups(work,s.logical_size(),request);
  starts=std::move(plan.starts);sizes=std::move(plan.sizes);
  assignment=std::move(plan.assignment);loads=std::move(plan.loads);cyclic_assignment=request.legacy||request.node_ranks;
  grids.resize(count);row_cache_workspace_limits.assign(count,std::numeric_limits<S>::max());
  for(S g=0;g<count;++g){
   grids[g]=Grid(sizes[g]);
   if(s.logical_rank()>=starts[g]&&s.logical_rank()-starts[g]<sizes[g])id=g;
  }
 }
 S Group(S q)const{return assignment[q];}
 // Pure planning replacement, before any child communicator exists.
 void ReplacePlan(sam::platform::detail::SectorGroupPlan plan,
                  std::vector<std::array<S,2>> layouts){
  Check(comm==MPI_COMM_NULL&&!backend&&plan.sizes.size()==count&&layouts.size()==count,
        "cannot replace initialized sector topology");
  starts=std::move(plan.starts);sizes=std::move(plan.sizes);
  assignment=std::move(plan.assignment);loads=std::move(plan.loads);grids=std::move(layouts);
  cyclic_assignment=false;
  for(S g=0;g<count;++g)
    if(world.logical_rank()>=starts[g]&&world.logical_rank()-starts[g]<sizes[g])id=g;
 }
 // Called only after fresh planning/admission and unanimous topology agreement.
 // Keep the live communicator/backend addresses, replace every shape-dependent
 // plan vector together with the reservation that owns its allocation.
 void AdoptPlan(Groups& prepared)noexcept{
  starts.swap(prepared.starts);sizes.swap(prepared.sizes);grids.swap(prepared.grids);
  assignment.swap(prepared.assignment);loads.swap(prepared.loads);std::swap(cyclic_assignment,prepared.cyclic_assignment);
  metadata_lease.swap(prepared.metadata_lease);
  row_cache_workspace_limits.swap(prepared.row_cache_workspace_limits);
  planning_key.swap(prepared.planning_key);planning_metadata_lease.swap(prepared.planning_metadata_lease);
 }
 S ParentOwner(S group,S slot)const{return count==1?world.rank_order()[slot]:starts[group]+slot;}
 int Root(S q)const{return int(ParentOwner(Group(q),0));}
 void Initialize(){
  const auto& s=world;
  if(count==1){local=&s;grids[0]=s.grid();return;}
  Mpi(MPI_Comm_split(s.borrowed_communicator(),int(id),int(s.logical_rank()),&comm));
  std::vector<S> order;
  std::optional<sam::local::MemoryReservation> order_lease;
  OwnerPhase(comm,[&]{order_lease.emplace(s.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({sizes[id],sizeof(S)})));order.resize(sizes[id]);std::iota(order.begin(),order.end(),0);});
  auto assembly=BuildScalapackNativeGemmForAssembly(comm,grids[id],order,s.ledger(),s.safety_reserve_bytes());
  backend.emplace(assembly.TakeBackend());local=&*backend;
 }
 bool Owns(S q)const{return Group(q)==id;}
 void ClearInputs()noexcept{std::vector<NativeGemmMatrixView>().swap(input);input_metadata_lease.reset();}
 void Load(const std::vector<NativeGemmMatrixView>& original){
  input_statistics={};input_route_plan={};input_route_budget=0;input_route_planning_seconds=0;
  OwnerPhase(world.borrowed_communicator(),[&]{
   ClearInputs();input_metadata_lease.emplace(world.ledger()->ReserveResident(sam::local::CheckedMultiply({original.size(),sizeof(NativeGemmMatrixView)})));
   input.resize(original.size());if(count==1)input=original;
  });
  if(count==1)return;
  Mpi(MPI_Barrier(world.borrowed_communicator()));const double begin=MPI_Wtime();
  for(S q=0;q<original.size();++q){
   if(!original[q].shape[0]||!original[q].shape[1])continue;
   OwnerPhase(world.borrowed_communicator(),[&]{if(Owns(q))input[q]=AllocateCollective(*local,original[q].shape,original[q].tile);});
   const S g=Group(q);
   Redistribute(world,&world,&original[q],original[q].shape,original[q].tile,grids[g],starts[g],Owns(q)?&input[q]:nullptr,false,
       sam::platform::detail::ZnCommunicationProfileEnabled()?&input_statistics:nullptr);
  }
  const double elapsed=MPI_Wtime()-begin;Mpi(MPI_Allreduce(&elapsed,&input_transfer_seconds,1,MPI_DOUBLE,MPI_MAX,world.borrowed_communicator()));
 }
 void LoadSwapped(const std::vector<NativeGemmMatrixView>& original,const sam::symmetry::ZnTwoColumnLayout& layout,
                  S workspace_limit=0){
  input_statistics={};input_route_plan={};input_route_budget=0;input_route_planning_seconds=0;
  const auto all=world.borrowed_communicator();const S n=original.size();const auto grid=world.grid();
  S maximum=0;
  std::optional<sam::local::MemoryReservation> route_metadata;
  std::vector<S> source_prefix,target_prefix;
  std::vector<ScalapackLocalMatrixLayout> source_local,target_local;
  OwnerPhase(all,[&]{
   Check(n==layout.order()&&layout.first_physical()==layout.second_physical(),"fused swap physical spaces differ");
   ClearInputs();
   input_metadata_lease.emplace(world.ledger()->ReserveResident(sam::local::CheckedMultiply({n,sizeof(NativeGemmMatrixView)})));
   route_metadata.emplace(world.ledger()->ReserveWorkspace(sam::local::CheckedAdd({
       sam::local::CheckedMultiply({sam::local::CheckedAdd({n,S{1}}),2*sizeof(S)}),
       sam::local::CheckedMultiply({n,S{2},sizeof(ScalapackLocalMatrixLayout)})})));
   input.resize(n);source_local.resize(n);target_local.resize(n);source_prefix.resize(n+1);target_prefix.resize(n+1);
  });
  for(S q=0;q<n;++q){
   const bool active=original[q].shape[0]&&original[q].shape[1];
   OwnerPhase(all,[&]{
    const auto& sector=layout.sector(q);
    const auto expected=sector.rows&&sector.columns?std::array<S,2>{sector.rows,sector.columns}:std::array<S,2>{};
    Check(original[q].shape==expected,"fused swap layout mismatch");
    if(active)source_local[q]=world.LocalLayout(original[q].shape,original[q].tile);
    source_prefix[q+1]=sam::local::CheckedAdd({source_prefix[q],source_local[q].local_elements});
    if(active)maximum=sam::local::CheckedAdd({maximum,sam::local::CheckedMultiply({
        sam::platform::NativeTensorMaximumLocalExtent(original[q].shape[0],original[q].tile,grid[0]),
        sam::platform::NativeTensorMaximumLocalExtent(original[q].shape[1],original[q].tile,grid[1])})});
    target_prefix[q+1]=sam::local::CheckedAdd({target_prefix[q],
        sam::local::CheckedMultiply({original[q].shape[0],original[q].shape[1]})});
   });
   if(!active)continue;
   OwnerPhase(all,[&]{if(Owns(q))input[q]=AllocateCollective(*local,original[q].shape,original[q].tile);});
   OwnerPhase(all,[&]{
    if(Owns(q)){auto& a=input[q];const auto l=local->LocalLayout(a.shape,a.tile);target_local[q]=l;
     for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)a.data[i+a.leading_dimension*j]={std::numeric_limits<double>::quiet_NaN(),0};}
   });
  }
  const auto find=[&](const auto& prefix,S at){const S q=S(std::upper_bound(prefix.begin(),prefix.end(),at)-prefix.begin()-1);Check(q<n,"fused swap address invalid");return q;};
  Mpi(MPI_Barrier(all));const double begin=MPI_Wtime();
  // Source and fresh destination coexist. Admit ephemeral staging only from
  // the remaining live budget, using the tightest participant's headroom.
  // No assumed balanced receiver volume enters the payload schedule.
  std::uint64_t available=0,common_available=0;
  S fixed=0;
  OwnerPhase(all,[&]{
   const auto headroom=world.ledger()->available_headroom();
   S remaining=std::min(workspace_limit,headroom.available_workspace_bytes);
   if(headroom.available_total_bytes)remaining=std::min(remaining,*headroom.available_total_bytes);
   const S reserve=world.safety_reserve_bytes();
   available=remaining>reserve?remaining-reserve:0;
   const S receive_bytes=sam::local::CheckedMultiply({world.logical_size(),sizeof(sam::platform::native_runtime::Entry)});
   input_route_legacy_frame=std::min<S>(4096,S(INT_MAX)/receive_bytes);
   Check(input_route_legacy_frame,"fused swap participant count exceeds LP64 route range");
   fixed=sam::local::CheckedMultiply({world.logical_size(),S{28}});
  });
  Mpi(MPI_Allreduce(&available,&common_available,1,MPI_UINT64_T,MPI_MIN,all));
  input_route_budget=S(common_available);
  input_route_plan=sam::platform::PlanNativeTensorBatchRoute(input_route_legacy_frame,maximum,
      world.logical_size(),fixed,input_route_budget);
  input_route_planning_seconds=MPI_Wtime()-begin;
  const bool profile=sam::platform::detail::ZnCommunicationProfileEnabled();
  if(profile&&!world.logical_rank()){
   std::fprintf(stderr,"[sam.zn_group_input_route] stage=begin rank=0 batch=%d legacy_frame=%zu frame=%zu receive_capacity=%zu workspace_bytes=%zu admitted_bytes=%zu maximum_source_elements=%zu\n",
       int(input_route_plan.optimized),input_route_legacy_frame,input_route_plan.frame,input_route_plan.receive_capacity,
       input_route_plan.workspace_bytes,input_route_budget,maximum);std::fflush(stderr);
  }
  sam::platform::native_runtime::Route(all,world.ledger(),source_prefix[n],input_route_legacy_frame,
   [&](S at){const S q=find(source_prefix,at),offset=at-source_prefix[q];const auto& a=original[q];const auto& l=source_local[q];
    const S i=offset%l.local_rows,j=offset/l.local_rows;
    auto c=layout.expand(q,GlobalIndex(i,l.process_row,grid[0],a.tile),GlobalIndex(j,l.process_column,grid[1],a.tile));
    std::swap(c.first_charge,c.second_charge);std::swap(c.first_index,c.second_index);const auto dst=layout.locate(c);
    const auto value=a.data[i+a.leading_dimension*j];Check(std::isfinite(value.real)&&std::isfinite(value.imag),"nonfinite fused swap input");
    return sam::platform::native_runtime::Entry{target_prefix[dst.charge]+dst.row+original[dst.charge].shape[0]*dst.column,value};
   },[&](S encoded){const S q=find(target_prefix,encoded),at=encoded-target_prefix[q],m=original[q].shape[0],tile=original[q].tile;
    const S group=Group(q);const auto g=grids[group];
    const S row=at%m,col=at/m,pr=row/tile%g[0],pc=col/tile%g[1];
    // Resolve the final local address once in the parallel sender mapping.
    // The charge prefix is kept as a tag; local storage is no larger than its
    // global sector interval. Receiver writes need not decode matrix geometry.
    if(input_route_plan.optimized){
     const S leading=std::max<S>(1,LocalCount(m,tile,pr,g[0]));
     const S lr=row/(tile*g[0])*tile+row%tile,lc=col/(tile*g[1])*tile+col%tile;
     encoded=target_prefix[q]+lr+leading*lc;
    }
    return std::pair<S,S>{ParentOwner(group,pr*g[1]+pc),encoded};
   },[&](S encoded,ScalapackComplex128 value){const S q=find(target_prefix,encoded),at=encoded-target_prefix[q];
    Check(Owns(q),"fused swap reached wrong sector group");auto& a=input[q];
    if(input_route_plan.optimized){
     Check(at<a.storage_elements,"fused swap local address out of range");
     auto& target=a.data[at];Check(std::isnan(target.real),"duplicate fused swap destination");target=value;return;
    }
    const auto g=local->grid();const S r=at%a.shape[0],c=at/a.shape[0],tile=a.tile;
    const auto& l=target_local[q];Check(r/tile%g[0]==l.process_row&&c/tile%g[1]==l.process_column,"fused swap wrong owner");
    auto& target=a.data[(r/(tile*g[0])*tile+r%tile)+a.leading_dimension*(c/(tile*g[1])*tile+c%tile)];
    Check(std::isnan(target.real),"duplicate fused swap destination");target=value;
   },profile?&input_statistics:nullptr,true,0,sam::platform::native_runtime::EmptyRoutePreparation{},input_route_plan,
      input_route_plan.optimized?sam::platform::native_runtime::RouteMapping::kIndependent:
                                 sam::platform::native_runtime::RouteMapping::kOrdered);
  OwnerPhase(all,[&]{for(S q=0;q<n;++q)if(Owns(q)&&input[q].shape[0]){const auto& a=input[q];const auto& l=target_local[q];
   for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){const auto v=a.data[i+a.leading_dimension*j];Check(std::isfinite(v.real)&&std::isfinite(v.imag),"incomplete fused swap output");}}});
  const double elapsed=MPI_Wtime()-begin;Mpi(MPI_Allreduce(&elapsed,&input_transfer_seconds,1,MPI_DOUBLE,MPI_MAX,all));
  if(profile&&!world.logical_rank()){
   std::fprintf(stderr,"[sam.zn_group_input_route] stage=complete rank=0 wall_max_seconds=%.12g rank0_count_calls=%llu rank0_payload_calls=%llu\n",
       input_transfer_seconds,(unsigned long long)input_statistics.redistribution_counts_exchange_calls,
       (unsigned long long)input_statistics.redistribution_payload_exchange_calls);std::fflush(stderr);
  }
 }
 void Clear(){ClearInputs();backend.reset();local=nullptr;if(comm!=MPI_COMM_NULL)Mpi(MPI_Comm_free(&comm));}
 ~Groups(){Clear();}
};

inline void SyncSector(const Groups& g,S q,AdaptiveZnSvd& out,
 std::vector<std::vector<double>>& prefix,std::vector<long double>& weights){
 auto& r=out.sectors[q];const int root=g.Root(q);auto comm=g.world.borrowed_communicator();
 std::array<std::vector<double>*,4> values{&prefix[q],&r.factors.singular_values,
     &r.relative_triplet_residual,&r.absolute_triplet_residual};
 std::array<std::uint64_t,6> header{out.complete[q]?1U:0U,out.attempts[q]};
 for(S i=0;i<values.size();++i)header[i+2]=values[i]->size();
 Mpi(MPI_Bcast(header.data(),int(header.size()),MPI_UINT64_T,root,comm));
 out.complete[q]=header[0]!=0;out.attempts[q]=header[1];
 OwnerPhase(comm,[&]{for(S i=0;i<values.size();++i){
  Check(header[i+2]<=INT_MAX,"spectrum length overflow");values[i]->resize(header[i+2]);
 }});
 Mpi(MPI_Bcast(&out.missing_upper[q],1,MPI_DOUBLE,root,comm));
 Mpi(MPI_Bcast(&weights[q],1,MPI_LONG_DOUBLE,root,comm));r.total_weight=weights[q];
 Mpi(MPI_Bcast(&r.projection_residual_upper,1,MPI_DOUBLE,root,comm));
 for(auto* vector:values)if(!vector->empty())
  Mpi(MPI_Bcast(vector->data(),int(vector->size()),MPI_DOUBLE,root,comm));
}
} // namespace sector_parallel
