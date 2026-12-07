#ifndef SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANES_H_
#define SAM_MPO_MEASUREMENT_NATIVE_COLUMN_LANES_H_

#include "native_panel_geometry.h"
#include "native_column_admission.h"
#include "native_column_lane_geometry.h"
#include "native_column_lane_partition.h"
#include "native_lane_diagnostics.h"
#include "native_lane_address.h"
#include "native_lane_model.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/native/native_tensor_route_budget.h"
#include <algorithm>
#include <exception>
#include <functional>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace sam::mpo_measurement::lanes {
namespace p=platform;
namespace n=platform::native_runtime;
using S=std::size_t;
using T=p::NativeDistributedTensor;
using N=p::ScalapackComplex128;

// ResourceLimit also reports checked arithmetic overflow. Only the ledger's
// actual admission call may turn this exception into a reference fallback.
inline bool ReservePlannerWorkspace(const std::shared_ptr<local::MemoryLedger>& ledger,
    std::optional<local::MemoryReservation>& reservation,S bytes,bool optional) {
  try {reservation.emplace(ledger->ReserveWorkspace(bytes));}
  catch(const local::ResourceLimit&) {if(!optional)throw;return false;}
  return true;
}

// One setup-boundary vote, including allocations after ledger admission.
// A fatal input/model error takes precedence over a peer's resource denial.
template<class F> bool PlannerSetup(MPI_Comm comm,bool optional,F work) {
  if(!optional) {
    n::Phase(comm,[&]{n::Require(work(),"required lane planner setup failed");});
    return true;
  }
  enum {ready,unavailable,fatal};
  int status=ready;
  std::exception_ptr error;
  try {if(!work())status=unavailable;}
  catch(const std::bad_alloc&) {status=unavailable;}
  catch(const std::length_error&) {status=unavailable;}
  catch(...) {status=fatal;error=std::current_exception();}
  n::Reduce(comm,MPI_IN_PLACE,&status,1,MPI_INT,MPI_MAX);
  if(status==fatal) {
    if(error)std::rethrow_exception(error);
    throw local::InternalFault("lane planner peer setup failed");
  }
  return status==ready;
}

// Parent communicator ranks, not parent BLACS slots, define disjoint teams.
// Every child has an identity BLACS rank map; the parent map may be arbitrary.
inline S GroupWorkspace(S size) {return n::Add(4096,n::Mul(size,sizeof(S)));}
class Groups {
 public:
  const p::ScalapackNativeGemm& world;
  S count=0,size=0,id=0;
  std::array<S,2> grid{};
  MPI_Comm comm=MPI_COMM_NULL;
  std::optional<p::ScalapackNativeGemm> backend;
  std::optional<local::MemoryReservation> metadata;
  Groups(const p::ScalapackNativeGemm& s,S groups,std::array<S,2> shape):world(s),count(groups),grid(shape) {
    n::Require(count&&world.logical_size()%count==0,"MPO lane groups do not divide parent");
    size=world.logical_size()/count;id=world.logical_rank()/size;
    n::Require(grid[0]&&grid[1]&&n::Mul(grid[0],grid[1])==size,"MPO lane grid differs from child size");
    n::Mpi(MPI_Comm_split(world.borrowed_communicator(),n::Int(id),n::Int(world.logical_rank()),&comm));
    try {
      std::vector<S> order;
      n::Phase(comm,[&]{
        metadata.emplace(world.ledger()->ReserveWorkspace(GroupWorkspace(size)));
        order.resize(size);std::iota(order.begin(),order.end(),S{0});
      });
      auto assembly=p::BuildScalapackNativeGemmForAssembly(comm,grid,order,world.ledger(),world.safety_reserve_bytes());
      backend.emplace(assembly.TakeBackend());
    } catch(...) {MPI_Abort(world.borrowed_communicator(),3);throw;}
  }
  Groups(const Groups&)=delete;
  Groups& operator=(const Groups&)=delete;
  ~Groups() {
    backend.reset();metadata.reset();
    if(comm!=MPI_COMM_NULL)MPI_Comm_free(&comm);
  }
  const p::ScalapackNativeGemm& local()const{return *backend;}
  S owner(S group,S row,S column,S tile)const {
    return lane_geometry::ParentOwner(group,row,column,tile,grid);
  }
};

inline S Find(const std::vector<S>& prefix,S encoded) {
  n::Require(!prefix.empty()&&encoded<prefix.back(),"MPO lane route index out of range");
  const auto at=std::upper_bound(prefix.begin(),prefix.end(),encoded);
  return static_cast<S>(at-prefix.begin()-1);
}
inline S LocalOffset(S row,S column,S tile,const std::array<S,2>& grid,S leading) {
  return lane_geometry::LocalOffset(row,column,tile,grid,leading);
}
inline p::NativeTensorRoutePlan RoutePlan(const p::ScalapackNativeGemm& s,S count,S frame,S limit,
    const std::function<bool(S)>& prepare_address={},bool* address_ready=nullptr,
    lane_model::Publication* observed=nullptr) {
  std::uint64_t maximum=count,agreed[2]{};
  n::Phase(s.borrowed_communicator(),[&]{
    const auto h=s.ledger()->available_headroom();
    S room=h.available_workspace_bytes;
    if(h.available_total_bytes)room=std::min(room,*h.available_total_bytes);
    const auto budget=admission::RouteBudget(limit,room,s.safety_reserve_bytes());
    agreed[0]=budget.frame;
    // Address metadata may consume only the remainder after frame and safety.
    if(prepare_address)agreed[1]=prepare_address(budget.extra);
  });
  n::Reduce(s.borrowed_communicator(),MPI_IN_PLACE,&maximum,1,MPI_UINT64_T,MPI_MAX);
  n::Reduce(s.borrowed_communicator(),MPI_IN_PLACE,agreed,prepare_address?2:1,MPI_UINT64_T,MPI_MIN);
  const S available=S(agreed[0]);
  if(address_ready)*address_ready=bool(agreed[1]);
  n::Require(available>=p::NativeTensorRouteWorkspaceBytes(frame,s.logical_size()),
             "MPO lane route workspace rejected");
  const auto plan=p::PlanNativeTensorBatchRoute(frame,S(maximum),s.logical_size(),n::Mul(S{28},s.logical_size()),S(available));
  if(observed)*observed={count,S(maximum),available,plan.frame,plan.receive_capacity,plan.optimized};
  return plan;
}

inline S TransferMetadataBytes(S slots) {
  return n::Add(S{4096},n::Mul(slots,sizeof(T)+sizeof(p::ScalapackLocalMatrixLayout)+5*sizeof(S)+512));
}

// Bounded streaming fan-out: source data stays distributed on the parent.
// One batch covers all selected tensors and all child destinations. It never
// materializes the replicated global values or a per-element address table.
template<class TeamLayout>
inline std::vector<T> Replicate(const TeamLayout& groups,const std::vector<const T*>& source,
                               S frame,S workspace,p::NativeTensorStatistics& stats,
                               lane_diagnostics::Recorder* recorder=nullptr,bool direct=false) {
  const auto& world=groups.world;const auto& child=groups.local();
  const auto all=world.borrowed_communicator();
  std::optional<local::MemoryReservation> metadata;
  std::vector<T> result;
  std::vector<S> source_prefix,target_prefix;
  std::vector<p::ScalapackLocalMatrixLayout> locals;
  n::Phase(all,[&]{
    metadata.emplace(world.ledger()->ReserveWorkspace(TransferMetadataBytes(source.size())));
    result.resize(source.size());locals.resize(source.size());
    source_prefix.resize(source.size()+1);target_prefix.resize(source.size()+1);
    for(S i=0;i<source.size();++i) {
      n::Require(source[i]&&source[i]->matrix.grid_identity==world.grid_identity(),"MPO lane invalid parent source");
      const auto& a=source[i]->matrix;locals[i]=world.LocalLayout(a.shape,a.tile);
      source_prefix[i+1]=n::Add(source_prefix[i],n::Mul(groups.count,n::Mul(locals[i].local_rows,locals[i].local_columns)));
      target_prefix[i+1]=n::Add(target_prefix[i],n::Mul(a.shape[0],a.shape[1]));
    }
    n::Require(target_prefix.back()>0,"MPO lane empty replicated input");
    (void)n::Mul(target_prefix.back(),groups.count);
  });
  for(S i=0;i<source.size();++i) n::Phase(all,[&]{
    result[i]=p::AllocateScalapackNativeTensor(child,source[i]->layout,groups.comm);
  });
  if(recorder){recorder->End("replicate_allocate");recorder->Begin();}
  std::optional<local::MemoryReservation> address_memory;
  std::optional<lane_address::Layout> address;
  std::function<bool(S)> prepare;
  // std::ref keeps the callback allocation-free before the coordinated phase.
  const auto build_address=[&](S room) {
    try {
      const S bytes=lane_address::Layout::Bytes(source.size(),groups.grid[0]);
      if(bytes>room)return false;
      address_memory.emplace(world.ledger()->ReserveWorkspace(bytes));
      std::vector<lane_address::Shape> shapes;shapes.reserve(source.size());
      for(auto src:source)shapes.push_back({src->matrix.shape[0],src->matrix.shape[1],src->matrix.tile});
      address.emplace(std::move(shapes),groups.grid,groups.count);
      for(S i=0;i<source.size();++i) {
        const auto& target=result[i].matrix;
        if(target.tile!=source[i]->matrix.tile||target.shape!=source[i]->matrix.shape||
            target.leading_dimension!=address->Leading(i,child.logical_rank()))return false;
      }
      return true;
    } catch(const std::overflow_error&) {return false;}
      catch(const local::ResourceLimit&) {return false;}
      catch(const std::bad_alloc&) {return false;}
      catch(const std::length_error&) {return false;}
  };
  bool ready=false;
  if(direct)prepare=std::ref(build_address);
  const auto plan=RoutePlan(world,source_prefix.back(),frame,workspace,prepare,&ready);
  if(!ready){address.reset();address_memory.reset();}
  if(recorder){recorder->End("replicate_plan",plan.frame,plan.receive_capacity,plan.optimized,ready);recorder->Begin(true);}
  const S span=target_prefix.back();
  n::Route(all,world.ledger(),source_prefix.back(),frame,
    [&](S at) {
      const S i=Find(source_prefix,at);const auto& a=source[i]->matrix;const auto& loc=locals[i];
      const S count=n::Mul(loc.local_rows,loc.local_columns),offset=at-source_prefix[i],group=offset/count,v=offset%count;
      const S lr=v%loc.local_rows,lc=v/loc.local_rows;
      const S row=panel::Global(lr,a.tile,world.grid()[0],loc.process_row),column=panel::Global(lc,a.tile,world.grid()[1],loc.process_column);
      if(ready)return n::Entry{address->Encode(i,group,row,column),a.data[lr+lc*a.leading_dimension]};
      return n::Entry{n::Add(n::Mul(group,span),n::Add(target_prefix[i],n::Add(row,n::Mul(a.shape[0],column)))),a.data[lr+lc*a.leading_dimension]};
    },[&](S encoded) {
      if(ready)return address->Destination(encoded);
      const S group=encoded/span,rest=encoded%span,i=Find(target_prefix,rest),v=rest-target_prefix[i];
      const auto& a=source[i]->matrix;const S row=v%a.shape[0],column=v/a.shape[0];
      return std::pair<S,S>{groups.owner(group,row,column,a.tile),encoded};
    },[&](S encoded,N value) {
      if(ready) {
        const auto [tensor,offset]=address->Local(encoded);
        auto& a=result.at(tensor).matrix;
        n::Require(offset<a.storage_elements,"MPO direct lane destination out of range");
        a.data[offset]=value;return;
      }
      const S group=encoded/span,rest=encoded%span,i=Find(target_prefix,rest),v=rest-target_prefix[i];
      n::Require(group==groups.id,"MPO lane input routed to wrong group");
      auto& a=result[i].matrix;const S at=LocalOffset(v%a.shape[0],v/a.shape[0],a.tile,groups.grid,a.leading_dimension);
      n::Require(at<a.storage_elements,"MPO lane input local address out of range");a.data[at]=value;
    },&stats,true,0,n::EmptyRoutePreparation{},plan,
      plan.optimized?n::RouteMapping::kIndependent:n::RouteMapping::kOrdered);
  if(recorder)recorder->End("replicate_route");
  return result;
}

// Exactly one team owns each output column of a slot. Every non-padding entry is sent once
// to the parent's actual BLACS owner, so no cross-team floating-point sum is used.
template<class LayoutAt>
std::vector<T> Publish(const Groups& groups,const std::vector<T>& source,
                             LayoutAt layout_at,const lane_partition::Intervals& owned,
                             S order,S first,S frame,S workspace,
                             p::NativeTensorStatistics& stats,lane_model::Publication* observed=nullptr) {
  const auto& world=groups.world;const auto& child=groups.local();const auto all=world.borrowed_communicator();
  std::optional<local::MemoryReservation> metadata;
  std::vector<T> result;std::vector<S> source_prefix,target_prefix,column_offsets;
  std::vector<p::ScalapackLocalMatrixLayout> locals;
  n::Phase(all,[&]{
    n::Require(source.size()==n::Mul(order,order),"MPO lane output slot count differs");
    metadata.emplace(world.ledger()->ReserveWorkspace(TransferMetadataBytes(source.size())));
    result.resize(source.size());locals.resize(source.size());column_offsets.resize(source.size());
    source_prefix.resize(source.size()+1);target_prefix.resize(source.size()+1);
  });
  for(S i=0;i<source.size();++i) {
    n::Phase(all,[&]{
      result[i].layout=layout_at(i);
    });
    if(!result[i].layout.extents.empty())result[i]=p::AllocateScalapackNativeTensor(world,result[i].layout,all);
    n::Phase(all,[&]{
      const auto& prototype=result[i];
      const auto& a=source[i].matrix;
      const auto* part=lane_partition::Find(owned,i%order);
      n::Require(bool(a.shape[0])==bool(part&&prototype.matrix.shape[0]),"MPO lane missing or unexpected output");
      if(a.shape[0]) {
        n::Require(part&&part->first>=first&&a.shape[0]==prototype.matrix.shape[0]&&
            a.shape[1]==part->width&&a.grid_identity==child.grid_identity(),"MPO lane output layout mismatch");
        column_offsets[i]=part->first-first;
        n::Require(n::Add(column_offsets[i],part->width)<=prototype.matrix.shape[1],"MPO lane publish outside slice");
        locals[i]=child.LocalLayout(a.shape,a.tile);
      }
      source_prefix[i+1]=n::Add(source_prefix[i],n::Mul(locals[i].local_rows,locals[i].local_columns));
      target_prefix[i+1]=n::Add(target_prefix[i],n::Mul(prototype.matrix.shape[0],prototype.matrix.shape[1]));
    });
  }
  const auto plan=RoutePlan(world,source_prefix.back(),frame,workspace,{},nullptr,observed);
  n::Route(all,world.ledger(),source_prefix.back(),frame,
    [&](S at) {
      const S i=Find(source_prefix,at),v=at-source_prefix[i];const auto& a=source[i].matrix;const auto& loc=locals[i];
      const S lr=v%loc.local_rows,lc=v/loc.local_rows;
      const S row=panel::Global(lr,a.tile,groups.grid[0],loc.process_row),column=panel::Global(lc,a.tile,groups.grid[1],loc.process_column);
      return n::Entry{n::Add(target_prefix[i],n::Add(row,n::Mul(a.shape[0],n::Add(column,column_offsets[i])))),a.data[lr+lc*a.leading_dimension]};
    },[&](S encoded) {
      const S i=Find(target_prefix,encoded),v=encoded-target_prefix[i];const auto& a=result[i].matrix;
      const S row=v%a.shape[0],column=v/a.shape[0];
      const S slot=n::Add(n::Mul(row/a.tile%world.grid()[0],world.grid()[1]),column/a.tile%world.grid()[1]);
      return std::pair<S,S>{world.rank_order()[slot],encoded};
    },[&](S encoded,N value) {
      const S i=Find(target_prefix,encoded),v=encoded-target_prefix[i];auto& a=result[i].matrix;
      const S at=LocalOffset(v%a.shape[0],v/a.shape[0],a.tile,world.grid(),a.leading_dimension);
      n::Require(at<a.storage_elements,"MPO lane output local address out of range");a.data[at]=value;
    },&stats,true,0,n::EmptyRoutePreparation{},plan,
      plan.optimized?n::RouteMapping::kIndependent:n::RouteMapping::kOrdered);
  return result;
}
} // namespace sam::mpo_measurement::lanes
#endif
