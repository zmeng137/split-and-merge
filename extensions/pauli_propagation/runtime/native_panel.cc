#include "native_panel.h"
#include "native_panel_geometry.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/native/native_tensor_route_budget.h"
#include <cmath>
#include <cstdint>
#include <optional>

namespace sam::mpo_measurement {
namespace {
namespace n=platform::native_runtime;
using S=std::size_t;
using V=platform::NativeGemmMatrixView;
using L=platform::ScalapackLocalMatrixLayout;
using N=platform::ScalapackComplex128;
L Check(const platform::ScalapackNativeGemm& session,const V& v) {
  n::Require(v.tile&&v.global_shape[0]&&v.global_shape[1]&&v.shape==v.global_shape&&
      v.origin==std::array<S,2>{0,0}&&v.grid_identity==session.grid_identity(),"panel invalid matrix descriptor");
  n::Require(v.lifetime&&v.lease&&v.lease->BelongsTo(session.ledger()),"panel invalid matrix lease");
  auto l=session.LocalLayout(v.global_shape,v.tile);
  n::Require(v.leading_dimension>=l.leading_dimension&&v.storage_elements>=n::Mul(v.leading_dimension,l.local_columns)&&
      n::Mul(v.storage_elements,sizeof(N))<=v.lease->bytes()&&(!v.storage_elements||v.data),"panel invalid matrix storage");
  return l;
}
}
void RoutePanel(const platform::ScalapackNativeGemm& session,const V& source,const V& destination,
    std::array<S,2> source_origin,std::array<S,2> destination_origin,std::array<S,2> shape,
    S frame,S workspace,bool accumulate,platform::NativeTensorStatistics* stats) {
  RoutePanel(session,source,destination,source_origin,destination_origin,shape,frame,workspace,accumulate,
      stats,PanelRouting::kAllowLocal);
}
void RoutePanel(const platform::ScalapackNativeGemm& session,const V& source,const V& destination,
    std::array<S,2> source_origin,std::array<S,2> destination_origin,std::array<S,2> shape,
    S frame,S workspace,bool accumulate,platform::NativeTensorStatistics* stats,PanelRouting policy) {
  const auto comm=session.borrowed_communicator();
  session.ValidateCommunicator(comm);
  L sl{},dl{};panel::Interval rr{},cc{};S count=0;
  std::optional<sam::local::MemoryReservation> safety;
  n::Phase(comm,[&]{
    sl=Check(session,source); dl=Check(session,destination);
    n::Require(source.lifetime!=destination.lifetime,"panel source and destination overlap");
    const auto source_begin=reinterpret_cast<std::uintptr_t>(source.data);
    const auto destination_begin=reinterpret_cast<std::uintptr_t>(destination.data);
    const S source_bytes=n::Mul(source.storage_elements,sizeof(N));
    const S destination_bytes=n::Mul(destination.storage_elements,sizeof(N));
    n::Require(source_begin<=std::numeric_limits<std::uintptr_t>::max()-source_bytes&&
        destination_begin<=std::numeric_limits<std::uintptr_t>::max()-destination_bytes,
        "panel address range overflow");
    n::Require(!source_bytes||!destination_bytes||source_begin+source_bytes<=destination_begin||
        destination_begin+destination_bytes<=source_begin,"panel source and destination storage overlap");
    n::Require(destination.leading_dimension==dl.leading_dimension,"panel destination leading dimension must be native");
    n::Require(policy==PanelRouting::kAllowLocal||policy==PanelRouting::kForceRoute,"panel invalid routing policy");
    n::Require(frame&&workspace&&workspace!=std::numeric_limits<S>::max(),"panel requires finite workspace");
    n::Require(platform::NativeTensorRouteWorkspaceBytes(frame,session.logical_size())<=workspace,"panel workspace rejected");
    for(S a=0;a<2;++a) {
      n::Require(shape[a]&&source_origin[a]<=source.global_shape[a]&&shape[a]<=source.global_shape[a]-source_origin[a]&&
          destination_origin[a]<=destination.global_shape[a]&&shape[a]<=destination.global_shape[a]-destination_origin[a],"panel rectangle out of bounds");
    }
    (void)n::Mul(source.global_shape[0],source.global_shape[1]);
    rr=panel::OwnedInterval(source_origin[0],n::Add(source_origin[0],shape[0]),source.tile,session.grid()[0],sl.process_row);
    cc=panel::OwnedInterval(source_origin[1],n::Add(source_origin[1],shape[1]),source.tile,session.grid()[1],sl.process_column);
    count=n::Mul(rr.end-rr.begin,cc.end-cc.begin);
    safety.emplace(session.ledger()->ReserveWorkspace(session.safety_reserve_bytes()));
  },stats);
  n::U hash=UINT64_C(14695981039346656037);
  for(auto x:source.global_shape)n::Word(hash,x);
  for(auto x:destination.global_shape)n::Word(hash,x);
  for(auto x:source_origin)n::Word(hash,x);
  for(auto x:destination_origin)n::Word(hash,x);
  for(auto x:shape)n::Word(hash,x);
  n::Word(hash,source.tile);n::Word(hash,destination.tile);n::Word(hash,frame);n::Word(hash,workspace);n::Word(hash,accumulate);
  n::Word(hash,static_cast<n::U>(policy));
  n::Agree(comm,hash,stats);
  const auto checked_source=[](N value) {
    n::Require(std::isfinite(value.real)&&std::isfinite(value.imag),"panel source nonfinite");
    return value;
  };
  const auto store=[&](N& out,N value) {
    if(accumulate){value.real+=out.real;value.imag+=out.imag;}
    n::Require(std::isfinite(value.real)&&std::isfinite(value.imag),"panel destination nonfinite");
    out=value;
  };
  const auto& grid=session.grid();
  // This decision uses the agreed rectangles and session grid, so empty
  // owners and permuted communicator ranks take the same collective path.
  if(policy==PanelRouting::kAllowLocal&&source.tile==destination.tile&&
      panel::SameOwners(source_origin[0],destination_origin[0],shape[0],source.tile,grid[0])&&
      panel::SameOwners(source_origin[1],destination_origin[1],shape[1],source.tile,grid[1])) {
    const n::Measure total(stats?&stats->redistribution_seconds:nullptr);
    const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeRedistribution,false);
    n::Phase(comm,[&]{
      const n::Measure local(stats?&stats->redistribution_mapping_seconds:nullptr);
      const auto dr=panel::OwnedInterval(destination_origin[0],n::Add(destination_origin[0],shape[0]),
          destination.tile,grid[0],dl.process_row);
      const auto dc=panel::OwnedInterval(destination_origin[1],n::Add(destination_origin[1],shape[1]),
          destination.tile,grid[1],dl.process_column);
      const S rows=rr.end-rr.begin,columns=cc.end-cc.begin;
      n::Require(rr.end<=sl.local_rows&&cc.end<=sl.local_columns&&dr.end<=dl.local_rows&&dc.end<=dl.local_columns&&
          rows==dr.end-dr.begin&&columns==dc.end-dc.begin,"panel local segment bounds differ");
      if(!count) return;
      // Local ownership preserves coordinate order, so each requested row
      // interval occupies one contiguous segment of its local column.
      for(S col=0;col<columns;++col) {
        const auto* in=source.data+rr.begin+(cc.begin+col)*source.leading_dimension;
        auto* out=destination.data+dr.begin+(dc.begin+col)*destination.leading_dimension;
        for(S row=0;row<rows;++row) store(out[row],checked_source(in[row]));
      }
    },stats);
    if(stats) {
      stats->route_detail_available=true;
      stats->owner_exchange_detail_available=true;
      ++stats->redistribution_passes;
      stats->local_repacked_values+=count;
    }
    return;
  }
  const auto read=[&](S at) {
    const S lr=rr.begin+at%(rr.end-rr.begin),lc=cc.begin+at/(rr.end-rr.begin);
    const S row=panel::Global(lr,source.tile,session.grid()[0],sl.process_row);
    const S col=panel::Global(lc,source.tile,session.grid()[1],sl.process_column);
    return n::Entry{n::Add(row,n::Mul(source.global_shape[0],col)),
        checked_source(source.data[lr+lc*source.leading_dimension])};
  };
  const auto target=[&](n::U index) {
    const S row=S(index%source.global_shape[0])-source_origin[0]+destination_origin[0];
    const S col=S(index/source.global_shape[0])-source_origin[1]+destination_origin[1];
    const S pr=(row/destination.tile)%session.grid()[0],pc=(col/destination.tile)%session.grid()[1];
    const S owner=session.rank_order()[pr*session.grid()[1]+pc];
    const S lr=(row/destination.tile/session.grid()[0])*destination.tile+row%destination.tile;
    const S lc=(col/destination.tile/session.grid()[1])*destination.tile+col%destination.tile;
    const S ld=std::max<S>(1,panel::OwnedPrefix(destination.global_shape[0],destination.tile,session.grid()[0],pr));
    return std::make_pair(owner,n::Add(lr,n::Mul(lc,ld)));
  };
  const auto write=[&](S index,N value) {
    n::Require(index<destination.storage_elements,"panel destination offset invalid");
    store(destination.data[index],value);
  };
  n::Route(comm,session.ledger(),count,frame,read,target,write,stats);
}
}
