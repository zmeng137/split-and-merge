#ifndef SAM_PLATFORM_SECTOR_GRID_PLAN_H_
#define SAM_PLATFORM_SECTOR_GRID_PLAN_H_
#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include "planning/zn_resource_cost.h"

namespace sam::platform::detail {
using SectorGridSize=std::size_t;
enum class SectorGridMode {kLegacy,kAuto,kForcedRows,kForcedColumns};
// Exact initial numerical sequence descriptor. A retry may increase width;
// this planner does not change that policy or regrid in a solver iteration.
struct SectorGridWork {
  SectorGridSize rows,columns,tile,keep,width,powers;
  bool partial;
};
struct SectorGridOptions {
  SectorGridSize ranks=1;
  SectorGridMode mode=SectorGridMode::kLegacy;
  SectorGridSize forced_rows=0;
  // Source world shards coexist with copied child matrices during the solve.
  SectorGridSize parent_input_bytes=0;
  // INITIAL-attempt matrix-resident envelope only, not widened retries or
  // complete fallback peaks. Native ledger/library workspace admission still
  // applies on every allocation. MAX means no extra initial matrix budget.
  SectorGridSize maximum_local_bytes=std::numeric_limits<SectorGridSize>::max();
  SectorGridSize forced_columns=0;
  sam::resource::CostContext resource{};
  SectorGridSize resource_threads=1,resource_ranks_per_node=1;
  // Zero selects the owner. Negative-free values: 1 automatic, 2 full group.
  SectorGridSize resource_core_mode=0;
  std::array<SectorGridSize,2> resource_core_grid{0,0};
};
struct SectorGridCandidate {
  std::array<SectorGridSize,2> grid{};
  long double arithmetic_proxy=0,traffic_bytes_proxy=0;
  long double maximum_occupancy_imbalance=1,score=0;
  SectorGridSize maximum_local_bytes=0,empty_subspace_columns=0;
  bool admitted=false;
  long double estimated_seconds=0,solve_seconds=0,certificate_seconds=0,redistribution_seconds=0;
  bool calibrated=false;
  bool current_execution_evidence=false;
};
struct SectorGridPlan {
  std::array<SectorGridSize,2> grid{};
  SectorGridCandidate selected;
  std::vector<SectorGridCandidate> candidates;
};
inline std::array<SectorGridSize,2> SectorLegacyGrid(SectorGridSize ranks){
  if(!ranks)throw std::invalid_argument("sector grid ranks must be positive");
  SectorGridSize rows=static_cast<SectorGridSize>(std::sqrt(static_cast<long double>(ranks)));
  while(rows>ranks/rows)--rows;
  while(ranks%rows)--rows;
  return {rows,ranks/rows};
}
inline SectorGridSize SectorGridProduct(SectorGridSize a,SectorGridSize b){
  if(a&&b>std::numeric_limits<SectorGridSize>::max()/a)throw std::overflow_error("sector grid shape overflow");
  return a*b;
}
inline SectorGridSize SectorGridMaximumExtent(SectorGridSize size,SectorGridSize tile,SectorGridSize processes){
  const auto blocks=size/tile;
  return blocks/processes*tile+(blocks%processes?tile:size%tile);
}
inline SectorGridCandidate EvaluateSectorGrid(const std::vector<SectorGridWork>& work,
    const SectorGridOptions& options,std::array<SectorGridSize,2> grid){
  using S=SectorGridSize;using F=long double;
  if(!grid[0]||!grid[1]||SectorGridProduct(grid[0],grid[1])!=options.ranks)
    throw std::invalid_argument("sector grid product differs from rank budget");
  SectorGridCandidate out;out.grid=grid;
  F input_elements=0,retained_elements=0,temporary_peak=0;
  for(const auto& a:work){
    if(!a.rows||!a.columns)continue;
    if(!a.tile)throw std::invalid_argument("sector grid tile is zero");
    const S m=a.rows,n=a.columns,k=a.keep,w=a.width,t=a.tile;
    if(!k||k>std::min(m,n)||w<k||w>std::min(m,n))throw std::invalid_argument("invalid sector grid factor widths");
    (void)SectorGridProduct(m,n);
    const auto local=[&](S r,S c){return static_cast<F>(SectorGridProduct(
        SectorGridMaximumExtent(r,t,grid[0]),SectorGridMaximumExtent(c,t,grid[1])));};
    const auto imbalance=[&](S r,S c){return local(r,c)*options.ranks/(static_cast<F>(r)*c);};
    const auto observe=[&](S r,S c){out.maximum_occupancy_imbalance=std::max(out.maximum_occupancy_imbalance,imbalance(r,c));};
    const auto gemm=[&](S r,S c,S inner,F repeats){
      observe(r,c);
      out.arithmetic_proxy+=repeats*8*static_cast<F>(r)*c*inner/options.ranks*imbalance(r,c);
      // SUMMA-style critical-rank operand panel traffic proxy, not library
      // wire bytes; includes both orientations of the A/A-adjoint products.
      out.traffic_bytes_proxy+=repeats*16*inner*(static_cast<F>(r)/grid[0]+static_cast<F>(c)/grid[1]);
    };
    const auto orthogonal=[&](S long_axis,S width,bool qr,F repeats){
      const S r=qr?long_axis:width,c=qr?width:long_axis;
      const S long_processes=qr?grid[0]:grid[1];observe(r,c);
      // Householder factor + Q generation work, and a sequential-panel term.
      // The panel term is geometry only, not an empirical runtime coefficient.
      out.arithmetic_proxy+=repeats*(16*static_cast<F>(long_axis)*width*width/options.ranks*imbalance(r,c)+
          8*static_cast<F>(long_axis)*width*std::min(t,width)/long_processes);
      out.traffic_bytes_proxy+=repeats*16*(static_cast<F>(long_axis)*width/long_processes+
          static_cast<F>(width)*width);
    };
    input_elements+=local(m,n);retained_elements+=local(m,k)+local(k,n);
    out.traffic_bytes_proxy+=16*(local(m,n)+local(m,k)+local(k,n));
    if(a.partial){
      const S column_tiles=w/t+(w%t!=0);
      if(grid[1]>column_tiles)out.empty_subspace_columns=std::max(out.empty_subspace_columns,grid[1]-column_tiles);
      gemm(m,w,n,1);orthogonal(m,w,true,1);
      gemm(n,w,m,a.powers);orthogonal(n,w,true,a.powers);
      gemm(m,w,n,a.powers);orthogonal(m,w,true,a.powers);
      // Production's independent certificate uses 32 probes, 2 powers,
      // and two projection passes; preserve those actual GEMM orientations.
      gemm(m,32,n,3);gemm(n,32,m,2);
      gemm(w,32,m,10);gemm(m,32,w,10);
      gemm(w,n,m,1);orthogonal(n,w,false,1);
      // The projected square core is intentionally singleton in this route.
      out.arithmetic_proxy+=32*static_cast<F>(w)*w*w;
      out.traffic_bytes_proxy+=16*(static_cast<F>(w)*w+2*static_cast<F>(w)*k);
      gemm(k,n,w,1);gemm(m,k,w,1);gemm(m,k,n,1);
      // All group A's and prior compact factors stay live. Conservatively
      // cover Q/range-cache, Z/Y/QR copies, projected/LQ data and root core
      // packing/factors. Library workspaces remain separately admitted.
      temporary_peak=std::max(temporary_peak,4*(local(m,w)+local(n,w)+local(w,n))+
          8*static_cast<F>(w)*w);
      temporary_peak=std::max(temporary_peak,local(m,w)+local(n,32)+local(m,32)+local(w,32));
    }else{
      // Initial complete fallback uses distributed balanced SVD. Deliberately
      // conservative full-rank proxy, with both factor orientation and lifts.
      const S full=std::min(m,n);orthogonal(std::max(m,n),full,m>=n,1);
      out.arithmetic_proxy+=32*static_cast<F>(full)*full*full/options.ranks*imbalance(full,full);
      gemm(m,k,full,1);gemm(k,n,full,1);
      temporary_peak=std::max(temporary_peak,4*local(m,n)+8*local(full,full));
    }
  }
  const long double bytes=options.parent_input_bytes+16*(input_elements+retained_elements+temporary_peak);
  if(!std::isfinite(bytes)||bytes>static_cast<long double>(std::numeric_limits<S>::max()))
    throw std::overflow_error("sector grid resident byte estimate overflow");
  out.maximum_local_bytes=static_cast<S>(std::ceil(bytes));
  out.admitted=out.maximum_local_bytes<=options.maximum_local_bytes;
  if(options.resource.profile!=sam::resource::Profile::kDisabled){
    out.calibrated=true;
    out.current_execution_evidence=!work.empty();
    for(const auto& a:work)if(a.rows&&a.columns){
      auto core=std::array<S,2>{1,1};
      if(options.resource_core_grid[0])core=options.resource_core_grid;
      else if(options.resource_core_mode==1)core=sam::resource::AutomaticCoreGrid(a.width,options.ranks,options.resource_threads);
      else if(options.resource_core_mode==2&&a.width>=options.ranks)core=grid;
      auto context=options.resource;
      if(!context.input.tile)context.input.tile=a.tile;
      if(!context.output.tile)context.output.tile=a.tile;
      const auto cost=sam::resource::Estimate({a.rows,a.columns,a.keep,a.width,a.powers,a.partial},
          {options.resource_threads,options.resource_ranks_per_node,grid,a.tile,core},context);
      out.solve_seconds+=cost.solve;out.certificate_seconds+=cost.certificate;
      out.redistribution_seconds+=cost.redistribution;out.calibrated&=cost.calibrated;
      out.current_execution_evidence&=cost.current_execution_evidence;
    }
    out.estimated_seconds=out.solve_seconds+out.certificate_seconds+out.redistribution_seconds;
  }
  return out;
}
inline SectorGridPlan PlanSectorGrid(const std::vector<SectorGridWork>& work,const SectorGridOptions& options){
  using S=SectorGridSize;using F=long double;
  if(options.ranks>S(INT_MAX))throw std::invalid_argument("sector grid exceeds MPI rank integer limit");
  if(options.mode!=SectorGridMode::kLegacy&&options.mode!=SectorGridMode::kAuto&&
     options.mode!=SectorGridMode::kForcedRows&&options.mode!=SectorGridMode::kForcedColumns)
    throw std::invalid_argument("unknown sector grid policy");
  const auto legacy=SectorLegacyGrid(options.ranks);
  if(options.mode==SectorGridMode::kForcedRows&&(!options.forced_rows||options.ranks%options.forced_rows))
    throw std::invalid_argument("forced sector grid rows must divide every group rank count");
  if(options.mode==SectorGridMode::kForcedColumns&&(!options.forced_columns||options.ranks%options.forced_columns))
    throw std::invalid_argument("forced sector grid columns must divide every group rank count");
  SectorGridPlan out;
  // At most the divisor count of ranks; O(sqrt(ranks)) enumeration and no MPI.
  for(S r=1;r<=options.ranks/r;++r)if(options.ranks%r==0){
    out.candidates.push_back(EvaluateSectorGrid(work,options,{r,options.ranks/r}));
    if(r!=options.ranks/r)out.candidates.push_back(EvaluateSectorGrid(work,options,{options.ranks/r,r}));
  }
  std::sort(out.candidates.begin(),out.candidates.end(),[](const auto& a,const auto& b){return a.grid<b.grid;});
  bool avoid_empty=false;F minimum_work=std::numeric_limits<F>::max(),minimum_traffic=minimum_work;
  for(const auto& c:out.candidates)if(c.admitted&&!c.empty_subspace_columns)avoid_empty=true;
  for(const auto& c:out.candidates)if(c.admitted&&(!avoid_empty||!c.empty_subspace_columns)){
    minimum_work=std::min(minimum_work,std::max<F>(1,c.arithmetic_proxy));
    minimum_traffic=std::min(minimum_traffic,std::max<F>(1,c.traffic_bytes_proxy));
  }
  bool found=false;
  for(auto& c:out.candidates){
    c.score=std::max(c.arithmetic_proxy/minimum_work,c.traffic_bytes_proxy/minimum_traffic);
    if(options.resource.profile!=sam::resource::Profile::kDisabled)c.score=c.estimated_seconds;
    if(!c.admitted)continue;
    if(options.mode==SectorGridMode::kLegacy&&c.grid!=legacy)continue;
    if(options.mode==SectorGridMode::kForcedRows&&c.grid[0]!=options.forced_rows)continue;
    if(options.mode==SectorGridMode::kForcedColumns&&c.grid[1]!=options.forced_columns)continue;
    if(options.mode==SectorGridMode::kAuto&&avoid_empty&&c.empty_subspace_columns)continue;
    const bool prefer_evidence=options.mode==SectorGridMode::kAuto&&
        c.current_execution_evidence!=out.selected.current_execution_evidence;
    if(!found||(prefer_evidence?c.current_execution_evidence:
        c.score<out.selected.score||(c.score==out.selected.score&&c.grid==legacy))){
      out.selected=c;out.grid=c.grid;found=true;
    }
  }
  if(!found)throw std::invalid_argument("no sector grid satisfies requested layout/matrix-byte budget");
  return out;
}
} // namespace sam::platform::detail
#endif
