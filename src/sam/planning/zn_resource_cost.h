#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

// No MPI, environment, I/O or numerical acceptance policy. Offline launch
// planning and the production grid planner call these same functions.
namespace sam::resource {
using Size=std::size_t;
using Real=long double;
using Grid=std::array<Size,2>;
inline Size Multiply(Size a,Size b){
  if(a&&b>std::numeric_limits<Size>::max()/a)throw std::overflow_error("resource product overflow");
  return a*b;
}
inline Size Add(Size a,Size b){
  if(b>std::numeric_limits<Size>::max()-a)throw std::overflow_error("resource sum overflow");
  return a+b;
}
inline Size Ceil(Size n,Size d){if(!d)throw std::invalid_argument("zero resource divisor");return n/d+(n%d!=0);}
inline Size Ranks(Grid g){if(!g[0]||!g[1])throw std::invalid_argument("zero resource grid");return Multiply(g[0],g[1]);}
inline Grid SquareGrid(Size ranks){
  if(!ranks)throw std::invalid_argument("zero resource ranks");
  Size r=Size(std::sqrt(Real(ranks)));while(r>ranks/r)--r;while(ranks%r)--r;
  return {r,ranks/r};
}
inline Size LocalExtent(Size n,Size tile,Size ranks){
  if(!tile||!ranks)throw std::invalid_argument("zero resource tile/ranks");
  const Size blocks=n/tile;
  return Add(Multiply(blocks/ranks,tile),blocks%ranks?tile:n%tile);
}
struct Layout {Grid grid{1,1};Size tile=32,first_rank=0;bool known=true;};
inline bool SameLayout(const Layout& a,const Layout& b){
  return a.known&&b.known&&a.grid==b.grid&&a.tile==b.tile&&a.first_rank==b.first_rank;
}
struct Work {Size rows=0,columns=0,prefix=0,width=0,powers=0;bool partial=true;};
struct Execution {Size threads=1,ranks_per_node=1;Grid grid{1,1};Size tile=32;Grid core{1,1};};
enum class Profile {kDisabled,kAnalytic,kLingSheng202611};
struct CostContext {
  Profile profile=Profile::kDisabled;
  Layout input{},output{};
  Size first_rank=0;
  // A split consumes child factors directly but still packs/routes tensor
  // data; it is not a promise of zero downstream communication.
  bool direct_split=false;
  Real network_bytes_per_node_second=5e8L;
  Real memory_bytes_per_node_second=4e10L;
};
struct Cost {
  Real solve=0,certificate=0,redistribution=0;
  bool calibrated=false;
  bool current_execution_evidence=false;
  Size sample_job=0;
  Real sample_distance=std::numeric_limits<Real>::infinity();
  Real Total() const{return solve+certificate+redistribution;}
};
struct TimingSample {
  Size job,m,n,width,prefix,powers,threads,ranks_per_node;
  Grid grid;Size tile;Grid core;
  // Solver-exclusive elapsed (core included). Certificate/retry success
  // from an old spectrum is deliberately not an acceptance prediction.
  Real solve;
};
struct QualifiedTiming {
  Size job,m,n,width,prefix,powers,threads,ranks_per_node;
  Grid grid;Size tile;Grid core;
  Real solve,certificate;
};
inline const std::vector<TimingSample>& Calibration();
inline const std::vector<QualifiedTiming>& QualifiedCalibration();
inline Real LogDistance(Size a,Size b){return std::abs(std::log2(Real(a)/Real(b)));}
inline Real CoreSeconds(Size width,Grid grid,Size threads){
  const Real r=Ranks(grid),w=Real(width)/6144;
  // Jobs 2166764/2167422/2167423/2167424, width 6144, T16.
  // Interpolate core-only observations, not the confounded whole-run gain.
  const Real counts[]{1,16,32,64},seconds[]{50.289810349L,40.696171828L,24.263023499L,27.432197539L};
  Real base=seconds[3];
  for(Size i=1;i<4;++i)if(r<=counts[i]){
    const Real fraction=std::log2(r/counts[i-1])/std::log2(counts[i]/counts[i-1]);
    base=seconds[i-1]+fraction*(seconds[i]-seconds[i-1]);break;
  }
  const Real panel=r>1?0.18L*r:0;
  const Real compute=r<=64?std::max<Real>(0,base-panel):
      (seconds[3]-0.18L*64)/std::pow(r/64,0.70L);
  return compute*std::pow(w,3)*16/threads+panel*w*w+(r>1?0.001L*r:0);
}
inline Grid AutomaticCoreGrid(Size width,Size parent,Size threads){
  if(!width||!parent||!threads)throw std::invalid_argument("invalid automatic core resource");
  Grid best{1,1};Real score=CoreSeconds(width,best,threads);
  for(Size count=2;count<=std::min(width,parent);){
    const Grid g=SquareGrid(count);const Real next=CoreSeconds(width,g,threads);
    if(next<score){score=next;best=g;}
    if(count>std::min(width,parent)/2)break;
    count*=2;
  }
  return best;
}
inline Size AutomaticCoreIntervalStart(Size width,Size high,Size maximum_growth,Size parent,Size threads){
  if(!high||!maximum_growth)return 1;
  const auto target=AutomaticCoreGrid(Add(width,std::min(high,maximum_growth)),parent,threads);
  Size low=1;
  while(low<high){
    const Size mid=low+(high-low)/2;
    if(AutomaticCoreGrid(Add(width,std::min(mid,maximum_growth)),parent,threads)==target)high=mid;
    else low=mid+1;
  }
  return low;
}
// Shape-aware, stage-weighted model. SUMMA traffic depends on both matrix
// orientations; QR panels depend on the skinny width and process columns.
// BLAS cache blocks, distribution tile and MPI grid remain separate concepts.
inline Real KernelProxy(const Work& w,const Execution& e){
  const Real p=Ranks(e.grid),nodes=std::max<Real>(1,p/e.ranks_per_node);
  const Real m=w.rows,n=w.columns,l=w.width,k=w.prefix;
  const Real occupancy=std::max<Real>(1,Real(LocalExtent(w.rows,e.tile,e.grid[0]))*
      LocalExtent(w.width,e.tile,e.grid[1])*p/(m*l));
  const Real gemm=8*m*n*l*(2*w.powers+2)+8*(m+n)*l*k;
  const Real qr=16*l*l*(m+w.powers*(m+n)+n);
  const Real flops=(gemm+qr)*occupancy/(p*e.threads*1e9L);
  const Real panels=16*l*(m/e.grid[0]+n/e.grid[1])*(2*w.powers+2)/5e8L;
  const Real qr_serial=8*l*std::min<Real>(e.tile,l)*(m+n)*(w.powers+1)/
      (std::min(e.grid[0],e.grid[1])*e.threads*1e9L);
  return flops+panels+qr_serial+16*m*n/(nodes*4e10L)+CoreSeconds(w.width,e.core,e.threads);
}
inline Cost Estimate(const Work& w,const Execution& e,const CostContext& context){
  if(!w.rows||!w.columns||!w.prefix||w.prefix>w.width||w.width>std::min(w.rows,w.columns)||
      !e.threads||!e.ranks_per_node||!e.tile||Ranks(e.core)>Ranks(e.grid)||
      !(context.network_bytes_per_node_second>0)||!(context.memory_bytes_per_node_second>0)||
      !std::isfinite(context.network_bytes_per_node_second)||!std::isfinite(context.memory_bytes_per_node_second))
    throw std::invalid_argument("invalid resource cost input");
  (void)Multiply(Multiply(w.rows,w.columns),16);
  Cost out;const Real ranks=Ranks(e.grid),nodes=std::max<Real>(1,ranks/e.ranks_per_node);
  out.solve=KernelProxy(w,e);
  if(!w.partial){
    // No measured full-SVD timing is smuggled into the random calibration.
    out.solve=32*Real(w.rows)*w.columns*w.width/(ranks*e.threads*1e9L);
  }else if(context.profile==Profile::kLingSheng202611){
    const TimingSample* best=nullptr;
    for(const auto& s:Calibration()){
      // Do not infer thread scaling or certification from another machine.
      if(s.threads!=e.threads||s.ranks_per_node!=e.ranks_per_node||s.tile!=e.tile)continue;
      const Real shape=std::max(LogDistance(w.rows,s.m),LogDistance(w.columns,s.n));
      const Real width=LogDistance(w.width,s.width),rank=LogDistance(Size(ranks),Ranks(s.grid));
      if(shape>1||width>1||rank>1||LogDistance(e.grid[0],s.grid[0])>1||LogDistance(e.grid[1],s.grid[1])>1)continue;
      const Real d=2*shape+width+rank+LogDistance(e.grid[0],s.grid[0])+LogDistance(e.grid[1],s.grid[1])+
          0.25L*LogDistance(Ranks(e.core),Ranks(s.core))+0.25L*std::abs(Real(w.powers)-s.powers);
      if(d<out.sample_distance){out.sample_distance=d;best=&s;}
    }
    if(best){
      Work reference{best->m,best->n,best->prefix,best->width,best->powers,true};
      Execution execution{best->threads,best->ranks_per_node,best->grid,best->tile,best->core};
      out.solve*=best->solve/KernelProxy(reference,execution);
      out.calibrated=true;out.sample_job=best->job;
    }
  }
  // One complex candidate certificate: retained triplets + orthogonality +
  // spectral/probe work. Number of retries is spectrum-dependent and unknown.
  // Bound/projection operations already in solve must not be counted twice.
  if(w.partial){
    const Real flops=16*Real(w.rows)*w.columns*w.prefix+
        16*Real(w.rows+w.columns)*w.prefix*w.prefix;
    out.certificate=flops/(ranks*e.threads*1e9L)+
        16*Real(w.prefix)*(Real(w.rows)/e.grid[0]+Real(w.columns)/e.grid[1])/5e8L;
  }
  // Current certified runs are a performance prior, never an acceptance rule.
  // Keep effort and the complete execution tuple exact; only permit the small
  // charge imbalance between predicted and observed dimensions (2% per axis).
  // Do not infer q, prefix, retries or attainable precision from timing data.
  if(w.partial&&context.profile==Profile::kLingSheng202611){
    for(const auto& s:QualifiedCalibration()){
      if(e.threads!=s.threads||e.ranks_per_node!=s.ranks_per_node||e.grid!=s.grid||
          e.tile!=s.tile||e.core!=s.core||w.width!=s.width||w.prefix!=s.prefix||w.powers!=s.powers||
          LogDistance(w.rows,s.m)>std::log2(1.02L)||LogDistance(w.columns,s.n)>std::log2(1.02L))continue;
      const Work reference{s.m,s.n,s.prefix,s.width,s.powers,true};
      out.solve=s.solve*KernelProxy(w,e)/KernelProxy(reference,e);
      // A narrow shape interpolation only; certificate difficulty is unknown.
      out.certificate=s.certificate*Real(w.rows)*w.columns/(Real(s.m)*s.n);
      out.calibrated=true;out.current_execution_evidence=true;out.sample_job=s.job;
      out.sample_distance=LogDistance(w.rows,s.m)+LogDistance(w.columns,s.n);
      break;
    }
  }
  const Layout target{e.grid,e.tile,context.first_rank};
  const auto route=[&](Real bytes,const Layout& other){
    if(SameLayout(target,other))return Real{0};
    // Unknown rank order/communicator identity is never considered zero-copy.
    const Real peers=other.known?std::max<Real>(ranks,Ranks(other.grid)):ranks;
    return bytes/(nodes*context.network_bytes_per_node_second)+
        2*bytes/(nodes*context.memory_bytes_per_node_second)+2e-5L*peers;
  };
  out.redistribution=route(16*Real(w.rows)*w.columns,context.input);
  const Real factor_bytes=16*Real(w.prefix)*(Real(w.rows)+w.columns);
  out.redistribution+=context.direct_split?factor_bytes/(nodes*context.network_bytes_per_node_second):route(factor_bytes,context.output);
  if(!std::isfinite(out.Total()))throw std::overflow_error("nonfinite resource estimate");
  return out;
}
} // namespace sam::resource
#include "planning/zn_resource_calibration.h"
