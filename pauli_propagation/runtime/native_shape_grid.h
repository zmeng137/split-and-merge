#ifndef SAM_MPO_MEASUREMENT_NATIVE_SHAPE_GRID_H_
#define SAM_MPO_MEASUREMENT_NATIVE_SHAPE_GRID_H_
#include "native_lane_cost.h"
namespace sam::mpo_measurement::shape_grid {
using S=std::size_t;
using Grid=std::array<S,2>;
struct Cost {
  double macs=0,scan=0,wire=0,route=0,stage=0,publish=0;
  Grid grid{1,1};
  void Add(S m,S n,S k,S repetitions,S tile,bool bra){
    const auto local=[&](S extent,S ranks){return double(lane_cost::OwnerBound(extent,ranks,tile));};
    const double a=bra?local(k,grid[0])*local(m,grid[1]):local(m,grid[0])*local(k,grid[1]);
    const double b=local(k,grid[0])*local(n,grid[1]),c=local(m,grid[0])*local(n,grid[1]);
    macs+=local(m,grid[0])*local(n,grid[1])*double(k)*repetitions;
    scan+=(a+b+c)*repetitions;
    // SUMMA broadcast-volume proxy; not measured network seconds.
    wire+=(double(m)*k*(grid[1]-1)+double(k)*n*(grid[0]-1))*repetitions;
  }
  double Traffic()const{return wire+route+stage+publish;}
  void Maximum(const Cost& other){macs=std::max(macs,other.macs);scan=std::max(scan,other.scan);
    wire=std::max(wire,other.wire);route=std::max(route,other.route);
    stage=std::max(stage,other.stage);publish=std::max(publish,other.publish);}
};
template<class Evaluate> Grid Choose(S size,Grid reference,Evaluate evaluate){
  if(!size||!reference[0]||size/reference[0]!=reference[1]||size%reference[0])
    throw std::invalid_argument("shape grid dimensions");
  const auto base=evaluate(reference);
  if(!(base.macs>0&&base.scan>0))return reference;
  const auto score=[&](const Cost& c){
    // The actual route/transfer descriptors bound the geometric tradeoff.
    // Reference is the output-aware grid, not a previously measured case.
    const bool routed=base.route+base.stage+base.publish>0;
    if(!std::isfinite(c.macs+c.scan+c.Traffic())||c.macs>1.25*base.macs||
        (base.Traffic()>0&&c.Traffic()>(routed?1.25:2.)*base.Traffic()))
      return std::numeric_limits<double>::infinity();
    return c.macs/base.macs+c.scan/base.scan+(base.Traffic()>0?(routed?.75:.25)*c.Traffic()/base.Traffic():0.);
  };
  Grid best=reference;double value=score(base);
  S trials=0;
  for(S rows=1;rows<=size/rows;++rows){
    if(++trials>65536)return reference; // Bound planner work, never truncate the calculation.
    if(size%rows)continue;
    for(Grid g:{Grid{rows,size/rows},Grid{size/rows,rows}}){
      if(g==reference)continue;
      const double candidate=score(evaluate(g));
      if(candidate<value*.999999){value=candidate;best=g;}
    }
  }
  return best;
}
}
#endif
