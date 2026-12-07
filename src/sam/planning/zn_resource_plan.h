#pragma once
#include "symmetry/zn_partial_effort.h"
#include "planning/zn_resource_cost.h"
#include "symmetry/distributed/sector_parallel/sector_group_plan.h"

namespace sam::resource {
struct Lattice {Size height=0,columns=0,chi=0,order=7;};
struct Shape {Size rows=0,columns=0,left_bond=0,right_bond=0;};
inline Size BoundedPower(Size base,Size exponent,Size bound){
  Size value=1;
  for(Size i=0;i<exponent&&value<bound;++i){
    if(value>bound/base)return bound;
    value=std::min(bound,value*base);
  }
  return value;
}
inline std::vector<Shape> PredictSingleColumn(const Lattice& lattice){
  if(!lattice.height||lattice.height>=std::numeric_limits<Size>::digits||
      lattice.columns<2||lattice.columns>65536||!lattice.chi||!lattice.order||lattice.order>65536)
    throw std::invalid_argument("invalid single-column lattice/chi/order");
  const Size d=Size{1}<<lattice.height;
  std::vector<Shape> shapes;shapes.reserve(lattice.columns-1);
  for(Size i=0;i+1<lattice.columns;++i){
    const Size left=BoundedPower(d,std::min(i,lattice.columns-i),lattice.chi);
    const Size right=BoundedPower(d,std::min(i+2,lattice.columns-i-2),lattice.chi);
    const Size m=Ceil(Multiply(d,left),lattice.order),n=Ceil(Multiply(d,right),lattice.order);
    (void)Multiply(Multiply(m,n),16);
    shapes.push_back({m,n,left,right});
  }
  return shapes;
}
struct Hardware {
  Size max_nodes=0,cores_per_node=0,memory_per_node=0,reserve_per_node=0;
  Size fixed_nodes=0;
  std::vector<Size> ranks_per_node,threads;
  std::vector<Size> tiles{32};
  Profile profile=Profile::kAnalytic;
  bool automatic_core=true;
  bool custom_effort=false;
  sam::local::ZnPartialEffortPolicy effort{};
};
struct LaunchPlan {
  Size nodes=0,ranks_per_node=0,threads=0,tile=0,groups=0,group_ranks=0,chi=0;
  Grid parent_grid{},group_grid{},core_grid{};
  Size peak_estimate_per_node=0,prefix=0,width=0,powers=0;
  double tolerance=1e-10;
  Real cut_seconds=0;
  bool calibrated=false;
  bool current_execution_evidence=false;
  std::vector<Grid> group_grids;
  std::vector<Size> group_sizes;
};
// Upper matrix-resident envelope (one input world copy, group copy, factors,
// range/work arrays and owner core); retries and vendor queried workspaces
// remain runtime-admitted. Include all MPS tensors; edges reduce this sum.
inline Size MpsBytes(const Lattice& lattice){
  const Size d=Size{1}<<lattice.height;Size bytes=0;
  for(Size i=0;i<lattice.columns;++i){
    const Size l=BoundedPower(d,std::min(i,lattice.columns-i),lattice.chi);
    const Size r=BoundedPower(d,std::min(i+1,lattice.columns-i-1),lattice.chi);
    bytes=Add(bytes,Multiply(Ceil(Multiply(Multiply(l,r),d),lattice.order),16));
  }
  return bytes;
}
inline LaunchPlan PlanSingleColumn(const Lattice& lattice,const Hardware& hw,double tolerance=1e-10){
  using namespace sam::platform::detail;
  const auto shapes=PredictSingleColumn(lattice);
  if(!hw.max_nodes||hw.max_nodes>65536||hw.fixed_nodes>hw.max_nodes||!hw.cores_per_node||hw.memory_per_node<=hw.reserve_per_node||
      hw.ranks_per_node.empty()||hw.ranks_per_node.size()!=hw.threads.size()||hw.tiles.empty()||
      !std::isfinite(tolerance)||tolerance<0||tolerance>=1)
    throw std::invalid_argument("explicit hardware, matched R/T pairs and physical tolerance required");
  if(Multiply(Multiply(hw.max_nodes,hw.threads.size()),hw.tiles.size())>50000)
    throw std::invalid_argument("resource search exceeds bounded candidate budget; narrow RT/tile choices");
  const auto shape=*std::max_element(shapes.begin(),shapes.end(),[](auto a,auto b){
    return Real(a.rows)*a.columns<Real(b.rows)*b.columns;});
  const auto policy=hw.custom_effort?hw.effort:sam::local::ZnDefaultPartialEffort(lattice.chi);
  const auto descriptor=sam::local::ZnPlanInitialSvdWork(shape.rows,shape.columns,lattice.chi,lattice.order,tolerance,policy);
  const auto seed=descriptor.prefix;
  const bool partial=descriptor.partial;
  const Size prefix=partial?seed.cap:std::min({lattice.chi,shape.rows,shape.columns});
  const Size width=partial?Add(seed.cap,seed.extra):std::min(shape.rows,shape.columns);
  const Size powers=partial?descriptor.powers:0;
  const Size mps=MpsBytes(lattice),allowed=hw.memory_per_node-hw.reserve_per_node;
  LaunchPlan best;Real score=std::numeric_limits<Real>::infinity();
  for(Size pair=0;pair<hw.threads.size();++pair){
    const Size rpn=hw.ranks_per_node[pair],threads=hw.threads[pair];
    if(!rpn||!threads||rpn>hw.cores_per_node/threads)continue;
    for(Size nodes=hw.fixed_nodes?hw.fixed_nodes:1;nodes<=hw.max_nodes;++nodes){
      if(hw.fixed_nodes&&nodes!=hw.fixed_nodes)break;
      const Size ranks=Multiply(nodes,rpn);if(ranks>Size(INT_MAX))continue;
      for(Size tile:hw.tiles){
        if(!tile||tile>Size(INT_MAX))continue;
        std::vector<SectorGridWork> work(lattice.order,{shape.rows,shape.columns,tile,prefix,width,powers,partial});
        // Whole-node groups reduce cross-group NUMA/network interference.
        const Size count=std::min(lattice.order,nodes);
        const auto groups=PlanSectorGroups(work,ranks,{count,false,rpn,false});
        LaunchPlan trial;trial.nodes=nodes;trial.ranks_per_node=rpn;trial.threads=threads;trial.tile=tile;
        trial.groups=count;trial.parent_grid=SquareGrid(ranks);trial.chi=lattice.chi;trial.tolerance=tolerance;
        trial.prefix=prefix;trial.width=width;trial.powers=powers;trial.calibrated=true;trial.group_sizes=groups.sizes;
        trial.current_execution_evidence=true;
        bool admitted=true;
        for(Size g=0;g<count;++g){
          std::vector<SectorGridWork> assigned;
          for(Size q=0;q<work.size();++q)if(groups.assignment[q]==g)assigned.push_back(work[q]);
          SectorGridOptions options;options.ranks=groups.sizes[g];options.mode=SectorGridMode::kAuto;
          options.resource.profile=hw.profile;options.resource.input={trial.parent_grid,tile,0};
          options.resource.output=options.resource.input;options.resource.first_rank=groups.starts[g];
          options.resource.direct_split=true;options.resource_threads=threads;options.resource_ranks_per_node=rpn;
          options.resource_core_mode=hw.automatic_core?1:0;
          // Production's single-group shortcut uses the parent session and
          // does not instantiate a separately optimized grid.
          if(count==1){options.mode=SectorGridMode::kForcedRows;options.forced_rows=trial.parent_grid[0];}
          const Size source=Multiply(Multiply(LocalExtent(shape.rows,tile,trial.parent_grid[0]),
              LocalExtent(shape.columns,tile,trial.parent_grid[1])),Multiply(16,lattice.order));
          options.parent_input_bytes=Add(source,Ceil(mps,ranks));
          options.maximum_local_bytes=allowed/rpn;
          SectorGridPlan chosen;
          try{chosen=PlanSectorGrid(assigned,options);}catch(const std::invalid_argument&){admitted=false;break;}
          trial.group_grids.push_back(chosen.grid);
          trial.peak_estimate_per_node=std::max(trial.peak_estimate_per_node,Multiply(chosen.selected.maximum_local_bytes,rpn));
          trial.calibrated&=chosen.selected.calibrated;
          trial.current_execution_evidence&=chosen.selected.current_execution_evidence;
          if(chosen.selected.estimated_seconds>=trial.cut_seconds){
            trial.cut_seconds=chosen.selected.estimated_seconds;trial.group_grid=chosen.grid;trial.group_ranks=groups.sizes[g];
          }
        }
        if(!admitted)continue;
        trial.core_grid=hw.automatic_core?AutomaticCoreGrid(width,trial.group_ranks,threads):Grid{1,1};
        // No retry count or trajectory duration can be inferred from shape.
        // An uncertainty premium avoids calling an extrapolation a benchmark.
        const Real cost=trial.cut_seconds*(trial.calibrated?1.15L:1.5L);
        if(!best.nodes||(trial.current_execution_evidence!=best.current_execution_evidence?
            trial.current_execution_evidence:cost<score)){best=trial;score=cost;}
      }
    }
  }
  if(!best.nodes)throw std::invalid_argument("no N/R/T/grid satisfies initial matrix memory envelope");
  return best;
}
} // namespace sam::resource
