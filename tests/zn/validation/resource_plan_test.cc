#include "planning/zn_resource_plan.h"
#include "symmetry/distributed/sector_parallel/sector_grid_plan.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

template<class F> void Reject(F f) { bool caught=false; try {f();} catch(const std::exception&) {caught=true;} assert(caught); }
int main() {
  using namespace sam::resource;
  // Independent small-state counting: two physical columns adjacent to each
  // cut, with exterior dimensions bounded by the number of binary states.
  for(Size h=1;h<=4;++h)for(Size columns=2;columns<=6;++columns){
    const auto shapes=PredictSingleColumn({h,columns,19,7});
    assert(shapes.size()==columns-1);
    for(Size i=0;i<shapes.size();++i){
      Size left_states=1,right_states=1,left_complement=1,right_complement=1;
      for(Size k=0;k<h*i;++k)left_states*=2;
      for(Size k=0;k<h*(columns-i-2);++k)right_states*=2;
      for(Size k=0;k<h*(columns-i);++k)left_complement*=2;
      for(Size k=0;k<h*(i+2);++k)right_complement*=2;
      const auto rows=(std::min({Size{19},left_states,left_complement})*(Size{1}<<h)+6)/7;
      const auto cols=(std::min({Size{19},right_states,right_complement})*(Size{1}<<h)+6)/7;
      assert(shapes[i].rows==rows&&shapes[i].columns==cols);
    }
  }
  const auto shapes=PredictSingleColumn({7,8,16384,7});
  assert(shapes[3].rows==299594&&shapes[3].columns==299594);
  Reject([]{PredictSingleColumn({0,8,1024,7});});
  Reject([]{PredictSingleColumn({sizeof(Size)*8,8,1024,7});});
  Reject([]{PredictSingleColumn({40,8,std::numeric_limits<Size>::max(),7});});
  Layout a{{8,8},32,0},b=a;
  assert(SameLayout(a,b)); b.first_rank=1; assert(!SameLayout(a,b));
  b=a;b.tile=64;assert(!SameLayout(a,b));
  b=a;b.grid={4,16};assert(!SameLayout(a,b));
  Work w{119808,119808,1638,3276,8,true};
  Execution e{32,16,{8,8},32,{1,1}};
  CostContext c; c.profile=Profile::kLingSheng202611;c.input=a;c.output=a;
  auto same=Estimate(w,e,c);assert(same.calibrated&&same.redistribution==0);
  c.input=b;c.output=b;
  auto moved=Estimate(w,e,c);assert(moved.redistribution>0&&moved.Total()>same.Total());
  assert(moved.certificate>0&&moved.solve>0);
  assert(std::abs(moved.Total()-(moved.solve+moved.certificate+moved.redistribution))<1e-9L);
  // Exact saved shape is evidence, an unrelated shape is a model prediction.
  w.rows=512;w.columns=700;w.prefix=32;w.width=64;
  assert(!Estimate(w,e,c).calibrated);
  for(Size width:{64,513,3000,8192})for(Size parent:{1,3,14,64,1120}){
    auto core=AutomaticCoreGrid(width,parent,16);
    assert(core[0]&&core[1]&&core[0]*core[1]<=parent&&core[0]*core[1]<=width);
  }
  Hardware hw;hw.max_nodes=4;hw.cores_per_node=512;hw.memory_per_node=440ULL<<30;
  hw.reserve_per_node=40ULL<<30;hw.ranks_per_node={8,16,32};hw.threads={64,32,16};
  auto plan=PlanSingleColumn({7,8,1024,7},hw);
  assert(plan.nodes<=4&&plan.nodes&&plan.ranks_per_node*plan.threads<=512);
  assert(plan.peak_estimate_per_node<=hw.memory_per_node-hw.reserve_per_node);
  assert(plan.group_grid[0]*plan.group_grid[1]==plan.group_ranks);
  assert(plan.chi==1024&&plan.tolerance==1e-10);
  hw.memory_per_node=1;hw.reserve_per_node=0;
  Reject([&]{PlanSingleColumn({7,8,1024,7},hw);});
  // A forced grid remains authoritative even when the empirical model is on.
  sam::platform::detail::SectorGridOptions options;
  options.ranks=64;options.mode=sam::platform::detail::SectorGridMode::kForcedRows;options.forced_rows=4;
  options.resource=c;options.resource_threads=32;options.resource_ranks_per_node=16;
  auto grid=sam::platform::detail::PlanSectorGrid({{119808,119808,32,1638,3276,8,true}},options);
  assert(grid.grid[0]==4&&grid.grid[1]==16&&grid.selected.estimated_seconds>0);
  options.mode=sam::platform::detail::SectorGridMode::kAuto;
  options.resource.input={{4,16},32,0};options.resource.output=options.resource.input;
  options.resource.network_bytes_per_node_second=1e6L;
  const auto with_routes=sam::platform::detail::PlanSectorGrid({{119808,119808,32,1638,3276,8,true}},options);
  assert(with_routes.grid==options.resource.input.grid);
  std::cout<<"PASS shapes, checked memory, layout identity, calibrated total cost, NRT, core groups and runtime planner\n";
}
