#include "planning/zn_resource_plan.h"
#include "symmetry/distributed/sector_parallel/sector_completion_plan.h"
#include <cassert>
#include <cmath>
#include <iostream>
int main(){
  using namespace sam::resource;
  Work work{299638,299664,4096,8192,8,true};
  CostContext context;context.profile=Profile::kLingSheng202611;
  Execution small{32,16,{16,24},32,{4,8}},large{32,16,{20,28},32,{4,8}};
  context.input=context.output={small.grid,32,0};
  const auto a=Estimate(work,small,context);
  context.input=context.output={large.grid,32,0};
  const auto b=Estimate(work,large,context);
  // Independently aggregated, non-overlapping native stage timers (2259398/2259259).
  // Routing/dispatch remainder is not silently folded into solver or certificate.
  assert(std::abs(a.solve-3237.8166425L)<1e-3L);
  assert(std::abs(a.certificate-120.2830858L)<1e-3L);
  assert(std::abs(b.solve-3539.8238026L)<1e-3L);
  assert(std::abs(b.certificate-119.4752463L)<1e-3L);
  assert(a.Total()<b.Total());
  {
    using namespace sam::platform::detail;
    const std::vector<SectorGridWork> workset{{299638,299664,32,4096,8192,8,true}};
    SectorCompletionOptions opts;opts.grid.ranks=560;opts.grid.mode=SectorGridMode::kAuto;
    opts.grid.resource=context;opts.grid.resource_threads=32;opts.grid.resource_ranks_per_node=16;
    opts.grid.resource_core_mode=1;opts.rank_total_bytes.assign(560,std::numeric_limits<Size>::max());
    const auto regular=PlanSectorGrid(workset,opts.grid);
    const auto oriented=completion_detail::ChooseGrid(workset,0,560,1,opts,
        completion_detail::CommonScale(workset),false);
    assert(regular.grid==large.grid&&oriented.plan.grid==regular.grid);
  }
  assert(a.current_execution_evidence&&b.current_execution_evidence);
  auto other=work;other.powers=16;
  assert(!Estimate(other,small,context).current_execution_evidence);
  other=work;other.rows/=2;
  assert(!Estimate(other,small,context).current_execution_evidence);
  context.input={{8,48},64,0};context.output=context.input;
  const auto routed=Estimate(work,small,context);
  assert(routed.redistribution>0&&routed.Total()>a.Total());
  Hardware hw;hw.max_nodes=3;hw.fixed_nodes=2;hw.cores_per_node=512;
  hw.memory_per_node=440ULL<<30;hw.reserve_per_node=40ULL<<30;
  hw.ranks_per_node={16,32};hw.threads={32,16};
  assert(PlanSingleColumn({7,8,1024,7},hw).nodes==2);
  hw.fixed_nodes=1;
  const auto single=PlanSingleColumn({7,8,1024,7},hw);
  assert(single.group_grids.size()==1&&single.group_grid==single.parent_grid);
  hw.fixed_nodes=4;bool rejected=false;
  try{(void)PlanSingleColumn({7,8,1024,7},hw);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected);
  std::cout<<"PASS current qualified solve/certificate evidence and explicit layout cost\n";
}
