#include "profiling/factor_stage_profile.h"
#include "profiling/frontend_event.h"
#include <cassert>
#include <stdexcept>
#include <vector>
using namespace sam::benchmark;
struct Record { FactorStageTransition transition; std::uint64_t active; nlohmann::ordered_json packet; };
int main(){
  std::vector<Record> records;
  factor_stage_observer={&records,[](void* state,const char*) noexcept {
    const auto t=factor_stage_transition;
    if(t.available&&FrontendFactorStage(t.stage)){
      NativeOperationSnapshot op;op.available=true;op.active=true;op.instance=1;op.metadata.kind="split";
      static_cast<std::vector<Record>*>(state)->push_back({t,factor_stage_counters[static_cast<std::size_t>(t.stage)].active,
          FrontendEventJson(op,t,"factor_boundary",FactorStageClock(),0,1)});
    }
  },FactorStageClock};
  // All boundaries occur well inside the diagnostic 30-second sampling gate.
  {ScopedFactorStage outer(FactorStage::kQrLq);
    {ScopedFactorStage qr(FactorStage::kOrthogonalFactor);}
    {ScopedFactorStage q(FactorStage::kOrthogonalGenerateQ);}}
  {ScopedFactorStage svd(FactorStage::kNativeSvd);}
  try{ScopedFactorStage svd(FactorStage::kNativeSvd);throw std::runtime_error("expected");}catch(const std::runtime_error&){}
  assert(records.size()==10);
  assert(records[2].packet["active_factor_stages"]["qr_lq"]["active"]==1);
  assert(records[5].packet["active_factor_stages"].empty());
  NativeOperationSnapshot op;op.available=true;op.active=true;op.instance=42;
  op.metadata.kind="center_lq";op.metadata.center_move=true;
  op.metadata.center_from=2;op.metadata.center_to=1;op.metadata.input_shape={256,8192};
  const auto value=FrontendEventJson(op,records[0].transition,"factor_stage_start",UINT64_C(1)<<58,0,1);
  assert(value["schema"]=="sam.frontend_event.v1");
  assert(value["monotonic_ns"].is_string()&&value["phase"]["percent"].is_null());
  assert(value["operation"]["center_to"]==1&&value["operation"]["actual_core_shape"].is_null());
  op.statistics.actual_core_m=8192;op.statistics.actual_core_n=8192;
  op.statistics.actual_core_ranks=16;op.statistics.actual_core_grid_rows=4;op.statistics.actual_core_grid_columns=4;
  const auto svd=FrontendEventJson(op,records[6].transition,"factor_stage_start",UINT64_C(1)<<58,0,2);
  assert(svd["phase"]["kind"]=="svd"&&svd["operation"]["actual_core_shape"][0]==8192);
  assert(svd["operation"]["actual_core_grid"][1]==4&&!svd["global_completion"].get<bool>());
  assert(records[6].transition.stage==FactorStage::kNativeSvd&&records[6].transition.active);
  assert(!records[7].transition.active&&records[7].transition.end_ns>=records[7].transition.begin_ns);
  assert(records[9].transition.failed&&!records[9].transition.active);
  for(const auto& r:records)assert(r.active==static_cast<std::uint64_t>(r.transition.active));
  assert(!factor_stage_transition.available);
  factor_stage_observer={};
  {ScopedFactorStage disabled(FactorStage::kNativeSvd);}
  assert(records.size()==10);
}
