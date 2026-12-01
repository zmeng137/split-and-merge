#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_BOUNDARY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_BOUNDARY_H_
#include "checkpoint_reader/zn_resume_program.h"
#include <optional>

namespace sam::mpo_measurement::live {
struct ForwardPlan {
  std::size_t step,operation; // operation is the zero-based source measurement ordinal
  std::optional<distributed::SwapProgram> prefix;
};

// full is the output of ParseAuthenticatedSwapProgram on the agreed, pinned input.
inline ForwardPlan PlanForward(const distributed::SwapProgram& full,std::size_t depth){
  using Kind=distributed::SwapOperationKind;
  using benchmark::mpo_checkpoint_reader::ValidateZnResumeProgramPrefix;
  if(depth>full.spec.steps||full.operations.size()<2)
    throw local::LocalInputError("MPO invalid reverse depth or full program");
  if(!depth)return {full.spec.steps,full.operations.size()-1,{}};
  const auto step=full.spec.steps-depth;
  if(step){
    auto spec=full.spec;spec.steps=step;
    auto prefix=distributed::CompileSwapProgram(spec);
    const auto end=ValidateZnResumeProgramPrefix(prefix,full);
    return {step,end-1,std::move(prefix)};
  }
  if(full.spec.initial.kind!="uniform_ry"||full.spec.grid.rows<3||full.spec.grid.rows>10||
     full.operations[0].kind!=Kind::kInitialize||full.operations[1].kind!=Kind::kMeasurement||
     full.operations[1].step!=0)
    throw local::LocalInputError("MPO unsupported initial measurement boundary");
  for(const auto& site:full.operations[1].after.columns)
    if(site.empty()||site.size()>2)throw local::LocalInputError("MPO unsupported initial site width");
  return {0,1,{}};
}
} // namespace sam::mpo_measurement::live
#endif
