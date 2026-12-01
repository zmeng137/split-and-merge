#ifndef SAM_MPO_MEASUREMENT_CHECKPOINT_READER_ZN_RESUME_PROGRAM_H_
#define SAM_MPO_MEASUREMENT_CHECKPOINT_READER_ZN_RESUME_PROGRAM_H_
#include "distributed/swap_program.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cstring>

namespace sam::benchmark::mpo_checkpoint_reader {
// Both programs must already have passed deterministic authentication.
// Compare each completed operation with its shape bounds and exact angle.
inline std::size_t ValidateZnResumeProgramPrefix(const distributed::SwapProgram& saved,
    const distributed::SwapProgram& target,std::size_t prefix_operations) {
  using distributed::SwapLayout;
  using distributed::SwapOperation;
  using Kind=distributed::SwapOperationKind;
  const auto layout_equal=[](const SwapLayout& a,const SwapLayout& b) {
    return a.columns==b.columns&&a.center==b.center&&a.bond_bounds==b.bond_bounds&&
        a.physical_cut_bounds==b.physical_cut_bounds&&a.physical_dimensions==b.physical_dimensions&&
        a.tensor_elements_bounds==b.tensor_elements_bounds&&a.total_elements_bound==b.total_elements_bound;
  };
  const auto op_equal=[&](const SwapOperation& a,const SwapOperation& b) {
    const auto edge_equal=[](const auto& x,const auto& y){return x.first==y.first&&x.second==y.second;};
    return a.kind==b.kind&&a.step==b.step&&a.matching==b.matching&&a.index==b.index&&
        a.target_center==b.target_center&&a.columns==b.columns&&a.left_columns==b.left_columns&&
        a.right_columns==b.right_columns&&a.absorb==b.absorb&&
        std::equal(a.edges.begin(),a.edges.end(),b.edges.begin(),b.edges.end(),edge_equal)&&
        std::memcmp(&a.angle,&b.angle,sizeof(double))==0&&layout_equal(a.before,b.before)&&
        layout_equal(a.after,b.after)&&a.matrix_rows_bound==b.matrix_rows_bound&&
        a.matrix_columns_bound==b.matrix_columns_bound&&a.factor_rank_bound==b.factor_rank_bound;
  };
  auto a=distributed::SwapSpecToJson(saved.spec),b=distributed::SwapSpecToJson(target.spec);
  a.at("evolution").erase("steps");b.at("evolution").erase("steps");
  // An authenticated fixed partition route has the same prefix contract as
  // an automatic route. The serialized specification still binds the route
  // kind/partitions, and every completed operation is compared below.
  if(a.dump()!=b.dump())
    throw local::LocalInputError("Zn resume physics or numerical specification differs");
  if(!prefix_operations||prefix_operations>saved.operations.size()||prefix_operations>target.operations.size()||
     !layout_equal(saved.initial_layout,target.initial_layout)||
     saved.operations[prefix_operations-1].kind!=Kind::kMeasurement||
     !std::equal(saved.operations.begin(),saved.operations.begin()+prefix_operations,target.operations.begin(),op_equal))
    throw local::LocalInputError("Zn resume completed operation prefix differs");
  return prefix_operations;
}
inline std::size_t ValidateZnResumeProgramPrefix(const distributed::SwapProgram& saved,
    const distributed::SwapProgram& target) {
  if(saved.operations.empty()||saved.spec.steps>target.spec.steps||saved.operations.back().step!=saved.spec.steps)
    throw local::LocalInputError("Zn resume original final measurement boundary differs");
  return ValidateZnResumeProgramPrefix(saved,target,saved.operations.size());
}
} // namespace sam::benchmark::mpo_checkpoint_reader
#endif
