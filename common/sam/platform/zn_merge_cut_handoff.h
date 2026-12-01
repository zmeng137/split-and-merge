#ifndef SAM_PLATFORM_ZN_MERGE_CUT_HANDOFF_H_
#define SAM_PLATFORM_ZN_MERGE_CUT_HANDOFF_H_
#include "distributed/swap_program.h"
#include <algorithm>
#include <optional>

namespace sam::platform::detail {
struct ZnMergeCutHandoff {
  std::size_t source_left_width,target_left_width,next_operation,split_operation;
  bool cut_prepared=false;
};
inline bool SameZnSwapGeometry(const distributed::SwapLayout& a,const distributed::SwapLayout& b){
  return a.center==b.center&&a.bond_bounds==b.bond_bounds&&
      a.physical_cut_bounds==b.physical_cut_bounds&&a.physical_dimensions==b.physical_dimensions&&
      a.tensor_elements_bounds==b.tensor_elements_bounds&&a.total_elements_bound==b.total_elements_bound;
}
inline bool SameZnSwapLayout(const distributed::SwapLayout& a,const distributed::SwapLayout& b){
  return a.columns==b.columns&&SameZnSwapGeometry(a,b);
}
inline bool IsZnOrderedColumnPartition(const distributed::SwapColumns& joined,
    const distributed::SwapColumns& left,const distributed::SwapColumns& right){
  return !left.empty()&&!right.empty()&&left.size()<joined.size()&&
      right.size()==joined.size()-left.size()&&std::equal(left.begin(),left.end(),joined.begin())&&
      std::equal(right.begin(),right.end(),joined.begin()+left.size());
}
inline bool IsZnColumnReplacement(const distributed::SwapBlocks& joined,
    const distributed::SwapBlocks& split,std::size_t site){
  return site<joined.size()&&split.size()>0&&split.size()-1==joined.size()&&
      IsZnOrderedColumnPartition(joined[site],split[site],split[site+1])&&
      std::equal(joined.begin(),joined.begin()+site,split.begin())&&
      std::equal(joined.begin()+site+1,joined.end(),split.begin()+site+2);
}
// Call only after the complete program has been authenticated by deterministic
// rebuild. No look-ahead over even one unrelated operation is permitted.
inline std::optional<ZnMergeCutHandoff> FindZnMergeCutHandoff(
    const distributed::SwapProgram& p,std::size_t at){
  using Kind=distributed::SwapOperationKind;
  using S=std::size_t;
  if(!p.spec.automatic_route||at>=p.operations.size()||p.operations.size()-at<2)return std::nullopt;
  const auto& merge=p.operations[at];const S i=merge.index;
  if(merge.kind!=Kind::kMerge||merge.after.center!=i||
      !IsZnColumnReplacement(merge.after.columns,merge.before.columns,i))return std::nullopt;
  const auto& original=merge.after.columns[i];
  if(original.size()>3)return std::nullopt;
  for(S j=0;j<original.size();++j)
    if(std::find(original.begin(),original.begin()+j,original[j])!=original.begin()+j)return std::nullopt;
  const auto same_step=[&](const auto& op){
    return op.index==i&&op.step==merge.step&&op.matching==merge.matching;
  };
  S cut=at+1;
  const auto& next=p.operations[cut];
  if(!same_step(next)||!SameZnSwapLayout(merge.after,next.before))return std::nullopt;
  if(next.kind==Kind::kPermute){
    if(p.operations.size()-cut<2||!SameZnSwapGeometry(next.before,next.after)||
        next.after.columns.size()!=next.before.columns.size()||
        next.after.columns[i]!=next.columns||
        !std::is_permutation(original.begin(),original.end(),next.columns.begin(),next.columns.end()))
      return std::nullopt;
    for(S j=0;j<next.before.columns.size();++j)
      if(j!=i&&next.before.columns[j]!=next.after.columns[j])return std::nullopt;
    ++cut;
    if(!SameZnSwapLayout(next.after,p.operations[cut].before))return std::nullopt;
  }
  const auto& split=p.operations[cut];
  if(split.kind!=Kind::kSplit||!same_step(split)||
      !IsZnColumnReplacement(split.before.columns,split.after.columns,i)||
      split.after.columns[i]!=split.left_columns||split.after.columns[i+1]!=split.right_columns)
    return std::nullopt;
  return ZnMergeCutHandoff{merge.before.columns[i].size(),split.left_columns.size(),at+1,cut};
}
} // namespace sam::platform::detail
#endif
