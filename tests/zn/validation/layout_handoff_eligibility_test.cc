#include "mps/swap/swap_program.h"
#include "symmetry/distributed/zn_merge_cut_handoff.h"
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace {
using namespace sam::distributed;
using sam::platform::detail::FindZnMergeCutHandoff;
using S=std::size_t;
using Kind=SwapOperationKind;
void Check(bool value,const char* message){if(!value)throw std::runtime_error(message);}

SwapLayout Layout(S center,SwapBlocks columns) {
  SwapLayout out;
  out.center=center;out.columns=std::move(columns);
  for(const auto& block:out.columns){
    out.physical_dimensions.push_back(S{1}<<(3*block.size()));
    out.tensor_elements_bounds.push_back(out.physical_dimensions.back());
    out.total_elements_bound+=out.tensor_elements_bounds.back();
  }
  out.bond_bounds.assign(out.columns.size()+1,1);
  out.physical_cut_bounds=out.bond_bounds;
  return out;
}
SwapProgram Chain(S source_left,S target_left,bool permute) {
  SwapProgram p;p.spec.automatic_route=true;
  const SwapColumns source{2,4,3},target=permute?SwapColumns{3,2,4}:source;
  const auto part=[](const SwapColumns& columns,S cut){
    return SwapBlocks{{5},SwapColumns(columns.begin(),columns.begin()+cut),
      SwapColumns(columns.begin()+cut,columns.end()),{1}};
  };
  SwapOperation merge;merge.kind=Kind::kMerge;merge.index=1;
  merge.before=Layout(2,part(source,source_left));merge.after=Layout(1,{{5},source,{1}});
  p.operations.push_back(merge);
  if(permute){
    SwapOperation reorder;reorder.kind=Kind::kPermute;reorder.index=1;
    reorder.columns=target;reorder.before=merge.after;reorder.after=Layout(1,{{5},target,{1}});
    p.operations.push_back(reorder);
  }
  SwapOperation split;split.kind=Kind::kSplit;split.index=1;
  split.before=p.operations.back().after;split.after=Layout(2,part(target,target_left));
  split.left_columns=split.after.columns[1];split.right_columns=split.after.columns[2];
  p.operations.push_back(split);
  return p;
}
}
int main(){
  try{
    for(S source:{1,2})for(S target:{1,2})for(bool permute:{false,true}){
      const auto p=Chain(source,target,permute);
      const auto found=FindZnMergeCutHandoff(p,0);
      Check(bool(found),"exact adjacent grouped merge/cut was not retained");
      Check(found->source_left_width==source&&found->target_left_width==target&&
            found->next_operation==1&&found->split_operation==1+S(permute),
            "retained-pair cut or operation ordinal differs");
      Check(!FindZnMergeCutHandoff(p,p.operations.size()),"out-of-range schedule was accepted");
    }
    const auto reject=[](auto change){
      auto p=Chain(1,2,true);change(p);
      Check(!FindZnMergeCutHandoff(p,0),"invalid schedule was eligible");
    };
    reject([](auto& p){p.spec.automatic_route=false;});
    reject([](auto& p){p.operations.resize(1);});
    reject([](auto& p){p.operations.pop_back();});
    for(auto kind:{Kind::kRX,Kind::kZZ,Kind::kMeasurement,Kind::kMoveCenter})
      reject([&](auto& p){p.operations.insert(p.operations.begin()+1,SwapOperation{});
        p.operations[1].kind=kind;});
    reject([](auto& p){p.operations.back().index=2;});
    reject([](auto& p){p.operations[1].before.center=0;});
    reject([](auto& p){++p.operations[1].before.bond_bounds[1];});
    reject([](auto& p){++p.operations[1].before.physical_cut_bounds[1];});
    reject([](auto& p){++p.operations[1].before.physical_dimensions[1];});
    reject([](auto& p){++p.operations[1].before.tensor_elements_bounds[1];});
    reject([](auto& p){++p.operations[1].before.total_elements_bound;});
    reject([](auto& p){++p.operations.back().before.total_elements_bound;});
    reject([](auto& p){++p.operations.back().step;});
    reject([](auto& p){p.operations[0].after.columns[0]={8};});
    reject([](auto& p){p.operations[1].columns={3,2,2};});
    reject([](auto& p){std::swap(p.operations.back().left_columns[0],p.operations.back().left_columns[1]);});
    reject([](auto& p){p.operations.back().after.columns[3]={7};});
    std::puts("layout handoff eligibility PASS (8 valid chains and rejection cases)");
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
