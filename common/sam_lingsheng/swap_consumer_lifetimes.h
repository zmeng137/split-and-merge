#ifndef SAM_LINGSHENG_SWAP_CONSUMER_LIFETIMES_H_
#define SAM_LINGSHENG_SWAP_CONSUMER_LIFETIMES_H_
#include "distributed/swap_program.h"
#include <algorithm>
#include <optional>
namespace sam::lingsheng::detail {
struct SwapNumericalConsumer {std::size_t ordinal=0,index=0;};
// Follow one allocation's physical labels to its first real matrix consumer.
// Independent gate work and moment snapshots end producer placement affinity.
inline std::optional<SwapNumericalConsumer> SwapNextStorageBoundary(
    const distributed::SwapProgram& program,std::size_t ordinal,
    std::vector<std::size_t> columns,bool matrix_only=false) {
  using K=distributed::SwapOperationKind;using S=std::size_t;
  std::sort(columns.begin(),columns.end());
  for(S j=ordinal+1;j<program.operations.size();++j) {
    const auto& op=program.operations[j];S index=op.before.columns.size();
    for(S i=0;i<op.before.columns.size();++i) {
      auto labels=op.before.columns[i];std::sort(labels.begin(),labels.end());
      if(labels==columns){index=i;break;}
    }
    if(index==op.before.columns.size())return std::nullopt;
    if(!matrix_only&&(op.kind==K::kRX||op.kind==K::kMeasurement))return SwapNumericalConsumer{j,index};
    if(!matrix_only&&op.kind==K::kZZ)for(const auto& edge:op.edges)for(auto site:{edge.first,edge.second})
      if(std::binary_search(columns.begin(),columns.end(),site/program.spec.grid.rows+1))return SwapNumericalConsumer{j,index};
    if((op.kind==K::kSplit&&op.index==index)||
       (op.kind==K::kMerge&&(op.index==index||op.index+1==index))||
       (op.kind==K::kMoveCenter&&(op.index==index||op.target_center==index)))return SwapNumericalConsumer{j,index};
  }
  return std::nullopt;
}
inline std::optional<SwapNumericalConsumer> SwapNextNumericalConsumer(
    const distributed::SwapProgram& program,std::size_t ordinal,
    const std::vector<std::size_t>& columns) {
  const auto next=SwapNextStorageBoundary(program,ordinal,columns);
  if(!next)return std::nullopt;
  using K=distributed::SwapOperationKind;const auto kind=program.operations.at(next->ordinal).kind;
  return kind==K::kMerge||kind==K::kSplit||kind==K::kMoveCenter?next:std::nullopt;
}
// Distinct tensor allocations may share a bank only when their next touching
// numerical operation consumes them together. A permutation only relabels
// physical axes; gates and moments need independent live block residency.
inline std::optional<std::size_t> SwapImmediateMergeConsumer(
    const distributed::SwapProgram& program,std::size_t ordinal,
    std::vector<std::size_t> first,std::vector<std::size_t> second) {
  using K=distributed::SwapOperationKind;using S=std::size_t;
  std::sort(first.begin(),first.end());std::sort(second.begin(),second.end());
  if(first==second)return std::nullopt;
  for(S j=ordinal+1;j<program.operations.size();++j) {
    const auto& op=program.operations[j];
    const auto find=[&](const auto& labels) {
      for(S i=0;i<op.before.columns.size();++i) {
        auto columns=op.before.columns[i];std::sort(columns.begin(),columns.end());
        if(columns==labels)return i;
      }
      return op.before.columns.size();
    };
    const auto a=find(first),b=find(second),missing=op.before.columns.size();
    if(a==missing||b==missing)return std::nullopt;
    const auto touches=[&](S index){return index==a||index==b;};
    if(op.kind==K::kRX||op.kind==K::kMeasurement)return std::nullopt;
    if(op.kind==K::kZZ)for(const auto& edge:op.edges)for(auto site:{edge.first,edge.second}) {
      const auto column=site/program.spec.grid.rows+1;
      if(std::binary_search(first.begin(),first.end(),column)||std::binary_search(second.begin(),second.end(),column))return std::nullopt;
    }
    if(op.kind==K::kMerge&&(touches(op.index)||touches(op.index+1))) {
      if((op.index==a&&op.index+1==b)||(op.index==b&&op.index+1==a))return j;
      return std::nullopt;
    }
    if((op.kind==K::kSplit&&touches(op.index))||
       (op.kind==K::kMoveCenter&&(touches(op.index)||touches(op.target_center))))return std::nullopt;
  }
  return std::nullopt;
}
inline bool SwapSharedConsumerBank(const distributed::SwapProgram& program,
    std::size_t ordinal,std::uint64_t first_owner,const std::vector<std::size_t>& first,
    std::uint64_t second_owner,const std::vector<std::size_t>& second) {
  return first_owner==second_owner&&bool(SwapImmediateMergeConsumer(program,ordinal,first,second));
}
}
#endif
