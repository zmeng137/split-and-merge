#ifndef SAM_LINGSHENG_SWAP_OPERATION_PLACEMENT_H_
#define SAM_LINGSHENG_SWAP_OPERATION_PLACEMENT_H_
#include "distributed/swap_program.h"
#include "resource/checked_arithmetic.h"
#include "sam_lingsheng/swap_consumer_lifetimes.h"
#include <algorithm>
#include <map>
#include <set>
#include "local/local_errors.h"
#include <string>
#include <vector>
namespace sam::lingsheng::detail {
// Logical contracts describe work, not a permanently reserved tensor pool.
// Lookahead stops at the next matrix consumer and tracks physical labels across
// permutations. A gate window gets an independent contract for each block;
// fragments with no intervening gates may share their next merge contract.
class SwapOperationPlacement {
 public:
  explicit SwapOperationPlacement(const distributed::SwapProgram& program,bool gate_consumer=true,bool independent=false,bool operation_pool=false,bool shared_world=false):program_(program),gate_consumer_(gate_consumer),independent_(independent),shared_world_(shared_world) {if(independent_){if(operation_pool)PlanRegions();else PlanLegacyRegions();}}
  std::uint64_t Compute(std::size_t ordinal) {
    if(shared_world_)return Intern({3});
    if(independent_)return region_compute_.at(ordinal);
    const auto& op=program_.operations.at(ordinal);
    std::vector<std::uint64_t> key{0,static_cast<std::uint64_t>(op.kind),op.matrix_rows_bound,op.matrix_columns_bound,op.factor_rank_bound};
    if(op.kind==distributed::SwapOperationKind::kMerge||op.kind==distributed::SwapOperationKind::kMoveCenter) {
      const auto other=op.kind==distributed::SwapOperationKind::kMerge?op.index+1:op.target_center;
      for(auto i:{op.index,other})key.insert(key.end(),{op.before.bond_bounds[i],op.before.physical_dimensions[i],op.before.bond_bounds[i+1]});
      key.push_back(op.target_center>op.index);
    }
    auto columns=op.before.columns.at(Dominant(op));std::sort(columns.begin(),columns.end());
    key.push_back(columns.size());key.insert(key.end(),columns.begin(),columns.end());
    return Intern(std::move(key));
  }
  std::uint64_t Next(std::size_t ordinal,std::vector<std::size_t> columns) {
    if(shared_world_)return Intern({3});
    if(independent_) {
      const auto& after=program_.operations.at(ordinal).after.columns;
      const auto at=std::find(after.begin(),after.end(),columns);
      if(at==after.end())throw local::LocalInputError("independent output columns absent");
      return region_after_.at(ordinal).at(static_cast<std::size_t>(at-after.begin()));
    }
    using Kind=distributed::SwapOperationKind;
    auto physical=columns;std::sort(physical.begin(),physical.end());bool gates=false;
    for(std::size_t j=ordinal+1;j<program_.operations.size();++j) {
      const auto& op=program_.operations[j];
      const auto found=std::find(op.before.columns.begin(),op.before.columns.end(),columns);
      if(found==op.before.columns.end())break;
      const auto index=static_cast<std::size_t>(found-op.before.columns.begin());
      if(op.kind==Kind::kRX)gates=true;
      if(op.kind==Kind::kZZ)for(auto edge:op.edges) {
        const auto column=edge.first/program_.spec.grid.rows+1;
        if(std::find(columns.begin(),columns.end(),column)!=columns.end())gates=true;
      }
      if((op.kind==Kind::kSplit&&op.index==index)||
         (op.kind==Kind::kMerge&&(op.index==index||op.index+1==index))||
         (op.kind==Kind::kMoveCenter&&(op.index==index||op.target_center==index))) {
        const auto compute=Compute(j);
        if(!gates||(gate_consumer_&&index==Dominant(op)))return compute;
        // Keep the dominant input on its actual upcoming operation contract.
        // A competing binary operand with independent gates needs a separate
        // storage contract; routing this smaller operand avoids moving the
        // larger input. Physical conflict/memory admission remains authoritative.
        break;
      }
      if(op.kind==Kind::kPermute&&op.index==index)columns=op.after.columns.at(index);
    }
    std::vector<std::uint64_t> key{1};key.insert(key.end(),physical.begin(),physical.end());return Intern(std::move(key));
  }
  std::vector<std::uint64_t> Owners()const {std::vector<std::uint64_t> result;for(std::uint64_t i=1;i<=ids_.size();++i)result.push_back(i);return result;}
 private:
  // Storage contracts are bounded shape classes, colored against live source
  // generations as well as newly produced outputs. Sources remain live until
  // publication commits, including transactional rollback aliases.
  std::uint64_t Storage(const distributed::SwapLayout& layout,std::size_t block,
      const std::set<std::uint64_t>& occupied) {
    for(std::uint64_t slot=0;;++slot) {
      const auto id=Intern({2,layout.bond_bounds.at(block)==1,layout.physical_dimensions.at(block),
          layout.bond_bounds.at(block+1)==1,slot});
      if(!occupied.count(id))return id;
    }
  }
  void PlanRegions() {
    using K=distributed::SwapOperationKind;using U=std::uint64_t;
    const auto& initial=program_.operations.front().after.columns;
    std::vector<std::size_t> candidates;
    for(std::size_t i=1;i+1<initial.size();++i)candidates.push_back(initial[i].back());
    if(!initial.empty())candidates.push_back(initial.front().back());
    if(initial.size()>1)candidates.push_back(initial.back().back());
    std::map<std::size_t,U> anchors;
    for(auto candidate:candidates) {
      bool compatible=true;
      for(const auto& op:program_.operations)for(const auto* layout:{&op.before,&op.after})for(const auto& columns:layout->columns)
        if(std::find(columns.begin(),columns.end(),candidate)!=columns.end())for(const auto& anchor:anchors)
          if(std::find(columns.begin(),columns.end(),anchor.first)!=columns.end())compatible=false;
      if(compatible)anchors.emplace(candidate,Intern({4,candidate}));
    }
    const auto bank=[&](const std::vector<std::size_t>& columns) {
      U selected=0;for(const auto& anchor:anchors)if(std::find(columns.begin(),columns.end(),anchor.first)!=columns.end()) {
        if(selected)throw local::LocalInputError("independent resident anchors meet in one tensor");
        selected=anchor.second;
      }
      return selected;
    };
    std::vector<U> live;
    for(const auto& op:program_.operations) {
      auto after=live;U compute=0;std::vector<std::size_t> outputs;
      if(op.kind==K::kInitialize) {
        after.assign(op.after.columns.size(),0);
        for(std::size_t i=0;i<after.size();++i)outputs.push_back(i);
      } else if(op.kind!=K::kMeasurement&&op.kind!=K::kRX&&op.kind!=K::kZZ) {
        compute=live.at(Dominant(op));
        if(op.kind==K::kMerge) {
          after.erase(after.begin()+static_cast<std::ptrdiff_t>(op.index+1));outputs={op.index};
          if(const auto destination=bank(op.after.columns.at(op.index)))compute=destination;
        } else if(op.kind==K::kSplit) {
          after.insert(after.begin()+static_cast<std::ptrdiff_t>(op.index+1),0);outputs={op.index,op.index+1};
        } else if(op.kind==K::kMoveCenter)outputs={op.index,op.target_center};
        else outputs={op.index};
      }
      std::set<U> occupied(live.begin(),live.end());
      for(auto block:outputs) {
        const auto destination=bank(op.after.columns.at(block));
        after[block]=destination?destination:Storage(op.after,block,occupied);occupied.insert(after[block]);
      }
      region_compute_.push_back(compute);region_after_.push_back(after);live=std::move(after);
    }
    // Compute contracts retain their established shape classes and measured
    // profile floors. Choosing a storage edge must not regroup factor tasks
    // into another bank and silently change their selected N/R/T.
    const auto classified=region_after_;live.clear();
    for(std::size_t ordinal=0;ordinal<program_.operations.size();++ordinal) {
      const auto& op=program_.operations[ordinal];auto after=classified[ordinal];
      for(std::size_t i=0;i<after.size();++i)for(std::size_t j=0;j<live.size();++j)
        if(op.after.columns[i]==op.before.columns[j]&&
           (op.kind==K::kRX||op.kind==K::kZZ||op.kind==K::kMeasurement||
            classified[ordinal][i]==classified[ordinal-1][j]))after[i]=live[j];
      const auto available=[&](std::size_t block,U destination) {
        const auto& columns=op.after.columns.at(block);
        for(std::size_t i=0;i<after.size();++i)if(i!=block&&after[i]==destination&&
            !SwapImmediateMergeConsumer(program_,ordinal,columns,op.after.columns[i]))return false;
        for(std::size_t i=0;i<live.size();++i)if(live[i]==destination) {
          const auto& before=op.before.columns[i];
          const bool related=std::any_of(before.begin(),before.end(),[&](auto column){return std::find(columns.begin(),columns.end(),column)!=columns.end();});
          if(!related&&!SwapImmediateMergeConsumer(program_,ordinal,columns,before))return false;
        }
        // A free publication slot is insufficient: the established bank may
        // be reserved by another operation before this tensor is consumed.
        // Gate generations inherit this bank, so their source lifetime does
        // not release the reservation before the following matrix consumer.
        const auto boundary=SwapNextStorageBoundary(program_,ordinal,columns,true);
        const auto end=boundary?boundary->ordinal:program_.operations.size();
        for(std::size_t j=ordinal+1;j<end;++j) {
          const auto& next=program_.operations[j];
          if((next.kind==K::kMerge||next.kind==K::kSplit||next.kind==K::kMoveCenter)&&region_compute_[j]==destination)return false;
          for(std::size_t i=0;i<classified[j].size();++i)if(classified[j][i]==destination) {
            const auto& other=next.after.columns[i];
            if(columns.size()==other.size()&&std::is_permutation(columns.begin(),columns.end(),other.begin()))continue;
            if(!SwapImmediateMergeConsumer(program_,j,columns,other))return false;
          }
        }
        return true;
      };
      if(op.kind==K::kPermute&&available(op.index,live.at(op.index)))after[op.index]=live.at(op.index);
      if(op.kind==K::kMerge||op.kind==K::kSplit||op.kind==K::kMoveCenter) {
        const std::vector<std::size_t> outputs=op.kind==K::kSplit?std::vector<std::size_t>{op.index,op.index+1}:
            op.kind==K::kMoveCenter?std::vector<std::size_t>{op.index,op.target_center}:std::vector<std::size_t>{op.index};
        for(auto block:outputs) {
          if(bank(op.after.columns[block]))continue;
          const auto consumer=SwapNextNumericalConsumer(program_,ordinal,op.after.columns[block]);
          if(!consumer)continue;
          const auto destination=region_compute_.at(consumer->ordinal);
          if(destination&&available(block,destination))after[block]=destination;
        }
      }
      region_after_[ordinal]=after;live=std::move(after);
    }
  }
  // A split fragment may join a spectator only if their next touching operation
  // is the same merge. Independent gates and layout work end this window.
  std::size_t MergeTarget(std::size_t ordinal,std::size_t fragment) const {
    using K=distributed::SwapOperationKind;
    const auto& created=program_.operations.at(ordinal).after;
    const auto& columns=created.columns.at(fragment);
    for(std::size_t candidate=0;candidate<created.columns.size();++candidate) {
      if(candidate==fragment)continue;
      const auto& target=created.columns[candidate];
      for(std::size_t j=ordinal+1;j<program_.operations.size();++j) {
        const auto& op=program_.operations[j];
        const auto a=std::find(op.before.columns.begin(),op.before.columns.end(),columns);
        const auto b=std::find(op.before.columns.begin(),op.before.columns.end(),target);
        if(a==op.before.columns.end()||b==op.before.columns.end())break;
        const auto x=static_cast<std::size_t>(a-op.before.columns.begin()),y=static_cast<std::size_t>(b-op.before.columns.begin());
        if(op.kind==K::kRX||op.kind==K::kMeasurement)break;
        bool gate=false;if(op.kind==K::kZZ)for(auto edge:op.edges) {
          const auto col=edge.first/program_.spec.grid.rows+1;
          gate=gate||std::find(columns.begin(),columns.end(),col)!=columns.end()||std::find(target.begin(),target.end(),col)!=target.end();
        }
        if(gate)break;
        if(op.kind==K::kMerge&&(op.index==x||op.index+1==x||op.index==y||op.index+1==y)) {
          if(((op.index==x&&op.index+1==y)||(op.index==y&&op.index+1==x))&&Dominant(op)==y)return candidate;
          break;
        }
        if((op.kind==K::kSplit||op.kind==K::kPermute)&&(op.index==x||op.index==y))break;
        if(op.kind==K::kMoveCenter&&(op.index==x||op.index==y||op.target_center==x||op.target_center==y))break;
      }
    }
    return created.columns.size();
  }
  void PlanLegacyRegions() {
    using K=distributed::SwapOperationKind;using U=std::uint64_t;
    std::vector<U> live;
    for(std::size_t ordinal=0;ordinal<program_.operations.size();++ordinal) {
      const auto& op=program_.operations[ordinal];auto after=live;U compute=0;
      if(op.kind==K::kInitialize) {
        for(std::size_t i=0;i<op.after.columns.size();++i)after.push_back(Intern({9,++region_count_}));
      } else if(op.kind!=K::kMeasurement&&op.kind!=K::kRX&&op.kind!=K::kZZ) {
        compute=live.at(Dominant(op));
        if(op.kind==K::kMerge) {after[op.index]=compute;after.erase(after.begin()+static_cast<std::ptrdiff_t>(op.index+1));}
        else if(op.kind==K::kSplit) {
          const auto bytes=[&](std::size_t i){return resource::CheckedMultiplyU64({op.after.bond_bounds[i],op.after.physical_dimensions[i],op.after.bond_bounds[i+1]});};
          const auto left=op.index,right=left+1;
          auto kept=bytes(right)>bytes(left)?right:left;
          const auto left_target=MergeTarget(ordinal,left),right_target=MergeTarget(ordinal,right);
          const auto spectator=[&](std::size_t target){return target<op.after.columns.size()&&target!=left&&target!=right;};
          if(spectator(left_target))kept=right;
          else if(spectator(right_target))kept=left;
          const auto routed=kept==left?right:left,target=routed==left?left_target:right_target;
          after.insert(after.begin()+static_cast<std::ptrdiff_t>(right),0);
          after[kept]=compute;
          U destination=0;
          if(spectator(target))destination=after.at(target);
          else {
            const std::set<U> used(live.begin(),live.end());
            for(U owner=1;owner<=region_count_;++owner)if(!used.count(owner)){destination=owner;break;}
            if(!destination)destination=Intern({9,++region_count_});
          }
          after[routed]=destination;
        }
      }
      region_compute_.push_back(compute);region_after_.push_back(after);live=std::move(after);
    }
  }
  static std::size_t Dominant(const distributed::SwapOperation& op) {
    using Kind=distributed::SwapOperationKind;auto selected=op.index;
    if(op.kind==Kind::kMerge||op.kind==Kind::kMoveCenter) {
      const auto other=op.kind==Kind::kMerge?op.index+1:op.target_center;
      const auto values=[&](std::size_t i){return resource::CheckedMultiplyU64({op.before.bond_bounds[i],op.before.physical_dimensions[i],op.before.bond_bounds[i+1]});};
      if(values(other)>values(selected))selected=other;
    }
    return selected;
  }
  std::uint64_t Intern(std::vector<std::uint64_t> key) {
    const auto found=ids_.find(key);if(found!=ids_.end())return found->second;
    const auto id=static_cast<std::uint64_t>(ids_.size()+1);ids_.emplace(std::move(key),id);return id;
  }
  const distributed::SwapProgram& program_;
  bool gate_consumer_,independent_,shared_world_;
  std::uint64_t region_count_=0;
  std::vector<std::uint64_t> region_compute_;
  std::vector<std::vector<std::uint64_t>> region_after_;
  std::map<std::vector<std::uint64_t>,std::uint64_t> ids_;
};
}
#endif
