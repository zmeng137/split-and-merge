#ifndef SAM_LINGSHENG_OPERATION_REUSE_ADMISSION_H_
#define SAM_LINGSHENG_OPERATION_REUSE_ADMISSION_H_
#include "platforms/lingsheng/resource_plan.h"
#include "core/checked_arithmetic.h"
#include "core/local_errors.h"
#include <algorithm>
#include <map>
#include <vector>
namespace sam::lingsheng::detail {
// Phase-indexed physical memory, shared by the placer and final NEXT envelope.
// Distinct leases add; replicated runtime/cache and exclusive workspace do not.
class SharedNativeAdmission {
 public:
  using U=std::uint64_t;
  SharedNativeAdmission(const ResourcePlanRequest& request,U density,U rank_ceiling,U node_ceiling,
      const NativeRankMemoryPeak& common):density_(density),ranks_(resource::CheckedMultiplyU64({density,request.resident.maximum_nodes})),rank_ceiling_(rank_ceiling),node_ceiling_(node_ceiling),common_(common) {
    for(const auto& phase:request.native_resident_memory.phases)phase_index_.emplace(phase.id,phase_index_.size());
    values_.assign(resource::CheckedMultiplyU64({ranks_,phase_index_.size()}),common_);
    nodes_.assign(resource::CheckedMultiplyU64({request.resident.maximum_nodes,phase_index_.size()}),resource::CheckedMultiplyU64({density_,common_.peak_bytes}));
    for(const auto& phase:phase_index_)for(U rank=0;rank<ranks_;++rank) {auto& value=values_.at(phase.second*ranks_+rank);value.rank=rank;value.phase_id=phase.first;}
    if(request.resident.operation_pool)for(const auto& phase:request.native_resident_memory.phases)if(phase.label=="swap-synchronous-moments-retained-state") {
      const auto index=phase_index_.at(phase.id),workspace=request.native_resident_memory.moment_workspace_bytes;
      for(U rank=0;rank<ranks_;++rank){auto& value=values_.at(index*ranks_+rank);value.workspace_bytes=std::max(value.workspace_bytes,workspace);value.peak_bytes=resource::CheckedAddU64({common_.peak_bytes,workspace});}
      for(U node=0;node<ranks_/density_;++node)nodes_.at(index*(ranks_/density_)+node)=resource::CheckedMultiplyU64({density_,resource::CheckedAddU64({common_.peak_bytes,workspace})});
    }
  }
  bool Add(const std::vector<NativeRankMemoryPeak>& values,U first_node,bool commit) {
    const auto first_rank=resource::CheckedMultiplyU64({first_node,density_});
    std::map<U,U> changed_nodes;
    for(const auto& value:values) {
      const auto rank=resource::CheckedAddU64({first_rank,value.rank});if(rank>=ranks_)return false;
      const auto phase=phase_index_.at(value.phase_id),index=phase*ranks_+rank;
      const auto combined=Combine(values_.at(index),value);
      if(combined.peak_bytes>rank_ceiling_)return false;
      const auto node=phase*(ranks_/density_)+rank/density_;
      auto inserted=changed_nodes.emplace(node,nodes_.at(node));
      inserted.first->second=resource::CheckedAddU64({inserted.first->second,combined.peak_bytes-values_.at(index).peak_bytes});
      if(inserted.first->second>node_ceiling_)return false;
    }
    if(commit) {
      for(const auto& node:changed_nodes)nodes_.at(node.first)=node.second;
      for(const auto& value:values) {
        const auto index=phase_index_.at(value.phase_id)*ranks_+first_rank+value.rank;
        values_.at(index)=Combine(values_.at(index),value);
      }
    }
    return true;
  }
  void Publish(ResourcePlan& result,U baseline)const {
    result.rank_peak_bytes.assign(result.world_ranks,baseline);
    result.node_peak_bytes.assign(result.required_nodes,resource::CheckedMultiplyU64({baseline,density_}));
    result.native_memory_peaks.assign(result.world_ranks,{});
    for(const auto& phase:phase_index_) {
      for(U rank=0;rank<result.world_ranks;++rank) {
        const auto& value=values_.at(phase.second*ranks_+rank);
        result.rank_peak_bytes[rank]=std::max(result.rank_peak_bytes[rank],value.peak_bytes);
        if(value.peak_bytes>result.native_memory_peaks[rank].peak_bytes)result.native_memory_peaks[rank]=value;
      }
      for(U node=0;node<result.required_nodes;++node)result.node_peak_bytes[node]=std::max(result.node_peak_bytes[node],nodes_.at(phase.second*(ranks_/density_)+node));
    }
  }
 private:
  static NativeRankMemoryPeak Combine(NativeRankMemoryPeak a,const NativeRankMemoryPeak& b) {
    const auto overhead=a.peak_bytes-a.formal_tensor_bytes-a.operation_bytes-a.route_bytes-a.metadata_bytes-a.workspace_bytes;
    a.formal_tensor_bytes=resource::CheckedAddU64({a.formal_tensor_bytes,b.formal_tensor_bytes});
    a.operation_bytes=resource::CheckedAddU64({a.operation_bytes,b.operation_bytes});
    a.route_bytes=std::max(a.route_bytes,b.route_bytes);a.metadata_bytes=std::max(a.metadata_bytes,b.metadata_bytes);a.workspace_bytes=std::max(a.workspace_bytes,b.workspace_bytes);
    a.peak_bytes=resource::CheckedAddU64({overhead,a.formal_tensor_bytes,a.operation_bytes,a.route_bytes,a.metadata_bytes,a.workspace_bytes});return a;
  }
  U density_,ranks_,rank_ceiling_,node_ceiling_;NativeRankMemoryPeak common_;
  std::map<U,U> phase_index_;std::vector<NativeRankMemoryPeak> values_;std::vector<U> nodes_;
};
}
#endif
