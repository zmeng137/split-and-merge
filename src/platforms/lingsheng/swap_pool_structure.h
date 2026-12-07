#ifndef SAM_LINGSHENG_SWAP_POOL_STRUCTURE_H_
#define SAM_LINGSHENG_SWAP_POOL_STRUCTURE_H_
#include "platforms/lingsheng/swap_storage_layouts.h"
#include "platforms/lingsheng/swap_consumer_lifetimes.h"
#include <set>
namespace sam::lingsheng {
inline void ValidateSwapPoolStructure(const SwapJobPlan& p) {
  if(!p.resources.request.resident.operation_pool)return;
  using U=std::uint64_t;using S=std::size_t;using K=distributed::SwapOperationKind;
  const auto check=[](bool ok,const char* message){if(!ok)throw std::invalid_argument(message);};
  const auto& r=p.resources;const auto& policy=r.request.resident;const auto& memory=r.request.native_resident_memory;
  check(policy.independent_residency&&policy.operation_reuse&&p.deployment.resident.operation_pool,"incomplete operation pool policy");
  check(memory.world_ranks==r.world_ranks&&memory.moment_workspace_bytes==p.moment_workspace_bytes,"operation pool memory WORLD/moment closure differs");
  check(r.ranks_per_node<=r.request.budget.node_cpus/(r.threads_per_rank+r.request.budget.auxiliary_threads),"WORLD reservation exceeds node CPUs");
  std::map<U,const PlannedResidentOwner*> owners;for(const auto& owner:r.resident_owners) {
    owners.emplace(owner.id,&owner);std::map<U,U> occupancy;
    for(auto rank:owner.ranks)++occupancy[rank/r.ranks_per_node];
    check(occupancy.size()==owner.nodes&&!occupancy.empty()&&occupancy.begin()->first==owner.first_node,"owner physical node count differs");
    U node=owner.first_node;const auto density=occupancy.begin()->second;
    for(const auto& entry:occupancy)check(entry.first==node++&&entry.second==density,"owner physical occupancy is not uniform");
    check(owner.threads<=r.threads_per_rank,"active owner exceeds reserved WORLD threads");
  }
  const auto profile=[&](U index)->const NrtProfile& {if(index<r.request.svd_profiles.size())return r.request.svd_profiles.at(index);return r.request.svd_core_profiles.at(index-r.request.svd_profiles.size());};
  std::map<U,MatrixOperation> kinds;std::map<U,const MatrixTask*> task_shapes;
  std::map<U,U> task_owners;std::set<U> rectangular_banks;
  for(const auto& binding:policy.task_bindings)task_owners.emplace(binding.task_id,binding.owner_id);
  for(const auto& stage:r.request.stages)for(const auto& task:stage.tasks){
    kinds.emplace(task.id,task.operation);task_shapes.emplace(task.id,&task);
    const auto bounds=MatrixTaskShapes(task);
    if(task.operation==MatrixOperation::kSvd&&std::any_of(bounds.begin(),bounds.end(),[](const auto& shape){return IndependentRectangularFactorShape(shape.m,shape.n);}))rectangular_banks.insert(task_owners.at(task.id));
  }
  for(const auto& stage:r.stages)for(const auto& task:stage.tasks)if(kinds.at(task.id)==MatrixOperation::kSvd) {
    const auto& ref=profile(task.profile_index);
    check(task.nodes==ref.nodes&&task.ranks.size()==ref.ranks&&task.threads==ref.threads,"selected parent N/R/T changed");
    std::map<U,U> occupancy;for(auto rank:task.ranks)++occupancy[rank/r.ranks_per_node];
    check(occupancy.size()==ref.nodes,"selected parent physical nodes changed");
    for(const auto& node:occupancy)check(node.second==ref.ranks/ref.nodes,"selected parent per-node occupancy changed");
    const auto bounds=MatrixTaskShapes(*task_shapes.at(task.id));
    // Sequential tasks in one persistent bank inherit its selected grid.
    // Its solver retains the independently frozen SVD grid below.
    const bool rectangular=rectangular_banks.count(task_owners.at(task.id))!=0;
    check(task.process_rows&&task.process_cols&&task.process_rows<=ref.ranks&&task.process_cols==ref.ranks/task.process_rows&&ref.ranks%task.process_rows==0,"parent grid does not cover selected ranks");
    if(!rectangular)check(task.process_rows==ref.process_rows&&task.process_cols==ref.process_cols,"direct SVD reference grid changed");
    if(rectangular&&!r.request.budget.empty_tiles_qualified)for(const auto& shape:bounds)check(task.process_rows<=shape.m&&task.process_cols<=shape.n,"rectangular parent grid has unqualified empty matrix ranks");
    if(!task.core_svd.ranks.empty()) {
      const auto& core=task.core_svd;const auto& selected=profile(core.profile_index);
      check(core.nodes==selected.nodes&&core.ranks.size()==selected.ranks&&core.threads==selected.threads&&core.process_rows==selected.process_rows&&core.process_cols==selected.process_cols,"selected core N/R/T/grid changed");
      std::map<U,U> core_occupancy;for(auto rank:core.ranks){check(std::binary_search(task.ranks.begin(),task.ranks.end(),rank),"core outside parent rank set");++core_occupancy[rank/r.ranks_per_node];}
      check(core_occupancy.size()==selected.nodes,"core physical node count changed");
      for(const auto& node:core_occupancy)check(node.second==selected.ranks/selected.nodes,"core per-node occupancy changed");
      if(task.nodes==core.nodes&&task.ranks.size()==core.ranks.size())check(task.ranks==core.ranks,"same resource geometry changed parent rank set");
    }
  }
  std::set<std::array<U,2>> required;
  const auto conflict=[&](U a,U b){check(a!=b,"unrelated live blocks share one resident contract");required.insert({std::min(a,b),std::max(a,b)});};
  for(const auto& binding:p.operations) {
    const auto& op=p.program.operations.at(binding.ordinal);
    const auto share=[&](U a,const auto& first,U b,const auto& second){return detail::SwapSharedConsumerBank(p.program,binding.ordinal,a,first,b,second);};
    for(S i=0;i<binding.after_owners.size();++i)for(S j=i+1;j<binding.after_owners.size();++j)
      if(!share(binding.after_owners[i],op.after.columns[i],binding.after_owners[j],op.after.columns[j]))conflict(binding.after_owners[i],binding.after_owners[j]);
    for(S i=0;i<binding.before_owners.size();++i)for(S j=0;j<binding.after_owners.size();++j) {
      const auto& before=op.before.columns[i];const auto& after=op.after.columns[j];
      if(std::none_of(before.begin(),before.end(),[&](S column){return std::find(after.begin(),after.end(),column)!=after.end();})&&
         !share(binding.before_owners[i],before,binding.after_owners[j],after))
        conflict(binding.before_owners[i],binding.after_owners[j]);
    }
    if(!binding.compute_owner)continue;
    std::set<S> inputs{op.index};if(op.kind==K::kMerge)inputs.insert(op.index+1);if(op.kind==K::kMoveCenter)inputs.insert(op.target_center);
    for(S i=0;i<binding.before_owners.size();++i)if(!inputs.count(i)&&
        !(op.kind==K::kPermute&&share(binding.compute_owner,op.after.columns.at(op.index),binding.before_owners[i],op.before.columns[i])))conflict(binding.compute_owner,binding.before_owners[i]);
  }
  check(std::vector<std::array<U,2>>(required.begin(),required.end())==policy.storage_conflicts,"independent storage conflicts differ from scientific lifetimes");
  for(const auto& pair:required){const auto& a=*owners.at(pair[0]);const auto& b=*owners.at(pair[1]);check(a.first_node+a.nodes<=b.first_node||b.first_node+b.nodes<=a.first_node,"independent storage regions overlap");}
  std::vector<U> tiles;for(S j=0;j<p.operations.size();++j)tiles.push_back(swap_layout::OperationTile(p,j));
  const auto preferences=swap_layout::OwnerGridPreferences(p,tiles);
  std::map<U,std::array<S,2>> shapes;
  for(S i=0;i<p.storage.size();++i) {
    const auto& storage=p.storage[i];check(storage.prefer_owner_grid==preferences.at(i),"frozen storage grid preference differs from scientific window");check(storage.storage_id==i+1&&storage.tile,"frozen storage ID/tile invalid");
    platform::NativeTensorLayout layout;layout.extents={storage.bound.left};layout.extents.insert(layout.extents.end(),storage.columns.size()*p.program.spec.grid.rows,2);layout.extents.push_back(storage.bound.right);layout.tile=storage.tile;layout.row_axes=storage.row_axes;layout.column_axes=storage.column_axes;
    const auto shape=platform::NativeTensorMatrixShape(layout);shapes.emplace(storage.storage_id,shape);
    const auto& op=p.program.operations.at(storage.operation);
    const auto expected=op.kind==K::kRX||op.kind==K::kZZ||op.kind==K::kPermute?p.storage.at(p.operations.at(storage.operation).before_storage.at(storage.block)-1).tile:
        swap_layout::NextTile(p,tiles,storage.operation,swap_layout::Sites(storage.columns,p.program.spec.grid.rows));
    check(storage.tile==expected,"frozen storage NEXT tile differs");
  }
  for(const auto& phase:memory.phases)for(const auto& tensor:phase.tensors) {
    const auto& storage=p.storage.at(tensor.tensor.id-1);if(tensor.owner_id!=storage.owner_id)continue;
    const auto shape=shapes.at(tensor.tensor.id);check(tensor.stored_tile==storage.tile&&tensor.stored_shapes.size()==1&&tensor.stored_shapes[0].m==shape[0]&&tensor.stored_shapes[0].n==shape[1],"frozen stored memory shape differs from runtime axes");
  }
}
}
#endif
