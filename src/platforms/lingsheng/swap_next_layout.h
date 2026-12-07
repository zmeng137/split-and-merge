#ifndef SAM_LINGSHENG_SWAP_NEXT_LAYOUT_H_
#define SAM_LINGSHENG_SWAP_NEXT_LAYOUT_H_
#include "platforms/lingsheng/swap_execution_bindings.h"
#include "platforms/lingsheng/swap_next_window_cache.h"
#include <algorithm>
#include <numeric>
namespace sam::lingsheng::swap_layout {

using S=std::size_t;using U=std::uint64_t;using Kind=distributed::SwapOperationKind;
inline void Require(bool x,const char* message){if(!x)throw local::LocalInputError(message);}
inline const PlannedResidentOwner& Owner(const ResourcePlan& p,U id){for(const auto& owner:p.resident_owners)if(owner.id==id)return owner;throw local::LocalInputError("swap owner absent from frozen plan");}
inline const PlannedTask& Task(const ResourcePlan& p,U id){for(const auto& stage:p.stages)for(const auto& task:stage.tasks)if(task.id==id)return task;throw local::LocalInputError("swap task absent from frozen plan");}
inline const MatrixTask& TaskShape(const ResourcePlan& p,U id){for(const auto& stage:p.request.stages)for(const auto& task:stage.tasks)if(task.id==id)return task;throw local::LocalInputError("swap task shape absent");}
// A center move shares one provider between its factor and absorption tasks.
// A common divisor is a legal frozen sub-tile for both tasks.
// Retained dimensions may shrink while this finite tile selection remains
// fixed; swap-plan admission requires empty-local-tile qualification.
inline U OperationTile(const SwapJobPlan& p,S ordinal){
  U tile=0;const auto& binding=p.operations.at(ordinal);
  for(auto id:binding.task_ids){const auto& task=Task(p.resources,id);const auto& owner=Owner(p.resources,binding.compute_owner);
    Require(task.tile&&task.ranks==owner.ranks&&task.process_rows==owner.process_rows&&task.process_cols==owner.process_cols&&task.threads==owner.threads,"swap task geometry differs from frozen owner");
    tile=std::gcd(tile,task.tile);
  }
  // Numerical work uses its own admitted task tile. NEXT may still select a
  // different storage tile after this contraction has completed.
  return tile?tile:std::min<U>(64,p.resources.request.budget.max_tile);
}
inline platform::NativeResidentBlockPlacement Placement(const SwapJobPlan& p,U id,U tile){
  const auto& owner=Owner(p.resources,id);platform::NativeResidentBlockPlacement result;
  result.owners.assign(owner.ranks.begin(),owner.ranks.end());result.grid={owner.process_rows,owner.process_cols};
  result.tile=tile;result.threads=owner.threads;result.nodes=owner.nodes;
  result.left_bound=result.right_bound=p.program.spec.numerics.chi_max;return result;
}
inline std::vector<S> Sites(const std::vector<S>& columns,S rows){std::vector<S> result;for(auto c:columns)for(S r=0;r<rows;++r)result.push_back((c-1)*rows+r);return result;}
inline U NextTile(const SwapJobPlan& p,const std::vector<U>& tiles,S ordinal,std::vector<S> sites){
  for(S j=ordinal+1;j<p.program.operations.size();++j){const auto& op=p.program.operations[j];
    S index=op.before.columns.size();for(S b=0;b<op.before.columns.size();++b)if(Sites(op.before.columns[b],p.program.spec.grid.rows)==sites){index=b;break;}
    if(index==op.before.columns.size())break;
    if((op.kind==Kind::kSplit&&op.index==index)||(op.kind==Kind::kMoveCenter&&(op.index==index||op.target_center==index))||(op.kind==Kind::kMerge&&(op.index==index||op.index+1==index)))return tiles.at(j);
    // Permutation changes the labels' order, but does not consume a matrix
    // factor. Prepare its following numerical consumer's tile as well.
    if(op.kind==Kind::kPermute&&op.index==index)sites=Sites(op.after.columns.at(index),p.program.spec.grid.rows);
  }
  return tiles.at(ordinal);
}
// Reconstruct affinity from scientific lifetimes, never from the saved flag.
// Gates clone the same distribution; permutations preserve this numerical
// window. A different owner or tile ends the producer-to-consumer affinity.
inline std::vector<bool> OwnerGridPreferences(const SwapJobPlan& p,const std::vector<U>& tiles){
  std::vector<bool> result(p.storage.size(),false);
  if(!p.resources.request.resident.operation_pool||p.resources.request.native_resident_memory.storage_grid_policy!="owner-or-row-next-v1")return result;
  for(const auto& storage:p.storage){
    const auto ordinal=storage.operation;const auto& op=p.program.operations.at(ordinal);const auto& binding=p.operations.at(ordinal);
    if(op.kind==Kind::kRX||op.kind==Kind::kZZ||op.kind==Kind::kPermute){
      const auto previous=binding.before_storage.at(storage.block);
      if(p.storage.at(previous-1).owner_id==storage.owner_id)result.at(storage.storage_id-1)=result.at(previous-1);
      continue;
    }
    if(op.kind!=Kind::kMerge&&op.kind!=Kind::kSplit&&op.kind!=Kind::kMoveCenter)continue;
    auto columns=storage.columns;
    for(S j=ordinal+1;j<p.operations.size();++j){
      const auto& next=p.program.operations.at(j);const auto at=std::find(next.before.columns.begin(),next.before.columns.end(),columns);
      if(at==next.before.columns.end())break;
      const auto index=S(at-next.before.columns.begin());
      if((next.kind==Kind::kSplit&&next.index==index)||(next.kind==Kind::kMerge&&(next.index==index||next.index+1==index))||(next.kind==Kind::kMoveCenter&&(next.index==index||next.target_center==index))){
        result.at(storage.storage_id-1)=p.operations.at(j).compute_owner==storage.owner_id&&tiles.at(j)==tiles.at(ordinal);break;
      }
      if(next.kind==Kind::kPermute&&next.index==index)columns=next.after.columns.at(index);
    }
  }
  return result;
}
inline bool OutputOwnerGridPreference(const SwapJobPlan& p,S ordinal,S block){return p.storage.at(p.operations.at(ordinal).after_storage.at(block)-1).prefer_owner_grid;}
inline platform::NativeTensorLayout Fold(platform::NativeTensorLayout layout,bool physical_rows){
  layout.row_axes={0};layout.column_axes.clear();for(S i=1;i+1<layout.extents.size();++i)(physical_rows?layout.row_axes:layout.column_axes).push_back(i);
  layout.column_axes.push_back(layout.extents.size()-1);platform::NativeTensorMatrixShape(layout);return layout;
}
inline platform::NativeTensorLayout NextLayout(const SwapJobPlan& p,const std::vector<U>& tiles,S ordinal,const platform::SwapNativePlacementRequest& request,NextWindowCache* cache=nullptr){
  auto layout=request.output_layouts.at(0);const auto& sites=request.output_sites.at(0);auto current_sites=sites;layout.tile=NextTile(p,tiles,ordinal,sites);
  const bool merge=request.operation&&std::string(request.operation)=="merge_output";
  // The second call stores a completed merge: retain its chosen axis order,
  // while converting the numerical task tile to the frozen NEXT storage tile.
  if(merge&&request.input_layouts.size()==1)return layout;
  Require(!merge||request.input_layouts.size()==2,"swap merge window requires two input layouts");
  std::vector<std::vector<S>> gates;std::optional<platform::NativeTensorLayout> terminal;
  for(S j=ordinal+1;j<p.program.operations.size();++j){const auto& op=p.program.operations[j];
    S index=op.before.columns.size();for(S b=0;b<op.before.columns.size();++b)if(Sites(op.before.columns[b],p.program.spec.grid.rows)==current_sites){index=b;break;}
    if(index==op.before.columns.size())break;
    if(op.kind==Kind::kRX)for(S axis=sites.size();axis>0;--axis)gates.push_back({axis});
    if(op.kind==Kind::kZZ)for(auto edge:op.edges){const auto a=std::find(sites.begin(),sites.end(),edge.first),b=std::find(sites.begin(),sites.end(),edge.second);if(a!=sites.end()&&b!=sites.end())gates.push_back({sites.size()-S(a-sites.begin()),sites.size()-S(b-sites.begin())});}
    if(op.kind==Kind::kSplit&&op.index==index){terminal=platform::PlanScalapackNativeMpsSplitLayout(layout,op.left_columns.size()*p.program.spec.grid.rows,layout.tile);break;}
    if(op.kind==Kind::kMoveCenter&&(op.index==index||op.target_center==index)){const bool right=op.target_center>op.index;terminal=Fold(layout,op.index==index?right:!right);break;}
    if(op.kind==Kind::kMerge&&(op.index==index||op.index+1==index)){terminal=Fold(layout,op.index==index);break;}
    if(op.kind==Kind::kPermute&&op.index==index)current_sites=Sites(op.after.columns.at(index),p.program.spec.grid.rows);
  }
  // Future structural folds use the then-current physical labels. Pull the
  // axes back to this producer's labels so permutation remains metadata-only
  // whenever the next consumer can already use the resulting representation.
  if(terminal){for(auto* axes:{&terminal->row_axes,&terminal->column_axes})for(auto& axis:*axes)if(axis&&axis<=sites.size()){
      const auto found=std::find(sites.begin(),sites.end(),current_sites[current_sites.size()-axis]);Require(found!=sites.end(),"swap NEXT physical label missing");axis=sites.size()-S(found-sites.begin());}
    layout=*terminal;
  }
  if(gates.empty())return layout;
  NextWindow window;window.merge=merge;window.admitted=layout;window.gates=std::move(gates);window.terminal=terminal;
  const auto& binding=p.operations.at(ordinal);const auto& memory=p.resources.request.native_resident_memory;
  const auto& owner=Owner(p.resources,binding.compute_owner?binding.compute_owner:binding.after_owners.at(request.index));
  window.packed_frame=memory.packed_frame_elements;window.exchange_frame=memory.frame_elements;
  window.source_grid=merge?std::array<S,2>{owner.process_rows,owner.process_cols}:SwapNativeStorageGrid(owner,platform::NativeTensorMatrixShape(layout),layout.tile,OutputOwnerGridPreference(p,ordinal,request.index));
  if(merge)window.merge_inputs=request.input_layouts;
  if(p.resources.request.resident.operation_reuse) {
    NextWindowDestination destination;destination.target=Owner(p.resources,binding.after_owners.at(request.index));destination.producer=owner;
    destination.initialize=p.program.operations.at(ordinal).kind==Kind::kInitialize;
    const bool permutation=p.program.operations.at(ordinal).kind==Kind::kPermute;
    destination.prefer_owner_grid=OutputOwnerGridPreference(p,ordinal,request.index);
    const bool input_preferred=permutation&&p.storage.at(binding.before_storage.at(request.index)-1).prefer_owner_grid;
    destination.producer_tile=permutation?request.input_layouts.at(0).tile:tiles.at(ordinal);
    destination.producer_grid=permutation?SwapNativeStorageGrid(owner,platform::NativeTensorMatrixShape(request.input_layouts.at(0)),destination.producer_tile,input_preferred):std::array<S,2>{owner.process_rows,owner.process_cols};
    if(!merge&&!destination.initialize)destination.source_layout=request.input_layouts.at(0);
    window.destination=std::move(destination);
  }
  return ResolveNextWindow(window,cache);
}
}
#endif
