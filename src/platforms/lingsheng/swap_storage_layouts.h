#ifndef SAM_LINGSHENG_SWAP_STORAGE_LAYOUTS_H_
#define SAM_LINGSHENG_SWAP_STORAGE_LAYOUTS_H_
#include "platforms/lingsheng/swap_next_layout.h"
namespace sam::lingsheng {
// Metadata-only replay of the actual NEXT selector. Axes are frozen at the
// admitted bond bounds; smaller runtime bonds change extents, never axes.
inline bool FreezeSwapStorageLayouts(SwapJobPlan& plan,ResourcePlanRequest& request,swap_layout::NextWindowCache* cache=nullptr) {
  using S=std::size_t;using U=std::uint64_t;using K=distributed::SwapOperationKind;
  using L=platform::NativeTensorLayout;
  std::vector<U> tiles;for(S j=0;j<plan.operations.size();++j)tiles.push_back(swap_layout::OperationTile(plan,j));
  std::map<U,L> layouts;bool changed=false;
  const auto preferences=swap_layout::OwnerGridPreferences(plan,tiles);
  for(auto& storage:plan.storage){const bool preferred=preferences.at(storage.storage_id-1);changed|=storage.prefer_owner_grid!=preferred;storage.prefer_owner_grid=preferred;}
  for(auto& storage:plan.storage) {
    const auto ordinal=storage.operation;const auto& op=plan.program.operations.at(ordinal);
    const auto& binding=plan.operations.at(ordinal);const auto block=storage.block;
    const auto sites=swap_layout::Sites(storage.columns,plan.program.spec.grid.rows);
    L natural;natural.extents={storage.bound.left};natural.extents.insert(natural.extents.end(),sites.size(),2);
    natural.extents.push_back(storage.bound.right);natural.tile=tiles.at(ordinal);natural=swap_layout::Fold(natural,false);
    platform::SwapNativePlacementRequest input;input.index=block;input.output_sites={sites};
    const char* kind="initialize_output";
    if(op.kind==K::kRX||op.kind==K::kZZ)natural=layouts.at(binding.before_storage.at(block));
    else if(op.kind==K::kPermute) {
      natural=layouts.at(binding.before_storage.at(block));
      const auto old=swap_layout::Sites(op.before.columns.at(block),plan.program.spec.grid.rows);
      for(auto* axes:{&natural.row_axes,&natural.column_axes})for(auto& axis:*axes)if(axis&&axis<=sites.size()) {
        const auto at=std::find(sites.begin(),sites.end(),old.at(old.size()-axis));
        swap_layout::Require(at!=sites.end(),"metadata NEXT permutation label missing");axis=sites.size()-S(at-sites.begin());
      }
      kind="permute_output";input.input_layouts={natural};
    } else if(op.kind==K::kMerge) {
      kind="merge_output";input.input_layouts={layouts.at(binding.before_storage.at(op.index)),layouts.at(binding.before_storage.at(op.index+1))};
    } else if(op.kind==K::kMoveCenter) {
      kind="center_output";natural=swap_layout::Fold(natural,block==op.index?op.target_center>op.index:op.target_center<op.index);input.input_layouts={natural};
    } else if(op.kind==K::kSplit) {
      kind="split_output";
      auto source=platform::PlanScalapackNativeMpsSplitLayout(layouts.at(binding.before_storage.at(op.index)),op.left_columns.size()*plan.program.spec.grid.rows,tiles.at(ordinal));
      natural=platform::PlanScalapackNativeMpsSplitFactorLayouts(source,op.left_columns.size()*plan.program.spec.grid.rows,op.after.bond_bounds.at(op.index+1),tiles.at(ordinal)).at(block-op.index);
      input.input_layouts={natural};
    }
    input.operation=kind;input.output_layouts={natural};
    // The producer has already selected its physical layout across this
    // relabeling window. A permutation only renames axes, retaining the same
    // allocation, tile and grid rather than initiating another conversion.
    if(op.kind!=K::kRX&&op.kind!=K::kZZ&&op.kind!=K::kPermute)natural=swap_layout::NextLayout(plan,tiles,ordinal,input,cache);
    layouts.emplace(storage.storage_id,natural);
    if(storage.row_axes!=natural.row_axes||storage.column_axes!=natural.column_axes||storage.tile!=natural.tile)changed=true;
    storage.row_axes=natural.row_axes;storage.column_axes=natural.column_axes;storage.tile=natural.tile;
  }
  for(auto& phase:request.native_resident_memory.phases)for(auto& tensor:phase.tensors) {
    const auto& storage=plan.storage.at(tensor.tensor.id-1);
    if(tensor.owner_id!=storage.owner_id)continue;
    const auto& layout=layouts.at(tensor.tensor.id);const auto shape=platform::NativeTensorMatrixShape(layout);
    tensor.stored_shapes={{shape[0],shape[1],0}};tensor.stored_tile=layout.tile;
  }
  return changed;
}
inline platform::NativeTensorLayout FrozenSwapNextLayout(const SwapJobPlan& plan,std::size_t ordinal,const platform::SwapNativePlacementRequest& input) {
  const auto id=plan.operations.at(ordinal).after_storage.at(input.index);
  const auto& storage=plan.storage.at(id-1);auto layout=input.output_layouts.at(0);
  swap_layout::Require(storage.storage_id==id&&storage.tile&&!storage.row_axes.empty()&&!storage.column_axes.empty(),"frozen NEXT layout missing");
  layout.row_axes=storage.row_axes;layout.column_axes=storage.column_axes;layout.tile=storage.tile;
  platform::NativeTensorMatrixShape(layout);return layout;
}
}
#endif
