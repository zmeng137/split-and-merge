#include "platforms/lingsheng/swap_storage_layouts.h"
#include <algorithm>
#include <numeric>
#include "runtime/mpi_uint64_sequence_agreement.h"
namespace sam::lingsheng {
using namespace swap_layout;
SwapExecutionBindings::SwapExecutionBindings(const SwapJobPlan& plan,SwapMemoryAccounting accounting):plan_(plan),memory_accounting_(accounting),cores_(plan.operations.size()){
  Require(!plan.operations.empty()&&plan.operations.size()==plan.program.operations.size(),"swap operation binding count differs");
  Require(plan.resources.rank_peak_bytes.size()==plan.resources.world_ranks&&plan.resources.world_ranks>0,"swap rank admission incomplete");
  for(S j=0;j<plan.operations.size();++j)operation_tiles_.push_back(OperationTile(plan,j));
  // Gates clone the existing distribution and do not invoke NEXT. Their new
  // storage generations therefore inherit the predecessor's admitted tile.
  for(const auto& storage:plan.storage){const auto& op=plan.program.operations.at(storage.operation);
    const auto tile=plan.resources.request.resident.operation_pool?storage.tile:op.kind==Kind::kRX||op.kind==Kind::kZZ?storage_tiles_.at(plan.operations.at(storage.operation).before_storage.at(storage.block)):NextTile(plan,operation_tiles_,storage.operation,Sites(storage.columns,plan.program.spec.grid.rows));
    Require(storage_tiles_.emplace(storage.storage_id,tile).second,"duplicate swap storage identity");
  }
}
void SwapExecutionBindings::SetOperation(S ordinal){Require(ordinal<plan_.operations.size()&&plan_.operations[ordinal].ordinal==ordinal,"swap operation ordinal invalid");ordinal_=ordinal;}
platform::SwapNativeExecutionOptions SwapExecutionBindings::Options(){
  platform::SwapNativeExecutionOptions options;
  options.limits={plan_.resources.request.native_resident_memory.frame_elements,memory_accounting_==SwapMemoryAccounting::kAllocationAccounting?std::numeric_limits<S>::max():*std::max_element(plan_.resources.rank_peak_bytes.begin(),plan_.resources.rank_peak_bytes.end())};
  if(plan_.resources.request.native_resident_memory.version==2)
    options.limits.admitted_route_workspace_bytes=platform::NativeTensorRouteWorkspaceBytes(options.limits.frame_elements,plan_.resources.world_ranks);
  options.packed_frame_elements=plan_.resources.request.native_resident_memory.packed_frame_elements;
  options.chi_max=plan_.program.spec.numerics.chi_max;options.truncation_tolerance=plan_.program.spec.numerics.trunc_tol;
  options.workspace_limit_bytes=plan_.resources.request.budget.workspace_guard_bytes;options.default_placement=Placement(plan_,plan_.operations.front().after_owners.at(0),operation_tiles_.at(0));
  options.wide_svd_route=plan_.resources.request.svd_wide_route=="adjoint-qr-v1"?
      platform::NativeWideSvdRoute::kAdjointQr:platform::NativeWideSvdRoute::kNativeLq;
  options.placement=[this](const platform::SwapNativePlacementRequest& request){const auto& binding=plan_.operations.at(ordinal_);const auto& op=plan_.program.operations.at(ordinal_);const std::string kind=request.operation?request.operation:"";const bool output=kind.size()>=7&&kind.compare(kind.size()-7,7,"_output")==0;
    const auto owner=output||op.kind==Kind::kInitialize?binding.after_owners.at(request.index):binding.compute_owner;Require(owner!=0,"swap numerical operation has no admitted owner");
    const auto tile=output&&plan_.resources.request.resident.operation_pool?plan_.storage.at(binding.after_storage.at(request.index)-1).tile:
        output||binding.task_ids.empty()?NextTile(plan_,operation_tiles_,ordinal_,request.output_sites.at(0)):operation_tiles_.at(ordinal_);
    if(output)Require(request.output_layouts.at(0).tile==tile,"swap output tile differs from frozen NEXT consumer");
    auto placement=Placement(plan_,owner,tile);
    if(output||op.kind==Kind::kInitialize)placement.grid=SwapNativeStorageGrid(Owner(plan_.resources,owner),platform::NativeTensorMatrixShape(request.output_layouts.at(0)),tile,OutputOwnerGridPreference(plan_,ordinal_,request.index));
    return placement;};
  options.core_layout=[this](const platform::SwapNativePlacementRequest& request){
    Require(cores_prepared_,"swap core groups not prepared");const auto shape=platform::NativeTensorMatrixShape(request.input_layouts.at(0));bool admitted=false;
    for(auto id:plan_.operations.at(ordinal_).task_ids){const auto& task=TaskShape(plan_.resources,id);if(task.operation==MatrixOperation::kSvd&&MatrixTaskAdmitsShape(task,shape[0],shape[1]))admitted=true;}
    Require(admitted,"actual swap SVD exceeds frozen paired shape bound");return cores_.at(ordinal_);
  };
  options.next_layout=[this](const platform::SwapNativePlacementRequest& request,S){return plan_.resources.request.resident.operation_pool?FrozenSwapNextLayout(plan_,ordinal_,request):NextLayout(plan_,operation_tiles_,ordinal_,request);};return options;
}
void SwapExecutionBindings::PrepareCores(platform::MpiSwapMpsRuntime& engine,distributed::CollectiveTransport* transport){
  const auto world=engine.communicator();
  const S none=std::numeric_limits<S>::max();
  std::vector<platform::NativeResidentBlockPlacement> placements;
  std::vector<S> operation_group;
  std::vector<std::shared_ptr<platform::native_runtime::Group>> groups;
  // Finish every fallible descriptor/map allocation before any group collective.
  // One rank rejecting a late split must not leave peers in an earlier group.
  platform::native_runtime::Phase(world,[&]{
    Require(!cores_prepared_&&engine.blocks().empty(),"swap core preparation must precede evolution");
    Require(engine.size()==plan_.resources.world_ranks,"swap plan communicator size differs");
    operation_group.assign(plan_.operations.size(),none);
    for(S j=0;j<plan_.operations.size();++j)if(plan_.program.operations[j].kind==Kind::kSplit){
      const PlannedTask* selected=nullptr;
      for(auto id:plan_.operations[j].task_ids)if(TaskShape(plan_.resources,id).operation==MatrixOperation::kSvd){Require(!selected,"ambiguous swap core task");selected=&Task(plan_.resources,id);}
      Require(selected&&!selected->core_svd.ranks.empty(),"swap core placement missing");
      const auto& c=selected->core_svd;platform::NativeResidentBlockPlacement placement;
      placement.owners.assign(c.ranks.begin(),c.ranks.end());placement.grid={c.process_rows,c.process_cols};placement.tile=c.tile;placement.threads=c.threads;placement.nodes=c.nodes;
      platform::NativeCoreSvdLayout core;core.ranks=c.ranks.size();core.grid=placement.grid;core.tile=c.tile;
      const auto& parent=Owner(plan_.resources,plan_.operations[j].compute_owner);
      for(auto rank:c.ranks){const auto at=std::find(parent.ranks.begin(),parent.ranks.end(),rank);Require(at!=parent.ranks.end(),"swap core outside source owner");core.parent_ranks.push_back(S(at-parent.ranks.begin()));}
      const auto found=std::find_if(placements.begin(),placements.end(),[&](const auto& p){return p.owners==placement.owners&&p.grid==placement.grid&&p.tile==placement.tile&&p.threads==placement.threads&&p.nodes==placement.nodes;});
      operation_group[j]=S(found-placements.begin());
      if(found==placements.end())placements.push_back(std::move(placement));
      cores_[j]=std::move(core);
    }
    groups.resize(placements.size());
  });
  // Agree lengths before traversing a rank-dependent unique sequence. The
  // operation-to-group stream also catches disagreements in repeated splits.
  platform::native_runtime::Agree(world,operation_group.size());
  platform::native_runtime::Agree(world,placements.size());
  const auto agree=[&](S length,auto value_at){bool same=false;platform::native_runtime::Mpi(platform::detail::AllreduceUint64SequenceAgreement(world,length,value_at,&same));Require(same,"swap core placement metadata differs");};
  agree(operation_group.size(),[&](S j){return operation_group[j];});
  for(const auto& p:placements){
    platform::native_runtime::Agree(world,p.owners.size());
    agree(platform::native_runtime::Add(p.owners.size(),5),[&](S j)->U{
      if(j<p.owners.size())return p.owners[j];
      switch(j-p.owners.size()){case 0:return p.grid[0];case 1:return p.grid[1];case 2:return p.tile;case 3:return p.threads;default:return p.nodes;}
    });
  }
  for(S j=0;j<placements.size();++j)groups[j]=engine.GetGroup(placements[j],transport);
  platform::native_runtime::Phase(world,[&]{
    for(S j=0;j<operation_group.size();++j)if(operation_group[j]!=none){const auto& group=groups[operation_group[j]];if(group->policy)cores_[j].activate=[group]()->std::shared_ptr<void>{return std::shared_ptr<platform::NativeContainedGroupActivation>(group->policy->Activate());};}
  });
  cores_prepared_=true;
}
void SwapExecutionBindings::ValidatePublished(const platform::MpiSwapMpsRuntime& engine)const{
  const auto& binding=plan_.operations.at(ordinal_);const auto& expected=plan_.program.operations.at(ordinal_).after;const auto& blocks=engine.blocks();Require(engine.columns()==expected.columns&&engine.center()==expected.center&&blocks.size()==binding.after_owners.size()&&blocks.size()==binding.after_storage.size(),"swap publication differs from frozen layout");
  for(S i=0;i<blocks.size();++i){const auto& block=blocks[i];const auto& owner=Owner(plan_.resources,binding.after_owners[i]);Require(block.group&&block.group->owners.size()==owner.ranks.size()&&std::equal(block.group->owners.begin(),block.group->owners.end(),owner.ranks.begin())&&block.group->grid==SwapNativeStorageGrid(owner,platform::NativeTensorMatrixShape(block.tensor.layout),block.tensor.layout.tile,plan_.storage.at(binding.after_storage.at(i)-1).prefer_owner_grid)&&block.group->threads==owner.threads,"swap publication owner differs from frozen binding");
    const auto storage=std::find_if(plan_.storage.begin(),plan_.storage.end(),[&](const auto& s){return s.storage_id==binding.after_storage[i];});Require(storage!=plan_.storage.end()&&storage->owner_id==owner.id&&storage->columns==expected.columns[i],"swap published storage identity absent");const auto& layout=block.tensor.layout;Require(layout.extents.front()<=storage->bound.left&&layout.extents.back()<=storage->bound.right&&local::CheckedPowerOfTwo(block.sites.size())==storage->bound.physical,"swap actual storage exceeds frozen tensor bound");
    if(plan_.resources.request.resident.operation_pool)Require(layout.row_axes==storage->row_axes&&layout.column_axes==storage->column_axes&&layout.tile==storage->tile,"publication differs from frozen NEXT axes");
    Require(layout.tile==storage_tiles_.at(storage->storage_id)&&layout.tile==block.group->tile,"swap publication tile differs from frozen storage generation");
    if(block.group->gemm){const auto shape=platform::NativeTensorMatrixShape(layout);Require(block.tensor.matrix.tile==layout.tile&&block.tensor.matrix.shape==shape&&block.tensor.matrix.global_shape==shape,"swap published matrix shape differs from tensor layout");}else{Require(!block.tensor.matrix.data&&!block.tensor.matrix.lifetime&&!block.tensor.matrix.lease&&block.tensor.matrix.storage_elements==0,"swap spectator retained an inactive owner payload");}
  }
  if(memory_accounting_==SwapMemoryAccounting::kPlannedPeakAdmission)Require(engine.rank()<plan_.resources.rank_peak_bytes.size()&&engine.ledger()->peak_total_bytes()<=plan_.resources.rank_peak_bytes[engine.rank()],"swap actual ledger peak exceeds frozen plan");
}
}
