#include "sam_lingsheng/swap_job_plan.h"
#include "sam_lingsheng/swap_moment_placements.h"
#include "sam_lingsheng/resource_plan_json.h"
#include "sam_lingsheng/detail/resource_plan_decode.h"
#include "sam_lingsheng/detail/resident_geometry_proposal.h"
#include "sam_lingsheng/tensor_lifetime_budget.h"
#include "sam_lingsheng/native_resident_memory.h"
#include "sam_lingsheng/swap_operation_placement.h"
#include "sam_lingsheng/swap_storage_layouts.h"
#include "sam_lingsheng/operation_reuse_admission.h"
#include "platform/mpi_swap_moments.h"
#include "platform/generic_mpi_qualification.h"
#include "platform/runtime_memory_budget.h"
#include "resource/checked_arithmetic.h"
#include <algorithm>
#include <numeric>
#include <limits>
#include <set>
namespace sam::lingsheng {
namespace {
using U=std::uint64_t;
using S=std::size_t;
using Json=torus::Json;
using Kind=distributed::SwapOperationKind;
void Require(bool ok,const char* message) {if(!ok)throw local::LocalInputError(message);}
U Mul(std::initializer_list<U> terms) {return resource::CheckedMultiplyU64(terms);}
U Add(std::initializer_list<U> terms) {return resource::CheckedAddU64(terms);}
void Path(const std::filesystem::path& path) {Require(path.is_absolute()&&path==path.lexically_normal(),"swap paths must be absolute and normalized");}
MpsBlockBound Bound(const distributed::SwapLayout& layout,S i,U id=0) {return {id,layout.bond_bounds[i],layout.physical_dimensions[i],layout.bond_bounds[i+1]};}
struct Derive {
  SwapJobPlan p;
  ResourcePlanRequest request;
  bool gate_consumer=true;
  U next_task=1,next_stage=1,next_lease=1,next_storage=1;
  std::vector<NativeLifetimeTensor> live;
  void Phase(const char* label,std::vector<NativeLifetimeTensor> tensors,std::vector<U> tasks={},std::vector<U> gates={},U split_publication=0) {
    if(request.resident.shared_world){std::sort(gates.begin(),gates.end());gates.erase(std::unique(gates.begin(),gates.end()),gates.end());}
    request.native_resident_memory.phases.push_back({request.native_resident_memory.phases.size()+1,label,std::move(tensors),std::move(tasks),std::move(gates),split_publication});
  }
  NativeLifetimeTensor Copy(const NativeLifetimeTensor& source,U owner) {auto result=source;result.lease_id=next_lease++;result.owner_id=owner;return result;}
  NativeLifetimeTensor Store(const distributed::SwapLayout& layout,S block,U owner,S ordinal) {
    auto bound=Bound(layout,block,next_storage++);request.old_blocks.push_back(bound);request.candidate_blocks.push_back(bound);request.resident.storage_bindings.push_back({bound.id,owner});
    p.storage.push_back({bound.id,owner,ordinal,block,layout.columns[block],bound});return {next_lease++,owner,bound,false,{}};
  }
  U Task(MatrixOperation operation,U m,U n,U k,U owner,TaskTensorBounds memory={}) {
    MatrixTask task{next_task++,operation,m,n,k,0};request.stages.push_back({next_stage++,{task},{}});request.resident.task_bindings.push_back({task.id,owner,std::move(memory)});return task.id;
  }
  U Home(const std::vector<S>& columns) const {
    std::map<U,S> counts;U selected=0;S largest=0;
    for(auto column:columns)for(S i=0;i<p.program.operations.front().after.columns.size();++i){const auto& initial=p.program.operations.front().after.columns[i];
      if(std::find(initial.begin(),initial.end(),column)!=initial.end()){const auto count=++counts[i+1];if(count>largest){largest=count;selected=i+1;}break;}
    }
    Require(selected!=0,"swap output has no initialized physical owner");return selected;
  }
  std::array<U,2> SplitOwners(const distributed::SwapOperation& op) const {
    std::set<U> used;for(S i=0;i<live.size();++i)if(i!=op.index)used.insert(live[i].owner_id);
    std::array<std::map<U,S>,2> affinity;
    std::array<U,2> home{Home(op.after.columns[op.index]),Home(op.after.columns[op.index+1])};
    for(S side=0;side<2;++side)for(auto column:op.after.columns[op.index+side])
      for(S i=0;i<p.program.operations.front().after.columns.size();++i){const auto& initial=p.program.operations.front().after.columns[i];if(std::find(initial.begin(),initial.end(),column)!=initial.end()){++affinity[side][i+1];break;}}
    std::array<U,2> selected{};std::tuple<S,bool,bool,U,U> best{};
    for(auto left:request.resident.owner_ids)if(!used.count(left))for(auto right:request.resident.owner_ids)if(left!=right&&!used.count(right)){
      const auto score=std::make_tuple(affinity[0][left]+affinity[1][right],left==home[0],right==home[1],std::numeric_limits<U>::max()-left,std::numeric_limits<U>::max()-right);
      if(!selected[0]||score>best){best=score;selected={left,right};}
    }
    Require(selected[0]&&selected[1],"split has no disjoint persistent owner pair");return selected;
  }
  void CompileBindings() {
    detail::SwapOperationPlacement placement(p.program,gate_consumer,request.resident.independent_residency,request.resident.operation_pool,request.resident.shared_world);
    S maximum_blocks=0;for(const auto& op:p.program.operations)maximum_blocks=std::max({maximum_blocks,op.before.columns.size(),op.after.columns.size()});
    if(!request.resident.operation_reuse)for(S b=0;b<maximum_blocks;++b)request.resident.owner_ids.push_back(b+1);
    for(S ordinal=0;ordinal<p.program.operations.size();++ordinal) {
      const auto& op=p.program.operations[ordinal];SwapOperationBinding binding;binding.ordinal=ordinal;
      for(const auto& tensor:live) {binding.before_owners.push_back(tensor.owner_id);binding.before_storage.push_back(tensor.tensor.id);}
      if(op.kind==Kind::kInitialize) {
        Require(live.empty(),"swap initialize must be first");for(S b=0;b<op.after.columns.size();++b)live.push_back(Store(op.after,b,request.resident.operation_reuse?placement.Next(ordinal,op.after.columns[b]):b+1,ordinal));Phase("swap-initialize",live);
      } else if(op.kind==Kind::kMeasurement) {
        Phase("swap-synchronous-moments-retained-state",live);
      } else {
        auto output=live;std::vector<S> inputs,outputs;std::vector<U> gates;
        // Unary work stays with its resident input. Binary work retains the
        // larger admitted input; ties preserve the scientific source side.
        S resident=op.index;
        if(op.kind==Kind::kMoveCenter||op.kind==Kind::kMerge){const S other=op.kind==Kind::kMerge?op.index+1:op.target_center;
          const auto values=[&](S i){return Mul({op.before.bond_bounds[i],op.before.physical_dimensions[i],op.before.bond_bounds[i+1]});};
          if(values(other)>values(resident))resident=other;
        }
        binding.compute_owner=live.at(resident).owner_id;
        if(request.resident.operation_reuse&&(op.kind==Kind::kMoveCenter||op.kind==Kind::kMerge||op.kind==Kind::kSplit))binding.compute_owner=placement.Compute(ordinal);
        if(op.kind==Kind::kMoveCenter) {inputs={std::min(op.index,op.target_center),std::max(op.index,op.target_center)};outputs=inputs;}
        else if(op.kind==Kind::kMerge) {inputs={op.index,op.index+1};outputs={op.index};output.erase(output.begin()+static_cast<std::ptrdiff_t>(op.index+1));}
        else if(op.kind==Kind::kSplit) {inputs={op.index};outputs={op.index,op.index+1};output.insert(output.begin()+static_cast<std::ptrdiff_t>(op.index+1),NativeLifetimeTensor{});}
        else if(op.kind==Kind::kRX) {binding.compute_owner=0;for(S i=0;i<live.size();++i) {inputs.push_back(i);outputs.push_back(i);gates.push_back(live[i].owner_id);}}
        else if(op.kind==Kind::kZZ) {
          binding.compute_owner=0;std::set<S> touched;
          for(auto edge:op.edges){S owner=live.size();for(S i=0;i<op.before.columns.size();++i){const auto& columns=op.before.columns[i];if(std::find(columns.begin(),columns.end(),edge.first/p.program.spec.grid.rows+1)!=columns.end()){Require(std::find(columns.begin(),columns.end(),edge.second/p.program.spec.grid.rows+1)!=columns.end(),"swap gate crosses frozen blocks");owner=i;break;}}Require(owner<live.size(),"swap gate owner missing");touched.insert(owner);}
          for(auto i:touched){inputs.push_back(i);outputs.push_back(i);gates.push_back(live[i].owner_id);}
        } else {inputs={op.index};outputs={op.index};}
        if(request.resident.operation_pool&&binding.compute_owner)for(S i=0;i<live.size();++i)
          if(std::find(inputs.begin(),inputs.end(),i)==inputs.end()&&
             !(op.kind==Kind::kPermute&&detail::SwapSharedConsumerBank(p.program,ordinal,binding.compute_owner,op.after.columns.at(op.index),live[i].owner_id,op.before.columns.at(i))))
            request.resident.storage_conflicts.push_back({binding.compute_owner,live[i].owner_id});
        const bool split_lifetime=op.kind==Kind::kSplit&&request.svd_factor_policy=="rectangular-area-v1";
        auto retained=live;
        if(!split_lifetime&&!request.resident.operation_pool)for(auto i:inputs)retained.push_back(Copy(live[i],(op.kind==Kind::kRX||op.kind==Kind::kZZ)?live[i].owner_id:binding.compute_owner));
        const auto split_owners=op.kind==Kind::kSplit&&!request.resident.operation_reuse?SplitOwners(op):std::array<U,2>{};
        for(auto i:outputs) {
          const auto owner=request.resident.operation_reuse&&op.kind!=Kind::kRX&&op.kind!=Kind::kZZ?
            placement.Next(ordinal,op.after.columns[i]):
            (op.kind==Kind::kRX||op.kind==Kind::kZZ||op.kind==Kind::kMoveCenter)?live[i].owner_id:op.kind==Kind::kSplit?split_owners[i-op.index]:binding.compute_owner;
          output[i]=Store(op.after,i,owner,ordinal);retained.push_back(output[i]);
          // A numerical factor survives on the compute grid until its NEXT
          // copy is published on the independent storage owner.
          if(!split_lifetime&&!request.resident.operation_pool&&binding.compute_owner&&owner!=binding.compute_owner)retained.push_back(Copy(output[i],binding.compute_owner));
        }
        TaskTensorBounds memory;for(auto i:inputs)memory.inputs.push_back(live[i].tensor);for(auto i:outputs)memory.final_fragments.push_back(output[i].tensor);
        if(op.kind==Kind::kSplit||op.kind==Kind::kMoveCenter) {
          // Center QR/LQ is admitted conservatively as a full SVD matrix task,
          // but its two neighboring state blocks are not an SVD bipartition.
          // Leave split-axis constraints absent for this factor admission.
          memory.steps.push_back({{},op.kind==Kind::kSplit?memory.final_fragments:std::vector<MpsBlockBound>{},op.factor_rank_bound});
          const auto id=Task(MatrixOperation::kSvd,op.matrix_rows_bound,op.matrix_columns_bound,0,binding.compute_owner,memory);binding.task_ids.push_back(id);
          Phase(op.kind==Kind::kSplit?"swap-split-source-copies-and-output":"swap-center-factor-source-copies-and-output",split_lifetime?live:retained,{id});
          if(split_lifetime) {
            // NativeOperationBytes owns the sole private input/Householder A,
            // returned natural factors and full spectrum. Store transfers one
            // factor at a time; do not precharge destination generations during
            // factorization. result.left/right keep natural-factor aliases
            // through commit (NativeGemmMatrixView has no implicit move).
            auto left_return=live;left_return.push_back(output[op.index]);
            Phase("swap-split-store-left",std::move(left_return),{id},{},1);
            Phase("swap-split-store-right",retained,{id},{},2);
            Phase("swap-split-commit-before-and-after-generations",retained,{id},{},3);
          }
          if(op.kind==Kind::kMoveCenter) {
            const bool right=op.target_center>op.index;const auto neighbor=op.target_center;
            const auto m=right?op.factor_rank_bound:Mul({op.before.bond_bounds[neighbor],op.before.physical_dimensions[neighbor]});
            const auto n=right?Mul({op.before.physical_dimensions[neighbor],op.before.bond_bounds[neighbor+1]}):op.factor_rank_bound;
            const auto k=right?op.before.bond_bounds[op.index+1]:op.before.bond_bounds[op.index];
            TaskTensorBounds absorption;absorption.inputs=memory.inputs;absorption.final_fragments=memory.final_fragments;absorption.steps.push_back({{},memory.final_fragments,0});
            const auto gemm=Task(MatrixOperation::kGemm,m,n,k,binding.compute_owner,absorption);binding.task_ids.push_back(gemm);Phase("swap-center-triangular-absorption",retained,{gemm});
          }
        } else if(op.kind==Kind::kMerge) {
          const auto i=op.index;memory.steps.push_back({{},memory.final_fragments,0});
          const auto id=Task(MatrixOperation::kGemm,Mul({op.before.bond_bounds[i],op.before.physical_dimensions[i]}),Mul({op.before.physical_dimensions[i+1],op.before.bond_bounds[i+2]}),op.before.bond_bounds[i+1],binding.compute_owner,memory);binding.task_ids.push_back(id);Phase("swap-merge-two-input-copies-and-output",retained,{id});
        } else {std::sort(gates.begin(),gates.end());gates.erase(std::unique(gates.begin(),gates.end()),gates.end());Phase(op.kind==Kind::kPermute?"swap-permute-source-copy-and-output":"swap-gate-source-copies-and-output",retained,{},gates);}
        if(!split_lifetime)Phase("swap-commit-before-and-after-generations",retained);
        live=std::move(output);
      }
      // Rollback keeps the before generation alive through publication.
      // Unrelated old/new blocks are independent even when neither is a
      // spectator. Related predecessors/results may share their bank.
      if(request.resident.operation_pool)for(S i=0;i<binding.before_owners.size();++i)for(S j=0;j<live.size();++j) {
        const auto& before=op.before.columns[i];const auto& after=op.after.columns[j];
        if(std::none_of(before.begin(),before.end(),[&](S column){return std::find(after.begin(),after.end(),column)!=after.end();})&&
           !detail::SwapSharedConsumerBank(p.program,ordinal,binding.before_owners[i],before,live[j].owner_id,after))
          request.resident.storage_conflicts.push_back({binding.before_owners[i],live[j].owner_id});
      }
      if(request.resident.operation_pool)for(S i=0;i<live.size();++i)for(S j=i+1;j<live.size();++j)
        if(!detail::SwapSharedConsumerBank(p.program,ordinal,live[i].owner_id,op.after.columns[i],live[j].owner_id,op.after.columns[j]))
          request.resident.storage_conflicts.push_back({live[i].owner_id,live[j].owner_id});
      for(const auto& tensor:live) {binding.after_owners.push_back(tensor.owner_id);binding.after_storage.push_back(tensor.tensor.id);}p.operations.push_back(std::move(binding));
    }
    if(request.resident.operation_reuse)request.resident.owner_ids=placement.Owners();
    auto& conflicts=request.resident.storage_conflicts;for(auto& pair:conflicts)if(pair[0]>pair[1])std::swap(pair[0],pair[1]);
    std::sort(conflicts.begin(),conflicts.end());conflicts.erase(std::unique(conflicts.begin(),conflicts.end()),conflicts.end());
    // A single-block/no-route input still needs the existing measured GEMM
    // profile floor; moments use the evolution WORLD group after placement.
    if(request.stages.empty()) {const auto id=Task(MatrixOperation::kGemm,1,1,1,1);Phase("swap-minimum-evolution-kernel-floor",live,{id});}
  }
};
std::vector<U> TileDomain(const SwapJobPlan& plan);
U MomentBound(const SwapJobPlan& plan,S panel) {
  platform::NativeResidentBlockPlacement world;world.grid=platform::DefaultGenericMpiQualificationGrid(plan.resources.world_ranks);world.tile=1;world.threads=plan.resources.threads_per_rank;world.nodes=plan.resources.required_nodes;world.owners.resize(plan.resources.world_ranks);std::iota(world.owners.begin(),world.owners.end(),0);
  U bound=0;const auto sites=Mul({plan.program.spec.grid.rows,plan.program.spec.grid.columns});
  auto placements=SwapMomentPlacements(plan);const S prepared=placements.size();placements.push_back(world);
  // Geometry determines maximum local storage independently of owner labels.
  // The remaining bound inputs (world/frame/prepared) are fixed in this call.
  std::map<std::array<S,8>,U> cache;
  for(S ordinal=0;ordinal<plan.program.operations.size();++ordinal){const auto& op=plan.program.operations[ordinal];if(op.kind!=Kind::kMeasurement)continue;
    for(S block=0;block<op.before.columns.size();++block){
      const auto left=op.before.bond_bounds[block],right=op.before.bond_bounds[block+1],physical=std::min<S>(panel,op.before.physical_dimensions[block]);
      // Descriptor parents include all three channels and panel folds. These
      // actual finite bounds must fit both the deployment contract and LP64.
      const auto dimension=std::max({Mul({3,left}),Mul({3,right}),Mul({physical,left}),Mul({physical,right})});
      if(dimension>plan.resources.request.budget.max_matrix_dimension||dimension>std::numeric_limits<int>::max())throw local::ResourceLimit("moment descriptor exceeds admitted backend dimensions");
      for(const auto& candidate:placements)for(bool reverse:{false,true}){
        const S in=reverse?right:left,out=reverse?left:right;
        const std::array<S,8> key{in,out,physical,candidate.grid[0],candidate.grid[1],candidate.tile,op.before.columns.size(),sites};
        auto found=cache.find(key);
        if(found==cache.end()){
          auto placement=candidate;std::iota(placement.owners.begin(),placement.owners.end(),0);U maximum=0;
          // Renumbered row-major logical rank zero simultaneously maximizes every local matrix extent; workspace is rank-independent.
          maximum=platform::BoundSwapMomentWorkspace(placement,0,plan.resources.world_ranks,in,out,physical,plan.moment_frame_elements,op.before.columns.size(),sites,prepared).total_bytes;
          // Full old environment safely covers any different admitted owner.
          const U overlap=plan.prefer_resident_moments?Mul({3,in,in,sizeof(platform::ScalapackComplex128)}):0;
          found=cache.emplace(key,Add({maximum,overlap})).first;
        }
        bound=std::max(bound,found->second);
      }
    }
  }
  return bound;
}
bool SameAllocation(const ResourcePlan& a,const ResourcePlan& b) {
  if(a.required_nodes!=b.required_nodes||a.world_ranks!=b.world_ranks||a.ranks_per_node!=b.ranks_per_node||a.threads_per_rank!=b.threads_per_rank||a.resident_owners.size()!=b.resident_owners.size())return false;
  for(S i=0;i<a.resident_owners.size();++i) {const auto& x=a.resident_owners[i];const auto& y=b.resident_owners[i];if(x.id!=y.id||x.nodes!=y.nodes||x.ranks!=y.ranks||x.process_rows!=y.process_rows||x.process_cols!=y.process_cols||x.threads!=y.threads)return false;}return true;
}
std::vector<U> TileDomain(const SwapJobPlan& plan) {
  std::map<U,U> task_tiles;for(const auto& stage:plan.resources.stages)for(const auto& task:stage.tasks)task_tiles.emplace(task.id,task.tile);
  std::set<U> domain{std::min<U>(64,plan.resources.request.budget.max_tile)};
  for(const auto& operation:plan.operations) {U tile=0;for(auto id:operation.task_ids)tile=std::gcd(tile,task_tiles.at(id));if(tile)domain.insert(tile);if(plan.resources.request.resident.operation_pool)domain.insert(swap_layout::OperationTile(plan,operation.ordinal));}
  for(auto tile:domain)Require(tile&&tile<=plan.resources.request.budget.max_tile,"swap planned tile exceeds frozen deployment cap");
  return {domain.begin(),domain.end()};
}
U GroupCacheReserve(const SwapJobPlan& plan,const std::vector<U>& domain) {
  U bytes=0;std::map<std::vector<U>,U> groups;
  const auto add_group=[&](const std::vector<U>& ranks,U rows,U cols,U tile,U threads) {auto key=ranks;key.insert(key.end(),{rows,cols,tile,threads});groups.emplace(std::move(key),ranks.size());};
  for(const auto& owner:plan.resources.resident_owners)for(auto tile:domain){add_group(owner.ranks,owner.process_rows,owner.process_cols,tile,owner.threads);add_group(owner.ranks,1,owner.ranks.size(),tile,owner.threads);}
  if(plan.resources.request.native_resident_memory.packed_frame_elements)for(const auto& owner:plan.resources.resident_owners)for(U tile:{U{2},U{4}})add_group(owner.ranks,1,owner.ranks.size(),tile,owner.threads);
  // Core and WORLD measurement groups are additional cached placements.
  for(const auto& stage:plan.resources.stages)for(const auto& task:stage.tasks)if(!task.core_svd.ranks.empty()) {const auto& c=task.core_svd;add_group(c.ranks,c.process_rows,c.process_cols,c.tile,c.threads);}
  std::vector<U> world(plan.resources.world_ranks);std::iota(world.begin(),world.end(),0);const auto grid=platform::DefaultGenericMpiQualificationGrid(world.size());add_group(world,grid[0],grid[1],1,plan.resources.threads_per_rank);
  for(const auto& group:groups) {
    const auto ranks=group.second;bytes=Add({bytes,platform::native_runtime::GroupCacheMetadataBytes(ranks),platform::ScalapackNativeGemm::MetadataResidentBytes(ranks),4096});
  }
  return bytes;
}
U BaseGuard(const SwapJobPlan& p) {return Add({p.deployment.budget.runtime_guard_bytes,Mul({p.program.split_count,4096}),Mul({p.program.spec.numerics.chi_max,32})});}
SwapJobPlan Build(const distributed::SwapProgram& program,ResourcePlanRequest deployment,const std::filesystem::path& artifact,const std::filesystem::path& output,S panel,bool gate_consumer,bool node_total=true,swap_layout::NextWindowCache* layout_cache=nullptr) {
  Path(artifact);Path(output);
  Require(deployment.resident_tensor_route=="legacy-frame-v1","admitted tensor route requires serial incremental regrouping");
  Require(deployment.stages.empty()&&deployment.old_blocks.empty()&&deployment.candidate_blocks.empty()&&deployment.resident.owner_ids.empty()&&deployment.resident.task_bindings.empty()&&deployment.resident.storage_bindings.empty()&&deployment.resident.stage_retentions.empty()&&deployment.native_resident_memory.version==0&&deployment.native_resident_memory.phases.empty()&&deployment.native_resident_memory.frame_elements==4096&&deployment.native_resident_memory.packed_frame_elements==0&&deployment.native_resident_memory.admission_tiles.empty()&&deployment.retained_chi_max==0&&deployment.world_temporary_bytes_per_rank==0,"swap deployment must contain only profiles and policy");
  Require(deployment.native_resident_memory.memory_admission_policy.empty(),"swap deployment cannot inject derived memory admission policy");
  Require(deployment.resident.version==1&&deployment.budget.empty_tiles_qualified,"swap requires resident-v1 and qualified empty-local tile-1 support");
  Derive d;d.gate_consumer=gate_consumer;d.p.program=program;d.p.deployment=deployment;d.p.output_root=output;d.p.context_path=artifact.string()+".context/context.json";d.p.moment_panel_cap=panel;d.p.prefer_resident_moments=deployment.resident.independent_residency;d.request=deployment;d.request.retained_chi_max=program.spec.numerics.chi_max;d.request.native_resident_memory={2,4096,{},U{1}<<22};d.request.native_resident_memory.storage_grid_policy=deployment.resident.operation_pool?"owner-or-row-next-v1":"owner-or-row-v1";d.request.world_temporary_bytes_per_rank=detail::WorldBackendTemporaryFloor(d.request.budget);d.CompileBindings();
  if(node_total)d.request.native_resident_memory.memory_admission_policy="node-total-v1";
  const auto base=BaseGuard(d.p);U reserved=0,group_reserved=0;
  std::set<U> admitted_tiles{std::min<U>(64,d.request.budget.max_tile)};
  if(d.request.resident.operation_pool) {
    // Select actual NEXT axes/tile and WORLD before memory admission. The
    // internal proposal carries geometry only and never leaves this builder.
    // Every returned plan is replaced below by full lifetime admission under
    // the original deployment budget and all discovered guards.
    d.request.budget.runtime_guard_bytes=base;
    d.request.native_resident_memory.admission_tiles.assign(admitted_tiles.begin(),admitted_tiles.end());
    auto proposal=detail::ProposeOperationPoolGeometry(d.request);
    d.p.resources.request=d.request;
    d.p.resources.required_nodes=proposal.required_nodes;
    d.p.resources.world_ranks=proposal.world_ranks;
    d.p.resources.ranks_per_node=proposal.ranks_per_node;
    d.p.resources.threads_per_rank=proposal.threads_per_rank;
    d.p.resources.resident_owners=std::move(proposal.resident_owners);
    d.p.resources.stages=std::move(proposal.stages);
    FreezeSwapStorageLayouts(d.p,d.request,layout_cache);
    d.request.native_resident_memory.world_ranks=d.p.resources.world_ranks;
  }
  for(;;) {
    // Recompute the complete finite-tile lifetime envelope on each candidate.
    // A prior candidate's tensor-layout delta is not persistent common memory.
    d.request.native_resident_memory.admission_tiles.assign(admitted_tiles.begin(),admitted_tiles.end());
    d.request.budget.runtime_guard_bytes=Add({base,d.request.resident.operation_pool?0:reserved,group_reserved});
    if(d.request.resident.operation_pool)d.request.native_resident_memory.moment_workspace_bytes=reserved;
    d.p.resources=BuildResourcePlan(d.request);
    if(!node_total) {
      const auto physical=platform::ResolveRuntimeMemoryBudget({deployment.budget.node_memory_bytes,std::nullopt,std::nullopt},d.p.resources.ranks_per_node,std::nullopt,platform::RuntimeMemoryReservePolicy::kFivePercent);
      if(d.request.budget.rank_memory_bytes>physical.automatic_bytes_per_rank) {d.request.budget.rank_memory_bytes=physical.automatic_bytes_per_rank;continue;}
    }
    if(d.request.resident.operation_pool) {
      const bool layouts_changed=FreezeSwapStorageLayouts(d.p,d.request,layout_cache);
      const bool world_changed=d.request.native_resident_memory.world_ranks!=d.p.resources.world_ranks;
      d.request.native_resident_memory.world_ranks=d.p.resources.world_ranks;
      if(layouts_changed||world_changed)continue;
    }
    const auto tiles=TileDomain(d.p);const auto previous_size=admitted_tiles.size();
    admitted_tiles.insert(tiles.begin(),tiles.end());
    if(admitted_tiles.size()!=previous_size)continue;
    if(d.p.prefer_resident_moments){d.p.moment_frame_elements=std::min<U>(65536,std::numeric_limits<int>::max()/Mul({d.p.resources.world_ranks,sizeof(platform::native_runtime::Entry)}));Require(d.p.moment_frame_elements>0,"moment route frame cannot fit MPI count");}
    const auto moments=MomentBound(d.p,panel),groups=GroupCacheReserve(d.p,tiles);
    if(moments<=reserved&&groups<=group_reserved) {
      Require(std::includes(d.request.native_resident_memory.admission_tiles.begin(),d.request.native_resident_memory.admission_tiles.end(),tiles.begin(),tiles.end()),"swap execution tiles exceed admitted finite domain");
      // Persist the admitted maximum, including any earlier conservative tail.
      // The legacy-named tile/cache residual is now exactly group_reserved.
      d.p.moment_workspace_bytes=reserved;break;
    }
    reserved=std::max<U>(reserved,moments);group_reserved=std::max(group_reserved,groups);
  }
  return std::move(d.p);
}
// The recorded legacy mode is used only by full saved-plan validation.
SwapJobPlan BuildWithMemoryPolicy(const distributed::SwapProgram& program,ResourcePlanRequest deployment,const std::filesystem::path& artifact,const std::filesystem::path& output,bool node_total) {
  swap_layout::NextWindowCache window_cache;
  auto* layout_cache=deployment.resident.operation_pool?&window_cache:nullptr;
  detail::NativeGeometryCache geometry_cache;
  detail::NativeGeometryCacheScope geometry_scope(geometry_cache);
  // Prefer residency of the larger upcoming operand. If its compute floor
  // conflicts with independent gate work or live storage, retry the bounded
  // storage-only alternative under exactly the same physical memory/cap checks.
  const auto build=[&](S panel){try{return Build(program,deployment,artifact,output,panel,true,node_total,layout_cache);}catch(const local::ResourceLimit&){if(!deployment.resident.operation_reuse||deployment.resident.independent_residency)throw;return Build(program,deployment,artifact,output,panel,false,node_total,layout_cache);}};
  auto baseline=build(1);
  for(S panel=64;panel>1;panel/=2)try {auto larger=build(panel);if(SameAllocation(larger.resources,baseline.resources))return larger;}catch(const local::ResourceLimit&) {}
  return baseline;
}
}  // namespace
SwapJobPlan BuildSwapJobResourcePlan(const distributed::SwapProgram& program,ResourcePlanRequest deployment,const std::filesystem::path& artifact,const std::filesystem::path& output) {
  distributed::ValidateSwapProgram(program);
  return BuildPreparedSwapJobResourcePlan(program,std::move(deployment),artifact,output);
}
SwapJobPlan BuildPreparedSwapJobResourcePlan(const distributed::SwapProgram& program,ResourcePlanRequest deployment,const std::filesystem::path& artifact,const std::filesystem::path& output) {
  return BuildWithMemoryPolicy(program,std::move(deployment),artifact,output,true);
}
std::vector<U> SwapNativeTileDomain(const SwapJobPlan& plan) {return TileDomain(plan);}
std::array<S,2> SwapNativeStorageGrid(const PlannedResidentOwner& owner,std::array<S,2> shape,S tile,bool prefer_owner_grid) {
  Require(tile&&shape[0]&&shape[1],"swap storage grid needs nonempty shape/tile");
  const std::array<S,2> original{owner.process_rows,owner.process_cols},row{1,owner.ranks.size()};
  const auto occupancy=[&](std::array<S,2> g){return Mul({std::min<U>(shape[0]/tile+(shape[0]%tile!=0),g[0]),std::min<U>(shape[1]/tile+(shape[1]%tile!=0),g[1])});};
  const auto extent=[&](S n,S count){const auto blocks=n/tile;return Add({Mul({blocks/count,tile}),std::min<S>(tile,(blocks%count)*tile+n%tile)});};
  const auto peak=[&](std::array<S,2> g){return Mul({extent(shape[0],g[0]),extent(shape[1],g[1])});};
  const auto a=occupancy(original),b=occupancy(row);
  if(prefer_owner_grid&&a==owner.ranks.size()&&b==a)return original;
  return b>a||(b==a&&peak(row)<peak(original))?row:original;
}

Json SwapJobPlanToJson(const SwapJobPlan& p) {
  distributed::ValidateSwapProgram(p.program);
  return SwapJobPlanStructureToJson(p);
}
namespace {
Json EncodeSwapJobPlan(const SwapJobPlan& p,bool compact) {
  Json operations=Json::array(),storage=Json::array();
  for(const auto& b:p.operations)operations.push_back({{"ordinal",b.ordinal},{"compute_owner",b.compute_owner},{"task_ids",b.task_ids},{"before_owners",b.before_owners},{"after_owners",b.after_owners},{"before_storage",b.before_storage},{"after_storage",b.after_storage}});
  for(const auto& b:p.storage){storage.push_back({{"storage_id",b.storage_id},{"owner_id",b.owner_id},{"operation",b.operation},{"block",b.block},{"columns",b.columns},{"bound",{{"id",b.bound.id},{"left",b.bound.left},{"physical",b.bound.physical},{"right",b.bound.right}}}});
    if(p.resources.request.resident.operation_pool){storage.back()["row_axes"]=b.row_axes;storage.back()["column_axes"]=b.column_axes;storage.back()["tile"]=b.tile;if(p.resources.request.native_resident_memory.storage_grid_policy=="owner-or-row-next-v1")storage.back()["prefer_owner_grid"]=b.prefer_owner_grid;}
  }
  const auto base=BaseGuard(p),guard=p.resources.request.budget.runtime_guard_bytes;
  Require(guard>=base&&(p.resources.request.resident.operation_pool||guard-base>=p.moment_workspace_bytes),"swap guard arithmetic underflow");
  const auto tile_guard=guard-base-(p.resources.request.resident.operation_pool?0:p.moment_workspace_bytes);
  Json result={{"schema","sam.lingsheng.swap_job_plan.v1"},{"scientific_plan",distributed::SwapProgramStructureToJson(p.program)},{"deployment",ResourcePlanRequestToJson(p.deployment)},{"resources",compact?ResourcePlanWithoutSliceDiagnosticsToJson(p.resources):ResourcePlanToJson(p.resources)},{"operation_bindings",operations},{"storage_bindings",storage},{"execution",{{"output_root",p.output_root.generic_string()},{"platform_context",p.context_path.generic_string()},{"moments","t0-and-every-step"},{"moment_tile",p.moment_tile},{"moment_panel_cap",p.moment_panel_cap},{"moment_workspace_bytes",p.moment_workspace_bytes},{"native_tile_domain",TileDomain(p)},{"native_storage_grid_policy",p.resources.request.native_resident_memory.storage_grid_policy.empty()?"owner-or-row-v1":p.resources.request.native_resident_memory.storage_grid_policy},{"tile_and_group_cache_guard_bytes",tile_guard}}}};
  if(p.prefer_resident_moments){result["execution"]["moment_placement"]="resident-preferred-v1";result["execution"]["moment_frame_elements"]=p.moment_frame_elements;}
  if(compact){result["schema"]="sam.lingsheng.swap_job_plan.v2";result["resource_diagnostics"]="mps-slices-omitted-v1";}
  return result;
}
}
Json SwapJobPlanStructureToJson(const SwapJobPlan& p){return EncodeSwapJobPlan(p,false);}
Json SwapLaunchPlanToJson(const SwapJobPlan& p){return EncodeSwapJobPlan(p,true);}
bool IsSwapJobPlanSchema(const std::string& schema) {
  return schema=="sam.lingsheng.swap_job_plan.v1"||schema=="sam.lingsheng.swap_job_plan.v2";
}
SwapJobPlan SwapJobPlanFromJson(const Json& saved,const std::filesystem::path& artifact) {
  Require(saved.is_object()&&IsSwapJobPlanSchema(saved.at("schema").get<std::string>()),"invalid swap job plan schema");auto program=distributed::ParseAuthenticatedSwapProgram(saved.at("scientific_plan"));
  const bool compact=saved.at("schema")=="sam.lingsheng.swap_job_plan.v2";
  // Keep strict schema/type decoding. The complete swap rebuild below already
  // authenticates every resource field, including request and memory peaks.
  const auto recorded=detail::DecodeResourcePlanStructure(saved.at("resources"));
  auto rebuilt=BuildWithMemoryPolicy(program,ResourcePlanRequestFromJson(saved.at("deployment")),artifact,saved.at("execution").at("output_root").get<std::string>(),recorded.request.native_resident_memory.memory_admission_policy=="node-total-v1");
  Require((compact?SwapLaunchPlanToJson(rebuilt):SwapJobPlanToJson(rebuilt))==saved,
      "swap job plan differs from deterministic resource/ownership rebuild");
  // Keep the frozen view identical on the validating rank and attested followers.
  // v2 omits diagnostics only; ownership and memory peaks were rebuilt above.
  if(compact)rebuilt.resources.mps_slices.clear();
  return rebuilt;
}
}
