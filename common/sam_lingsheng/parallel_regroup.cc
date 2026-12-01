#include <cstdio>
#include "sam_lingsheng/parallel_regroup.h"
#include "sam_lingsheng/resource_plan_json.h"
#include "sam_lingsheng/tensor_placement.h"
#include "sam_lingsheng/joint_regroup_layout.h"
#include "sam_lingsheng/final_owner_gemm.h"
#include "sam_lingsheng/additional_gemm_qualification.h"
#include "distributed/persistent_matrix_compatibility.h"
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
#include "sam_lingsheng/resident_flow_test_hooks.h"
#endif
#include "distributed/persistent_tensor_packing.h"
#include "distributed/persistent_mps_state_bridge.h"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <set>

namespace sam::lingsheng {
namespace {
using namespace distributed;
using Fragment=PersistentRegroupFragment;
void Require(bool ok,const char* text) {
  if(!ok) throw local::LocalInputError(text);
}
void Hash(std::uint64_t* hash,std::uint64_t word) {
  for(unsigned i=0;i<64;i+=8) { *hash^=(word>>i)&255; *hash*=UINT64_C(1099511628211); }
}
const PlannedStage& Stage(const ResourcePlan& plan,std::uint64_t id) {
  for(const auto& stage:plan.stages) if(stage.id==id) return stage;
  throw local::LocalInputError("transition refers to unknown stage");
}
ExecutionGroup& Group(std::vector<ExecutionGroup>& groups,std::uint64_t id) {
  for(auto& g:groups) if(g.task.id==id) return g;
  throw local::LocalInputError("transition refers to missing execution group");
}
const MatrixTask& Matrix(const ResourcePlan& plan,std::uint64_t id) {
  for(const auto& s:plan.request.stages)
    for(const auto& t:s.tasks) if(t.id==id) return t;
  throw local::LocalInputError("transition refers to missing matrix envelope");
}
void ValidateStage(const ResourcePlan& plan,std::uint64_t stage_id,
                   const std::vector<std::uint64_t>& ids,MatrixOperation operation) {
  std::set<std::uint64_t> nonzero;
  for(auto id:ids) if(id) Require(nonzero.insert(id).second,"two independent chains share a task");
  if(nonzero.empty()) { Require(stage_id==0,"empty stage must use ID zero"); return; }
  const auto& stage=Stage(plan,stage_id);
  Require(nonzero.size()==stage.tasks.size(),"transition does not cover its whole stage");
  for(const auto& task:stage.tasks) {
    Require(nonzero.count(task.id)==1,"stage task has no logical chain");
    Require(Matrix(plan,task.id).operation==operation,"wrong matrix operation for chain");
  }
}
void ValidateTransition(const ResourcePlan& plan,const RegroupTransitionAssignment& a) {
  const auto topology=local::BuildRegroupingPlan(a.source_partition,a.target_partition);
  Require(a.source_task_ids.size()==topology.source_splits().size() &&
          a.target_task_ids.size()==topology.target_merges().size() &&
          a.target_storage_ids.size()==topology.target_merges().size(),"transition assignment length mismatch");
  for(std::size_t i=0;i<a.source_task_ids.size();++i)
    Require((a.source_task_ids[i]==0)==(topology.source_splits()[i].refinement_segments.size()==1),
            "split task zero is reserved for no-op chains");
  for(std::size_t i=0;i<a.target_task_ids.size();++i)
    Require((a.target_task_ids[i]==0)==(topology.target_merges()[i].refinement_count==1),
            "merge task zero is reserved for no-op chains");
  ValidateStage(plan,a.split_stage_id,a.source_task_ids,MatrixOperation::kSvd);
  ValidateStage(plan,a.merge_stage_id,a.target_task_ids,MatrixOperation::kGemm);
  std::set<std::uint64_t> storage;
  for(auto id:a.target_storage_ids) {
    Require(storage.insert(id).second,"target storage IDs must be distinct");
    Require(std::any_of(plan.request.candidate_blocks.begin(),plan.request.candidate_blocks.end(),
        [id](const auto& b){return b.id==id;}),"target storage ID was not reserved");
  }
}
void CheckShape(const ResourcePlan& plan,const PlannedTask& task,
                std::size_t m,std::size_t n,std::size_t k=0) {
  const auto& bound=Matrix(plan,task.id);
  Require(MatrixTaskAdmitsShape(bound,m,n,k),"actual matrix exceeds frozen chain envelope");
  if(!task.matrix_row_tile && !task.matrix_col_tile) (void)SelectRuntimeMatrixTile(task,task.tile,m,n,k,
                              plan.request.budget.empty_tiles_qualified);
}
RegroupKernelLayout Kernel(const PlannedTask& task) {
  // The builder and real workspace query use this same adapted tile.
  return {{task.process_rows,task.process_cols},RuntimeMatrixTiles(task)};
}
std::size_t PrefetchBytes(const PersistentTensorLayoutV1& source,const PlannedTask& task,
                          const std::string& id,std::size_t rank,bool resident) {
  const auto layout=GroupInputLayout(source,task,id);
  if(resident && SamePersistentTensorPacking(source,layout)) return 0;
  std::size_t elements=0;
  for(std::size_t i=0;i<PersistentLocalTensorTileCount(layout,rank);++i)
    elements=local::CheckedAdd({elements,PersistentLocalTensorTileAt(layout,rank,i).element_count});
  return local::CheckedMultiply({elements,sizeof(sam::Complex)});
}
Fragment StageInput(Fragment fragment,
    const ExecutionGroup& group,const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& world,const std::shared_ptr<local::MemoryLedger>& ledger,
    const std::string& world_id,std::uint64_t event,bool resident,
    std::optional<bool> matrix_left=std::nullopt,const PlannedTask* matrix_task=nullptr) {
  if(matrix_left) {
    std::optional<PersistentMatrixRedistributionPlan> plan;
    AgreeGroupPhase(world,event,19,[&] {
      const auto input=BuildGroupMergeMatrixInput(fragment.Layout(),matrix_task ? *matrix_task : group.task,world_id,*matrix_left);
      plan.emplace(PlanPersistentTensorToMatrix(*input.layout,*input.view,
          {world.process_group_fingerprint(),UINT64_C(0x4d41545253544700)+event,100,world.logical_rank()},
          {world.logical_size(),options.transfer_tile_elements,options.memory_bytes_per_rank,
           local::CheckedAdd({input.layout->global_shape().element_count(),world.logical_size(),1}),ledger},&world));
      Require(plan->ready(),"group matrix input plan is not ready");
    });
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
    const auto& payload=fragment.matrix ? fragment.matrix->local_payload().values() :
        (fragment.owned ? fragment.owned->local_payload().values() : fragment.borrowed->local_payload());
    const auto* before=payload.data();
    const auto elements=payload.size();
    bool compatible=false;
    if(fragment.matrix) {
      const auto& a=fragment.matrix->matrix_view(); const auto& b=plan->matrix_view();
      compatible=a.process_group_id()==b.process_group_id() && a.rank_order()==b.rank_order() &&
          SamePersistentMatrixLocalPacking(a,b);
    }
    const bool owned=fragment.matrix.has_value() || fragment.owned.has_value();
    test_support::BeginResidentStage();
#endif
    auto output=MatricizePersistentRegroupFragment(std::move(fragment),*plan,ledger,world);
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
    test_support::EndResidentStage(before,output.local_payload().data(),elements,compatible,owned);
#endif
    return Fragment::OwnMatrix(std::move(output));
  }
  std::optional<PersistentDistributedTensorView> source;
  std::shared_ptr<const PersistentTensorLayoutV1> layout;
  bool compatible=false;
  std::vector<std::uint64_t> decision;
  AgreeGroupPhase(world,event,20,[&] {
    source.emplace(fragment.View());
    const auto planned=GroupInputLayout(source->layout(),group.task,world_id);
    layout=std::make_shared<const PersistentTensorLayoutV1>(planned);
    compatible=resident && SamePersistentTensorPacking(source->layout(),*layout);
    decision={source->layout().fingerprint(),layout->fingerprint(),
              compatible ? 1U : 0U,fragment.owned ? 1U : 0U};
  });
  if(resident) {
    const auto key=BuildCollectiveOperationKey({world.process_group_fingerprint(),event,
        UINT64_C(0x526573496e707574),0,source->layout().identity().generation()});
    const auto decisions=world.ExchangeFixedWords(key,decision,4);
    AgreeGroupPhase(world,event,21,[&] {
      Require(decisions.size()==local::CheckedMultiply({world.logical_size(),std::size_t{4}}),
              "resident stage decision has invalid width");
      for(std::size_t r=0;r<world.logical_size();++r)
        for(std::size_t f=0;f<4;++f)
          Require(decisions[4*r+f]==decision[f],"resident stage ownership or packing diverged");
    });
  }
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
  const auto* before=source->local_payload().data();
  const auto elements=source->local_payload().size();
  const bool owned=fragment.owned.has_value();
  test_support::BeginResidentStage();
#endif
  std::optional<Fragment> output;
  if(compatible) {
    AgreeGroupPhase(world,event,22,[&] {
      if(fragment.owned) {
        Require(fragment.owned->local_payload().BelongsTo(ledger) &&
                fragment.owned->local_payload().memory_kind()==local::MemoryKind::kResident,
                "resident stage owned payload has another memory lease");
        output.emplace(Fragment::Own(BuildPersistentDistributedTensor(*layout,world.logical_rank(),
            std::move(fragment.owned->local_payload()))));
      } else {
        output.emplace(Fragment::Borrow(RebindPersistentTensorReadView(*source,*layout,
            world.logical_rank())));
      }
    });
  } else if(resident) {
    output.emplace(Fragment::Own(RelayoutPersistentRegroupFragment(std::move(fragment),
        *layout,event,options,world,ledger)));
  } else {
    output.emplace(Fragment::Own(RelayoutPersistentRegroupTensor(*source,*layout,event,options,world,ledger)));
  }
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
  const auto* after=output->owned ? output->owned->local_payload().data() :
                                  output->borrowed->local_payload().data();
  test_support::EndResidentStage(before,after,elements,
      SamePersistentTensorPacking(source->layout(),*layout),owned);
#endif
  return std::move(*output);
}
void RequireResidentSplitOwners(const PersistentTensorLayoutV1& source,const PlannedTask& task) {
  // The formal bridge appends empty world members. Only actual storage owners
  // establish source residency; the target still retains its full backend group.
  for(const auto rank:source.rank_order())
    if(PersistentLocalTensorTileCount(source,rank)!=0)
      Require(std::find(task.ranks.begin(),task.ranks.end(),rank)!=task.ranks.end(),
              "resident split source owner is outside its frozen task group");
}
std::uint64_t Bits(double value) {
  std::uint64_t result=0; std::memcpy(&result,&value,sizeof(value)); return result;
}
double Real(std::uint64_t value) {
  double result=0; std::memcpy(&result,&value,sizeof(result)); return result;
}
LeasedBuffer<double> ExportBoundary(const std::vector<double>* values,
    const ResourcePlan& resource,const ExecutionGroup& group,MPI_Comm comm,
    CollectiveTransport& world,const std::shared_ptr<local::MemoryLedger>& ledger,
    std::uint64_t event) {
  std::array<std::uint64_t,1> words{};
  AgreeGroupPhase(world,event,21,[&] {
    Require(!group.transport || values!=nullptr,"split omitted boundary");
    words={group.transport ? values->size() : 0};
  });
  BroadcastWords(&words,group.task.ranks.front(),comm,world,event);
  const auto count=words.at(0);
  std::size_t bytes=0;
  AgreeGroupPhase(world,event,22,[&] {
    Require(count>0 && count<=static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "exported boundary has invalid MPI length");
    bytes=local::CheckedMultiply({count,sizeof(double)});
  });
  // Spectra are replicated on storage-only ranks too. Admit this growth on
  // each physical node before allocating or broadcasting its resident lease.
  std::vector<ExecutionGroup> no_kernels;
  AdmitExecutionGroups(resource,0,no_kernels,world,ledger,bytes);
  std::optional<LeasedBuffer<double>> result;
  AgreeGroupPhase(world,event,24,[&] {
    result.emplace(ledger,count);
    if(group.transport) {
      Require(values->size()==count,"group spectrum length disagrees with its root");
      std::copy(values->begin(),values->end(),result->begin());
    }
  });
  if(MPI_Bcast(result->data(),static_cast<int>(count),MPI_DOUBLE,
               static_cast<int>(group.task.ranks.front()),comm)!=MPI_SUCCESS)
    throw local::InternalFault("group boundary broadcast failed");
  return std::move(*result);
}
RegroupSvdEvidence ExportEvidence(const RegroupSvdEvidence* evidence,
    const ExecutionGroup& group,MPI_Comm comm,CollectiveTransport& world,
    std::uint64_t event) {
  std::array<std::uint64_t,11> w{};
  AgreeGroupPhase(world,event,23,[&] {
    if(group.transport) {
      Require(evidence!=nullptr,"split omitted evidence");
      const auto& e=*evidence;
      w={e.event_index,e.full_rank,e.retained_rank,Bits(e.relative_discarded_weight),
         e.tolerance_satisfied,e.hit_rank_cap,Bits(e.reconstruction_residual),
         Bits(e.left_orthogonality_residual),Bits(e.right_orthogonality_residual),
         e.fingerprint,e.diagnostics_measured};
    }
  });
  BroadcastWords(&w,group.task.ranks.front(),comm,world,event);
  return {w[0],w[1],w[2],Real(w[3]),w[4]!=0,w[5]!=0,Real(w[6]),Real(w[7]),Real(w[8]),w[9],w[10]!=0};
}
struct Refinement {
  std::vector<Fragment> fragments;
  std::vector<LeasedBuffer<double>> boundaries;
  std::vector<RegroupSvdEvidence> evidence;
};
std::uint64_t AdaptTile(const ResourcePlan& plan,const PlannedTask& task,
                       std::uint64_t tile,std::size_t m,std::size_t n,std::size_t k=0) {
  return SelectRuntimeMatrixTile(task,tile,m,n,k,
                                plan.request.budget.empty_tiles_qualified);
}
std::vector<std::pair<std::uint64_t,std::uint64_t>> SplitTiles(
    const ResourcePlan& plan,const RegroupTransitionAssignment& a,
    const DistributedBlockMps& state,const local::RegroupingPlan& topology) {
  std::vector<std::pair<std::uint64_t,std::uint64_t>> result;
  if(!a.split_stage_id) return result;
  for(std::size_t i=0;i<a.source_task_ids.size();++i) {
    if(!a.source_task_ids[i]) continue;
    const auto& tasks=Stage(plan,a.split_stage_id).tasks;
    const auto& task=*std::find_if(tasks.begin(),tasks.end(),[&](const auto& t){return t.id==a.source_task_ids[i];});
    const auto view=BuildPersistentMpsBlockLayout(state,state.partition_identity()->ordered_blocks()[i].block_id);
    const auto shape=view.global_shape().extents();
    std::size_t left=shape[0],physical=shape[1];
    auto tile=task.tile;
    const auto& segments=topology.source_splits()[i].refinement_segments;
    for(std::size_t j=0;j+1<segments.size();++j) {
      const auto width=local::CheckedPowerOfTwo(segments[j]); physical/=width;
      tile=AdaptTile(plan,task,tile,local::CheckedMultiply({left,width}),local::CheckedMultiply({physical,shape[2]}));
      // A later retained rank can be as small as one. This is a geometry lower
      // bound only: it never changes the requested truncation or bond cap.
      left=1;
    }
    result.emplace_back(task.id,tile);
  }
  return result;
}
std::vector<std::pair<std::uint64_t,std::uint64_t>> MergeTiles(
    const ResourcePlan& plan,const RegroupTransitionAssignment& a,
    const local::RegroupingPlan& topology,const Refinement& refinement,
    const std::vector<std::pair<std::uint64_t,std::uint64_t>>& limits) {
  std::vector<std::pair<std::uint64_t,std::uint64_t>> result;
  if(!a.merge_stage_id) return result;
  for(std::size_t i=0;i<a.target_task_ids.size();++i) {
    if(!a.target_task_ids[i]) continue;
    const auto& tasks=Stage(plan,a.merge_stage_id).tasks;
    const auto& task=*std::find_if(tasks.begin(),tasks.end(),[&](const auto& t){return t.id==a.target_task_ids[i];});
    const auto& merge=topology.target_merges()[i];
    auto shape=refinement.fragments[merge.refinement_begin].Layout().global_shape().extents();
    auto tile=task.tile;
    for(const auto& limit:limits) if(limit.first==task.id) tile=limit.second;
    for(std::size_t j=1;j<merge.refinement_count;++j) {
      const auto next=refinement.fragments[merge.refinement_begin+j].Layout().global_shape().extents();
      tile=AdaptTile(plan,task,tile,local::CheckedMultiply({shape[0],shape[1]}),
                     local::CheckedMultiply({next[1],next[2]}),shape[2]);
      shape={shape[0],local::CheckedMultiply({shape[1],next[1]}),next[2]};
    }
    result.emplace_back(task.id,tile);
  }
  return result;
}
Refinement Split(const ResourcePlan& resource,const RegroupTransitionAssignment& assignment,
    const DistributedBlockMps& state,const local::RegroupingPlan& topology,
    const CollectiveReplicatedRegroupOptions& options,CollectiveTransport& world,
    const std::shared_ptr<local::MemoryLedger>& ledger,
    benchmark::PerformanceProfileRecorder* recorder,std::vector<ExecutionGroup>& groups,
    MPI_Comm comm,const std::string& world_id) {
  Refinement result;
  std::vector<std::optional<Fragment>> staged;
  std::vector<std::optional<PersistentRegroupMatrixSplitResult>> computed;
  std::vector<std::size_t> evidence_begin;
  std::size_t prefetch_bytes=0;
  AgreeGroupPhase(world,assignment.split_stage_id,10,[&] {
    const auto count=topology.source_splits().size();
    staged.resize(count); computed.resize(count); evidence_begin.resize(count);
    result.fragments.reserve(topology.refinement_partition().size());
    result.boundaries.reserve(topology.refinement_partition().size()-1);
    result.evidence.reserve(topology.refinement_partition().size()-count);
    std::size_t ordinal=0;
    for(std::size_t i=0;i<count;++i) {
      evidence_begin[i]=ordinal;
      ordinal+=topology.source_splits()[i].refinement_segments.size()-1;
      if(!assignment.source_task_ids[i]) continue;
      const auto view=BuildPersistentMpsBlockLayout(state,state.partition_identity()->ordered_blocks()[i].block_id);
      const auto shape=view.global_shape().extents();
      std::size_t left=shape[0],physical=shape[1];
      const auto& task=Group(groups,assignment.source_task_ids[i]).task;
      if(resource.request.resident.version==1) RequireResidentSplitOwners(view,task);
      prefetch_bytes=local::CheckedAdd({prefetch_bytes,PrefetchBytes(view,task,world_id,
          world.logical_rank(),resource.request.resident.version==1)});
      const auto& segments=topology.source_splits()[i].refinement_segments;
      for(std::size_t j=0;j+1<segments.size();++j) {
        const auto width=local::CheckedPowerOfTwo(segments[j]);
        const auto m=local::CheckedMultiply({left,width});
        physical/=width;
        const auto n=local::CheckedMultiply({physical,shape[2]});
        CheckShape(resource,task,m,n);
        left=std::min(m,n);
        if(options.chi_max) left=std::min(left,*options.chi_max);
      }
    }
  });
  AdmitExecutionGroups(resource,assignment.split_stage_id,groups,world,ledger,prefetch_bytes);
  // Complete every world input transfer before any concurrent subgroup SVD.
  for(std::size_t i=0;i<staged.size();++i) {
    if(!assignment.source_task_ids[i]) continue;
    std::optional<Fragment> source;
    AgreeGroupPhase(world,assignment.split_stage_id,17,[&] {
      source.emplace(Fragment::Borrow(BuildPersistentMpsBlockReadView(state,
          state.partition_identity()->ordered_blocks()[i].block_id)));
    });
    staged[i].emplace(StageInput(std::move(*source),Group(groups,assignment.source_task_ids[i]),
        options,world,ledger,world_id,100+i,resource.request.resident.version==1));
  }
  AdmitExecutionGroups(resource,assignment.split_stage_id,groups,world,ledger);
  AgreeGroupPhase(world,assignment.split_stage_id,11,[&] {
    for(std::size_t i=0;i<staged.size();++i) {
      if(!assignment.source_task_ids[i]) continue;
      auto& group=Group(groups,assignment.source_task_ids[i]);
      if(!group.transport) continue;
      AgreeGroupPhase(*group.transport,assignment.split_stage_id,11,[&] {
        staged[i].emplace(RebindFragmentToGroup(std::move(*staged[i]),group,ledger));
      });
      const auto* preceding=i==0 ? nullptr : &state.bonds()[i-1].singular_values();
      std::optional<PersistentDistributedTensorView> split_view;
      AgreeGroupPhase(*group.transport,assignment.split_stage_id,18,[&] {
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
        test_support::FireFaultProbe(test_support::FaultPoint::kSplitView);
#endif
        split_view.emplace(staged[i]->View());
      });
      if(resource.request.resident.version==1) {
        computed[i].emplace(ExecutePersistentRegroupMatrixSplitChain(*split_view,
            topology.source_splits()[i].refinement_segments,preceding,evidence_begin[i],
            options,*group.backends->svd,*group.transport,ledger,recorder,Kernel(group.task)));
      } else {
        auto legacy=ExecutePersistentRegroupSplitChain(*split_view,
            topology.source_splits()[i].refinement_segments,preceding,evidence_begin[i],
            options,*group.backends->svd,*group.transport,ledger,recorder,Kernel(group.task));
        computed[i].emplace();
        for(auto& tensor:legacy.fragments) computed[i]->fragments.push_back(Fragment::Own(std::move(tensor)));
        computed[i]->boundaries=std::move(legacy.boundaries);
        computed[i]->evidence=std::move(legacy.evidence);
      }
    }
  });
  for(std::size_t i=0;i<staged.size();++i) {
    const auto task=assignment.source_task_ids[i];
    if(!task) {
      AgreeGroupPhase(world,assignment.split_stage_id,12,[&] {
        result.fragments.push_back(Fragment::Borrow(BuildPersistentMpsBlockReadView(
            state,state.partition_identity()->ordered_blocks()[i].block_id)));
      });
    } else {
      auto& group=Group(groups,task);
      const auto count=topology.source_splits()[i].refinement_segments.size();
      for(std::size_t j=0;j<count;++j) {
        std::optional<Fragment> fragment;
        AgreeGroupPhase(world,assignment.split_stage_id,13,[&] {
          if(group.transport) fragment.emplace(std::move(computed[i]->fragments.at(j)));
        });
        auto exported=ExportGroupFragment(fragment,group,world_id,comm,world,ledger,200+result.fragments.size());
        AgreeGroupPhase(world,assignment.split_stage_id,14,[&] {
          result.fragments.push_back(std::move(exported));
        });
        if(j+1==count) continue;
        auto boundary=ExportBoundary(group.transport ? &computed[i]->boundaries[j].values() : nullptr,
                                      resource,group,comm,world,ledger,300+result.boundaries.size());
        const auto evidence=ExportEvidence(group.transport ? &computed[i]->evidence[j] : nullptr,
                                           group,comm,world,400+result.evidence.size());
        AgreeGroupPhase(world,assignment.split_stage_id,15,[&] {
          result.boundaries.push_back(std::move(boundary)); result.evidence.push_back(evidence);
        });
      }
    }
    if(i+1<staged.size()) {
      AgreeGroupPhase(world,assignment.split_stage_id,16,[&] {
        const auto& original=state.bonds()[i].singular_values();
        LeasedBuffer<double> boundary(ledger,original.size());
        std::copy(original.begin(),original.end(),boundary.begin());
        result.boundaries.push_back(std::move(boundary));
      });
    }
  }
  return result;
}
std::vector<PersistentDistributedTensor> Merge(const ResourcePlan& resource,
    const RegroupTransitionAssignment& assignment,const local::RegroupingPlan& topology,
    Refinement* refinement,const CollectiveReplicatedRegroupOptions& options,
    CollectiveTransport& world,const std::shared_ptr<local::MemoryLedger>& ledger,
    std::vector<ExecutionGroup>& groups,MPI_Comm comm,const std::string& world_id) {
  std::vector<std::vector<Fragment>> staged;
  std::vector<std::optional<Fragment>> computed;
  std::vector<PersistentDistributedTensor> targets;
  std::vector<std::optional<PlannedTask>> native_tasks;
  std::vector<const char*> native_reasons;
  std::vector<std::optional<AdditionalGemmRuntimeBinding>> runtime_bindings;
  std::vector<std::uint64_t> native_scopes;
  AgreeGroupPhase(world,assignment.merge_stage_id,46,[&] {
    native_tasks.resize(topology.target_merges().size());
    native_reasons.resize(native_tasks.size(),"not-two-fragment-merge");
    runtime_bindings.resize(native_tasks.size()); native_scopes.resize(native_tasks.size());
    for(std::size_t i=0;i<native_tasks.size();++i) {
      const auto& merge=topology.target_merges()[i];
      if(!assignment.target_task_ids[i] || merge.refinement_count!=2) continue;
      const auto& left=refinement->fragments[merge.refinement_begin].Layout();
      const auto& right=refinement->fragments[merge.refinement_begin+1].Layout();
      const auto& group=Group(groups,assignment.target_task_ids[i]);
      native_tasks[i]=PlanFinalOwnerGemm(resource,group.task,assignment.target_storage_ids[i],
          left.global_shape().extents(),right.global_shape().extents(),&native_reasons[i]);
      native_scopes[i]=UINT64_C(14695981039346656037);
      for(const auto value:{world.process_group_fingerprint(),assignment.merge_stage_id,
          group.task.id,left.identity().fingerprint(),right.identity().fingerprint()})
        Hash(&native_scopes[i],value);
    }
  });
  // Existing frozen rank/node admission precedes the runtime metadata binding.
  AdmitExecutionGroups(resource,assignment.merge_stage_id,groups,world,ledger);
  for(std::size_t i=0;i<native_tasks.size();++i) {
    if(!native_tasks[i]) continue;
    auto& group=Group(groups,assignment.target_task_ids[i]);
    const auto& merge=topology.target_merges()[i];
    MatrixShape shape;
    AgreeGroupPhase(world,assignment.merge_stage_id,49,[&] {
      const auto& a=refinement->fragments[merge.refinement_begin].Layout().global_shape().extents();
      const auto& b=refinement->fragments[merge.refinement_begin+1].Layout().global_shape().extents();
      shape={local::CheckedMultiply({a[0],a[1]}),local::CheckedMultiply({b[1],b[2]}),a[2]};
    });
    if(!AdmitRuntimeGemmLayout(resource,assignment.merge_stage_id,group,*native_tasks[i],shape,world)) {
      native_reasons[i]="runtime-memory-admission"; native_tasks[i].reset(); continue;
    }
    AgreeGroupPhase(world,assignment.merge_stage_id,47,[&] {
      if(!group.transport) return;
      const auto& task=*native_tasks[i];
      runtime_bindings[i]=BindAdditionalGemmRuntimeGrid(*group.backends->gemm,*group.placement,
          *group.transport,{task.process_rows,task.process_cols},RuntimeMatrixTiles(task),
          group.backends->thread_policy->applied_threads(),native_scopes[i],ledger,
          std::min<std::size_t>(resource.rank_memory_ceiling,local::CheckedAdd({
              ledger->resident_bytes(),ledger->workspace_bytes(),group.task.temporary_bytes_per_rank})));
    });
    std::array<std::uint64_t,1> enabled{runtime_bindings[i].has_value() ? UINT64_C(1) : UINT64_C(0)};
    BroadcastWords(&enabled,group.task.ranks.front(),comm,world,9000+i);
    AgreeGroupPhase(world,assignment.merge_stage_id,48,[&] {
      Require(enabled[0]<=1,"additional GEMM runtime binding status is invalid");
      if(!enabled[0]) { native_reasons[i]="additional-grid-runtime-binding"; native_tasks[i].reset(); return; }
      Require(!group.transport || runtime_bindings[i].has_value(),
          "additional GEMM runtime binding diverged on group members");
    });
  }
  // Main-thread metadata only: exactly one bounded record per two-factor
  // merge, after the real admission/binding decision and before staging.
  if(world.logical_rank()==0) for(std::size_t i=0;i<native_tasks.size();++i) {
    const auto& merge=topology.target_merges()[i];
    if(!assignment.target_task_ids[i] || merge.refinement_count!=2) continue;
    const auto& a=refinement->fragments[merge.refinement_begin].Layout().global_shape().extents();
    const auto& b=refinement->fragments[merge.refinement_begin+1].Layout().global_shape().extents();
    const auto& task=native_tasks[i] ? *native_tasks[i] : Group(groups,assignment.target_task_ids[i]).task;
    std::fprintf(stderr,"SAM_FINAL_OWNER stage=%llu task=%llu storage=%llu m=%llu n=%llu k=%llu left_bond=%llu right_bond=%llu ranks=%llu grid=%llux%llu tile=%llux%llu selected=%d reason=%s\n",
        static_cast<unsigned long long>(assignment.merge_stage_id),static_cast<unsigned long long>(task.id),
        static_cast<unsigned long long>(assignment.target_storage_ids[i]),
        static_cast<unsigned long long>(local::CheckedMultiply({a[0],a[1]})),
        static_cast<unsigned long long>(local::CheckedMultiply({b[1],b[2]})),
        static_cast<unsigned long long>(a[2]),static_cast<unsigned long long>(a[0]),
        static_cast<unsigned long long>(b[2]),static_cast<unsigned long long>(task.ranks.size()),
        static_cast<unsigned long long>(task.process_rows),static_cast<unsigned long long>(task.process_cols),
        static_cast<unsigned long long>(RuntimeMatrixTiles(task)[0]),
        static_cast<unsigned long long>(RuntimeMatrixTiles(task)[1]),native_tasks[i].has_value(),native_reasons[i]);
  }
  std::size_t prefetch_bytes=0;
  AgreeGroupPhase(world,assignment.merge_stage_id,50,[&] {
    staged.resize(topology.target_merges().size()); computed.resize(staged.size());
    targets.reserve(staged.size());
    for(std::size_t i=0;i<staged.size();++i) {
      const auto& merge=topology.target_merges()[i];
      staged[i].reserve(merge.refinement_count);
      if(!assignment.target_task_ids[i]) continue;
      const auto& task=Group(groups,assignment.target_task_ids[i]).task;
      const auto& input_task=native_tasks[i] ? *native_tasks[i] : task;
      for(std::size_t j=0;j<merge.refinement_count;++j) {
        const auto& fragment=refinement->fragments[merge.refinement_begin+j];
        if(resource.request.resident.version==1) {
          const auto input=BuildGroupMergeMatrixInput(fragment.Layout(),input_task,world_id,j==0);
          const auto matrix=BuildBlockCyclicMatrixLayoutV1(*input.view,world.logical_size());
          prefetch_bytes=local::CheckedAdd({prefetch_bytes,local::CheckedMultiply({
              matrix.local_shape(world.logical_rank()).element_count,sizeof(sam::Complex)})});
        } else prefetch_bytes=local::CheckedAdd({prefetch_bytes,PrefetchBytes(
            fragment.Layout(),task,world_id,world.logical_rank(),false)});
      }
      auto shape=refinement->fragments[merge.refinement_begin].Layout().global_shape().extents();
      for(std::size_t j=1;j<merge.refinement_count;++j) {
        const auto next=refinement->fragments[merge.refinement_begin+j].Layout().global_shape().extents();
        CheckShape(resource,task,local::CheckedMultiply({shape[0],shape[1]}),
                   local::CheckedMultiply({next[1],next[2]}),shape[2]);
        shape={shape[0],local::CheckedMultiply({shape[1],next[1]}),next[2]};
      }
    }
  });
  AdmitExecutionGroups(resource,assignment.merge_stage_id,groups,world,ledger,prefetch_bytes);
  for(std::size_t i=0;i<staged.size();++i) {
    if(!assignment.target_task_ids[i]) continue;
    auto& group=Group(groups,assignment.target_task_ids[i]);
    const auto& merge=topology.target_merges()[i];
    for(std::size_t j=0;j<merge.refinement_count;++j) {
      std::optional<Fragment> merge_input;
      AgreeGroupPhase(world,assignment.merge_stage_id,55,[&] {
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
        test_support::FireFaultProbe(test_support::FaultPoint::kMergeView);
#endif
        auto& fragment=refinement->fragments[merge.refinement_begin+j];
        merge_input.emplace(resource.request.resident.version==1 ? std::move(fragment) :
                            Fragment::Borrow(fragment.View()));
      });
      auto input=StageInput(std::move(*merge_input),group,options,world,ledger,world_id,
          500+merge.refinement_begin+j,resource.request.resident.version==1,
          resource.request.resident.version==1 ? std::optional<bool>(j==0) : std::nullopt,
          native_tasks[i] ? &*native_tasks[i] : nullptr);
      AgreeGroupPhase(world,assignment.merge_stage_id,51,[&] { staged[i].push_back(std::move(input)); });
    }
  }
  AdmitExecutionGroups(resource,assignment.merge_stage_id,groups,world,ledger);
  AgreeGroupPhase(world,assignment.merge_stage_id,52,[&] {
    for(std::size_t i=0;i<staged.size();++i) {
      if(!assignment.target_task_ids[i]) continue;
      auto& group=Group(groups,assignment.target_task_ids[i]);
      if(!group.transport) continue;
      AgreeGroupPhase(*group.transport,assignment.merge_stage_id,52,[&] {
        if(native_tasks[i]) {
          const auto& task=*native_tasks[i];
          Require(runtime_bindings[i].has_value() && runtime_bindings[i]->Matches(
              *group.backends->gemm,*group.placement,*group.transport,
              {task.process_rows,task.process_cols},RuntimeMatrixTiles(task),
              group.backends->thread_policy->applied_threads(),native_scopes[i]),
              "native final GEMM has no current scoped runtime binding");
        }
        for(auto& fragment:staged[i]) fragment=RebindFragmentToGroup(std::move(fragment),group,ledger);
      });
      const auto& merge=topology.target_merges()[i];
      auto current=std::move(staged[i][0]);
      for(std::size_t j=1;j<staged[i].size();++j) {
        if(resource.request.resident.version==1) {
          current=ExecutePersistentRegroupMatrixMerge(std::move(current),std::move(staged[i][j]),
              refinement->boundaries[merge.refinement_begin+j-1].values(),
              merge.refinement_begin+j,options,*group.backends->gemm,*group.transport,ledger,
              Kernel(native_tasks[i] ? *native_tasks[i] : group.task));
        } else {
          auto next=ExecutePersistentRegroupMerge(std::move(current),std::move(staged[i][j]),
              refinement->boundaries[merge.refinement_begin+j-1].values(),
              merge.refinement_begin+j,options,*group.backends->gemm,*group.transport,ledger,Kernel(group.task));
          current=Fragment::Own(std::move(next));
        }
      }
      computed[i].emplace(std::move(current));
    }
  });
  for(std::size_t i=0;i<staged.size();++i) {
    std::optional<Fragment> exported;
    const auto task=assignment.target_task_ids[i];
    if(task) exported.emplace(ExportGroupFragment(computed[i],Group(groups,task),
                                               world_id,comm,world,ledger,600+i));
    std::shared_ptr<const PersistentTensorLayoutV1> layout;
    std::optional<Fragment> final_input;
    AgreeGroupPhase(world,assignment.merge_stage_id,53,[&] {
      const auto& source_layout=task ? exported->Layout() :
          refinement->fragments[topology.target_merges()[i].refinement_begin].Layout();
      const auto planned=PlannedStorageLayout(source_layout,resource,assignment.target_storage_ids[i],world_id);
      layout=std::make_shared<const PersistentTensorLayoutV1>(planned);
      if(resource.request.resident.version==1) {
        final_input.emplace(task ? std::move(*exported) :
            std::move(refinement->fragments[topology.target_merges()[i].refinement_begin]));
      } else {
        final_input.emplace(Fragment::Borrow(task ? exported->View() :
            refinement->fragments[topology.target_merges()[i].refinement_begin].View()));
      }
    });
    auto final=resource.request.resident.version==1 ?
        RelayoutPersistentRegroupFragment(std::move(*final_input),*layout,700+i,options,world,ledger) :
        RelayoutPersistentRegroupTensor(final_input->View(),*layout,700+i,options,world,ledger);
    AgreeGroupPhase(world,assignment.merge_stage_id,54,[&] { targets.push_back(std::move(final)); });
  }
  return targets;
}
}  // namespace

ParallelRegroupExecutor::ParallelRegroupExecutor(
    ResourcePlan plan,std::vector<RegroupTransitionAssignment> transitions,MPI_Comm world,
    const resource::ResourceInventory& inventory,const resource::ExclusiveRankQuota& quota,
    std::shared_ptr<GroupBackendBuilder> builder)
    : plan_(std::move(plan)),transitions_(std::move(transitions)),world_(world),
      inventory_(inventory),quota_(quota),builder_(std::move(builder)) {
  ValidateResourcePlan(plan_);
  Require(builder_!=nullptr && world_!=MPI_COMM_NULL,"parallel executor requires a builder and MPI world");
  Require(plan_.world_ranks==quota_.rank_count() && plan_.required_nodes==inventory_.node_count(),
          "frozen resource plan differs from runtime allocation");
  std::set<std::string> node_windows;
  for(std::size_t r=0;r<quota_.rank_count();++r) {
    const auto& allocation=quota_.allocations()[r];
    const auto& node_id=quota_.allocations()[(r/plan_.ranks_per_node)*plan_.ranks_per_node].node_id;
    if(r%plan_.ranks_per_node==0) {
      Require(node_windows.insert(node_id).second,"one physical node appears in two frozen node windows");
      const auto node=std::find_if(inventory_.nodes().begin(),inventory_.nodes().end(),
          [&](const auto& value){return value.node_id==node_id;});
      Require(node!=inventory_.nodes().end() && node->ddr_bytes>=plan_.node_memory_ceiling,
              "runtime node memory is below the frozen ceiling");
    }
    Require(allocation.world_rank==r &&
            allocation.node_id==node_id &&
            allocation.exclusive_cpu_ids.size()>=plan_.threads_per_rank+plan_.request.budget.auxiliary_threads &&
            allocation.ddr_quota_bytes>=plan_.rank_memory_ceiling,
            "runtime rank mapping or quota differs from frozen allocation");
  }
  fingerprint_=UINT64_C(14695981039346656037);
  for(unsigned char c:ResourcePlanToJson(plan_).dump()) Hash(&fingerprint_,c);
  for(const auto& transition:transitions_) {
    ValidateTransition(plan_,transition);
    for(auto x:transition.source_partition) Hash(&fingerprint_,x);
    Hash(&fingerprint_,0);
    for(auto x:transition.target_partition) Hash(&fingerprint_,x);
    Hash(&fingerprint_,transition.split_stage_id); Hash(&fingerprint_,transition.merge_stage_id);
    for(auto x:transition.source_task_ids) Hash(&fingerprint_,x);
    for(auto x:transition.target_task_ids) Hash(&fingerprint_,x);
    for(auto x:transition.target_storage_ids) Hash(&fingerprint_,x);
  }
  Hash(&fingerprint_,inventory_.fingerprint());
  if(!fingerprint_) fingerprint_=1;
}
std::uint64_t ParallelRegroupExecutor::fingerprint() const noexcept { return fingerprint_; }
const char* ParallelRegroupExecutor::backend_identity() const noexcept {
  return "lingsheng-independent-regroup-v1";
}
distributed::PersistentRegroupTaskResults ParallelRegroupExecutor::Execute(
    const distributed::DistributedBlockMps& state,
    const distributed::MaterializedColumnPartition&,const local::RegroupingPlan& topology,
    const distributed::CollectiveReplicatedRegroupOptions& options,
    distributed::CollectiveTransport& world,const std::shared_ptr<local::MemoryLedger>& ledger,
    benchmark::PerformanceProfileRecorder* recorder) {
  const RegroupTransitionAssignment* assignment=nullptr;
  std::string world_id;
  AgreeGroupPhase(world,fingerprint_,1,[&] {
    int size=0,rank=0; MPI_Comm_size(world_,&size); MPI_Comm_rank(world_,&rank);
    Require(static_cast<std::size_t>(size)==plan_.world_ranks &&
            static_cast<std::size_t>(rank)==world.logical_rank() &&
            world.logical_size()==plan_.world_ranks,"executor world mapping mismatch");
    for(const auto& a:transitions_)
      if(a.source_partition==topology.source_partition() && a.target_partition==topology.target_partition()) {
        Require(assignment==nullptr,"ambiguous transition assignment"); assignment=&a;
      }
    Require(assignment!=nullptr,"partition transition is absent from frozen plan");
    Require(ledger!=nullptr,"parallel executor requires memory ledger");
    world_id=BuildPersistentMpsBlockLayout(state,
        state.partition_identity()->ordered_blocks().front().block_id).process_group_id();
  });
  std::vector<std::pair<std::uint64_t,std::uint64_t>> tiles;
  JointRegroupTilePlan joint;
  AgreeGroupPhase(world,fingerprint_,2,[&] {
    joint=PlanJointRegroupTiles(plan_,*assignment,topology,
        SplitTiles(plan_,*assignment,state,topology));
    tiles=joint.split_tiles;
  });
  auto groups=BuildExecutionGroups(plan_,assignment->split_stage_id,world_,inventory_,quota_,
                                  *builder_,world,ledger,recorder,tiles);
  auto refinement=Split(plan_,*assignment,state,topology,options,world,ledger,recorder,groups,world_,world_id);
  groups.clear();
  AgreeGroupPhase(world,fingerprint_,3,[&] { tiles=MergeTiles(plan_,*assignment,topology,refinement,joint.merge_limits); });
  groups=BuildExecutionGroups(plan_,assignment->merge_stage_id,world_,inventory_,quota_,
                              *builder_,world,ledger,recorder,tiles);
  auto targets=Merge(plan_,*assignment,topology,&refinement,options,world,ledger,groups,world_,world_id);
  return {std::move(targets),std::move(refinement.boundaries),std::move(refinement.evidence)};
}
}  // namespace sam::lingsheng
