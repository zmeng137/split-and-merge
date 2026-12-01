#pragma once
#include "sector_parallel_algorithm.h"
#include "sector_group_runtime_policy.h"
#include "sector_session_plan.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "platform/scalapack_zn_factorization.h"
#include "sector_completion_runtime.h"
#include "platform/zn_input_route_budget.h"
namespace sector_parallel {
using sam::platform::detail::SectorGroupRequest;

template<class F>
inline void AgreePlan(MPI_Comm comm,S size,F field,const char* error){
 bool same=false;
 Mpi(sam::platform::detail::AllreduceUint64SequenceAgreement(comm,size,field,&same));
 Check(same,error);
}

// Production-adapter trial: the numerical group solver and redistribution
// are exactly those tested by the standalone benchmark. Diagnostics are
// replicated onto every parent member before returning the native result.
inline AdaptiveZnSvd FactorizeParallelWorld(const ScalapackNativeGemm& world,
 const std::vector<NativeGemmMatrixView>& input,const sam::local::ZnTruncationConfig& cfg,S budget,SectorGroupRequest request,
 const sam::symmetry::ZnTwoColumnLayout* swap_layout=nullptr,
 sam::platform::detail::NativeZnFactorPlacement* placement=nullptr,
 sam::platform::detail::NativeZnSectorExecutionContext* context=nullptr,
 const sam::platform::detail::SectorGridOptions& grid_options={},
 bool force_complete=false,NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,
 sam::platform::detail::ZnCompleteCoreGrid core_grid=sam::platform::detail::ZnCompleteCoreGrid::kInherit,
 const sam::platform::detail::SectorCompletionOptions* completion_options=nullptr){
 const auto comm=world.borrowed_communicator();
 const std::array<std::uint64_t,13> execution{input.size(),request.count,request.legacy,force_complete,
     std::uint64_t(wide_route),swap_layout!=nullptr,placement!=nullptr,context!=nullptr,
     context&&context->implementation,std::uint64_t(core_grid),request.node_ranks,request.completion,completion_options!=nullptr};
 AgreePlan(comm,execution.size(),[&](S i){return execution[i];},"sector execution arguments differ across ranks");
 Mpi(MPI_Barrier(comm));const double begin=MPI_Wtime();
 const auto orientation=ReadZnSvdOrientation(comm);
 const auto effort=force_complete?sam::local::ZnPartialEffortPolicy{}:ReadZnPartialEffortPolicy(comm,cfg.dmax,core_grid,wide_route);
 std::shared_ptr<Groups> prepared,owned;
 S input_route_budget=0;
 OwnerPhase(comm,[&]{
  input_route_budget=sam::platform::detail::ZnInputRouteWorkspaceLimit(
      std::getenv("SAM_ZN_INPUT_ROUTE_WORKSPACE_BYTES"),budget);
  sam::platform::detail::ValidateZnCompleteOptions(core_grid,wide_route);
  Check(request.completion==(completion_options!=nullptr),"completion planning context missing or unexpected");
  auto plan_options=grid_options;
  plan_options.resource.input={world.grid(),0,0}; // tile comes from each actual sector view
  plan_options.resource.output=plan_options.resource.input;
  plan_options.resource.direct_split=placement!=nullptr;
  // Same rectangle is not the same distribution when ranks are permuted or
  // the swap route changes tensor coordinates. Never claim a free transfer.
  for(S r=0;r<world.rank_order().size();++r)if(world.rank_order()[r]!=r)
    plan_options.resource.input.known=plan_options.resource.output.known=false;
  if(swap_layout)plan_options.resource.input.known=false;
  for(const auto& v:input)if(v.shape[0]&&v.shape[1]){
   const S maximum_elements=std::max<S>(1,sam::local::CheckedMultiply({
       sam::platform::detail::SectorGridMaximumExtent(v.shape[0],v.tile,world.grid()[0]),
       sam::platform::detail::SectorGridMaximumExtent(v.shape[1],v.tile,world.grid()[1])}));
   if(request.completion)Check(v.storage_elements<=maximum_elements,
       "completion input backing exceeds the shared parent geometry envelope");
   plan_options.parent_input_bytes=sam::local::CheckedAdd({plan_options.parent_input_bytes,
       sam::local::CheckedMultiply({maximum_elements,sizeof(ScalapackComplex128)})});
  }
  const S active=std::count_if(input.begin(),input.end(),[](const auto& v){return v.shape[0]&&v.shape[1];});
  auto temporary=world.ledger()->ReserveWorkspace(request.completion?
      sam::local::CheckedAdd({sam::local::CheckedMultiply({world.logical_size(),S{512}}),sam::local::CheckedMultiply({input.size(),S{16384}})}):
      sam::local::CheckedMultiply({sam::local::CheckedAdd({input.size(),S{2}*static_cast<S>(std::sqrt(static_cast<long double>(world.logical_size())))+2}),S{512}}));
  std::vector<sam::platform::detail::SectorGridWork> work;work.reserve(input.size());
  for(const auto& v:input){
   const S full=std::min(v.shape[0],v.shape[1]);
   const auto descriptor=sam::local::ZnPlanInitialSvdWork(v.shape[0],v.shape[1],cfg.dmax,std::max<S>(1,active),cfg.trunc_tol,effort,force_complete);
   const auto initial=descriptor.prefix;
   const S cap=initial.cap,extra=initial.extra,width=sam::local::CheckedAdd({cap,extra});
   const bool partial=descriptor.partial;
   const S keep=partial?cap:std::min(cfg.dmax,full),range=partial?width:full,powers=partial?descriptor.powers:0;
   work.push_back({v.shape[0],v.shape[1],v.tile,keep,range,powers,partial});
  }
  prepared=std::make_shared<Groups>(world,work,request);
  const S key_size=sam::local::CheckedAdd({S{26},sam::local::CheckedMultiply({input.size(),S{7}})});
  prepared->planning_metadata_lease.emplace(world.ledger()->ReserveResident(sam::local::CheckedMultiply({key_size,sizeof(S)})));
  auto& key=prepared->planning_key;key.reserve(key_size);
  key={S{3},S(grid_options.mode),grid_options.forced_rows,grid_options.maximum_local_bytes,
       cfg.dmax,S(effort.early_exit),S(effort.compact_width),S(effort.boundary_refine),plan_options.parent_input_bytes,S(force_complete),grid_options.forced_columns,
       S(request.completion),completion_options?completion_options->maximum_node_bytes:0,S(completion_options&&completion_options->row_cache),S(orientation),budget,input_route_budget,
       S(grid_options.resource.profile),grid_options.resource_threads,grid_options.resource_ranks_per_node,
       grid_options.resource_core_mode,grid_options.resource_core_grid[0],grid_options.resource_core_grid[1],
       S(placement!=nullptr),S(swap_layout!=nullptr),S(effort.retry_prefix)};
  for(const auto& v:work)for(S x:{v.rows,v.columns,v.tile,v.keep,v.width,v.powers,S(v.partial)})key.push_back(x);
  if(request.completion){
   auto options=*completion_options;options.grid=plan_options;options.orientation=orientation;
   options.workspace_limit_bytes=budget;options.safety_reserve_bytes=world.safety_reserve_bytes();
   auto planned=sam::platform::detail::PlanSectorCompletion(work,world.logical_size(),request,options);
   std::vector<std::array<S,2>> grids;grids.reserve(prepared->count);
   for(S g=0;g<prepared->count;++g){
    const auto& p=planned.grids[g];grids.push_back(p.grid);
    if(!world.logical_rank()&&grid_options.resource.profile!=sam::resource::Profile::kDisabled&&std::getenv("SAM_ZN_GROUP_TRACE"))
     std::fprintf(stderr,"[sam.zn_resource_plan] group=%zu grid=%zux%zu ranks=%zu threads=%zu solve_estimate=%.9Lg certificate_estimate=%.9Lg route_estimate=%.9Lg total_estimate=%.9Lg calibrated=%d current_execution_evidence=%d memory_status=ESTIMATE_ONLY\n",
         g,p.grid[0],p.grid[1],planned.groups.sizes[g],grid_options.resource_threads,p.selected.solve_seconds,
         p.selected.certificate_seconds,p.selected.redistribution_seconds,p.selected.estimated_seconds,int(p.selected.calibrated),int(p.selected.current_execution_evidence));
    if(!world.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE"))std::fprintf(stderr,
        "[sam.zn_completion_plan] group=%zu ranks=%zu grid=%zux%zu critical_work_proxy=%.12Lg arithmetic_proxy=%.12Lg traffic_bytes_proxy=%.12Lg initial_matrix_local_bytes_max=%zu row_cache=%d baseline=%d\n",
        g,planned.groups.sizes[g],p.grid[0],p.grid[1],planned.costs[g],p.selected.arithmetic_proxy,p.selected.traffic_bytes_proxy,
        p.selected.maximum_local_bytes,int(options.row_cache),int(planned.used_baseline));
   }
   if(!world.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE"))
    for(S n=0;n<planned.node_initial_bytes.size();++n)std::fprintf(stderr,
        "[sam.zn_completion_node] node_run=%zu initial_matrix_bytes=%zu numerical_allowance_bytes=%zu memory_status=ESTIMATE_ONLY\n",
        n,planned.node_initial_bytes[n],options.maximum_node_bytes);
   prepared->row_cache_workspace_limits=std::move(planned.row_cache_workspace_limits);
   prepared->ReplacePlan(std::move(planned.groups),std::move(grids));
  }else for(S g=0;g<prepared->count;++g){
   std::vector<sam::platform::detail::SectorGridWork> assigned;assigned.reserve(input.size());
   for(S q=0;q<input.size();++q)if(prepared->Group(q)==g)assigned.push_back(work[q]);
   auto options=plan_options;options.ranks=prepared->sizes[g];
   options.resource.first_rank=prepared->starts[g];
   sam::platform::detail::SectorGridPlan plan;
   if(orientation==sam::platform::detail::ZnSvdOrientation::kNative)
     plan=sam::platform::detail::PlanSectorGrid(assigned,options);
   else{
     sam::platform::detail::SectorCompletionOptions oriented;
     oriented.grid=options;oriented.orientation=orientation;oriented.workspace_limit_bytes=budget;
     oriented.rank_total_bytes.assign(options.ranks,options.maximum_local_bytes);
     auto choice=sam::platform::detail::completion_detail::ChooseGrid(assigned,0,options.ranks,
         sam::platform::detail::completion_detail::RankQuantum(options,options.ranks),oriented,
         sam::platform::detail::completion_detail::CommonScale(assigned),false);
     Check(choice.deficit==0,"no orientation-aware sector grid fits initial resident budget");
     plan=std::move(choice.plan);
   }
   prepared->grids[g]=plan.grid;
   if(!world.logical_rank()&&grid_options.resource.profile!=sam::resource::Profile::kDisabled&&std::getenv("SAM_ZN_GROUP_TRACE"))
    std::fprintf(stderr,"[sam.zn_resource_plan] group=%zu grid=%zux%zu ranks=%zu threads=%zu solve_estimate=%.9Lg certificate_estimate=%.9Lg route_estimate=%.9Lg total_estimate=%.9Lg calibrated=%d current_execution_evidence=%d memory_status=ESTIMATE_ONLY\n",
        g,plan.grid[0],plan.grid[1],options.ranks,options.resource_threads,plan.selected.solve_seconds,
        plan.selected.certificate_seconds,plan.selected.redistribution_seconds,plan.selected.estimated_seconds,int(plan.selected.calibrated),int(plan.selected.current_execution_evidence));
   if(!world.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
    for(const auto& candidate:plan.candidates)std::fprintf(stderr,
        "[sam.zn_sector_grid_candidate] group=%zu grid=%zux%zu selected=%d admitted=%d empty_width_columns=%zu arithmetic_proxy=%.9Lg traffic_bytes_proxy=%.9Lg initial_matrix_local_bytes_max=%zu parent_input_bytes_max=%zu occupancy_imbalance=%.9Lg normalized_proxy_score=%.9Lg\n",
        g,candidate.grid[0],candidate.grid[1],int(candidate.grid==plan.grid),int(candidate.admitted),candidate.empty_subspace_columns,
        candidate.arithmetic_proxy,candidate.traffic_bytes_proxy,candidate.maximum_local_bytes,plan_options.parent_input_bytes,candidate.maximum_occupancy_imbalance,candidate.score);
   }
  }
 });
 const S count=prepared->count;
 AgreePlan(comm,1,[&](S){return count;},"sector group counts differ across ranks");
 AgreePlan(comm,prepared->planning_key.size(),[&](S i){return prepared->planning_key[i];},"sector planning inputs differ across ranks");
 AgreePlan(comm,input.size(),[&](S q){return prepared->Group(q);},"sector assignments differ across ranks");
 AgreePlan(comm,count,[&](S g){return prepared->row_cache_workspace_limits[g];},"sector cache budgets differ across ranks");
 AgreePlan(comm,count*3,[&](S i){const S g=i/3;return i%3==0?prepared->sizes[g]:prepared->grids[g][i%3-1];},
           "sector group ranks or grids differ across ranks");
 auto cached=context&&context->implementation?std::static_pointer_cast<Groups>(context->implementation):nullptr;
 const bool reuse=context&&context->parent==&world&&context->parent_grid_identity==world.grid_identity()&&
      context->groups==count&&cached&&sam::platform::detail::SameSectorSessionTopology(*cached,*prepared);
 AgreePlan(comm,1,[&](S){return reuse;},"sector group cache reuse differs across ranks");
 const double planned_at=MPI_Wtime();
 if(reuse){cached->AdoptPlan(*prepared);owned=std::move(cached);++context->session_hits;prepared.reset();}
 else{
  // Evict before construction; at most one initialized communicator/grid entry.
  if(context){context->implementation.reset();context->parent=nullptr;context->parent_grid_identity=nullptr;context->groups=0;}
  cached.reset(); // Release the old subgroup before initializing a replacement.
  owned=std::move(prepared);
  OwnerPhase(comm,[&]{owned->Initialize();});
  if(context){context->parent=&world;context->parent_grid_identity=world.grid_identity();context->groups=count;context->implementation=owned;++context->session_builds;}
 }
 auto& group=*owned;
 const double initialized_at=MPI_Wtime();
 if(!group.local->logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
  const auto actual=group.local->grid();
  std::fprintf(stderr,"[sam.zn_sector_grid_active] group=%zu grid=%zux%zu ranks=%zu reused=%d\n",
      group.id,actual[0],actual[1],group.local->logical_size(),int(reuse));std::fflush(stderr);
 }
 // Numerical inputs are also released on an exception; the session may live.
 struct ReleaseInputs {Groups& group;~ReleaseInputs(){group.ClearInputs();}} release{group};
 group.ClearInputs();
 if(swap_layout)group.LoadSwapped(input,*swap_layout,input_route_budget);else group.Load(input);
 const double loaded_at=MPI_Wtime();
 auto result=FactorizeGroupedZn(world,input,cfg,budget,group,force_complete,&effort,wide_route,core_grid,orientation);
 const double solved_at=MPI_Wtime();
 if(placement)OwnerPhase(comm,[&]{
  placement->metadata_lease=std::make_shared<sam::local::MemoryReservation>(world.ledger()->ReserveWorkspace(
      sam::local::CheckedMultiply({input.size(),sizeof(const ScalapackNativeGemm*)})));
  placement->lifetime=owned;placement->sources.resize(input.size());
  for(S q=0;q<input.size();++q)placement->sources[q]=
      group.Owns(q)&&result.truncation.retained_by_charge[q]?group.local:nullptr;
 });
 for(S q=0;q<input.size();++q){
  auto& r=result.sectors[q];const int root=group.Root(q);
  std::uint64_t metadata[7]{r.subspace_size,r.power_steps,r.materialized_prefix_size,
      std::uint64_t(r.used_adjoint),std::uint64_t(r.reused_adjoint),r.adjoint_workspace_bytes,r.reused_power_steps};
  Mpi(MPI_Bcast(metadata,7,MPI_UINT64_T,root,comm));
  r.subspace_size=metadata[0];r.power_steps=metadata[1];r.materialized_prefix_size=metadata[2];
  r.used_adjoint=metadata[3];r.reused_adjoint=metadata[4];r.adjoint_workspace_bytes=metadata[5];r.reused_power_steps=metadata[6];
  // These independent scalar diagnostics have the same root and lifetime.
  // Pack explicitly; PartialSvd members are not a contiguous wire format.
  std::array<double,7> diagnostics{r.projection_bound_failure_probability,r.seconds,r.validation_seconds,
      r.input_adjoint_seconds,r.output_adjoint_seconds,r.original_residual_max,r.oriented_residual_max};
  Mpi(MPI_Bcast(diagnostics.data(),int(diagnostics.size()),MPI_DOUBLE,root,comm));
  r.projection_bound_failure_probability=diagnostics[0];
  r.seconds=diagnostics[1];r.validation_seconds=diagnostics[2];
  r.input_adjoint_seconds=diagnostics[3];
  r.output_adjoint_seconds=diagnostics[4];
  r.original_residual_max=diagnostics[5];
  r.oriented_residual_max=diagnostics[6];
  OwnerPhase(comm,[&]{
   if(!r.factors.spectrum_lease&&!r.factors.singular_values.empty())
    r.factors.spectrum_lease=std::make_shared<sam::local::MemoryReservation>(world.ledger()->ReserveResident(
        sam::local::CheckedMultiply({r.factors.singular_values.capacity(),sizeof(double)})));
  });
  const S kept=result.truncation.retained_by_charge[q];if(!kept)continue;
  // The immediate split consumer reads the child descriptors directly. In
  // this branch no parent-grid U/Vh allocation or redistribution occurs.
  if(placement)continue;
  auto left=AllocateCollective(world,{input[q].shape[0],kept},input[q].tile);
  auto right=AllocateCollective(world,{kept,input[q].shape[1]},input[q].tile);
  Redistribute(world,group.Owns(q)?group.local:nullptr,group.Owns(q)?&r.factors.u:nullptr,left.shape,left.tile,world.grid(),0,&left,true);
  Redistribute(world,group.Owns(q)?group.local:nullptr,group.Owns(q)?&r.factors.vh:nullptr,right.shape,right.tile,world.grid(),0,&right,true);
  r.factors.u=std::move(left);r.factors.vh=std::move(right);
 }
 group.ClearInputs();const double elapsed=MPI_Wtime()-begin;
 Mpi(MPI_Allreduce(&elapsed,&result.seconds,1,MPI_DOUBLE,MPI_MAX,comm));
 if(sam::platform::detail::ZnCommunicationProfileEnabled()){
  const auto& t=group.input_statistics;
  std::fprintf(stderr,"[sam.zn_group_input_exchange] scope=rank_local rank=%zu fused_swap=%d exchange_available=%d count_exchange_seconds=%.12g payload_exchange_seconds=%.12g count_calls=%llu payload_calls=%llu frames=%llu wire_sent_bytes=%llu wire_received_bytes=%llu batch=%d route_frame=%zu route_receive_capacity=%zu route_workspace_bytes=%zu route_admitted_bytes=%zu route_planning_seconds=%.12g mapping_seconds=%.12g send_pack_seconds=%.12g receive_apply_seconds=%.12g agreement_seconds=%.12g agreement_calls=%llu\n",
      world.logical_rank(),int(swap_layout!=nullptr),int(t.owner_exchange_detail_available),
      t.redistribution_counts_exchange_seconds,t.redistribution_payload_exchange_seconds,
      (unsigned long long)t.redistribution_counts_exchange_calls,(unsigned long long)t.redistribution_payload_exchange_calls,
      (unsigned long long)t.redistribution_frames,(unsigned long long)t.redistribution_wire_sent_bytes,
      (unsigned long long)t.redistribution_wire_received_bytes,int(group.input_route_plan.optimized),
      group.input_route_plan.optimized?group.input_route_plan.frame:group.input_route_legacy_frame,
      group.input_route_plan.receive_capacity,group.input_route_plan.workspace_bytes,group.input_route_budget,
      group.input_route_planning_seconds,t.redistribution_mapping_seconds,t.redistribution_send_pack_seconds,
      t.redistribution_receive_apply_seconds,t.redistribution_agreement_seconds,
      (unsigned long long)t.redistribution_agreement_calls);
  std::fprintf(stderr,"[sam.zn_group_handoff] scope=rank_local rank=%zu group=%zu reused=%d direct_consumer=%d planning_seconds=%.12g session_seconds=%.12g input_seconds=%.12g solve_seconds=%.12g return_seconds=%.12g total_seconds=%.12g\n",
      world.logical_rank(),group.id,int(reuse),int(placement!=nullptr),planned_at-begin,
      initialized_at-planned_at,loaded_at-initialized_at,solved_at-loaded_at,
      begin+elapsed-solved_at,elapsed);std::fflush(stderr);
 }
 if(!world.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
  long double planned_total=0,planned_max=0,observed_total=0,observed_max=0;
  double seconds_total=0,seconds_max=0;
  for(S g=0;g<count;++g){long double planned=group.loads[g],observed=0;double seconds=0;
   for(S q=0;q<input.size();++q)if(group.Group(q)==g){const auto& r=result.sectors[q];
    const S full=std::min(input[q].shape[0],input[q].shape[1]);
    const long double matrix=static_cast<long double>(input[q].shape[0])*input[q].shape[1];
    const S width=r.subspace_size?r.subspace_size:full;
    observed+=matrix*width*(2*static_cast<long double>(r.power_steps)+1);
    seconds+=r.seconds;
   }
   planned/=group.sizes[g];observed/=group.sizes[g];
   planned_total+=planned;planned_max=std::max(planned_max,planned);
   observed_total+=observed;observed_max=std::max(observed_max,observed);
   seconds_total+=seconds;seconds_max=std::max(seconds_max,seconds);
   std::fprintf(stderr,"[sam.zn_group_load] group=%zu ranks=%zu assignment=%s planned_work_per_rank=%.9Lg final_attempt_effort_work_per_rank=%.9Lg solver_final_attempt_seconds_sum=%.12g\n",g,group.sizes[g],request.completion?"completion_plan":group.cyclic_assignment?"charge_mod_groups":"shape",planned,observed,seconds);
  }
  for(S q=0;q<input.size();++q)std::fprintf(stderr,
      "[sam.zn_sector_assignment] sector=%zu group=%zu rows=%zu columns=%zu\n",
      q,group.Group(q),input[q].shape[0],input[q].shape[1]);
  std::fprintf(stderr,"[sam.zn_group_load_balance] planned_work_max_to_mean=%.9Lg final_attempt_effort_max_to_mean=%.9Lg solver_final_attempt_seconds_max_to_mean=%.9g cache_reused=%d\n",
      planned_total?planned_max*count/planned_total:0,observed_total?observed_max*count/observed_total:0,
      seconds_total?seconds_max*count/seconds_total:0,int(reuse));
  std::fprintf(stderr,"[sam.zn_grouped] groups=%zu ranks=%zu seconds=%.12g fallback=%s\n",count,world.logical_size(),result.seconds,result.fallback_reason.c_str());std::fflush(stderr);
 }
 return result;
}
// Standalone historical benchmark entry.
inline AdaptiveZnSvd FactorizeParallelWorld(const ScalapackNativeGemm& world,
 const std::vector<NativeGemmMatrixView>& input,const sam::local::ZnTruncationConfig& cfg,S budget,S count){
 return FactorizeParallelWorld(world,input,cfg,budget,
     {count,sam::platform::detail::LegacySectorGroups(input.size(),world.logical_size(),count)});
}

inline S ReadUnsigned(const std::string& value){
 Check(!value.empty()&&std::all_of(value.begin(),value.end(),[](char c){return c>='0'&&c<='9';}),
       "sector setting must contain digits only");
 const auto parsed=std::stoull(value);
 Check(parsed<=std::numeric_limits<S>::max(),"sector setting overflows size");
 return static_cast<S>(parsed);
}

inline AdaptiveZnSvd Dispatch(const ScalapackNativeGemm& world,
 const std::vector<NativeGemmMatrixView>& input,const sam::local::ZnTruncationConfig& cfg,S budget,
 SectorGroupRequest request,bool allow_partial,NativeWideSvdRoute wide_route,
 const sam::symmetry::ZnTwoColumnLayout* swap_layout,
 sam::platform::detail::NativeZnFactorPlacement* placement,
 sam::platform::detail::NativeZnSectorExecutionContext* context){
 const auto comm=world.borrowed_communicator();
 sam::platform::detail::SectorGridOptions grid_options;
 sam::platform::detail::SectorCompletionPolicy completion_policy;
 sam::platform::detail::SectorCompletionOptions completion_options;
 auto core_grid=sam::platform::detail::ZnCompleteCoreGrid::kInherit;
 OwnerPhase(comm,[&]{
  core_grid=sam::platform::detail::ParseZnCompleteCoreGrid(std::getenv("SAM_ZN_COMPLETE_CORE_GRID"));
  if(const char* text=std::getenv("SAM_ZN_SECTOR_GRID")){
   const std::string value=text;
   if(value=="legacy")grid_options.mode=sam::platform::detail::SectorGridMode::kLegacy;
   else if(value=="auto")grid_options.mode=sam::platform::detail::SectorGridMode::kAuto;
   else if(value.rfind("cols:",0)==0){
    grid_options.mode=sam::platform::detail::SectorGridMode::kForcedColumns;
    grid_options.forced_columns=ReadUnsigned(value.substr(5));Check(grid_options.forced_columns>0,"sector grid forced columns must be positive");}
   else{Check(value.rfind("rows:",0)==0,"sector grid must be legacy, auto, rows:<divisor> or cols:<divisor>");
    grid_options.mode=sam::platform::detail::SectorGridMode::kForcedRows;grid_options.forced_rows=ReadUnsigned(value.substr(5));Check(grid_options.forced_rows>0,"sector grid forced rows must be positive");}
  }
  if(const char* text=std::getenv("SAM_ZN_SECTOR_GRID_MAX_BYTES"))grid_options.maximum_local_bytes=ReadUnsigned(text);
  if(const char* text=std::getenv("SAM_ZN_RESOURCE_MODEL")){
   const std::string value=text;
   Check(value=="analytic"||value=="lingsheng-202611","unknown ZN resource model");
   grid_options.resource.profile=value=="analytic"?sam::resource::Profile::kAnalytic:sam::resource::Profile::kLingSheng202611;
   const char* threads=std::getenv("SAM_ZN_RESOURCE_THREADS");
   const char* rpn=std::getenv("SAM_ZN_RESOURCE_RANKS_PER_NODE");
   Check(threads&&rpn,"resource model requires launch threads and ranks per node");
   grid_options.resource_threads=ReadUnsigned(threads);grid_options.resource_ranks_per_node=ReadUnsigned(rpn);
   Check(grid_options.resource_threads>0&&grid_options.resource_threads<=INT_MAX&&grid_options.resource_ranks_per_node>0&&
       grid_options.resource_ranks_per_node<=INT_MAX,"resource launch tuple must be positive LP64 integers");
   // Cost metadata cannot silently disagree with the launch environment. The
   // existing thread/affinity preflight remains the actual runtime authority.
   for(const char* name:{"OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"})
    if(const char* setting=std::getenv(name))Check(ReadUnsigned(setting)==grid_options.resource_threads,"resource threads disagree with BLAS/OpenMP launch");
   const int mode=LocalZnProjectedCoreMode();Check(mode>=0,"invalid projected core mode");
   grid_options.resource_core_mode=mode==2?1:mode==1?2:0;
   const auto core=LocalZnProjectedCoreRequest();
   (void)AgreedZnProjectedCoreSettings(mode,mode,false,core,core,
       int(grid_options.resource_threads),int(grid_options.resource_threads));
   grid_options.resource_core_grid={S(core[1]),S(core[2])};
  }
  if(request.completion)completion_policy=sam::platform::detail::ParseSectorCompletionPolicy("completion",
      std::getenv("SAM_ZN_SECTOR_NODE_MAX_BYTES"),std::getenv("SAM_ZN_SVD_ROW_CACHE"),
      std::getenv("SAM_ZN_SVD_ADJOINT_CACHE"));
 });
 const std::array<std::uint64_t,16> settings{std::uint64_t(grid_options.mode),grid_options.forced_rows,grid_options.maximum_local_bytes,std::uint64_t(core_grid),grid_options.forced_columns,
     request.completion,completion_policy.maximum_node_bytes,completion_policy.row_cache,completion_policy.adjoint_cache,
     request.completion&&CompletionTopologyReusable(world,context),std::uint64_t(grid_options.resource.profile),
     grid_options.resource_threads,grid_options.resource_ranks_per_node,grid_options.resource_core_mode,
     grid_options.resource_core_grid[0],grid_options.resource_core_grid[1]};
 AgreePlan(comm,settings.size(),[&](S i){return settings[i];},"sector grid settings differ across ranks");
 std::optional<sam::local::MemoryReservation> completion_metadata;
 if(request.completion){
  const auto topology=PrepareCompletionTopology(world,context);
  OwnerPhase(comm,[&]{
   completion_metadata.emplace(world.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({world.logical_size(),S{10},sizeof(S)})));
   completion_options.grid=grid_options;completion_options.node_by_rank=topology->node_by_rank;
   completion_options.rank_total_bytes=topology->rank_total_bytes;
   completion_options.maximum_node_bytes=completion_policy.maximum_node_bytes;
   completion_options.row_cache=completion_policy.row_cache;
   (void)sam::platform::detail::ValidateSectorCompletionTopology(world.logical_size(),completion_options);
  });
 }
 const S active=std::count_if(input.begin(),input.end(),[](const auto& a){return a.shape[0]&&a.shape[1];});
 const S count=sam::platform::detail::ResolveSectorGroupCount(input.size(),active,world.logical_size(),request);
 if(count==1){
  Check(!swap_layout&&allow_partial,"configured factorization requires multiple groups or adaptive SVD");
  if(request.completion)OwnerPhase(comm,[&]{
   // Nothing can be load-balanced. Preserve this established parent-grid
   // route after validating the actual node ceilings; don't estimate a grid
   // that this shortcut will never instantiate.
   Check((grid_options.mode!=sam::platform::detail::SectorGridMode::kForcedRows||grid_options.forced_rows==world.grid()[0])&&
         (grid_options.mode!=sam::platform::detail::SectorGridMode::kForcedColumns||grid_options.forced_columns==world.grid()[1]),
         "single-group completion no-op must use the actual parent grid");
   if(!world.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
    std::fprintf(stderr,"[sam.zn_completion_noop] reason=single_group actual_grid=%zux%zu initial_matrix_estimate=NOT_APPLICABLE\n",world.grid()[0],world.grid()[1]);std::fflush(stderr);
   }
  });
  return FactorizeAdaptiveZn(world,input,cfg,budget,wide_route,core_grid);
 }
 return FactorizeParallelWorld(world,input,cfg,budget,request,swap_layout,placement,context,grid_options,!allow_partial,wide_route,core_grid,
     request.completion?&completion_options:nullptr);
}
} // namespace sector_parallel
