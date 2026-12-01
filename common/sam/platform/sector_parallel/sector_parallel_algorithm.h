#pragma once
#include "platform/zn_candidate_certificate.h"
#include "platform/zn_checked_reconstruction.h"
#include "platform/zn_boundary_certification.h"
#include "sector_parallel_support.h"
namespace sector_parallel {
inline AdaptiveZnSvd FactorizeGroupedZn(const ScalapackNativeGemm& s,
    const std::vector<NativeGemmMatrixView>& inputs,
    const sam::local::ZnTruncationConfig& config,Size workspace_limit,Groups& grouping,bool force_complete,
    const sam::local::ZnPartialEffortPolicy* prepared_effort=nullptr,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,
    sam::platform::detail::ZnCompleteCoreGrid core_grid=sam::platform::detail::ZnCompleteCoreGrid::kInherit,
    std::optional<sam::platform::detail::ZnSvdOrientation> prepared_orientation=std::nullopt) {
  if(config.reflection_partners||!std::isfinite(config.trunc_tol)||config.trunc_tol<0||
      config.trunc_tol>=1||!config.dmax||inputs.empty())
    throw std::invalid_argument("adaptive Zn candidate requires valid global chi/tolerance without pairing");
  const Size n=inputs.size();const auto comm=s.borrowed_communicator();
  const auto orientation=prepared_orientation?*prepared_orientation:ReadZnSvdOrientation(comm);
  const bool reuse_ranges=!force_complete&&ReusePartialRangeEnabled(comm);
  const auto effort=prepared_effort?*prepared_effort:
      ReadZnPartialEffortPolicy(comm,config.dmax,core_grid,wide_route,!force_complete);
  const auto checked=force_complete?ZnCheckedPolicy{}:ReadZnCheckedPolicy(comm);
  const bool checked_no_fallback=checked.no_fallback;
  if(effort.bounded_retry&&checked_no_fallback)
    throw std::invalid_argument("bounded Zn retry requires complete fallback");
  const bool boundary_certificate=!force_complete&&ReadZnBoundaryCertificateEnabled(comm,checked.retry_prefix);
  ValidateZnPrefixRetry(checked.retry_prefix,effort.bounded_retry);
  if(checked.lightweight&&(!checked.retry_prefix||!effort.bounded_retry||checked.no_fallback))
    throw std::invalid_argument("lightweight validation requires ordered bounded retries");
  const double cutoff_limit=checked.cutoff_limit;
  const Size active=std::count_if(inputs.begin(),inputs.end(),[](const auto& a){return std::min(a.shape[0],a.shape[1])!=0;});
  std::vector<PartialSvdRangeCache> range_cache;
  AdaptiveZnSvd out;std::vector<Size> cap,oversampling,powers,legacy_cap,full_attempts;
  std::vector<std::vector<double>> prefix;std::vector<long double> weights;
  std::vector<double> cumulative_attempt_seconds;
  const bool completion_profile=sam::platform::detail::ZnCommunicationProfileEnabled()||std::getenv("SAM_ZN_GROUP_TRACE");
  Size batch_number=0;
  double cumulative_batch_seconds=0,cumulative_coordination_seconds=0;
  Size rank_sum=0,boundary_rounds=0,certificate_trials=0;
  sam::local::ZnBoundedRetryState bounded;
  Size row_cache_workspace_limit=std::numeric_limits<Size>::max();
  OwnerPhase(comm,[&]{
    for(const auto& a:inputs)rank_sum=sam::local::CheckedAdd({rank_sum,std::min(a.shape[0],a.shape[1])});
    const Size bytes=sam::local::CheckedAdd({sam::local::CheckedMultiply({n,Size{16384}+sizeof(NativeSvdStatistics)+sizeof(double)}),sam::local::CheckedMultiply({rank_sum,Size{2},sizeof(double)})});
    out.metadata_lease=std::make_shared<sam::local::MemoryReservation>(s.ledger()->ReserveResident(bytes));
    range_cache.resize(n);cap.resize(n);oversampling.resize(n);powers.assign(n,effort.early_exit?2:8);legacy_cap.resize(n);full_attempts.assign(n,0);prefix.resize(n);weights.resize(n);
    cumulative_attempt_seconds.assign(n,0);
    out.sectors.resize(n);out.complete_statistics.resize(n);out.full_ranks.resize(n);out.attempts.resize(n);out.complete.resize(n);out.missing_upper.resize(n);
  });
  Mpi(MPI_Barrier(comm));const double start=MPI_Wtime();
  const auto path=[&](Size q,bool force_full){
    const auto& shape=inputs[q].shape;
    const bool admitted=!force_full&&sam::local::ZnPrefixEffortAdmitted(out.full_ranks[q],legacy_cap[q],cap[q],
        oversampling[q],config.trunc_tol,checked.retry_prefix&&bounded.rounds!=0);
    const bool thin_direct=admitted&&!checked.retry_prefix&&effort.thin_direct&&
        sam::local::ZnPreferThinComplete(shape[0],shape[1],config.dmax,active,config.trunc_tol);
    return std::make_pair(admitted&&!thin_direct,thin_direct);
  };
  const auto solve=[&](Size q,bool force_full){
    const auto& s=*grouping.local;const auto comm=s.borrowed_communicator();const auto& a=grouping.input[q];const Size rank=out.full_ranks[q];
    if(!rank)return;
    const double attempt_begin=completion_profile?MPI_Wtime():0;
    ++out.attempts[q];out.sectors[q]={};
    const auto [partial,thin_direct]=path(q,force_full);
    if(checked_no_fallback&&!partial&&out.attempts[q]>1)
      throw std::runtime_error("checked no-fallback: error checks unresolved; refusing complete SVD retry");
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_svd_path] q=%zu m=%zu n=%zu attempt=%zu thin_direct=%d charge_budget_prefix=%zu path=%s\n",q,a.shape[0],a.shape[1],out.attempts[q],int(thin_direct),config.dmax/active+(config.dmax%active!=0),partial?"randomized":out.attempts[q]>1?"complete_retry":thin_direct?"direct_complete":"initial_complete");
      std::fprintf(stderr,"[sam.zn_partial_begin] q=%zu m=%zu n=%zu attempt=%zu cap=%zu oversampling=%zu powers=%zu partial=%d\n",q,a.shape[0],a.shape[1],out.attempts[q],cap[q],oversampling[q],powers[q],int(partial));std::fflush(stderr);
    }
    auto& result=out.sectors[q];
    auto& complete_statistics=out.complete_statistics[q];
    const bool profile=sam::platform::detail::ZnCommunicationProfileEnabled();
    if(partial){
      const double delta=effort.bounded_retry?sam::local::ZnBoundedRetryProbeFailure(active,out.attempts[q]):1e-12;
      if(effort.bounded_retry)TraceZnBoundedProbe(s,"projection",q,out.attempts[q],delta);
      result=RandomizedSvd(s,a,cap[q],oversampling[q],powers[q],workspace_limit,
          Mix(20261107+q*4096+out.attempts[q]),false,true,true,&range_cache[q],
          nullptr,delta,std::min(row_cache_workspace_limit,grouping.row_cache_workspace_limits[grouping.id]),orientation,reuse_ranges,checked.projected_core);
      if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_partial_reuse] q=%zu powers=%zu reused=%zu\n",q,powers[q],result.reused_power_steps);std::fflush(stderr);
      }
      out.complete[q]=false;
      out.missing_upper[q]=std::hypot(result.factors.singular_values.at(cap[q]),result.projection_residual_upper);
      OwnerPhase(comm,[&]{prefix[q].assign(result.factors.singular_values.begin(),result.factors.singular_values.begin()+cap[q]);});
    }else{
      range_cache[q].ClearRange();
      if(!force_complete)result.total_weight=NormSquared(s,a);
      Mpi(MPI_Barrier(comm));const double begin=MPI_Wtime();
      result.used_adjoint=sam::platform::detail::ZnUseAdjoint(a.shape[0],a.shape[1],orientation);
      const double prepare_begin=MPI_Wtime();
      auto solve_input=PrepareZnSvdInput(s,a,workspace_limit,orientation,range_cache[q],
          result.reused_adjoint,result.adjoint_workspace_bytes);
      solve_input=PreserveZnCompleteInput(s,a,solve_input,checked.lightweight);
      const double prepare_elapsed=MPI_Wtime()-prepare_begin;
      MPI_Allreduce(&prepare_elapsed,&result.input_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,comm);
      NativeCoreSvdLayout layout;
      const auto core_layout=sam::platform::detail::PrepareZnCompleteCoreLayout(s,solve_input,core_grid,wide_route,layout);
      result.factors=FactorizeScalapackNativeBalancedSvdConsuming(s,solve_input,std::min(config.dmax,rank),workspace_limit,core_layout,profile?&complete_statistics:nullptr,wide_route);
      if(result.used_adjoint){
        const double restore_begin=MPI_Wtime();
        RestoreZnSvdFactors(s,result.factors,workspace_limit);
        const double restore_elapsed=MPI_Wtime()-restore_begin;
        MPI_Allreduce(&restore_elapsed,&result.output_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,comm);
      }
      range_cache[q]={};
      if(force_complete)for(const double x:result.factors.singular_values)
        result.total_weight+=static_cast<long double>(x)*x;
      const double elapsed=MPI_Wtime()-begin;Mpi(MPI_Allreduce(&elapsed,&result.seconds,1,MPI_DOUBLE,MPI_MAX,comm));
      out.complete[q]=true;out.missing_upper[q]=0;OwnerPhase(comm,[&]{prefix[q]=result.factors.singular_values;});
    }
    if(!s.logical_rank()&&(std::getenv("SAM_ZN_PARTIAL_TRACE")||sam::platform::detail::ZnCommunicationProfileEnabled())){
      std::fprintf(stderr,"[sam.zn_orientation] q=%zu attempt=%zu complete=%d triplet_residual_measured=%d orientation=%s grid=%zux%zu prepared_reused=%d transfer_workspace_bytes=%zu input_adjoint_seconds=%.12g output_adjoint_seconds=%.12g original_residual_max=%.12g oriented_residual_max=%.12g\n",
          q,out.attempts[q],int(out.complete[q]),int(partial),result.used_adjoint?"adjoint":"native",s.grid()[0],s.grid()[1],int(result.reused_adjoint),
          result.adjoint_workspace_bytes,result.input_adjoint_seconds,result.output_adjoint_seconds,result.original_residual_max,result.oriented_residual_max);
      std::fflush(stderr);
    }
    weights[q]=result.total_weight;
    if(completion_profile){
      const double elapsed=MPI_Wtime()-attempt_begin;cumulative_attempt_seconds[q]+=elapsed;
      std::fprintf(stderr,"[sam.zn_attempt_elapsed] scope=rank_local parent_rank=%zu group=%zu group_rank=%zu q=%zu attempt=%zu complete=%d attempt_body_seconds=%.12g cumulative_attempt_body_seconds=%.12g final_kernel_seconds=%.12g final_validation_seconds=%.12g\n",
          grouping.world.logical_rank(),grouping.id,s.logical_rank(),q,out.attempts[q],int(out.complete[q]),
          elapsed,cumulative_attempt_seconds[q],result.seconds,result.validation_seconds);std::fflush(stderr);
    }
    if(profile){
      if(partial){
        const auto& t=result.row_cache_statistics;
        std::fprintf(stderr,"[sam.zn_randomized_cache] scope=rank_local group=%zu rank=%zu q=%zu attempt=%zu attempted=%d active=%d memory_fallback=%d workspace_bytes=%llu forward_calls=%llu adjoint_calls=%llu count_fallbacks=%llu setup_seconds=%.12g a_gather_seconds=%.12g b_gather_seconds=%.12g forward_pack_seconds=%.12g forward_blas_seconds=%.12g adjoint_pack_seconds=%.12g adjoint_blas_seconds=%.12g adjoint_reduce_seconds=%.12g adjoint_send_buffer_bytes=%llu adjoint_recv_buffer_bytes=%llu finite_seconds=%.12g agreement_seconds=%.12g\n",
            grouping.id,s.logical_rank(),q,out.attempts[q],int(t.attempted),int(t.active),int(t.memory_fallback),
            (unsigned long long)t.workspace_bytes,(unsigned long long)t.calls,(unsigned long long)t.adjoint_calls,
            (unsigned long long)t.adjoint_count_fallbacks,t.setup_seconds,t.a_collective_seconds,t.b_collective_seconds,
            t.packing_seconds,t.blas_seconds,t.adjoint_packing_seconds,t.adjoint_blas_seconds,t.adjoint_reduce_seconds,
            (unsigned long long)t.adjoint_reduce_send_bytes,(unsigned long long)t.adjoint_reduce_recv_bytes,
            t.finite_seconds,t.agreement_seconds);
        if(!s.logical_rank())for(const auto& stage:result.stage_seconds)
          std::fprintf(stderr,"[sam.zn_randomized_stage] scope=group_max group=%zu q=%zu attempt=%zu name=%s seconds=%.12g\n",
              grouping.id,q,out.attempts[q],stage.first.c_str(),stage.second);
      }else{
        sam::platform::detail::TraceZnCompleteStage(s,a.tile,core_grid,wide_route,grouping.id,q,out.attempts[q],complete_statistics);
      }
      std::fflush(stderr);
    }
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_partial_end] q=%zu complete=%d seconds=%.9g validation_seconds=%.9g norm2=%.18Lg missing_bound=%.9g\n",q,int(out.complete[q]),result.seconds,result.validation_seconds,result.total_weight,out.missing_upper[q]);std::fflush(stderr);
    }
  };
  const auto batch=[&](const std::vector<int>& request){
    const double batch_begin=completion_profile?MPI_Wtime():0;
    ++batch_number;
    Size local_requested_sectors=0;
    int failed=0;
    if(checked.RequirePartialRetry())
      CheckZnRetryBatch(request,out.attempts,inputs,s.logical_rank(),
                        [&](Size q,bool full){return path(q,full).first;});
    for(Size q=0;q<n;++q)if(request[q]>=0){
      if(powers[q]>=8&&cap[q]>=legacy_cap[q])++full_attempts[q];
      if(completion_profile&&grouping.Owns(q)&&out.full_ranks[q])++local_requested_sectors;
    }
    try{for(Size q=0;q<n;++q)if(request[q]>=0&&grouping.Owns(q))solve(q,request[q]!=0);}
    catch(const std::exception& e){std::fprintf(stderr,"GROUP_SOLVE_FAILURE rank=%zu %s\n",s.logical_rank(),e.what());failed=1;}
    const double compute_end=completion_profile?MPI_Wtime():0;
    int any=0;sam_scaling::Mpi(MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,comm));
    const double agreed_at=completion_profile?MPI_Wtime():0;
    sam_scaling::Check(!any,"one sector group failed");
    for(Size q=0;q<n;++q)if(request[q]>=0)SyncSector(grouping,q,out,prefix,weights);
    if(completion_profile){
      const double ended=MPI_Wtime();cumulative_batch_seconds+=ended-batch_begin;
      cumulative_coordination_seconds+=ended-compute_end;
      std::fprintf(stderr,"[sam.zn_batch_elapsed] scope=rank_local parent_rank=%zu group=%zu batch=%zu local_requested_sectors=%zu grouped_entry_to_compute_end_seconds=%.12g local_compute_seconds=%.12g completion_agreement_seconds=%.12g metadata_sync_seconds=%.12g batch_seconds=%.12g cumulative_batch_seconds=%.12g cumulative_coordination_seconds=%.12g coordination_includes_wait=1\n",
          s.logical_rank(),grouping.id,batch_number,local_requested_sectors,compute_end-start,compute_end-batch_begin,agreed_at-compute_end,
          ended-agreed_at,ended-batch_begin,cumulative_batch_seconds,cumulative_coordination_seconds);std::fflush(stderr);
    }
  };
  for(Size q=0;q<n;++q){
    out.full_ranks[q]=std::min(inputs[q].shape[0],inputs[q].shape[1]);
    const auto descriptor=sam::local::ZnPlanInitialSvdWork(inputs[q].shape[0],inputs[q].shape[1],
        config.dmax,std::max<Size>(1,active),config.trunc_tol,effort,force_complete);
    const auto initial=descriptor.prefix;powers[q]=descriptor.powers;
    legacy_cap[q]=initial.baseline;cap[q]=initial.cap;oversampling[q]=initial.extra;out.complete[q]=out.full_ranks[q]==0;
  }
  std::vector<int> request;
  OwnerPhase(comm,[&]{request.assign(n,force_complete?1:0);});
  batch(request);
  const auto try_bounded_retry=[&](bool unresolved_prefix_tail=false){
    if(std::all_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))return false;
    if(!PrepareZnBoundedRetry(s,*grouping.local,grouping.input,out.full_ranks,out.complete,cap,
        oversampling,powers,out.sectors,range_cache,bounded,workspace_limit,boundary_certificate||checked.lightweight,
        row_cache_workspace_limit,[&](Size q){return grouping.Owns(q);},
        checked.retry_prefix,unresolved_prefix_tail,checked.projected_core,checked.lightweight))return false;
    for(Size q=0;q<n;++q)request[q]=out.complete[q]?-1:0;
    batch(request);
    return true;
  };
  const auto complete_unresolved=[&]{
    bool any=false;
    for(Size q=0;q<n;++q){
      request[q]=out.complete[q]?-1:1;
      if(out.complete[q])continue;
      any=true;
      if(effort.bounded_retry){range_cache[q].ClearRange();out.sectors[q]={};}
    }
    if(any){batch(request);out.fallback_reason="unresolved global cutoff";}
    return any;
  };
  if(force_complete)OwnerPhase(comm,[&]{
    auto lease=s.ledger()->ReserveWorkspace(sam::local::CheckedAdd({
        sam::local::CheckedMultiply({rank_sum,8*sizeof(Size)+4*sizeof(long double)}),sizeof(long double)}));
    out.truncation=sam::local::SelectZnTruncation(prefix,config);
    sam::local::RequireResolvedZnTruncation(out.truncation);
  });
  const auto check_reconstruction=[&](const sam::local::ZnPrefixTruncation& choice){
    sam::local::ZnReconstructionCheck reconstruction;
    // This independently bounds distance to any optimal rank-chi result. It
    // does not require knowing which negligible singular values cross the cut.
    // Retained-vector residuals are still required at BOTH call sites.
    if(config.trunc_tol>0||!checked_no_fallback||choice.decision.relative_discarded_weight>1e-10||
        std::any_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))return reconstruction;
    Mpi(MPI_Barrier(comm));const double check_begin=MPI_Wtime();
    long double local_square=0,total_square=0;int failed=0;
    try{for(Size q=0;q<n;++q)if(grouping.Owns(q)){
      const auto upper=ZnReconstructionResidualUpper(*grouping.local,grouping.input[q],
          out.sectors[q].factors,choice.decision.retained_by_charge[q],weights[q]);
      if(!grouping.local->logical_rank())local_square+=upper*upper;
    }}catch(const std::exception& e){std::fprintf(stderr,"RECONSTRUCTION_CHECK_FAILURE %s\n",e.what());failed=1;}
    int any=0;Mpi(MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,comm));
    if(any)throw std::runtime_error("collective reconstruction check failed");
    Mpi(MPI_Allreduce(&local_square,&total_square,1,MPI_LONG_DOUBLE,MPI_SUM,comm));
    reconstruction=sam::local::CheckZnReconstruction(choice.decision.total_weight,std::sqrt(total_square));
    const double elapsed=MPI_Wtime()-check_begin;double maximum=0;
    Mpi(MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,comm));
    if(!s.logical_rank()){
      std::fprintf(stderr,"[sam.zn_reconstruction_check] accepted=%d normalized_residual=%.17g distance_bound=%.17g limit=1e-5 seconds=%.9g\n",
          int(reconstruction.accepted),reconstruction.normalized_residual,reconstruction.normalized_distance_bound,maximum);
      std::fflush(stderr);
    }
    return reconstruction;
  };
  while(!force_complete){
    sam::local::ZnPrefixTruncation choice;
    OwnerPhase(comm,[&]{
      Size count=0;for(const auto& values:prefix)count=sam::local::CheckedAdd({count,values.size()});
      auto lease=s.ledger()->ReserveWorkspace(sam::local::CheckedAdd({sam::local::CheckedMultiply({count,8*sizeof(Size)+4*sizeof(long double)}),sizeof(long double)}));
      const auto evidence=config.trunc_tol>0?ZnPrefixToleranceEvidence(inputs,out.sectors,out.complete,prefix,weights):
          sam::local::ZnTruncationEvidence{};
      choice=sam::local::SelectZnPrefixTruncation(prefix,out.full_ranks,weights,out.missing_upper,config,evidence);
      if(choice.decision.tolerance_uncertain&&std::all_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))
        sam::local::RequireResolvedZnTruncation(choice.decision);
    });
    bool retry=false,all_retained_valid=true;std::fill(request.begin(),request.end(),-1);
    for(Size q=0;q<n;++q)if(!out.complete[q]){
      const auto kept=choice.decision.retained_by_charge[q];
      const auto check=sam::local::CheckZnRetainedResidual(out.sectors[q].relative_triplet_residual,
          out.sectors[q].absolute_triplet_residual,kept,weights[q]);
      if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_partial_select] q=%zu kept=%zu sufficient=%d relative_residual=%.9g absolute_residual_frobenius=%.9g normalized_residual_frobenius=%.9g accepted=%d cutoff=%.9g\n",q,kept,int(choice.sufficient[q]),check.maximum_relative,check.absolute_frobenius,check.normalized_frobenius,int(check.accepted),choice.cutoff);std::fflush(stderr);
      }
      all_retained_valid=all_retained_valid&&check.accepted;
      if(!choice.sufficient[q]||!check.accepted){
        retry=true;
        if(bounded.rounds||checked.retry_prefix)continue;
        const bool complete=config.trunc_tol>0?
            sam::local::ZnRefineToleranceEffort(config.dmax,out.full_ranks[q],kept,
                !choice.sufficient[q],full_attempts[q],cap[q],oversampling[q],powers[q]):
            sam::local::ZnRefinePartialEffort(config.dmax,legacy_cap[q],kept,
            !choice.sufficient[q],full_attempts[q],cap[q],oversampling[q],powers[q]);
        request[q]=complete?1:0;
      }
    }
    if(checked.lightweight){
      if(std::all_of(out.complete.begin(),out.complete.end(),[](bool x){return x;})){
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      const auto probe=CheckZnProbeCandidate(s,*grouping.local,grouping.input,out.sectors,
          choice.decision,config,cutoff_limit,bounded.rounds+1,
          [&](Size q){return grouping.Owns(q);});
      out.lightweight_seconds+=probe.seconds;
      out.lightweight_distance_bound=static_cast<double>(probe.distance_bound);
      if(probe.accepted){
        out.lightweight_accepted=true;
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      const auto certified=CheckZnCandidateBoundary(s,*grouping.local,grouping.input,out.sectors,
          out.complete,prefix,choice.decision,config,cutoff_limit,bounded.rounds+1,[&](Size q){return grouping.Owns(q);});
      out.boundary_certificate_seconds+=certified.seconds;
      out.boundary_certificate_distance_bound=certified.distance_bound;
      if(certified.accepted){
        out.boundary_certificate_used=true;
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      if(sam::local::ZnRetryAfterIndependentCertificate(choice.decision,config,probe.distance_bound,cutoff_limit)){
        if(!try_bounded_retry(certified.unresolved_prefix_tail))complete_unresolved();
        continue;
      }
      if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_candidate_route] path=physical_tolerance retained=%zu chi=%zu distance_bound=%.18Lg limit=%.9g prefix_sufficient=%d retained_valid=%d\n",
            choice.decision.retained_rank,config.dmax,probe.distance_bound,cutoff_limit,
            int(choice.all_sufficient),int(all_retained_valid));
        std::fflush(stderr);
      }
    }
    if(retry){
      if(all_retained_valid&&check_reconstruction(choice).accepted){
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      if(bounded.rounds||checked.retry_prefix){
        if(!try_bounded_retry())complete_unresolved();
        continue;
      }
      batch(request);
      continue;
    }
    double lowest=std::numeric_limits<double>::infinity(),highest=0,largest=0,max_error=0;
    Size largest_rank=0;
    for(Size q=0;q<n;++q){
      const auto kept=choice.decision.retained_by_charge[q];const auto& values=prefix[q];
      largest_rank=std::max(largest_rank,out.full_ranks[q]);
      if(!values.empty())largest=std::max(largest,values.front());
      if(kept)lowest=std::min(lowest,values[kept-1]);
      if(kept<values.size())highest=std::max(highest,values[kept]);
      if(!out.complete[q])for(Size j=0;j<kept;++j)
        max_error=std::max(max_error,out.sectors[q].absolute_triplet_residual[j]);
    }
    const double gap_guard=std::max(1e-10*lowest,32*std::numeric_limits<double>::epsilon()*largest_rank*largest)+8*max_error;
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_partial_cutoff] lowest=%.17g highest=%.17g guard=%.9g\n",lowest,highest,gap_guard);std::fflush(stderr);
    }
    if(lowest-highest<=gap_guard){
      double uncertainty=gap_guard;
      for(Size q=0;q<n;++q)if(!out.complete[q])
        uncertainty=std::max(uncertainty,2*out.sectors[q].projection_residual_upper);
      const auto band=sam::local::CheckZnNegligibleCutoffBand(prefix,out.missing_upper,
          lowest,highest,uncertainty,choice.decision.kept_weight,cutoff_limit);
      if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_partial_cutoff_band] accepted=%d weight=%.18Lg distance_bound=%.9g uncertainty=%.9g limit=%.9g\n",int(band.accepted),band.weight,band.normalized_distance_bound,uncertainty,cutoff_limit);std::fflush(stderr);
      }
      const auto reconstruction=band.accepted?sam::local::ZnReconstructionCheck{}:check_reconstruction(choice);
      if(band.accepted){out.cutoff_band_weight=band.weight;out.cutoff_band_distance_bound=band.normalized_distance_bound;}
      if(!band.accepted&&!reconstruction.accepted){
        bool unresolved_prefix_tail=false;
        if(boundary_certificate&&std::none_of(out.complete.begin(),out.complete.end(),[](bool x){return x;})){
          Mpi(MPI_Barrier(comm));const double certificate_begin=MPI_Wtime();
          std::vector<sam::local::ZnBoundarySectorEvidence> evidence;
          std::optional<sam::local::MemoryReservation> certificate_lease;
          OwnerPhase(comm,[&]{
            certificate_lease.emplace(s.ledger()->ReserveWorkspace(sam::local::CheckedMultiply({n,sizeof(sam::local::ZnBoundarySectorEvidence)})));
            evidence.resize(n);
          });
          const double delta=effort.bounded_retry?
              sam::local::ZnBoundedRetryProbeFailure(active,++certificate_trials):1e-12;
          int failed=0;
          try{for(Size q=0;q<n;++q)if(grouping.Owns(q)){
            if(effort.bounded_retry)TraceZnBoundedProbe(*grouping.local,"prefix_tail",q,certificate_trials,delta);
            evidence[q]=MeasureZnBoundarySector(*grouping.local,grouping.input[q],out.sectors[q].factors,
                weights[q],Mix(20261111+q*8192+(effort.bounded_retry?certificate_trials:out.attempts[q])),32,delta);
          }}catch(const std::exception& e){std::fprintf(stderr,"BOUNDARY_CERTIFICATE_FAILURE %s\n",e.what());failed=1;}
          int any=0;Mpi(MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,comm));
          if(any)throw std::runtime_error("collective boundary certificate measurement failed");
          for(Size q=0;q<n;++q){
            auto& e=evidence[q];long double fields[]{e.left_residual,e.right_residual,e.left_gram,e.right_gram,
              e.left_weighted_gram,e.right_weighted_gram,e.tail_upper};
            Mpi(MPI_Bcast(fields,7,MPI_LONG_DOUBLE,grouping.Root(q),comm));
            e={fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],fields[6]};
            if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE"))
              std::fprintf(stderr,"[sam.zn_boundary_evidence] q=%zu left=%.18Lg right=%.18Lg gram_u=%.18Lg gram_v=%.18Lg weighted_u=%.18Lg weighted_v=%.18Lg tail=%.18Lg\n",q,fields[0],fields[1],fields[2],fields[3],fields[4],fields[5],fields[6]);
          }
          if(AcceptZnBoundaryCertificate(s,evidence,lowest,highest,choice.decision.kept_weight,cutoff_limit,
              certificate_begin,out.boundary_certificate_seconds,out.boundary_certificate_distance_bound,
              &prefix,&choice.decision.retained_by_charge,&unresolved_prefix_tail)){
            out.boundary_certificate_used=true;
            out.truncation=std::move(choice.decision);range_cache.clear();break;
          }
        }
        if(effort.bounded_retry&&(try_bounded_retry(unresolved_prefix_tail)||complete_unresolved()))continue;
        if(!effort.bounded_retry){
        // Exhaust inexpensive early/compact probes before the original cutoff fallback.
        bool refine=false;
        for(Size q=0;q<n;++q)if(!out.complete[q]&&sam::local::ZnPrepareBoundaryRefinement(
            legacy_cap[q],cap[q],oversampling[q],powers[q])){request[q]=0;refine=true;}
        if(refine){batch(request);continue;}
        if(effort.boundary_refine&&boundary_rounds<2){
          double largest_uncertainty=0;
          for(Size q=0;q<n;++q)if(!out.complete[q])largest_uncertainty=std::max(largest_uncertainty,out.sectors[q].projection_residual_upper);
          for(Size q=0;q<n;++q)if(!out.complete[q]&&
              out.sectors[q].projection_residual_upper>=.5*largest_uncertainty&&
              sam::local::ZnRefineCutoffEffort(config.dmax,out.full_ranks[q],cap[q],oversampling[q],powers[q])){
            request[q]=0;refine=true;
            if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE"))std::fprintf(stderr,"[sam.zn_cutoff_refine] round=%zu q=%zu powers=%zu width=%zu\n",boundary_rounds+1,q,powers[q],cap[q]+oversampling[q]);
          }
          if(refine){++boundary_rounds;batch(request);continue;}
        }
        if(complete_unresolved())continue;
        }
      }
    }
    out.truncation=std::move(choice.decision);range_cache.clear();break;
  }
  OwnerPhase(comm,[&]{for(Size q=0;q<n;++q)if(grouping.Owns(q)){
    const auto& s=*grouping.local;
    const auto kept=out.truncation.retained_by_charge[q];auto& factor=out.sectors[q].factors;
    if(kept){
      CompactScalapackNativePrefix(s,factor.u,{inputs[q].shape[0],kept});
      CompactScalapackNativePrefix(s,factor.vh,{kept,inputs[q].shape[1]});
    }else{factor.u={};factor.vh={};}
  }});
  const double elapsed=MPI_Wtime()-start;Mpi(MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,comm));
  if(out.fallback_reason.empty())for(Size q=0;q<n;++q)
    if(out.complete[q]&&out.attempts[q]>1){out.fallback_reason="sector retry completed with full SVD";break;}
  return out;
}
}
