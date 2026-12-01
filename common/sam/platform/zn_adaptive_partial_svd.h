#pragma once
#include "platform/zn_candidate_certificate.h"
#include "platform/zn_checked_reconstruction.h"
#include "platform/zn_randomized_svd.h"
#include "local/zn_prefix_truncation.h"
#include "local/zn_partial_effort.h"
#include "local/zn_benchmark_initial_effort.h"
#include "platform/zn_tolerance_evidence.h"
#include "platform/zn_complete_core_policy.h"
#include "platform/zn_bounded_retry.h"
#include "platform/zn_probe_acceptance.h"

namespace sam::platform::experimental {
inline local::ZnPartialEffortPolicy ReadZnPartialEffortPolicy(MPI_Comm comm,Size chi,
    detail::ZnCompleteCoreGrid core_grid=detail::ZnCompleteCoreGrid::kInherit,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,bool read_effort=true,
    Size probe_family_sectors=0,local::ZnBenchmarkInitialEffort* benchmark=nullptr) {
  const auto defaults=local::ZnDefaultPartialEffort(chi);
  int flags=int(defaults.early_exit)|(int(defaults.compact_width)<<1)|(int(defaults.boundary_refine)<<2)|
      (int(defaults.thin_direct)<<4);
  OwnerPhase(comm,[&]{
    detail::ValidateZnCompleteOptions(core_grid,wide_route);
    const char* names[]{"SAM_ZN_SVD_EARLY_EXIT","SAM_ZN_SVD_COMPACT_WIDTH",
        "SAM_ZN_SVD_BOUNDARY_REFINE","SAM_ZN_SVD_BOUNDED_RETRY","SAM_ZN_SVD_THIN_DIRECT"};
    for(int i=0;i<5&&read_effort;++i)if(const char* text=std::getenv(names[i])){
      const std::string value(text);
      if(value!="0"&&value!="1")throw std::invalid_argument("Zn SVD effort switches must be 0 or 1");
      if(value=="0")flags&=~(1<<i);else flags|=1<<i;
    }
    if(read_effort)if(const char* text=std::getenv("SAM_ZN_SVD_RETRY_PREFIX")){
      const std::string value(text);
      if(value!="0"&&value!="1")throw std::invalid_argument("Zn retry prefix switch must be 0 or 1");
      if(value=="1")flags|=1<<8;
    }
    if(benchmark)*benchmark=local::ReadZnBenchmarkEffort(
        std::getenv("SAM_ZN_SVD_INITIAL_PREFIX"),std::getenv("SAM_ZN_SVD_INITIAL_WIDTH"),
        std::getenv("SAM_ZN_SVD_INITIAL_POWERS"),std::getenv("SAM_ZN_SVD_BENCHMARK_NO_COMPLETE"));
  });
  flags|=int(core_grid)<<5;flags|=int(wide_route)<<6;
  const auto options=benchmark?*benchmark:local::ZnBenchmarkInitialEffort{};
  const std::uint64_t values[]{static_cast<std::uint64_t>(flags),chi,probe_family_sectors,
      options.prefix,options.width,options.powers,options.refuse_complete};
  const int count=benchmark?7:3;
  std::uint64_t low[7]{},high[7]{};
  const int low_status=MPI_Allreduce(values,low,count,MPI_UINT64_T,MPI_MIN,comm);
  const int high_status=MPI_Allreduce(values,high,count,MPI_UINT64_T,MPI_MAX,comm);
  if(low_status!=MPI_SUCCESS||high_status!=MPI_SUCCESS)
    throw local::InternalFault("Zn SVD effort options agreement failed");
  if(!std::equal(low,low+count,high))
    throw std::invalid_argument("inconsistent Zn SVD effort/complete options, seed chi or probe budget across ranks");
  return {bool(flags&1),bool(flags&2),bool(flags&4),bool(flags&8),bool(flags&16),bool(flags&(1<<8))};
}

template<class MatrixBytes>
inline void AddZnInitialAdjointMemory(ZnRetryMemory& plan,Size m,Size n,Size cap,
    Size tile,Size workspace_limit,Size safety,MatrixBytes matrix_bytes){
  if(!plan.admitted||!plan.shape_admitted)return;
  using detail::ZnMemoryAdd;
  using detail::ZnMemoryMul;
  try{
    // The original input is already live. Charge its prepared adjoint,
    // both restored factors and the original-coordinate residual image.
    plan.resident=ZnMemoryAdd(plan.resident,ZnMemoryAdd(matrix_bytes(n,m),
        ZnMemoryAdd(ZnMemoryMul(2,matrix_bytes(m,cap)),
        ZnMemoryAdd(matrix_bytes(cap,n),ZnMemoryMul(cap,4*sizeof(double))))));
    // The full input transpose bounds both factor transposes because their
    // shorter extent is at most cap. Match the bounded transpose stripe
    // ceiling and require room for a single tile before starting the solve.
    const Size stripe=ZnMemoryMul(ZnMemoryMul(32,tile),bounded_transpose::Round(std::min(m,n),tile));
    const Size limit=std::min({workspace_limit,stripe,Size{std::numeric_limits<int>::max()}});
    plan.admitted=workspace_limit!=std::numeric_limits<Size>::max()&&
        limit>=ZnMemoryMul(ZnMemoryMul(32,tile),tile);
    plan.workspace=std::max(plan.workspace,ZnMemoryAdd(safety,limit));
  }catch(const std::overflow_error&){plan.admitted=false;}
}

struct AdaptiveZnSvd {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::vector<PartialSvd> sectors;
  // Rank-local native measurements; grouped nonowners retain zero statistics.
  std::vector<NativeSvdStatistics> complete_statistics;
  std::vector<Size> full_ranks,attempts;
  std::vector<bool> complete;
  std::vector<double> missing_upper;
  local::ZnTruncationDecision truncation;
  double seconds=0;
  long double cutoff_band_weight=0;
  double cutoff_band_distance_bound=0;
  std::string fallback_reason;
  bool boundary_certificate_used=false;
  double boundary_certificate_distance_bound=0,boundary_certificate_seconds=0;
  bool lightweight_accepted=false;
  double lightweight_distance_bound=0,lightweight_seconds=0;
};

// Experimental integration candidate: explicitly incomplete spectra with an
// independent norm probe, per-vector convergence checks and exact fallback.
// An isolated-sector validation can supply its parent cut's initial effort
// chi and probe-family size, while config.dmax still controls the selected
// physical retained rank. Defaults use the active input sectors and config.dmax.
inline AdaptiveZnSvd FactorizeAdaptiveZn(const ScalapackNativeGemm& s,
    const std::vector<NativeGemmMatrixView>& inputs,
    const local::ZnTruncationConfig& config,Size workspace_limit,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,
    detail::ZnCompleteCoreGrid core_grid=detail::ZnCompleteCoreGrid::kInherit,
    Size initial_effort_chi=0,Size probe_family_sectors=0) {
  if(config.reflection_partners||!std::isfinite(config.trunc_tol)||config.trunc_tol<0||
      config.trunc_tol>=1||!config.dmax||inputs.empty())
    throw std::invalid_argument("adaptive Zn candidate requires valid global chi/tolerance without pairing");
  const Size n=inputs.size();const auto comm=s.borrowed_communicator();
  const auto orientation=ReadZnSvdOrientation(comm);
  const bool reuse_ranges=ReusePartialRangeEnabled(comm);
  const Size seed_chi=initial_effort_chi?initial_effort_chi:config.dmax;
  local::ZnBenchmarkInitialEffort benchmark;
  const auto effort=ReadZnPartialEffortPolicy(comm,seed_chi,core_grid,wide_route,true,probe_family_sectors,&benchmark);
  const auto checked=ReadZnCheckedPolicy(comm);
  const bool boundary_certificate=effort.bounded_retry&&ReadZnBoundaryCertificateEnabled(comm,checked.retry_prefix);
  ValidateZnPrefixRetry(checked.retry_prefix,effort.bounded_retry);
  if(checked.lightweight&&(!checked.retry_prefix||!effort.bounded_retry||checked.no_fallback))
    throw std::invalid_argument("lightweight validation requires ordered bounded retries");
  const bool checked_no_fallback=checked.no_fallback;
  if(effort.bounded_retry&&checked_no_fallback)
    throw std::invalid_argument("bounded Zn retry requires complete fallback");
  const double cutoff_limit=checked.cutoff_limit;
  const Size active=std::count_if(inputs.begin(),inputs.end(),[](const auto& a){return std::min(a.shape[0],a.shape[1])!=0;});
  const Size probe_sectors=std::max(active,probe_family_sectors);
  std::vector<PartialSvdRangeCache> range_cache;
  AdaptiveZnSvd out;std::vector<Size> cap,oversampling,powers,legacy_cap,full_attempts;
  std::vector<std::vector<double>> prefix;std::vector<long double> weights;
  Size rank_sum=0,boundary_rounds=0,certificate_trials=0;
  local::ZnBoundedRetryState bounded;
  Size row_cache_workspace_limit=std::numeric_limits<Size>::max();
  OwnerPhase(comm,[&]{
    for(const auto& a:inputs)rank_sum=local::CheckedAdd({rank_sum,std::min(a.shape[0],a.shape[1])});
    const Size bytes=local::CheckedAdd({local::CheckedMultiply({n,Size{16384}+sizeof(NativeSvdStatistics)}),local::CheckedMultiply({rank_sum,Size{2},sizeof(double)})});
    out.metadata_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident(bytes));
    range_cache.resize(n);cap.resize(n);oversampling.resize(n);
    powers.assign(n,benchmark.powers?benchmark.powers:effort.early_exit?2:8);
    legacy_cap.resize(n);full_attempts.assign(n,0);prefix.resize(n);weights.resize(n);
    out.sectors.resize(n);out.complete_statistics.resize(n);out.full_ranks.resize(n);out.attempts.resize(n);out.complete.resize(n);out.missing_upper.resize(n);
  });
  MPI_Barrier(comm);const double start=MPI_Wtime();
  const auto solve=[&](Size q,bool force_full){
    const auto& a=inputs[q];const Size rank=out.full_ranks[q];
    if(!rank)return;
    ++out.attempts[q];if(powers[q]>=8&&cap[q]>=legacy_cap[q])++full_attempts[q];out.sectors[q]={};
    const bool explicit_initial=benchmark.prefix&&out.attempts[q]==1;
    const bool admitted=!force_full&&local::ZnPrefixEffortAdmitted(rank,legacy_cap[q],cap[q],
        oversampling[q],config.trunc_tol,explicit_initial||(checked.retry_prefix&&bounded.rounds!=0));
    const bool thin_direct=admitted&&!checked.retry_prefix&&effort.thin_direct&&
        local::ZnPreferThinComplete(a.shape[0],a.shape[1],config.dmax,active,config.trunc_tol);
    const bool partial=admitted&&!thin_direct;
    if(benchmark.refuse_complete&&!partial){
      if(out.attempts[q]>1)
        RequireZnRetryAllowed(false,out.attempts[q]-1,q,a.shape[0],a.shape[1],s.logical_rank());
      if(!s.logical_rank()){
        std::fprintf(stderr,"[sam.zn_initial_complete_refused] q=%zu m=%zu n=%zu attempt=1\n",q,a.shape[0],a.shape[1]);
        std::fflush(stderr);
      }
      throw local::ZnCompleteRetryRefused();
    }
    if(checked.RequirePartialRetry())
      RequireZnRetryAllowed(partial,out.attempts[q]-1,q,a.shape[0],a.shape[1],s.logical_rank());
    if(checked_no_fallback&&!partial&&out.attempts[q]>1)
      throw std::runtime_error("checked no-fallback: error checks unresolved; refusing complete SVD retry");
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_svd_path] q=%zu m=%zu n=%zu attempt=%zu thin_direct=%d charge_budget_prefix=%zu path=%s\n",q,a.shape[0],a.shape[1],out.attempts[q],int(thin_direct),config.dmax/active+(config.dmax%active!=0),partial?"randomized":out.attempts[q]>1?"complete_retry":thin_direct?"direct_complete":"initial_complete");
      std::fprintf(stderr,"[sam.zn_partial_begin] q=%zu m=%zu n=%zu attempt=%zu cap=%zu oversampling=%zu powers=%zu partial=%d\n",q,a.shape[0],a.shape[1],out.attempts[q],cap[q],oversampling[q],powers[q],int(partial));std::fflush(stderr);
    }
    auto& result=out.sectors[q];
    if(partial){
      const double delta=effort.bounded_retry?local::ZnBoundedRetryProbeFailure(probe_sectors,out.attempts[q]):1e-12;
      if(effort.bounded_retry)TraceZnBoundedProbe(s,"projection",q,out.attempts[q],delta);
      result=RandomizedSvd(s,a,cap[q],oversampling[q],powers[q],workspace_limit,
          Mix(20261107+q*4096+out.attempts[q]),false,true,true,&range_cache[q],
          nullptr,delta,row_cache_workspace_limit,orientation,reuse_ranges,checked.projected_core);
      if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_partial_reuse] q=%zu powers=%zu reused=%zu\n",q,powers[q],result.reused_power_steps);std::fflush(stderr);
      }
      out.complete[q]=false;
      out.missing_upper[q]=std::hypot(result.factors.singular_values.at(cap[q]),result.projection_residual_upper);
      OwnerPhase(comm,[&]{prefix[q].assign(result.factors.singular_values.begin(),result.factors.singular_values.begin()+cap[q]);});
    }else{
      range_cache[q].ClearRange();
      result.total_weight=NormSquared(s,a);MPI_Barrier(comm);const double begin=MPI_Wtime();
      result.used_adjoint=sam::platform::detail::ZnUseAdjoint(a.shape[0],a.shape[1],orientation);
      const double prepare_begin=MPI_Wtime();
      auto solve_input=PrepareZnSvdInput(s,a,workspace_limit,orientation,range_cache[q],
          result.reused_adjoint,result.adjoint_workspace_bytes);
      solve_input=PreserveZnCompleteInput(s,a,solve_input,checked.lightweight);
      const double prepare_elapsed=MPI_Wtime()-prepare_begin;
      MPI_Allreduce(&prepare_elapsed,&result.input_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,comm);
      NativeCoreSvdLayout layout;
      const auto core_layout=detail::PrepareZnCompleteCoreLayout(s,solve_input,core_grid,wide_route,layout);
      const bool profile=detail::ZnCommunicationProfileEnabled();
      auto& stats=out.complete_statistics[q];
      result.factors=FactorizeScalapackNativeBalancedSvdConsuming(s,solve_input,std::min(config.dmax,rank),workspace_limit,core_layout,profile?&stats:nullptr,wide_route);
      if(result.used_adjoint){
        const double restore_begin=MPI_Wtime();
        RestoreZnSvdFactors(s,result.factors,workspace_limit);
        const double restore_elapsed=MPI_Wtime()-restore_begin;
        MPI_Allreduce(&restore_elapsed,&result.output_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,comm);
      }
      range_cache[q]={};
      const double elapsed=MPI_Wtime()-begin;MPI_Allreduce(&elapsed,&result.seconds,1,MPI_DOUBLE,MPI_MAX,comm);
      if(profile)detail::TraceZnCompleteStage(s,a.tile,core_grid,wide_route,0,q,out.attempts[q],stats);
      out.complete[q]=true;out.missing_upper[q]=0;OwnerPhase(comm,[&]{prefix[q]=result.factors.singular_values;});
    }
    if(!s.logical_rank()&&(std::getenv("SAM_ZN_PARTIAL_TRACE")||sam::platform::detail::ZnCommunicationProfileEnabled())){
      std::fprintf(stderr,"[sam.zn_orientation] q=%zu attempt=%zu complete=%d triplet_residual_measured=%d orientation=%s grid=%zux%zu prepared_reused=%d transfer_workspace_bytes=%zu input_adjoint_seconds=%.12g output_adjoint_seconds=%.12g original_residual_max=%.12g oriented_residual_max=%.12g\n",
          q,out.attempts[q],int(out.complete[q]),int(partial),result.used_adjoint?"adjoint":"native",s.grid()[0],s.grid()[1],int(result.reused_adjoint),
          result.adjoint_workspace_bytes,result.input_adjoint_seconds,result.output_adjoint_seconds,result.original_residual_max,result.oriented_residual_max);
      std::fflush(stderr);
    }
    weights[q]=result.total_weight;
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_partial_end] q=%zu complete=%d seconds=%.9g validation_seconds=%.9g norm2=%.18Lg missing_bound=%.9g\n",q,int(out.complete[q]),result.seconds,result.validation_seconds,result.total_weight,out.missing_upper[q]);std::fflush(stderr);
    }
  };
  for(Size q=0;q<n;++q){
    out.full_ranks[q]=std::min(inputs[q].shape[0],inputs[q].shape[1]);
    const auto descriptor=local::ZnPlanInitialSvdWork(inputs[q].shape[0],inputs[q].shape[1],
        seed_chi,std::max<Size>(1,active),config.trunc_tol,effort);
    const auto planned=descriptor.prefix;
    powers[q]=benchmark.powers?benchmark.powers:descriptor.powers;
    local::ZnPrefixEffort initial;
    if(benchmark.prefix){
      OwnerPhase(comm,[&]{initial=benchmark.Prefix(planned,config.dmax,out.full_ranks[q]);});
      if(out.full_ranks[q]){
        auto oriented=inputs[q];
        const auto m=oriented.shape[0],n=oriented.shape[1],tile=oriented.tile;
        const bool adjoint=detail::ZnUseAdjoint(m,n,orientation);
        if(adjoint)std::swap(oriented.shape[0],oriented.shape[1]);
        auto plan=PlanZnRetryMemory(s,oriented,initial.cap,benchmark.width,workspace_limit,
            boundary_certificate||checked.lightweight,checked.projected_core);
        if(adjoint)OwnerPhase(comm,[&]{
          AddZnInitialAdjointMemory(plan,m,n,initial.cap,tile,workspace_limit,s.safety_reserve_bytes(),
              [&](Size rows,Size cols){
                return detail::ZnMemoryMul(std::max<Size>(1,s.LocalLayout({rows,cols},tile).storage_elements),
                    sizeof(ScalapackComplex128));
              });
        });
        if(boundary_certificate||checked.lightweight)OwnerPhase(comm,[&]{
          plan.workspace=local::CheckedAdd({plan.workspace,ZnBoundaryMetadataBytes(inputs.size())});
        });
        const auto admission=AgreeZnRetryHeadroom(comm,plan,s.ledger()->available_headroom());
        if(!admission.shape_admitted)
          throw std::invalid_argument("requested Zn initial effort exceeds provider shape limits");
        if(!admission.cache_workspace)
          throw local::ResourceLimit("requested Zn initial effort exceeds solver memory headroom");
      }
    }else initial=planned;
    legacy_cap[q]=initial.baseline;cap[q]=initial.cap;oversampling[q]=initial.extra;out.complete[q]=out.full_ranks[q]==0;solve(q,false);
  }
  const auto try_bounded_retry=[&](bool unresolved_prefix_tail=false){
    if(std::all_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))return false;
    if(!PrepareZnBoundedRetry(s,s,inputs,out.full_ranks,out.complete,cap,oversampling,powers,
        out.sectors,range_cache,bounded,workspace_limit,boundary_certificate||checked.lightweight,
        row_cache_workspace_limit,[](Size){return true;},
        checked.retry_prefix,unresolved_prefix_tail,checked.projected_core,checked.lightweight))return false;
    for(Size q=0;q<n;++q)if(!out.complete[q])solve(q,false);
    return true;
  };
  const auto complete_unresolved=[&]{
    if(effort.bounded_retry){
      for(Size q=0;q<n;++q)if(!out.complete[q]){range_cache[q].ClearRange();out.sectors[q]={};}
    }
    bool solved=false;
    for(Size q=0;q<n;++q)if(!out.complete[q]){solve(q,true);solved=true;}
    if(solved)out.fallback_reason="unresolved global cutoff";
    return solved;
  };
  const auto check_reconstruction=[&](const sam::local::ZnPrefixTruncation& choice){
    sam::local::ZnReconstructionCheck reconstruction;
    // This independently bounds distance to any optimal rank-chi result. It
    // does not require knowing which negligible singular values cross the cut.
    // Retained-vector residuals are still required at BOTH call sites.
    if(config.trunc_tol>0||!checked_no_fallback||choice.decision.relative_discarded_weight>1e-10||
        std::any_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))return reconstruction;
    MPI_Barrier(comm);const double check_begin=MPI_Wtime();
    long double total_square=0;
    for(Size q=0;q<n;++q){
      const auto upper=ZnReconstructionResidualUpper(s,inputs[q],out.sectors[q].factors,
          choice.decision.retained_by_charge[q],weights[q]);total_square+=upper*upper;
    }
    reconstruction=sam::local::CheckZnReconstruction(choice.decision.total_weight,std::sqrt(total_square));
    const double elapsed=MPI_Wtime()-check_begin;double maximum=0;
    MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,comm);
    if(!s.logical_rank()){
      std::fprintf(stderr,"[sam.zn_reconstruction_check] accepted=%d normalized_residual=%.17g distance_bound=%.17g limit=1e-5 seconds=%.9g\n",
          int(reconstruction.accepted),reconstruction.normalized_residual,reconstruction.normalized_distance_bound,maximum);
      std::fflush(stderr);
    }
    return reconstruction;
  };
  for(;;){
    local::ZnPrefixTruncation choice;
    OwnerPhase(comm,[&]{
      Size count=0;for(const auto& values:prefix)count=local::CheckedAdd({count,values.size()});
      auto lease=s.ledger()->ReserveWorkspace(local::CheckedAdd({local::CheckedMultiply({count,8*sizeof(Size)+4*sizeof(long double)}),sizeof(long double)}));
      const auto evidence=config.trunc_tol>0?ZnPrefixToleranceEvidence(inputs,out.sectors,out.complete,prefix,weights):
          local::ZnTruncationEvidence{};
      choice=local::SelectZnPrefixTruncation(prefix,out.full_ranks,weights,out.missing_upper,config,evidence);
      if(choice.decision.tolerance_uncertain&&std::all_of(out.complete.begin(),out.complete.end(),[](bool x){return x;}))
        local::RequireResolvedZnTruncation(choice.decision);
    });
    bool retry=false,all_retained_valid=true;std::vector<int> request(n,-1);
    for(Size q=0;q<n;++q)if(!out.complete[q]){
      const auto kept=choice.decision.retained_by_charge[q];
      const auto check=local::CheckZnRetainedResidual(out.sectors[q].relative_triplet_residual,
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
      const auto probe=CheckZnProbeCandidate(s,s,inputs,out.sectors,
          choice.decision,config,cutoff_limit,bounded.rounds+1,[](Size){return true;});
      out.lightweight_seconds+=probe.seconds;
      out.lightweight_distance_bound=static_cast<double>(probe.distance_bound);
      if(probe.accepted){
        out.lightweight_accepted=true;
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      const auto certified=CheckZnCandidateBoundary(s,s,inputs,out.sectors,
          out.complete,prefix,choice.decision,config,cutoff_limit,bounded.rounds+1,[](Size){return true;});
      out.boundary_certificate_seconds+=certified.seconds;
      out.boundary_certificate_distance_bound=certified.distance_bound;
      if(certified.accepted){
        out.boundary_certificate_used=true;
        out.truncation=std::move(choice.decision);range_cache.clear();break;
      }
      if(local::ZnRetryAfterIndependentCertificate(choice.decision,config,probe.distance_bound,cutoff_limit)){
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
      for(Size q=0;q<n;++q)if(request[q]>=0)solve(q,request[q]!=0);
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
      const auto band=local::CheckZnNegligibleCutoffBand(prefix,out.missing_upper,
          lowest,highest,uncertainty,choice.decision.kept_weight,cutoff_limit);
      if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
        std::fprintf(stderr,"[sam.zn_partial_cutoff_band] accepted=%d weight=%.18Lg distance_bound=%.9g uncertainty=%.9g limit=%.9g\n",int(band.accepted),band.weight,band.normalized_distance_bound,uncertainty,cutoff_limit);std::fflush(stderr);
      }
      const auto reconstruction=band.accepted?sam::local::ZnReconstructionCheck{}:check_reconstruction(choice);
      if(band.accepted){out.cutoff_band_weight=band.weight;out.cutoff_band_distance_bound=band.normalized_distance_bound;}
      if(!band.accepted&&!reconstruction.accepted){
        bool unresolved_prefix_tail=false;
        if(boundary_certificate&&std::none_of(out.complete.begin(),out.complete.end(),[](bool x){return x;})){
          MPI_Barrier(comm);const double certificate_begin=MPI_Wtime();
          std::vector<local::ZnBoundarySectorEvidence> evidence;
          std::optional<local::MemoryReservation> certificate_lease;
          OwnerPhase(comm,[&]{
            certificate_lease.emplace(s.ledger()->ReserveWorkspace(local::CheckedMultiply({n,sizeof(local::ZnBoundarySectorEvidence)})));
            evidence.resize(n);
          });
          const double delta=local::ZnBoundedRetryProbeFailure(probe_sectors,++certificate_trials);
          for(Size q=0;q<n;++q){
            TraceZnBoundedProbe(s,"prefix_tail",q,certificate_trials,delta);
            evidence[q]=MeasureZnBoundarySector(s,inputs[q],out.sectors[q].factors,
                weights[q],Mix(20261111+q*8192+certificate_trials),32,delta);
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
        bool refine=false;
        for(Size q=0;q<n;++q)if(!out.complete[q]&&sam::local::ZnPrepareBoundaryRefinement(
            legacy_cap[q],cap[q],oversampling[q],powers[q])){solve(q,false);refine=true;}
        if(refine)continue;
        if(effort.boundary_refine&&boundary_rounds<2){
          double largest_uncertainty=0;
          for(Size q=0;q<n;++q)if(!out.complete[q])largest_uncertainty=std::max(largest_uncertainty,out.sectors[q].projection_residual_upper);
          for(Size q=0;q<n;++q)if(!out.complete[q]&&
              out.sectors[q].projection_residual_upper>=.5*largest_uncertainty&&
              local::ZnRefineCutoffEffort(config.dmax,out.full_ranks[q],cap[q],oversampling[q],powers[q])){
            if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE"))std::fprintf(stderr,"[sam.zn_cutoff_refine] round=%zu q=%zu powers=%zu width=%zu\n",boundary_rounds+1,q,powers[q],cap[q]+oversampling[q]);
            solve(q,false);refine=true;
          }
          if(refine){++boundary_rounds;continue;}
        }
        if(complete_unresolved())continue;
        }
      }
    }
    out.truncation=std::move(choice.decision);range_cache.clear();break;
  }
  for(Size q=0;q<n;++q){
    const auto kept=out.truncation.retained_by_charge[q];auto& factor=out.sectors[q].factors;
    if(kept){
      CompactScalapackNativePrefix(s,factor.u,{inputs[q].shape[0],kept});
      CompactScalapackNativePrefix(s,factor.vh,{kept,inputs[q].shape[1]});
    }else{factor.u={};factor.vh={};}
  }
  const double elapsed=MPI_Wtime()-start;MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,comm);
  if(out.fallback_reason.empty())for(Size q=0;q<n;++q)
    if(out.complete[q]&&out.attempts[q]>1){out.fallback_reason="sector retry completed with full SVD";break;}
  return out;
}
} // namespace sam::platform::experimental
