#pragma once
#include "local/zn_partial_effort.h"
#include "local/zn_projected_core_limits.h"
#include "platform/bounded_transpose.h"
#include "platform/zn_boundary_certification.h"

namespace sam::platform::experimental {
inline void ValidateZnPrefixRetry(bool prefix,bool bounded) {
  if(prefix&&!bounded)
    throw std::invalid_argument("SAM_ZN_SVD_RETRY_PREFIX requires bounded retry");
}
inline void TraceZnBoundedProbe(const ScalapackNativeGemm& s,const char* family,Size q,Size trial,double delta){
  if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
    std::fprintf(stderr,"[sam.zn_bounded_probe] family=%s q=%zu trial=%zu delta=%.17g\n",family,q,trial,delta);
    std::fflush(stderr);
  }
}
struct ZnRetryMemory {
  Size resident=0,workspace=0;
  bool admitted=true,shape_admitted=true;
};
struct ZnRetryAdmission {
  std::optional<Size> cache_workspace;
  bool shape_admitted;
};
inline ZnRetryAdmission AgreeZnRetryHeadroom(MPI_Comm comm,const ZnRetryMemory& batch,
                                             const local::MemoryHeadroom& headroom) {
  const auto total=headroom.available_total_bytes.value_or(std::numeric_limits<Size>::max());
  const bool fits=batch.admitted&&batch.shape_admitted&&batch.resident<=headroom.available_resident_bytes&&
      batch.workspace<=headroom.available_workspace_bytes&&batch.resident<=total&&
      batch.workspace<=total-batch.resident;
  // Row caching may spend only the minimum slack after mandatory allocations.
  const std::uint64_t local_slack=fits?std::min(headroom.available_workspace_bytes-batch.workspace,
      total-batch.resident-batch.workspace):0;
  const std::uint64_t limits[]{fits?1U:0U,local_slack,batch.shape_admitted?1U:0U};
  std::uint64_t agreed[3]{};
  if(MPI_Allreduce(limits,agreed,3,MPI_UINT64_T,MPI_MIN,comm)!=MPI_SUCCESS)
    throw local::InternalFault("Zn bounded retry memory agreement failed");
  return {agreed[0]?std::optional<Size>(agreed[1]):std::nullopt,agreed[2]!=0};
}

inline ZnRetryMemory PlanZnRetryMemory(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,Size cap,Size width,Size workspace_limit,bool certify_cutoff,
    ZnProjectedCoreSettings projected_core) {
  using Op=NativeOrthogonalization;
  using local::CheckedAdd;
  using local::CheckedMultiply;
  const auto m=a.shape[0],n=a.shape[1];
  const auto tile=a.tile;
  projected_core=projected_core.Resolved(width,s.grid());
  bool group=false;std::array<Size,2> core_grid{};
  try{group=projected_core.Group(width,s.logical_size());core_grid=projected_core.CoreGrid(width,s.grid());}
  catch(const std::invalid_argument&){return {0,0,false,false};}
  if(!local::ZnRangeShapeFits(m,n,width,tile,s.grid())||
     !local::ZnProjectedCoreShapeFits(width,tile,group?core_grid:s.grid(),group))return {0,0,false,false};
  const auto qr_left=QueryNativeQrLqWorkspace(s,{m,width},tile,Op::kQr);
  const auto qr_right=QueryNativeQrLqWorkspace(s,{n,width},tile,Op::kQr);
  const auto lq=QueryNativeQrLqWorkspace(s,{width,n},tile,Op::kLq);
  const Size distributed_work=group&&!projected_core.ranks?QueryNativeDistributedSquareSvdWorkspace(s,width,tile):0;
  const auto subgroup=projected_core.ranks?QueryZnProjectedSubgroupMemory(s,width,cap,tile,projected_core,workspace_limit):
      ZnProjectedSubgroupMemory{};
  ZnRetryMemory plan;
  OwnerPhase(s.borrowed_communicator(),[&]{
    try{
      constexpr Size complex_bytes=sizeof(ScalapackComplex128);
      constexpr Size probes=32;
      const auto matrix=[&](Size rows,Size cols){
        return CheckedMultiply({std::max<Size>(1,s.LocalLayout({rows,cols},tile).storage_elements),complex_bytes});
      };
      const auto safety=s.safety_reserve_bytes();
      const auto orthogonal_workspace=std::max({qr_left,qr_right,lq});
      // Sum over the range, projected solve, and retained-factor allocations.
      // This also covers factors from earlier sectors in a grouped batch.
      plan.resident=CheckedAdd({
          matrix(m,width),matrix(n,width),matrix(width,n),matrix(width,width),
          matrix(width,cap),CheckedMultiply({2,matrix(m,cap)}),
          CheckedMultiply({2,matrix(cap,n)}),CheckedMultiply({width,sizeof(double)}),
          CheckedAdd({Size{16}<<10,CheckedMultiply({4,cap,sizeof(double)})}),
          matrix(n,probes),matrix(m,probes),matrix(width,probes)});
      const auto owner_metadata=group?0:CheckedMultiply({2,s.logical_size(),sizeof(int)});
      Size core_workspace=distributed_work;
      if(projected_core.ranks){
        plan.admitted=subgroup.admitted;
        plan.resident=CheckedAdd({plan.resident,subgroup.resident});
        core_workspace=subgroup.workspace;
      }else if(group){
        // The private triangular input and compact left prefix are charged
        // above. PZGESVD also allocates both full economy factors before
        // prefix compaction, all on this rank's original block-cyclic tile.
        plan.admitted=core_workspace<=workspace_limit;
        plan.resident=CheckedAdd({plan.resident,CheckedMultiply({2,matrix(width,width)}),matrix(cap,width)});
      }else if(!s.logical_rank()){
        const auto square=CheckedMultiply({width,width,complex_bytes});
        const auto lapack=QueryNativeSingletonSquareSvdWorkspace(width);
        plan.admitted=square<=workspace_limit&&lapack<=workspace_limit;
        plan.resident=CheckedAdd({plan.resident,CheckedMultiply({4,square}),
            CheckedMultiply({width,sizeof(double)}),ScalapackNativeGemm::MetadataResidentBytes(1)});
        core_workspace=CheckedAdd({square,lapack});
      }
      plan.admitted=plan.admitted&&orthogonal_workspace<=workspace_limit;
      plan.workspace=CheckedAdd({safety,std::max({orthogonal_workspace,
          CheckedAdd({owner_metadata,core_workspace}),CheckedMultiply({2,probes,sizeof(long double)})})});
      if(certify_cutoff){
        const auto largest=std::max({matrix(m,cap),matrix(n,cap),matrix(cap,cap)});
        plan.resident=CheckedAdd({plan.resident,CheckedMultiply({2,largest}),matrix(cap,cap)});
        plan.workspace=std::max(plan.workspace,CheckedAdd({safety,
            CheckedMultiply({2,largest/complex_bytes,sizeof(long double)}),CheckedMultiply({cap,sizeof(double)})}));
      }
    }catch(const std::overflow_error&){plan.admitted=false;}
  });
  return plan;
}

template<class Owns>
inline std::optional<Size> ZnRetryBatchHeadroom(const ScalapackNativeGemm& parent,
    const ScalapackNativeGemm& owner,const std::vector<NativeGemmMatrixView>& owner_inputs,
    const std::vector<bool>& complete,const std::vector<local::ZnBoundedRetryEffort>& next,
    const std::vector<PartialSvdRangeCache>& cache,Size round,Size workspace_limit,
    bool certify_cutoff,Owns owns,ZnProjectedCoreSettings projected_core) {
  const auto comm=parent.borrowed_communicator();
  ZnRetryMemory batch;
  OwnerPhase(comm,[&]{
    for(Size q=0;q<next.size();++q)if(!complete[q]&&owns(q)){
      const auto next_cap=next[q].cap;
      auto plan=PlanZnRetryMemory(owner,cache[q].oriented.data?cache[q].oriented:owner_inputs[q],next_cap,next_cap+next[q].extra,
          workspace_limit,certify_cutoff,projected_core);
      try{
        if(cache[q].oriented.data){
          const auto& a=owner_inputs[q];
          const auto matrix=[&](Size r,Size c){return local::CheckedMultiply({
              std::max<Size>(1,owner.LocalLayout({r,c},a.tile).storage_elements),sizeof(ScalapackComplex128)});};
          plan.resident=local::CheckedAdd({plan.resident,local::CheckedMultiply({Size{2},matrix(a.shape[0],next_cap)}),matrix(next_cap,a.shape[1])});
          const Size stripe=local::CheckedMultiply({Size{32},a.tile,
              bounded_transpose::Round(std::min({a.shape[0],a.shape[1],next_cap}),a.tile)});
          plan.workspace=std::max(plan.workspace,local::CheckedAdd({owner.safety_reserve_bytes(),std::min(stripe,workspace_limit)}));
        }
        batch.resident=local::CheckedAdd({batch.resident,plan.resident});
        batch.workspace=std::max(batch.workspace,plan.workspace);
      }catch(const std::overflow_error&){batch.admitted=false;}
      batch.admitted=batch.admitted&&plan.admitted;
      batch.shape_admitted=batch.shape_admitted&&plan.shape_admitted;
    }
  });
  if(certify_cutoff)try{
    batch.workspace=local::CheckedAdd({batch.workspace,
        ZnBoundaryMetadataBytes(next.size())});
  }catch(const std::overflow_error&){batch.admitted=false;}
  const auto admission=AgreeZnRetryHeadroom(comm,batch,owner.ledger()->available_headroom());
  if(!parent.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
    for(Size q=0;q<next.size();++q)if(!complete[q])
      std::fprintf(stderr,"[sam.zn_bounded_retry] round=%zu q=%zu cap=%zu width=%zu powers=%zu admitted=%d reason=%s\n",
          round,q,next[q].cap,next[q].cap+next[q].extra,next[q].powers,int(admission.cache_workspace.has_value()),
          admission.cache_workspace?"fits":admission.shape_admitted?"memory":"provider_shape");
    std::fflush(stderr);
  }
  return admission.cache_workspace;
}

template<class Fits>
inline bool AdmitZnRetryRange(MPI_Comm comm,const std::vector<bool>& complete,
    std::vector<PartialSvdRangeCache>& cache,bool allow_cold,Fits fits) {
  if(fits())return true;
  if(!allow_cold)return false;
  int local_cached=0,any_cached=0;
  for(Size q=0;q<cache.size();++q)if(!complete[q]&&cache[q].q.data){
    local_cached=1;cache[q].ClearRange();
  }
  if(MPI_Allreduce(&local_cached,&any_cached,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)
    throw local::InternalFault("Zn retry range release agreement failed");
  return any_cached&&fits();
}

template<class Owns>
inline bool PrepareZnBoundedRetry(const ScalapackNativeGemm& parent,
    const ScalapackNativeGemm& owner,const std::vector<NativeGemmMatrixView>& owner_inputs,
    const std::vector<Size>& rank,const std::vector<bool>& complete,std::vector<Size>& cap,
    std::vector<Size>& extra,std::vector<Size>& powers,std::vector<PartialSvd>& factors,
    std::vector<PartialSvdRangeCache>& cache,local::ZnBoundedRetryState& state,Size workspace_limit,
    bool certify_cutoff,Size& row_cache_workspace_limit,Owns owns,bool adaptive,
    bool unresolved_prefix_tail,ZnProjectedCoreSettings projected_core,bool continue_power=false) {
  using Stage=local::ZnBoundedRetryStage;
  auto stage=state.Next(adaptive,unresolved_prefix_tail,continue_power);
  const auto stage_name=[&]{
    switch(stage){
      case Stage::kPower:return "power";
      case Stage::kFinalPower:return "power";
      case Stage::kPrefix:return "prefix";
      case Stage::kWidth:return "width";
      case Stage::kNone:return "exhausted";
    }
    return "exhausted";
  };
  const bool trace=!parent.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE");
  const auto decline=[&](const char* reason){
    if(trace){
      std::fprintf(stderr,"[sam.zn_bounded_retry_declined] round=%zu stage=%s reason=%s prefix_tail=%d\n",
          state.rounds+1,stage_name(),reason,int(state.unresolved_prefix_tail));
      std::fflush(stderr);
    }
    return false;
  };
  if(stage==Stage::kNone)return decline("bounded_rounds_exhausted");
  std::vector<local::ZnBoundedRetryEffort> next,proposed;
  OwnerPhase(parent.borrowed_communicator(),[&]{next.resize(cap.size());proposed.resize(cap.size());});
  for(Size q=0;q<cap.size();++q)if(!complete[q])factors[q]={};
  bool carry_power_increase=false;
  const auto try_stage=[&]{
    Size growth=0;
    for(Size q=0;q<cap.size();++q)if(!complete[q]){
      const auto requested_power=carry_power_increase?
          local::ZnPlanBoundedRetry(Stage::kPower,rank[q],cap[q],extra[q],powers[q],true).powers:powers[q];
      proposed[q]=local::ZnPlanBoundedRetry(stage,rank[q],cap[q],extra[q],requested_power,adaptive);
      if(proposed[q].stage==Stage::kNone)return decline("shape_or_effort_limit");
      if(stage==Stage::kWidth){
        const auto change=proposed[q].extra-extra[q];
        growth=std::max(growth,change);
        if(change)cache[q].ClearRange();
      }else if(stage==Stage::kPrefix)growth=std::max(growth,proposed[q].cap-cap[q]);
    }
    if(stage!=Stage::kPower&&stage!=Stage::kFinalPower&&!growth)return decline("no_physical_growth");
    const auto candidate=[&](Size increment){
      next=proposed;
      for(Size q=0;q<cap.size();++q)if(!complete[q]){
        if(stage==Stage::kWidth)
          next[q].extra=extra[q]+std::min(increment,proposed[q].extra-extra[q]);
        if(stage==Stage::kPrefix){
          const auto change=std::min(increment,proposed[q].cap-cap[q]);
          next[q].cap=cap[q]+change;next[q].extra=extra[q]-change;
        }
      }
    };
    const auto measure=[&](Size increment){
      candidate(increment);
      const auto slack=ZnRetryBatchHeadroom(parent,owner,owner_inputs,complete,next,cache,
          state.rounds+1,workspace_limit,certify_cutoff,owns,projected_core);
      if(slack)row_cache_workspace_limit=*slack;
      return slack.has_value();
    };
    // Try reusing Q first. Only a declined same-width request may release it
    // and rerun the live admission for a cold rebuild at identical effort.
    const auto fits=[&](Size increment){
      const bool allow_cold=adaptive&&stage!=Stage::kWidth&&increment==growth;
      return AdmitZnRetryRange(parent.borrowed_communicator(),complete,cache,allow_cold,
                              [&]{return measure(increment);});
    };
    if(!adaptive||stage==Stage::kPower||stage==Stage::kFinalPower)return fits(growth);
    const auto route_start=[&](Size high){
      if(stage!=Stage::kWidth||!projected_core.group||projected_core.ranks)return Size{1};
      std::uint64_t first=1,agreed=1;
      const auto ranks=owner.logical_size();
      for(Size q=0;q<cap.size();++q)if(!complete[q]&&owns(q)){
        const auto width=cap[q]+extra[q];
        if(projected_core.automatic){
          first=std::max<std::uint64_t>(first,sam::resource::AutomaticCoreIntervalStart(
              width,high,proposed[q].extra-extra[q],ranks,projected_core.threads));
          continue;
        }
        if(width<ranks&&ranks-width<=high&&ranks-width<=proposed[q].extra-extra[q])
          first=std::max<std::uint64_t>(first,ranks-width);
      }
      if(MPI_Allreduce(&first,&agreed,1,MPI_UINT64_T,MPI_MAX,parent.borrowed_communicator())!=MPI_SUCCESS)
        throw local::InternalFault("Zn retry projected solver interval agreement failed");
      return static_cast<Size>(agreed);
    };
    const auto admitted=local::ZnAdmittedRetryGrowth(growth,fits,route_start);
    if(!admitted)return decline("no_admissible_growth");
    candidate(admitted);
    return true;
  };
  bool admitted=try_stage();
  if(!admitted&&adaptive&&stage==Stage::kPower){
    // A provider change on widening can fit even if the q-only plan cannot.
    // Preserve its requested power budget on the cold structural alternative.
    carry_power_increase=true;
    stage=Stage::kPrefix;
    admitted=try_stage();
  }
  if(!admitted){
    // A larger prefix at fixed width may require more memory than a wider
    // range retaining the old prefix. Evaluate that alternative independently.
    if(stage!=Stage::kPrefix)return false;
    stage=Stage::kWidth;
    if(!try_stage())return false;
  }
  for(Size q=0;q<cap.size();++q)if(!complete[q]){
    cap[q]=next[q].cap;
    extra[q]=next[q].extra;
    powers[q]=next[q].powers;
    if(trace)std::fprintf(stderr,"[sam.zn_bounded_retry_selected] round=%zu stage=%s q=%zu cap=%zu width=%zu powers=%zu prefix_tail=%d\n",
        state.rounds+1,stage_name(),q,cap[q],cap[q]+extra[q],powers[q],int(state.unresolved_prefix_tail));
  }
  if(trace)std::fflush(stderr);
  ++state.rounds;state.last=stage;
  return true;
}
} // namespace sam::platform::experimental
