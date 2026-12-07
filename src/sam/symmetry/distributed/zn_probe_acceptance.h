#pragma once
#include "symmetry/distributed/zn_residual_probe.h"
#include "symmetry/zn_truncation.h"
#include "symmetry/zn_svd_accuracy_policy.h"
#include "symmetry/zn_certificate_schedule.h"

namespace sam::platform::experimental {
struct ZnProbeAcceptance {
  bool accepted=false;
  long double normalized_residual=0,normalized_upper=0,distance_bound=2;
  double seconds=0,delta=0;
};

// All attempts, including later cuts in this process, use a fresh domain.
// The stated failure budget below remains per cut, not per trajectory.
inline std::uint64_t NextZnProbeDomain(const ScalapackNativeGemm& parent) {
  static std::uint64_t root_serial=0;
  std::uint64_t identity[2]{};
  if(!parent.logical_rank()) {
    int world_rank=0;
    if(MPI_Comm_rank(MPI_COMM_WORLD,&world_rank)==MPI_SUCCESS) {
      identity[0]=static_cast<std::uint64_t>(world_rank);
      identity[1]=++root_serial;
    }
  }
  if(MPI_Bcast(identity,2,MPI_UINT64_T,0,parent.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("residual probe domain broadcast failed");
  if(!identity[1])throw local::NumericalFailure("residual probe domain exhausted");
  return ZnResidualProbeSeed(0x9bd8d8c8e6d2b785ULL,identity[1],identity[0]);
}

// Compare normalized tensors for the same block-diagonal cut. A physical
// state interpretation requires isometric left and right MPS environments.
template<class Owns>
inline ZnProbeAcceptance CheckZnProbeCandidate(
    const ScalapackNativeGemm& parent,const ScalapackNativeGemm& owner,
    const std::vector<NativeGemmMatrixView>& inputs,
    const std::vector<PartialSvd>& sectors,const local::ZnTruncationDecision& decision,
    const local::ZnTruncationConfig& config,double distance_limit,Size trial,Owns owns) {
  const auto comm=parent.borrowed_communicator();
  const double begin=MPI_Wtime();
  constexpr Size samples=1024;
  if(!trial||!local::ValidZnSvdDistanceLimit(distance_limit))
    throw std::invalid_argument("invalid residual probe acceptance policy");
  ZnProbeAcceptance out;
  const auto domain=NextZnProbeDomain(parent);
  out.delta=.5e-12/(static_cast<double>(trial)*(static_cast<double>(trial)+1));
  // Preserve the old domain reservation, so later complex certificates
  // use the same independent seeds and unchanged per-attempt failure budgets.
  if(local::ZnSkipPhysicalProbe(decision,config,distance_limit)){
    if(!parent.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_residual_probe_schedule] trial=%zu scheduled=skip accepted=0 reason=cap_tail_hint tail_hint=%.17g limit=%.9g delta=%.17g domain=%llu\n",
          trial,decision.relative_discarded_weight,distance_limit,out.delta,
          static_cast<unsigned long long>(domain));
      std::fflush(stderr);
    }
    return out;
  }
  long double local_square=0,local_roundoff=0,local_terms=0,local_weight=0,global[4]{};
  int failed=0;
  try {
    for(Size q=0;q<inputs.size();++q)if(owns(q)&&inputs[q].shape[0]&&inputs[q].shape[1]){
      const auto seed=ZnResidualProbeSeed(domain,trial,q);
      const auto probe=ZnMeasureResidualProbe(owner,inputs[q],sectors[q].factors,
          decision.retained_by_charge[q],sectors[q].total_weight,seed,samples,256);
      if(!owner.logical_rank()){
        local_square+=probe.rms*probe.rms;
        local_roundoff+=probe.roundoff_rms*probe.roundoff_rms;
        local_weight+=sectors[q].total_weight;
        local_terms+=8*static_cast<long double>(inputs[q].shape[0])*inputs[q].shape[1];
        if(std::getenv("SAM_ZN_PARTIAL_TRACE"))
          std::fprintf(stderr,"[sam.zn_residual_probe_sector] trial=%zu q=%zu samples=%zu rms=%.18Lg roundoff_rms=%.18Lg seconds=%.9g seed=%llu\n",
              trial,q,samples,probe.rms,probe.roundoff_rms,probe.seconds,
              static_cast<unsigned long long>(seed));
      }
    }
  } catch(const std::exception& e){
    std::fprintf(stderr,"RESIDUAL_PROBE_FAILURE %s\n",e.what());failed=1;
  }
  int any=0;
  if(MPI_Allreduce(&failed,&any,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS||any)
    throw local::NumericalFailure("collective residual probe failed");
  const long double local_values[]{local_square,local_roundoff,local_terms,local_weight};
  if(MPI_Allreduce(local_values,global,4,MPI_LONG_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)
    throw local::InternalFault("residual probe aggregation failed");
  const long double terms=32+parent.logical_size()+global[2];
  const long double eps=terms*std::numeric_limits<long double>::epsilon();
  if(!std::isfinite(eps)||eps>=.01L||!std::isfinite(global[3])||global[3]<=0)
    throw local::NumericalFailure("residual probe input norm unresolved");
  const long double norm_lower=std::sqrt(global[3]/(1+eps/(1-eps)));
  const long double aggregate_gamma=local::ZnResidualProbeGamma(
      8*static_cast<long double>(inputs.size())+parent.logical_size()+64,
      std::numeric_limits<long double>::epsilon()/2);
  out.normalized_residual=std::sqrt(global[0])/norm_lower;
  out.normalized_upper=std::nextafter(local::ZnResidualProbeFrobeniusUpper(
      std::sqrt(global[0]),std::sqrt(global[1]),samples,out.delta)/norm_lower*
      (1+aggregate_gamma)*(1+64*std::numeric_limits<long double>::epsilon()),
      std::numeric_limits<long double>::infinity());
  const long double rho=out.normalized_upper;
  const long double reference=std::max(rho,std::sqrt(static_cast<long double>(config.trunc_tol)));
  const bool bounded=std::isfinite(rho)&&rho>=0&&reference<1;
  if(bounded)
    out.distance_bound=local::ZnResidualProbeStateDistance(rho,config.trunc_tol);
  // Preserve the selector and physical tolerance. Below the hard rank cap,
  // require the candidate's measured error to meet the physical tolerance.
  const bool physical=decision.retained_rank==std::min(config.dmax,decision.full_rank)||
      (config.trunc_tol>0&&rho*rho<=config.trunc_tol);
  out.accepted=bounded&&physical&&!decision.tolerance_uncertain&&
      decision.retained_rank<=config.dmax&&out.distance_bound<=distance_limit;
  const double elapsed=MPI_Wtime()-begin;
  if(MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,comm)!=MPI_SUCCESS)
    throw local::InternalFault("residual probe timing failed");
  if(!parent.logical_rank()){
    std::fprintf(stderr,"[sam.zn_residual_probe] trial=%zu samples=%zu delta=%.17g normalized_residual=%.18Lg normalized_upper=%.18Lg distance_bound=%.18Lg limit=%.9g retained=%zu physical_resolved=%d accepted=%d seconds=%.9g model=fp64_complex_gaussian\n",
        trial,samples,out.delta,out.normalized_residual,out.normalized_upper,out.distance_bound,
        distance_limit,decision.retained_rank,int(physical&&!decision.tolerance_uncertain),int(out.accepted),out.seconds);
    std::fflush(stderr);
  }
  return out;
}
} // namespace sam::platform::experimental
