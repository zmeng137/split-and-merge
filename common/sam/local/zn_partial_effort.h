#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sam::local {
struct ZnPartialEffortPolicy {
  bool early_exit = false;
  bool compact_width = false;
  bool boundary_refine = false;
  bool bounded_retry = false;
  bool thin_direct = false;
  bool retry_prefix = false; // planning mirror; the checked policy still owns admission
};
inline ZnPartialEffortPolicy ZnDefaultPartialEffort(std::size_t chi) {
  // Small complete trajectories did not benefit; enable the measured large-chi
  // improvement conservatively. Explicit switches can override either choice.
  return {chi >= 4096, false, false, false, true};
}
inline std::size_t ZnLegacyPrefixCap(std::size_t chi, std::size_t rank) {
  return std::min(rank, std::max<std::size_t>(32, chi / 4 + (chi % 4 != 0)));
}
inline std::size_t ZnInitialPrefixCap(std::size_t chi, std::size_t rank,
                                    std::size_t active, bool compact) {
  if (!chi || !active) throw std::invalid_argument("invalid Zn effort dimensions");
  const auto legacy = ZnLegacyPrefixCap(chi, rank);
  const auto share = chi / active + (chi % active != 0);
  if (!compact || share >= legacy) return legacy;
  // Only a proposal: the global selector and missing-spectrum check decide
  // the actual per-charge ranks. Uneven spectra expand back to the old width.
  return share + std::min(legacy - share, std::max<std::size_t>(16, share / 4));
}
inline std::size_t ZnInitialOversampling(std::size_t cap, std::size_t legacy) {
  return cap < legacy ? std::max<std::size_t>(32, cap / 2) : cap;
}
struct ZnPrefixEffort {
  std::size_t cap=0,extra=0,baseline=0;
};
// Performance eligibility, not an accuracy threshold. Medium matrices can
// have a much smaller projected core; keep tiny factorizations complete.
// Seed and retry admission share this floor so a legal medium candidate is
// not silently forced complete at the next retry.
inline constexpr std::size_t kZnPartialMinimumRank=512;
inline bool ZnPartialWidthAdmitted(std::size_t rank,std::size_t cap,std::size_t extra,
                                   bool adaptive_width=false) {
  const auto half=rank/2;
  return rank>=kZnPartialMinimumRank&&cap>0&&cap<half&&extra<half-cap&&
         (adaptive_width||(cap<=8192&&extra<=8192-cap));
}
// A cost choice only: a balanced share of chi is not a bound on a charge's
// actual retained rank. For thin matrices, avoid a deliberately shrunken
// random seed when even a quarter-padded share crosses the existing partial
// crossover. Complete SVD still feeds the same global tolerance selector.
// Near-square matrices and admitted small shares keep their random path.
inline bool ZnPreferThinComplete(std::size_t m,std::size_t n,std::size_t chi,
    std::size_t active,double tol) {
  if(!chi||!active||!std::isfinite(tol)||tol<0||tol>=1)
    throw std::invalid_argument("invalid Zn thin-complete policy input");
  const auto rank=std::min(m,n);
  if(tol==0||rank<kZnPartialMinimumRank||std::max(m,n)/rank<4)return false;
  const auto share=chi/active+(chi%active!=0);
  const auto extra=std::max<std::size_t>(32,share/4+(share%4!=0));
  // A projected-core implementation limit alone must not force a large thin
  // input to complete SVD. Only the geometric half-rank crossover applies.
  const auto half=rank/2;
  return share>=half||extra>=half-share;
}
class ZnCompleteRetryRefused : public std::runtime_error {
 public:
  ZnCompleteRetryRefused() : std::runtime_error("unresolved Zn split: refusing complete SVD retry") {}
};

enum class ZnBoundedRetryStage { kNone,kPower,kWidth,kPrefix,kFinalPower };
struct ZnBoundedRetryState {
  std::size_t rounds=0;
  ZnBoundedRetryStage last=ZnBoundedRetryStage::kNone;
  bool unresolved_prefix_tail=false;

  ZnBoundedRetryStage Next(bool adaptive,bool prefix_tail,bool continue_power=false) {
    // Retain the certificate diagnosis for the trace. The ordered policy
    // also tries the longer prefix after selector and retained-vector failures.
    unresolved_prefix_tail|=prefix_tail;
    switch(last){
      case ZnBoundedRetryStage::kNone: return ZnBoundedRetryStage::kPower;
      case ZnBoundedRetryStage::kPower: return adaptive?
          ZnBoundedRetryStage::kPrefix:ZnBoundedRetryStage::kWidth;
      case ZnBoundedRetryStage::kPrefix: return ZnBoundedRetryStage::kWidth;
      case ZnBoundedRetryStage::kWidth:
      case ZnBoundedRetryStage::kFinalPower:
        return continue_power?ZnBoundedRetryStage::kFinalPower:ZnBoundedRetryStage::kNone;
    }
    return ZnBoundedRetryStage::kNone;
  }
};
struct ZnBoundedRetryEffort {
  ZnBoundedRetryStage stage=ZnBoundedRetryStage::kNone;
  std::size_t extra=0,powers=0,cap=0;
};
inline ZnBoundedRetryEffort ZnPlanBoundedRetry(ZnBoundedRetryStage stage,
    std::size_t rank,std::size_t cap,std::size_t extra,std::size_t powers,
    bool adaptive=false) {
  if(!ZnPartialWidthAdmitted(rank,cap,extra,adaptive)||!extra||!powers)return {};
  if(stage==ZnBoundedRetryStage::kPower||stage==ZnBoundedRetryStage::kFinalPower){
    if(stage==ZnBoundedRetryStage::kFinalPower){
      if(powers>=16)return {};
      return {stage,extra,std::min<std::size_t>(16,2*powers),cap};
    }
    // Continue the existing range for another full initial power budget.
    const auto increase=powers;
    if(increase>std::numeric_limits<std::size_t>::max()-powers)return {};
    return {ZnBoundedRetryStage::kPower,extra,powers+increase,cap};
  }
  const auto width=cap+extra;
  const auto increase=width/5+(width%5!=0);
  if(stage==ZnBoundedRetryStage::kPrefix&&adaptive){
    // Preserve the range and at least half the previous oversampling.
    const auto growth=std::min(increase,extra/2);
    return {stage,extra-growth,powers,cap+growth};
  }
  if(stage==ZnBoundedRetryStage::kWidth){
    const auto growth=adaptive?std::min(increase,rank/2-1-width):increase;
    if(ZnPartialWidthAdmitted(rank,cap,extra+growth,adaptive))
      return {stage,extra+growth,powers,cap};
  }
  return {};
}
// Source-compatible two-round planner for callers that do not retain a
// per-cut state. The adaptive production loop records its actual last stage.
inline ZnBoundedRetryEffort ZnPlanBoundedRetry(std::size_t rounds,std::size_t rank,
    std::size_t cap,std::size_t extra,std::size_t powers,bool prefix_tail=false) {
  if(rounds>1)return {};
  ZnBoundedRetryState state;
  if(rounds)state.last=ZnBoundedRetryStage::kPower;
  return ZnPlanBoundedRetry(state.Next(prefix_tail,prefix_tail),rank,cap,extra,powers,prefix_tail);
}
// Probe the nominal request first. On rejection, find an admitted positive
// increment against the same collective ledger. Zero means no retry fits.
template<class Fits,class RouteStart>
inline std::size_t ZnAdmittedRetryGrowth(std::size_t proposed,Fits fits,RouteStart route_start) {
  if(!proposed||fits(proposed))return proposed;
  // A group solver can become legal at width==group_size. Its storage need
  // need not increase monotonically across that provider switch. Search each
  // fixed-provider interval from the widest down.
  for(std::size_t high=proposed-1;high;){
    auto low=route_start(high);
    if(!low||low>high)throw std::logic_error("invalid Zn retry provider interval");
    if(!fits(low)){high=low-1;continue;}
    while(high>low){
      const auto mid=low+(high-low+1)/2;
      if(fits(mid))low=mid;else high=mid-1;
    }
    return low;
  }
  return 0;
}
template<class Fits>
inline std::size_t ZnAdmittedRetryGrowth(std::size_t proposed,Fits fits) {
  return ZnAdmittedRetryGrowth(proposed,fits,[](std::size_t){return std::size_t{1};});
}
inline double ZnBoundedRetryProbeFailure(std::size_t active,std::size_t trial) {
  if(!active||!trial)throw std::invalid_argument("invalid Zn probe trial");
  // Each of the two probe families gets half the cut budget. The conditional
  // failure allowances sum by 1/(k(k+1))=1/k-1/(k+1), over all trials.
  const auto k=static_cast<double>(trial);
  return 0.5e-12/static_cast<double>(active)/k/(k+1);
}
inline ZnPrefixEffort ZnPlanPrefixEffort(std::size_t chi,std::size_t rank,
    std::size_t active,bool compact,double tol) {
  const auto legacy=ZnLegacyPrefixCap(chi,rank);
  const auto proposal=ZnInitialPrefixCap(chi,rank,active,compact);
  const auto padding=ZnInitialOversampling(proposal,legacy);
  if(tol==0)return {proposal,padding,legacy};
  if(!std::isfinite(tol)||tol<0||tol>=1)
    throw std::invalid_argument("invalid Zn effort tolerance");
  // Keep admitted legacy proposals, including their compact-width padding.
  // Only an oversized seed is reduced: half the legal equal-padded cap leaves
  // one width doubling before the existing half-rank/8192 crossover. This is
  // derived from matrix dimensions and the existing core limit, not a model.
  const auto cap=std::min(proposal,chi);
  if(ZnPartialWidthAdmitted(rank,cap,padding))return {cap,padding,cap};
  const auto legal=std::min<std::size_t>(4096,rank/2?(rank/2-1)/2:0);
  const auto bounded=std::min({cap,rank,legal/2});
  return {bounded,bounded,bounded};
}
inline bool ZnPrefixEffortAdmitted(std::size_t rank,std::size_t baseline,
    std::size_t cap,std::size_t extra,double tol,bool admitted_adaptive_retry=false) {
  if(admitted_adaptive_retry)return ZnPartialWidthAdmitted(rank,cap,extra,true);
  if(tol==0)return rank>=kZnPartialMinimumRank&&baseline<=4096&&2*baseline<rank/2&&
      cap+extra<rank/2&&cap+extra<=8192;
  return ZnPartialWidthAdmitted(rank,cap,extra);
}
struct ZnInitialSvdWork {
  ZnPrefixEffort prefix;
  std::size_t powers=0;
  bool partial=false;
};
// One numerical descriptor for the launch/grid planners and both solvers.
// No certificate, chi, tolerance or retry rule is changed by resource scoring.
inline ZnInitialSvdWork ZnPlanInitialSvdWork(std::size_t m,std::size_t n,
    std::size_t chi,std::size_t active,double tol,const ZnPartialEffortPolicy& policy,
    bool force_complete=false){
  const auto rank=std::min(m,n);
  const auto prefix=ZnPlanPrefixEffort(chi,rank,std::max<std::size_t>(1,active),policy.compact_width,tol);
  const bool partial=!force_complete&&ZnPrefixEffortAdmitted(rank,prefix.baseline,prefix.cap,prefix.extra,tol)&&
      !(policy.thin_direct&&!policy.retry_prefix&&rank&&ZnPreferThinComplete(m,n,chi,active,tol));
  return {prefix,policy.early_exit?std::size_t{2}:std::size_t{8},partial};
}
inline std::size_t ZnNextWarmupPower(std::size_t powers) {
  return powers < 4 ? 4 : 8;
}
// A conservative failed early probe first reaches the old effort. It never
// consumes the three original full-effort attempts, nor weakens acceptance.
inline bool ZnPrepareBoundaryRefinement(std::size_t legacy, std::size_t& cap,
                                       std::size_t& extra, std::size_t& powers) {
  if (powers < 8) { powers = ZnNextWarmupPower(powers); return true; }
  if (cap < legacy) { cap = legacy; extra = cap; return true; }
  return false;
}
// At most two extra collective refinement rounds are scheduled by the caller.
// Keep all acceptance tests unchanged. The first round reuses the old range;
// a wider second round is allowed only within the existing projected-core and
// partial/full dimension limits. Returning false never means acceptance.
inline bool ZnRefineCutoffEffort(std::size_t chi,std::size_t rank,
                                std::size_t& cap,std::size_t& extra,std::size_t& powers) {
  if(powers<12){powers=12;return true;}
  if(cap>4096||extra>4096||cap>=chi)return false;
  const auto next=std::min(chi,2*cap),padding=std::max(next,2*extra);
  if(next+padding>8192||next+padding>=rank/2)return false;
  cap=next;extra=padding;return true;
}
inline bool ZnRefinePartialEffort(std::size_t chi, std::size_t legacy,
                                 std::size_t kept, bool insufficient,
                                 std::size_t full_attempts, std::size_t& cap,
                                 std::size_t& extra, std::size_t& powers) {
  if (cap < legacy && ((insufficient && kept >= cap) || powers >= 8)) {
    cap = legacy; extra = cap; return false;
  }
  if (powers < 8) { powers = ZnNextWarmupPower(powers); return false; }
  if (full_attempts >= 3) return true;
  if (insufficient) {
    cap = cap >= chi - std::min(cap, chi) ? chi : 2 * cap;
    if (extra > std::numeric_limits<std::size_t>::max() / 2)
      throw std::overflow_error("Zn oversampling overflow");
    extra = std::max(2 * extra, cap);
  } else powers += 4;
  return false;
}
// Width growth is progress toward a tolerance target, not a failed numerical
// convergence attempt. Reset only that width's bounded convergence budget;
// never reintroduce the chi/4 seed on the positive-tolerance route.
inline bool ZnRefineToleranceEffort(std::size_t chi,std::size_t rank,
    std::size_t kept,bool insufficient,std::size_t& full_attempts,
    std::size_t& cap,std::size_t& extra,std::size_t& powers) {
  const auto grow=[&]{
    const auto next=cap>=chi-std::min(cap,chi)?chi:2*cap;
    if(next<=cap||!ZnPartialWidthAdmitted(rank,next,next))return false;
    cap=next;extra=next;full_attempts=0;return true;
  };
  if(insufficient&&kept>=cap&&cap<chi){
    if(grow())return false;
    return true; // Admitted randomized/full crossover, not tolerance success.
  }
  if(powers<8){powers=ZnNextWarmupPower(powers);return false;}
  if(insufficient&&cap<chi&&grow())return false;
  if(full_attempts>=3)return true;
  powers+=4;return false;
}
} // namespace sam::local
