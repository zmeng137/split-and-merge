#ifndef SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_SELECTOR_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_SELECTOR_H_
#include "native_production_cost.h"
namespace sam::mpo_measurement::production_cost {
struct Forecast {
  Key key{};
  Dimensions outer{};
  std::optional<Work> work;
  std::optional<Prediction> prediction;
  const char* reason="uncovered_shape";
  S prior_sites=0;
};
inline Forecast Evaluate(Session& model,Forecast f){
  if(!f.work)return f;
  if(f.key.back()==static_cast<S>(FactorMode::unresolved)){f.reason="factor_admission_pending";return f;}
  auto& work=*f.work;work.FactorMode(f.key.back()==static_cast<S>(FactorMode::cached));
  if(const auto* h=model.Find(f.key)){
    f.prior_sites=h->sites;
    try{f.prediction=h->Estimate(work,f.outer);}
    catch(const std::overflow_error&){f.reason="counter_capacity";return f;}
    const auto missing=h->CoverageReason(work,f.outer);
    f.reason=f.prediction?"geometric_reference":missing?missing:"uncertainty_or_zero_work";
  }else f.reason="cold_identity";
  return f;
}
inline void BeginForecast(Session& model,const Forecast& f){
  if(f.work){
    model.Begin(f.key,*f.work,f.outer,f.prediction,f.reason);
    model.last.planner_prior_sites=f.prior_sites;
  }else model.Invalid(f.reason);
}
inline bool SameOwnership(const lane_partition::Intervals& a,const lane_partition::Intervals& b){
  return a.size()==b.size()&&std::equal(a.begin(),a.end(),b.begin(),[](const auto& x,const auto& y){
    return x.right_charge==y.right_charge&&x.first==y.first&&x.width==y.width;
  });
}
// The same selector executes in the resident product and the deterministic
// host control. Only the physical admission, rank MAX and shape descriptors
// depend on the running team. A MAX over the last word identifies globally
// distinct ownership even when this rank's interval happens to stay put.
template<class Describe,class Reserve,class Admit,class Reduce>
void SelectPartition(Session& model,lane_partition::Intervals& owned,S tile,S& peak,
    Describe describe,Reserve reserve,Admit admit,Reduce reduce){
  const double unknown=std::numeric_limits<double>::infinity();
  const auto score=[&](const Forecast& f,bool changed){
    std::array<double,4> values{unknown,unknown,0.,double(changed)};
    if(f.prediction)values={f.prediction->kernel,f.prediction->outer,f.prediction->uncertainty,double(changed)};
    reduce(values);return values;
  };
  auto reference=Evaluate(model,describe(owned));
  const auto baseline=score(reference,false);
  if(!std::isfinite(baseline[0])){
    if(reference.prediction)reference.reason="peer_uncovered";
    reference.prediction.reset();BeginForecast(model,reference);return;
  }
  const double reference_seconds=baseline[0]+baseline[1];
  double best=reference_seconds;
  auto chosen=reference;
  lane_partition::Intervals winner;
  S scored=1,selected_step=tile,selected_peak=peak;
  if(reserve()){
    const std::array<S,2> cuts{1+(tile-1)/2,tile<=std::numeric_limits<S>::max()/2?tile*2:tile};
    for(S step:cuts)if(step!=tile){
      lane_partition::Intervals part;
      if(!admit(step,part))continue;
      auto trial=Evaluate(model,describe(part));
      const auto candidate=score(trial,!SameOwnership(owned,part));
      const double seconds=candidate[0]+candidate[1];
      if(!candidate[3]||!std::isfinite(seconds))continue;
      ++scored;
      if(seconds<best&&Session::Prefer(reference_seconds,seconds,std::max(candidate[2],baseline[2]))){
        chosen=std::move(trial);winner=std::move(part);best=seconds;selected_step=step;selected_peak=peak;
      }
    }
  }else chosen.reason="planner_headroom";
  if(selected_step!=tile){owned=std::move(winner);chosen.reason="measured_partition";}
  peak=selected_peak;BeginForecast(model,chosen);
  model.last.selected_cut_step=selected_step;model.last.candidates_scored=scored;
  model.last.geometric_critical=reference_seconds;model.last.chosen_critical=best;
}
}
#endif
