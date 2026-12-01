#ifndef SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_COST_H_
#define SAM_MPO_MEASUREMENT_NATIVE_PRODUCTION_COST_H_
#include "native_production_shapes.h"
#include <optional>
namespace sam::mpo_measurement::production_cost {
enum class FactorMode:S {streaming,cached,unresolved};
using Key=std::array<S,14>; // last field identifies the actual whole-column reader path
struct Traffic {
  S kernel_sent=0,factor_sent=0,stage_sent=0,publish_sent=0;
};
struct Prediction {
  double kernel=0,outer=0,uncertainty=0;
  double Seconds()const{return kernel+outer;}
};
struct Result {
  const char* reason="no_model";
  std::optional<Prediction> prediction;
  std::optional<double> geometric_critical,chosen_critical;
  double kernel_seconds=0,outer_seconds=0;
  S predicted_publication_wire=0,candidates_scored=0;
  S planner_prior_sites=0,selected_cut_step=0,factor_loads=0,factor_hits=0,factor_route_sent=0,factor_head_sent=0;
  FactorMode planned_mode=FactorMode::unresolved,actual_mode=FactorMode::unresolved;
  std::array<Bounds,3> shapes{};
  std::array<S,3> physical_calls{};
  S observations=0,previous_sites=0,sites=0,route_calls=0,route_entries=0,factor_uses=0;
  unsigned fit_rank=0;
  bool closed=false,kernel_observed=false,outer_observed=false;
  Traffic wire;
};
struct Limits {
  std::array<S,6> low{},high{};
  static std::array<S,6> Values(const Work& w){
    return {w.route_entries,w.route_calls,w.load_entries,w.loads,w.publication_entries,
      CheckedAdd(w.features[0][2],CheckedAdd(w.features[1][2],w.features[2][2]))};
  }
  void Add(const Work& w,bool first){
    const auto x=Values(w);
    for(S i=0;i<x.size();++i){low[i]=first?x[i]:std::min(low[i],x[i]);high[i]=std::max(high[i],x[i]);}
  }
  bool Contains(const Work& w)const{
    const auto x=Values(w);
    for(S i=0;i<x.size();++i)if(x[i]<low[i]||x[i]>high[i])return false;
    return true;
  }
};
struct History {
  Key key{};S sites=0;
  lane_model::Moments moments;
  lane_model::Law fit;
  std::array<Bounds,3> dimensions{},geometry{};
  std::array<lane_model::Range,3> per_call{};
  Limits loads;
  Work previous;
  Dimensions outer_shape{};
  Traffic wire;
  double residual_seconds=0,network_seconds=0,outer_seconds=0,publication_seconds=0,relative_error=0;
  S repetition_checks=0;
  double repetition_error=0;
  void Learn(const Work& w,const lane_model::Moments& sample,double wall,Dimensions outer){
    moments.Add(sample);fit=lane_model::Fit(moments);
    for(S f=0;f<3;++f)if(w.dimensions[f].high[0]){
      for(S i=0;i<2;++i){
        per_call[f].low[i]=dimensions[f].low[0]?std::min(per_call[f].low[i],w.per_call[f].low[i]):w.per_call[f].low[i];
        per_call[f].high[i]=std::max(per_call[f].high[i],w.per_call[f].high[i]);
      }
      dimensions[f].Add(w.dimensions[f].low);dimensions[f].Add(w.dimensions[f].high);
      geometry[f].Add(w.geometry[f].low);geometry[f].Add(w.geometry[f].high);
    }
    loads.Add(w,!sites);++sites;previous=w;outer_shape=outer;
    residual_seconds=std::max(0.,wall-sample.data[14]-sample.data[15]);
  }
  const char* CoverageReason(const Work& w,Dimensions outer,bool holdout=false)const{
    if(!sites||!fit.supported())return "insufficient_fit";
    if(outer!=outer_shape)return "outer_shape_changed";
    for(S f=0;f<3;++f){
      if(!dimensions[f].Contains(w.dimensions[f]))return "primitive_shape_uncovered";
      if(!geometry[f].Contains(w.geometry[f]))return "primitive_geometry_uncovered";
      if(w.features[f][2])for(S i=0;i<2;++i)
        if(w.per_call[f].low[i]<per_call[f].low[i]||w.per_call[f].high[i]>per_call[f].high[i])
          return "per_call_work_uncovered";
    }
    if(!loads.Contains(w)&&!holdout){
      if(sites<2||!repetition_checks)return "repetition_not_validated";
      if(repetition_error>=.25)return "repetition_uncertain";
      const auto candidate=Limits::Values(w);
      for(S i=0;i<candidate.size();++i)
        if((candidate[i]&&!loads.high[i])||lane_model::Exact(candidate[i])>2.*lane_model::Exact(loads.high[i]))
          return "repetition_range_uncovered";
    }
    return nullptr;
  }
  std::optional<Prediction> Estimate(const Work& w,Dimensions outer,bool holdout=false)const{
    if(CoverageReason(w,outer,holdout))return {};
    Dimensions total{};
    for(S f=0;f<3;++f){
      if(!dimensions[f].Contains(w.dimensions[f])||!geometry[f].Contains(w.geometry[f]))return {};
      if(w.features[f][2])for(S i=0;i<2;++i)
        if(w.per_call[f].low[i]<per_call[f].low[i]||w.per_call[f].high[i]>per_call[f].high[i])return {};
      for(S i=0;i<3;++i)total[i]=CheckedAdd(total[i],w.features[f][i]);
    }
    if(!total[2]||!moments.data[13]||!moments.data[9])return {};
    double library=0;
    for(S i=0;i<3;++i)library+=fit.coefficients[i]*lane_model::Exact(total[i]);
    const auto ref=Limits::Values(previous),candidate=Limits::Values(w);
    double residual_scale=0;
    for(S i:{S{0},S{1},S{2},S{3},S{5}}){
      if(candidate[i]&&!ref[i])return {};
      if(ref[i])residual_scale=std::max(residual_scale,lane_model::Exact(candidate[i])/lane_model::Exact(ref[i]));
    }
    const double protocol=moments.data[15]*(lane_model::Exact(total[2])/moments.data[13]);
    // Replication is shared. Publication has one payload per parent output,
    // but a different slice can concentrate more entries on this sending rank.
    if(candidate[4]&&!ref[4])return {};
    if(!wire.publish_sent&&w.publication_wire)return {};
    double pub_scale=ref[4]?std::max(1.,lane_model::Exact(candidate[4])/lane_model::Exact(ref[4])):1.;
    if(wire.publish_sent)pub_scale=std::max(pub_scale,lane_model::Exact(w.publication_wire)/lane_model::Exact(wire.publish_sent));
    // Explicit kernel routing and physical input are disjoint byte counters.
    // Weight their projected volume by their actual past wire traffic. The
    // latency floor prevents a fragmented schedule winning on bytes alone.
    const double last_wire=lane_model::Exact(CheckedAdd(wire.kernel_sent,wire.factor_sent));
    const double routed=ref[0]?lane_model::Exact(wire.kernel_sent)*(lane_model::Exact(candidate[0])/lane_model::Exact(ref[0])):0.;
    const double factors=ref[2]?lane_model::Exact(wire.factor_sent)*(lane_model::Exact(candidate[2])/lane_model::Exact(ref[2])):0.;
    const double net_scale=last_wire?std::max((routed+factors)/last_wire,ref[1]?
        lane_model::Exact(candidate[1])/lane_model::Exact(ref[1]):0.):residual_scale;
    Prediction p{library+protocol+(residual_seconds-network_seconds)*residual_scale+network_seconds*net_scale,
      outer_seconds-publication_seconds+publication_seconds*pub_scale,
      std::max(relative_error,std::sqrt(fit.rss/moments.data[9]))};
    if(!std::isfinite(p.Seconds())||!(p.kernel>0)||!std::isfinite(p.uncertainty)||(!holdout&&p.uncertainty>=0.5))return {};
    return p;
  }
};
// Bound to one authenticated resident team, backend and observed thread count.
// Each rank learns from its own library timings. A cross-rank MAX is used
// solely for selecting the critical path, never to sum duplicate GEMM samples.
class Session {
  const void* parent_;
  std::array<History,6> history_{};
  S next_=0;
  lane_model::Moments sample_;
  Work measured_,planned_;
  Dimensions outer_{};
  History* entry_=nullptr;
  Key key_{};
  bool recording_=false;
  std::optional<Prediction> holdout_;
 public:
  const S threads;
  Result last;
  explicit Session(const void* parent,S actual_threads):parent_(parent),threads(actual_threads){
    if(!parent||!threads)throw std::invalid_argument("missing production model identity");
  }
  bool Attached(const void* parent)const{return parent_==parent;}
  bool Recording()const{return recording_;}
  void Reset(){recording_=false;entry_=nullptr;holdout_.reset();last={};}
  const History* Find(const Key& key)const{
    for(const auto& h:history_)if(h.sites&&h.key==key)return &h;
    return nullptr;
  }
  static bool Prefer(double reference,double candidate,double uncertainty){
    return std::isfinite(reference)&&std::isfinite(candidate)&&reference>0&&
      candidate<reference*(1.-std::max(.02,2*uncertainty));
  }
  void Begin(const Key& key,const Work& planned,Dimensions outer,std::optional<Prediction> pred,const char* reason){
    Reset();last.reason=reason;last.prediction=pred;planned_=planned;outer_=outer;key_=key;
    last.planned_mode=static_cast<FactorMode>(key.back());
    last.predicted_publication_wire=planned.publication_wire;last.shapes=planned.dimensions;
    measured_={};sample_={};recording_=true;
  }
  // PhysicalColumnFactors has performed its actual child-team vote. Bind once
  // before the first factor access or GEMM. Unknown mode has no history slot.
  void BindFactors(bool cached){
    const auto mode=cached?FactorMode::cached:FactorMode::streaming;
    last.actual_mode=mode;
    if(!recording_)return;
    planned_.FactorMode(cached);
    if(last.planned_mode!=mode&&last.planned_mode!=FactorMode::unresolved){
      last.reason="factor_mode_changed";last.prediction.reset();
    }
    key_.back()=static_cast<S>(mode);
    for(auto& h:history_)if(h.sites&&h.key==key_){entry_=&h;break;}
    if(!entry_){entry_=&history_[next_];next_=(next_+1)%history_.size();*entry_=History{};entry_->key=key_;}
    last.previous_sites=entry_->sites;last.fit_rank=entry_->fit.rank;
    if(last.prediction)holdout_=last.prediction;
    else try{holdout_=entry_->Estimate(planned_,outer_,true);}catch(const std::overflow_error&){holdout_.reset();}
  }
  void Invalid(const char* reason){recording_=false;entry_=nullptr;last.prediction.reset();last.reason=reason;}
  void Gemm(Family f,S m,S n,S k,lane_cost::Panel panel,lane_cost::GridGeometry grid,
      double library,double protocol,S calls){
    if(!recording_)return;
    try{
      const auto x=lane_cost::LogicalFeatures(m,n,k,panel,grid,f);
      if(calls!=x[2]){Invalid("physical_call_mismatch");return;}
      auto& family=measured_.features[static_cast<S>(f)];
      for(S i=0;i<3;++i)family[i]=CheckedAdd(family[i],x[i]);
      measured_.macs=CheckedAdd(measured_.macs,Product({m,n,k}));
      sample_.Record(x,library,protocol);
    }catch(const std::overflow_error&){Invalid("counter_capacity");}
     catch(const std::invalid_argument&){Invalid("invalid_observation");}
  }
  void Movement(S rows,S cols,bool factor){
    if(!recording_)return;
    try{if(factor)measured_.Factor(Mul(rows,cols),1);else measured_.Route(Mul(rows,cols),1);}
    catch(const std::overflow_error&){Invalid("counter_capacity");}
  }
  void FinishKernel(double elapsed,S kernel_sent,S factor_route,S factor_head,double explicit_network,
      S actual_macs,S actual_calls,S loads,S hits){
    last.kernel_observed=true;last.kernel_seconds=elapsed;last.wire.kernel_sent=kernel_sent;
    last.factor_route_sent=factor_route;last.factor_head_sent=factor_head;last.factor_loads=loads;last.factor_hits=hits;
    if(factor_head>std::numeric_limits<S>::max()-factor_route){Invalid("factor_counter_capacity");return;}
    last.wire.factor_sent=factor_route+factor_head;
    if(!recording_)return;
    recording_=false;
    if(!entry_){Invalid("factor_observation_missing");return;}
    for(S i=0;i<3;++i)last.physical_calls[i]=measured_.features[i][2];
    last.route_calls=measured_.route_calls;last.route_entries=measured_.route_entries;last.factor_uses=measured_.factor_uses;
    last.observations=static_cast<S>(sample_.data[10]);
    last.closed=loads==planned_.loads&&loads<=planned_.factor_uses&&hits==planned_.factor_uses-loads&&
        (last.actual_mode!=FactorMode::streaming||!hits)&&
        measured_.macs==actual_macs&&actual_calls<lane_model::exact_limit&&static_cast<S>(sample_.data[13])==actual_calls&&
        measured_.macs==planned_.macs&&measured_.features==planned_.features&&
        measured_.route_entries==planned_.route_entries&&measured_.route_calls==planned_.route_calls&&
        measured_.factor_entries==planned_.factor_entries&&measured_.factor_uses==planned_.factor_uses;
    if(!last.closed){Invalid("descriptor_mismatch");return;}
    try{
      lane_cost::Nonnegative(elapsed);
      entry_->Learn(planned_,sample_,elapsed,outer_);last.sites=entry_->sites;
      entry_->network_seconds=std::clamp(explicit_network,0.,entry_->residual_seconds);
    }catch(const std::overflow_error&){*entry_=History{};Invalid("counter_capacity");}
     catch(const std::invalid_argument&){*entry_=History{};Invalid("unsupported_fit");}
  }
  void FinishOuter(double elapsed,S staged,S published,double publication=0.){
    last.outer_observed=true;last.outer_seconds=elapsed;last.wire.stage_sent=staged;last.wire.publish_sent=published;
    if(entry_&&last.closed){
      if(published!=planned_.publication_wire){
        *entry_=History{};last.closed=false;last.sites=0;Invalid("publication_descriptor_mismatch");return;
      }
      entry_->outer_seconds=elapsed;
      entry_->publication_seconds=std::clamp(publication,0.,elapsed);entry_->wire=last.wire;
      if(holdout_&&last.kernel_seconds+elapsed>0){
        entry_->relative_error=std::abs(holdout_->Seconds()/(last.kernel_seconds+elapsed)-1.);
        ++entry_->repetition_checks;
        entry_->repetition_error=std::max(entry_->repetition_error,entry_->relative_error);
      }
    }
  }
};
}
#endif
