#include "symmetry/zn_prefix_truncation.h"
#include <iostream>
#include <functional>
#include <string>

using namespace sam::local;
namespace {
std::size_t checks=0;
void expect(bool ok,const std::string& message){++checks;if(!ok)throw std::runtime_error(message);}
template<class F> void invalid(F f){bool caught=false;try{f();}catch(const std::invalid_argument&){caught=true;}expect(caught,"invalid input accepted");}
ZnTruncationConfig config(std::size_t cap,double tol){ZnTruncationConfig c;c.dmax=cap;c.trunc_tol=tol;return c;}
// Independent finite enumeration: admissible ranks are exactly boundaries
// between distinct integer values. If none meet budget before cap, use cap.
std::size_t oracle(const std::vector<double>& descending,std::size_t cap,double tol){
  long double total=0;for(double x:descending)total+=x*x;
  for(std::size_t rank=1;rank<=std::min(cap,descending.size());++rank){
    if(rank<descending.size()&&descending[rank]==descending[rank-1])continue;
    long double omitted=0;for(std::size_t i=rank;i<descending.size();++i)omitted+=descending[i]*descending[i];
    if(omitted<tol*total)return rank;
  }
  return std::min(cap,descending.size());
}
void enumerate(std::vector<double>& values,std::size_t length,int ceiling){
  if(values.size()!=length){for(int i=ceiling;i>=0;--i){values.push_back(static_cast<double>(1<<i));enumerate(values,length,i);values.pop_back();}return;}
  for(std::size_t cap=1;cap<=length+1;++cap)for(double tol:{1e-10,1e-7,0.01,0.13,0.31,0.71}){
    std::vector<std::vector<double>> sectors(3);for(std::size_t i=0;i<length;++i)sectors[i%3].push_back(values[i]);
    const auto d=SelectZnTruncation(sectors,config(cap,tol));
    expect(d.retained_rank==oracle(values,cap,tol),"brute rank differs");
    long double retained=0;std::size_t rank=0;
    for(std::size_t q=0;q<3;++q){expect(d.retained_by_charge[q]<=sectors[q].size(),"charge prefix overflow");rank+=d.retained_by_charge[q];for(std::size_t j=0;j<d.retained_by_charge[q];++j)retained+=sectors[q][j]*sectors[q][j];}
    expect(rank==d.retained_rank&&retained==d.kept_weight,"charge prefixes disagree");
    const bool boundary=d.retained_rank==length||values[d.retained_rank-1]!=values[d.retained_rank];
    expect(d.cluster_boundary==boundary,"incorrect complete-cluster status");
    expect(!d.tolerance_satisfied||d.discarded_weight_upper<=tol*d.total_weight,"accepted excess total loss");
  }
}
void complete_budget_rejection(){
  for(const auto cap:{1U,2U}){
    const auto cfg=config(cap,0.1);
    const auto decision=SelectZnTruncation({{3,1}},cfg);
    expect(decision.tolerance_uncertain==(cap==1)&&decision.tolerance_satisfied==(cap==2),
        "analytic complete-spectrum boundary did not straddle the budget");
    bool rejected=false;
    try{RequireResolvedZnTruncation(decision);}
    catch(const NumericalFailure& e){rejected=std::string(e.what())==
        "Zn truncation budget unresolved after complete SVD";}
    expect(rejected==(cap==1),"current complete-spectrum budget resolution is wrong");
  }
  for(const double tol:{0.0,0.05}){
    const auto decision=SelectZnTruncation({{3,1}},config(1,tol));
    RequireResolvedZnTruncation(decision);
    expect(decision.retained_rank==1&&!decision.tolerance_satisfied&&
        decision.rank_cap_conflict==(tol>0),"definite cap miss or zero-tolerance behavior changed");
  }
}
}
int main(){try{
  complete_budget_rejection();
  auto d=SelectZnTruncation({{3,1,1,1}},config(4,0.15));expect(d.retained_rank==4,"complete numerical cluster split");
  d=SelectZnTruncation({{3,1,1,1}},config(3,0.15));expect(d.retained_rank==3&&d.rank_cap_conflict&&!d.cluster_boundary,"cap conflict did not keep original prefix");
  d=SelectZnTruncation({{3,1,1,1}},config(3,0.3));expect(d.retained_rank==1&&!d.rank_cap_conflict&&d.tolerance_satisfied,"legal whole-cluster drop rejected");
  auto p=SelectZnPrefixTruncation({{3,1}},{3},{10.5L},{0.8},config(3,0.1));expect(p.decision.retained_rank==2&&p.all_sufficient,"hidden tail not included in selection");
  p=SelectZnPrefixTruncation({{3,1}},{4},{12.L},{1.0},config(2,0.1));expect(!p.decision.tolerance_satisfied&&!p.all_sufficient,"hidden tail falsely accepted");
  p=SelectZnPrefixTruncation({{3,1}},{3},{10.5L},{0.8},config(3,0.15));expect(p.decision.retained_rank==1&&p.all_sufficient,"positive tolerance prefix success rejected");
  ZnTruncationEvidence e;e.weight_uncertainty=0.1L;
  p=SelectZnPrefixTruncation({{3,1}},{3},{10.5L},{0.8},config(3,1.5/10.5),e);
  expect(p.decision.retained_rank==2&&!p.decision.tolerance_uncertain&&p.all_sufficient,"earlier uncertainty poisoned certified later boundary");
  expect(p.sufficient[0],"certified later prefix boundary still requested refinement");
  d=SelectZnTruncation({{3,1}},config(1,0.1),e);expect(d.tolerance_uncertain,"complete uncertainty not exposed");
  e={};e.singular_value_uncertainty=0.001;
  d=SelectZnTruncation({{3,1,0.999}},config(3,0.15),e);expect(d.retained_rank==3,"solver numerical cluster split");
  d=SelectZnTruncation({{3,1,0.999}},config(3,0.15));expect(d.retained_rank==2,"user weight tolerance incorrectly sets clustering");
  d=SelectZnTruncation({{3,1,1,1}},config(3,0));expect(d.retained_rank==3&&!d.rank_cap_conflict&&d.discarded_weight==1,"zero-tolerance capped behavior changed");
  d=SelectZnTruncation({{3,0,0}},config(3,0));expect(d.retained_rank==1&&d.tolerance_satisfied,"zero trailing directions changed");
  d=SelectZnTruncation({{1e150,1e-150}},config(1,0));expect(d.discarded_weight>0&&!d.tolerance_satisfied,"stable complete tail lost");
  p=SelectZnPrefixTruncation({{1,1e-10}},{2},{1.L},{0},config(2,1e-21));expect(p.decision.retained_rank==2&&!p.decision.tolerance_uncertain,"full prefix cancelled a known tail");
  p=SelectZnPrefixTruncation({{3,1}},{3},{10.5L},{0.8},config(2,0));expect(p.decision.retained_rank==2&&p.all_sufficient&&p.decision.discarded_weight==0.5L,"zero prefix compatibility changed");
  auto c=config(2,0.01);c.reflection_partners=true;
  d=SelectZnTruncation({{3},{1},{1}},c);expect(d.retained_rank==1&&d.retained_by_charge[1]==d.retained_by_charge[2],"reflection cap atom split");
  c.dmax=3;d=SelectZnTruncation({{3},{1},{1}},c);expect(d.retained_rank==3,"reflection cluster lost");
  invalid([&]{SelectZnPrefixTruncation({{3},{1},{1}},{1,1,1},{9,1,1},{0,0,0},c);});
  invalid([]{SelectZnTruncation({{1}},config(0,0.1));});
  invalid([]{SelectZnTruncation({{1}},config(1,-0.1));});
  invalid([]{SelectZnTruncation({{1}},config(1,1));});
  invalid([]{SelectZnTruncation({{1}},config(1,std::numeric_limits<double>::quiet_NaN()));});
  invalid([]{SelectZnTruncation({{1,2}},config(1,0.1));});
  invalid([]{SelectZnTruncation({{-1}},config(1,0.1));});
  invalid([]{SelectZnTruncation({{std::numeric_limits<double>::infinity()}},config(1,0.1));});
  invalid([]{SelectZnTruncation({{0}},config(1,0.1));});
  invalid([]{ZnTruncationEvidence bad;bad.weight_uncertainty=-1;SelectZnTruncation({{1}},config(1,0.1),bad);});
  invalid([]{SelectZnPrefixTruncation({{3,1}},{1},{10.L},{0},config(1,0.1));});
  invalid([]{SelectZnPrefixTruncation({{3,1}},{2},{8.L},{0},config(1,0.1));});
  invalid([]{SelectZnPrefixTruncation({{3}},{1},{9.L},{1},config(1,0.1));});
  invalid([]{SelectZnPrefixTruncation({{3}},{2},{9.L},{-1},config(1,0.1));});
  std::vector<double> values;for(std::size_t n=1;n<=7;++n)enumerate(values,n,3);
  std::cout<<"PASS "<<checks<<" local selection assertions\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}


