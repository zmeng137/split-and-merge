#include "symmetry/zn_prefix_truncation.h"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace sam::local;
void Check(bool x,const char* reason){if(!x)throw std::runtime_error(reason);}
void Near(long double x,long double y){Check(std::abs(x-y)<1e-11L*std::max(1.0L,std::abs(y)),"weight mismatch");}
std::vector<long double> Weights(const std::vector<std::vector<double>>& a){
  std::vector<long double> result;for(const auto& v:a){long double s=0;for(double x:v)s+=static_cast<long double>(x)*x;result.push_back(s);}return result;
}
int main(){
  Check(CheckZnRetainedResidual({}, {},0,0).accepted,"empty retained sector rejected");
  // Roundoff-sized residual in a tiny singular triplet is harmless in norm;
  // the same relative error on a significant triplet must trigger refinement.
  Check(CheckZnRetainedResidual({1e-15,1e-6},{1e-15,1e-16},2,1).accepted,"tiny triplet rejected");
  Check(!CheckZnRetainedResidual({1e-6},{1e-7},1,1).accepted,"significant residual accepted");
  Check(!CheckZnRetainedResidual({1e-6,1e-6},{8e-13,8e-13},2,1).accepted,"aggregate residual budget ignored");
  Check(CheckZnRetainedResidual({1e-6},{8e-13},1,1).accepted,"norm residual rejected");
  Check(!CheckZnRetainedResidual({1e-6},{8e-13},1,.01).accepted,"input scaling ignored");
  Check(!CheckZnRetainedResidual({std::numeric_limits<double>::quiet_NaN()},{0},1,1).accepted,"NaN residual accepted");
  const auto tiny_cut=CheckZnNegligibleCutoffBand({{1,5e-8,5e-8},{5e-8,5e-8}},{1e-9,1e-9},5e-8,5e-8,2e-9,1);
  Check(tiny_cut.accepted&&tiny_cut.normalized_distance_bound<=2e-6,"tiny cutoff not recognized");
  Check(!CheckZnNegligibleCutoffBand({{1,.1,.1}},{.001},.1,.1,.002,1).accepted,"significant degenerate cut accepted");
  Check(!CheckZnNegligibleCutoffBand({{1,5e-8,5e-8}},{4.9e-8},5e-8,5e-8,2e-9,1).accepted,"unknown tail enters cutoff band");
  Check(!CheckZnNegligibleCutoffBand({{1e-4,5e-8,5e-8}},{1e-9},5e-8,5e-8,2e-9,1e-8).accepted,"cutoff normalization ignored");
  auto plateau=std::vector<double>(3200,5e-8);
  Check(CheckZnNegligibleCutoffBand({plateau},{1e-9},5e-8,5e-8,2e-9,1).accepted,"negligible wide plateau rejected");
  plateau.assign(4096,1e-7);
  Check(!CheckZnNegligibleCutoffBand({plateau},{1e-9},1e-7,1e-7,2e-9,1).accepted,"boundary distance budget exceeded");
  // Independent normalized-vector calculation: swap which weak Schmidt term
  // survives a degenerate cutoff; the common large component is unchanged.
  const long double weak=5e-8L,norm=std::sqrt(1+weak*weak);
  const long double distance=std::sqrt(2*weak*weak)/norm;
  const auto vector_bound=CheckZnNegligibleCutoffBand({{1,5e-8,5e-8}},{0},5e-8,5e-8,1e-12,1+weak*weak);
  Check(distance<=vector_bound.normalized_distance_bound,"normalized cutoff-component bound violated");
  const std::vector<std::vector<double>> full{{5,3,1,.2},{4,2,.5},{3.5,1.5,.1}};
  ZnTruncationConfig c;c.dmax=5;
  const auto weights=Weights(full);
  auto r=SelectZnPrefixTruncation({{5,3},{4,2},{3.5,1.5}},{4,3,3},weights,{1,.5,.1},c);
  Check(r.all_sufficient,"sufficient prefixes rejected");
  Check(r.decision.retained_by_charge==std::vector<std::size_t>({2,2,1}),"chi must be shared globally");
  Near(r.decision.total_weight,69.8L);Near(r.decision.kept_weight,66.25L);Near(r.decision.discarded_weight,3.55L);
  r=SelectZnPrefixTruncation({{5},{4,2},{3.5,1.5}},{4,3,3},weights,{3,.5,.1},c);
  Check(!r.all_sufficient&&!r.sufficient[0],"unsafe prefix accepted");
  c.reflection_partners=true;bool rejected=false;
  try{SelectZnPrefixTruncation(full,{4,3,3},weights,{0,0,0},c);}catch(const std::invalid_argument&){rejected=true;}
  Check(rejected,"reflection pairing silently approximated");c.reflection_partners=false;
  std::mt19937_64 rng(20261107);std::uniform_real_distribution<double> random(.001,1);
  std::size_t accepted=0,rejected_count=0;
  for(int trial=0;trial<300;++trial){
    std::vector<std::vector<double>> spectra(7),prefix(7);std::vector<std::size_t> ranks(7,17);
    std::vector<double> upper(7);
    for(std::size_t q=0;q<7;++q){
      for(int i=0;i<17;++i)spectra[q].push_back(random(rng));
      std::sort(spectra[q].rbegin(),spectra[q].rend());
      const std::size_t cap=2+rng()%15;prefix[q]={spectra[q].begin(),spectra[q].begin()+cap};upper[q]=spectra[q][cap];
    }
    c.dmax=1+rng()%40;
    auto actual=SelectZnPrefixTruncation(prefix,ranks,Weights(spectra),upper,c);
    auto exact=SelectZnTruncation(spectra,c);
    if(actual.all_sufficient){
      ++accepted;Check(actual.decision.retained_by_charge==exact.retained_by_charge,"accepted prefix changed global selection");
      Near(actual.decision.kept_weight,exact.kept_weight);Near(actual.decision.total_weight,exact.total_weight);
      Near(actual.decision.discarded_weight,exact.discarded_weight);
    }else ++rejected_count;
  }
  Check(accepted&&rejected_count,"both acceptance and refinement paths must be exercised");
  std::cout<<"PASS independent complete-spectrum comparisons="<<accepted<<" unsafe-prefix refinements="<<rejected_count<<'\n';
}
