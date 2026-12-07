#include "symmetry/zn_prefix_truncation.h"
#include <iostream>

using namespace sam::local;
int main(){
  const auto check=[](bool ok){if(!ok)throw std::runtime_error("Zn tolerance policy regression");};
  const std::vector<std::vector<double>> spectra{{1.,0.1,0.001},{0.8,0.01}, {}};
  ZnTruncationConfig cap;cap.dmax=4;
  std::vector<std::size_t> ranks;
  std::vector<long double> weights;
  for(const auto& sector:spectra){
    ranks.push_back(sector.size());
    long double weight=0;for(double value:sector)weight+=static_cast<long double>(value)*value;
    weights.push_back(weight);
  }
  // Positive tolerance is selected with the full norm and uncertainty model,
  // not by the retired post-selection ReduceZnAcceptedTruncation helper.
  const std::vector<std::size_t> expected_ranks{4,4,4,3,2,2,1};
  std::size_t case_index=0;
  for(double tol:{0.,1e-8,1e-6,1e-4,0.01,0.1,0.9}){
    auto cfg=cap;cfg.trunc_tol=tol;
    const auto selected=SelectZnPrefixTruncation(spectra,ranks,weights,{0,0,0},cfg);
    const auto& candidate=selected.decision;
    const auto exact=SelectZnTruncation(spectra,cfg);
    check(selected.all_sufficient&&candidate.retained_rank==expected_ranks[case_index++]);
    check(candidate.retained_by_charge==exact.retained_by_charge);
    check(candidate.retained_rank==exact.retained_rank&&candidate.full_rank==exact.full_rank);
    check(std::abs(candidate.kept_weight-exact.kept_weight)<1e-17L);
    check(std::abs(candidate.discarded_weight-exact.discarded_weight)<1e-17L);
    check(candidate.tolerance_satisfied==exact.tolerance_satisfied);
  }
  // A missing tail cannot disappear when the computed prefix is renormalized.
  const std::vector<std::vector<double>> prefix{{1.,0.1},{0.8,0.1},{}};
  auto cfg=cap;cfg.trunc_tol=1e-8;
  const auto blocked=SelectZnPrefixTruncation(prefix,{100,100,0},{1.015L,0.655L,0},{0.01,0.01,0},cfg);
  check(blocked.all_sufficient&&blocked.decision.full_rank==200);
  check(blocked.decision.discarded_weight>0.009L);
  check(blocked.decision.retained_rank==4&&!blocked.decision.tolerance_satisfied);
  // Current positive-tolerance policy preserves a whole numerical cluster.
  // A hard cap can split it, but must report that conflict and keep prefixes.
  const std::vector<std::vector<double>> equal{{1.,1.},{1.,1.},{}};
  cfg.trunc_tol=0.5;
  const auto whole=SelectZnPrefixTruncation(equal,{2,2,0},{2,2,0},{0,0,0},cfg).decision;
  check(whole.retained_rank==4&&whole.cluster_boundary&&whole.tolerance_satisfied);
  cfg.dmax=2;
  const auto half=SelectZnPrefixTruncation(equal,{2,2,0},{2,2,0},{0,0,0},cfg).decision;
  check(half.retained_by_charge==std::vector<std::size_t>({2,0,0}));
  check(half.rank_cap_conflict&&!half.cluster_boundary);
  cfg=cap;cfg.trunc_tol=0.99;
  const auto one=SelectZnPrefixTruncation(spectra,ranks,weights,{0,0,0},cfg).decision;
  check(one.retained_rank==1&&one.retained_by_charge[0]==1);
  for(double bad:{-1.,1.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}){
    cfg=cap;cfg.trunc_tol=bad;
    bool rejected=false;
    try{(void)SelectZnPrefixTruncation(equal,{2,2,0},{2,2,0},{0,0,0},cfg);}
    catch(const std::invalid_argument&){rejected=true;}
    check(rejected);
  }
  std::cout<<"PASS Zn tolerance: complete-spectrum agreement, true missing tail, cap, ties, Dmin and invalid input\n";
}
