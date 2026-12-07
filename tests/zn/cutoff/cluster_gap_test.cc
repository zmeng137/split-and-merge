#include "symmetry/zn_prefix_truncation.h"
#ifdef SAM_TEST_CLUSTER_GAP
#include "symmetry/zn_cluster_gap_policy.h"
#endif
#include <cassert>
#include <iostream>
#include <limits>

int main(){
  using namespace sam::local;
  const std::vector<std::vector<double>> spectrum{{1,.1,.1-1.5e-11,0}};
  ZnTruncationConfig config{3,.015,false};
  const auto original=SelectZnTruncation(spectrum,config);
  assert(original.retained_rank==2);
#ifdef SAM_TEST_CLUSTER_GAP
  config.cluster_gap_multiplier=2;
#endif
  const auto grouped=SelectZnTruncation(spectrum,config);
  if(grouped.retained_rank!=3){
    std::cerr<<"FAIL enlarged near-degenerate group was split with available capacity\n";return 1;
  }
  assert(grouped.tolerance_satisfied&&grouped.cluster_boundary);
  config.dmax=2;
  const auto capped=SelectZnTruncation(spectrum,config);
  assert(capped.retained_rank==2&&capped.rank_cap_conflict&&!capped.cluster_boundary);
#ifdef SAM_TEST_CLUSTER_GAP
  assert(capped.boundary_cluster_begin_rank==1&&capped.boundary_cluster_end_rank==3);
  assert(capped.cluster_gap_multiplier==2);
  for(double multiplier:{1.,2.,4.})for(double scale:{1e-6,1.,1e6}){
    auto values=spectrum;for(auto& x:values[0])x*=scale;
    config.dmax=3;config.cluster_gap_multiplier=multiplier;
    auto selected=SelectZnTruncation(values,config);
    assert(selected.retained_rank==(multiplier==1?2u:3u));
    long double weight=0;for(double x:values[0])weight+=static_cast<long double>(x)*x;
    auto prefix=values;prefix[0].pop_back();
    const auto partial=SelectZnPrefixTruncation(prefix,{64},{weight},{0},config);
    assert(partial.decision.retained_by_charge==selected.retained_by_charge&&partial.all_sufficient);
    const std::vector<std::vector<double>> charges{{values[0][0],0},{values[0][1]},{values[0][2]}};
    assert(SelectZnTruncation(charges,config).retained_rank==selected.retained_rank);
  }
  assert(ParseZnClusterGapMultiplier(nullptr,2)==2);
  assert(ParseZnClusterGapMultiplier("4",1)==4);
  for(const char* bad:{"","0","0.5","-1","nan","inf","2x"," 2","2 ","65","1e-999"}){
    bool rejected=false;try{(void)ParseZnClusterGapMultiplier(bad,1);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
  }
  config.cluster_gap_multiplier=std::numeric_limits<double>::infinity();
  bool invalid=false;try{(void)SelectZnTruncation(spectrum,config);}catch(const std::invalid_argument&){invalid=true;}
  assert(invalid);
  config.cluster_gap_multiplier=4;config.trunc_tol=0;config.dmax=2;
  assert(SelectZnTruncation(spectrum,config).retained_rank==2);
#endif
  std::cout<<"PASS cluster grouping, hard cap, prefix consistency, scaling and invalid controls\n";
}
