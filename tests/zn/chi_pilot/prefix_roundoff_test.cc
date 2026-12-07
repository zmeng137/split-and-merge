#include "symmetry/zn_prefix_truncation.h"
#include <iostream>
#include <stdexcept>

using namespace sam::local;
void Require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}

int main(){
  constexpr std::size_t sectors=7,prefix=4096,full=60052;
  const double tiny=1e-8;
  std::vector<std::vector<double>> values(sectors,std::vector<double>(prefix,tiny));
  values[0][0]=1;
  std::vector<long double> weights(sectors,static_cast<long double>(prefix)*tiny*tiny);
  weights[0]=1+static_cast<long double>(prefix-1)*tiny*tiny;
  std::vector<std::size_t> ranks(sectors,full);
  // Exact construction: the unsupplied singular values are all zero. The
  // selector only receives a valid nonzero upper bound, never inserted zeros.
  std::vector<double> missing(sectors,1e-12);
  ZnTruncationConfig cfg;cfg.dmax=16384;cfg.trunc_tol=1e-10;
  auto selected=SelectZnPrefixTruncation(values,ranks,weights,missing,cfg);
  std::cout<<"long_double_digits="<<std::numeric_limits<long double>::digits
      <<" retained="<<selected.decision.retained_rank
      <<" actual_discarded="<<selected.decision.relative_discarded_weight
      <<" comparison_upper="<<selected.decision.relative_discarded_weight_upper
      <<" sufficient="<<selected.all_sufficient<<std::endl;
  Require(selected.all_sufficient&&selected.decision.tolerance_satisfied&&
      selected.decision.retained_rank==1,"large known-spectrum prefix rejected by arithmetic allowance");
  const long double exact_tail=(sectors*prefix-1)*static_cast<long double>(tiny)*tiny;
  Require(exact_tail<cfg.trunc_tol&&selected.decision.discarded_weight_lower<=exact_tail&&
      exact_tail<=selected.decision.discarded_weight_upper,"known discarded weight escaped allowance");
  ZnTruncationEvidence uncertain;uncertain.weight_uncertainty=1e-8L;
  selected=SelectZnPrefixTruncation(values,ranks,weights,missing,cfg,uncertain);
  Require(!selected.all_sufficient&&!selected.decision.tolerance_satisfied,
      "explicit solver uncertainty was ignored");
  // A substantial unseen tail must still require refinement even though the
  // represented prefix has low numerical residuals.
  weights[0]+=1e-4L;missing[0]=0.01;
  selected=SelectZnPrefixTruncation(values,ranks,weights,missing,cfg);
  Require(!selected.all_sufficient&&!selected.decision.tolerance_satisfied&&
      selected.decision.relative_discarded_weight>1e-5,
      "uncomputed physical weight was discarded from the policy");
  // Complete known spectra retain the usual cap-and-continue decision.
  cfg.dmax=1;
  auto capped=SelectZnTruncation({{1.,0.5}},cfg);
  Require(capped.retained_rank==1&&!capped.tolerance_satisfied&&
      capped.rank_cap_prevented_next_group&&capped.relative_discarded_weight>0.19,
      "rank-cap failure reporting changed");
  std::cout<<"PASS known-spectrum large-prefix tolerance, explicit uncertainty, missing tail and cap\n";
}
