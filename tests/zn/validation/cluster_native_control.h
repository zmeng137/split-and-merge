#pragma once
#include "optimization_compatibility.h"
#include "gap_native_control.h"
#include "symmetry/distributed/zn_boundary_certification.h"

namespace optimization_compatibility {
inline Json ClusterCertificateControls(const Session& s){
  using namespace sam::platform;
  using namespace sam::platform::experimental;
  auto gaps=GapControls(s);
  Json rows=Json::array();
  for(const double a:{4.461082e-5,1.2e-3}){
    const std::vector<double> sigma{1,a,a,a/10};
    auto input=Allocate(s,{9,7},2,[&](Size i,Size j){return Wide(i==j&&i<4?sigma[i]:0);});
    NativeSvdResult f;
    f.u=Allocate(s,{9,4},2,[](Size i,Size j){return Wide(i==j?1:0);});
    f.vh=Allocate(s,{4,7},2,[](Size i,Size j){return Wide(i==j?1:0);});
    f.singular_values=sigma;
    const auto evidence=MeasureZnBoundarySector(s,input,f,NormSquared(s,input),20261114,3);
    const long double weight=1+static_cast<long double>(a)*a;
    const long double actual=std::sqrt(2.L)*a/std::sqrt(weight);
    const auto old=sam::local::CheckZnBoundaryCertificate({evidence},a,a,weight,1e-3);
    Check(!old.accepted,"old unique-gap diagnostic unexpectedly accepted an exact doublet");
    for(const double limit:{1e-3,5e-3,1e-2}){
      const auto r=sam::local::CheckZnBoundaryClusterCertificate({evidence},{sigma},{2},weight,limit);
      const bool expected=a<1e-4||limit>=5e-3;
      Check(r.accepted==expected,"cluster certificate does not respect the configured distance budget");
      if(r.accepted)Check(actual<=r.distance_bound&&r.distance_bound<=limit,
                         "cluster certificate does not bound independent exact doublet distance");
      rows.push_back({{"weak_sigma",a},{"limit",limit},{"accepted",r.accepted},
          {"actual_worst_doublet_distance",double(actual)},
          {"distance_bound",std::isfinite(r.distance_bound)?Json(double(r.distance_bound)):Json(nullptr)},
          {"reason",r.reason}});
    }
    auto hidden=evidence;hidden.tail_upper=2;
    Check(!sam::local::CheckZnBoundaryClusterCertificate({hidden},{sigma},{2},weight,1e-2).accepted,
          "cluster certificate accepted a hidden leading singular value");
  }
  return {{"status","PASS"},{"gap_controls",std::move(gaps)},{"cases",rows},{"hidden_tail_rejection",true}};
}
} // namespace optimization_compatibility
