#pragma once
#include "platform/sector_parallel/sector_parallel_runtime.h"
namespace effort_bench {
using namespace sector_parallel;
inline J ComparePolicies(const ScalapackNativeGemm& s,
    const std::vector<NativeGemmMatrixView>& input,const sam::local::ZnTruncationConfig& cfg,
    S budget,const fs::path& output,S groups){
  J record{{"schema","sam.z7.effort_comparison.v1"},{"chi",cfg.dmax},{"groups",groups},
    {"ranks",s.logical_size()},{"cases",J::array()},{"input",J::array()},
    {"timing_scope","same input, binary and allocation; complete solver including retries, checks and redistribution; cloning and comparison excluded"}};
  for(const auto& a:input)record["input"].push_back({{"shape",a.shape},{"fingerprint",Fingerprint(s,a)}});
  AdaptiveZnSvd reference;
  const char* names[]{"legacy","early_only","compact_only","combined"};
  for(int mode=0;mode<4;++mode){
    Check(setenv("SAM_ZN_SVD_EARLY_EXIT",(mode&1)?"1":"0",1)==0,"set early policy");
    Check(setenv("SAM_ZN_SVD_COMPACT_WIDTH",(mode&2)?"1":"0",1)==0,"set compact policy");
    std::vector<NativeGemmMatrixView> copies;
    for(const auto& a:input)copies.push_back(Clone(s,a));
    if(!s.logical_rank())std::cerr<<"EFFORT_BEGIN "<<names[mode]<<std::endl;
    auto result=groups>1?FactorizeParallelWorld(s,copies,cfg,budget,groups):FactorizeAdaptiveZn(s,copies,cfg,budget);
    copies.clear();
    J item{{"policy",names[mode]},{"seconds",result.seconds},{"attempts",result.attempts},
      {"complete",result.complete},{"kept",result.truncation.retained_by_charge},
      {"kept_weight",double(result.truncation.kept_weight)},{"fallback",result.fallback_reason},
      {"cutoff_distance_bound",result.cutoff_band_distance_bound},{"sectors",J::array()}};
    for(S q=0;q<input.size();++q){
      const auto& x=result.sectors[q];
      auto check=sam::local::CheckZnRetainedResidual(x.relative_triplet_residual,x.absolute_triplet_residual,
        result.complete[q]?0:result.truncation.retained_by_charge[q],x.total_weight);
      Check(check.accepted,"result violates unchanged residual criterion");
      item["sectors"].push_back({{"powers",x.power_steps},{"width",x.subspace_size},
        {"residual",check.normalized_frobenius},{"missing_upper",result.missing_upper[q]}});
    }
    if(mode){
      long double nr=0,nc=0,re=0,im=0;
      for(S q=0;q<input.size();++q){
        const auto& a=reference.sectors[q].factors;const auto& b=result.sectors[q].factors;
        const auto ka=reference.truncation.retained_by_charge[q],kb=result.truncation.retained_by_charge[q];
        auto aa=Inner(s,a,a,ka,ka),bb=Inner(s,b,b,kb,kb),ab=Inner(s,a,b,ka,kb);
        nr+=aa.real;nc+=bb.real;re+=ab.real;im+=ab.imag;
      }
      const long double overlap=std::hypot(re,im)/std::sqrt(nr*nc);
      const double distance=double(std::sqrt(std::max(0.L,2-2*overlap)));
      const double weight=double(std::abs(result.truncation.kept_weight-reference.truncation.kept_weight)/reference.truncation.kept_weight);
      item["distance"]=distance;item["overlap_unclipped"]=double(overlap);item["weight_relative_difference"]=weight;
      item["speedup"]=reference.seconds/result.seconds;
      Check(std::isfinite(distance)&&overlap<=1+1e-10L&&distance<=2e-5&&weight<=1e-9,"effort retained-state comparison failed");
      Check(std::abs(nr-reference.truncation.kept_weight)<=1e-9L*nr&&
            std::abs(nc-result.truncation.kept_weight)<=1e-9L*nc,"factor norm mismatch");
    }else reference=std::move(result);
    item["status"]="PASS";record["cases"].push_back(item);
    if(!s.logical_rank()){Write(output.string()+"."+names[mode],record);std::cerr<<"EFFORT_END "<<names[mode]<<" "<<item.dump()<<std::endl;}
  }
  for(S q=0;q<input.size();++q)Check(Fingerprint(s,input[q])==record["input"][q]["fingerprint"],"original input changed");
  record["status"]="PASS";record["distance_note"]="factored contraction distance has cancellation resolution near 1e-8";
  if(!s.logical_rank())Write(output,record);
  return record;
}
} // namespace effort_bench
