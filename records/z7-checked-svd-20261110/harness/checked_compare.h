#pragma once
#include "platform/sector_parallel/sector_parallel_runtime.h"
namespace checked_compare {
using namespace sector_parallel;
inline void VerifyReconstructionKernel(const ScalapackNativeGemm& s){
  // Exact rank-one factors with a controlled discarded diagonal entry. Check
  // the actual distributed subtraction path, including prefix-view geometry.
  auto a=AllocateCollective(s,{64,64},32);auto u=AllocateCollective(s,{64,2},32);
  auto v=AllocateCollective(s,{2,64},32);
  const auto fill=[&](NativeGemmMatrixView& x,int kind,double tail){
    const auto l=s.LocalLayout(x.global_shape,x.tile);
    for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
      const S r=GlobalIndex(i,l.process_row,s.grid()[0],x.tile),c=GlobalIndex(j,l.process_column,s.grid()[1],x.tile);
      x.data[j*x.leading_dimension+i]={r==0&&c==0?1.:kind==0&&r==1&&c==1?tail:0.,0.};}
  };
  fill(u,1,0);fill(v,1,0);NativeSvdResult f;f.u=u;f.vh=v;f.singular_values={1.,0.};
  for(const double tail:{1e-7,1e-2}){
    fill(a,0,tail);const auto norm=NormSquared(s,a);
    const auto upper=ZnReconstructionResidualUpper(s,a,f,1,norm);
    Check(upper>=tail*(1-1e-12)&&upper<=tail+1e-10,"direct residual does not match known diagonal error");
    Check(sam::local::CheckZnReconstruction(norm,upper).accepted==(tail<1e-6),"unsafe reconstruction accepted");
  }
  if(!s.logical_rank())std::cerr<<"PASS distributed reconstruction positive and negative controls"<<std::endl;
}
inline J Compare(const ScalapackNativeGemm& s,
    const std::vector<NativeGemmMatrixView>& input,const sam::local::ZnTruncationConfig& cfg,
    S budget,const fs::path& output,S groups,const sam::symmetry::ZnTwoColumnLayout* swap_layout){
  VerifyReconstructionKernel(s);
  J record{{"schema","sam.z7.checked_no_fallback_comparison.v1"},{"chi",cfg.dmax},{"groups",groups},
    {"ranks",s.logical_size()},{"cases",J::array()},{"input",J::array()},
    {"timing_scope","same input, binary and allocation; includes solver, checks, retries and redistribution; excludes cloning and comparison"}};
  for(const auto& a:input)record["input"].push_back({{"shape",a.shape},{"fingerprint",Fingerprint(s,a)}});
  AdaptiveZnSvd candidate;
  for(int mode=0;mode<2;++mode){
    const char* name=mode?"strict":"checked";
    Check(setenv("SAM_ZN_SVD_CHECKED_NO_FALLBACK",mode?"0":"1",1)==0,"set checked policy");
    std::vector<NativeGemmMatrixView> copies;for(const auto& a:input)copies.push_back(Clone(s,a));
    if(!s.logical_rank())std::cerr<<"CHECKED_BEGIN "<<name<<std::endl;
    auto result=FactorizeParallelWorld(s,copies,cfg,budget,groups,swap_layout);copies.clear();
    J item{{"policy",name},{"seconds",result.seconds},{"attempts",result.attempts},
      {"complete",result.complete},{"kept",result.truncation.retained_by_charge},
      {"kept_weight",double(result.truncation.kept_weight)},{"fallback",result.fallback_reason},
      {"cutoff_distance_bound",result.cutoff_band_distance_bound},{"sectors",J::array()}};
    for(S q=0;q<input.size();++q){
      const auto& x=result.sectors[q];auto check=sam::local::CheckZnRetainedResidual(
        x.relative_triplet_residual,x.absolute_triplet_residual,result.complete[q]?0:result.truncation.retained_by_charge[q],x.total_weight);
      Check(check.accepted,"unchanged retained residual check failed");
      item["sectors"].push_back({{"powers",x.power_steps},{"width",x.subspace_size},
        {"residual",check.normalized_frobenius},{"missing_upper",result.missing_upper[q]}});
    }
    if(mode){
      long double nr=0,nc=0,re=0,im=0;
      for(S q=0;q<input.size();++q){
        const auto& a=candidate.sectors[q].factors;const auto& b=result.sectors[q].factors;
        const auto ka=candidate.truncation.retained_by_charge[q],kb=result.truncation.retained_by_charge[q];
        auto aa=Inner(s,a,a,ka,ka),bb=Inner(s,b,b,kb,kb),ab=Inner(s,a,b,ka,kb);
        nr+=aa.real;nc+=bb.real;re+=ab.real;im+=ab.imag;
      }
      const long double overlap=std::hypot(re,im)/std::sqrt(nr*nc);
      const double distance=double(std::sqrt(std::max(0.L,2-2*overlap)));
      const double weight=double(std::abs(result.truncation.kept_weight-candidate.truncation.kept_weight)/result.truncation.kept_weight);
      item["state_distance"]=distance;item["overlap_unclipped"]=double(overlap);item["weight_relative_difference"]=weight;
      item["checked_speedup"]=result.seconds/candidate.seconds;
      Check(std::isfinite(distance)&&overlap<=1+1e-10L&&distance<=2e-5&&weight<=1e-9,"same-input full-SVD comparison failed");
      Check(std::abs(nr-candidate.truncation.kept_weight)<=1e-9L*nr&&std::abs(nc-result.truncation.kept_weight)<=1e-9L*nc,"factor norms differ from retained weight");
    }else{Check(result.fallback_reason.empty(),"candidate performed full fallback");candidate=std::move(result);}
    item["status"]="PASS";record["cases"].push_back(item);
    if(!s.logical_rank()){Write(output.string()+"."+name,record);std::cerr<<"CHECKED_END "<<name<<" "<<item.dump()<<std::endl;}
  }
  for(S q=0;q<input.size();++q)Check(Fingerprint(s,input[q])==record["input"][q]["fingerprint"],"input mutated");
  record["status"]="PASS";record["distance_note"]="factored overlap has cancellation resolution around 1e-8; clipped zero is not proof of identical states";
  if(!s.logical_rank())Write(output,record);return record;
}
}
