#pragma once
#include "optimization_compatibility.h"
#include <optional>

namespace optimization_compatibility {
inline Json GapControls(const Session& s){
  using namespace sam::platform;
  Json rows=Json::array();
  std::vector<std::pair<std::string,std::optional<std::string>>> saved;
  for(const char* key:{"SAM_ZN_SECTOR_GROUPS","SAM_ZN_PARTIAL_SVD","SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER"}){
    const char* value=std::getenv(key);
    saved.push_back({key,value?std::optional<std::string>(value):std::nullopt});
  }
  Setting("SAM_ZN_SECTOR_GROUPS","1");
  for(const char* partial:{"0","1"})for(const char* multiplier:{"1","2","4"})for(Size chi:{2,3}){
    Setting("SAM_ZN_PARTIAL_SVD",partial);
    Setting("SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER",multiplier);
    auto a=Allocate(s,{2048,2048},32,[](Size i,Size j){
      // Include the selector's dimension-dependent FP64 floor: at rank2048,
      // this gap is outside 1x and inside 2x of the combined margin.
      return Wide(i!=j?0:i==0?1:i==1?.1:i==2?.1-4e-11:1e-7);
    });
    const auto result=FactorizeScalapackZnSvdConsuming(s,{a},{chi,.015,false},Size{1}<<30,false);
    const auto& d=result.truncation;
    const Size expected=chi==2||std::string(multiplier)=="1"?2:3;
    Check(d.retained_rank==expected&&d.cluster_gap_multiplier==std::strtod(multiplier,nullptr),
          "native whole-cluster retention or environment propagation failed");
    if(chi==2&&std::string(multiplier)!="1")
      Check(d.rank_cap_conflict&&!d.cluster_boundary&&d.boundary_cluster_end_rank==3,
            "native hard cap did not report split cluster");
    rows.push_back({{"partial_requested",partial},{"multiplier",multiplier},{"chi",chi},
        {"retained",d.retained_rank},{"partial_used",result.partial_svd_used},
        {"rank_cap_conflict",d.rank_cap_conflict}});
  }
  Setting("SAM_ZN_PARTIAL_SVD","0");
  std::size_t rejected=0;
  for(const char* value:{"different","nan","0.5","bad"}){
    Setting("SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER",s.logical_rank()?"1":
        std::string(value)=="different"?"2":value);
    auto a=Allocate(s,{4,4},2,[](Size i,Size j){return Wide(i==j?1:0);});
    bool caught=false;
    try{(void)FactorizeScalapackZnSvdConsuming(s,{a},{2,.015,false},Size{1}<<30,false);}
    catch(const std::exception&){caught=true;}
    Check(caught,"cluster option disagreement was not rejected");++rejected;
  }
  for(const auto& setting:saved)Setting(setting.first.c_str(),setting.second?setting.second->c_str():nullptr);
  return {{"status","PASS"},{"cases",rows},{"collective_rejections",rejected}};
}
}
