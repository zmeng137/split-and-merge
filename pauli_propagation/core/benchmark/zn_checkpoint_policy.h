#pragma once
#include "contracts/torus_ising.h"
#include <array>
#include <stdexcept>

namespace sam::benchmark {
inline void ValidateZnCheckpointNumerics(const torus::Json& source,
    const torus::Json& target,const torus::Json& transition=nullptr) {
  const auto require=[](bool ok,const char* why){if(!ok)throw std::invalid_argument(why);};
  // Policy objects are semantic maps. The independently authenticated
  // manifest/config keep their original byte hashes and insertion order.
  const auto equal=[](const torus::Json& a,const torus::Json& b){
    return nlohmann::json::parse(a.dump())==nlohmann::json::parse(b.dump());
  };
  if(transition.is_null()){
    require(source==target,"Zn checkpoint numerical contract differs");
    return;
  }
  // An explicit transition authenticates both sides. It does not rewrite
  // the saved MPS, weaken a physical tolerance, or bypass payload validation.
  require(transition.is_object()&&transition.size()==4&&
      transition.value("schema","")=="sam.zn_resume.numerics_transition.v1"&&
      transition.contains("source")&&transition.contains("target")&&
      transition.contains("reason")&&transition.at("reason").is_string(),
      "Zn checkpoint transition schema invalid");
  const auto& reason=transition.at("reason").get_ref<const std::string&>();
  require(!reason.empty()&&reason.size()<=1024&&equal(transition.at("source"),source)&&
      equal(transition.at("target"),target)&&!equal(source,target),
      "Zn checkpoint transition identity differs");
  for(const auto* policy:{&source,&target})
    require(policy->is_object()&&policy->size()==2&&
        policy->value("schema","")=="sam.zn_swap.numerical_contract.v1"&&
        policy->contains("settings")&&policy->at("settings").is_object(),
        "Zn checkpoint transition policy invalid");
  auto before=source.at("settings"),after=target.at("settings");
  constexpr std::array<const char*,5> algorithm_keys{
      "SAM_ZN_BOUNDARY_CERT","SAM_ZN_SVD_RETRY_PREFIX","prefix_retry_policy",
      "SAM_ZN_SVD_LIGHTWEIGHT","state_validation_policy"};
  for(const char* key:algorithm_keys){before.erase(key);after.erase(key);}
  require(equal(before,after),"Zn checkpoint transition changes protected numerical settings");
  const auto& chosen=target.at("settings");
  require(chosen.value("SAM_ZN_SVD_BOUNDED_RETRY","")=="1"&&
      chosen.value("SAM_ZN_SVD_RETRY_PREFIX","")=="1"&&
      chosen.value("prefix_retry_policy","")=="ordered_power_prefix_width_v3"&&
      chosen.value("SAM_ZN_BOUNDARY_CERT","")=="0"&&
      chosen.value("SAM_ZN_SVD_LIGHTWEIGHT","")=="1"&&
      chosen.value("state_validation_policy","")=="independent_complex_gaussian_1024_v1",
      "Zn checkpoint transition requires validated ordered fast/slow policy");
}
}
