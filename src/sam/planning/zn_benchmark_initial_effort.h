#pragma once
#include "symmetry/zn_partial_effort.h"

#include <charconv>
#include <string_view>

namespace sam::local {
struct ZnBenchmarkInitialEffort {
  std::size_t prefix=0,width=0,powers=0;
  bool refuse_complete=false;

  ZnPrefixEffort Prefix(ZnPrefixEffort baseline,std::size_t chi,std::size_t rank) const {
    if(!prefix||!rank)return baseline;
    if(prefix>chi||prefix>=width||!ZnPartialWidthAdmitted(rank,prefix,width-prefix,true))
      throw std::invalid_argument("requested Zn initial width/prefix exceeds chi or partial shape limits");
    return {prefix,width-prefix,baseline.baseline};
  }
};

inline ZnBenchmarkInitialEffort ReadZnBenchmarkEffort(
    const char* prefix,const char* width,const char* powers,const char* refuse_complete) {
  ZnBenchmarkInitialEffort result;
  if(refuse_complete){
    const std::string_view value(refuse_complete);
    if(value!="0"&&value!="1")
      throw std::invalid_argument("SAM_ZN_SVD_BENCHMARK_NO_COMPLETE must be 0 or 1");
    result.refuse_complete=value=="1";
  }
  if(!prefix&&!width&&!powers)return result;
  if(!prefix||!width||!powers||!result.refuse_complete)
    throw std::invalid_argument("Zn initial effort requires prefix, width, powers and benchmark no-complete");
  const auto read=[](std::string_view input){
    std::size_t value=0;
    const auto end=input.data()+input.size();
    const auto parsed=std::from_chars(input.data(),end,value);
    if(parsed.ec!=std::errc{}||parsed.ptr!=end||!value)
      throw std::invalid_argument("Zn initial effort requires positive decimal integers");
    return value;
  };
  result.prefix=read(prefix);
  result.width=read(width);
  result.powers=read(powers);
  if(result.powers!=2&&result.powers!=4&&result.powers!=8&&result.powers!=16)
    throw std::invalid_argument("Zn initial powers must be 2, 4, 8 or 16");
  return result;
}
}  // namespace sam::local
