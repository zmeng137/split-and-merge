#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace sam::platform::detail {
inline bool ParseSectorCompletionEnabled(const char* text){
  if(!text||std::string(text)=="legacy")return false;
  if(std::string(text)=="completion")return true;
  throw std::invalid_argument("SAM_ZN_SECTOR_BALANCE must be legacy or completion");
}
struct SectorCompletionPolicy {
  std::size_t maximum_node_bytes=0;
  bool row_cache=false,adjoint_cache=false;
};
inline SectorCompletionPolicy ParseSectorCompletionPolicy(const char* balance,
    const char* node_bytes,const char* cache,const char* adjoint){
  SectorCompletionPolicy out;
  if(!ParseSectorCompletionEnabled(balance)){
    if(node_bytes)throw std::invalid_argument("sector numerical node allowance requires completion policy");
    return out;
  }
  if(!node_bytes||!*node_bytes)
    throw std::invalid_argument("completion policy requires SAM_ZN_SECTOR_NODE_MAX_BYTES");
  for(const char* p=node_bytes;*p;++p){
    if(*p<'0'||*p>'9'||out.maximum_node_bytes>(std::numeric_limits<std::size_t>::max()-(*p-'0'))/10)
      throw std::invalid_argument("invalid completion numerical node allowance");
    out.maximum_node_bytes=out.maximum_node_bytes*10+(*p-'0');
  }
  if(!out.maximum_node_bytes||out.maximum_node_bytes==std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("completion numerical node allowance must be positive and finite");
  const auto flag=[](const char* value){
    if(!value||std::string(value)=="0")return false;
    if(std::string(value)=="1")return true;
    throw std::invalid_argument("SVD cache settings must be 0 or 1");
  };
  out.row_cache=flag(cache);out.adjoint_cache=flag(adjoint);
  return out;
}
}  // namespace sam::platform::detail
