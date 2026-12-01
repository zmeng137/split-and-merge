#pragma once
#include "contracts/torus_ising.h"
namespace sam::mpo_measurement {
// JSON objects are unordered. The authenticated source bytes are hashed before
// this comparison, which must not depend on a controller's dictionary order.
inline bool SavedMetadataMatches(const torus::Json& a,const torus::Json& b){
  return a.is_object()&&b.is_object()&&nlohmann::json(a)==nlohmann::json(b);
}
}
