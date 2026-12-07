#ifndef SAM_MPO_MEASUREMENT_NATIVE_QUERY_INPUT_H_
#define SAM_MPO_MEASUREMENT_NATIVE_QUERY_INPUT_H_
#include "native_mpo.h"
#include "json.hpp"
namespace sam::mpo_measurement {
MpoQuery ReadQuery(const platform::ScalapackNativeGemm&,const nlohmann::ordered_json& trusted_task);
MpoQuery ReadPhysicalQuery(const platform::ScalapackNativeGemm&,const nlohmann::ordered_json& trusted_task);
}
#endif
