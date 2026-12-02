#ifndef SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_
#define SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/distributed_checkpoint.h"

#include <cstddef>

namespace sam::app {

inline constexpr char kSamProductProcessGroupId[] = "sam-product-world-v1";

}  // namespace sam::app

#endif  // SAM_APP_SAM_PRODUCT_RECOVERY_PLACEMENT_H_
