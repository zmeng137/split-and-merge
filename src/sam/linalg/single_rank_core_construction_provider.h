#ifndef SAM_PLATFORM_SINGLE_RANK_CORE_CONSTRUCTION_PROVIDER_H_
#define SAM_PLATFORM_SINGLE_RANK_CORE_CONSTRUCTION_PROVIDER_H_

#include "parallel/distributed_core_construction.h"
#include "linalg/local_math_backend.h"
#include "runtime/single_rank_qualification.h"

namespace sam::platform {

/// Builds the product one-rank two-site core provider. The local math backend
/// is owned to bind the provider identity to the same qualified product stack.
sam::distributed::DistributedCoreConstructionBackend
BuildSingleRankCoreConstructionProvider(
    sam::local::LocalMathBackend backend,
    const VerifiedSingleRankQualification &qualification);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SINGLE_RANK_CORE_CONSTRUCTION_PROVIDER_H_
