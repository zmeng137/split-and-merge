#ifndef SAM_PLATFORM_LAPACK_SINGLE_RANK_ORTHOGONALIZATION_PROVIDER_H_
#define SAM_PLATFORM_LAPACK_SINGLE_RANK_ORTHOGONALIZATION_PROVIDER_H_

#include "distributed/distributed_orthogonalization.h"
#include "local/local_math_backend.h"
#include "platform/single_rank_qualification.h"

namespace sam::platform {

/// Builds a one-rank QR/LQ provider backed by an owned Complex128 LP64 LAPACK
/// dispatch. Multi-rank layouts are rejected rather than silently gathered.
sam::distributed::DistributedOrthogonalizationBackend
BuildLapackSingleRankOrthogonalizationProvider(
    sam::local::LocalMathBackend backend,
    const VerifiedSingleRankQualification &qualification);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_LAPACK_SINGLE_RANK_ORTHOGONALIZATION_PROVIDER_H_
