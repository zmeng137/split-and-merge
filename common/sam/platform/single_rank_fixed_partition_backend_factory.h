#ifndef SAM_PLATFORM_SINGLE_RANK_FIXED_PARTITION_BACKEND_FACTORY_H_
#define SAM_PLATFORM_SINGLE_RANK_FIXED_PARTITION_BACKEND_FACTORY_H_

#include "distributed/fixed_partition_backend_factory.h"
#include "local/local_math_backend.h"
#include "platform/single_rank_qualification.h"

#include <cstddef>
#include <string>

namespace sam::platform {

/// Explicit non-MPI evidence for the portable one-rank product stack.
struct SingleRankBackendOptions {
  VerifiedSingleRankQualification qualification;
  std::size_t per_rank_safety_reserve_bytes;
};

/// Builds the portable one-rank product stack. This translation unit does not
/// reference MPI or ScaLAPACK and therefore remains usable on ordinary PCs.
sam::distributed::FixedPartitionBackendFactory
BuildSingleRankFixedPartitionBackendFactory(
    SingleRankBackendOptions options,
    sam::local::LocalMathBackend local_math);

}  // namespace sam::platform

#endif  // SAM_PLATFORM_SINGLE_RANK_FIXED_PARTITION_BACKEND_FACTORY_H_
