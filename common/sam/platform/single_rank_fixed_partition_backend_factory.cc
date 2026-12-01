#include "platform/single_rank_fixed_partition_backend_factory.h"

#include "distributed/distributed_svd_backend.h"
#include "local/local_errors.h"
#include "platform/lapack_single_rank_orthogonalization_provider.h"
#include "platform/single_rank_core_construction_provider.h"

#include <memory>
#include <utility>
#include <vector>

namespace sam::platform {

sam::distributed::FixedPartitionBackendFactory
BuildSingleRankFixedPartitionBackendFactory(
    SingleRankBackendOptions options,
    sam::local::LocalMathBackend local_math) {
  if (options.per_rank_safety_reserve_bytes == 0) {
    throw sam::local::LocalInputError(
        "single-rank product backend options are incomplete");
  }
  const auto &evidence = options.qualification.evidence();
  const auto &descriptor = local_math.descriptor();
  if (evidence.math_kind != descriptor.kind ||
      evidence.math_backend_name != descriptor.name ||
      evidence.integer_abi != descriptor.integer_abi ||
      evidence.complex128_bytes != descriptor.complex128_bytes ||
      evidence.complex128_alignment != descriptor.complex128_alignment) {
    throw sam::local::LocalInputError(
        "single-rank product backend no longer matches qualification");
  }
  auto orthogonalization =
      BuildLapackSingleRankOrthogonalizationProvider(
          local_math, options.qualification);
  auto core = BuildSingleRankCoreConstructionProvider(
      local_math, options.qualification);
  std::vector<std::unique_ptr<sam::distributed::DistributedSvdBackend>> none;
  return sam::distributed::BuildFixedPartitionBackendFactory(
      {{"local-lapack", std::move(local_math)}},
      sam::distributed::BuildDistributedSvdBackendSet(std::move(none)),
      std::move(orthogonalization), std::move(core),
      sam::distributed::BuildLocalReferenceDistributedGemmBackend());
}

}  // namespace sam::platform
