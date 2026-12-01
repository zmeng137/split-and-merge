#ifndef SAM_APP_SAM_GENERIC_MPI_BACKEND_BUILDER_H_
#define SAM_APP_SAM_GENERIC_MPI_BACKEND_BUILDER_H_

#include "app/sam_distributed_product_runtime.h"
#include "platform/product_platform_build_identity.h"

#include <mpi.h>

#include <cstddef>
#include <filesystem>
#include <optional>

namespace sam::app {

/// Qualified generic-MPI backend used by all portable product entrypoints.
class SamGenericMpiBackendBuilder final
    : public SamDistributedProductBackendBuilder {
 public:
  SamDistributedProductBackends Build(
      const SamDistributedCliCommand &command,
      const sam::platform::PreparedProductPlatformValidation &validation,
      sam::platform::MpiCollectiveTransport &transport,
      const sam::distributed::ProcessGroupPlacement &placement,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      sam::benchmark::PerformanceProfileRecorder
          *performance_profile) override;
};

enum class SamStage6BackendKind { kLocalOneRank, kGenericMpi };

/// Rejects unused N=1 validation and unqualified N>=2 execution.
SamStage6BackendKind SelectStage6BackendKind(
    std::size_t world_size,
    const std::optional<std::filesystem::path> &platform_validation,
    sam::platform::CompiledProductPlatformKind compiled_platform_kind);

}  // namespace sam::app

#endif  // SAM_APP_SAM_GENERIC_MPI_BACKEND_BUILDER_H_
