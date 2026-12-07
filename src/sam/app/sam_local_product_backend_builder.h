#ifndef SAM_APP_SAM_LOCAL_PRODUCT_BACKEND_BUILDER_H_
#define SAM_APP_SAM_LOCAL_PRODUCT_BACKEND_BUILDER_H_

#include "app/sam_distributed_product_runtime.h"

namespace sam::app {

/// The single qualification truth source shared by both local product CLIs.
class SamLocalProductBackendBuilder final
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

}  // namespace sam::app

#endif  // SAM_APP_SAM_LOCAL_PRODUCT_BACKEND_BUILDER_H_
