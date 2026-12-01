#ifndef SAM_APP_SAM_JOB_PRODUCT_SERVICE_H_
#define SAM_APP_SAM_JOB_PRODUCT_SERVICE_H_

#include "app/sam_distributed_product_runtime.h"
#include "app/sam_job_contract.h"
#include "app/sam_job_result.h"

#include <mpi.h>

#include <filesystem>
#include <optional>

namespace sam::app {

struct SamJobProductResult final {
  SamJobCompletionStatus status;
  std::filesystem::path result_root;
};

/// Selects the qualified production backend from the actual MPI world size.
SamJobProductResult RunSamJobProduct(const SamJobRequest &job,
                                     MPI_Comm world,
                                     std::optional<std::filesystem::path>
                                         layer_gate_root = std::nullopt,
                                     std::optional<
                                         sam::platform::ThreadRuntimePreflightPaths>
                                         thread_runtime_preflight =
                                             std::nullopt,
                                     sam::benchmark::PerformanceProfileRecorder
                                         *performance_profile = nullptr,
                                     const SamDistributedExecutionExtension
                                         *execution_extension = nullptr);

#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
struct SamJobProductDiagnostics final {
  sam::distributed::DistributedRunObserver *observer = nullptr;
  const sam::distributed::DistributedWithinBlockGateTestHooks
      *within_block_hooks = nullptr;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
};

SamJobProductResult RunSamJobProductWithDiagnosticsForTest(
    const SamJobRequest &job, MPI_Comm world,
    std::optional<std::filesystem::path> layer_gate_root,
    std::optional<sam::platform::ThreadRuntimePreflightPaths>
        thread_runtime_preflight,
    const SamJobProductDiagnostics &diagnostics);
#endif

#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
/// Test-only dependency seam; it is absent from every production build.
SamJobProductResult RunSamJobProductWithBackendForTest(
    const SamJobRequest &job, MPI_Comm world,
    SamDistributedProductMode mode,
    SamDistributedProductBackendBuilder &backend_builder);

enum class SamJobProductTestFault {
  kNone,
  kFailStage6,
  kFailMeasurement,
  kFailTransition,
  kFailFinalAfterManifest,
  kFailFinalAfterStatus,
};
void SetSamJobProductTestFault(SamJobProductTestFault fault) noexcept;
#endif

}  // namespace sam::app

#endif  // SAM_APP_SAM_JOB_PRODUCT_SERVICE_H_
