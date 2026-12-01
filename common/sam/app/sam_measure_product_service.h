#ifndef SAM_APP_SAM_MEASURE_PRODUCT_SERVICE_H_
#define SAM_APP_SAM_MEASURE_PRODUCT_SERVICE_H_

#include "measurement/measurement_contracts.h"
#include "measurement/sampling_execution_plan.h"
#include "measurement/measurement_recovery.h"

#include "json.hpp"

#include <mpi.h>

#include <cstddef>
#include <filesystem>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::app {

/// Parsed Stage 7 input shared by the standalone and total-job frontends.
struct SamMeasureProductRequest final {
  std::filesystem::path stage6_result;
  measurement::MeasurementRequest measurement;
  nlohmann::ordered_json measurement_document;
  std::size_t memory_bytes_per_rank;
  measurement::SamplingParallelismRequest sampling_parallelism;
  std::filesystem::path result_directory;
  sam::benchmark::PerformanceProfileRecorder *performance_profile = nullptr;
};

struct SamMeasureProductResult final {
  bool completed_with_warnings;
  std::filesystem::path result_directory;
};

/// Recovers one immutable Stage 6 bundle and publishes one measurement bundle.
SamMeasureProductResult RunAndPublishMeasurementProduct(
    const SamMeasureProductRequest &request, MPI_Comm world);

/// Measures the immutable final native generation using its existing read lease.
/// Shares the caller's ledger and transport; performs no checkpoint or bundle read.
SamMeasureProductResult RunAndPublishResidentMeasurementProduct(
    const SamMeasureProductRequest &request,
    const distributed::CommittedGenerationSnapshot &frozen,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger, MPI_Comm world);

}  // namespace sam::app

#endif  // SAM_APP_SAM_MEASURE_PRODUCT_SERVICE_H_
