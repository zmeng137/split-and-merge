#ifndef SAM_MEASUREMENT_MEASUREMENT_SESSION_H_
#define SAM_MEASUREMENT_MEASUREMENT_SESSION_H_

#include "measurement/born_sampling.h"
#include "measurement/measurement_contracts.h"
#include "measurement/measurement_recovery.h"
#include "measurement/truncation_diagnostics.h"

#include "json.hpp"

#include <memory>
#include <optional>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::measurement {

struct MeasurementRunResult final {
  nlohmann::ordered_json scientific_result;
  std::optional<SamplingResult> sampling;
  nlohmann::ordered_json execution_runtime;
  TruncationDiagnostics truncation;
  double measured_norm2;
  bool completed_with_warnings;
};

MeasurementRunResult RunMeasurementSession(
    const MeasurementRequest &request, const MeasurementSnapshot &snapshot,
    const TransferOptions &options,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

/// Runs one session with an explicit rank-ordered sampling runtime request.
MeasurementRunResult RunMeasurementSession(
    const MeasurementRequest &request, const MeasurementSnapshot &snapshot,
    const TransferOptions &options,
    const SamplingRuntimeRequest &sampling_runtime,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile =
        nullptr);

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_MEASUREMENT_SESSION_H_
