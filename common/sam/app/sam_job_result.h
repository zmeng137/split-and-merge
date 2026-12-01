#ifndef SAM_APP_SAM_JOB_RESULT_H_
#define SAM_APP_SAM_JOB_RESULT_H_

#include "app/sam_job_contract.h"

#include <cstddef>
#include <filesystem>
#include <string>

namespace sam { class VerifiedStage6BundleReceipt; }

namespace sam::app {

enum class SamJobCompletionStatus {
  kRunningStage6,
  kRunningMeasurement,
  kComplete,
  kCompletedWithWarnings,
  kFailedStage6,
  kFailedMeasurement,
};

const char *SamJobCompletionStatusName(
    SamJobCompletionStatus status) noexcept;

/// Creates a previously absent root and records the canonical input.
void InitializeSamJobResult(const SamJobRequest &job);

/// Atomically replaces only the top-level status document.
void WriteSamJobStatus(const SamJobRequest &job,
                       SamJobCompletionStatus status,
                       const std::string &message = {});

/// Verifies both immutable children, binds their manifests, and creates SUCCESS.
void PublishSamJobSuccess(const SamJobRequest &job,
                          std::size_t logical_size,
                          SamJobCompletionStatus status);

/// Reuses this transaction's unchanged Stage 6 verification; measurement stays detached.
void PublishSamJobSuccess(const SamJobRequest& job, std::size_t logical_size,
    SamJobCompletionStatus status, const sam::VerifiedStage6BundleReceipt& verified_stage6);

/// Removes only success evidence owned by this new root and writes failure.
void RollbackSamJobSuccess(const SamJobRequest &job,
                           SamJobCompletionStatus failure_status,
                           const std::string &message);

}  // namespace sam::app

#endif  // SAM_APP_SAM_JOB_RESULT_H_
