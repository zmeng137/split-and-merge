#include "app/sam_job_result.h"

#include "contracts/sha256.h"
#include "experiment/stage6_result_bundle.h"
#include "measurement/measurement_result_bundle.h"

#include "json.hpp"

#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace sam::app {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

std::atomic<std::uint64_t> g_temp_counter{0};

std::string JsonBytes(const ordered_json &document) {
  return document.dump() + "\n";
}

std::string ReadText(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open SAM job result file");
  std::ostringstream stream;
  stream << input.rdbuf();
  if (input.bad()) throw std::runtime_error("cannot read SAM job result file");
  return stream.str();
}

void WriteNew(const fs::path &path, const std::string &bytes) {
  if (fs::exists(path)) {
    throw std::invalid_argument("SAM job result file already exists");
  }
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) throw std::runtime_error("cannot create SAM job result file");
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.close();
  if (!output) throw std::runtime_error("cannot write SAM job result file");
}

void WriteAtomicReplace(const fs::path &path, const std::string &bytes) {
  const auto sequence = g_temp_counter.fetch_add(1, std::memory_order_relaxed);
  const fs::path temporary =
      path.parent_path() /
      ("." + path.filename().string() + ".tmp-" +
       std::to_string(static_cast<unsigned long long>(::getpid())) + "-" +
       std::to_string(sequence));
  if (fs::exists(temporary)) {
    throw std::runtime_error("SAM job status staging path already exists");
  }
  bool renamed = false;
  try {
    WriteNew(temporary, bytes);
    fs::rename(temporary, path);
    renamed = true;
  } catch (...) {
    if (!renamed) {
      std::error_code ignored;
      fs::remove(temporary, ignored);
    }
    throw;
  }
}

ordered_json StatusDocument(const SamJobRequest &job,
                            const SamJobCompletionStatus status,
                            const std::string &message) {
  ordered_json document{{"schema", "sam.job_status.v1"},
                        {"job_id", job.job_id},
                        {"status", SamJobCompletionStatusName(status)}};
  if (!message.empty()) document["message"] = message;
  return document;
}

std::string FileDigest(const fs::path &path) {
  return Sha256Hex(ComputeFileSha256(path));
}

void VerifyTopManifest(const fs::path &path,
                       const ordered_json &expected) {
  const ordered_json actual = ordered_json::parse(ReadText(path));
  if (actual != expected ||
      actual.value("schema", std::string{}) != "sam.job_manifest.v1") {
    throw std::runtime_error("SAM job manifest detached verification failed");
  }
}

}  // namespace

const char *SamJobCompletionStatusName(
    const SamJobCompletionStatus status) noexcept {
  switch (status) {
    case SamJobCompletionStatus::kRunningStage6:
      return "RunningStage6";
    case SamJobCompletionStatus::kRunningMeasurement:
      return "RunningMeasurement";
    case SamJobCompletionStatus::kComplete:
      return "Complete";
    case SamJobCompletionStatus::kCompletedWithWarnings:
      return "CompletedWithWarnings";
    case SamJobCompletionStatus::kFailedStage6:
      return "FailedStage6";
    case SamJobCompletionStatus::kFailedMeasurement:
      return "FailedMeasurement";
  }
  return "Unknown";
}

void InitializeSamJobResult(const SamJobRequest &job) {
  const fs::path parent = job.output_root.parent_path().empty()
                              ? fs::path(".")
                              : job.output_root.parent_path();
  if (job.output_root.empty() || job.output_root.filename().empty() ||
      !fs::is_directory(parent) || fs::exists(job.output_root)) {
    throw std::invalid_argument(
        "SAM job output root must be new with an existing parent");
  }
  if (!fs::create_directory(job.output_root)) {
    throw std::runtime_error("cannot reserve SAM job output root");
  }
  try {
    WriteNew(job.output_root / "input_job.json",
             JsonBytes(job.canonical_document));
    WriteAtomicReplace(
        job.output_root / "status.json",
        JsonBytes(StatusDocument(job, SamJobCompletionStatus::kRunningStage6,
                                 {})));
  } catch (...) {
    std::error_code ignored;
    fs::remove_all(job.output_root, ignored);
    throw;
  }
}

void WriteSamJobStatus(const SamJobRequest &job,
                       const SamJobCompletionStatus status,
                       const std::string &message) {
  if (!fs::is_directory(job.output_root) ||
      !fs::is_regular_file(job.output_root / "input_job.json")) {
    throw std::invalid_argument("SAM job output root is not initialized");
  }
  WriteAtomicReplace(job.output_root / "status.json",
                     JsonBytes(StatusDocument(job, status, message)));
}

namespace {

enum class SuccessPublicationFault {
  kNone,
  kAfterManifest,
  kAfterStatus,
};

void PublishSamJobSuccessImpl(const SamJobRequest &job,
                              const std::size_t logical_size,
                              const SamJobCompletionStatus status,
                              const SuccessPublicationFault fault,
                              const VerifiedStage6BundleReceipt* verified_stage6 = nullptr) {
  if (logical_size == 0 ||
      (status != SamJobCompletionStatus::kComplete &&
       status != SamJobCompletionStatus::kCompletedWithWarnings)) {
    throw std::invalid_argument("SAM job success state is invalid");
  }
  const fs::path stage6 = job.output_root / "stage6";
  const fs::path measurement = job.output_root / "measurement";
  if (verified_stage6) VerifyStage6ResultBundleUnchanged(*verified_stage6, stage6);
  else VerifyStage6ResultBundle(stage6);
  if (job.measurement.enabled) {
    measurement::VerifyMeasurementResultBundle(measurement);
  } else if (fs::exists(measurement)) {
    throw std::runtime_error("disabled measurement has unexpected output");
  }
  ordered_json manifest{
      {"schema", "sam.job_manifest.v1"},
      {"job_id", job.job_id},
      {"job_input_sha256", FileDigest(job.output_root / "input_job.json")},
      {"logical_size", logical_size},
      {"stage6_bundle_manifest_sha256",
       (verified_stage6 ? verified_stage6->manifest_sha256() : FileDigest(stage6 / "bundle_manifest.json"))},
      {"measurement_manifest_sha256", nullptr},
      {"status", SamJobCompletionStatusName(status)}};
  if (job.measurement.enabled) {
    manifest["measurement_manifest_sha256"] =
        FileDigest(measurement / "measurement_manifest.json");
  } else {
    manifest["measurement_status"] = "not_requested";
  }
  WriteNew(job.output_root / "job_manifest.json", JsonBytes(manifest));
  VerifyTopManifest(job.output_root / "job_manifest.json", manifest);
  if (fault == SuccessPublicationFault::kAfterManifest) {
    throw std::runtime_error("injected failure after SAM job manifest");
  }
  WriteSamJobStatus(job, status);
  const ordered_json final_status =
      ordered_json::parse(ReadText(job.output_root / "status.json"));
  if (final_status.value("status", std::string{}) !=
      SamJobCompletionStatusName(status)) {
    throw std::runtime_error("SAM job final status verification failed");
  }
  if (fault == SuccessPublicationFault::kAfterStatus) {
    throw std::runtime_error("injected failure after SAM job final status");
  }
  if (verified_stage6) VerifyStage6ResultBundleUnchanged(*verified_stage6, stage6);
  WriteNew(job.output_root / "SUCCESS",
           FileDigest(job.output_root / "job_manifest.json") + "\n");
}

}  // namespace

void PublishSamJobSuccess(const SamJobRequest &job,
                          const std::size_t logical_size,
                          const SamJobCompletionStatus status) {
  PublishSamJobSuccessImpl(job, logical_size, status,
                           SuccessPublicationFault::kNone);
}

#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
void PublishSamJobSuccessWithTestFault(
    const SamJobRequest &job, const std::size_t logical_size,
    const SamJobCompletionStatus status,
    const SamJobSuccessPublicationTestFault fault) {
  PublishSamJobSuccessImpl(
      job, logical_size, status,
      fault == SamJobSuccessPublicationTestFault::kAfterManifest
          ? SuccessPublicationFault::kAfterManifest
          : SuccessPublicationFault::kAfterStatus);
}
#endif

void PublishSamJobSuccess(const SamJobRequest& job, const std::size_t logical_size,
    const SamJobCompletionStatus status, const sam::VerifiedStage6BundleReceipt& verified_stage6) {
  PublishSamJobSuccessImpl(job, logical_size, status, SuccessPublicationFault::kNone, &verified_stage6);
}

void RollbackSamJobSuccess(const SamJobRequest &job,
                           const SamJobCompletionStatus failure_status,
                           const std::string &message) {
  if (failure_status != SamJobCompletionStatus::kFailedStage6 &&
      failure_status != SamJobCompletionStatus::kFailedMeasurement) {
    throw std::invalid_argument("SAM job rollback status is not a failure");
  }
  for (const fs::path &path : {job.output_root / "SUCCESS",
                              job.output_root / "job_manifest.json"}) {
    std::error_code error;
    fs::remove(path, error);
    if (error || fs::exists(path)) {
      throw std::runtime_error("cannot rollback SAM job success evidence");
    }
  }
  WriteSamJobStatus(job, failure_status, message);
}

}  // namespace sam::app
