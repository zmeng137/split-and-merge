#include "benchmark/profiled_external_call.h"
#include "app/sam_job_product_service.h"
#include "platform/result_directory_publication.h"

#include "app/distributed_layer_file_gate.h"
#include "app/sam_generic_mpi_backend_builder.h"
#include "app/sam_local_product_backend_builder.h"
#include "app/sam_measure_product_service.h"
#include "app/sam_stage6_product_service.h"
#include "experiment/stage6_result_bundle.h"

#include "json.hpp"

#include <mpi.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace sam::app {
namespace {

namespace fs = std::filesystem;
using nlohmann::ordered_json;

#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
std::atomic<SamJobProductTestFault> g_test_fault{
    SamJobProductTestFault::kNone};
#endif

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw std::runtime_error(message);
}

void AgreeJob(const SamJobRequest &job, MPI_Comm world,
              const std::size_t logical_size) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Allreduce(&job.fingerprint, &minimum, 1, MPI_UINT64_T,
                           MPI_MIN, world); }),
             "SAM job fingerprint minimum failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Allreduce(&job.fingerprint, &maximum, 1, MPI_UINT64_T,
                           MPI_MAX, world); }),
             "SAM job fingerprint maximum failed");
  if (minimum != maximum) {
    throw std::invalid_argument("SAM job differs across MPI ranks");
  }
  if (logical_size != job.stage6.expected_mpi_ranks) {
    throw std::invalid_argument(
        "actual MPI world size does not match expected_mpi_ranks");
  }
}

template <class Operation>
bool TryRankZeroOperation(const int rank, MPI_Comm world,
                          const char *message, Operation operation) {
  int succeeded = 1;
  if (rank == 0) {
    try {
      operation();
    } catch (const std::exception &error) {
      succeeded = 0;
      std::cerr << message << ": " << error.what() << '\n';
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Bcast(&succeeded, 1, MPI_INT, 0, world); }), message);
  return succeeded == 1;
}

template <class Operation>
void RunRankZeroOperation(const int rank, MPI_Comm world,
                          const char *message, Operation operation) {
  if (!TryRankZeroOperation(rank, world, message, std::move(operation))) {
    throw std::runtime_error(message);
  }
}

bool AgreeStageSuccess(const bool local_success, MPI_Comm world,
                       const char *message) {
  const int local = local_success ? 1 : 0;
  int global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, world); }),
             message);
  return global == 1;
}

void PrepareCheckpointRoot(const SamJobRequest &job) {
  if (fs::exists(job.stage6.checkpoint_root)) {
    if (!fs::is_directory(job.stage6.checkpoint_root)) {
      throw std::invalid_argument("SAM job checkpoint_root is not a directory");
    }
    return;
  }
  const fs::path parent = job.stage6.checkpoint_root.parent_path().empty()
                              ? fs::path(".")
                              : job.stage6.checkpoint_root.parent_path();
  if (!fs::is_directory(parent) ||
      !fs::create_directory(job.stage6.checkpoint_root)) {
    throw std::invalid_argument(
        "SAM job checkpoint_root requires an existing parent");
  }
}

void PrepareLayerGateRoot(const fs::path &root) {
  if (!root.is_absolute() || !fs::is_directory(root) ||
      fs::directory_iterator(root) != fs::directory_iterator()) {
    throw std::invalid_argument(
        "SAM layer gate root must be an existing empty absolute directory");
  }
  if (!fs::create_directory(root / "ready") ||
      !fs::create_directory(root / "control")) {
    throw std::runtime_error("SAM layer gate directories could not be created");
  }
}

ordered_json SourceManifest(const SamJobRequest &job) {
  const char* mode = "embedded_circuit_ir_v2";
  switch (job.circuit_source) {
    case SamJobCircuitSource::kExperiment: mode="embedded_experiment"; break;
    case SamJobCircuitSource::kQsim: mode="embedded_qsim"; break;
    case SamJobCircuitSource::kQsimPackage: mode="embedded_qsim_package"; break;
    case SamJobCircuitSource::kQasm: mode="embedded_qasm"; break;
    case SamJobCircuitSource::kCircuitIrV2: break;
  }
  ordered_json result{{"schema", "sam.stage6.source_manifest.v1"},
          {"source_mode", mode},
          {"job_id", job.job_id},
          {"job_fingerprint", job.fingerprint}};
  if (job.qsim_import_receipt) result["qsim_import"] = *job.qsim_import_receipt;
  if (job.qasm_import_receipt) result["qasm_import"] = *job.qasm_import_receipt;
  return result;
}

ordered_json RunManifest(const SamJobRequest &job,
                         const std::size_t logical_size) {
  ordered_json manifest{{"schema", "sam.stage6.run_manifest.v1"},
                        {"runner", "sam-job"},
                        {"job_id", job.job_id},
                        {"logical_size", logical_size},
                        {"expected_mpi_ranks",
                         job.stage6.expected_mpi_ranks},
                        {"partition_kind",
                         job.partition_kind ==
                                 SamJobPartitionKind::kDynamicColumnProgram
                             ? (job.dynamic_partition_schedule.has_value() &&
                                        job.dynamic_partition_schedule->unit ==
                                            distributed::PartitionUnit::kRows
                                    ? "dynamic-row-program"
                                    : "dynamic-column-program")
                             : "fixed"},
                        {"performance_profile",
                         {{"schema",
                           "sam.performance_profile.request.v1"},
                          {"enabled",
                           job.stage6.performance_profile_enabled}}}};
  if (job.stage6.mps_output != distributed::MpsOutputPolicy::kFull) {
    manifest["mps_output"] =
        job.stage6.mps_output == distributed::MpsOutputPolicy::kFinal
            ? "final" : job.stage6.mps_output == distributed::MpsOutputPolicy::kLatest
                            ? "latest" : "interval";
    if (job.stage6.mps_output == distributed::MpsOutputPolicy::kInterval) {
      manifest["mps_every_layers"] = job.stage6.mps_every_layers;
    }
  }
  if (job.dynamic_partition_schedule.has_value()) {
    manifest["dynamic_partition_schedule"] =
        distributed::ToCanonicalJson(*job.dynamic_partition_schedule, true);
  }
  manifest["requested_memory_bytes_per_rank"] =
      job.stage6.memory_bytes_per_rank.has_value()
          ? ordered_json(*job.stage6.memory_bytes_per_rank)
          : ordered_json(nullptr);
  manifest["scheduler_allocation_limit_bytes"] =
      job.stage6.scheduler_allocation_limit_bytes.has_value()
          ? ordered_json(*job.stage6.scheduler_allocation_limit_bytes)
          : ordered_json(nullptr);
  return manifest;
}

bool InjectStage6Failure() noexcept {
#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
  return g_test_fault.load(std::memory_order_relaxed) ==
         SamJobProductTestFault::kFailStage6;
#else
  return false;
#endif
}

bool InjectMeasurementFailure() noexcept {
#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
  return g_test_fault.load(std::memory_order_relaxed) ==
         SamJobProductTestFault::kFailMeasurement;
#else
  return false;
#endif
}

bool InjectTransitionFailure() noexcept {
#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
  return g_test_fault.load(std::memory_order_relaxed) ==
         SamJobProductTestFault::kFailTransition;
#else
  return false;
#endif
}

#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
bool InjectFinalAfterManifest() noexcept {
  return g_test_fault.load(std::memory_order_relaxed) ==
         SamJobProductTestFault::kFailFinalAfterManifest;
}

bool InjectFinalAfterStatus() noexcept {
  return g_test_fault.load(std::memory_order_relaxed) ==
         SamJobProductTestFault::kFailFinalAfterStatus;
}
#endif

}  // namespace

static SamJobProductResult RunSamJobProductWithBackendImpl(
    const SamJobRequest &job, MPI_Comm world,
    const SamDistributedProductMode mode,
    SamDistributedProductBackendBuilder &backend_builder,
    const std::optional<fs::path> &layer_gate_root,
    const std::optional<sam::platform::ThreadRuntimePreflightPaths>
        &thread_runtime_preflight,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    const SamDistributedExecutionExtension *execution_extension = nullptr
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
    , const SamJobProductDiagnostics *diagnostics = nullptr
#endif
) {
  sam::benchmark::ScopedPerformanceRegion job_profile(
      performance_profile, sam::benchmark::PerformanceRegion::kSamJob);
  int rank = 0;
  int size_value = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Comm_rank(world, &rank); }), "SAM job rank query failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Comm_size(world, &size_value); }), "SAM job size query failed");
  if (size_value <= 0) throw std::runtime_error("SAM job MPI world is empty");
  const std::size_t logical_size = static_cast<std::size_t>(size_value);
  AgreeJob(job, world, logical_size);
  if (job.stage6.performance_profile_enabled !=
      (performance_profile != nullptr)) {
    throw std::invalid_argument(
        "SAM job performance profile request and recorder disagree");
  }
  if ((logical_size == 1 && mode != SamDistributedProductMode::kLocalOneRank) ||
      (logical_size >= 2 && mode != SamDistributedProductMode::kGenericMpi)) {
    throw std::invalid_argument("SAM job backend mode does not match MPI size");
  }
  if (layer_gate_root.has_value() && logical_size < 2) {
    throw std::invalid_argument(
        "SAM layer gate is supported only by the generic MPI job mode");
  }

  if (layer_gate_root.has_value() &&
      job.stage6.mps_output != distributed::MpsOutputPolicy::kFull) {
    throw std::invalid_argument("SAM layer file gate requires mps_output=full");
  }

  std::optional<DistributedLayerFileGate> layer_gate;
  if (layer_gate_root.has_value()) {
    RunRankZeroOperation(rank, world, "SAM layer gate setup failed",
                         [&] { PrepareLayerGateRoot(*layer_gate_root); });
    bool local_gate_succeeded = true;
    try {
      layer_gate.emplace(DistributedLayerFileGateOptions{
          *layer_gate_root, static_cast<std::size_t>(rank), logical_size,
          job.fingerprint});
    } catch (...) {
      local_gate_succeeded = false;
    }
    if (!AgreeStageSuccess(local_gate_succeeded, world,
                           "SAM layer gate construction agreement failed")) {
      throw std::runtime_error("SAM layer gate construction failed");
    }
  }

  RunRankZeroOperation(rank, world, "SAM job output initialization failed",
                       [&job] { InitializeSamJobResult(job); });

  bool stage6_success = true;
  bool resident_measurement_attempted = false;
  bool resident_measurement_succeeded = false;
  std::optional<SamMeasureProductResult> measurement_result;
  std::string stage6_error_message;
  std::optional<SamStage6ProductResult> stage6_result;
  try {
    RunRankZeroOperation(rank, world, "SAM job checkpoint setup failed",
                         [&job] {
                           PrepareCheckpointRoot(job);
                           platform::result_publication::Qualify(job.output_root);
                         });
    if (InjectStage6Failure()) {
      throw std::runtime_error("injected Stage 6 job failure");
    }
    std::optional<SamStage6ProductRequest> stage6_request;
    try {
      SamStage6ProductRequest request;
      request.circuit = job.circuit;
      request.mps_output = job.stage6.mps_output;
      request.mps_every_layers = job.stage6.mps_every_layers;
      request.partition_document = job.partition_document;
      request.checkpoint_root = job.stage6.checkpoint_root;
      request.memory_bytes_per_rank = job.stage6.memory_bytes_per_rank;
      request.scheduler_allocation_limit_bytes =
          job.stage6.scheduler_allocation_limit_bytes;
      request.retention = job.stage6.retention;
      request.norm_every_layers = job.stage6.norm_every_layers;
      request.platform_validation = job.stage6.platform_validation;
      request.source_manifest = SourceManifest(job);
      request.run_manifest = RunManifest(job, logical_size);
      request.result_directory = job.output_root / "stage6";
      request.shared_work_parent = job.output_root;
      request.dynamic_partition_schedule = job.dynamic_partition_schedule;
      request.performance_profile_enabled =
          job.stage6.performance_profile_enabled;
      request.performance_profile = performance_profile;
      request.execution_extension = execution_extension;
      request.checkpoint_strict_readback = job.stage6.checkpoint_strict_readback;
      if (job.measurement.enabled) {
        request.final_state_consumer = [&](const auto& frozen,
            const auto& header, const auto& compiled, auto& transport,
            const auto& ledger) {
          resident_measurement_attempted = true;
          std::optional<SamMeasureProductRequest> resident_request;
          try {
            const auto headroom = ledger->available_headroom();
            const std::size_t admitted = sam::local::CheckedAdd({
                ledger->resident_bytes(), ledger->workspace_bytes(),
                headroom.available_total_bytes.value_or(headroom.available_workspace_bytes)});
            resident_request.emplace(SamMeasureProductRequest{
                job.output_root / "stage6", job.measurement.request,
                job.measurement.request_document, admitted,
                job.measurement.sampling_parallelism,
                job.output_root / "measurement", performance_profile});
          } catch (const std::exception& error) {
            std::cerr << "rank " << rank << ": resident measurement preparation failed: "
                      << error.what() << '\n';
          }
          if (!AgreeStageSuccess(resident_request.has_value(), world,
                  "resident measurement request agreement failed")) return;
          try {
            measurement_result = RunAndPublishResidentMeasurementProduct(
                *resident_request, frozen, header, compiled, transport, ledger, world);
            resident_measurement_succeeded = true;
          } catch (const std::exception& error) {
            std::cerr << "rank " << rank << ": resident measurement failed: "
                      << error.what() << '\n';
          }
          resident_measurement_succeeded = AgreeStageSuccess(
              resident_measurement_succeeded, world,
              "resident measurement completion agreement failed");
        };
      }
      request.gate = layer_gate.has_value() ? &*layer_gate : nullptr;
      request.thread_runtime_preflight = thread_runtime_preflight;
#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
      if (diagnostics != nullptr) {
        request.observer = diagnostics->observer;
        request.within_block_hooks = diagnostics->within_block_hooks;
      }
#endif
      stage6_request.emplace(std::move(request));
    } catch (const std::exception &) {
    }
    if (!AgreeStageSuccess(stage6_request.has_value(), world,
                           "SAM job Stage 6 request agreement failed")) {
      throw std::runtime_error("SAM job Stage 6 request construction failed");
    }
    stage6_result = RunAndPublishStage6Product(
        *stage6_request, world, mode, backend_builder);
  } catch (const std::exception &error) {
    stage6_success = false;
    stage6_error_message = error.what();
    std::cerr << "rank " << rank << ": Stage 6 job failure: "
              << error.what() << '\n';
  }
  if (!AgreeStageSuccess(stage6_success, world,
                         "SAM job Stage 6 completion agreement failed")) {
    RunRankZeroOperation(
        rank, world, "SAM job Stage 6 failure publication failed",
        [&job, &stage6_error_message] {
          WriteSamJobStatus(
              job, SamJobCompletionStatus::kFailedStage6,
              stage6_error_message.empty()
                  ? "Stage 6 failed; measurement was not entered"
                  : stage6_error_message);
        });
    return {SamJobCompletionStatus::kFailedStage6, job.output_root};
  }

  if (resident_measurement_attempted && !resident_measurement_succeeded) {
    RunRankZeroOperation(rank, world, "resident measurement failure status failed",
        [&job] { WriteSamJobStatus(job, SamJobCompletionStatus::kFailedMeasurement,
            "Resident measurement failed; final checkpoint retained"); });
    return {SamJobCompletionStatus::kFailedMeasurement, job.output_root};
  }
  if (job.measurement.enabled && !resident_measurement_attempted) {
    const bool transition_success = TryRankZeroOperation(
        rank, world, "SAM job measurement transition failed",
        [&job, &stage6_result] {
          if (InjectTransitionFailure()) {
            throw std::runtime_error("injected measurement transition failure");
          }
          if (!stage6_result || !stage6_result->verified_bundle)
            throw std::runtime_error("SAM job measurement transition has no Stage 6 receipt");
          VerifyStage6ResultBundleUnchanged(*stage6_result->verified_bundle,
                                           job.output_root / "stage6");
          WriteSamJobStatus(job, SamJobCompletionStatus::kRunningMeasurement);
        });
    if (!transition_success) {
      RunRankZeroOperation(
          rank, world, "SAM job transition failure publication failed",
          [&job] {
            RollbackSamJobSuccess(
                job, SamJobCompletionStatus::kFailedMeasurement,
                "Measurement transition failed; verified Stage 6 retained");
          });
      return {SamJobCompletionStatus::kFailedMeasurement, job.output_root};
    }
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
          sam::benchmark::NativeMpiOperation::kBarrier,
          sam::benchmark::ProfileSourceSite::kSamJobProductService,
          [&]() noexcept { return MPI_Barrier(world); }), "SAM job Stage 6 handoff barrier failed");

    bool measurement_success = true;
    try {
      if (InjectMeasurementFailure()) {
        throw std::runtime_error("injected measurement job failure");
      }
      std::optional<SamMeasureProductRequest> measurement_request;
      try {
        measurement_request.emplace(SamMeasureProductRequest{
            job.output_root / "stage6",
            job.measurement.request,
            job.measurement.request_document,
            stage6_result->resolved_memory_bytes_per_rank,
            job.measurement.sampling_parallelism,
            job.output_root / "measurement", performance_profile});
      } catch (const std::exception &) {
      }
      if (!AgreeStageSuccess(measurement_request.has_value(), world,
                             "SAM job measurement request agreement failed")) {
        throw std::runtime_error(
            "SAM job measurement request construction failed");
      }
      measurement_result =
          RunAndPublishMeasurementProduct(*measurement_request, world);
    } catch (const std::exception &error) {
      measurement_success = false;
      std::cerr << "rank " << rank << ": measurement job failure: "
                << error.what() << '\n';
    }
    if (!AgreeStageSuccess(
            measurement_success, world,
            "SAM job measurement completion agreement failed")) {
      RunRankZeroOperation(
          rank, world, "SAM job measurement failure publication failed",
          [&job] {
            WriteSamJobStatus(job,
                              SamJobCompletionStatus::kFailedMeasurement,
                              "Measurement failed; verified Stage 6 retained");
          });
      return {SamJobCompletionStatus::kFailedMeasurement, job.output_root};
    }
  }

  const bool warnings =
      stage6_result->status == Stage6RunStatus::kCompletedWithWarnings ||
      (measurement_result.has_value() && measurement_result->completed_with_warnings);
  const SamJobCompletionStatus final_status =
      warnings ? SamJobCompletionStatus::kCompletedWithWarnings
               : SamJobCompletionStatus::kComplete;
  sam::benchmark::ScopedPerformanceRegion publication_profile(
      performance_profile,
      sam::benchmark::PerformanceRegion::kFinalJobPublication);
  const bool final_publication_success = TryRankZeroOperation(
      rank, world, "SAM job final publication failed",
      [&job, &stage6_result, logical_size, final_status] {
        if (!stage6_result.has_value() || !stage6_result->verified_bundle.has_value()) {
          throw std::runtime_error("SAM job publisher has no verified Stage 6 receipt");
        }
#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
        if (InjectFinalAfterManifest()) {
          PublishSamJobSuccessWithTestFault(
              job, logical_size, final_status,
              SamJobSuccessPublicationTestFault::kAfterManifest);
          return;
        }
        if (InjectFinalAfterStatus()) {
          PublishSamJobSuccessWithTestFault(
              job, logical_size, final_status,
              SamJobSuccessPublicationTestFault::kAfterStatus);
          return;
        }
#endif
        PublishSamJobSuccess(job, logical_size, final_status,
                             *stage6_result->verified_bundle);
      });
  if (!final_publication_success) {
    RunRankZeroOperation(
        rank, world, "SAM job final rollback failed",
        [&job] {
          RollbackSamJobSuccess(
              job, SamJobCompletionStatus::kFailedMeasurement,
              "Final publication failed; verified sub-bundles retained");
        });
    return {SamJobCompletionStatus::kFailedMeasurement, job.output_root};
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBarrier,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Barrier(world); }), "SAM job completion barrier failed");
  return {final_status, job.output_root};
}

SamJobProductResult RunSamJobProduct(const SamJobRequest &job,
                                     MPI_Comm world,
                                     std::optional<fs::path> layer_gate_root,
                                     std::optional<
                                         sam::platform::ThreadRuntimePreflightPaths>
                                         thread_runtime_preflight,
                                     sam::benchmark::PerformanceProfileRecorder
                                         *performance_profile,
                                     const SamDistributedExecutionExtension
                                         *execution_extension) {
  int size_value = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Comm_size(world, &size_value); }), "SAM job size query failed");
  if (size_value <= 0) throw std::runtime_error("SAM job MPI world is empty");
  const auto kind = SelectStage6BackendKind(
      static_cast<std::size_t>(size_value), job.stage6.platform_validation,
      sam::platform::ReadCompiledProductPlatformIdentity().kind);
  if (kind == SamStage6BackendKind::kLocalOneRank) {
    SamLocalProductBackendBuilder builder;
    return RunSamJobProductWithBackendImpl(
        job, world, SamDistributedProductMode::kLocalOneRank, builder,
        layer_gate_root, thread_runtime_preflight, performance_profile,
        execution_extension);
  }
  SamGenericMpiBackendBuilder builder;
  return RunSamJobProductWithBackendImpl(
      job, world, SamDistributedProductMode::kGenericMpi, builder,
      layer_gate_root, thread_runtime_preflight, performance_profile,
        execution_extension);
}

#if defined(SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS) && \
    SAM_LAYER12_LOCAL_EXECUTOR_DIAGNOSTICS == 1
SamJobProductResult RunSamJobProductWithDiagnosticsForTest(
    const SamJobRequest &job, MPI_Comm world,
    std::optional<fs::path> layer_gate_root,
    std::optional<sam::platform::ThreadRuntimePreflightPaths>
        thread_runtime_preflight,
    const SamJobProductDiagnostics &diagnostics) {
  int size_value = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kSamJobProductService,
        [&]() noexcept { return MPI_Comm_size(world, &size_value); }), "SAM job size query failed");
  if (size_value <= 0) throw std::runtime_error("SAM job MPI world is empty");
  const auto kind = SelectStage6BackendKind(
      static_cast<std::size_t>(size_value), job.stage6.platform_validation,
      sam::platform::ReadCompiledProductPlatformIdentity().kind);
  if (kind == SamStage6BackendKind::kLocalOneRank) {
    SamLocalProductBackendBuilder builder;
    return RunSamJobProductWithBackendImpl(
        job, world, SamDistributedProductMode::kLocalOneRank, builder,
        layer_gate_root, thread_runtime_preflight,
        diagnostics.performance_profile, nullptr, &diagnostics);
  }
  SamGenericMpiBackendBuilder builder;
  return RunSamJobProductWithBackendImpl(
      job, world, SamDistributedProductMode::kGenericMpi, builder,
      layer_gate_root, thread_runtime_preflight,
      diagnostics.performance_profile, nullptr, &diagnostics);
}
#endif

#if defined(SAM_JOB_PRODUCT_TEST_HOOKS) && \
    SAM_JOB_PRODUCT_TEST_HOOKS == 1
SamJobProductResult RunSamJobProductWithBackendForTest(
    const SamJobRequest &job, MPI_Comm world,
    const SamDistributedProductMode mode,
    SamDistributedProductBackendBuilder &backend_builder) {
  return RunSamJobProductWithBackendImpl(job, world, mode, backend_builder,
                                         std::nullopt, std::nullopt, nullptr);
}

void SetSamJobProductTestFault(const SamJobProductTestFault fault) noexcept {
  g_test_fault.store(fault, std::memory_order_relaxed);
}
#endif

}  // namespace sam::app
