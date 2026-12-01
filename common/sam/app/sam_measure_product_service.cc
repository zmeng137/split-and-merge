#include "benchmark/profiled_external_call.h"
#include "app/sam_measure_product_service.h"

#include "app/sam_collective_file_io.h"

#include "distributed/process_group_placement.h"
#include "local/memory_budget.h"
#include "measurement/measurement_recovery.h"
#include "measurement/measurement_result_bundle.h"
#include "measurement/measurement_session.h"
#include "platform/generic_mpi_runtime_profile.h"
#include "platform/mpi_collective_transport.h"
#include "platform/mpi_distributed_checkpoint_io.h"
#include "resource/resource_inventory.h"
#if defined(SAM_MEASUREMENT_SCALAPACK_ENABLED) && SAM_MEASUREMENT_SCALAPACK_ENABLED == 1
#include "platform/mpi_measurement_backend.h"
#include "measurement/numerical_progress.h"
#include "sam_lingsheng/thread_policy.h"
#endif

#include "json.hpp"

#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sam::app {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void RequireMpi(const int status, const char *message) {
  if (status != MPI_SUCCESS) throw std::runtime_error(message);
}

void HashByte(std::uint64_t *hash, const unsigned char byte) noexcept {
  *hash = (*hash ^ byte) * kFnvPrime;
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  for (const unsigned char byte : value) HashByte(hash, byte);
  HashByte(hash, 0xffU);
}

void HashWord(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)));
  }
}

std::uint64_t MeasurementRunFingerprint(
    const measurement::MeasurementRunResult &result) {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, result.scientific_result.dump());
  HashByte(&hash, result.completed_with_warnings ? 1U : 0U);
  if (!result.sampling.has_value()) {
    HashByte(&hash, 0U);
    return hash;
  }
  HashByte(&hash, 1U);
  HashWord(&hash, result.sampling->effective_seed);
  HashString(&hash, result.sampling->rng_version);
  HashWord(&hash, result.sampling->bitstrings.size());
  for (const auto &bitstring : result.sampling->bitstrings) {
    HashString(&hash, bitstring);
  }
  HashWord(&hash, result.sampling->execution.execution_fingerprint);
  return hash;
}

void AgreeInputIdentity(const std::string &source_manifest,
                        const std::string &request_bytes,
                        const std::string &destination,
                        const std::size_t memory_bytes,
                        const std::uint64_t parallelism_fingerprint,
                        const int world_rank, MPI_Comm world) {
  std::uint64_t local = kFnvOffset;
  HashString(&local, source_manifest);
  HashString(&local, request_bytes);
  HashString(&local, destination);
  HashWord(&local, memory_bytes);
  HashWord(&local, parallelism_fingerprint);
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
  const char *diverge_parallelism =
      std::getenv("SAM_STAGE7_TEST_DIVERGE_PARALLEL_IDENTITY");
  if (world_rank == 1 && diverge_parallelism != nullptr &&
      std::string(diverge_parallelism) == "1") {
    local ^= UINT64_C(1);
  }
#else
  static_cast<void>(world_rank);
#endif
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &minimum, 1, MPI_UINT64_T, MPI_MIN, world); }),
             "Stage 7 input identity minimum failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &maximum, 1, MPI_UINT64_T, MPI_MAX, world); }),
             "Stage 7 input identity maximum failed");
  if (minimum != maximum) {
    throw std::invalid_argument("Stage 7 input identity differs by rank");
  }
}

bool AgreeLocalSuccess(bool local_success, MPI_Comm world,
                       const char *context);

std::vector<measurement::SamplingRankCapacity> GatherSamplingCapacities(
    const platform::GenericMpiRuntimeProfile &profile,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    const std::size_t world_size, const int world_rank, MPI_Comm world) {
  std::uint64_t local_values[3]{};
  std::vector<std::uint64_t> gathered;
  bool local_setup_succeeded = true;
  try {
    if (ledger == nullptr || world_size == 0) {
      throw std::invalid_argument(
          "Stage 7 sampling capacity input is invalid");
    }
    const auto headroom = ledger->available_headroom();
    local_values[0] = profile.worker_limit();
    local_values[1] = headroom.available_workspace_bytes;
    local_values[2] = profile.allowed_cpu_ids().has_value() ? UINT64_C(1)
                                                            : UINT64_C(0);
    gathered.resize(
        local::CheckedMultiply({world_size, std::size_t{3}}), 0);
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
    const char *fail_capacity =
        std::getenv("SAM_STAGE7_TEST_FAIL_RANK1_CAPACITY");
    if (world_rank == 1 && fail_capacity != nullptr &&
        std::string(fail_capacity) == "1") {
      throw local::ResourceLimit(
          "injected rank-1 Stage 7 sampling capacity failure");
    }
#else
    static_cast<void>(world_rank);
#endif
  } catch (...) {
    local_setup_succeeded = false;
  }
  if (!AgreeLocalSuccess(local_setup_succeeded, world,
                         "Stage 7 sampling capacity setup agreement failed")) {
    throw local::ResourceLimit("Stage 7 sampling capacity setup failed");
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgather,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allgather(local_values, 3, MPI_UINT64_T, gathered.data(), 3,
                           MPI_UINT64_T, world); }),
             "Stage 7 sampling capacity exchange failed");
  std::vector<measurement::SamplingRankCapacity> result;
  bool materialization_succeeded = true;
  try {
    result.reserve(world_size);
    for (std::size_t rank = 0; rank < world_size; ++rank) {
      const auto workers = gathered[rank * 3];
      const auto workspace = gathered[rank * 3 + 1];
      if (workers == 0 || workers > std::numeric_limits<std::size_t>::max() ||
          workspace > std::numeric_limits<std::size_t>::max() ||
          gathered[rank * 3 + 2] > 1) {
        throw std::runtime_error(
            "Stage 7 sampling capacity exchange is invalid");
      }
      result.push_back({static_cast<std::size_t>(workers),
                        static_cast<std::size_t>(workspace),
                        gathered[rank * 3 + 2] == 1});
    }
  } catch (...) {
    materialization_succeeded = false;
  }
  if (!AgreeLocalSuccess(
          materialization_succeeded, world,
          "Stage 7 sampling capacity materialization agreement failed")) {
    throw local::ResourceLimit(
        "Stage 7 sampling capacity materialization failed");
  }
  return result;
}

bool AgreeLocalSuccess(const bool local_success, MPI_Comm world,
                       const char *context) {
  const int local = local_success ? 1 : 0;
  int global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, world); }),
             context);
  return global == 1;
}

distributed::ProcessGroupPlacement MakePlacement(
    const std::size_t world_size, const std::size_t memory_bytes) {
  std::vector<std::size_t> cpu_ids(world_size);
  std::iota(cpu_ids.begin(), cpu_ids.end(), std::size_t{0});
  auto inventory = resource::BuildResourceInventory(
      "stage7.measure.inventory", resource::ResourceFactSource::kVersionedProfile,
      {{"stage7-node", cpu_ids, 0,
        local::CheckedMultiply({world_size, memory_bytes})}});
  std::vector<resource::ExclusiveRankAllocationInput> allocations;
  std::vector<std::size_t> ranks(world_size);
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    ranks[rank] = rank;
    allocations.push_back(
        {rank, "stage7-node", rank, {rank}, 0, memory_bytes});
  }
  auto quota = resource::BuildExclusiveRankQuota(
      inventory, "stage7.measure.quota", std::move(allocations));
  return distributed::BuildProcessGroupPlacement(
      inventory, quota, {"stage7.measure.world", std::move(ranks)});
}

SamMeasureProductResult RunSnapshotProduct(
    const SamMeasureProductRequest &request,
    const measurement::MeasurementSnapshot &snapshot,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger,
    const platform::GenericMpiRuntimeProfile &runtime_profile,
    std::size_t logical_size, int world_rank, MPI_Comm world,
    std::size_t aligned_io_tile, std::size_t transfer_tile) {
  const auto memory_bytes=request.memory_bytes_per_rank;
  const auto &destination=request.result_directory;
  bool completed_with_warnings=false;
    measurement::TransferOptions transfer_options{
        transfer_tile, 1.0e-14, 1.0e-12, 1.0e-12};
#if defined(SAM_MEASUREMENT_SCALAPACK_ENABLED) && SAM_MEASUREMENT_SCALAPACK_ENABLED == 1
    std::unique_ptr<sam::lingsheng::ScopedThreadPolicy> numerical_threads;
    std::shared_ptr<NumericalProgressWriter> progress;
    const double numerical_started = MPI_Wtime();
    bool thread_setup=true;
    try {
#if defined(SAM_LOCAL_MATH_BACKEND_KML) && SAM_LOCAL_MATH_BACKEND_KML == 1
      constexpr auto api=sam::lingsheng::BlasThreadApi::kKml;
#else
      constexpr auto api=sam::lingsheng::BlasThreadApi::kOpenBlas;
#endif
      numerical_threads=sam::lingsheng::ApplyThreadPolicy(api,runtime_profile.worker_limit());
      const auto path = destination.parent_path() /
          (destination.filename().string() + "-numerical-rank-" + std::to_string(world_rank) + ".jsonl");
      progress = std::make_shared<NumericalProgressWriter>(path.string(),
          static_cast<std::size_t>(world_rank));
    }catch(...){thread_setup=false;}
    if(!AgreeLocalSuccess(thread_setup,world,"measurement numerical thread setup failed"))
      throw local::ResourceLimit("measurement numerical thread setup failed on a rank");
    transfer_options.numerical_backend=platform::BuildMpiMeasurementBackend(
        world,snapshot.state(),ledger,runtime_profile.worker_limit(),
        [progress, numerical_started](const measurement::TransferProgress &event) {
          progress->Record(event, MPI_Wtime() - numerical_started);
        });
#endif
    const measurement::SamplingRuntimeRequest sampling_runtime{
        request.sampling_parallelism,
        GatherSamplingCapacities(runtime_profile, ledger, logical_size,
                                 world_rank, world)};
    std::optional<measurement::MeasurementRunResult> result;
    try {
      result.emplace(measurement::RunMeasurementSession(
          request.measurement, snapshot, transfer_options, sampling_runtime,
          transport, ledger, request.performance_profile));
    } catch (const std::exception &error) {
      std::cerr << "rank " << world_rank
                << ": Stage 7 scientific failure: " << error.what() << '\n';
    }
    int local_success = result.has_value() ? 1 : 0;
    int all_success = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local_success, &all_success, 1, MPI_INT, MPI_MIN,
                             world); }),
               "Stage 7 scientific completion agreement failed");
    if (all_success != 1 || !result.has_value()) {
      throw std::runtime_error("Stage 7 scientific session did not complete");
    }
    std::uint64_t local_summary = 0;
    bool summary_setup_succeeded = true;
    try {
      local_summary = MeasurementRunFingerprint(*result);
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
      const char *fail_summary =
          std::getenv("SAM_STAGE7_TEST_FAIL_RANK1_SUMMARY_SETUP");
      if (world_rank == 1 && fail_summary != nullptr &&
          std::string(fail_summary) == "1") {
        throw local::ResourceLimit(
            "injected rank-1 Stage 7 summary setup failure");
      }
      const char *diverge_summary =
          std::getenv("SAM_STAGE7_TEST_DIVERGE_SUMMARY");
      if (world_rank == 1 && diverge_summary != nullptr &&
          std::string(diverge_summary) == "1") {
        local_summary ^= UINT64_C(1);
      }
#endif
    } catch (...) {
      summary_setup_succeeded = false;
    }
    if (!AgreeLocalSuccess(summary_setup_succeeded, world,
                           "Stage 7 summary setup agreement failed")) {
      throw local::ResourceLimit("Stage 7 summary setup failed");
    }
    std::uint64_t minimum_summary = 0;
    std::uint64_t maximum_summary = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local_summary, &minimum_summary, 1,
                             MPI_UINT64_T, MPI_MIN, world); }),
               "Stage 7 scientific summary minimum failed");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Allreduce(&local_summary, &maximum_summary, 1,
                             MPI_UINT64_T, MPI_MAX, world); }),
               "Stage 7 scientific summary maximum failed");
    if (minimum_summary != maximum_summary) {
      throw std::runtime_error("Stage 7 scientific summary differs by rank");
    }
    completed_with_warnings = result->completed_with_warnings;
    int publication_success = 1;
    if (world_rank == 0) {
      try {
        nlohmann::ordered_json runtime{
            {"schema", "sam.measurement_runtime.v1"},
            {"logical_size", logical_size},
            {"memory_bytes_per_rank", memory_bytes},
            {"io_tile_bytes", aligned_io_tile},
            {"transfer_tile_elements", transfer_tile},
            {"runtime_profile_fingerprint", runtime_profile.fingerprint()}};
        runtime["sampling_execution"] =
            result->execution_runtime.at("sampling_execution");
        runtime["norm_transfer_tile_elements"] =
            result->execution_runtime.at("norm_transfer_tile_elements");
        measurement::PublishMeasurementResultBundle(
            *result, request.measurement, snapshot, runtime, destination);
      } catch (const std::exception &error) {
        publication_success = 0;
        std::cerr << "Stage 7 publication failed: " << error.what() << '\n';
      }
    }
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kBcast,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Bcast(&publication_success, 1, MPI_INT, 0, world); }),
               "Stage 7 publication outcome broadcast failed");
    if (publication_success != 1) {
      throw std::runtime_error("Stage 7 result publication failed");
    }
  return {completed_with_warnings, destination};
}

}  // namespace

SamMeasureProductResult RunAndPublishMeasurementProduct(
    const SamMeasureProductRequest &request, MPI_Comm world) {
  sam::benchmark::ScopedPerformanceRegion measurement_profile(
      request.performance_profile,
      sam::benchmark::PerformanceRegion::kMeasurementProduct);
  int world_rank = 0;
  int world_size_value = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommRank,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Comm_rank(world, &world_rank); }),
             "Stage 7 product rank query failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSize,
        sam::benchmark::ProfileSourceSite::kMeasureProductService,
        [&]() noexcept { return MPI_Comm_size(world, &world_size_value); }),
             "Stage 7 product size query failed");
  if (world_size_value <= 0) {
    throw std::runtime_error("Stage 7 product MPI world is empty");
  }
  const std::size_t logical_size =
      static_cast<std::size_t>(world_size_value);
  const fs::path &source = request.stage6_result;
  const fs::path &destination = request.result_directory;
  const std::size_t memory_bytes = request.memory_bytes_per_rank;
  std::optional<std::string> request_bytes;
  std::optional<std::string> source_manifest_path;
  std::optional<std::string> destination_bytes;
  std::optional<std::uint64_t> parallelism_fingerprint;
  std::optional<fs::path> checkpoint_path;
  std::optional<platform::GenericMpiRuntimeProfileOptions> profile_options;
  bool local_preflight = true;
  try {
    const fs::path destination_parent = destination.parent_path().empty()
                                            ? fs::path(".")
                                            : destination.parent_path();
    if (!fs::is_directory(source) || !fs::is_directory(destination_parent) ||
        fs::exists(destination) || memory_bytes == 0) {
      throw std::invalid_argument("Stage 7 source/result parent is invalid");
    }
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
    const char *fail_preflight =
        std::getenv("SAM_STAGE7_TEST_FAIL_RANK1_PREFLIGHT");
    if (world_rank == 1 && fail_preflight != nullptr &&
        std::string(fail_preflight) == "1") {
      throw std::runtime_error("injected rank-1 Stage 7 preflight failure");
    }
#endif
    const auto reparsed =
        measurement::ParseMeasurementRequest(request.measurement_document);
    if (measurement::MeasurementRequestFingerprint(reparsed) !=
        measurement::MeasurementRequestFingerprint(request.measurement)) {
      throw std::invalid_argument(
          "Stage 7 typed request does not match its document");
    }
    request_bytes = request.measurement_document.dump();
    source_manifest_path = (source / "bundle_manifest.json").string();
    destination_bytes = destination.string();
    parallelism_fingerprint =
        measurement::SamplingParallelismFingerprint(
            request.sampling_parallelism);
    checkpoint_path = source / "FINAL.samdpc2";
    profile_options.emplace(platform::GenericMpiRuntimeProfileOptions{
        memory_bytes, std::nullopt, "sam.stage7.generic-mpi",
        "sam.stage7.parallel-born-sampling.v1"});
  } catch (const std::exception &) {
    local_preflight = false;
  }
  if (!AgreeLocalSuccess(local_preflight, world,
                         "Stage 7 local preflight agreement failed")) {
    throw std::invalid_argument(
        "Stage 7 local preflight failed on one or more ranks");
  }
  const std::string source_manifest = ReadAgreedProductTextFile(
      world, *source_manifest_path, request.performance_profile);
  AgreeInputIdentity(
      source_manifest, *request_bytes, *destination_bytes, memory_bytes,
      *parallelism_fingerprint, world_rank, world);

  std::optional<std::size_t> requested_worker_limit;
  if (request.sampling_parallelism.threads_per_rank.kind ==
      measurement::SamplingParallelValueKind::kExplicit) {
    requested_worker_limit =
        request.sampling_parallelism.threads_per_rank.explicit_value;
  }
  profile_options->requested_worker_limit = requested_worker_limit;
  std::optional<distributed::ProcessGroupPlacement> placement;
  bool placement_succeeded = true;
  try {
    const auto local_placement = MakePlacement(logical_size, memory_bytes);
    placement.emplace(local_placement);
  } catch (...) {
    placement_succeeded = false;
  }
  if (!AgreeLocalSuccess(placement_succeeded, world,
                         "Stage 7 placement agreement failed")) {
    throw local::ResourceLimit("Stage 7 placement construction failed");
  }
  std::optional<platform::GenericMpiRuntimeProfile> runtime_profile;
  bool profile_succeeded = true;
  try {
    runtime_profile.emplace(platform::DiscoverGenericMpiRuntimeProfile(
        world, *placement, std::move(*profile_options)));
  } catch (...) {
    profile_succeeded = false;
  }
  if (!AgreeLocalSuccess(profile_succeeded, world,
                         "Stage 7 runtime profile agreement failed")) {
    throw local::ResourceLimit("Stage 7 runtime profile discovery failed");
  }
  bool affinity_succeeded = true;
  try {
    if (requested_worker_limit.has_value() &&
        runtime_profile->allowed_cpu_ids().has_value() &&
        runtime_profile->worker_limit() != *requested_worker_limit) {
      throw local::ResourceLimit(
          "explicit sampling threads exceed the discovered CPU affinity");
    }
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
    const char *fail_affinity =
        std::getenv("SAM_STAGE7_TEST_FAIL_RANK1_AFFINITY");
    if (world_rank == 1 && fail_affinity != nullptr &&
        std::string(fail_affinity) == "1") {
      throw local::ResourceLimit("injected rank-1 Stage 7 affinity failure");
    }
#endif
  } catch (...) {
    affinity_succeeded = false;
  }
  if (!AgreeLocalSuccess(affinity_succeeded, world,
                         "Stage 7 affinity agreement failed")) {
    throw local::ResourceLimit(
        "Stage 7 runtime affinity validation failed");
  }
  const std::size_t mpi_tile = std::min(
      memory_bytes,
      static_cast<std::size_t>(std::numeric_limits<int>::max()));
  auto transport = platform::BuildMpiCollectiveTransport(
      world, *placement, mpi_tile, request.performance_profile);
  const bool native_source=fs::exists(source / "FINAL.native.json");
  AgreeInputIdentity(native_source ? "native-blocks-v1" : "canonical-shards-v2",
      *request_bytes, *destination_bytes, memory_bytes, *parallelism_fingerprint, world_rank, world);
  auto checkpoint_io = native_source ? nullptr : platform::BuildMpiDistributedCheckpointIo(
      world, *placement, std::move(*checkpoint_path), mpi_tile,
      request.performance_profile);
  std::shared_ptr<local::MemoryLedger> ledger;
  std::size_t aligned_io_tile = 0;
  std::size_t transfer_tile = 0;
  bool local_setup_succeeded = true;
  try {
    if (transport == nullptr || (!native_source && checkpoint_io == nullptr)) {
      throw std::runtime_error("Stage 7 process-group construction failed");
    }
    ledger =
        local::MemoryLedger::Create({memory_bytes, memory_bytes, memory_bytes});
    const std::size_t io_tile = std::max<std::size_t>(
        16, std::min<std::size_t>(memory_bytes, 1U << 20));
    aligned_io_tile = io_tile - io_tile % 16;
    transfer_tile = std::max<std::size_t>(
        1, std::min<std::size_t>(4096,
                                 memory_bytes / (4 * sizeof(Complex))));
#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
    const char *fail_setup =
        std::getenv("SAM_STAGE7_TEST_FAIL_RANK1_SETUP");
    if (world_rank == 1 && fail_setup != nullptr &&
        std::string(fail_setup) == "1") {
      throw local::ResourceLimit("injected rank-1 Stage 7 local setup failure");
    }
#endif
  } catch (...) {
    local_setup_succeeded = false;
  }
  if (!AgreeLocalSuccess(local_setup_succeeded, world,
                         "Stage 7 local setup agreement failed")) {
    throw local::ResourceLimit("Stage 7 local setup failed");
  }
  bool completed_with_warnings = false;
  {
    auto snapshot = native_source
        ? measurement::LoadNativeMeasurementSnapshot(source,
            {memory_bytes, aligned_io_tile, transfer_tile}, *transport, ledger)
        : measurement::LoadMeasurementSnapshot(source,
            {memory_bytes, aligned_io_tile, transfer_tile}, *transport, *checkpoint_io, ledger);
    completed_with_warnings = RunSnapshotProduct(request, snapshot, *transport,
        ledger, *runtime_profile, logical_size, world_rank, world,
        aligned_io_tile, transfer_tile).completed_with_warnings;
  }
  checkpoint_io.reset();
  transport.reset();
  return {completed_with_warnings, destination};
}

SamMeasureProductResult RunAndPublishResidentMeasurementProduct(
    const SamMeasureProductRequest &request,
    const distributed::CommittedGenerationSnapshot &frozen,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger, MPI_Comm world) {
  sam::benchmark::ScopedPerformanceRegion region(request.performance_profile,
      sam::benchmark::PerformanceRegion::kMeasurementProduct);
  int rank=0,size=0;
  RequireMpi(MPI_Comm_rank(world,&rank), "resident measurement rank query failed");
  RequireMpi(MPI_Comm_size(world,&size), "resident measurement size query failed");
  std::string request_bytes,destination_bytes,source_identity;
  std::uint64_t parallelism=0;
  std::optional<distributed::ProcessGroupPlacement> placement;
  std::optional<platform::GenericMpiRuntimeProfileOptions> profile_options;
  nlohmann::ordered_json compiled_json;
  bool prepared=true;
  std::exception_ptr preparation_error;
  try {
    if (!ledger || size<=0 || transport.logical_size()!=static_cast<std::size_t>(size) ||
        transport.logical_rank()!=static_cast<std::size_t>(rank) ||
        ledger != frozen.state().memory_ledger() || request.memory_bytes_per_rank==0)
      throw std::invalid_argument("resident measurement runtime binding is invalid");
    const auto parent=request.result_directory.parent_path().empty()?fs::path("."):request.result_directory.parent_path();
    if(!fs::is_directory(parent)||fs::exists(request.result_directory))
      throw std::invalid_argument("resident measurement destination is invalid");
    const auto parsed=measurement::ParseMeasurementRequest(request.measurement_document);
    if(measurement::MeasurementRequestFingerprint(parsed)!=measurement::MeasurementRequestFingerprint(request.measurement))
      throw std::invalid_argument("resident typed request differs from document");
    request_bytes=request.measurement_document.dump();destination_bytes=request.result_directory.string();
    source_identity=std::to_string(frozen.canonical_identity_fingerprint())+":"+std::to_string(frozen.generation());
    parallelism=measurement::SamplingParallelismFingerprint(request.sampling_parallelism);
    const auto local_placement=MakePlacement(static_cast<std::size_t>(size),request.memory_bytes_per_rank); placement.emplace(local_placement);
    std::optional<std::size_t> workers;
    if(request.sampling_parallelism.threads_per_rank.kind==measurement::SamplingParallelValueKind::kExplicit)
      workers=request.sampling_parallelism.threads_per_rank.explicit_value;
    profile_options.emplace(platform::GenericMpiRuntimeProfileOptions{
        request.memory_bytes_per_rank,workers,"sam.stage7.generic-mpi","sam.stage7.parallel-born-sampling.v1"});
    compiled_json={{"schema","sam.compiled_execution.v1"},{"layers",nlohmann::ordered_json::array()}};
    for(const auto& layer:compiled) compiled_json["layers"].push_back(distributed::CompiledLayerReceiptToJson(layer));
  } catch (...) {prepared=false;preparation_error=std::current_exception();}
  if(!AgreeLocalSuccess(prepared,world,"resident preflight agreement failed")) {
    if(preparation_error)std::rethrow_exception(preparation_error);
    throw std::invalid_argument("resident measurement preflight failed");
  }
  AgreeInputIdentity(source_identity,request_bytes,destination_bytes,request.memory_bytes_per_rank,parallelism,rank,world);
  std::optional<platform::GenericMpiRuntimeProfile> profile;
  prepared=true;
  try {profile.emplace(platform::DiscoverGenericMpiRuntimeProfile(world,*placement,*profile_options));}
  catch(...){prepared=false;}
  if(!AgreeLocalSuccess(prepared,world,"resident sampling profile agreement failed"))
    throw local::ResourceLimit("resident sampling profile discovery failed");
  const bool affinity_ok=!profile_options->requested_worker_limit || !profile->allowed_cpu_ids() ||
      profile->worker_limit()==*profile_options->requested_worker_limit;
  if(!AgreeLocalSuccess(affinity_ok,world,"resident sampling affinity agreement failed"))
    throw local::ResourceLimit("explicit sampling threads exceed discovered affinity");
  auto snapshot=measurement::BindResidentMeasurementSnapshot(frozen,header,compiled,
      std::move(compiled_json),transport,
      std::holds_alternative<distributed::ToleranceWarningAnchorRecord>(header.warning_anchor));
  const auto tile=std::max<std::size_t>(1,std::min<std::size_t>(4096,request.memory_bytes_per_rank/(4*sizeof(Complex))));
  return RunSnapshotProduct(request,snapshot,transport,ledger,*profile,
      static_cast<std::size_t>(size),rank,world,0,tile);
}

}  // namespace sam::app
