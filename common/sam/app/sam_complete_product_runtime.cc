#include "app/sam_complete_product_runtime.h"
#include "benchmark/profiled_external_call.h"
#include "platform/manual_rank_thread_budget.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
namespace sam::app {
namespace {
void RequireMpi(int code,const char* message) {
  if(code!=MPI_SUCCESS) throw local::InternalFault(message);
}
void BuildCompleteRuntimeResources(
    const sam::platform::VerifiedCompleteProductPlatformContext &context,
    const sam::platform::RankThreadBudget &thread_budget,
    const std::size_t requested_memory_cap,
    std::optional<CompleteRuntimeResources> *resources,
    const CompleteRuntimeCapsConfigurer &configurer) {
  sam::resource::ResourceCaps caps{};
  caps.max_compute_threads_per_rank =
      1 + std::max(thread_budget.panel_compute_workers,
                   thread_budget.fully_local_workers);
  caps.max_blas_threads = thread_budget.blas_threads;
  caps.progress_threads = 0;
  caps.hbm_bytes_per_rank = 0;
  caps.ddr_bytes_per_rank = requested_memory_cap;
  configurer.Configure(context.inventory(), context.quota(), &caps);
  auto envelope = sam::resource::ResolveResourceEnvelope(
      context.inventory(), context.quota(), caps);
  resources->emplace(context.inventory(), context.quota(), envelope,
                     context.placement());
}

enum class CompleteResourceMaterializationStatus : int {
  kSuccess = 0,
  kOtherFailure = 1,
  kResourceFailure = 2,
  kBadAllocation = 3,
  kLocalInput = 4,
};

void MaybeInjectCompleteResourceMaterializationFailure() {
#if defined(SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS) && \
    SAM_PRODUCT_RUNTIME_RESOURCES_TEST_HOOKS == 1
  const char *const requested =
      std::getenv("SAM_TEST_PRODUCT_RUNTIME_RESOURCE_FAILURE");
  if (requested == nullptr) return;
  if (std::strcmp(requested, "bad-alloc") == 0) throw std::bad_alloc();
  if (std::strcmp(requested, "local-input") == 0) {
    throw sam::local::LocalInputError(
        "injected complete resource materialization input failure");
  }
  if (std::strcmp(requested, "resource-limit") == 0) {
    throw sam::local::ResourceLimit(
        "injected complete resource materialization resource failure");
  }
#endif
}

void BuildCollectiveCompleteRuntimeResources(
    MPI_Comm world,
    const sam::platform::VerifiedCompleteProductPlatformContext &context,
    const sam::platform::RankThreadBudget &thread_budget,
    const std::size_t requested_memory_cap,
    std::optional<CompleteRuntimeResources> *resources,
    const CompleteRuntimeCapsConfigurer &configurer) {
  auto local_status = CompleteResourceMaterializationStatus::kSuccess;
  try {
    MaybeInjectCompleteResourceMaterializationFailure();
    BuildCompleteRuntimeResources(context, thread_budget, requested_memory_cap,
                                  resources, configurer);
  } catch (const sam::local::LocalInputError &) {
    local_status = CompleteResourceMaterializationStatus::kLocalInput;
  } catch (const std::bad_alloc &) {
    local_status = CompleteResourceMaterializationStatus::kBadAllocation;
  } catch (const sam::local::ResourceLimit &error) {
    int rank = -1; MPI_Comm_rank(world, &rank);
    std::fprintf(stderr, "SAM_RESOURCE_ADMISSION_FAILED rank=%d requested_bytes_per_rank=%zu reason=%s\n", rank, requested_memory_cap, error.what());
    std::fflush(stderr);
    local_status = CompleteResourceMaterializationStatus::kResourceFailure;
  } catch (const std::length_error &) {
    local_status = CompleteResourceMaterializationStatus::kResourceFailure;
  } catch (const std::overflow_error &) {
    local_status = CompleteResourceMaterializationStatus::kResourceFailure;
  } catch (const std::exception &) {
    local_status = CompleteResourceMaterializationStatus::kOtherFailure;
  }

  const int local_status_value = static_cast<int>(local_status);
  int global_status_value = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kDistributedProductRuntime,
        [&]() noexcept { return MPI_Allreduce(&local_status_value, &global_status_value, 1,
                           MPI_INT, MPI_MAX, world); }),
             "MPI_Allreduce(complete runtime resources) failed");
  const auto global_status =
      static_cast<CompleteResourceMaterializationStatus>(global_status_value);
  switch (global_status) {
    case CompleteResourceMaterializationStatus::kSuccess: {
      int rank = -1; MPI_Comm_rank(world, &rank);
      if (rank == 0) { std::fprintf(stderr, "SAM_RESOURCE_ADMISSION_PASS bytes_per_rank=%zu\n", requested_memory_cap); std::fflush(stderr); }
      break;
    }
    case CompleteResourceMaterializationStatus::kLocalInput:
      throw sam::local::LocalInputError(
          "complete v2 runtime resource materialization rejected input");
    case CompleteResourceMaterializationStatus::kBadAllocation:
      throw sam::local::ResourceLimit(
          "complete v2 runtime resource materialization allocation failed");
    case CompleteResourceMaterializationStatus::kResourceFailure:
      throw sam::local::ResourceLimit(
          "complete v2 runtime resource materialization exceeded resource "
          "limits");
    case CompleteResourceMaterializationStatus::kOtherFailure:
      throw sam::local::InternalFault(
          "complete v2 runtime resource materialization failed");
  }
  if (!resources->has_value()) {
    throw sam::local::InternalFault(
        "complete v2 runtime resource materialization produced no result");
  }
}

}
void PrepareCompleteProductRuntime(MPI_Comm world,
    const platform::CollectiveProductPlatformValidationCandidate& candidate,
    std::size_t memory_bytes_per_rank, std::array<std::size_t,2> process_grid,
    const std::optional<platform::ThreadRuntimePreflightPaths>& preflight_paths,
    const std::vector<platform::PrequalifiedThreadBudgetRecord>& catalog,
    const CompleteRuntimeCapsConfigurer& configurer,
    CompleteProductRuntimePreparation* result) {
  if(!result || candidate.kind()!=platform::ProductPlatformValidationKind::kCompleteProductPlatformContext)
    throw local::LocalInputError("complete runtime requires verified COMPLETE candidate and output");
      const auto &context = candidate.complete_context();
      result->profile.emplace(sam::platform::DiscoverGenericMpiRuntimeProfile(
          world, context.placement(),
          {memory_bytes_per_rank, std::nullopt,
           context.provider().fingerprint(), context.fingerprint()}));
      sam::platform::RankThreadBudgetSelection local_thread_selection;
      if (preflight_paths.has_value()) {
        result->thread_preflight.emplace(
            sam::platform::RunCollectiveThreadRuntimePreflight(
                world, *preflight_paths, context,
                *result->profile));
        local_thread_selection = result->thread_preflight->selection();
      } else if (context.thread_policy().mode == "manual") {
        local_thread_selection = sam::platform::SelectManualRankThreadBudget(
            result->profile->thread_budget(), context.thread_policy().blas_threads);
      } else {
        local_thread_selection =
            sam::platform::ResolvePrequalifiedRankThreadBudget(
                *result->profile, process_grid,
                {sam::platform::ThreadKernelClass::kPzgesvd,
                 sam::platform::ThreadKernelClass::kPzgemm,
                 sam::platform::ThreadKernelClass::kWithinBlockArithmetic,
                 sam::platform::ThreadKernelClass::kNorm},
                catalog);
      }
      result->thread_selection = local_thread_selection;
      result->validation = result->thread_preflight.has_value()
                                ? sam::platform::FinalizeProductPlatformValidation(
                                      world, candidate,
                                      *result->thread_preflight)
                                : sam::platform::FinalizeProductPlatformValidation(
                                      world, candidate,
                                      local_thread_selection);
      BuildCollectiveCompleteRuntimeResources(
          world, result->validation.complete_context(),
          result->thread_selection.budget, memory_bytes_per_rank, &result->resources,
          configurer);
}
}
