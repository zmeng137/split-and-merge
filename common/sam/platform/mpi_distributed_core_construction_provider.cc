#include "platform/mpi_uint64_range.h"
#include "benchmark/profiled_external_call.h"
#include "platform/mpi_distributed_core_construction_provider.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sam::platform {

class detail::MpiCoreConstructionProcessGroupAccess {
 public:
  static MPI_Comm Borrow(const MpiCollectiveTransport &transport) noexcept {
    return transport.BorrowGroupCommunicatorForCoreConstruction();
  }
};

namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
bool g_fail_provider_state_allocation_once = false;
bool g_fail_rank_memory_assembly_once = false;
bool g_fail_panel_allocation_once = false;
bool g_corrupt_received_panel_once = false;
bool g_fail_panel_transport_preflight_once = false;
std::uint64_t g_panel_sequence_fingerprint = kFnvOffset;
#endif

[[noreturn]] void ThrowMpiFailure(const char *site) {
  throw sam::local::InternalFault(std::string(site) + " failed");
}

void RequireMpi(int result, const char *site) {
  if (result != MPI_SUCCESS) ThrowMpiFailure(site);
}

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashSize(std::uint64_t *hash, std::size_t value) noexcept {
  std::uint64_t word = static_cast<std::uint64_t>(value);
  for (std::size_t index = 0; index < sizeof(word); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(word & UINT64_C(0xff)));
    word >>= 8U;
  }
}

void HashString(std::uint64_t *hash, const std::string &value) noexcept {
  HashSize(hash, value.size());
  for (const unsigned char character : value) HashByte(hash, character);
}

void HashSizes(std::uint64_t *hash,
               const std::vector<std::size_t> &values) noexcept {
  HashSize(hash, values.size());
  for (const auto value : values) HashSize(hash, value);
}

std::uint64_t OptionsFingerprint(
    const MpiCoreConstructionOptions &options) noexcept {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.mpi_core_construction_options.v1");
  HashString(&result, options.provider_version);
  HashString(&result, options.build_manifest);
  HashString(&result, options.validation_manifest);
  HashSize(&result, options.max_panel_elements);
  HashSize(&result, options.safety_reserve_bytes_per_rank);
  return result;
}

std::uint64_t RequestFingerprint(
    const sam::distributed::CoreConstructionEstimateRequest &request) {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.mpi_core_construction_request.v1");
  for (const auto value : request.core_shape) HashSize(&result, value);
  for (const auto value : request.process_grid) HashSize(&result, value);
  for (const auto value : request.tile_shape) HashSize(&result, value);
  HashSize(&result, request.world_size);
  HashSize(&result, request.chi_middle);
  HashSize(&result, request.maximum_left_elements_per_rank);
  HashSize(&result, request.maximum_right_elements_per_rank);
  HashSize(&result, request.maximum_core_elements_per_rank);
  HashSize(&result, request.per_rank_budget_bytes);
  HashSizes(&result, request.rank_order);
  HashSizes(&result, request.left_elements_per_rank);
  HashSizes(&result, request.right_elements_per_rank);
  HashSizes(&result, request.core_elements_per_rank);
  return result;
}

bool CollectiveAll(MPI_Comm communicator, bool local_value) {
  const std::uint64_t local = local_value ? UINT64_C(1) : UINT64_C(0);
  std::uint64_t global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(core validation)");
  return global == UINT64_C(1);
}

void RequireFingerprintAgreement(MPI_Comm communicator,
                                 std::uint64_t fingerprint,
                                 const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return sam::platform::AllreduceUint64Range(
            communicator, fingerprint, &minimum, &maximum); }),
             "MPI_Allreduce(fingerprint range)");
  if (minimum != maximum) throw sam::local::LocalInputError(message);
}

int GlobalStatus(MPI_Comm communicator, int local_status,
                 const char *site) {
  int global_status = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             site);
  return global_status;
}

void ThrowAllocationStatus(int status, const char *resource_message,
                           const char *fault_message) {
  if (status == 1) throw sam::local::ResourceLimit(resource_message);
  if (status != 0) throw sam::local::InternalFault(fault_message);
}

bool Finite(const std::vector<sam::Complex> &values) noexcept {
  return std::all_of(values.begin(), values.end(),
                     [](const sam::Complex &value) {
                       return std::isfinite(value.real()) &&
                              std::isfinite(value.imag());
                     });
}

struct ProviderState {
  ~ProviderState() {
    if (communicator == MPI_COMM_NULL) return;
    int initialized = 0;
    int finalized = 0;
    sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kInitialized,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Initialized(&initialized); });
    if (initialized != 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFinalized,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Finalized(&finalized); });
    if (initialized != 0 && finalized == 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
  }

  MPI_Comm communicator = MPI_COMM_NULL;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  std::uint64_t process_group_fingerprint = 0;
  MpiCoreConstructionOptions options;
};

bool ValidRequest(
    const ProviderState &state,
    const sam::distributed::CoreConstructionEstimateRequest &request) {
  const bool grid_fits =
      request.process_grid[0] != 0 && request.process_grid[1] != 0 &&
      request.process_grid[0] <=
          std::numeric_limits<std::size_t>::max() / request.process_grid[1];
  return grid_fits &&
         request.process_grid[0] * request.process_grid[1] ==
             state.logical_size &&
         request.world_size == state.logical_size &&
         request.rank_order.size() == state.logical_size &&
         request.left_elements_per_rank.size() == state.logical_size &&
         request.right_elements_per_rank.size() == state.logical_size &&
         request.core_elements_per_rank.size() == state.logical_size &&
         request.chi_middle != 0 && request.tile_shape[0] != 0 &&
         request.tile_shape[1] != 0;
}

std::vector<sam::distributed::CoreConstructionResourceEstimate> RankMemory(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::CoreConstructionEstimateRequest &request) {
  if (!CollectiveAll(state->communicator, ValidRequest(*state, request))) {
    throw sam::local::LocalInputError(
        "MPI core estimate is inconsistent with the process group");
  }
  RequireFingerprintAgreement(
      state->communicator, RequestFingerprint(request),
      "MPI core ranks received different estimate requests");

  std::vector<sam::distributed::CoreConstructionResourceEstimate> result;
  int allocation_status = 0;
  try {
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
    if (g_fail_rank_memory_assembly_once && state->logical_rank == 0) {
      throw std::bad_alloc();
    }
#endif
    result.reserve(state->logical_size);
    const std::size_t panel_bytes = sam::local::CheckedMultiply(
        {std::size_t{2}, state->options.max_panel_elements,
         sizeof(sam::Complex)});
    const std::size_t fixed_resident = sam::local::CheckedAdd(
        {sam::local::CheckedMultiply(
             {request.chi_middle, sizeof(double)}),
         sam::local::CheckedMultiply(
             {std::size_t{16}, sizeof(sam::Complex)})});
    for (std::size_t rank = 0; rank < state->logical_size; ++rank) {
      const std::size_t resident = sam::local::CheckedAdd(
          {sam::local::CheckedMultiply(
               {request.left_elements_per_rank[rank], sizeof(sam::Complex)}),
           sam::local::CheckedMultiply(
               {request.right_elements_per_rank[rank], sizeof(sam::Complex)}),
           fixed_resident});
      const std::size_t output = sam::local::CheckedMultiply(
          {request.core_elements_per_rank[rank], sizeof(sam::Complex)});
      const std::size_t total = sam::local::CheckedAdd(
          {resident, panel_bytes, output,
           state->options.safety_reserve_bytes_per_rank});
      result.push_back(
          {resident, 0, panel_bytes, output,
           state->options.safety_reserve_bytes_per_rank, total});
    }
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (const sam::local::ResourceLimit &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
  g_fail_rank_memory_assembly_once = false;
#endif
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, allocation_status,
                   "MPI_Allreduce(core rank-memory assembly)"),
      "MPI core rank-memory allocation failed",
      "MPI core rank-memory construction failed");
  return result;
}

sam::distributed::CoreConstructionResourceEstimate Estimate(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::CoreConstructionEstimateRequest &request) {
  const auto values = RankMemory(state, request);
  return *std::max_element(values.begin(), values.end(),
                           [](const auto &left, const auto &right) {
                             return left.total_peak_bytes_per_rank <
                                    right.total_peak_bytes_per_rank;
                           });
}

void AssembleLeftPanel(
    const ProviderState &state,
    const sam::distributed::DistributedTriangularFactor &left,
    const sam::distributed::CoreConstructionPlan &plan,
    std::size_t global_column, std::size_t row_begin, std::size_t count,
    std::vector<double> *panel) {
  std::fill(panel->begin(), panel->end(), 0.0);
  for (std::size_t index = 0; index < count; ++index) {
    const auto location = sam::distributed::LocateBlockCyclicElement(
        left.global_shape(), plan.left_process_grid(), plan.left_tile_shape(),
        plan.left_rank_order(), row_begin + index, global_column);
    if (location.logical_rank == state.logical_rank) {
      const auto value = left.local_payload()[location.local_element_offset];
      (*panel)[2 * index] = value.real();
      (*panel)[2 * index + 1] = value.imag();
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Allreduce(MPI_IN_PLACE, panel->data(),
                           static_cast<int>(2 * count), MPI_DOUBLE, MPI_SUM,
                           state.communicator); }),
             "MPI_Allreduce(left core panel)");
}

void AssembleRightPanel(
    const ProviderState &state,
    const sam::distributed::DistributedTriangularFactor &right,
    const sam::distributed::CoreConstructionPlan &plan,
    std::size_t global_row, std::size_t column_begin, std::size_t count,
    std::vector<double> *panel) {
  std::fill(panel->begin(), panel->end(), 0.0);
  for (std::size_t index = 0; index < count; ++index) {
    const auto location = sam::distributed::LocateBlockCyclicElement(
        right.global_shape(), plan.right_process_grid(),
        plan.right_tile_shape(), plan.right_rank_order(), global_row,
        column_begin + index);
    if (location.logical_rank == state.logical_rank) {
      const auto value = right.local_payload()[location.local_element_offset];
      (*panel)[2 * index] = value.real();
      (*panel)[2 * index + 1] = value.imag();
    }
  }
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Allreduce(MPI_IN_PLACE, panel->data(),
                           static_cast<int>(2 * count), MPI_DOUBLE, MPI_SUM,
                           state.communicator); }),
             "MPI_Allreduce(right core panel)");
}

sam::Complex PanelValue(const std::vector<double> &panel,
                        std::size_t index) {
  return {panel[2 * index], panel[2 * index + 1]};
}

sam::distributed::DistributedCoreShard Construct(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedTriangularFactor &left,
    const std::vector<double> &middle_lambda, const sam::Matrix4 &gate,
    const sam::distributed::DistributedTriangularFactor &right,
    const sam::distributed::CoreConstructionPlan &plan,
    std::size_t logical_rank) {
  const bool local_valid =
      logical_rank == state->logical_rank &&
      plan.rank_order().size() == state->logical_size &&
      plan.left_rank_order().size() == state->logical_size &&
      plan.right_rank_order().size() == state->logical_size &&
      left.global_shape()[1] == 2 * middle_lambda.size() &&
      right.global_shape()[0] == 2 * middle_lambda.size();
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "MPI core inputs are invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "MPI core ranks received different execution plans");
  if (!CollectiveAll(state->communicator,
                     Finite(left.local_payload()) &&
                         Finite(right.local_payload()))) {
    throw sam::local::NumericalFailure(
        "MPI core factor is nonfinite on at least one rank");
  }

  std::vector<double> left_panel;
  std::vector<double> right_panel;
  std::vector<sam::Complex> output;
  int allocation_status = 0;
  try {
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
    if (g_fail_panel_allocation_once && state->logical_rank == 0) {
      throw std::bad_alloc();
    }
#endif
    const std::size_t words = sam::local::CheckedMultiply(
        {std::size_t{2}, state->options.max_panel_elements});
    left_panel.resize(words);
    right_panel.resize(words);
    output.resize(plan.core_elements_per_rank()[logical_rank]);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (const sam::local::ResourceLimit &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
  g_fail_panel_allocation_once = false;
#endif
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, allocation_status,
                   "MPI_Allreduce(core panel allocation)"),
      "MPI core panel allocation failed",
      "MPI core panel preparation failed");

  int transport_status = 0;
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
  if (g_fail_panel_transport_preflight_once && state->logical_rank == 0) {
    transport_status = 2;
  }
  g_fail_panel_transport_preflight_once = false;
#endif
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, transport_status,
                   "MPI_Allreduce(core panel transport preflight)"),
      "MPI core panel transport resource failure",
      "MPI core panel transport preflight failed");

  const std::size_t left_rank = left.global_shape()[0];
  const std::size_t right_rank = right.global_shape()[1];
  const std::size_t panel = state->options.max_panel_elements;
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
  g_panel_sequence_fingerprint = kFnvOffset;
#endif
  for (std::size_t q_left = 0; q_left < 2; ++q_left) {
    for (std::size_t q_right = 0; q_right < 2; ++q_right) {
      for (std::size_t middle = 0; middle < middle_lambda.size(); ++middle) {
        const std::size_t left_column = q_left * middle_lambda.size() + middle;
        const std::size_t right_row = middle * 2 + q_right;
        for (std::size_t a_begin = 0; a_begin < left_rank;
             a_begin += panel) {
          const std::size_t a_count = std::min(panel, left_rank - a_begin);
          AssembleLeftPanel(*state, left, plan, left_column, a_begin, a_count,
                            &left_panel);
          for (std::size_t b_begin = 0; b_begin < right_rank;
               b_begin += panel) {
            const std::size_t b_count =
                std::min(panel, right_rank - b_begin);
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
            HashSize(&g_panel_sequence_fingerprint, q_left);
            HashSize(&g_panel_sequence_fingerprint, q_right);
            HashSize(&g_panel_sequence_fingerprint, middle);
            HashSize(&g_panel_sequence_fingerprint, a_begin);
            HashSize(&g_panel_sequence_fingerprint, b_begin);
            HashSize(&g_panel_sequence_fingerprint, a_count);
            HashSize(&g_panel_sequence_fingerprint, b_count);
#endif
            AssembleRightPanel(*state, right, plan, right_row, b_begin,
                               b_count, &right_panel);
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
            if (g_corrupt_received_panel_once && state->logical_rank == 0) {
              right_panel[0] =
                  std::numeric_limits<double>::quiet_NaN();
            }
            g_corrupt_received_panel_once = false;
#endif
            const bool panels_finite =
                std::all_of(left_panel.begin(),
                            left_panel.begin() + 2 * a_count,
                            [](double value) { return std::isfinite(value); }) &&
                std::all_of(right_panel.begin(),
                            right_panel.begin() + 2 * b_count,
                            [](double value) { return std::isfinite(value); });
            if (!CollectiveAll(state->communicator, panels_finite)) {
              throw sam::local::NumericalFailure(
                  "MPI core received a nonfinite panel");
            }
            for (std::size_t a_offset = 0; a_offset < a_count; ++a_offset) {
              const std::size_t a = a_begin + a_offset;
              const auto left_value = PanelValue(left_panel, a_offset);
              for (std::size_t b_offset = 0; b_offset < b_count; ++b_offset) {
                const std::size_t b = b_begin + b_offset;
                const auto right_value = PanelValue(right_panel, b_offset);
                for (std::size_t p_left = 0; p_left < 2; ++p_left) {
                  for (std::size_t p_right = 0; p_right < 2; ++p_right) {
                    const std::size_t output_row = a * 2 + p_left;
                    const std::size_t output_column =
                        p_right * right_rank + b;
                    const auto destination =
                        sam::distributed::LocateBlockCyclicElement(
                            plan.core_shape(), plan.process_grid(),
                            plan.tile_shape(), plan.rank_order(), output_row,
                            output_column);
                    if (destination.logical_rank == logical_rank) {
                      output[destination.local_element_offset] +=
                          left_value * middle_lambda[middle] *
                          gate[sam::Matrix4Index(q_left, q_right, p_left,
                                                 p_right)] *
                          right_value;
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  if (!CollectiveAll(state->communicator, Finite(output))) {
    throw sam::local::NumericalFailure(
        "MPI core output is nonfinite on at least one rank");
  }

  std::optional<sam::distributed::DistributedCoreShard> result;
  allocation_status = 0;
  try {
    result.emplace(sam::distributed::BuildDistributedCoreShard(
        plan, logical_rank, std::move(output)));
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, allocation_status,
                   "MPI_Allreduce(core result construction)"),
      "MPI core result allocation failed",
      "MPI core result construction failed");
  return std::move(*result);
}

}  // namespace

MpiProviderAssemblyHandle<
    sam::distributed::DistributedCoreConstructionBackend>
BuildMpiDistributedCoreConstructionProviderForAssembly(
    const MpiCollectiveTransport &transport,
    MpiCoreConstructionOptions options) {
  MPI_Comm borrowed =
      detail::MpiCoreConstructionProcessGroupAccess::Borrow(transport);
  const bool local_valid =
      borrowed != MPI_COMM_NULL && !options.provider_version.empty() &&
      !options.build_manifest.empty() &&
      !options.validation_manifest.empty() &&
      options.max_panel_elements != 0 &&
      options.max_panel_elements <=
          static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2 &&
      options.safety_reserve_bytes_per_rank != 0;
  if (borrowed == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "MPI core provider requires a process-group communicator");
  }
  if (!CollectiveAll(borrowed, local_valid)) {
    throw sam::local::LocalInputError(
        "MPI core provider options are invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      borrowed, OptionsFingerprint(options),
      "MPI core provider options differ across ranks");

  std::shared_ptr<ProviderState> state;
  std::optional<sam::distributed::DistributedCoreConstructionBackend>
      candidate;
  int construction_status = 0;
  try {
#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
    if (g_fail_provider_state_allocation_once &&
        transport.logical_rank() == 0) {
      g_fail_provider_state_allocation_once = false;
      throw std::bad_alloc();
    }
#endif
    state = std::make_shared<ProviderState>();
    state->logical_rank = transport.logical_rank();
    state->logical_size = transport.logical_size();
    state->process_group_fingerprint =
        transport.process_group_fingerprint();
    state->options = options;
    candidate.emplace(
        sam::distributed::BuildDistributedCoreConstructionBackend(
            {"mpi-core:" +
                 std::to_string(state->process_group_fingerprint),
             state->options.provider_version, state->options.build_manifest,
             state->options.validation_manifest,
             sam::distributed::CoreConstructionReadiness::kPlatformVerified,
             true, true},
            {[state](const sam::distributed::CoreConstructionEstimateRequest
                         &request) { return Estimate(state, request); },
             [state](
                 const sam::distributed::DistributedTriangularFactor &left,
                 const std::vector<double> &middle_lambda,
                 const sam::Matrix4 &gate,
                 const sam::distributed::DistributedTriangularFactor &right,
                 const sam::distributed::CoreConstructionPlan &plan,
                 std::size_t logical_rank) {
               return Construct(state, left, middle_lambda, gate, right, plan,
                                logical_rank);
             },
             [state](const sam::distributed::CoreConstructionEstimateRequest
                         &request) { return RankMemory(state, request); }}));
  } catch (const std::bad_alloc &) {
    construction_status = 1;
  } catch (...) {
    construction_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(borrowed, construction_status,
                   "MPI_Allreduce(core provider construction)"),
      "MPI core provider construction allocation failed",
      "MPI core provider construction failed");

  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommDup,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Comm_dup(borrowed, &state->communicator); }),
             "MPI_Comm_dup(core provider)");
  const int errhandler_status =
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kMpiDistributedCoreConstructionProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(state->communicator, MPI_ERRORS_RETURN); }) ==
              MPI_SUCCESS
          ? 0
          : 2;
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, errhandler_status,
                   "MPI_Allreduce(core provider communicator setup)"),
      "MPI core provider communicator allocation failed",
      "MPI core provider communicator setup failed");
  return {std::move(*candidate), state};
}

sam::distributed::DistributedCoreConstructionBackend
BuildMpiDistributedCoreConstructionProvider(
    const MpiCollectiveTransport &transport,
    MpiCoreConstructionOptions options) {
  auto assembly = BuildMpiDistributedCoreConstructionProviderForAssembly(
      transport, std::move(options));
  return assembly.TakeBackend();
}

#if defined(SAM_STAGE4_MPI_CORE_TEST_HOOKS) && \
    SAM_STAGE4_MPI_CORE_TEST_HOOKS == 1
void detail::MpiCoreConstructionTestPeer::FailProviderStateAllocationOnce()
    noexcept {
  g_fail_provider_state_allocation_once = true;
}

void detail::MpiCoreConstructionTestPeer::FailRankMemoryAssemblyOnce()
    noexcept {
  g_fail_rank_memory_assembly_once = true;
}

void detail::MpiCoreConstructionTestPeer::FailPanelAllocationOnce() noexcept {
  g_fail_panel_allocation_once = true;
}

void detail::MpiCoreConstructionTestPeer::CorruptReceivedPanelOnce() noexcept {
  g_corrupt_received_panel_once = true;
}

void detail::MpiCoreConstructionTestPeer::FailPanelTransportPreflightOnce()
    noexcept {
  g_fail_panel_transport_preflight_once = true;
}

std::uint64_t
detail::MpiCoreConstructionTestPeer::panel_sequence_fingerprint() noexcept {
  return g_panel_sequence_fingerprint;
}
#endif

}  // namespace sam::platform
