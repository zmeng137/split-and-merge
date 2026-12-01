#include "platform/mpi_uint64_range.h"
#include "benchmark/profiled_external_call.h"
#include "platform/scalapack_distributed_orthogonalization_provider.h"

#include "benchmark/factor_stage_profile.h"
#include "benchmark/performance_profile.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "platform/scalapack_block_cyclic_layout.h"
#include "platform/scalapack_lp64_abi.h"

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

class detail::ScalapackProcessGroupAccess {
 public:
  static MPI_Comm Borrow(const MpiCollectiveTransport &transport) noexcept {
    return transport.BorrowGroupCommunicatorForScalapack();
  }
};

namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr int kDescriptorLength = 9;
constexpr int kOne = 1;
constexpr int kZero = 0;
constexpr int kWorkspaceQuery = -1;

#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
bool g_fail_provider_construction_once = false;
bool g_fail_rank_memory_assembly_once = false;
#endif

[[noreturn]] void ThrowMpiFailure(const char *site) {
  throw sam::local::InternalFault(std::string(site) + " failed");
}

void RequireMpi(int result, const char *site) {
  if (result != MPI_SUCCESS) ThrowMpiFailure(site);
}

int CheckedInt(std::size_t value, const char *field) {
  if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw sam::local::ResourceLimit(std::string(field) +
                                    " exceeds the ScaLAPACK LP64 ABI");
  }
  return static_cast<int>(value);
}

bool ValidWorkspaceSize(double value) noexcept {
  return std::isfinite(value) && value >= 1.0 &&
         std::trunc(value) == value &&
         value <= static_cast<double>(std::numeric_limits<int>::max());
}

std::size_t CheckedWorkspaceSize(double value, const char *field) {
  if (!ValidWorkspaceSize(value)) {
    throw sam::local::InternalFault(std::string(field) +
                                    " returned an invalid workspace size");
  }
  return static_cast<std::size_t>(value);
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
    const ScalapackOrthogonalizationOptions &options) noexcept {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_orthogonalization_options.v1");
  HashString(&result, options.provider_version);
  HashString(&result, options.build_manifest);
  HashString(&result, options.validation_manifest);
  HashSize(&result, options.safety_reserve_bytes_per_rank);
  return result;
}

std::uint64_t RequestFingerprint(
    const sam::distributed::OrthogonalizationEstimateRequest &request) {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_orthogonalization_request.v1");
  HashSize(&result, static_cast<std::size_t>(request.side));
  for (const auto value : request.global_shape) HashSize(&result, value);
  for (const auto value : request.process_grid) HashSize(&result, value);
  for (const auto value : request.tile_shape) HashSize(&result, value);
  HashSize(&result, request.world_size);
  HashSize(&result, request.per_rank_budget_bytes);
  HashSizes(&result, request.rank_order);
  HashSizes(&result, request.input_elements_per_rank);
  HashSizes(&result, request.implicit_elements_per_rank);
  HashSizes(&result, request.triangular_elements_per_rank);
  return result;
}

bool CollectiveAll(MPI_Comm communicator, bool local_value) {
  const std::uint64_t local = local_value ? UINT64_C(1) : UINT64_C(0);
  std::uint64_t global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK orthogonalization validation)");
  return global == UINT64_C(1);
}

void RequireFingerprintAgreement(MPI_Comm communicator,
                                 std::uint64_t fingerprint,
                                 const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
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
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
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

void RequireInfoAgreement(MPI_Comm communicator, int info,
                          const char *routine) {
  int minimum = 0;
  int maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &minimum, 1, MPI_INT, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK orthogonalization INFO min)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &maximum, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK orthogonalization INFO max)");
  if (minimum != maximum || info < 0) {
    throw sam::local::InternalFault(std::string(routine) +
                                    " rejected provider-owned arguments");
  }
  if (info > 0) {
    throw sam::local::NumericalFailure(std::string(routine) +
                                       " failed across the process grid");
  }
}

struct ProviderState {
  ~ProviderState() {
    if (communicator == MPI_COMM_NULL) return;
    int initialized = 0;
    int finalized = 0;
    sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kInitialized,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Initialized(&initialized); });
    if (initialized != 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFinalized,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Finalized(&finalized); });
    if (initialized != 0 && finalized == 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
  }

  MPI_Comm communicator = MPI_COMM_NULL;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  ScalapackOrthogonalizationOptions options;
};

class ScalapackGrid {
 public:
  ScalapackGrid(const ScalapackGrid &) = delete;
  ScalapackGrid &operator=(const ScalapackGrid &) = delete;

  ScalapackGrid(MPI_Comm source, std::size_t logical_rank,
                const std::vector<std::size_t> &rank_order,
                std::array<std::size_t, 2> process_grid) {
    const auto found =
        std::find(rank_order.begin(), rank_order.end(), logical_rank);
    if (found == rank_order.end()) {
      throw sam::local::LocalInputError(
          "ScaLAPACK logical rank is absent from rank order");
    }
    const std::size_t slot =
        static_cast<std::size_t>(found - rank_order.begin());
    const int key = CheckedInt(slot, "ScaLAPACK process-grid slot");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSplit,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_split(source, 0, key, &communicator_); }),
               "MPI_Comm_split(ScaLAPACK orthogonalization rank order)");
    try {
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_RETURN); }),
                 "MPI_Comm_set_errhandler(ScaLAPACK orthogonalization)");
      system_handle_ = Csys2blacs_handle(communicator_);
      if (system_handle_ < 0) {
        throw sam::local::InternalFault(
            "Csys2blacs_handle returned an invalid handle");
      }
      context_ = system_handle_;
      const int rows = CheckedInt(process_grid[0], "ScaLAPACK grid rows");
      const int columns =
          CheckedInt(process_grid[1], "ScaLAPACK grid columns");
      Cblacs_gridinit(&context_, "R", rows, columns);
      int actual_rows = 0;
      int actual_columns = 0;
      int actual_row = -1;
      int actual_column = -1;
      Cblacs_gridinfo(context_, &actual_rows, &actual_columns, &actual_row,
                      &actual_column);
      if (actual_rows != rows || actual_columns != columns ||
          actual_row != key / columns || actual_column != key % columns) {
        throw sam::local::InternalFault(
            "BLACS process grid does not match orthogonalization layout");
      }
    } catch (...) {
      Release();
      throw;
    }
  }

  ~ScalapackGrid() { Release(); }

  int context() const noexcept { return context_; }
  MPI_Comm communicator() const noexcept { return communicator_; }

 private:
  void Release() noexcept {
    if (context_ >= 0) {
      Cblacs_gridexit(context_);
      context_ = -1;
    }
    if (system_handle_ >= 0) {
      Cfree_blacs_system_handle(system_handle_);
      system_handle_ = -1;
    }
    if (communicator_ != MPI_COMM_NULL) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator_); });
  }

  MPI_Comm communicator_ = MPI_COMM_NULL;
  int system_handle_ = -1;
  int context_ = -1;
};

struct MatrixDescriptor {
  std::array<int, kDescriptorLength> values{};
  ScalapackLocalMatrixLayout local;
  int rows = 0;
  int columns = 0;
};

MatrixDescriptor BuildDescriptor(
    int context, std::array<std::size_t, 2> shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order, std::size_t logical_rank,
    const char *name) {
  MatrixDescriptor result;
  result.rows = CheckedInt(shape[0], name);
  result.columns = CheckedInt(shape[1], name);
  result.local = BuildScalapackLocalMatrixLayout(
      shape, process_grid, tile_shape, rank_order, logical_rank);
  const int row_block = CheckedInt(tile_shape[0], "ScaLAPACK row tile");
  const int column_block =
      CheckedInt(tile_shape[1], "ScaLAPACK column tile");
  const int leading =
      CheckedInt(result.local.leading_dimension, "ScaLAPACK leading dimension");
  int info = 0;
  descinit_(result.values.data(), &result.rows, &result.columns, &row_block,
            &column_block, &kZero, &kZero, &context, &leading, &info);
  if (info != 0) {
    throw sam::local::InternalFault(std::string(name) +
                                    " descriptor initialization failed");
  }
  return result;
}

struct WorkspaceGeometry {
  std::size_t work_elements;
  std::size_t tau_elements;
};

WorkspaceGeometry QueryWorkspace(
    sam::distributed::FactorizationSide side,
    const MatrixDescriptor &matrix,
    std::array<std::size_t, 2> tile_shape, MPI_Comm communicator,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  const std::size_t tau_elements = sam::local::CheckedAdd(
      {side == sam::distributed::FactorizationSide::kLeftBoundaryQr
           ? matrix.local.local_columns
           : matrix.local.local_rows,
       side == sam::distributed::FactorizationSide::kLeftBoundaryQr
           ? tile_shape[1]
           : tile_shape[0]});
  std::vector<ScalapackComplex128> local_matrix;
  std::vector<ScalapackComplex128> tau;
  int status = 0;
  try {
    local_matrix.resize(matrix.local.storage_elements);
    tau.resize(std::max<std::size_t>(1, tau_elements));
  } catch (const std::bad_alloc &) {
    status = 1;
  } catch (...) {
    status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(communicator, status,
                   "MPI_Allreduce(ScaLAPACK query allocation)"),
      "ScaLAPACK QR/LQ workspace-query allocation failed",
      "ScaLAPACK QR/LQ workspace-query preparation failed");

  ScalapackComplex128 factor_query{};
  int info = 0;
  {
   if (side == sam::distributed::FactorizationSide::kLeftBoundaryQr) {
      sam::benchmark::ScopedPerformanceRegion query_profile(
          performance_profile,
          side == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfWorkspaceQuery
              : sam::benchmark::PerformanceRegion::kPzgelqfWorkspaceQuery);
      pzgeqrf_(&matrix.rows, &matrix.columns, local_matrix.data(), &kOne,
               &kOne, matrix.values.data(), tau.data(), &factor_query,
               &kWorkspaceQuery, &info);
    } else {
      sam::benchmark::ScopedPerformanceRegion query_profile(
          performance_profile,
          side == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfWorkspaceQuery
              : sam::benchmark::PerformanceRegion::kPzgelqfWorkspaceQuery);
      pzgelqf_(&matrix.rows, &matrix.columns, local_matrix.data(), &kOne,
               &kOne, matrix.values.data(), tau.data(), &factor_query,
               &kWorkspaceQuery, &info);
    }
  }
  RequireInfoAgreement(communicator, info,
                       side == sam::distributed::FactorizationSide::kLeftBoundaryQr
                           ? "PZGEQRF workspace query"
                           : "PZGELQF workspace query");

  const int reflectors = std::min(matrix.rows, matrix.columns);
  const int implicit_rows =
      side == sam::distributed::FactorizationSide::kLeftBoundaryQr
          ? matrix.rows
          : reflectors;
  const int implicit_columns =
      side == sam::distributed::FactorizationSide::kLeftBoundaryQr
          ? reflectors
          : matrix.columns;
  ScalapackComplex128 generate_query{};
  info = 0;
  {
   if (side == sam::distributed::FactorizationSide::kLeftBoundaryQr) {
      sam::benchmark::ScopedPerformanceRegion query_profile(
          performance_profile,
          side == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfWorkspaceQuery
              : sam::benchmark::PerformanceRegion::kPzgelqfWorkspaceQuery);
      pzungqr_(&implicit_rows, &implicit_columns, &reflectors,
               local_matrix.data(), &kOne, &kOne, matrix.values.data(),
               tau.data(), &generate_query, &kWorkspaceQuery, &info);
    } else {
      sam::benchmark::ScopedPerformanceRegion query_profile(
          performance_profile,
          side == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfWorkspaceQuery
              : sam::benchmark::PerformanceRegion::kPzgelqfWorkspaceQuery);
      pzunglq_(&implicit_rows, &implicit_columns, &reflectors,
               local_matrix.data(), &kOne, &kOne, matrix.values.data(),
               tau.data(), &generate_query, &kWorkspaceQuery, &info);
    }
  }
  RequireInfoAgreement(communicator, info,
                       side == sam::distributed::FactorizationSide::kLeftBoundaryQr
                           ? "PZUNGQR workspace query"
                           : "PZUNGLQ workspace query");
  if (!CollectiveAll(communicator, ValidWorkspaceSize(factor_query.real) &&
                                       ValidWorkspaceSize(generate_query.real))) {
    throw sam::local::InternalFault(
        "ScaLAPACK QR/LQ workspace query returned an invalid size");
  }
  return {std::max(CheckedWorkspaceSize(factor_query.real, "factor LWORK"),
                   CheckedWorkspaceSize(generate_query.real,
                                        "orthogonal-generator LWORK")),
          tau_elements};
}

bool Finite(const std::vector<ScalapackComplex128> &values) noexcept {
  return std::all_of(values.begin(), values.end(), [](const auto &value) {
    return std::isfinite(value.real) && std::isfinite(value.imag);
  });
}

bool Finite(const std::vector<sam::Complex> &values) noexcept {
  return std::all_of(values.begin(), values.end(), [](const auto &value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  });
}

std::size_t AxisOwner(std::size_t index, std::size_t tile,
                      std::size_t grid) noexcept {
  return (index / tile) % grid;
}

std::size_t LocalIndex(std::size_t index, std::size_t tile,
                       std::size_t grid) noexcept {
  return (index / tile / grid) * tile + index % tile;
}

std::vector<sam::Complex> ExtractTriangular(
    sam::distributed::FactorizationSide side,
    const std::vector<ScalapackComplex128> &matrix,
    const MatrixDescriptor &matrix_descriptor,
    const MatrixDescriptor &triangular_descriptor,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape) {
  std::vector<sam::Complex> result(
      triangular_descriptor.local.local_elements);
  for (std::size_t row = 0;
       row < static_cast<std::size_t>(triangular_descriptor.rows); ++row) {
    if (AxisOwner(row, tile_shape[0], process_grid[0]) !=
        matrix_descriptor.local.process_row) {
      continue;
    }
    for (std::size_t column = 0;
         column < static_cast<std::size_t>(triangular_descriptor.columns);
         ++column) {
      if (AxisOwner(column, tile_shape[1], process_grid[1]) !=
          matrix_descriptor.local.process_column) {
        continue;
      }
      const bool retained =
          side == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? row <= column
              : row >= column;
      if (!retained) continue;
      const std::size_t local_row =
          LocalIndex(row, tile_shape[0], process_grid[0]);
      const std::size_t local_column =
          LocalIndex(column, tile_shape[1], process_grid[1]);
      const auto value =
          matrix[local_column * matrix_descriptor.local.leading_dimension +
                 local_row];
      result[local_row * triangular_descriptor.local.local_columns +
             local_column] = sam::Complex{value.real, value.imag};
    }
  }
  return result;
}

/// Extracts the top-left thin Q/LQ factor from provider-owned input storage.
/// The smaller block-cyclic layout is a local prefix of the input layout on
/// every process-grid coordinate, but the input leading dimension must remain
/// authoritative while reading the in-place ScaLAPACK result.
std::vector<sam::Complex> ExtractImplicit(
    const std::vector<ScalapackComplex128> &matrix,
    const MatrixDescriptor &matrix_descriptor,
    const MatrixDescriptor &implicit_descriptor) {
  if (implicit_descriptor.rows > matrix_descriptor.rows ||
      implicit_descriptor.columns > matrix_descriptor.columns ||
      implicit_descriptor.local.process_row !=
          matrix_descriptor.local.process_row ||
      implicit_descriptor.local.process_column !=
          matrix_descriptor.local.process_column) {
    throw sam::local::InternalFault(
        "ScaLAPACK implicit factor is not a top-left input submatrix");
  }
  std::vector<sam::Complex> result(
      implicit_descriptor.local.local_elements);
  for (std::size_t local_row = 0;
       local_row < implicit_descriptor.local.local_rows; ++local_row) {
    for (std::size_t local_column = 0;
         local_column < implicit_descriptor.local.local_columns;
         ++local_column) {
      const auto value =
          matrix[local_column * matrix_descriptor.local.leading_dimension +
                 local_row];
      result[local_row * implicit_descriptor.local.local_columns +
             local_column] = sam::Complex{value.real, value.imag};
    }
  }
  return result;
}

sam::distributed::OrthogonalizationResourceEstimate LocalMemoryEstimate(
    const ProviderState &state,
    const sam::distributed::OrthogonalizationEstimateRequest &request,
    const MatrixDescriptor &matrix, const WorkspaceGeometry &workspace) {
  // Orthogonalization estimate arrays are indexed by process-grid slot.
  const std::size_t slot = matrix.local.process_grid_slot;
  const std::size_t resident = sam::local::CheckedMultiply(
      {request.input_elements_per_rank[slot], sizeof(sam::Complex)});
  const std::size_t temporary = sam::local::CheckedAdd(
      {sam::local::CheckedMultiply(
           {matrix.local.storage_elements, sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {workspace.tau_elements, sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {workspace.work_elements, sizeof(ScalapackComplex128)})});
  const std::size_t implicit = sam::local::CheckedMultiply(
      {request.implicit_elements_per_rank[slot], sizeof(sam::Complex)});
  const std::size_t triangular = sam::local::CheckedMultiply(
      {request.triangular_elements_per_rank[slot], sizeof(sam::Complex)});
  const std::size_t apply_staging = sam::local::CheckedMultiply(
      {request.implicit_elements_per_rank[slot], sizeof(ScalapackComplex128)});
  const std::size_t total = sam::local::CheckedAdd(
      {resident, temporary, std::size_t{0}, implicit, triangular,
       apply_staging, state.options.safety_reserve_bytes_per_rank});
  return {resident,
          temporary,
          0,
          implicit,
          triangular,
          apply_staging,
          state.options.safety_reserve_bytes_per_rank,
          total};
}

std::vector<sam::distributed::OrthogonalizationResourceEstimate>
RankMemory(const std::shared_ptr<ProviderState> &state,
           const sam::distributed::OrthogonalizationEstimateRequest &request) {
  const bool side_valid =
      request.side == sam::distributed::FactorizationSide::kLeftBoundaryQr ||
      request.side == sam::distributed::FactorizationSide::kRightBoundaryLq;
  const bool local_valid =
      side_valid && request.global_shape[0] != 0 &&
      request.global_shape[1] != 0 &&
      request.world_size == state->logical_size &&
      request.rank_order.size() == state->logical_size &&
      request.input_elements_per_rank.size() == state->logical_size &&
      request.implicit_elements_per_rank.size() == state->logical_size &&
      request.triangular_elements_per_rank.size() == state->logical_size &&
      request.process_grid[0] != 0 && request.process_grid[1] != 0 &&
      request.process_grid[0] <=
          std::numeric_limits<std::size_t>::max() / request.process_grid[1] &&
      request.process_grid[0] * request.process_grid[1] == state->logical_size &&
      request.tile_shape[0] != 0 &&
      request.tile_shape[0] == request.tile_shape[1];
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK QR/LQ estimate is inconsistent with the process group");
  }
  RequireFingerprintAgreement(
      state->communicator, RequestFingerprint(request),
      "ScaLAPACK QR/LQ ranks received different estimate requests");

  ScalapackGrid grid(state->communicator, state->logical_rank,
                     request.rank_order, request.process_grid);
  const auto matrix = BuildDescriptor(
      grid.context(), request.global_shape, request.process_grid,
      request.tile_shape, request.rank_order, state->logical_rank,
      "ScaLAPACK QR/LQ input");
  const auto workspace =
      QueryWorkspace(request.side, matrix, request.tile_shape,
                     grid.communicator(),
                     state->options.performance_profile);
  std::optional<sam::distributed::OrthogonalizationResourceEstimate> local;
  int memory_status = 0;
  try {
    local.emplace(LocalMemoryEstimate(*state, request, matrix, workspace));
  } catch (const sam::local::ResourceLimit &) {
    memory_status = 1;
  } catch (const std::bad_alloc &) {
    memory_status = 1;
  } catch (...) {
    memory_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, memory_status,
                   "MPI_Allreduce(ScaLAPACK rank-memory arithmetic)"),
      "ScaLAPACK QR/LQ rank-memory arithmetic exceeded local limits",
      "ScaLAPACK QR/LQ rank-memory arithmetic failed");
  const std::array<std::uint64_t, 8> words{
      static_cast<std::uint64_t>(local->resident_bytes_per_rank),
      static_cast<std::uint64_t>(local->temporary_bytes_per_rank),
      static_cast<std::uint64_t>(local->communication_staging_bytes_per_rank),
      static_cast<std::uint64_t>(local->implicit_factor_bytes_per_rank),
      static_cast<std::uint64_t>(local->triangular_factor_bytes_per_rank),
      static_cast<std::uint64_t>(local->back_transform_staging_bytes_per_rank),
      static_cast<std::uint64_t>(local->safety_reserve_bytes_per_rank),
      static_cast<std::uint64_t>(local->total_peak_bytes_per_rank)};
  std::vector<std::uint64_t> gathered;
  int allocation_status = 0;
  try {
#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
    if (g_fail_rank_memory_assembly_once && state->logical_rank == 0) {
      throw std::bad_alloc();
    }
#endif
    gathered.resize(sam::local::CheckedMultiply(
        {state->logical_size, words.size()}));
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
  g_fail_rank_memory_assembly_once = false;
#endif
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, allocation_status,
                   "MPI_Allreduce(ScaLAPACK rank-memory assembly)"),
      "ScaLAPACK QR/LQ rank-memory assembly allocation failed",
      "ScaLAPACK QR/LQ rank-memory assembly failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllgather,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Allgather(words.data(), static_cast<int>(words.size()),
                           MPI_UINT64_T, gathered.data(),
                           static_cast<int>(words.size()), MPI_UINT64_T,
                           state->communicator); }),
             "MPI_Allgather(ScaLAPACK QR/LQ rank memory)");
  std::vector<sam::distributed::OrthogonalizationResourceEstimate> result;
  allocation_status = 0;
  try {
    result.reserve(state->logical_size);
    for (const std::size_t logical_rank : request.rank_order) {
      // MPI gathers logical ranks; the public result follows process slots.
      const auto *entry = gathered.data() + logical_rank * words.size();
      result.push_back({static_cast<std::size_t>(entry[0]),
                        static_cast<std::size_t>(entry[1]),
                        static_cast<std::size_t>(entry[2]),
                        static_cast<std::size_t>(entry[3]),
                        static_cast<std::size_t>(entry[4]),
                        static_cast<std::size_t>(entry[5]),
                        static_cast<std::size_t>(entry[6]),
                        static_cast<std::size_t>(entry[7])});
    }
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, allocation_status,
                   "MPI_Allreduce(ScaLAPACK rank-memory result)"),
      "ScaLAPACK QR/LQ rank-memory vector allocation failed",
      "ScaLAPACK QR/LQ rank-memory vector construction failed");
  return result;
}

sam::distributed::OrthogonalizationResourceEstimate Estimate(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::OrthogonalizationEstimateRequest &request) {
  const auto values = RankMemory(state, request);
  return *std::max_element(values.begin(), values.end(),
                           [](const auto &left, const auto &right) {
                             return left.total_peak_bytes_per_rank <
                                    right.total_peak_bytes_per_rank;
                           });
}

sam::distributed::DistributedOrthogonalizationResult Factorize(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedMatrixShardView &matrix,
    const sam::distributed::OrthogonalizationPlan &plan) {
  const bool local_valid =
      matrix.logical_rank() == state->logical_rank &&
      plan.rank_order().size() == state->logical_size &&
      plan.triangular_storage() ==
          sam::distributed::TriangularFactorStorage::kBlockCyclic &&
      (plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr ||
       plan.side() == sam::distributed::FactorizationSide::kRightBoundaryLq);
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK QR/LQ factorization input is invalid on at least one rank");
  }
  if (!CollectiveAll(state->communicator, Finite(matrix.local_payload()))) {
    throw sam::local::NumericalFailure(
        "ScaLAPACK QR/LQ input is non-finite on at least one rank");
  }
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "ScaLAPACK QR/LQ ranks received different execution plans");

  ScalapackGrid grid(state->communicator, state->logical_rank,
                     plan.rank_order(), plan.process_grid());
  const auto input = BuildDescriptor(
      grid.context(), plan.global_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK QR/LQ input");
  const auto triangular = BuildDescriptor(
      grid.context(), plan.triangular_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK triangular output");
  const auto implicit = BuildDescriptor(
      grid.context(), plan.implicit_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK implicit output");
  const auto workspace =
      QueryWorkspace(plan.side(), input, plan.tile_shape(),
                     grid.communicator(),
                     state->options.performance_profile);
  const int work_size =
      CheckedInt(workspace.work_elements, "ScaLAPACK QR/LQ LWORK");

  std::vector<ScalapackComplex128> local_matrix;
  std::vector<ScalapackComplex128> tau;
  std::vector<ScalapackComplex128> work;
  int allocation_status = 0;
  try {
    local_matrix =
        ToScalapackColumnMajor(matrix.local_payload(), input.local);
    tau.resize(std::max<std::size_t>(1, workspace.tau_elements));
    work.resize(workspace.work_elements);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(ScaLAPACK QR/LQ allocation)"),
      "ScaLAPACK QR/LQ rank-local allocation failed",
      "ScaLAPACK QR/LQ rank-local preparation failed");

  int info = 0;
  {
    sam::benchmark::ScopedFactorStage stage(
        sam::benchmark::FactorStage::kOrthogonalFactor, true,
        {true, plan.global_shape(), plan.process_grid(), plan.tile_shape(),
         state->logical_size,
         plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
             ? "PZGEQRF" : "PZGELQF"});
   if (plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr) {
      sam::benchmark::ScopedPerformanceRegion factorization_profile(
          state->options.performance_profile,
          plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfFactorization
              : sam::benchmark::PerformanceRegion::kPzgelqfFactorization);
      pzgeqrf_(&input.rows, &input.columns, local_matrix.data(), &kOne, &kOne,
               input.values.data(), tau.data(), work.data(), &work_size,
               &info);
    } else {
      sam::benchmark::ScopedPerformanceRegion factorization_profile(
          state->options.performance_profile,
          plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfFactorization
              : sam::benchmark::PerformanceRegion::kPzgelqfFactorization);
      pzgelqf_(&input.rows, &input.columns, local_matrix.data(), &kOne, &kOne,
               input.values.data(), tau.data(), work.data(), &work_size,
               &info);
    }
    RequireInfoAgreement(
        grid.communicator(), info,
        plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
            ? "PZGEQRF"
            : "PZGELQF");
  }

  std::vector<sam::Complex> local_triangular;
  allocation_status = 0;
  try {
    local_triangular = ExtractTriangular(
        plan.side(), local_matrix, input, triangular, plan.process_grid(),
        plan.tile_shape());
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(ScaLAPACK triangular extraction)"),
      "ScaLAPACK triangular output allocation failed",
      "ScaLAPACK triangular output extraction failed");

  const int reflectors = std::min(input.rows, input.columns);
  const int implicit_rows = implicit.rows;
  const int implicit_columns = implicit.columns;
  info = 0;
  {
    sam::benchmark::ScopedFactorStage stage(
        sam::benchmark::FactorStage::kOrthogonalGenerateQ, true,
        {true, plan.implicit_shape(), plan.process_grid(), plan.tile_shape(),
         state->logical_size,
         plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
             ? "PZUNGQR" : "PZUNGLQ"});
   if (plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr) {
      sam::benchmark::ScopedPerformanceRegion factorization_profile(
          state->options.performance_profile,
          plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfFactorization
              : sam::benchmark::PerformanceRegion::kPzgelqfFactorization);
      pzungqr_(&implicit_rows, &implicit_columns, &reflectors,
               local_matrix.data(), &kOne, &kOne, input.values.data(),
               tau.data(), work.data(), &work_size, &info);
    } else {
      sam::benchmark::ScopedPerformanceRegion factorization_profile(
          state->options.performance_profile,
          plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
              ? sam::benchmark::PerformanceRegion::kPzgeqrfFactorization
              : sam::benchmark::PerformanceRegion::kPzgelqfFactorization);
      pzunglq_(&implicit_rows, &implicit_columns, &reflectors,
               local_matrix.data(), &kOne, &kOne, input.values.data(),
               tau.data(), work.data(), &work_size, &info);
    }
    RequireInfoAgreement(
        grid.communicator(), info,
        plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr
            ? "PZUNGQR"
            : "PZUNGLQ");
    if (!CollectiveAll(grid.communicator(),
                       Finite(local_matrix) && Finite(local_triangular))) {
      throw sam::local::NumericalFailure(
          "ScaLAPACK QR/LQ returned a non-finite distributed factor");
    }
  }

  std::vector<sam::Complex> local_implicit;
  allocation_status = 0;
  try {
    local_implicit = ExtractImplicit(local_matrix, input, implicit);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(ScaLAPACK implicit conversion)"),
      "ScaLAPACK implicit-factor conversion allocation failed",
      "ScaLAPACK implicit-factor conversion failed");

  std::optional<sam::distributed::DistributedOrthogonalizationResult> result;
  allocation_status = 0;
  try {
    result.emplace(sam::distributed::BuildDistributedOrthogonalizationResult(
        plan, state->logical_rank, std::move(local_implicit),
        std::move(local_triangular)));
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(ScaLAPACK result construction)"),
      "ScaLAPACK orthogonalization result allocation failed",
      "ScaLAPACK orthogonalization result construction failed");
  return std::move(*result);
}

sam::distributed::RankLocalBackTransformResult Apply(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedImplicitOrthogonalFactor &implicit,
    const sam::distributed::RankLocalBackTransformInput &input,
    const sam::distributed::OrthogonalizationPlan &plan) {
  const bool local_valid =
      implicit.logical_rank() == state->logical_rank &&
      input.logical_rank() == state->logical_rank &&
      plan.rank_order().size() == state->logical_size;
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK apply input is invalid on at least one rank");
  }
  std::uint64_t apply_fingerprint=plan.fingerprint();
  const auto output_layout=input.output_layout();
  const auto word=[&](std::uint64_t value){for(unsigned shift=0;shift<64;shift+=8){apply_fingerprint^=(value>>shift)&255;apply_fingerprint*=UINT64_C(1099511628211);}};
  for(auto n:input.input_global_shape())word(n);
  for(auto n:input.output_global_shape())word(n);
  for(auto n:{output_layout.left_bond,output_layout.active_extent,output_layout.right_bond})word(n);
  RequireFingerprintAgreement(
      state->communicator, apply_fingerprint,
      "ScaLAPACK apply ranks received different execution plans");
  ScalapackGrid grid(state->communicator, state->logical_rank,
                     plan.rank_order(), plan.process_grid());
  const auto q = BuildDescriptor(
      grid.context(), implicit.global_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK implicit factor");
  const auto x = BuildDescriptor(
      grid.context(), input.input_global_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK apply input");
  const auto output = BuildDescriptor(
      grid.context(), input.output_global_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank,
      "ScaLAPACK apply output");

  std::vector<ScalapackComplex128> local_q;
  std::vector<ScalapackComplex128> local_x;
  std::vector<ScalapackComplex128> local_output;
  int allocation_status = 0;
  try {
    local_q = ToScalapackColumnMajor(implicit.local_payload(), q.local);
    local_x = ToScalapackColumnMajor(input.local_payload(), x.local);
    local_output.resize(output.local.storage_elements);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(PZGEMM allocation)"),
      "PZGEMM rank-local allocation failed",
      "PZGEMM rank-local preparation failed");

  const ScalapackComplex128 alpha{1.0, 0.0};
  const ScalapackComplex128 beta{0.0, 0.0};
  const char no_transpose = 'N';
  {
    sam::benchmark::ScopedFactorStage stage(
        sam::benchmark::FactorStage::kBackTransform, true,
        {true, input.output_global_shape(), plan.process_grid(), plan.tile_shape(),
         state->logical_size, "PZGEMM"});
   if (plan.side() == sam::distributed::FactorizationSide::kLeftBoundaryQr) {
      const int inner = q.columns;
      sam::benchmark::ScopedPerformanceRegion gemm_profile(
          state->options.performance_profile,
          sam::benchmark::PerformanceRegion::kPzgemm);
      pzgemm_(&no_transpose, &no_transpose, &q.rows, &x.columns, &inner,
              &alpha, local_q.data(), &kOne, &kOne, q.values.data(),
              local_x.data(), &kOne, &kOne, x.values.data(), &beta,
              local_output.data(), &kOne, &kOne, output.values.data());
    } else {
      const int inner = q.rows;
      sam::benchmark::ScopedPerformanceRegion gemm_profile(
          state->options.performance_profile,
          sam::benchmark::PerformanceRegion::kPzgemm);
      pzgemm_(&no_transpose, &no_transpose, &x.rows, &q.columns, &inner,
              &alpha, local_x.data(), &kOne, &kOne, x.values.data(),
              local_q.data(), &kOne, &kOne, q.values.data(), &beta,
              local_output.data(), &kOne, &kOne, output.values.data());
    }
    if (!CollectiveAll(grid.communicator(), Finite(local_output))) {
      throw sam::local::NumericalFailure(
          "PZGEMM returned a non-finite rank-local output");
    }
  }

  std::vector<sam::Complex> row_major;
  std::vector<std::vector<sam::Complex>> physical_pieces;
  allocation_status = 0;
  try {
    if(output_layout.enabled()){
      const auto packing=sam::distributed::BackTransformOutputPlan::Create(output_layout,plan.side(),input.output_global_shape(),
          plan.process_grid(),plan.tile_shape(),plan.rank_order(),state->logical_rank);
      physical_pieces.resize(packing.piece_count());
      for(std::size_t i=0;i<physical_pieces.size();++i){
        auto& piece=physical_pieces[i];piece.resize(packing.piece_elements(i));
        for(std::size_t k=0;k<piece.size();++k){
          const auto z=local_output.at(packing.NativeOffset(i,k));piece[k]={z.real,z.imag};
        }
      }
    }else row_major = FromScalapackColumnMajor(local_output, output.local);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(PZGEMM output conversion)"),
      "PZGEMM output conversion allocation failed",
      "PZGEMM output conversion failed");

  std::optional<sam::distributed::RankLocalBackTransformResult> result;
  allocation_status = 0;
  try {
    if(output_layout.enabled())result.emplace(sam::distributed::BuildPackedRankLocalBackTransformResult(
        plan,state->logical_rank,input.output_global_shape(),std::move(physical_pieces),output_layout));
    else result.emplace(sam::distributed::BuildRankLocalBackTransformResult(
        plan, state->logical_rank, std::move(row_major),
        input.expected_output_elements()));
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(grid.communicator(), allocation_status,
                   "MPI_Allreduce(PZGEMM result construction)"),
      "PZGEMM result allocation failed", "PZGEMM result construction failed");
  return std::move(*result);
}

std::vector<sam::distributed::OrthogonalizationApplyResourceEstimate>
ApplyMemory(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::OrthogonalizationPlan &plan,
    const std::array<std::size_t, 2> input_global_shape,
    const std::array<std::size_t, 2> output_global_shape) {
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "ScaLAPACK Apply-memory ranks received different execution plans");

  std::vector<sam::distributed::OrthogonalizationApplyResourceEstimate>
      result;
  int status = 0;
  try {
    result.resize(plan.rank_order().size());
    for (const std::size_t logical_rank : plan.rank_order()) {
      const auto q = BuildScalapackLocalMatrixLayout(
          plan.implicit_shape(), plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
      const auto x = BuildScalapackLocalMatrixLayout(
          input_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
      const auto y = BuildScalapackLocalMatrixLayout(
          output_global_shape, plan.process_grid(), plan.tile_shape(),
          plan.rank_order(), logical_rank);
      const std::size_t q_bytes = sam::local::CheckedMultiply(
          {q.storage_elements, sizeof(ScalapackComplex128)});
      const std::size_t x_bytes = sam::local::CheckedMultiply(
          {x.storage_elements, sizeof(ScalapackComplex128)});
      const std::size_t y_bytes = sam::local::CheckedMultiply(
          {y.storage_elements, sizeof(ScalapackComplex128)});
      result[q.process_grid_slot] = {
          q_bytes, x_bytes, y_bytes,
          sam::local::CheckedAdd({q_bytes, x_bytes, y_bytes})};
    }
  } catch (const std::bad_alloc &) {
    status = 1;
  } catch (...) {
    status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, status,
                   "MPI_Allreduce(ScaLAPACK Apply-memory assembly)"),
      "ScaLAPACK Apply-memory allocation failed",
      "ScaLAPACK Apply-memory assembly failed");
  return result;
}

}  // namespace

#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
void detail::ScalapackOrthogonalizationTestPeer::
    FailProviderConstructionOnce() noexcept {
  g_fail_provider_construction_once = true;
}

void detail::ScalapackOrthogonalizationTestPeer::
    FailRankMemoryAssemblyOnce() noexcept {
  g_fail_rank_memory_assembly_once = true;
}
#endif

MpiProviderAssemblyHandle<
    sam::distributed::DistributedOrthogonalizationBackend>
BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
    const MpiCollectiveTransport &transport,
    ScalapackOrthogonalizationOptions options) {
  MPI_Comm source = detail::ScalapackProcessGroupAccess::Borrow(transport);
  if (source == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "ScaLAPACK QR/LQ provider requires a process-group communicator");
  }
  const bool local_valid =
      !options.provider_version.empty() && !options.build_manifest.empty() &&
      !options.validation_manifest.empty() &&
      options.safety_reserve_bytes_per_rank != 0 &&
      transport.logical_size() != 0 &&
      transport.logical_rank() < transport.logical_size();
  if (!CollectiveAll(source, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK QR/LQ provider options are invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      source, OptionsFingerprint(options),
      "ScaLAPACK QR/LQ provider options differ across ranks");

  std::shared_ptr<ProviderState> state;
  std::optional<sam::distributed::DistributedOrthogonalizationBackend>
      candidate;
  int construction_status = 0;
  try {
#if defined(SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS) && \
    SAM_STAGE4_SCALAPACK_ORTH_TEST_HOOKS == 1
    if (g_fail_provider_construction_once && transport.logical_rank() == 0) {
      g_fail_provider_construction_once = false;
      throw std::bad_alloc();
    }
#endif
    state = std::make_shared<ProviderState>();
    state->logical_rank = transport.logical_rank();
    state->logical_size = transport.logical_size();
    state->options = options;
    sam::distributed::OrthogonalizationCapabilities capabilities{
        "netlib-scalapack-pzgeqrf-pzgelqf",
        state->options.provider_version,
        state->options.build_manifest,
        state->options.validation_manifest,
        sam::distributed::OrthogonalizationReadiness::kPlatformVerified,
        true,
        true,
        true,
        true};
    sam::distributed::OrthogonalizationProviderFunctions functions{
        [state](const auto &request) { return Estimate(state, request); },
        [state](const auto &matrix, const auto &plan) {
          return Factorize(state, matrix, plan);
        },
        [state](const auto &implicit, const auto &input, const auto &plan) {
          return Apply(state, implicit, input, plan);
        },
        [state](const auto &request) { return RankMemory(state, request); },
        [state](const auto &plan, const auto input_shape,
                const auto output_shape) {
          return ApplyMemory(state, plan, input_shape, output_shape);
        }};
    functions.supports_physical_output=true;
    candidate.emplace(
        sam::distributed::BuildDistributedOrthogonalizationBackend(
            std::move(capabilities), std::move(functions)));
  } catch (const std::bad_alloc &) {
    construction_status = 1;
  } catch (...) {
    construction_status = 2;
  }
  ThrowAllocationStatus(
      GlobalStatus(source, construction_status,
                   "MPI_Allreduce(ScaLAPACK QR/LQ provider construction)"),
      "ScaLAPACK QR/LQ provider construction allocation failed",
      "ScaLAPACK QR/LQ provider construction failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommDup,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_dup(source, &state->communicator); }),
             "MPI_Comm_dup(ScaLAPACK QR/LQ provider)");
  const int errhandler_status =
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackOrthogonalizationProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(state->communicator, MPI_ERRORS_RETURN); }) ==
              MPI_SUCCESS
          ? 0
          : 2;
  ThrowAllocationStatus(
      GlobalStatus(state->communicator, errhandler_status,
                   "MPI_Allreduce(ScaLAPACK QR/LQ communicator setup)"),
      "ScaLAPACK QR/LQ communicator allocation failed",
      "ScaLAPACK QR/LQ communicator setup failed");
  return {std::move(*candidate), state};
}

sam::distributed::DistributedOrthogonalizationBackend
BuildNetlibScalapackDistributedOrthogonalizationBackend(
    const MpiCollectiveTransport &transport,
    ScalapackOrthogonalizationOptions options) {
  auto assembly =
      BuildNetlibScalapackDistributedOrthogonalizationBackendForAssembly(
          transport, std::move(options));
  return assembly.TakeBackend();
}

}  // namespace sam::platform
