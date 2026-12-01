#include "platform/mpi_uint64_range.h"
#include "benchmark/profiled_external_call.h"
#include "platform/scalapack_distributed_gemm_provider.h"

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

#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
bool g_fail_rank_allocation_once = false;
bool g_corrupt_rank_output_once = false;
#endif

[[noreturn]] void ThrowMpiFailure(const char *site) {
  throw sam::local::InternalFault(std::string(site) + " failed");
}

void RequireMpi(int status, const char *site) {
  if (status != MPI_SUCCESS) ThrowMpiFailure(site);
}

int CheckedInt(std::size_t value, const char *field) {
  if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw sam::local::ResourceLimit(std::string(field) +
                                    " exceeds the ScaLAPACK LP64 ABI");
  }
  return static_cast<int>(value);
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
  for (const char character : value) {
    HashByte(hash, static_cast<std::uint8_t>(
                       static_cast<unsigned char>(character)));
  }
}

std::uint64_t OptionsFingerprint(
    const ScalapackDistributedGemmOptions &options) noexcept {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_distributed_gemm_options.v1");
  HashString(&result, options.provider_version);
  HashString(&result, options.build_manifest);
  HashString(&result, options.validation_manifest);
  HashSize(&result, options.safety_reserve_bytes_per_rank);
  return result;
}

std::uint64_t RequestFingerprint(
    const sam::distributed::DistributedGemmEstimateRequest &request) noexcept {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_distributed_gemm_request.v1");
  for (const auto value : request.left_shape) HashSize(&result, value);
  for (const auto value : request.right_shape) HashSize(&result, value);
  for (const auto value : request.output_shape) HashSize(&result, value);
  HashSize(&result, static_cast<std::size_t>(request.left_operation));
  HashSize(&result, static_cast<std::size_t>(request.right_operation));
  for (const auto value : request.process_grid) HashSize(&result, value);
  for (const auto value : request.tile_shape) HashSize(&result, value);
  HashSize(&result, request.rank_order.size());
  for (const auto rank : request.rank_order) HashSize(&result, rank);
  HashSize(&result, request.maximum_left_elements_per_rank);
  HashSize(&result, request.maximum_right_elements_per_rank);
  HashSize(&result, request.maximum_output_elements_per_rank);
  HashSize(&result, request.per_rank_budget_bytes);
  return result;
}

bool CollectiveAll(MPI_Comm communicator, bool value) {
  const std::uint64_t local = value ? UINT64_C(1) : UINT64_C(0);
  std::uint64_t global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(PZGEMM validation)");
  return global == UINT64_C(1);
}

void RequireFingerprintAgreement(MPI_Comm communicator,
                                 std::uint64_t fingerprint,
                                 const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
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
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             site);
  return global_status;
}

void ThrowStatus(int status, const char *resource_message,
                 const char *fault_message) {
  if (status == 1) throw sam::local::ResourceLimit(resource_message);
  if (status != 0) throw sam::local::InternalFault(fault_message);
}

bool Finite(const std::vector<sam::Complex> &values) noexcept {
  return std::all_of(values.begin(), values.end(), [](const auto value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  });
}

bool Finite(const std::vector<ScalapackComplex128> &values) noexcept {
  return std::all_of(values.begin(), values.end(), [](const auto value) {
    return std::isfinite(value.real) && std::isfinite(value.imag);
  });
}

bool IsSupportedOperation(
    sam::distributed::DistributedGemmOperation operation) noexcept {
  return operation == sam::distributed::DistributedGemmOperation::kNoTranspose ||
         operation ==
             sam::distributed::DistributedGemmOperation::kConjugateTranspose;
}

std::array<std::size_t, 2> EffectiveShape(
    std::array<std::size_t, 2> shape,
    sam::distributed::DistributedGemmOperation operation) noexcept {
  if (operation ==
      sam::distributed::DistributedGemmOperation::kConjugateTranspose) {
    std::swap(shape[0], shape[1]);
  }
  return shape;
}

char ScalapackOperation(
    sam::distributed::DistributedGemmOperation operation) {
  if (operation == sam::distributed::DistributedGemmOperation::kNoTranspose) {
    return 'N';
  }
  if (operation ==
      sam::distributed::DistributedGemmOperation::kConjugateTranspose) {
    return 'C';
  }
  throw sam::local::LocalInputError("PZGEMM operation is unsupported");
}

struct ProviderState final {
  ~ProviderState() {
    if (communicator == MPI_COMM_NULL) return;
    int initialized = 0;
    int finalized = 0;
    sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kInitialized,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Initialized(&initialized); });
    if (initialized != 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFinalized,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Finalized(&finalized); });
    if (initialized != 0 && finalized == 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
  }

  MPI_Comm communicator = MPI_COMM_NULL;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  ScalapackDistributedGemmOptions options;
};

class ScalapackGrid final {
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
          "PZGEMM logical rank is absent from rank order");
    }
    const std::size_t slot =
        static_cast<std::size_t>(found - rank_order.begin());
    const int key = CheckedInt(slot, "PZGEMM process-grid slot");
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSplit,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_split(source, 0, key, &communicator_); }),
               "MPI_Comm_split(PZGEMM rank order)");
    try {
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_RETURN); }),
                 "MPI_Comm_set_errhandler(PZGEMM)");
      system_handle_ = Csys2blacs_handle(communicator_);
      if (system_handle_ < 0) {
        throw sam::local::InternalFault(
            "Csys2blacs_handle returned an invalid PZGEMM handle");
      }
      context_ = system_handle_;
      const int rows = CheckedInt(process_grid[0], "PZGEMM grid rows");
      const int columns = CheckedInt(process_grid[1], "PZGEMM grid columns");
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
            "BLACS process grid does not match PZGEMM layout");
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
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator_); });
  }

  MPI_Comm communicator_ = MPI_COMM_NULL;
  int system_handle_ = -1;
  int context_ = -1;
};

struct MatrixDescriptor final {
  std::array<int, kDescriptorLength> values{};
  ScalapackLocalMatrixLayout local;
  int rows = 0;
  int columns = 0;
};

MatrixDescriptor BuildDescriptor(
    int context, const sam::distributed::BlockCyclicMatrixLayoutV1 &layout,
    std::size_t logical_rank, const char *name) {
  MatrixDescriptor result;
  result.rows = CheckedInt(layout.global_shape()[0], name);
  result.columns = CheckedInt(layout.global_shape()[1], name);
  result.local = BuildScalapackLocalMatrixLayout(
      layout.global_shape(), layout.process_grid(), layout.tile_shape(),
      layout.rank_order(), logical_rank);
  const int row_block = CheckedInt(layout.tile_shape()[0], "PZGEMM row tile");
  const int column_block =
      CheckedInt(layout.tile_shape()[1], "PZGEMM column tile");
  const int leading =
      CheckedInt(result.local.leading_dimension, "PZGEMM leading dimension");
  int info = 0;
  descinit_(result.values.data(), &result.rows, &result.columns, &row_block,
            &column_block, &kZero, &kZero, &context, &leading, &info);
  if (info != 0) {
    throw sam::local::InternalFault(std::string(name) +
                                    " descriptor initialization failed");
  }
  return result;
}

std::size_t MaximumStorageElements(
    std::array<std::size_t, 2> global_shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order) {
  std::size_t maximum = 0;
  for (const auto rank : rank_order) {
    maximum = std::max(
        maximum,
        BuildScalapackLocalMatrixLayout(global_shape, process_grid,
                                        tile_shape, rank_order, rank)
            .storage_elements);
  }
  return maximum;
}

sam::distributed::DistributedGemmResourceEstimate Estimate(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedGemmEstimateRequest &request) {
  const auto effective_left =
      EffectiveShape(request.left_shape, request.left_operation);
  const auto effective_right =
      EffectiveShape(request.right_shape, request.right_operation);
  const bool valid =
      IsSupportedOperation(request.left_operation) &&
      IsSupportedOperation(request.right_operation) &&
      effective_left[0] != 0 && effective_left[1] != 0 &&
      effective_right[0] == effective_left[1] &&
      effective_right[1] != 0 && request.output_shape ==
          std::array<std::size_t, 2>{effective_left[0],
                                     effective_right[1]} &&
      request.process_grid[0] != 0 && request.process_grid[1] != 0 &&
      request.process_grid[0] <=
          std::numeric_limits<std::size_t>::max() / request.process_grid[1] &&
      request.process_grid[0] * request.process_grid[1] ==
          state->logical_size &&
      request.rank_order.size() == state->logical_size &&
      request.tile_shape[0] != 0 && request.tile_shape[1] != 0;
  if (!CollectiveAll(state->communicator, valid)) {
    throw sam::local::LocalInputError(
        "PZGEMM estimate is inconsistent with the process group");
  }
  RequireFingerprintAgreement(
      state->communicator, RequestFingerprint(request),
      "PZGEMM ranks received different estimate requests");

  const auto left_storage = MaximumStorageElements(
      request.left_shape, request.process_grid, request.tile_shape,
      request.rank_order);
  const auto right_storage = MaximumStorageElements(
      request.right_shape, request.process_grid, request.tile_shape,
      request.rank_order);
  const auto output_storage = MaximumStorageElements(
      request.output_shape, request.process_grid, request.tile_shape,
      request.rank_order);
  const std::size_t temporary = sam::local::CheckedMultiply(
      {sam::local::CheckedAdd(
           {left_storage, right_storage, output_storage}),
       sizeof(ScalapackComplex128)});
  const std::size_t output = sam::local::CheckedMultiply(
      {request.maximum_output_elements_per_rank, sizeof(sam::Complex)});
  const std::size_t total = sam::local::CheckedAdd(
      {temporary, output, state->options.safety_reserve_bytes_per_rank});
  return {temporary, output, state->options.safety_reserve_bytes_per_rank,
          total};
}

bool IsCompact(const ScalapackLocalMatrixLayout &layout) noexcept {
  return layout.storage_elements == layout.local_elements;
}

std::size_t MaximumPaddingStorageElements(
    const sam::distributed::DistributedGemmEstimateRequest &request) {
  std::size_t maximum = 0;
  for (const auto rank : request.rank_order) {
    std::size_t local = 0;
    for (const auto shape :
         {request.left_shape, request.right_shape, request.output_shape}) {
      const auto layout = BuildScalapackLocalMatrixLayout(
          shape, request.process_grid, request.tile_shape,
          request.rank_order, rank);
      if (!IsCompact(layout)) {
        local = sam::local::CheckedAdd({local, layout.storage_elements});
      }
    }
    maximum = std::max(maximum, local);
  }
  return maximum;
}

sam::distributed::DistributedGemmResourceEstimate EstimateConsuming(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedGemmEstimateRequest &request) {
  const std::size_t permutation_marker = std::max(
      {request.maximum_left_elements_per_rank,
       request.maximum_right_elements_per_rank,
       request.maximum_output_elements_per_rank});
  const std::size_t padding_storage = sam::local::CheckedMultiply(
      {MaximumPaddingStorageElements(request),
       sizeof(ScalapackComplex128)});
  const std::size_t temporary =
      sam::local::CheckedAdd({permutation_marker, padding_storage});
  const std::size_t output = sam::local::CheckedMultiply(
      {request.maximum_output_elements_per_rank, sizeof(sam::Complex)});
  const std::size_t total = sam::local::CheckedAdd(
      {temporary, output, state->options.safety_reserve_bytes_per_rank});
  return {temporary, output, state->options.safety_reserve_bytes_per_rank,
          total};
}

void ReorderRowMajorToColumnMajor(
    std::vector<sam::Complex> *values, std::size_t rows,
    std::size_t columns, std::vector<std::uint8_t> *visited) noexcept {
  const std::size_t count = values->size();
  if (count < 2 || rows == 1 || columns == 1) return;
  std::fill_n(visited->begin(), count, std::uint8_t{0});
  for (std::size_t start = 0; start < count; ++start) {
    if ((*visited)[start] != 0) continue;
    std::size_t current = start;
    sam::Complex pending = (*values)[current];
    for (;;) {
      const std::size_t next =
          (current % columns) * rows + current / columns;
      std::swap(pending, (*values)[next]);
      (*visited)[current] = 1;
      current = next;
      if (current == start) break;
    }
  }
}

const ScalapackComplex128 *AsScalapack(
    const std::vector<sam::Complex> &values) noexcept {
  static_assert(sizeof(sam::Complex) == sizeof(ScalapackComplex128));
  static_assert(alignof(sam::Complex) == alignof(ScalapackComplex128));
  return reinterpret_cast<const ScalapackComplex128 *>(
      static_cast<const void *>(values.data()));
}

ScalapackComplex128 *AsScalapack(
    std::vector<sam::Complex> *values) noexcept {
  return reinterpret_cast<ScalapackComplex128 *>(
      static_cast<void *>(values->data()));
}

void ConvertOutput(const std::vector<ScalapackComplex128> &source,
                   const ScalapackLocalMatrixLayout &layout,
                   std::vector<sam::Complex> *target) {
  if (target == nullptr || target->size() != layout.local_elements ||
      source.size() != layout.storage_elements) {
    throw sam::local::InternalFault(
        "PZGEMM output conversion storage is inconsistent");
  }
  for (std::size_t row = 0; row < layout.local_rows; ++row) {
    for (std::size_t column = 0; column < layout.local_columns; ++column) {
      const auto value = source[column * layout.leading_dimension + row];
      (*target)[row * layout.local_columns + column] =
          sam::Complex{value.real, value.imag};
    }
  }
}

void Multiply(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedGemmExecutionView &view) {
  const auto &plan = view.plan();
  const bool valid =
      view.logical_rank() == state->logical_rank &&
      plan.left_layout().process_group_size() == state->logical_size &&
      view.left_payload().size() ==
          plan.left_layout().local_shape(state->logical_rank).element_count &&
      view.right_payload().size() ==
          plan.right_layout().local_shape(state->logical_rank).element_count &&
      view.output_payload().size() ==
          plan.output_layout().local_shape(state->logical_rank).element_count &&
      Finite(view.left_payload()) && Finite(view.right_payload());
  if (!CollectiveAll(state->communicator, valid)) {
    throw sam::local::LocalInputError(
        "PZGEMM input is invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "PZGEMM ranks received different execution plans");
  ScalapackGrid grid(state->communicator, state->logical_rank,
                     plan.left_layout().rank_order(),
                     plan.left_layout().process_grid());
  const auto left = BuildDescriptor(grid.context(), plan.left_layout(),
                                    state->logical_rank, "PZGEMM left input");
  const auto right = BuildDescriptor(
      grid.context(), plan.right_layout(), state->logical_rank,
      "PZGEMM right input");
  const auto output = BuildDescriptor(
      grid.context(), plan.output_layout(), state->logical_rank,
      "PZGEMM output");

  std::vector<ScalapackComplex128> local_left;
  std::vector<ScalapackComplex128> local_right;
  std::vector<ScalapackComplex128> local_output;
  int allocation_status = 0;
  try {
#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
    const bool inject = g_fail_rank_allocation_once;
    g_fail_rank_allocation_once = false;
    if (inject && state->logical_rank == 0) throw std::bad_alloc();
#endif
    local_left = ToScalapackColumnMajor(view.left_payload(), left.local);
    local_right = ToScalapackColumnMajor(view.right_payload(), right.local);
    local_output.resize(output.local.storage_elements);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowStatus(GlobalStatus(grid.communicator(), allocation_status,
                           "MPI_Allreduce(PZGEMM allocation)"),
              "PZGEMM rank-local allocation failed",
              "PZGEMM rank-local preparation failed");

  const char left_operation = ScalapackOperation(plan.left_operation());
  const char right_operation = ScalapackOperation(plan.right_operation());
  const auto effective_left =
      EffectiveShape(plan.left_layout().global_shape(), plan.left_operation());
  const auto effective_right = EffectiveShape(plan.right_layout().global_shape(),
                                              plan.right_operation());
  const int rows = CheckedInt(effective_left[0], "PZGEMM result rows");
  const int columns =
      CheckedInt(effective_right[1], "PZGEMM result columns");
  const int inner = CheckedInt(effective_left[1], "PZGEMM inner dimension");
  const ScalapackComplex128 alpha{1.0, 0.0};
  const ScalapackComplex128 beta{0.0, 0.0};
  {
    sam::benchmark::ScopedPerformanceRegion profile(
        state->options.performance_profile,
        sam::benchmark::PerformanceRegion::kPzgemm);
    pzgemm_(&left_operation, &right_operation, &rows, &columns,
            &inner, &alpha, local_left.data(), &kOne, &kOne,
            left.values.data(), local_right.data(), &kOne, &kOne,
            right.values.data(), &beta, local_output.data(), &kOne, &kOne,
            output.values.data());
  }
#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
  const bool corrupt = g_corrupt_rank_output_once;
  g_corrupt_rank_output_once = false;
  if (corrupt && state->logical_rank == 0 && !local_output.empty()) {
    local_output.front().real = std::numeric_limits<double>::infinity();
  }
#endif
  if (!CollectiveAll(grid.communicator(), Finite(local_output))) {
    throw sam::local::NumericalFailure(
        "PZGEMM returned a non-finite rank-local output");
  }
  ConvertOutput(local_output, output.local, &view.output_payload());
}

void MultiplyConsuming(
    const std::shared_ptr<ProviderState> &state,
    const sam::distributed::DistributedGemmConsumingExecutionView &view) {
  const auto &plan = view.plan();
  const bool valid =
      view.logical_rank() == state->logical_rank &&
      plan.left_layout().process_group_size() == state->logical_size &&
      view.left_payload().size() ==
          plan.left_layout().local_shape(state->logical_rank).element_count &&
      view.right_payload().size() ==
          plan.right_layout().local_shape(state->logical_rank).element_count &&
      view.output_payload().size() ==
          plan.output_layout().local_shape(state->logical_rank).element_count &&
      Finite(view.left_payload()) && Finite(view.right_payload());
  if (!CollectiveAll(state->communicator, valid)) {
    throw sam::local::LocalInputError(
        "consuming PZGEMM input is invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "consuming PZGEMM ranks received different execution plans");
  const sam::distributed::DistributedGemmEstimateRequest request{
      plan.left_layout().global_shape(), plan.right_layout().global_shape(),
      plan.output_layout().global_shape(), plan.left_layout().process_grid(),
      plan.left_layout().tile_shape(), plan.left_layout().rank_order(),
      0, 0, 0, plan.per_rank_budget_bytes(), plan.left_operation(),
      plan.right_operation()};
  ScalapackGrid grid(state->communicator, state->logical_rank,
                     plan.left_layout().rank_order(),
                     plan.left_layout().process_grid());
  const auto left = BuildDescriptor(grid.context(), plan.left_layout(),
                                    state->logical_rank, "PZGEMM left input");
  const auto right = BuildDescriptor(
      grid.context(), plan.right_layout(), state->logical_rank,
      "PZGEMM right input");
  const auto output = BuildDescriptor(
      grid.context(), plan.output_layout(), state->logical_rank,
      "PZGEMM output");
  const std::size_t marker_elements = std::max(
      {view.left_payload().size(), view.right_payload().size(),
       view.output_payload().size()});
  std::vector<std::uint8_t> visited;
  std::vector<ScalapackComplex128> padded_left;
  std::vector<ScalapackComplex128> padded_right;
  std::vector<ScalapackComplex128> padded_output;
  int allocation_status = 0;
  try {
#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
    const bool inject = g_fail_rank_allocation_once;
    g_fail_rank_allocation_once = false;
    if (inject && state->logical_rank == 0) throw std::bad_alloc();
#endif
    visited.resize(marker_elements);
    if (!IsCompact(left.local)) {
      padded_left =
          ToScalapackColumnMajor(view.left_payload(), left.local);
    }
    if (!IsCompact(right.local)) {
      padded_right =
          ToScalapackColumnMajor(view.right_payload(), right.local);
    }
    if (!IsCompact(output.local)) {
      padded_output.resize(output.local.storage_elements);
    }
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  ThrowStatus(GlobalStatus(grid.communicator(), allocation_status,
                           "MPI_Allreduce(consuming PZGEMM allocation)"),
              "consuming PZGEMM rank-local allocation failed",
              "consuming PZGEMM rank-local preparation failed");

  if (IsCompact(left.local)) {
    ReorderRowMajorToColumnMajor(
        &view.left_payload(), left.local.local_rows, left.local.local_columns,
        &visited);
  }
  if (IsCompact(right.local)) {
    ReorderRowMajorToColumnMajor(
        &view.right_payload(), right.local.local_rows,
        right.local.local_columns, &visited);
  }
  const auto *left_values = IsCompact(left.local)
                                ? AsScalapack(view.left_payload())
                                : padded_left.data();
  const auto *right_values = IsCompact(right.local)
                                 ? AsScalapack(view.right_payload())
                                 : padded_right.data();
  auto *output_values = IsCompact(output.local)
                            ? AsScalapack(&view.output_payload())
                            : padded_output.data();
  const char left_operation = ScalapackOperation(plan.left_operation());
  const char right_operation = ScalapackOperation(plan.right_operation());
  const auto effective_left =
      EffectiveShape(plan.left_layout().global_shape(), plan.left_operation());
  const auto effective_right = EffectiveShape(plan.right_layout().global_shape(),
                                              plan.right_operation());
  const int rows = CheckedInt(effective_left[0], "PZGEMM result rows");
  const int columns =
      CheckedInt(effective_right[1], "PZGEMM result columns");
  const int inner = CheckedInt(effective_left[1], "PZGEMM inner dimension");
  const ScalapackComplex128 alpha{1.0, 0.0};
  const ScalapackComplex128 beta{0.0, 0.0};
  {
    sam::benchmark::ScopedPerformanceRegion profile(
        state->options.performance_profile,
        sam::benchmark::PerformanceRegion::kPzgemm);
    pzgemm_(&left_operation, &right_operation, &rows, &columns,
            &inner, &alpha, left_values, &kOne, &kOne,
            left.values.data(), right_values, &kOne, &kOne,
            right.values.data(), &beta, output_values, &kOne, &kOne,
            output.values.data());
  }
#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
  const bool corrupt = g_corrupt_rank_output_once;
  g_corrupt_rank_output_once = false;
  if (corrupt && state->logical_rank == 0 &&
      !view.output_payload().empty()) {
    view.output_payload().front() =
        sam::Complex{std::numeric_limits<double>::infinity(), 0.0};
  }
#endif
  const bool finite_output = IsCompact(output.local)
                                 ? Finite(view.output_payload())
                                 : Finite(padded_output);
  if (!CollectiveAll(grid.communicator(), finite_output)) {
    throw sam::local::NumericalFailure(
        "consuming PZGEMM returned a non-finite rank-local output");
  }
  if (IsCompact(output.local)) {
    ReorderRowMajorToColumnMajor(
        &view.output_payload(), output.local.local_columns,
        output.local.local_rows, &visited);
  } else {
    ConvertOutput(padded_output, output.local, &view.output_payload());
  }
}

}  // namespace

#if defined(SAM_SCALAPACK_GEMM_TEST_HOOKS) && \
    SAM_SCALAPACK_GEMM_TEST_HOOKS == 1
void detail::ScalapackGemmTestPeer::FailRankAllocationOnce() noexcept {
  g_fail_rank_allocation_once = true;
}

void detail::ScalapackGemmTestPeer::CorruptRankOutputOnce() noexcept {
  g_corrupt_rank_output_once = true;
}
#endif

sam::distributed::DistributedGemmBackend
BuildNetlibScalapackDistributedGemmBackend(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedGemmOptions options) {
  MPI_Comm source = detail::ScalapackProcessGroupAccess::Borrow(transport);
  if (source == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "PZGEMM provider requires a process-group communicator");
  }
  const bool valid =
      !options.provider_version.empty() && !options.build_manifest.empty() &&
      !options.validation_manifest.empty() &&
      options.safety_reserve_bytes_per_rank != 0 &&
      transport.logical_size() != 0 &&
      transport.logical_rank() < transport.logical_size();
  if (!CollectiveAll(source, valid)) {
    throw sam::local::LocalInputError(
        "PZGEMM provider options are invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      source, OptionsFingerprint(options),
      "PZGEMM provider options differ across ranks");

  std::shared_ptr<ProviderState> state;
  std::optional<sam::distributed::DistributedGemmBackend> candidate;
  int construction_status = 0;
  try {
    state = std::make_shared<ProviderState>();
    state->logical_rank = transport.logical_rank();
    state->logical_size = transport.logical_size();
    state->options = std::move(options);
    sam::distributed::DistributedGemmCapabilities capabilities{
        "netlib-scalapack-pzgemm", state->options.provider_version,
        state->options.build_manifest, state->options.validation_manifest,
        sam::distributed::DistributedGemmReadiness::kPlatformVerified,
        sam::distributed::DistributedGemmIntegerAbi::kLp64,
        sizeof(sam::Complex), alignof(sam::Complex), true, true, true};
    sam::distributed::DistributedGemmProviderFunctions functions;
    functions.estimate =
        [state](const auto &request) { return Estimate(state, request); };
    functions.multiply =
        [state](const auto &view) { Multiply(state, view); };
    functions.estimate_consuming = [state](const auto &request) {
      return EstimateConsuming(state, request);
    };
    functions.multiply_consuming =
        [state](const auto &view) { MultiplyConsuming(state, view); };
    candidate.emplace(sam::distributed::BuildCustomDistributedGemmBackend(
        std::move(capabilities), std::move(functions)));
  } catch (const std::bad_alloc &) {
    construction_status = 1;
  } catch (...) {
    construction_status = 2;
  }
  ThrowStatus(GlobalStatus(source, construction_status,
                           "MPI_Allreduce(PZGEMM provider construction)"),
              "PZGEMM provider construction allocation failed",
              "PZGEMM provider construction failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommDup,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_dup(source, &state->communicator); }),
             "MPI_Comm_dup(PZGEMM provider)");
  const int errhandler_status =
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackGemmProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(state->communicator, MPI_ERRORS_RETURN); }) ==
              MPI_SUCCESS
          ? 0
          : 2;
  ThrowStatus(GlobalStatus(state->communicator, errhandler_status,
                           "MPI_Allreduce(PZGEMM communicator setup)"),
              "PZGEMM communicator allocation failed",
              "PZGEMM communicator setup failed");
  return std::move(*candidate);
}

}  // namespace sam::platform
