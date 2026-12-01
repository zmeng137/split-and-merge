#include "platform/mpi_uint64_range.h"
#include "benchmark/profiled_external_call.h"
#include "platform/scalapack_distributed_svd_provider.h"

#include "benchmark/factor_stage_profile.h"
#include "benchmark/performance_profile.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"
#include "platform/scalapack_block_cyclic_layout.h"
#include "platform/scalapack_lp64_abi.h"
#include "platform/scalapack_small_svd.h"
#include "platform/scalapack_svd_route.h"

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

#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
bool g_fail_provider_construction_once = false;
bool g_corrupt_workspace_query_once = false;
bool g_corrupt_singular_spectrum_once = false;
bool g_corrupt_post_call_output_once = false;
bool g_fail_u_output_conversion_once = false;
bool g_fail_vh_output_conversion_once = false;
std::size_t g_output_conversion_collective_count = 0;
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

void HashByte(std::uint64_t *hash, std::uint8_t value) {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashSize(std::uint64_t *hash, std::size_t value) {
  std::uint64_t word = static_cast<std::uint64_t>(value);
  for (std::size_t index = 0; index < sizeof(word); ++index) {
    HashByte(hash, static_cast<std::uint8_t>(word & UINT64_C(0xff)));
    word >>= 8U;
  }
}

void HashString(std::uint64_t *hash, const std::string &value) {
  HashSize(hash, value.size());
  for (const unsigned char character : value) HashByte(hash, character);
}

std::uint64_t OptionsFingerprint(
    const ScalapackDistributedSvdOptions &options) {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_provider_options.v1");
  HashString(&result, options.provider_version);
  HashString(&result, options.build_manifest);
  HashString(&result, options.validation_manifest);
  HashSize(&result, options.safety_reserve_bytes_per_rank);
  HashSize(&result, options.benchmark_buffer_allocator.has_value() ? 1 : 0);
  if (options.benchmark_buffer_allocator.has_value()) {
    HashString(&result, options.benchmark_buffer_allocator->identity);
  }
  return result;
}

template <typename T>
class ProviderBuffer final {
 public:
  ProviderBuffer() = default;
  ~ProviderBuffer() { Release(); }

  ProviderBuffer(const ProviderBuffer &) = delete;
  ProviderBuffer &operator=(const ProviderBuffer &) = delete;

  void Allocate(
      const char *role, const std::size_t size,
      const std::optional<ScalapackDistributedSvdBufferAllocator> &allocator) {
    if (data_ != nullptr || !ordinary_.empty() || size_ != 0) {
      throw sam::local::InternalFault("provider buffer was allocated twice");
    }
    size_ = size;
    if (!allocator.has_value()) {
      ordinary_.resize(size);
      data_ = ordinary_.data();
      return;
    }
    allocator_ = &*allocator;
    const std::size_t bytes = sam::local::CheckedMultiply({size, sizeof(T)});
    data_ = static_cast<T *>(
        allocator_->allocate(allocator_->context, role, bytes));
    if (data_ == nullptr) throw std::bad_alloc();
    std::fill(data_, data_ + size_, T{});
  }

  void Release() noexcept {
    if (allocator_ != nullptr && data_ != nullptr) {
      allocator_->release(allocator_->context, data_);
    }
    std::vector<T>().swap(ordinary_);
    data_ = nullptr;
    allocator_ = nullptr;
    size_ = 0;
  }

  T *data() noexcept { return data_; }
  const T *data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  T *begin() noexcept { return data_; }
  T *end() noexcept { return size_ == 0 ? data_ : data_ + size_; }
  const T *begin() const noexcept { return data_; }
  const T *end() const noexcept { return size_ == 0 ? data_ : data_ + size_; }
  T &operator[](const std::size_t index) noexcept { return data_[index]; }
  const T &operator[](const std::size_t index) const noexcept {
    return data_[index];
  }

 private:
  std::vector<T> ordinary_;
  T *data_ = nullptr;
  std::size_t size_ = 0;
  const ScalapackDistributedSvdBufferAllocator *allocator_ = nullptr;
};

bool CollectiveAll(MPI_Comm communicator, bool local_value) {
  const std::uint64_t local = local_value ? UINT64_C(1) : UINT64_C(0);
  std::uint64_t global = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK validation)");
  return global == UINT64_C(1);
}

int GlobalStatus(MPI_Comm communicator, int local_status, const char *site) {
  int global_status = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             site);
  return global_status;
}

void ThrowConstructionStatus(int status, const char *resource_message,
                             const char *fault_message) {
  if (status == 1) throw sam::local::ResourceLimit(resource_message);
  if (status != 0) throw sam::local::InternalFault(fault_message);
}

void RequireFingerprintAgreement(MPI_Comm communicator,
                                 std::uint64_t local_fingerprint,
                                 const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return sam::platform::AllreduceUint64Range(
            communicator, local_fingerprint, &minimum, &maximum); }),
             "MPI_Allreduce(fingerprint range)");
  if (minimum != maximum) throw sam::local::LocalInputError(message);
}

void RequireNumericalFingerprintAgreement(MPI_Comm communicator,
                                          std::uint64_t local_fingerprint,
                                          const char *message) {
  std::uint64_t minimum = 0;
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return sam::platform::AllreduceUint64Range(
            communicator, local_fingerprint, &minimum, &maximum); }),
             "MPI_Allreduce(fingerprint range)");
  if (minimum != maximum) throw sam::local::NumericalFailure(message);
}

struct ScalapackProviderState {
  ~ScalapackProviderState() {
    if (communicator == MPI_COMM_NULL) return;
    int initialized = 0;
    int finalized = 0;
    sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kInitialized,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Initialized(&initialized); });
    if (initialized != 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kFinalized,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Finalized(&finalized); });
    if (initialized != 0 && finalized == 0) sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommFree,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator); });
  }

  MPI_Comm communicator = MPI_COMM_NULL;
  std::size_t logical_rank = 0;
  std::size_t logical_size = 0;
  ScalapackDistributedSvdOptions options;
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
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_split(source, 0, key, &communicator_); }),
               "MPI_Comm_split(ScaLAPACK rank order)");
    try {
      RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(communicator_, MPI_ERRORS_RETURN); }),
                 "MPI_Comm_set_errhandler(ScaLAPACK)");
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
            "BLACS process grid does not match the execution layout");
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
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_free(&communicator_); });
  }

  MPI_Comm communicator_ = MPI_COMM_NULL;
  int system_handle_ = -1;
  int context_ = -1;
};

struct MatrixDescriptors {
  std::array<int, kDescriptorLength> matrix{};
  std::array<int, kDescriptorLength> u{};
  std::array<int, kDescriptorLength> vt{};
  ScalapackLocalMatrixLayout matrix_layout;
  ScalapackLocalMatrixLayout u_layout;
  ScalapackLocalMatrixLayout vt_layout;
  int rows = 0;
  int columns = 0;
  int full_rank = 0;
};

void InitializeDescriptor(std::array<int, kDescriptorLength> *descriptor,
                          std::array<std::size_t, 2> shape,
                          std::array<std::size_t, 2> tile_shape,
                          const ScalapackLocalMatrixLayout &local,
                          int context, const char *name) {
  const int rows = CheckedInt(shape[0], name);
  const int columns = CheckedInt(shape[1], name);
  const int row_block = CheckedInt(tile_shape[0], "ScaLAPACK row tile");
  const int column_block = CheckedInt(tile_shape[1], "ScaLAPACK column tile");
  const int leading_dimension =
      CheckedInt(local.leading_dimension, "ScaLAPACK leading dimension");
  int info = 0;
  descinit_(descriptor->data(), &rows, &columns, &row_block, &column_block,
            &kZero, &kZero, &context, &leading_dimension, &info);
  if (info != 0) {
    throw sam::local::InternalFault(std::string(name) +
                                    " descriptor initialization failed");
  }
}

MatrixDescriptors BuildDescriptors(
    int context, std::array<std::size_t, 2> shape,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape,
    const std::vector<std::size_t> &rank_order, std::size_t logical_rank,
    std::size_t maximum_vector_rank = 0) {
  if (tile_shape[0] != tile_shape[1]) {
    throw sam::local::LocalInputError(
        "PZGESVD requires equal row and column tile sizes");
  }
  const std::size_t full_rank = std::min(shape[0], shape[1]);
  const std::size_t vector_rank = maximum_vector_rank == 0
      ? full_rank : std::min(maximum_vector_rank, full_rank);
  MatrixDescriptors result;
  result.rows = CheckedInt(shape[0], "ScaLAPACK matrix rows");
  result.columns = CheckedInt(shape[1], "ScaLAPACK matrix columns");
  result.full_rank = CheckedInt(full_rank, "ScaLAPACK singular rank");
  result.matrix_layout = BuildScalapackLocalMatrixLayout(
      shape, process_grid, tile_shape, rank_order, logical_rank);
  result.u_layout = BuildScalapackLocalMatrixLayout(
      {shape[0], vector_rank}, process_grid, tile_shape, rank_order,
      logical_rank);
  result.vt_layout = BuildScalapackLocalMatrixLayout(
      {vector_rank, shape[1]}, process_grid, tile_shape, rank_order,
      logical_rank);
  InitializeDescriptor(&result.matrix, shape, tile_shape, result.matrix_layout,
                       context, "ScaLAPACK input matrix");
  InitializeDescriptor(&result.u, {shape[0], vector_rank}, tile_shape,
                       result.u_layout, context, "ScaLAPACK U matrix");
  InitializeDescriptor(&result.vt, {vector_rank, shape[1]}, tile_shape,
                       result.vt_layout, context, "ScaLAPACK VT matrix");
  return result;
}

struct WorkspaceSizes {
  std::size_t complex_elements;
  std::size_t real_elements;
};

struct OrthogonalWorkspaceSizes {
  std::size_t complex_elements;
  std::size_t tau_elements;
};

struct SvdPhaseMemoryInput {
  std::size_t resident_input_bytes;
  std::size_t provider_matrix_bytes;
  std::size_t provider_u_bytes;
  std::size_t provider_vh_bytes;
  std::size_t spectrum_bytes;
  std::size_t complex_workspace_bytes;
  std::size_t real_workspace_bytes;
  std::size_t provider_auxiliary_bytes;
  std::size_t output_u_bytes;
  std::size_t output_vh_bytes;
  std::size_t safety_reserve_bytes;
};

sam::distributed::DistributedSvdResourceEstimate BuildPhaseMemoryEstimate(
    const SvdPhaseMemoryInput &input,
    sam::distributed::DistributedSvdInputLifetime input_lifetime) {
  const std::size_t output = sam::local::CheckedAdd(
      {input.output_u_bytes, input.output_vh_bytes, input.spectrum_bytes});
  const std::size_t factorization_peak = sam::local::CheckedAdd(
      {input.provider_matrix_bytes, input.provider_u_bytes,
       input.provider_vh_bytes, input.spectrum_bytes,
       input.complex_workspace_bytes, input.real_workspace_bytes,
       input.provider_auxiliary_bytes});
  // Convert one factor at a time and release its ABI buffer before allocating
  // the other row-major factor.  Holding both ABI factors and both public
  // factors at once adds an avoidable full Vh allocation to tall SVDs.
  const std::size_t u_conversion_peak = sam::local::CheckedAdd(
      {input.provider_u_bytes, input.provider_vh_bytes,
       input.output_u_bytes, input.spectrum_bytes});
  const std::size_t vh_conversion_peak = sam::local::CheckedAdd(
      {input.output_u_bytes, input.provider_vh_bytes,
       input.output_vh_bytes, input.spectrum_bytes});
  const std::size_t conversion_peak =
      std::max(u_conversion_peak, vh_conversion_peak);
  const bool consuming =
      input_lifetime == sam::distributed::DistributedSvdInputLifetime::
                            kConsumedAfterProviderCopy;
  const std::size_t copy_peak = sam::local::CheckedAdd(
      {input.resident_input_bytes, input.provider_matrix_bytes});
  const std::size_t phased_peak =
      consuming ? std::max({copy_peak, factorization_peak, conversion_peak})
                : std::max(factorization_peak, conversion_peak);
  if (phased_peak < output) {
    throw sam::local::InternalFault(
        "ScaLAPACK SVD phase peak cannot cover its output");
  }
  const std::size_t temporary = phased_peak - output;
  const std::size_t charged_resident =
      consuming ? 0 : input.resident_input_bytes;
  const std::size_t total = sam::local::CheckedAdd(
      {charged_resident, temporary, output,
       input.safety_reserve_bytes});
  return {charged_resident, temporary, output, 0,
          input.safety_reserve_bytes, total};
}

WorkspaceSizes QueryWorkspace(
    const MatrixDescriptors &descriptors, MPI_Comm communicator,
    sam::benchmark::PerformanceProfileRecorder *performance_profile) {
  std::array<ScalapackComplex128, 1> matrix{};
  std::array<ScalapackComplex128, 1> u{};
  std::array<ScalapackComplex128, 1> vt{};
  std::array<double, 1> singular_values{};
  std::vector<double> real_work;
  bool allocated = true;
  try {
    real_work.resize(sam::local::CheckedAdd(
        {std::size_t{1}, sam::local::CheckedMultiply(
                             {std::size_t{4}, static_cast<std::size_t>(
                                                  std::max(descriptors.rows,
                                                           descriptors.columns))})}));
  } catch (const std::bad_alloc &) {
    allocated = false;
  }
  if (!CollectiveAll(communicator, allocated)) {
    throw sam::local::ResourceLimit(
        "PZGESVD workspace-query allocation failed");
  }
  ScalapackComplex128 query{};
  int info = 0;
  {
    sam::benchmark::ScopedPerformanceRegion query_profile(
        performance_profile,
        sam::benchmark::PerformanceRegion::kPzgesvdWorkspaceQuery);
    pzgesvd_("V", "V", &descriptors.rows, &descriptors.columns,
             matrix.data(), &kOne, &kOne, descriptors.matrix.data(),
             singular_values.data(), u.data(), &kOne, &kOne,
             descriptors.u.data(), vt.data(), &kOne, &kOne,
             descriptors.vt.data(), &query, &kWorkspaceQuery,
             real_work.data(), &info);
  }
#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
  if (g_corrupt_workspace_query_once) {
    query.real = std::numeric_limits<double>::quiet_NaN();
    g_corrupt_workspace_query_once = false;
  }
#endif
  int minimum_info = 0;
  int maximum_info = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &minimum_info, 1, MPI_INT, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(PZGESVD query INFO minimum)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &maximum_info, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             "MPI_Allreduce(PZGESVD query INFO maximum)");
  if (minimum_info != maximum_info || info < 0) {
    throw sam::local::InternalFault(
        "PZGESVD workspace query rejected provider-owned arguments "
        "inconsistently");
  }
  if (info > 0) {
    throw sam::local::NumericalFailure(
        "PZGESVD workspace query failed across the process grid");
  }
  if (!CollectiveAll(communicator, ValidWorkspaceSize(query.real) &&
                                       ValidWorkspaceSize(real_work[0]))) {
    throw sam::local::InternalFault(
        "PZGESVD workspace query returned an invalid size on at least one "
        "rank");
  }
  return {CheckedWorkspaceSize(query.real, "PZGESVD LWORK"),
          CheckedWorkspaceSize(real_work[0], "PZGESVD RWORK")};
}

void RequireInfoAgreement(MPI_Comm communicator, int info,
                          const char *operation) {
  int minimum_info = 0;
  int maximum_info = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &minimum_info, 1, MPI_INT, MPI_MIN,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK INFO minimum)");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&info, &maximum_info, 1, MPI_INT, MPI_MAX,
                           communicator); }),
             "MPI_Allreduce(ScaLAPACK INFO maximum)");
  if (minimum_info != maximum_info || info < 0) {
    throw sam::local::InternalFault(std::string(operation) +
                                    " rejected provider-owned arguments "
                                    "inconsistently");
  }
  if (info > 0) {
    throw sam::local::NumericalFailure(std::string(operation) +
                                       " failed across the process grid; "
                                       "INFO=" + std::to_string(info));
  }
}

OrthogonalWorkspaceSizes QueryOrthogonalWorkspace(
    const MatrixDescriptors &descriptors,
    std::array<std::size_t, 2> tile_shape, MPI_Comm communicator,
    sam::benchmark::PerformanceProfileRecorder *performance_profile,
    ScalapackSvdRoute route) {
  const bool qr = route == ScalapackSvdRoute::kTallQr;
  const auto factor = qr ? pzgeqrf_ : pzgelqf_;
  const auto generate = qr ? pzungqr_ : pzunglq_;
  const auto region = qr
      ? sam::benchmark::PerformanceRegion::kPzgeqrfWorkspaceQuery
      : sam::benchmark::PerformanceRegion::kPzgelqfWorkspaceQuery;
  const std::size_t tau_elements = sam::local::CheckedAdd(
      {qr ? descriptors.matrix_layout.local_columns
          : descriptors.matrix_layout.local_rows, tile_shape[qr ? 1 : 0]});
  // Native workspace queries require no matrix/tau allocation.
  ScalapackComplex128 matrix{}, tau{}, factor_query{}, generate_query{};
  int info = 0;
  {
    sam::benchmark::ScopedPerformanceRegion query(performance_profile, region);
    factor(&descriptors.rows, &descriptors.columns, &matrix, &kOne, &kOne,
           descriptors.matrix.data(), &tau, &factor_query, &kWorkspaceQuery, &info);
  }
  RequireInfoAgreement(communicator, info, qr ? "PZGEQRF query" : "PZGELQF query");
  {
    sam::benchmark::ScopedPerformanceRegion query(performance_profile, region);
    generate(&descriptors.rows, &descriptors.columns, &descriptors.full_rank,
             &matrix, &kOne, &kOne, descriptors.matrix.data(), &tau,
             &generate_query, &kWorkspaceQuery, &info);
  }
  RequireInfoAgreement(communicator, info, qr ? "PZUNGQR query" : "PZUNGLQ query");
  if (!CollectiveAll(communicator, ValidWorkspaceSize(factor_query.real) &&
                                      ValidWorkspaceSize(generate_query.real)))
    throw sam::local::InternalFault("ScaLAPACK QR/LQ workspace query is invalid");
  return {std::max(CheckedWorkspaceSize(factor_query.real, "QR/LQ LWORK"),
                   CheckedWorkspaceSize(generate_query.real, "Q generation LWORK")),
          tau_elements};
}

WorkspaceSizes MaximumWorkspace(MPI_Comm communicator,
                                WorkspaceSizes local) {
  const std::array<std::uint64_t, 2> local_words{
      static_cast<std::uint64_t>(local.complex_elements),
      static_cast<std::uint64_t>(local.real_elements)};
  std::array<std::uint64_t, 2> maximum{};
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(local_words.data(), maximum.data(), 2, MPI_UINT64_T,
                           MPI_MAX, communicator); }),
             "MPI_Allreduce(ScaLAPACK workspace)");
  if (maximum[0] > std::numeric_limits<std::size_t>::max() ||
      maximum[1] > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "ScaLAPACK workspace exceeds the platform size type");
  }
  return {static_cast<std::size_t>(maximum[0]),
          static_cast<std::size_t>(maximum[1])};
}

OrthogonalWorkspaceSizes MaximumWorkspace(
    MPI_Comm communicator, OrthogonalWorkspaceSizes local) {
  const std::array<std::uint64_t, 2> local_words{
      static_cast<std::uint64_t>(local.complex_elements),
      static_cast<std::uint64_t>(local.tau_elements)};
  std::array<std::uint64_t, 2> maximum{};
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(local_words.data(), maximum.data(), 2, MPI_UINT64_T,
                           MPI_MAX, communicator); }),
             "MPI_Allreduce(ScaLAPACK LQ workspace)");
  if (maximum[0] > std::numeric_limits<std::size_t>::max() ||
      maximum[1] > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "ScaLAPACK LQ workspace exceeds the platform size type");
  }
  return {static_cast<std::size_t>(maximum[0]),
          static_cast<std::size_t>(maximum[1])};
}

std::size_t MaximumSize(MPI_Comm communicator, std::size_t local,
                        const char *site) {
  const std::uint64_t local_word = static_cast<std::uint64_t>(local);
  std::uint64_t maximum = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&local_word, &maximum, 1, MPI_UINT64_T, MPI_MAX,
                           communicator); }),
             site);
  if (maximum > std::numeric_limits<std::size_t>::max()) {
    throw sam::local::ResourceLimit(
        "ScaLAPACK local matrix size exceeds the platform size type");
  }
  return static_cast<std::size_t>(maximum);
}

template <typename MatrixBuffer, typename CoreBuffer>
void ExtractTriangular(
    const MatrixBuffer &matrix, const MatrixDescriptors &matrix_descriptors,
    const MatrixDescriptors &square_descriptors,
    std::array<std::size_t, 2> process_grid,
    std::array<std::size_t, 2> tile_shape, bool upper, CoreBuffer *core) {
  std::fill(core->begin(), core->end(), ScalapackComplex128{});
  const auto &layout = square_descriptors.matrix_layout;
  // Visit local coordinates only. Source and upper-left core share the same
  // block-cyclic origin, grid, tile and owner, so their local indices agree.
  for (std::size_t column = 0; column < layout.local_columns; ++column) {
    const auto global_column = (column / tile_shape[1] * process_grid[1] +
        layout.process_column) * tile_shape[1] + column % tile_shape[1];
    for (std::size_t row = 0; row < layout.local_rows; ++row) {
      const auto global_row = (row / tile_shape[0] * process_grid[0] +
          layout.process_row) * tile_shape[0] + row % tile_shape[0];
      if (upper ? global_row > global_column : global_row < global_column)
        continue;
      (*core)[column * layout.leading_dimension + row] =
          matrix[column * matrix_descriptors.matrix_layout.leading_dimension + row];
    }
  }
}

bool Finite(const ScalapackComplex128 &value) {
  return std::isfinite(value.real) && std::isfinite(value.imag);
}

bool Finite(const std::vector<sam::Complex> &values) {
  return std::all_of(values.begin(), values.end(), [](sam::Complex value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  });
}

template <typename Buffer>
bool FiniteProviderBuffer(const Buffer &values) {
  return std::all_of(values.begin(), values.end(),
                     [](const auto &value) { return Finite(value); });
}

void CopyToScalapackColumnMajor(
    const std::vector<sam::Complex> &row_major,
    const ScalapackLocalMatrixLayout &layout,
    ProviderBuffer<ScalapackComplex128> *column_major) {
  if (row_major.size() != layout.local_elements ||
      column_major->size() != layout.storage_elements) {
    throw sam::local::InternalFault(
        "benchmark provider input layout size is inconsistent");
  }
  for (std::size_t row = 0; row < layout.local_rows; ++row) {
    for (std::size_t column = 0; column < layout.local_columns; ++column) {
      const auto &value = row_major[row * layout.local_columns + column];
      (*column_major)[column * layout.leading_dimension + row] =
          {value.real(), value.imag()};
    }
  }
}

template <typename Buffer>
std::vector<sam::Complex> FromProviderColumnMajor(
    const Buffer &column_major,
    const ScalapackLocalMatrixLayout &layout,
    const ScalapackLocalMatrixLayout &prefix) {
  if (column_major.size() != layout.storage_elements ||
      prefix.local_rows > layout.local_rows || prefix.local_columns > layout.local_columns) {
    throw sam::local::InternalFault(
        "benchmark provider output layout size is inconsistent");
  }
  std::vector<sam::Complex> row_major(prefix.local_elements);
  for (std::size_t row = 0; row < prefix.local_rows; ++row) {
    for (std::size_t column = 0; column < prefix.local_columns; ++column) {
      const auto &value =
          column_major[column * layout.leading_dimension + row];
      row_major[row * prefix.local_columns + column] =
          sam::Complex{value.real, value.imag};
    }
  }
  return row_major;
}

bool ValidSingularSpectrum(const std::vector<double> &values) noexcept {
  double previous = std::numeric_limits<double>::infinity();
  for (const double value : values) {
    if (!std::isfinite(value) || value < 0.0 || value > previous) return false;
    previous = value;
  }
  return true;
}

std::uint64_t SingularSpectrumFingerprint(
    const std::vector<double> &values) noexcept {
  std::uint64_t result = kFnvOffset;
  HashString(&result, "sam.scalapack_singular_spectrum.v1");
  HashSize(&result, values.size());
  for (const double value : values) {
    const auto *bytes = reinterpret_cast<const unsigned char *>(&value);
    for (std::size_t index = 0; index < sizeof(value); ++index) {
      HashByte(&result, bytes[index]);
    }
  }
  return result;
}

sam::distributed::DistributedSvdResourceEstimate Estimate(
    const std::shared_ptr<ScalapackProviderState> &state,
    const sam::distributed::DistributedSvdEstimateRequest &request) {
  // Prefix storage adds collectives below. Agree before any cap-dependent
  // branch, including the legacy zero/full route, to keep ranks in lockstep.
  RequireFingerprintAgreement(state->communicator,
      static_cast<std::uint64_t>(request.maximum_vector_rank),
      "ScaLAPACK ranks requested different leading vector caps");
  const bool local_valid =
      request.global_shape[0] != 0 && request.global_shape[1] != 0 &&
      request.process_grid[0] != 0 && request.process_grid[1] != 0 &&
      request.tile_shape[0] != 0 &&
      request.tile_shape[0] == request.tile_shape[1] &&
      request.world_size == state->logical_size &&
      request.process_grid[0] <=
          std::numeric_limits<std::size_t>::max() / request.process_grid[1] &&
      request.process_grid[0] * request.process_grid[1] ==
          request.world_size;
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK estimate request is inconsistent with the process group");
  }
  std::vector<std::size_t> identity;
  int identity_allocation_status = 0;
  try {
    identity.resize(request.world_size);
  } catch (const std::bad_alloc &) {
    identity_allocation_status = 1;
  } catch (...) {
    identity_allocation_status = 2;
  }
  int global_identity_allocation_status = 0;
  RequireMpi(
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&identity_allocation_status,
                    &global_identity_allocation_status, 1, MPI_INT, MPI_MAX,
                    state->communicator); }),
      "MPI_Allreduce(ScaLAPACK identity rank-order allocation status)");
  if (global_identity_allocation_status == 1) {
    throw sam::local::ResourceLimit(
        "ScaLAPACK identity rank-order allocation failed");
  }
  if (global_identity_allocation_status != 0) {
    throw sam::local::InternalFault(
        "ScaLAPACK identity rank-order preparation failed");
  }
  for (std::size_t rank = 0; rank < identity.size(); ++rank) {
    identity[rank] = rank;
  }
  ScalapackGrid grid(state->communicator, state->logical_rank, identity,
                     request.process_grid);
  const MatrixDescriptors descriptors = BuildDescriptors(
      grid.context(), request.global_shape, request.process_grid,
      request.tile_shape, identity, state->logical_rank);
  WorkspaceSizes workspace{};
  std::size_t provider_auxiliary_bytes = 0;
  const auto route = SelectScalapackSvdRoute(request.global_shape[0],
                                             request.global_shape[1]);
  if (route != ScalapackSvdRoute::kDirect) {
    const auto square_shape = ScalapackSvdCoreShape(request.global_shape);
    const MatrixDescriptors square_descriptors = BuildDescriptors(
        grid.context(), square_shape, request.process_grid,
        request.tile_shape, identity, state->logical_rank);
    const WorkspaceSizes square_svd_workspace = MaximumWorkspace(
        grid.communicator(),
        QueryWorkspace(square_descriptors, grid.communicator(),
                       state->options.performance_profile));
    const OrthogonalWorkspaceSizes orthogonal_workspace = MaximumWorkspace(
        grid.communicator(),
        QueryOrthogonalWorkspace(descriptors, request.tile_shape,
                         grid.communicator(),
                         state->options.performance_profile, route));
    workspace = {std::max(square_svd_workspace.complex_elements,
                          orthogonal_workspace.complex_elements),
                 square_svd_workspace.real_elements};
    const std::size_t square_storage = MaximumSize(
        grid.communicator(),
        square_descriptors.matrix_layout.storage_elements,
        "MPI_Allreduce(ScaLAPACK square storage)");
    provider_auxiliary_bytes = sam::local::CheckedMultiply(
        {sam::local::CheckedAdd(
             {sam::local::CheckedMultiply({std::size_t{2}, square_storage}),
              orthogonal_workspace.tau_elements}),
         sizeof(ScalapackComplex128)});
  } else {
    workspace = MaximumWorkspace(
        grid.communicator(),
        QueryWorkspace(descriptors, grid.communicator(),
                       state->options.performance_profile));
  }

  const auto core = ScalapackSvdCoreShape(request.global_shape);
  if (NeedsSmallScalapackSvd(CheckedInt(core[0], "SVD core rows"),
                            CheckedInt(core[1], "SVD core columns"),
                            CheckedInt(state->logical_size, "small SVD ranks"))) {
    SmallScalapackSvd small(grid.communicator(), static_cast<int>(core[0]),
                            static_cast<int>(core[1]), state->options.performance_profile);
    provider_auxiliary_bytes = sam::local::CheckedAdd(
        {provider_auxiliary_bytes, small.QueryBytes()});
  }
  const std::size_t resident = sam::local::CheckedMultiply(
      {request.maximum_input_elements_per_rank, sizeof(sam::Complex)});
  std::size_t provider_u_elements = request.maximum_u_elements_per_rank;
  std::size_t provider_vh_elements = request.maximum_vh_elements_per_rank;
  if (request.maximum_vector_rank != 0) {
    const auto output = BuildDescriptors(grid.context(), request.global_shape,
        request.process_grid, request.tile_shape, identity, state->logical_rank,
        request.maximum_vector_rank);
    provider_u_elements = MaximumSize(grid.communicator(),
        (route == ScalapackSvdRoute::kTallQr ? output : descriptors).u_layout.storage_elements,
        "MPI_Allreduce(leading U storage)");
    provider_vh_elements = MaximumSize(grid.communicator(),
        (route == ScalapackSvdRoute::kWideLq ? output : descriptors).vt_layout.storage_elements,
        "MPI_Allreduce(leading Vh storage)");
  }
  return BuildPhaseMemoryEstimate(
      {resident,
       sam::local::CheckedMultiply(
           {request.maximum_input_elements_per_rank,
            sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {provider_u_elements,
            sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {provider_vh_elements,
            sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {std::min(request.global_shape[0], request.global_shape[1]),
            sizeof(double)}),
       sam::local::CheckedMultiply(
           {workspace.complex_elements, sizeof(ScalapackComplex128)}),
       sam::local::CheckedMultiply(
           {workspace.real_elements, sizeof(double)}),
       provider_auxiliary_bytes,
       sam::local::CheckedMultiply(
           {request.maximum_u_elements_per_rank, sizeof(sam::Complex)}),
       sam::local::CheckedMultiply(
           {request.maximum_vh_elements_per_rank, sizeof(sam::Complex)}),
       state->options.safety_reserve_bytes_per_rank},
      request.input_lifetime);
}

sam::distributed::DistributedSvdResult FactorizeImpl(
    const std::shared_ptr<ScalapackProviderState> &state,
    const std::vector<sam::Complex> &local_payload,
    std::size_t logical_rank,
    const sam::distributed::DistributedSvdExecutionPlan &plan,
    sam::distributed::ReleasedLeasedBuffer<sam::Complex> *consumed_input) {
  const bool local_valid =
      logical_rank == state->logical_rank &&
      plan.rank_order().size() == state->logical_size &&
      plan.process_grid()[0] != 0 && plan.process_grid()[1] != 0 &&
      plan.process_grid()[0] <=
          std::numeric_limits<std::size_t>::max() / plan.process_grid()[1] &&
      plan.process_grid()[0] * plan.process_grid()[1] == state->logical_size &&
      plan.tile_shape()[0] == plan.tile_shape()[1];
  if (!CollectiveAll(state->communicator, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK factorization input is invalid on at least one rank");
  }
  if (!CollectiveAll(state->communicator, Finite(local_payload))) {
    throw sam::local::NumericalFailure(
        "ScaLAPACK factorization input is non-finite on at least one rank");
  }
  RequireFingerprintAgreement(
      state->communicator, plan.fingerprint(),
      "ScaLAPACK ranks received different execution plans");

  ScalapackGrid grid(state->communicator, state->logical_rank,
                     plan.rank_order(), plan.process_grid());
  const MatrixDescriptors descriptors = BuildDescriptors(
      grid.context(), plan.global_shape(), plan.process_grid(),
      plan.tile_shape(), plan.rank_order(), state->logical_rank);
  const auto route = SelectScalapackSvdRoute(
      static_cast<std::size_t>(descriptors.rows),
      static_cast<std::size_t>(descriptors.columns));
  const bool wide = route == ScalapackSvdRoute::kWideLq;
  const bool tall = route == ScalapackSvdRoute::kTallQr;
  const bool reduced = wide || tall;
  const MatrixDescriptors output_descriptors = BuildDescriptors(grid.context(),
      plan.global_shape(), plan.process_grid(), plan.tile_shape(), plan.rank_order(),
      state->logical_rank, plan.vector_rank());
  const auto& u_storage = tall ? output_descriptors.u_layout : descriptors.u_layout;
  const auto& vh_storage = wide ? output_descriptors.vt_layout : descriptors.vt_layout;
  const auto svd_shape = ScalapackSvdCoreShape(plan.global_shape());
  const MatrixDescriptors svd_descriptors =
      reduced ? BuildDescriptors(grid.context(), svd_shape, plan.process_grid(),
                                  plan.tile_shape(), plan.rank_order(),
                                  state->logical_rank) : descriptors;
  const WorkspaceSizes svd_workspace = QueryWorkspace(
      svd_descriptors, grid.communicator(), state->options.performance_profile);
  const OrthogonalWorkspaceSizes lq_workspace =
      reduced ? QueryOrthogonalWorkspace(descriptors, plan.tile_shape(),
                    grid.communicator(), state->options.performance_profile, route)
              : OrthogonalWorkspaceSizes{};
  const std::size_t complex_workspace_elements =
      std::max(svd_workspace.complex_elements,
               lq_workspace.complex_elements);
  const int svd_work_size =
      CheckedInt(svd_workspace.complex_elements, "PZGESVD LWORK");
  const int lq_work_size =
      CheckedInt(lq_workspace.complex_elements, "PZGELQF/PZUNGLQ LWORK");

  ProviderBuffer<ScalapackComplex128> local_matrix;
  ProviderBuffer<ScalapackComplex128> local_u;
  ProviderBuffer<ScalapackComplex128> local_vt;
  ProviderBuffer<ScalapackComplex128> local_core;
  ProviderBuffer<ScalapackComplex128> local_small_factor;
  ProviderBuffer<ScalapackComplex128> tau;
  std::vector<double> singular_values;
  ProviderBuffer<ScalapackComplex128> work;
  ProviderBuffer<double> real_work;
  int allocation_status = 0;
  try {
    {
      sam::benchmark::ScopedPerformanceRegion conversion(
          state->options.performance_profile,
          sam::benchmark::PerformanceRegion::kSvdInputConversion);
      local_matrix.Allocate("pzgesvd-input",
                            descriptors.matrix_layout.storage_elements,
                            state->options.benchmark_buffer_allocator);
      CopyToScalapackColumnMajor(local_payload, descriptors.matrix_layout,
                                 &local_matrix);
      if (consumed_input != nullptr) {
        std::vector<sam::Complex>().swap(consumed_input->values);
        consumed_input->reservation.Reclassify(
            sam::local::MemoryKind::kWorkspace);
      }
    }
    local_u.Allocate("pzgesvd-u", u_storage.storage_elements,
                     state->options.benchmark_buffer_allocator);
    local_vt.Allocate("pzgesvd-vt", vh_storage.storage_elements,
                      state->options.benchmark_buffer_allocator);
    if (reduced) {
      local_core.Allocate("pzgesvd-core",
                       svd_descriptors.matrix_layout.storage_elements,
                       state->options.benchmark_buffer_allocator);
      local_small_factor.Allocate("pzgesvd-small-factor",
                              svd_descriptors.vt_layout.storage_elements,
                              state->options.benchmark_buffer_allocator);
      tau.Allocate("pzgesvd-orthogonal-tau",
                   std::max<std::size_t>(1, lq_workspace.tau_elements),
                   state->options.benchmark_buffer_allocator);
    }
    singular_values.resize(static_cast<std::size_t>(descriptors.full_rank));
    work.Allocate("pzgesvd-complex-work", complex_workspace_elements,
                  state->options.benchmark_buffer_allocator);
    real_work.Allocate("pzgesvd-real-work", svd_workspace.real_elements,
                       state->options.benchmark_buffer_allocator);
  } catch (const std::bad_alloc &) {
    allocation_status = 1;
  } catch (const sam::local::ResourceLimit &) {
    allocation_status = 1;
  } catch (...) {
    allocation_status = 2;
  }
  int global_allocation_status = 0;
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&allocation_status, &global_allocation_status, 1,
                           MPI_INT, MPI_MAX, grid.communicator()); }),
             "MPI_Allreduce(ScaLAPACK SVD allocation status)");
  if (global_allocation_status == 1) {
    throw sam::local::ResourceLimit(
        "ScaLAPACK SVD rank-local buffer allocation failed");
  }
  if (global_allocation_status != 0) {
    throw sam::local::InternalFault(
        "ScaLAPACK SVD rank-local buffer preparation failed");
  }

  if (state->options.benchmark_buffer_allocator.has_value()) {
    int placement_status = 0;
    try {
      state->options.benchmark_buffer_allocator->validate_placement(
          state->options.benchmark_buffer_allocator->context);
    } catch (...) {
      placement_status = 1;
    }
    if (GlobalStatus(grid.communicator(), placement_status,
                     "MPI_Allreduce(PZGESVD placement validation)") != 0) {
      throw sam::local::ResourceLimit(
          "PZGESVD controlled-buffer placement validation failed");
    }
  }

  int info = 0;
  if (reduced) {
    const auto factor = tall ? pzgeqrf_ : pzgelqf_;
    const auto generate = tall ? pzungqr_ : pzunglq_;
    const auto region = tall
        ? sam::benchmark::PerformanceRegion::kPzgeqrfFactorization
        : sam::benchmark::PerformanceRegion::kPzgelqfFactorization;
    {
      sam::benchmark::ScopedFactorStage stage(
          sam::benchmark::FactorStage::kQrLq, true,
          {true, plan.global_shape(), plan.process_grid(), plan.tile_shape(),
           state->logical_size, tall ? "PZGEQRF" : "PZGELQF"});
      {
        sam::benchmark::ScopedPerformanceRegion factorization(
            state->options.performance_profile, region);
        factor(&descriptors.rows, &descriptors.columns, local_matrix.data(),
               &kOne, &kOne, descriptors.matrix.data(), tau.data(),
               work.data(), &lq_work_size, &info);
      }
      RequireInfoAgreement(grid.communicator(), info, tall ? "PZGEQRF" : "PZGELQF");
    }
    ExtractTriangular(local_matrix, descriptors, svd_descriptors,
                      plan.process_grid(), plan.tile_shape(), tall, &local_core);
    {
      sam::benchmark::ScopedFactorStage stage(
          sam::benchmark::FactorStage::kOrthogonalGenerateQ, true,
          {true, plan.global_shape(), plan.process_grid(), plan.tile_shape(),
           state->logical_size, tall ? "PZUNGQR" : "PZUNGLQ"});
      {
        sam::benchmark::ScopedPerformanceRegion generation(
            state->options.performance_profile, region);
        generate(&descriptors.rows, &descriptors.columns, &descriptors.full_rank,
                 local_matrix.data(), &kOne, &kOne, descriptors.matrix.data(),
                 tau.data(), work.data(), &lq_work_size, &info);
      }
      RequireInfoAgreement(grid.communicator(), info, tall ? "PZUNGQR" : "PZUNGLQ");
    }
  }

  auto &svd_input = reduced ? local_core : local_matrix;
  auto &svd_u = tall ? local_small_factor : local_u;
  auto &svd_vt = wide ? local_small_factor : local_vt;
  const bool small_core = NeedsSmallScalapackSvd(svd_descriptors.rows,svd_descriptors.columns,
                                                CheckedInt(state->logical_size,"small SVD ranks"));
  info = 0;
  const auto svd_profile_begin =
      state->options.performance_profile == nullptr
          ? 0
          : state->options.performance_profile->Now();
  std::optional<sam::benchmark::ScopedFactorStage> svd_stage;
  {
    if (small_core) {
      SmallScalapackSvd small(grid.communicator(),svd_descriptors.rows,svd_descriptors.columns,state->options.performance_profile);
      small.Execute<ProviderBuffer>(grid.context(),svd_input.data(),svd_descriptors.matrix.data(),
          singular_values.data(),svd_u.data(),svd_descriptors.u.data(),svd_vt.data(),
          svd_descriptors.vt.data(),state->options.benchmark_buffer_allocator);
    } else {
    svd_stage.emplace(sam::benchmark::FactorStage::kNativeSvd, true,
        sam::benchmark::FactorStageExecution{
            true, svd_shape, plan.process_grid(), plan.tile_shape(),
            state->logical_size, "PZGESVD"});
    sam::benchmark::ScopedPerformanceRegion factorization_profile(
        state->options.performance_profile,
        sam::benchmark::PerformanceRegion::kPzgesvdFactorization);
    pzgesvd_("V", "V", &svd_descriptors.rows, &svd_descriptors.columns,
             svd_input.data(), &kOne, &kOne,
             svd_descriptors.matrix.data(),
             singular_values.data(), svd_u.data(), &kOne, &kOne,
             svd_descriptors.u.data(), svd_vt.data(), &kOne, &kOne,
             svd_descriptors.vt.data(), work.data(), &svd_work_size,
              real_work.data(), &info);
    }
  }
  if (state->options.performance_profile != nullptr && !small_core) {
    state->options.performance_profile->RecordKernel(
        {sam::benchmark::KernelKind::kPzgesvd,
         svd_shape[0],
         svd_shape[1],
         plan.process_grid(),
         plan.tile_shape(),
         svd_profile_begin,
         state->options.performance_profile->Now()});
  }
  RequireInfoAgreement(grid.communicator(), info,
                       reduced ? "PZGESVD after QR/LQ" : "PZGESVD");
  // Direct SVD owns the output checks below; a reduced route now enters its
  // separate back-transform phase, whose checks cover the combined factors.
  if (reduced) svd_stage.reset();

  std::optional<sam::benchmark::ScopedFactorStage> back_transform_stage;
  if (reduced) {
    const ScalapackComplex128 alpha{1.0, 0.0}, beta{0.0, 0.0};
    const char no_transpose = 'N';
    const int inner = descriptors.full_rank;
    auto &left = tall ? local_matrix : local_small_factor;
    auto &right = tall ? local_small_factor : local_matrix;
    auto &output = tall ? local_u : local_vt;
    const auto &left_desc = tall ? descriptors.matrix : svd_descriptors.vt;
    const auto &right_desc = tall ? svd_descriptors.u : descriptors.matrix;
    const auto &output_desc = tall ? output_descriptors.u : output_descriptors.vt;
    const int vectors = CheckedInt(plan.vector_rank(), "ScaLAPACK leading vector rank");
    const int output_rows = tall ? descriptors.rows : vectors;
    const int output_columns = tall ? vectors : descriptors.columns;
    back_transform_stage.emplace(sam::benchmark::FactorStage::kBackTransform, true,
        sam::benchmark::FactorStageExecution{
            true, {static_cast<std::size_t>(output_rows),
                   static_cast<std::size_t>(output_columns)},
            plan.process_grid(), plan.tile_shape(), state->logical_size, "PZGEMM"});
    sam::benchmark::ScopedPerformanceRegion reconstruct(
        state->options.performance_profile, sam::benchmark::PerformanceRegion::kPzgemm);
    pzgemm_(&no_transpose, &no_transpose, &output_rows, &output_columns, &inner,
            &alpha, left.data(), &kOne, &kOne, left_desc.data(),
            right.data(), &kOne, &kOne, right_desc.data(), &beta,
            output.data(), &kOne, &kOne, output_desc.data());
  }

#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
  if (g_corrupt_singular_spectrum_once) {
    if (state->logical_rank == 0 && !singular_values.empty()) {
      singular_values.front() += 1.0;
    }
    g_corrupt_singular_spectrum_once = false;
  }
  if (g_corrupt_post_call_output_once) {
    if (state->logical_rank == plan.rank_order().front() && !local_u.empty()) {
      local_u[0].real = std::numeric_limits<double>::quiet_NaN();
    }
    g_corrupt_post_call_output_once = false;
  }
#endif
  const bool local_finite = FiniteProviderBuffer(local_u) &&
                            FiniteProviderBuffer(local_vt) &&
                            (!reduced || plan.vector_rank() == plan.full_rank() ||
                             (FiniteProviderBuffer(local_matrix) &&
                              FiniteProviderBuffer(local_small_factor))) &&
                            ValidSingularSpectrum(singular_values);
  if (!CollectiveAll(grid.communicator(), local_finite)) {
    throw sam::local::NumericalFailure(
        "PZGESVD returned an invalid distributed factor or singular spectrum");
  }
  RequireNumericalFingerprintAgreement(
      grid.communicator(), SingularSpectrumFingerprint(singular_values),
      "PZGESVD returned inconsistent singular spectra across ranks");
  svd_stage.reset();
  back_transform_stage.reset();
  // PZGESVD has completed.  The overwritten input and both work arrays are
  // dead before row-major output conversion; retaining them here creates a
  // false four-buffer peak for wide matrices.
  local_matrix.Release();
  local_core.Release();
  local_small_factor.Release();
  tau.Release();
  work.Release();
  real_work.Release();
  std::vector<sam::Complex> row_major_u;
  std::vector<sam::Complex> row_major_vt;
  {
    sam::benchmark::ScopedPerformanceRegion conversion(
        state->options.performance_profile,
        sam::benchmark::PerformanceRegion::kSvdOutputConversion);
    allocation_status = 0;
    try {
#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
      const bool fail_u_conversion =
          g_fail_u_output_conversion_once && state->logical_rank == 0;
      g_fail_u_output_conversion_once = false;
      if (fail_u_conversion) throw std::bad_alloc();
#endif
      row_major_u = FromProviderColumnMajor(local_u, u_storage, output_descriptors.u_layout);
    } catch (const std::bad_alloc &) {
      allocation_status = 1;
    } catch (...) {
      allocation_status = 2;
    }
    local_u.Release();

    int vh_conversion_status = 0;
    try {
#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
      const bool fail_vh_conversion =
          g_fail_vh_output_conversion_once && state->logical_rank == 0;
      g_fail_vh_output_conversion_once = false;
      if (fail_vh_conversion) throw std::bad_alloc();
#endif
      row_major_vt =
          FromProviderColumnMajor(local_vt, vh_storage, output_descriptors.vt_layout);
    } catch (const std::bad_alloc &) {
      vh_conversion_status = 1;
    } catch (...) {
      vh_conversion_status = 2;
    }
    allocation_status = std::max(allocation_status, vh_conversion_status);
    local_vt.Release();

#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
    ++g_output_conversion_collective_count;
#endif
    global_allocation_status = 0;
    RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kAllreduce,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Allreduce(&allocation_status, &global_allocation_status, 1,
                             MPI_INT, MPI_MAX, grid.communicator()); }),
               "MPI_Allreduce(PZGESVD output conversion status)");
    if (global_allocation_status == 1) {
      throw sam::local::ResourceLimit(
          "PZGESVD output conversion allocation failed");
    }
    if (global_allocation_status != 0) {
      throw sam::local::InternalFault("PZGESVD output conversion failed");
    }
  }
  return sam::distributed::BuildDistributedSvdResult(
      plan, state->logical_rank, std::move(row_major_u),
      std::move(singular_values), std::move(row_major_vt));
}

sam::distributed::DistributedSvdResult FactorizeBorrowed(
    const std::shared_ptr<ScalapackProviderState> &state,
    const sam::distributed::DistributedMatrixShardView &matrix,
    const sam::distributed::DistributedSvdExecutionPlan &plan) {
  return FactorizeImpl(state, matrix.local_payload(), matrix.logical_rank(),
                       plan, nullptr);
}

sam::distributed::DistributedSvdResult FactorizeConsuming(
    const std::shared_ptr<ScalapackProviderState> &state,
    sam::distributed::LeasedBuffer<sam::Complex> matrix,
    std::size_t logical_rank,
    const sam::distributed::DistributedSvdExecutionPlan &plan) {
  auto released = std::move(matrix).ReleaseStorage();
  return FactorizeImpl(state, released.values, logical_rank, plan, &released);
}

}  // namespace

#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
sam::distributed::DistributedSvdResourceEstimate
detail::ScalapackProviderTestPeer::PhaseMemoryEstimate(
    const ScalapackSvdPhaseMemoryInput &input) {
  return BuildPhaseMemoryEstimate(
      {input.resident_input_bytes, input.provider_matrix_bytes,
       input.provider_u_bytes, input.provider_vh_bytes, input.spectrum_bytes,
       input.complex_workspace_bytes, input.real_workspace_bytes,
       0,
       input.output_u_bytes, input.output_vh_bytes,
       input.safety_reserve_bytes},
      input.consume_input_after_provider_copy
          ? sam::distributed::DistributedSvdInputLifetime::
                kConsumedAfterProviderCopy
          : sam::distributed::DistributedSvdInputLifetime::kBorrowed);
}

void detail::ScalapackProviderTestPeer::FailProviderConstructionOnce()
    noexcept {
  g_fail_provider_construction_once = true;
}

void detail::ScalapackProviderTestPeer::CorruptWorkspaceQueryOnce() noexcept {
  g_corrupt_workspace_query_once = true;
}

void detail::ScalapackProviderTestPeer::CorruptSingularSpectrumOnce() noexcept {
  g_corrupt_singular_spectrum_once = true;
}

void detail::ScalapackProviderTestPeer::CorruptPostCallOutputOnce() noexcept {
  g_corrupt_post_call_output_once = true;
}

void detail::ScalapackProviderTestPeer::
    ResetOutputConversionCollectiveCount() noexcept {
  g_output_conversion_collective_count = 0;
}

std::size_t detail::ScalapackProviderTestPeer::
    OutputConversionCollectiveCount() noexcept {
  return g_output_conversion_collective_count;
}

void detail::ScalapackProviderTestPeer::FailUOutputConversionOnce() noexcept {
  g_fail_u_output_conversion_once = true;
}

void detail::ScalapackProviderTestPeer::FailVhOutputConversionOnce() noexcept {
  g_fail_vh_output_conversion_once = true;
}
#endif

MpiProviderAssemblyHandle<sam::distributed::DistributedSvdBackend>
BuildNetlibScalapackDistributedSvdBackendForAssembly(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedSvdOptions options) {
  MPI_Comm source = detail::ScalapackProcessGroupAccess::Borrow(transport);
  if (source == MPI_COMM_NULL) {
    throw sam::local::LocalInputError(
        "ScaLAPACK provider requires a process-group communicator");
  }
  const bool local_valid =
      !options.provider_version.empty() && !options.build_manifest.empty() &&
      !options.validation_manifest.empty() &&
      options.safety_reserve_bytes_per_rank != 0 &&
      transport.logical_size() != 0 &&
      transport.logical_rank() < transport.logical_size() &&
      (!options.benchmark_buffer_allocator.has_value() ||
       (!options.benchmark_buffer_allocator->identity.empty() &&
        options.benchmark_buffer_allocator->context != nullptr &&
        options.benchmark_buffer_allocator->allocate != nullptr &&
        options.benchmark_buffer_allocator->release != nullptr &&
        options.benchmark_buffer_allocator->validate_placement != nullptr));
  if (!CollectiveAll(source, local_valid)) {
    throw sam::local::LocalInputError(
        "ScaLAPACK provider options are invalid on at least one rank");
  }
  RequireFingerprintAgreement(
      source, OptionsFingerprint(options),
      "ScaLAPACK provider options differ across process-group ranks");

  std::shared_ptr<ScalapackProviderState> state;
  std::optional<sam::distributed::DistributedSvdBackend> candidate;
  int construction_status = 0;
  try {
#if defined(SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS) && \
    SAM_STAGE2B4B_SCALAPACK_TEST_HOOKS == 1
    if (g_fail_provider_construction_once && transport.logical_rank() == 0) {
      g_fail_provider_construction_once = false;
      throw std::bad_alloc();
    }
#endif
    state = std::make_shared<ScalapackProviderState>();
    state->logical_rank = transport.logical_rank();
    state->logical_size = transport.logical_size();
    state->options = options;
    sam::distributed::DistributedSvdCapabilities capabilities{
        sam::distributed::DistributedSvdProviderKind::kScalapack,
        "netlib-scalapack-pzgesvd",
        state->options.provider_version,
        state->options.build_manifest,
        state->options.validation_manifest,
        sam::distributed::DistributedSvdReadiness::kPlatformVerified,
        sam::distributed::DistributedSvdIntegerAbi::kLp64,
        sizeof(sam::Complex),
        alignof(sam::Complex),
        true,
        true,
        true};
    sam::distributed::DistributedSvdProviderFunctions functions{
        [state](const auto &request) { return Estimate(state, request); },
        [state](const auto &matrix, const auto &plan) {
          return FactorizeBorrowed(state, matrix, plan);
        },
        [state](auto matrix, const auto logical_rank, const auto &plan) {
          return FactorizeConsuming(
              state, std::move(matrix), logical_rank, plan);
        }, true};
    candidate.emplace(sam::distributed::BuildDistributedSvdBackend(
        std::move(capabilities), std::move(functions)));
  } catch (const std::bad_alloc &) {
    construction_status = 1;
  } catch (...) {
    construction_status = 2;
  }
  ThrowConstructionStatus(
      GlobalStatus(source, construction_status,
                   "MPI_Allreduce(ScaLAPACK provider construction)"),
      "ScaLAPACK provider construction allocation failed",
      "ScaLAPACK provider construction failed");
  RequireMpi(sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommDup,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_dup(source, &state->communicator); }),
             "MPI_Comm_dup(ScaLAPACK provider)");
  const int errhandler_status =
      sam::benchmark::InvokeActiveSamMpiCall(
        sam::benchmark::NativeMpiOperation::kCommSetErrhandler,
        sam::benchmark::ProfileSourceSite::kScalapackSvdProvider,
        [&]() noexcept { return MPI_Comm_set_errhandler(state->communicator, MPI_ERRORS_RETURN); }) ==
              MPI_SUCCESS
          ? 0
          : 2;
  ThrowConstructionStatus(
      GlobalStatus(state->communicator, errhandler_status,
                   "MPI_Allreduce(ScaLAPACK communicator setup)"),
      "ScaLAPACK communicator allocation failed",
      "ScaLAPACK communicator setup failed");
  return {std::move(*candidate), state};
}

sam::distributed::DistributedSvdBackend
BuildNetlibScalapackDistributedSvdBackend(
    const MpiCollectiveTransport &transport,
    ScalapackDistributedSvdOptions options) {
  auto assembly = BuildNetlibScalapackDistributedSvdBackendForAssembly(
      transport, std::move(options));
  return assembly.TakeBackend();
}

}  // namespace sam::platform
