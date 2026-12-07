#ifndef SAM_PLATFORM_SCALAPACK_NATIVE_GEMM_H_
#define SAM_PLATFORM_SCALAPACK_NATIVE_GEMM_H_

#include "profiling/native_operation_statistics.h"
#include "linalg/memory_budget.h"
#include "parallel/mpi_provider_assembly_handle.h"
#include "parallel/scalapack_block_cyclic_layout.h"
#include <mpi.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <functional>

namespace sam::platform {
enum class NativeGemmOperation { kNoTranspose, kTranspose, kConjugateTranspose };

// Native column-major bytes, borrowed without packing or copying. The caller
// must retain the allocation AND its actual ledger reservation through lifetime
// and lease, and must not concurrently resize/mutate either input. Origins are
// zero based. data points to the complete local matrix, not the submatrix.
struct NativeGemmMatrixView final {
  ScalapackComplex128* data = nullptr;
  std::size_t storage_elements = 0;
  std::size_t leading_dimension = 0;
  std::array<std::size_t, 2> global_shape{};
  std::array<std::size_t, 2> origin{};
  std::array<std::size_t, 2> shape{};
  std::size_t tile = 0;
  std::shared_ptr<const void> lifetime;
  std::shared_ptr<const sam::local::MemoryReservation> lease;
  const void* grid_identity = nullptr;
  // Release the allocation token before its separately retained reservation.
  ~NativeGemmMatrixView() { lifetime.reset(); }
};

// A regular sequence borrows the same three allocations. Each origin advances
// by its step; zero final_shapes entries retain the first panel shape. The last
// panel may shrink. Without streaming callbacks, output panels are disjoint and
// no mutable callback runs inside the sequence. Streaming reuses fixed views
// for each frame. On any later frame/chunk failure all caller C is unusable.
struct NativeGemmPanelSequence {
  std::size_t count=1;
  std::array<std::array<std::size_t,2>,3> origin_steps{};
  std::array<std::array<std::size_t,2>,3> final_shapes{};
  // Optional Cartesian spectator program, outermost axis first. When present,
  // count is its extent product and these steps replace regular origin_steps.
  // All panels are full-sized; each axis advances exactly one output dimension
  // by a nonoverlapping stride. This avoids storing one descriptor per block.
  std::size_t axis_count=0;
  std::array<std::size_t,64> axis_extents{};
  std::array<std::array<std::array<std::size_t,2>,3>,64> axis_origin_steps{};
};
struct NativeGemmPanelCallbacks {
  // Stream frames through the same three allocations and fixed output view.
  // Generic callbacks permit validated regular input subviews and a tail;
  // trusted tensor callbacks below still require all input frames to be fixed.
  // Callbacks
  // run on the calling thread under collective exception propagation. They
  // may fill inputs/read outputs but must preserve all views and lifetimes.
  // Generic callbacks forbid MPI and every frame is checked finite before
  // after_frame runs. The private tensor contract below fuses these checks.
  // Any callback failure makes all caller output unusable.
  std::function<void(std::size_t)> before_frame,after_frame;
 private:
  // Tensor-only contract: validated gate, complete checked input packing,
  // beta=0, and complete output validation fused into unpack (including padding).
  // Ordinary callback callers cannot opt out of the default finite scans.
  // Trusted tensor callbacks may exchange bounded panels on the caller thread,
  // with their own collective exception phase before every communication.
  bool tensor_finite_coverage_=false;
  friend struct NativeTensorGemmValidation;
  friend class ScalapackNativeGemm;
};


// A numerical adapter, not a scientific certificate or platform qualification.
// All members call construction, Multiply and destruction in the same order;
// destroy before MPI_Finalize. One session owns one actual BLACS grid. All
// views belong to this grid and source coordinates (0,0). Each matrix has its
// own positive square tile size. Arbitrary in-bounds submatrix origins are
// supported; PBLAS performs necessary internal distribution/alignment.
// C is caller-private until successful return. On numerical failure C may be
// modified and is unusable; preflight rejection leaves it unchanged. A/B may
// share storage; C must not overlap either complete borrowed storage range.
class ScalapackNativeGemm final {
 public:
  ScalapackNativeGemm(ScalapackNativeGemm&&) noexcept = default;
  ScalapackNativeGemm& operator=(ScalapackNativeGemm&&) noexcept = default;
  ScalapackNativeGemm(const ScalapackNativeGemm&) = delete;
  ScalapackNativeGemm& operator=(const ScalapackNativeGemm&) = delete;
  ~ScalapackNativeGemm() = default;
  const void* grid_identity() const noexcept { return state_.get(); }
  const std::array<std::size_t, 2>& grid() const;
  const std::vector<std::size_t>& rank_order() const;
  std::size_t logical_rank() const;
  std::size_t logical_size() const;
  std::size_t safety_reserve_bytes() const;
  // Exact ledger charge for a newly constructed provider session, excluding
  // multiply safety workspace and opaque MPI/BLACS allocations.
  static std::size_t MetadataResidentBytes(std::size_t ranks);
  const std::shared_ptr<sam::local::MemoryLedger>& ledger() const;
  // Borrowed bridge for native factorization on this exact session. Do not
  // free, reorder or mutate these handles; the session must outlive each call.
  int borrowed_context() const;
  MPI_Comm borrowed_communicator() const;
  // Lazily collective on first use, in the same order on every session rank.
  // Later calls only borrow the existing pair, with no collective or setup.
  // [0] is the process row (rank=column), [1] the process column (rank=row),
  // respecting rank_order. Never free these; destroy the session before MPI
  // finalization. As with the session, calls are not concurrently thread safe.
  // A failed initialization makes this pair unavailable for further use.
  std::array<MPI_Comm,2> BorrowRowColumnCommunicators() const;
  // Collective on the session communicator; rejects MPI_SIMILAR (rank reorder).
  void ValidateCommunicator(MPI_Comm communicator) const;
  ScalapackLocalMatrixLayout LocalLayout(
      std::array<std::size_t, 2> global_shape, std::size_t tile) const;
  void Multiply(NativeGemmOperation left_operation,
                NativeGemmOperation right_operation,
                ScalapackComplex128 alpha, const NativeGemmMatrixView& left,
                const NativeGemmMatrixView& right, ScalapackComplex128 beta,
                const NativeGemmMatrixView& output) const;
  // C=A*B for center moves with very wide/tall tensors. Bound each library
  // operand to 256 MiB globally: LP64 PBLAS can overflow an internal signed
  // byte count even when all descriptor dimensions fit in an int. Views keep
  // their original storage and descriptors; no tensor is copied or truncated.
  void MultiplyBoundedNoTranspose(const NativeGemmMatrixView& left,
                const NativeGemmMatrixView& right,
                const NativeGemmMatrixView& output) const;
  void MultiplyRegularPanels(NativeGemmOperation left_operation,
                NativeGemmOperation right_operation,
                ScalapackComplex128 alpha,const NativeGemmMatrixView& left,
                const NativeGemmMatrixView& right,ScalapackComplex128 beta,
                const NativeGemmMatrixView& output,
                const NativeGemmPanelSequence& sequence,
                NativeGemmStatistics* statistics=nullptr,
                const NativeGemmPanelCallbacks* callbacks=nullptr) const;
 private:
  // Measurement's private packing adapter certifies complete finite input
  // coverage; output is still checked after every library call. No mutable
  // streaming callbacks are allowed through this entry point.
  void MultiplyRegularPanelsImpl(NativeGemmOperation,NativeGemmOperation,
      ScalapackComplex128,const NativeGemmMatrixView&,const NativeGemmMatrixView&,
      ScalapackComplex128,const NativeGemmMatrixView&,const NativeGemmPanelSequence&,
      NativeGemmStatistics*,const NativeGemmPanelCallbacks*,bool) const;
  friend struct NativeMeasurementGemmValidation;
  struct State;
  std::shared_ptr<State> state_;
  explicit ScalapackNativeGemm(std::shared_ptr<State> state) noexcept;
  friend MpiProviderAssemblyHandle<ScalapackNativeGemm>
  BuildScalapackNativeGemmForAssembly(MPI_Comm,
      std::array<std::size_t, 2>, const std::vector<std::size_t>&,
      const std::shared_ptr<sam::local::MemoryLedger>&, std::size_t);
};

// rank_order[grid row-major slot] names a rank in communicator, never a world
// or source-owner rank. The entire actual communicator participates. The
// assembly handle retains runtime while caller performs fallible assembly and
// its subsequent rank-wide agreement. safety_reserve is ledger-charged during
// every Multiply; MPI/BLACS internal allocations are outside this accounting.
MpiProviderAssemblyHandle<ScalapackNativeGemm>
BuildScalapackNativeGemmForAssembly(MPI_Comm communicator,
    std::array<std::size_t, 2> grid,
    const std::vector<std::size_t>& rank_order,
    const std::shared_ptr<sam::local::MemoryLedger>& ledger,
    std::size_t safety_reserve_bytes);
}  // namespace sam::platform
#endif
