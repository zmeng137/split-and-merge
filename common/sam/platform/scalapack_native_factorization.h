#ifndef SAM_PLATFORM_SCALAPACK_NATIVE_FACTORIZATION_H_
#define SAM_PLATFORM_SCALAPACK_NATIVE_FACTORIZATION_H_
#include "platform/scalapack_core_route_workspace.h"
#include "platform/scalapack_native_gemm.h"
#include "platform/scalapack_svd_route.h"
#include "local/local_errors.h"
#include <algorithm>
#include <limits>
#include <functional>
#include <cstdint>
namespace sam::platform {
struct NativeSvdResult {
  // Declared before the vector so the spectrum charge outlives its storage.
  std::shared_ptr<const sam::local::MemoryReservation> spectrum_lease;
  std::vector<double> singular_values;
  NativeGemmMatrixView u, vh;
};
struct NativeCoreSvdLayout {
  // Zero preserves the current group. Otherwise select the first parent
  // communicator ranks; grid slots are row-major in that selected order.
  std::size_t ranks=0;
  std::array<std::size_t,2> grid{1,1};
  std::size_t tile=64;
  // Optional production thread/runtime authority, acquired immediately before
  // the core solve and released before parent backtransform. All acquisition
  // failures are parent-coordinated; only selected members call it.
  std::function<std::shared_ptr<void>()> activate={};
  // Optional strictly increasing parent-communicator ranks in child grid order.
  // Empty retains the historical prefix. No world ranks are passed here.
  std::vector<std::size_t> parent_ranks={};
};
struct NativeSvdStatistics {
  std::uint64_t core_sent_values=0,core_received_values=0;
  std::uint64_t core_wire_bytes=0,core_received_wire_bytes=0;
  std::uint64_t core_route_calls=0,core_route_frames=0,core_route_nanoseconds=0;
  // Includes factorization setup, queried workspaces and retained compaction.
  std::uint64_t core_svd_nanoseconds=0,qr_lq_nanoseconds=0,backtransform_nanoseconds=0;
  std::uint64_t actual_core_m=0,actual_core_n=0,actual_core_ranks=0;
  std::uint64_t actual_core_grid_rows=0,actual_core_grid_columns=0,actual_core_tile=0;
  bool used_wide_adjoint_qr=false;
  std::uint64_t actual_factor_m=0,actual_factor_n=0;
  // Included in qr_lq/backtransform respectively; not extra additive time.
  std::uint64_t input_adjoint_nanoseconds=0,output_adjoint_nanoseconds=0;
  NativeGemmStatistics gemm_details;
  bool counter_overflow=false;
};
// Immutable same-grid A^H. The destination and a bounded provider stripe are
// admitted against the live ledger before any payload operation. The stripe
// is one tile by the shorter dimension, reduced to collectively available
// headroom; it never reserves the caller's whole workspace cap by default.
NativeGemmMatrixView AdjointScalapackNativeMatrix(
    const ScalapackNativeGemm&,const NativeGemmMatrixView&,std::size_t workspace_limit_bytes,
    std::size_t* admitted_workspace_bytes=nullptr);
// Collective compact copy of an origin-zero leading rectangle. Reuses an
// already compact allocation; otherwise releases this view's old ownership
// after copying, while any independent caller aliases remain valid/charged.
void CompactScalapackNativePrefix(
    const ScalapackNativeGemm&,NativeGemmMatrixView&,
    std::array<std::size_t,2> retained_shape);
// Collective on the session, same ordering as Multiply. The caller guarantees
// private owned input storage; values are destroyed but its lease is retained.
// Origin must be zero. Complete economy buffers are released after copying
// compact retained factors; the spectrum remains complete. maximum_vectors must be
// positive, matching the native GEMM nonempty-factor contract. No residual is computed.
NativeSvdResult FactorizeScalapackNativeSvdConsuming(
    const ScalapackNativeGemm& session,const NativeGemmMatrixView& input,
    std::size_t maximum_vectors,
    std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max(),
    NativeSvdStatistics* statistics=nullptr);
// Native storage and the existing exact ZGESDD(S) solver for an independently
// owned sector. The allocation is local to this rank and charged to its ledger.
NativeGemmMatrixView AllocateNativeSvdMatrix(const ScalapackNativeGemm& session,
    std::array<std::size_t,2> shape, std::size_t tile);
NativeSvdResult FactorizeNativeSingletonLapack(const ScalapackNativeGemm& singleton,
    const NativeGemmMatrixView& input, std::size_t maximum_vectors,
    std::size_t workspace_limit_bytes);
// SelectScalapackSvdRoute chooses direct, wide LQ, or tall QR reduction.
// A retains native Householder reflectors and TAU across the core solve.
// PZUNMQR(L,N) / PZUNMLQ(R,N) applies Q to zero-embedded retained directions;
// explicit economy Q is never generated here. The spectrum remains complete;
// all returned factors are materialized and compact before return.
// Every parent rank invokes this API. A nonzero core_layout selects its mapped
// parent ranks (or the legacy prefix) for PZGESVD only; QR/LQ reflectors and final factors stay on the parent.
// Different grids/tiles use bounded parent-collective transfers. Routing uses
// at most 5*parent_ranks*sizeof(int) + 32*frame*(parent_ranks+1) workspace bytes,
// with frame <= kNativeCoreSvdRouteFrameElements and the frozen workspace cap;
// subgroup rank-map metadata, persistent TAU and safety are charged separately.
// TAU has (local input columns for QR / rows for LQ) + tile complex entries.
// QR/LQ WORK is released before core solve; queried apply-Q WORK plus TAU is
// checked against workspace_limit_bytes and every allocation against the ledger.
// The optional >=8:1 wide adjoint route retains caller A, allocates B=A^H on
// a transposed process grid and rank map, preserving the owner of each value.
// Local blocked conjugate-transposes materialize B and restore compact output
// factors on the original session. Core SVD keeps its independently specified
// parent-rank subset/grid/tile; parent communicator ranks never change. The
// mirrored session metadata and every matrix/workspace remain ledger-charged.
// Same-grid adjoints retain bounded LP64 PZTRANU panels and workspace guards.
NativeSvdResult FactorizeScalapackNativeBalancedSvdConsuming(
    const ScalapackNativeGemm& session,const NativeGemmMatrixView& input,
    std::size_t maximum_vectors,
    std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max(),
    const NativeCoreSvdLayout* core_layout=nullptr,
    NativeSvdStatistics* statistics=nullptr,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq);

enum class NativeOrthogonalization { kQr, kQl, kLq, kRq };
enum class NativeCenterLqRoute { kNativeLq, kAdjointQr };
struct NativeOrthogonalFactors { NativeGemmMatrixView q, triangular; };
// QR accepts arbitrary positive m,n and returns Q m x min(m,n), T min(m,n) x n.
// QL requires rows >= columns and returns A=Q*T; RQ requires rows <= columns.
// LQ accepts arbitrary positive m,n and returns A=T*Q, with T of shape
// m x min(m,n), Q of shape min(m,n) x n (exact structural compression only).
// QR/LQ T factors are upper/lower trapezoidal; QL/RQ T is min(m,n) square.
// Reflectors occupy the consumed input until Q generation; returned thin Q
// shares that input allocation and lease, with orthonormal columns (QR/QL)
// or rows (LQ/RQ). QL/RQ trailing triangular blocks are compacted separately.
// Opt-in center adjoint QR only applies to LQ with n/m >= 8. It retains
// caller A, materializes A^H/Qr on an owner-preserving mirrored grid, then
// returns independent R^H and Qr^H on the original grid. Two extra full
// matrix allocations, mirrored metadata and workspaces must be admitted.
NativeOrthogonalFactors FactorizeScalapackNativeOrthogonalConsuming(
    const ScalapackNativeGemm& session,const NativeGemmMatrixView& input,
    NativeOrthogonalization operation,
    std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max(),
    NativeCenterLqRoute center_lq_route=NativeCenterLqRoute::kNativeLq);
// Same consuming QR/Q contract, without allocating or redistributing the
// unused triangular factor. Mode agreement precedes conditional collectives.
NativeGemmMatrixView GenerateScalapackNativeQrConsuming(
    const ScalapackNativeGemm& session,const NativeGemmMatrixView& input,
    std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max());
// Query-only workspace for bounded randomized retry. The orthogonal query is
// collective on the session. Counts exclude the provider safety reserve.
std::size_t QueryNativeQrLqWorkspace(const ScalapackNativeGemm& session,
    std::array<std::size_t,2> shape,std::size_t tile,NativeOrthogonalization operation);
std::size_t QueryNativeSingletonSquareSvdWorkspace(std::size_t width);
// Same parent grid/tile as the actual projected square. Includes the queried
// complex and real provider work and the real query buffer held during SVD.
std::size_t QueryNativeDistributedSquareSvdWorkspace(const ScalapackNativeGemm&,
    std::size_t width,std::size_t tile);
}  // namespace sam::platform
#endif



