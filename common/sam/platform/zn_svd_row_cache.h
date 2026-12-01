#ifndef SAM_PLATFORM_ZN_SVD_ROW_CACHE_H_
#define SAM_PLATFORM_ZN_SVD_ROW_CACHE_H_
#include "platform/scalapack_native_gemm.h"
#include <memory>
namespace sam::platform {
struct ZnSvdRowCacheStatistics {
  bool attempted=false,active=false,memory_fallback=false;
  std::uint64_t calls=0,workspace_bytes=0,a_cached_elements=0,maximum_b_elements=0;
  // Rank-local; setup is inclusive. Remaining timers are nonoverlapping
  // components, so never add setup to their sum. MPI wall includes waiting.
  double setup_seconds=0,a_collective_seconds=0,b_collective_seconds=0;
  double packing_seconds=0,blas_seconds=0,finite_seconds=0,agreement_seconds=0;
  std::uint64_t adjoint_calls=0,adjoint_count_fallbacks=0;
  // Logical rank-local MPI send/receive buffer bytes.
  std::uint64_t adjoint_reduce_send_bytes=0,adjoint_reduce_recv_bytes=0;
  double adjoint_reduce_seconds=0,adjoint_packing_seconds=0,adjoint_blas_seconds=0;
};
// Collective, immutable origin-zero A on this exact session. enabled must
// already agree across members. A and session outlive this object; retain A's
// allocation lifetime but never mutate A. No callbacks or asynchronous MPI.
// The bounded workspace cache lasts for ONE RandomizedSvd call. Inability to
// admit/count the full cache on any rank leaves every rank inactive, without
// a payload collective; the caller then uses native PZGEMM.
class ZnSvdRowPanelCache {
 public:
  ZnSvdRowPanelCache(const ScalapackNativeGemm&,const NativeGemmMatrixView& immutable_a,
      std::size_t maximum_b_columns,std::size_t workspace_limit,bool enabled,
      ZnSvdRowCacheStatistics* statistics=nullptr,std::size_t mandatory_resident_bytes=0,
      std::size_t mandatory_workspace_bytes=0);
  ~ZnSvdRowPanelCache();
  ZnSvdRowPanelCache(const ZnSvdRowPanelCache&)=delete;
  ZnSvdRowPanelCache& operator=(const ZnSvdRowPanelCache&)=delete;
  bool active()const noexcept;
  // C=A*B, alpha=1 beta=0. Full origin-zero B/C, same grid/tile, no alias;
  // B columns <= admitted maximum. False iff inactive, before any MPI.
  bool Multiply(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c);
  // C=A^H*B, alpha=1 beta=0, with the same full-view contract. False when
  // inactive or when the agreed width exceeds the MPI reduction count limit.
  bool MultiplyAdjoint(const NativeGemmMatrixView& b,const NativeGemmMatrixView& c);
 private:
  struct Impl;
  std::unique_ptr<Impl> state_;
};
} // namespace sam::platform
#endif
