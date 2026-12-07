#ifndef SAM_PLATFORM_SCALAPACK_ZN_TENSOR_H_
#define SAM_PLATFORM_SCALAPACK_ZN_TENSOR_H_
#include "parallel/scalapack_native_tensor.h"
#include "parallel/scalapack_native_factorization.h"
#include "symmetry/distributed/scalapack_zn_factorization.h"
#include "symmetry/zn_tensor_layout.h"
#include <functional>
#include <limits>
#include <memory>

namespace sam::platform {
// Owned native block containers. Each payload retains the actual provider
// allocation and ledger lease; logical Zn offsets are never local addresses.
// Metadata leases precede the objects they cover, and therefore outlive them.
// Blocks have extents {left,physical,right}, rows {1,0}, columns {2}:
// matrix(row=left+dL*physical,column=right). Public fields permit zero-copy
// interoperation; every numerical entry point revalidates them collectively.
struct NativeZnTensor {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::shared_ptr<const symmetry::ZnTensorLayout> layout;
  std::vector<NativeDistributedTensor> blocks;
};
// Exactly order() entries, indexed by the decomposition-cut charge. A sector
// with either dimension zero is a default NativeDistributedTensor, not a
// positive-sized dummy matrix. Nonempty entries have extents {rows,columns}.
struct NativeZnTwoColumn {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::shared_ptr<const symmetry::ZnTwoColumnLayout> layout;
  std::vector<NativeDistributedTensor> sectors;
};
struct NativeZnTensorOptions {
  std::size_t tile=32;
  std::size_t frame_elements=4096;
  std::size_t factor_workspace_limit_bytes=std::numeric_limits<std::size_t>::max();
  NativeCenterLqRoute center_lq_route=NativeCenterLqRoute::kNativeLq;
  NativeTensorRoutePolicy route_policy{};
};
// All APIs are collective on this SAME native session, one charge at a time.
// Bind shares native payloads, copying only small structural metadata. Input
// views must be full origin-zero allocations on this session and ledger.
NativeZnTensor BindScalapackZnTensor(const ScalapackNativeGemm&,
    const symmetry::ZnTensorLayout&,const std::vector<NativeGemmMatrixView>&);
NativeZnTwoColumn BindScalapackZnTwoColumn(const ScalapackNativeGemm&,
    const symmetry::ZnTwoColumnLayout&,const std::vector<NativeGemmMatrixView>&);
NativeZnTensor AllocateScalapackZnTensor(const ScalapackNativeGemm&,
    const symmetry::ZnTensorLayout&,std::size_t tile=32);
NativeZnTwoColumn AllocateScalapackZnTwoColumn(const ScalapackNativeGemm&,
    const symmetry::ZnTwoColumnLayout&,std::size_t tile=32);

// Plain MPS contraction: no hidden Lambda insertion or normalization. Any
// Schmidt weights must already be absorbed into exactly one input tensor.
// Inputs are read-only; the result is private and independently allocated.
// Small inputs can be gathered once and multiplied only for each member's
// block-cyclic output shard. This route admits at most 8 MiB of packed
// numeric scratch per member, plus the session's library safety reserve.
// Larger inputs and insufficient collective headroom use distributed GEMM.
NativeZnTwoColumn MergeScalapackZnTensors(const ScalapackNativeGemm&,
    const NativeZnTensor& left,const NativeZnTensor& right,
    NativeZnTensorOptions options={});
enum class NativeZnMergeRoute { kNone, kCompactLocalBlas, kDistributedPblas, kReplicatedPanels };
// Publishes the route selected collectively after a successful merge.
NativeZnTwoColumn MergeScalapackZnTensors(const ScalapackNativeGemm&,
    const NativeZnTensor& left,const NativeZnTensor& right,
    NativeZnTensorOptions options,NativeZnMergeRoute& used_route);
// Dedicated collective Zn sink, unlike NativeGemmPanelCallbacks: the sink may
// route with MPI on the initializing thread. It must coordinate its own local
// failures before entering MPI and must not retain the borrowed sector payload.
// Called in natural charge order, including empty and zero-inner sectors. Only
// one numeric source sector is resident; compact input gather is bounded and
// performed once. used_route reports PBLAS if any sector needed that fallback.
using NativeZnMergedSectorConsumer=std::function<void(
    const symmetry::ZnTwoColumnLayout&,std::size_t,const NativeDistributedTensor&)>;
void ForEachMergedScalapackZnSector(const ScalapackNativeGemm&,
    const NativeZnTensor& left,const NativeZnTensor& right,NativeZnTensorOptions,
    const NativeZnMergedSectorConsumer&,NativeZnMergeRoute& used_route);
enum class NativeZnCenterDirection { kRight, kLeft };
struct NativeZnTensorPair {
  NativeZnTensor left,right;
};
// All stage seconds and route counters are rank-local, without profiling
// collectives. session_builds/hits are per-call deltas; the context holds
// cumulative counters. ledger_peak_total_bytes is the ledger's lifetime high
// water mark, including preexisting charges, not a measured process RSS.
struct NativeZnCenterStatistics {
  std::size_t groups=0,local_group=0,local_group_ranks=0,waves=0;
  std::size_t session_builds=0,session_hits=0,ledger_peak_total_bytes=0;
  bool parallel=false,session_reused=false;
  double planning_seconds=0,session_seconds=0,output_allocation_seconds=0;
  double input_route_seconds=0,factor_seconds=0,absorb_seconds=0;
  double output_route_seconds=0,validation_seconds=0,total_seconds=0;
  NativeTensorStatistics input_route,output_route;
};
struct NativeZnCenterResult : NativeZnTensorPair {
  std::size_t factorized_sectors=0;
  NativeZnCenterStatistics statistics;
};
// Right: stack all incoming (qL,k) blocks at each qR, QR, split Q back to
// left blocks and absorb R into the right tensor. Left: LQ on right blocks,
// split Q and absorb L into the left tensor. No tolerance, rank truncation,
// normalization, or reflection policy: only exact structural min(m,n).
// Both inputs remain intact even on failure; returned left/right are an
// atomic candidate pair and must be published together by the caller.
// Budget must cover both original tensors, returned tensors, one charge's
// aggregate/factors, reshape temporaries, and provider/safety workspaces.
// Opaque MPI/ScaLAPACK allocations follow the existing provider convention.
NativeZnCenterResult CenterScalapackZnPair(const ScalapackNativeGemm&,
    const NativeZnTensor& left,const NativeZnTensor& right,
    NativeZnCenterDirection,NativeZnTensorOptions options={});
// Direct, bounded parent-block -> subgroup QR/LQ + GEMM -> final-block route.
// Automatic shape-based grouping; one active charge per group per wave.
// Context must be separate from the caller's SVD context and destroyed before
// its parent session. It retains only reusable sector_parallel::Groups state.
NativeZnCenterResult CenterScalapackZnPairGrouped(const ScalapackNativeGemm&,
    const NativeZnTensor& left,const NativeZnTensor& right,
    NativeZnCenterDirection,NativeZnTensorOptions options={},
    detail::NativeZnSectorExecutionContext* context=nullptr);
enum class NativeZnLambdaSide { kLeft, kRight };
// Scatter actual compact U/Vh blocks back into one-column native tensors.
// The stored lambda (possibly normalized by the SVD adapter) is absorbed once
// on the requested side. The caller retains any external log normalization.
// No reconstruction of discarded directions and no change to factor inputs.
NativeZnTensorPair SplitScalapackZnSvd(const ScalapackNativeGemm&,
    const symmetry::ZnTwoColumnLayout&,const NativeZnSvdResult&,
    NativeZnLambdaSide,NativeZnTensorOptions options={});
namespace detail {
// Internal source-placement route, shared by the combined consumer and its
// MPI transfer control. Sources must be disjoint members holding each factor
// exactly once; their lifetime must cover this collective parent route.
NativeZnTensorPair SplitScalapackZnSvdFromSources(const ScalapackNativeGemm&,
    const symmetry::ZnTwoColumnLayout&,const NativeZnSvdResult&,
    NativeZnLambdaSide,NativeZnTensorOptions,const NativeZnFactorPlacement&);
}

// Describes the immediate, compiled split consumer, including its final MPS
// tile/frame bound and owner map. These references are borrowed for this call.
// No grid prediction is inferred from environment flags or incomplete hints.
struct NativeZnSplitConsumer {
  const symmetry::ZnTwoColumnLayout& layout;
  NativeZnLambdaSide absorb;
  NativeZnTensorOptions options;
  std::array<std::size_t,2> grid;
  const std::vector<std::size_t>& owners;
};
struct NativeZnFactorSplitResult {
  NativeZnSvdResult svd;
  NativeZnTensorPair tensors;
  bool direct_from_sector_groups=false;
};
// The runtime selects this API with SAM_ZN_SPLIT_FROM_GROUP=1 (agreed once
// before operations). Unsupported factorization paths retain the
// legacy factor-and-split route. On direct success svd contains diagnostics and
// lambda only, with factors_consumed_by_split=true. Context stores one bounded
// immutable sector session entry and must die before its parent native session.
NativeZnFactorSplitResult FactorAndSplitScalapackZnConsuming(
    const ScalapackNativeGemm&,std::vector<NativeGemmMatrixView>,
    const local::ZnTruncationConfig&,const NativeZnSplitConsumer&,
    bool swapped=false,bool retain_spectra=false,
    detail::NativeZnSectorExecutionContext* context=nullptr);
}  // namespace sam::platform
#endif
