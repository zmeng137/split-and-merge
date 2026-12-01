#ifndef SAM_PLATFORM_SCALAPACK_NATIVE_TENSOR_H_
#define SAM_PLATFORM_SCALAPACK_NATIVE_TENSOR_H_
#include "platform/native_operation_statistics.h"
#include "platform/native_tensor_route_budget.h"
#include "platform/scalapack_native_gemm.h"
#include <cstdint>
#include <climits>
#include <optional>
#include <functional>

namespace sam::platform {
// Canonical tensor axes are ordered outermost to innermost. Matrix row and
// column axes are ordered most to least significant and partition all axes.
struct NativeTensorLayout {
  std::vector<std::size_t> extents, row_axes, column_axes;
  std::size_t tile=0;
};
// Removing extent-one axes does not change any canonical value's matrix
// coordinate. Callers validate both layouts before using this alias proof.
inline bool NativeTensorMatrixLayoutEquivalent(const NativeTensorLayout& a,const NativeTensorLayout& b) {
  if(a.extents!=b.extents||a.tile!=b.tile)return false;
  const auto equal=[&](const auto& x,const auto& y){std::size_t i=0,j=0;
    for(;;){while(i<x.size()&&a.extents.at(x[i])==1)++i;while(j<y.size()&&b.extents.at(y[j])==1)++j;
      if(i==x.size()||j==y.size())return i==x.size()&&j==y.size();
      if(x[i++]!=y[j++])return false;}
  };
  return equal(a.row_axes,b.row_axes)&&equal(a.column_axes,b.column_axes);
}
// Same row/column axis sets with arbitrary internal order. SVD can consume this
// equivalent bipartition if its output factors preserve the axis metadata.
bool NativeTensorAxisPartitionEquivalent(const NativeTensorLayout&,const NativeTensorLayout&);
// Fold enough fixed spectator axes into matrix rows to respect LP64. Active
// bits are innermost so bounded block-diagonal gate panels act independently.
NativeTensorLayout PlanScalapackNativeGateLayout(
    const NativeTensorLayout&,const std::vector<std::size_t>& axes,
    std::size_t preferred_tile,std::size_t maximum_spectator_columns=INT_MAX,
    std::array<std::size_t,2> process_grid={1,1});
struct NativeDistributedTensor {
  NativeGemmMatrixView matrix;
  NativeTensorLayout layout;
};
// A right bond is the innermost column coordinate. Each spectator slab
// is multiplied independently, preserving matrix ownership and axis order.
// No tensor packing or intermediate natural-layout allocation is required.
struct NativeRightBondPanelPlan {
  std::size_t rows=0,panels=0,incoming=0,kept=0,rows_per_call=0;
};
std::optional<NativeRightBondPanelPlan> PlanScalapackNativeRightBondPanels(
    const NativeTensorLayout& source,const NativeTensorLayout& output);
// Read-only inputs, caller-private output; failure makes output unusable.
// All views use this session. Existing GEMM finite/alias/lease checks apply.
void ContractScalapackNativeRightBondPanels(
    const ScalapackNativeGemm&,const NativeDistributedTensor& source,
    const NativeDistributedTensor& connector,const NativeDistributedTensor& output,
    MPI_Comm,NativeGemmStatistics* statistics=nullptr);
struct NativeTensorMergePlan {
  NativeTensorLayout left,right;
  std::array<std::size_t,2> output_panel_shape{};
  NativeGemmPanelSequence panels;
  std::size_t panel_count=0,input_reordered_elements=0,output_elements=0;
  bool swapped_operands=false,prefer_direct=false;
};
// Metadata only. A feasible Cartesian plan keeps K contiguous in the smaller
// factors and writes disjoint rectangles directly into NEXT. prefer_direct
// additionally bounds panel protocol work and input permutation volume; callers
// may inspect feasible expensive plans when choosing equal-shape NEXT axes.
std::optional<NativeTensorMergePlan> PlanScalapackNativeTensorMerge(
    const NativeTensorLayout& left,const NativeTensorLayout& right,
    const NativeTensorLayout& next);
// Only the checked preparation function can construct this decision. Routing
// may change operand storage, but cannot change the selected factorization.
enum class NativeTensorMergeOutput { kNext, kKernel };
class NativeTensorMergePreparation final {
 public:
  const NativeTensorLayout& left()const noexcept{return direct_&&direct_->prefer_direct?direct_->left:left_;}
  const NativeTensorLayout& right()const noexcept{return direct_&&direct_->prefer_direct?direct_->right:right_;}
  const NativeTensorLayout& next()const noexcept{return next_;}
  // kKernel lets an outer owner/layout route consume the natural result
  // directly. output() is the exact descriptor returned by that execution.
  const NativeTensorLayout& output()const noexcept{return output_;}
  bool direct()const noexcept{return direct_&&direct_->prefer_direct;}
  bool swapped()const noexcept{return direct()&&direct_->swapped_operands;}
 private:
  NativeTensorMergePreparation()=default;
  NativeTensorLayout left_,right_,natural_,next_,output_;
  bool route_output_=true;
  std::optional<NativeTensorMergePlan> direct_;
  friend NativeTensorMergePreparation PrepareScalapackNativeTensorMerge(
      const NativeTensorLayout&,const NativeTensorLayout&,const NativeTensorLayout&,NativeTensorMergeOutput);
  friend NativeDistributedTensor MergeScalapackNativeTensorsConsuming(
      const ScalapackNativeGemm&,NativeDistributedTensor&&,const std::vector<double>&,
      NativeDistributedTensor&&,const NativeTensorMergePreparation&,MPI_Comm,
      std::size_t,NativeTensorStatistics*,NativeTensorRoutePolicy);
};
NativeTensorMergePreparation PrepareScalapackNativeTensorMerge(
    const NativeTensorLayout&,const NativeTensorLayout&,const NativeTensorLayout&,
    NativeTensorMergeOutput output=NativeTensorMergeOutput::kNext);
// Takes ownership of routed/private temporaries without allocating metadata.
// The left payload is consumed; original published inputs must not be moved in.
// Fallback releases both temporaries before redistributing the output.
NativeDistributedTensor MergeScalapackNativeTensorsConsuming(
    const ScalapackNativeGemm&,NativeDistributedTensor&&,const std::vector<double>&,
    NativeDistributedTensor&&,const NativeTensorMergePreparation&,MPI_Comm,
    std::size_t,NativeTensorStatistics* statistics=nullptr,NativeTensorRoutePolicy route_policy={});
struct NativeTensorGateExecutionCost {
  std::uint64_t calls=0;
  std::uint64_t global_complex_multiply_adds=0;
  std::size_t panel=0,high_active_bits=0;
  bool column=false;
};
struct NativeTensorPackedGatePlan {
  bool owner_preserving=false;
  // Nonzero only for the analytic same-layout orbit-partner route. Source
  // owner bits select equally sized pieces of each physical orbit.
  std::size_t partner_ranks=0;
  std::size_t dimension=0,columns_per_rank=0,frames=0;
  std::uint64_t global_complex_multiply_adds=0,global_pack_bytes=0;
  std::uint64_t global_remote_values=0;
  std::uint64_t scratch_bytes_per_rank=0;
};
// Metadata only. The eligibility proof guarantees that all d inputs of each
// output share its original owner. global_pack_bytes counts local pack plus
// unpack payload (memory reads+writes are twice that amount), not MPI traffic.
NativeTensorPackedGatePlan PlanScalapackNativePackedGate(
    const NativeTensorLayout&,const std::vector<std::size_t>& axes,
    std::array<std::size_t,2> source_grid,std::size_t frame_elements);
// Metadata only, no payload enumeration. Unsupported tile/grid/stride or
// incomplete local orbit geometries return partner_ranks=0. scratch includes
// both compact panels, the small gate and all explicit routing buffers.
NativeTensorPackedGatePlan PlanScalapackNativePartnerGate(
    const NativeTensorLayout&,const std::vector<std::size_t>& axes,
    std::array<std::size_t,2> source_grid,std::size_t frame_elements);
struct NativePackedGateContext {
  const ScalapackNativeGemm* session=nullptr;
  std::size_t frame_elements=0,threads=1;
  // Called collectively only when packing is used. Its returned lifetime must
  // restore source numerical authority on destruction, including exceptions.
  std::function<std::shared_ptr<void>()> activate;
  // Packing only: local loops below this work size use one thread. Zero opts
  // into the configured maximum for every nonempty loop; BLAS is unaffected.
  std::size_t packing_parallel_min_elements=16384;
  // Circuit-only capability: route local packed results directly into an
  // actually different NEXT matrix. Other callers retain the old output path.
  bool stream_next_output=false;
};
// Borrowed only for this synchronous call; no tensor-coordinate cache or gate
// ownership is retained. Matrix uses the same column-major convention below.
struct NativeTensorPhysicalGateView {
  const std::vector<std::size_t>& axes;
  const std::vector<sam::Complex>& matrix;
};
struct NativeTensorLocalGateContext {
  std::size_t threads=1,parallel_min_elements=16384;
};
// Validates arity, matrix dimensions and finiteness. Every off-diagonal value
// must equal exact complex zero; no unitarity or approximate sparsity test.
bool NativeTensorPhysicalGateIsDiagonal(const std::vector<sam::Complex>&,std::size_t arity);
// One private resident-layout output and one local scan for the ordered chain.
// Each value is multiplied in original gate order, with finite checks on all
// intermediates. Explicitly different NEXT uses the existing route once.
// The caller retains numerical thread authority; workers perform no MPI.
NativeDistributedTensor ApplyScalapackNativeTensorDiagonalChain(
    const ScalapackNativeGemm&,const NativeDistributedTensor&,
    const std::vector<NativeTensorPhysicalGateView>&,const NativeTensorLayout& next,
    MPI_Comm,std::size_t frame_elements,NativeTensorStatistics* statistics=nullptr,
    NativeTensorLocalGateContext context={});
// Compact exchanged route cost, preserving the original output layout. Pass
// the runtime frame bound for exact padded arithmetic/calls. Zero (unknown)
// uses a conservative one-orbit frame; it is not a runtime default.
NativeTensorGateExecutionCost PlanScalapackNativeRetainedGate(
    const NativeTensorLayout&,const std::vector<std::size_t>& axes,std::size_t frame_elements=0);
struct NativeTensorGateWindowPlan {
  NativeTensorLayout layout;
  std::uint64_t gate_calls=0,merge_calls=0;
  std::uint64_t gate_complex_multiply_adds=0,gate_local_pack_bytes=0;
  std::uint64_t gate_routed_elements_upper_bound=0;
  // selector_gates is retained for source compatibility and counts the
  // exchanged compact route; no dense spectator selector is executed.
  std::uint64_t packed_gates=0,selector_gates=0;
  std::size_t input_reordered_elements=0;
  std::size_t merge_output_redistribution_elements=0,terminal_redistribution_elements=0;
  bool merge_direct=false;
  std::array<std::size_t,2> gate_grid{1,1};
  std::size_t publication_redistribution_elements=0;
};
struct NativeTensorGateWindowDestination {
  std::array<std::size_t,2> grid{1,1};
  std::size_t publication_redistribution_elements=0;
  // Optional per-rank temporary bound. Zero retains the caller's admission.
  std::size_t maximum_local_elements=0;
};
using NativeTensorGateWindowPlacement=std::function<NativeTensorGateWindowDestination(const NativeTensorLayout&)>;
// Metadata-only bounded search over admitted shapes. Binary physical axes
// may exchange row/column membership; both bond axes keep their admitted
// dimension. Gate axes and optional factors use this same canonical axis order.
// Also considers the original natural merge output and a caller-admitted
// terminal SPLIT shape. Internal axis order may vary in that split partition;
// callers must preserve factor axis metadata when consuming it. No non-split
// terminal consumer may be passed here. Calls, multiply-adds, local packing and
// full-output routed tiles form a deterministic work proxy, not a measured
// time model. Input factor
// reorders break ties. All subsequent gates contribute to the window cost.
// bounded_actual_shape_chain opts into only O(bits) actual-shape, bond-leading
// candidates with arbitrary physical aspect ratio. It performs no refinement;
// its destination callback accounts conversion and bounds temporary storage.
NativeTensorGateWindowPlan PlanScalapackNativeGateWindowLayout(
    const NativeTensorLayout& admitted,
    const std::vector<std::vector<std::size_t>>& gate_axes,
    const NativeTensorLayout* merge_left=nullptr,
    const NativeTensorLayout* merge_right=nullptr,
    const NativeTensorLayout* terminal_layout=nullptr,
    std::array<std::size_t,2> source_grid={1,1},
    std::size_t packed_frame_elements=0,std::size_t exchange_frame_elements=0,
    const NativeTensorGateWindowPlacement* destination=nullptr,
    bool bounded_actual_shape_chain=false);
// Exact-layout reuse is a zero-work storage alias, not a numerical validation
// pass. Actual transfers and numerical kernels retain finite-result checks.

// Both operands have already been routed to this actual owner group. The
// left input is caller-private and consumed: Lambda is applied exactly once.
NativeDistributedTensor MergeScalapackNativeTensorsConsuming(
    const ScalapackNativeGemm&,const NativeDistributedTensor& left,
    const std::vector<double>& lambda,const NativeDistributedTensor& right,
    const NativeTensorLayout& next,MPI_Comm,std::size_t frame_elements,
    NativeTensorStatistics* statistics=nullptr,NativeTensorRoutePolicy route_policy={});
std::array<std::size_t,2> NativeTensorMatrixShape(const NativeTensorLayout&);
std::size_t NativeTensorCanonicalIndex(const NativeTensorLayout&,std::size_t row,std::size_t column);
NativeDistributedTensor AllocateScalapackNativeTensor(const ScalapackNativeGemm&,
    const NativeTensorLayout&,MPI_Comm);
// Both sessions must use this actual communicator (rank maps may differ).
// Exact compatible layouts share the original lease and allocation. Other
// layouts map directly to the final owner/offset with bounded numeric frames.
NativeDistributedTensor RedistributeScalapackNativeTensor(
    const ScalapackNativeGemm& source_session,const NativeDistributedTensor& source,
    const ScalapackNativeGemm& target_session,const NativeTensorLayout& target,
    MPI_Comm,std::size_t frame_elements,NativeTensorStatistics* statistics=nullptr,
    NativeTensorRoutePolicy route_policy={});
// Gate is column-major (gate[input*d+output]); axes specify significance in
// gate basis order. Only 2x2/4x4 physical gates are admitted. No global dense
// Kronecker gate, root collection, or matrix-free operator is constructed.
NativeDistributedTensor ApplyScalapackNativeTensorGate(
    const ScalapackNativeGemm&,const NativeDistributedTensor&,
    const std::vector<std::size_t>& axes,const std::vector<sam::Complex>& gate,
    const NativeTensorLayout& next,MPI_Comm,std::size_t frame_elements,
    NativeTensorStatistics* statistics=nullptr,
    const NativePackedGateContext* packed=nullptr);
}  // namespace sam::platform
#endif
