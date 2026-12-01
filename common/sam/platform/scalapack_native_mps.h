#ifndef SAM_PLATFORM_SCALAPACK_NATIVE_MPS_H_
#define SAM_PLATFORM_SCALAPACK_NATIVE_MPS_H_
#include "platform/scalapack_native_tensor.h"
#include "platform/scalapack_native_factorization.h"
#include <limits>
namespace sam::platform {
// MPS physical-site order is low-bit-first; NativeTensorLayout axes are
// high-bit-first. These adapters preserve that distinction without an
// intermediate canonical tensor or a numerical transpose.
// With the same tile, a source whose row/column axis sets match this cut is
// retained exactly, including arbitrary order within each side. Split factors
// preserve those orders through axis relabeling and need no tensor permutation.
NativeTensorLayout PlanScalapackNativeMpsSplitLayout(
    const NativeTensorLayout&,std::size_t left_sites,std::size_t tile);
// Shared metadata for owner results and ranks outside the numerical group.
std::array<NativeTensorLayout,2> PlanScalapackNativeMpsSplitFactorLayouts(
    const NativeTensorLayout&,std::size_t left_sites,
    std::size_t retained_rank,std::size_t tile);
class NativeMpsMergePreparation final {
 public:
  const NativeTensorLayout& left()const noexcept{return tensor_.left();}
  const NativeTensorLayout& right()const noexcept{return tensor_.right();}
  const NativeTensorLayout& output()const noexcept{return output_;}
  bool direct()const noexcept{return tensor_.direct();}
  bool swapped()const noexcept{return tensor_.swapped();}
 private:
  NativeMpsMergePreparation(NativeTensorMergePreparation tensor,NativeTensorLayout output)
      :tensor_(std::move(tensor)),output_(std::move(output)){}
  NativeTensorMergePreparation tensor_;
  NativeTensorLayout output_;
  friend NativeMpsMergePreparation PrepareScalapackNativeMpsMerge(
      const NativeTensorLayout&,const NativeTensorLayout&,const NativeTensorLayout&,NativeTensorMergeOutput);
  friend NativeDistributedTensor MergeScalapackNativeMpsConsuming(
      const ScalapackNativeGemm&,NativeDistributedTensor&&,const std::vector<double>&,
      NativeDistributedTensor&&,const NativeMpsMergePreparation&,MPI_Comm,
      std::size_t,NativeTensorStatistics*,NativeTensorRoutePolicy);
};
NativeMpsMergePreparation PrepareScalapackNativeMpsMerge(
    const NativeTensorLayout&,const NativeTensorLayout&,const NativeTensorLayout&,
    NativeTensorMergeOutput output=NativeTensorMergeOutput::kNext);
// Transfers routed/private temporaries to the prepared tensor executor.
NativeDistributedTensor MergeScalapackNativeMpsConsuming(
    const ScalapackNativeGemm&,NativeDistributedTensor&&,const std::vector<double>&,
    NativeDistributedTensor&&,const NativeMpsMergePreparation&,MPI_Comm,
    std::size_t,NativeTensorStatistics* statistics=nullptr,NativeTensorRoutePolicy route_policy={});
NativeDistributedTensor MergeScalapackNativeMpsConsuming(
    const ScalapackNativeGemm&,const NativeDistributedTensor& left,
    const std::vector<double>& lambda,const NativeDistributedTensor& right,
    const NativeTensorLayout& next,MPI_Comm,std::size_t frame_elements,
    NativeTensorStatistics* statistics=nullptr,NativeTensorRoutePolicy route_policy={});
struct NativeMpsSplitResult {
  // Lease precedes storage so bytes remain charged until values are destroyed.
  std::shared_ptr<const local::MemoryReservation> spectrum_lease;
  std::vector<double> lambda;
  NativeDistributedTensor left,right;
  std::size_t full_rank=0,retained_rank=0;
  double discarded_weight=0;
  bool tolerance_satisfied=false,hit_rank_cap=false;
  // Original complete-spectrum evidence, before the historical optional
  // renormalization. Exposed for ring gauge accounting; OBC output is unchanged.
  long double log_kept_norm=0,log_total_norm=0,log_native_applied_scale=0;
  double smallest_retained=0,first_discarded=0;
};
// Source is private transaction storage and is consumed even on failure.
// Large Q remains on the same actual session; distributed balancing and the
// mandatory PZGEMM back-transforms precede return. Returned leading factors
// have compact native allocations; scientific retention is selected once from
// the complete PZGESVD spectrum, without a residual/orthogonality test.
NativeMpsSplitResult SplitScalapackNativeMpsConsuming(
    const ScalapackNativeGemm&,const NativeDistributedTensor&,
    std::size_t left_sites,const std::vector<double>* preceding_lambda,
    std::size_t chi_max,double truncation_tolerance,MPI_Comm,
    std::size_t frame_elements,NativeTensorStatistics* statistics=nullptr,
    std::size_t workspace_limit_bytes=std::numeric_limits<std::size_t>::max(),
    const NativeCoreSvdLayout* core_layout=nullptr,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,
    NativeTensorRoutePolicy route_policy={},bool fixed_rank=false);
}
#endif
