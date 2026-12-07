#ifndef SAM_PLATFORM_SCALAPACK_ZN_COLUMNS_H_
#define SAM_PLATFORM_SCALAPACK_ZN_COLUMNS_H_
#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "symmetry/zn_column_product.h"

namespace sam::platform {
// Rank-local, disjoint outer stages. Route detail fields are nested within
// route.redistribution_seconds; library-internal MPI is not separately timed.
struct NativeZnColumnStatistics {
  double merge_seconds=0,allocation_seconds=0,route_prepare_seconds=0,route_validation_seconds=0;
  NativeTensorStatistics route;
  NativeZnMergeRoute merge_route=NativeZnMergeRoute::kNone;
  bool sector_streamed_merge=false;
};
// Collective on one native session. Every resident site uses NativeZnTensor
// with the order-preserving physical coordinates in ZnColumnProduct.
NativeZnTensor MergeScalapackZnColumns(const ScalapackNativeGemm&,const symmetry::ZnChargeSpace& one,
    const NativeZnTensor& left,std::size_t left_width,const NativeZnTensor& right,
    std::size_t right_width,NativeZnTensorOptions options={},NativeZnColumnStatistics* statistics=nullptr,
    bool stream=true);
// Contract immutable factors directly into the final cut/permutation. The
// natural source has at most one resident sector and is released after routing.
// The target remains private until complete coverage/finite checks succeed.
NativeZnTwoColumn MergeRecutScalapackZnColumns(const ScalapackNativeGemm&,
    const symmetry::ZnChargeSpace& one,const NativeZnTensor& left,std::size_t left_width,
    const NativeZnTensor& right,std::size_t right_width,std::size_t target_left_width,
    const std::vector<std::size_t>& target_from_source,NativeZnTensorOptions options={},
    NativeZnColumnStatistics* statistics=nullptr);
// Materializes the exact cut matrix; pass its sectors to the existing global
// Zn SVD adapter and SplitScalapackZnSvd to absorb lambda into the chosen side.
NativeZnTwoColumn CutScalapackZnColumns(const ScalapackNativeGemm&,const symmetry::ZnChargeSpace& one,
    const NativeZnTensor& site,std::size_t width,std::size_t left_width,NativeZnTensorOptions options={},
    NativeZnColumnStatistics* statistics=nullptr);
// Equivalent to PermuteScalapackZnColumns followed by Cut, with one bounded
// redistribution and no intermediate permuted site. The permutation is new
// position -> old position; both original operations must be adjacent.
NativeZnTwoColumn CutPermutedScalapackZnColumns(const ScalapackNativeGemm&,
    const symmetry::ZnChargeSpace& one,const NativeZnTensor& site,
    std::size_t width,std::size_t left_width,const std::vector<std::size_t>& target_from_source,
    NativeZnTensorOptions options={},NativeZnColumnStatistics* statistics=nullptr);
// Collectively recut an immutable native pair into a fresh pair in target
// physical order. No grouped-site intermediate or factorization is needed.
NativeZnTwoColumn RecutScalapackZnColumns(const ScalapackNativeGemm&,
    const symmetry::ZnChargeSpace& one,const NativeZnTwoColumn& pair,std::size_t width,
    std::size_t source_left_width,std::size_t target_left_width,
    const std::vector<std::size_t>& target_from_source,NativeZnTensorOptions options={},
    NativeZnColumnStatistics* statistics=nullptr);
// target_from_source[j] is the zero-based position of the old column at new j.
NativeZnTensor PermuteScalapackZnColumns(const ScalapackNativeGemm&,const symmetry::ZnChargeSpace& one,
    const NativeZnTensor& site,const std::vector<std::size_t>& target_from_source,
    NativeZnTensorOptions options={},NativeZnColumnStatistics* statistics=nullptr);
} // namespace sam::platform
#endif
