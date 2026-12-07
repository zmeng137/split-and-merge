#pragma once
#include "parallel/scalapack_native_factorization.h"
#include "symmetry/distributed/sector_parallel/sector_grid_plan.h"
#include <cstdio>
#include <cstring>

namespace sam::platform::detail {
// Configured adaptive/grouped COMPLETE solves only. Randomized projected cores,
// parent/subgroup planning, input descriptors and cache keys do not use this policy.
enum class ZnCompleteCoreGrid { kInherit, kNearSquare };
inline ZnCompleteCoreGrid ParseZnCompleteCoreGrid(const char* value){
  if(!value||std::strcmp(value,"inherit")==0)return ZnCompleteCoreGrid::kInherit;
  if(std::strcmp(value,"near-square")==0)return ZnCompleteCoreGrid::kNearSquare;
  throw std::invalid_argument("SAM_ZN_COMPLETE_CORE_GRID must be inherit or near-square");
}
inline void ValidateZnCompleteOptions(ZnCompleteCoreGrid policy,NativeWideSvdRoute wide){
  if((policy!=ZnCompleteCoreGrid::kInherit&&policy!=ZnCompleteCoreGrid::kNearSquare)||
      (wide!=NativeWideSvdRoute::kNativeLq&&wide!=NativeWideSvdRoute::kAdjointQr))
    throw std::invalid_argument("invalid Zn complete core policy or wide route");
}
inline const char* ZnCompleteCoreGridName(ZnCompleteCoreGrid policy){
  return policy==ZnCompleteCoreGrid::kInherit?"inherit":"near-square";
}
inline bool ZnCompleteCoreNeedsLayout(ZnCompleteCoreGrid policy,std::size_t ranks,
    std::array<std::size_t,2> inherited){
  ValidateZnCompleteOptions(policy,NativeWideSvdRoute::kNativeLq);
  return policy==ZnCompleteCoreGrid::kNearSquare&&SectorLegacyGrid(ranks)!=inherited;
}
inline const NativeCoreSvdLayout* PrepareZnCompleteCoreLayout(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& input,ZnCompleteCoreGrid policy,NativeWideSvdRoute wide,
    NativeCoreSvdLayout& storage){
  // Compare the actual factor session (mirrored for wide adjoint QR). Matching
  // geometry preserves its inherited rank ordering, including permutations.
  // A differing geometry uses the existing identity child communicator map and
  // bounded native transfers; compact U/Vh return before parent backtransform.
  const auto inherited=UseWideAdjointQr(input.shape[0],input.shape[1],wide)?
      std::array<std::size_t,2>{s.grid()[1],s.grid()[0]}:s.grid();
  if(!ZnCompleteCoreNeedsLayout(policy,s.logical_size(),inherited))return nullptr;
  storage.ranks=s.logical_size();storage.grid=SectorLegacyGrid(storage.ranks);storage.tile=input.tile;
  return &storage;
}
inline void TraceZnCompleteStage(const ScalapackNativeGemm& s,std::size_t tile,
    ZnCompleteCoreGrid policy,NativeWideSvdRoute wide,std::size_t group,std::size_t q,
    std::size_t attempt,const NativeSvdStatistics& t){
  std::fprintf(stderr,"[sam.zn_complete_stage] scope=rank_local measured=1 library_internal_communication=unobserved policy=%s group=%zu rank=%zu q=%zu attempt=%zu inherited_grid=%zux%zu inherited_ranks=%zu inherited_tile=%zu requested_wide_adjoint=%d used_wide_adjoint=%d core_m=%llu core_n=%llu core_grid=%llux%llu core_ranks=%llu core_tile=%llu qr_lq_ns=%llu core_svd_ns=%llu backtransform_ns=%llu route_ns=%llu input_adjoint_ns=%llu output_adjoint_ns=%llu wire_sent_bytes=%llu wire_received_bytes=%llu route_calls=%llu route_frames=%llu overflow=%d\n",
      ZnCompleteCoreGridName(policy),group,s.logical_rank(),q,attempt,s.grid()[0],s.grid()[1],
      s.logical_size(),tile,int(wide==NativeWideSvdRoute::kAdjointQr),int(t.used_wide_adjoint_qr),
      (unsigned long long)t.actual_core_m,(unsigned long long)t.actual_core_n,
      (unsigned long long)t.actual_core_grid_rows,(unsigned long long)t.actual_core_grid_columns,
      (unsigned long long)t.actual_core_ranks,(unsigned long long)t.actual_core_tile,
      (unsigned long long)t.qr_lq_nanoseconds,(unsigned long long)t.core_svd_nanoseconds,
      (unsigned long long)t.backtransform_nanoseconds,(unsigned long long)t.core_route_nanoseconds,
      (unsigned long long)t.input_adjoint_nanoseconds,(unsigned long long)t.output_adjoint_nanoseconds,
      (unsigned long long)t.core_wire_bytes,(unsigned long long)t.core_received_wire_bytes,
      (unsigned long long)t.core_route_calls,(unsigned long long)t.core_route_frames,int(t.counter_overflow));
  std::fflush(stderr);
}
}
