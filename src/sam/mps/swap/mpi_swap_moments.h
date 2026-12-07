#ifndef SAM_PLATFORM_MPI_SWAP_MOMENTS_H_
#define SAM_PLATFORM_MPI_SWAP_MOMENTS_H_
#include "mps/native/mpi_native_tensor_runtime.h"
#include "mps/swap/swap_moment_geometry.h"
namespace sam::platform {
enum class SwapMomentDirection { kAutomatic, kLeftToRight, kRightToLeft };
struct SwapMomentOptions {
  // An already admitted evolution group; absent means use each source group.
  std::shared_ptr<native_runtime::Group> compute_group;
  // Prepared by the authenticated caller before contraction; no runtime group
  // creation. Only variants of the actual source/environment owners are used.
  std::vector<std::shared_ptr<native_runtime::Group>> prepared_groups;
  std::shared_ptr<local::MemoryReservation> prepared_group_memory;
  bool prefer_source_groups=false;
  SwapMomentDirection direction=SwapMomentDirection::kAutomatic;
  std::size_t max_physical_panel=64,frame_elements=4096;
  // Additional live local tensor/host storage admission (excludes input state).
  std::size_t max_workspace_bytes=0;
  double imaginary_relative_tolerance=1e-10;
  // Reuses the existing rate-limited live observer; no per-panel file writes.
  bool profile_boundaries=false;
};
struct SwapMomentBlockDiagnostic {
  std::size_t block=0,input_bond=0,output_bond=0,physical=0,panel=0,tail=0;
  std::uint64_t source_group=0,environment_group=0,selected_group=0;
  std::array<std::size_t,2> grid{};std::size_t tile=0,owner_ranks=0,owner_first=0;
  const char* reason="legacy";
  moment_geometry::BlockLoad load;
  std::size_t admitted_bytes=0,route_frames=0,wire_sent_bytes=0,wire_received_bytes=0;
  double packing_seconds=0,gemm_seconds=0,activation_seconds=0,route_seconds=0;
  // Always-captured rank-local block deltas; nested wall timers overlap.
  // Route packing is send/receive buffer work, unlike outer packing_seconds.
  double route_mapping_seconds=0,route_packing_seconds=0,route_communication_seconds=0,route_agreement_seconds=0;
  std::uint64_t route_agreement_calls=0;
  bool owner_exchange_detail_available=false;
  double route_counts_exchange_seconds=0,route_payload_exchange_seconds=0;
  std::uint64_t route_counts_exchange_calls=0,route_payload_exchange_calls=0;
};
struct SwapMomentResult {
  double norm2=0,mz=0,mz2=0,imaginary_relative_residual=0;
  SwapMomentDirection direction=SwapMomentDirection::kAutomatic;
  std::size_t panels=0,source_panels_prepared=0,source_panel_channel_reuses=0;
  std::size_t gemm_calls=0,canonical_identity_panels=0,admitted_local_bytes=0;
  std::size_t source_values_read=0,source_index_candidates=0;
  std::size_t resident_group_blocks=0,fallback_group_blocks=0;
  long double estimated_left_work=0,estimated_right_work=0;
  double packing_seconds=0,gemm_seconds=0,reduction_seconds=0,activation_seconds=0;
  NativeTensorStatistics statistics;
  std::vector<SwapMomentBlockDiagnostic> blocks;
  std::shared_ptr<local::MemoryReservation> diagnostic_memory;
};
struct SwapMomentWorkspaceBound {
  std::size_t resident_bytes=0,workspace_bytes=0,total_bytes=0;
};
// Pure metadata bound for one admitted compute placement. Input/spectator state is
// charged separately. Includes provider safety and bounded route buffers;
// opaque vendor/MPI allocations are not claimed as measured memory.
SwapMomentWorkspaceBound BoundSwapMomentWorkspace(
    const NativeResidentBlockPlacement&,std::size_t world_rank,
    std::size_t world_size,std::size_t input_bond,std::size_t output_bond,
    std::size_t physical_panel,std::size_t frame_elements,
    std::size_t block_count,std::size_t site_count,std::size_t prepared_groups=0);
// Collective, synchronous, and read-only. The caller guarantees mixed-canonical
// gauge at center. sites are low-bit-first; native physical axes high-bit-first.
SwapMomentResult MeasureSwapMoments(MpiNativeTensorRuntime&,
    const std::vector<native_runtime::Block>&,std::size_t center,
    const SwapMomentOptions&);
// Caller-owned accumulation is visible to the existing live operation scope.
void MeasureSwapMoments(MpiNativeTensorRuntime&,
    const std::vector<native_runtime::Block>&,std::size_t center,
    const SwapMomentOptions&,SwapMomentResult&);
}
#endif
