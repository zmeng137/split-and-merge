#ifndef SAM_PLATFORM_SCALAPACK_ZN_SWAP_RUNTIME_H_
#define SAM_PLATFORM_SCALAPACK_ZN_SWAP_RUNTIME_H_
#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "symmetry/distributed/scalapack_zn_columns.h"
#include "symmetry/distributed/scalapack_zn_gates.h"
#include "symmetry/distributed/scalapack_zn_state_io.h"
#include "symmetry/zn_swap_plan.h"
#include <functional>
#include <optional>

namespace sam::platform {
struct NativeZnSwapOptions {
  NativeZnTensorOptions tensor=[] {
    NativeZnTensorOptions value;value.factor_workspace_limit_bytes=256U<<20;return value;
  }();
  NativeZnGateOptions gate{32,4096,symmetry::ZnPairWorkspace::kDefaultMaxPairElements,1e-11};
  // Explicit additional reflection constraint, not implied by cyclic symmetry.
  // The caller must certify D_n before enabling this; self-partner reflection
  // parity is not resolved by the present sector representation.
  bool reflection_partners=false;
  double partner_rtol=1e-10,partner_atol=1e-14;
  bool retain_complete_spectra=true;
  NativeZnMomentOptions measurement;
};
struct NativeZnSwapOperationRecord {
  std::size_t operation=0,step=0,center=0;
  double elapsed_seconds=0,maximum_member_seconds=0;
  std::optional<NativeZnCheckpointTiming> checkpoint_timing;
  std::size_t resident_bytes=0,workspace_bytes=0,peak_total_bytes=0;
  long double log_retained_weight_product=0;
  // Legacy permutation includes the remap; streamed merge materializes the
  // future cut at merge, retaining the scheduled permutation boundary.
  bool permutation_fused_with_cut=false,used_prepared_cut=false;
  bool merge_pair_retained=false,cut_from_retained_pair=false;
  bool merge_cut_streamed=false;
  bool split_direct_from_sector_groups=false;
  // Sequential center hops within one operation. Times and wire counters
  // are rank-local; group/rank/ledger geometry stores the observed maximum.
  std::size_t center_hops=0,center_parallel_hops=0;
  bool center_counter_overflow=false;
  NativeZnCenterStatistics center_statistics;
  // Rank-local gate/permute diagnostics only. Wire counters cover explicit
  // owner routes, NOT communication hidden inside ScaLAPACK factorization.
  std::uint64_t gate_calls=0,vertical_gate_calls=0,permutation_calls=0,gate_route_passes=0;
  std::uint64_t gate_sent_values=0,gate_received_values=0;
  std::uint64_t gate_wire_sent_bytes=0,gate_wire_received_bytes=0;
  std::uint64_t horizontal_orbit_frames=0,horizontal_full_transform_frames=0,horizontal_phase_certificates=0;
  std::uint64_t rx_batch_calls=0,rx_batched_frames=0;
  double gate_physical_seconds=0,gate_route_seconds=0,gate_charge_leakage=0;
  std::size_t gate_max_workspace_bound=0,gate_max_additional_peak_bytes=0;
  std::size_t gate_max_packed_shard_elements=0;
  NativeZnMergeRoute merge_route=NativeZnMergeRoute::kNone;
  NativeZnColumnStatistics column_statistics;
};
// The measurement stage is a boundary in a neutral moment sweep. The
// zero-based site index is in MPS order, and a site can group logical columns.
struct NativeZnSwapMeasurementStage {
  std::size_t operation,step,site_index,mps_sites;
  const std::vector<std::size_t>& columns;
  const symmetry::ZnTensorLayout& layout;
  const NativeZnMomentProgress& progress;
};
// Callbacks run synchronously on every member at execution boundaries.
// They may write local files but must not call MPI or retain borrowed payloads.
// Any callback failure is agreed before the next operation. Storage allocated
// by callbacks belongs to the caller's separate output-memory admission.
struct NativeZnSwapObserver {
  // With the opt-in combined route, factors_consumed_by_split marks empty
  // U/Vh; lambda, truncation and residual/spectrum diagnostics remain available.
  std::function<void(std::size_t,const NativeZnSvdResult&)> split;
  std::function<void(std::size_t,const NativeZnMoments&)> measurement;
  std::function<void(const NativeZnSwapOperationRecord&)> operation;
  std::function<void(const NativeZnSwapMeasurementStage&)> measurement_stage;
};
struct NativeZnSwapState {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::vector<std::size_t> columns; // flattened logical columns in physical MPS order
  // One tensor per final program site, which can group multiple columns.
  std::vector<NativeZnTensor> tensors;
  std::size_t center=0,completed_steps=0;
  long double log_retained_weight_product=0; // diagnostic, never fidelity
};
// A caller-authenticated state at an evolution boundary, already allocated on
// this session. If measurement is pending, next_operation points to its sweep.
struct NativeZnSwapContinuation {
  NativeZnSwapState state;
  std::size_t next_operation=0;
  bool measurement_pending=false;
  // A v2 final-boundary restart can recover acceptance from the original
  // authenticated payload and completed measurement, with no evolution replay.
  std::optional<NativeZnMoments> saved_moments;
  std::optional<NativeZnStateExportReceipt> source_checkpoint;
};

// Executes an authenticated SAM single-column or automatic-pair schedule. The plan
// compiler certifies every factor boundary and only fuses commuting ZZ gates
// into complete row-translation orbits. There is no projection of a transient
// nonsymmetric state and no replacement TEBD route. All numerical state is
// charge-sparse and native distributed; every charge shares this session.
// The caller configures a FINITE ledger and actual MPI/thread/resource policy.
// Returned state has absorbed Schmidt weights exactly once and no hidden λ.
NativeZnSwapState RunScalapackZnSwap(const ScalapackNativeGemm&,
    const distributed::SwapProgram&,NativeZnSwapOptions={},const NativeZnSwapObserver& = {},
    std::optional<NativeZnSwapContinuation> = {},NativeZnStateCheckpoint* = nullptr);
} // namespace sam::platform
#endif
