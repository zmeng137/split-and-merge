#ifndef SAM_PLATFORM_SCALAPACK_ZN_GATES_H_
#define SAM_PLATFORM_SCALAPACK_ZN_GATES_H_

#include "platform/scalapack_native_gemm.h"
#include "symmetry/zn_tensor_layout.h"

namespace sam::platform {

struct NativeZnGateOptions {
  std::size_t output_tile=64;
  std::size_t route_frame_elements=4096;
  std::size_t max_pair_elements=symmetry::ZnPairWorkspace::kDefaultMaxPairElements;
  double charge_leakage_tolerance=1e-11;
};

// Per-member bounds, not global/ranks estimates. Input views already own their
// reservations. additional_peak_bytes includes simultaneously live output,
// its metadata, packed shard, physical scratch, mapping metadata and the
// conservative native route's worst concentrated receive. It excludes caller
// storage other than input_storage_bytes and opaque MPI allocator overhead.
// The packed shard scales with virtual bonds; ONLY physical scratch and route
// frames are independent of those bonds. No whole tensor is gathered at root.
struct NativeZnGateMemory {
  std::size_t input_storage_bytes=0,output_storage_bytes=0;
  std::size_t output_metadata_bytes=0,packed_shard_elements=0;
  std::size_t physical_scratch_bytes=0,mapping_metadata_bytes=0;
  std::size_t route_workspace_bound=0,workspace_bound=0;
  std::size_t additional_peak_bytes=0,local_physical_frames=0;
};

struct NativeZnGateMatrices {
  // Declared first so it outlives the owned matrix descriptor vector.
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::vector<NativeGemmMatrixView> matrices;
  NativeZnGateMemory memory;
  NativeTensorStatistics statistics;
  // Local physical-kernel wall time, excluding the two MPI payload routes
  // and the surrounding collective failure agreement; no speedup claim.
  double physical_kernel_seconds=0;
  // Rank-local bounded RX panel dispatches and frames (no MPI reductions).
  std::size_t rx_batch_calls=0,rx_batched_frames=0;
  // Rank-local counts separate verified invariant orbit blocks (physical
  // off-charge operator identically zero) from measured full-transform frames.
  std::size_t horizontal_orbit_frames=0,horizontal_full_transform_frames=0,horizontal_phase_certificates=0;
  double maximum_charge_leakage=0;
};

// Metadata-only local plans. Execution separately agrees all input metadata,
// options and angles across the actual session communicator. Columns use full
// matrices (dL*dP,dR), row=l+dL*p, in layout.blocks() order. Pair views use the
// fused rows/columns of each q_mid, in charge order; empty sectors are default
// views. All views use the session's actual block-cyclic grid and live ledger.
NativeZnGateMemory PlanScalapackZnColumnGate(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>&,NativeZnGateOptions={});
NativeZnGateMemory PlanScalapackZnHorizontalGate(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnTwoColumnLayout&,
    const std::vector<NativeGemmMatrixView>&,NativeZnGateOptions={});

// Whole invariant groups only. Input storage is read-only, output is private
// until successful return. All members call in identical order. RX(angle) is
// exp(-i angle X/2) on EVERY row; ZZ uses exp(-i coupling_dt sum ZZ).
NativeZnGateMatrices ApplyScalapackZnColumnRX(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>&,double angle,NativeZnGateOptions={});
NativeZnGateMatrices ApplyScalapackZnColumnZZ(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>&,double coupling_dt,NativeZnGateOptions={});

// External qL/qR and spectator indices identify one physical frame. Frames
// are round-robin distributed among members; all q_mid contributions to each
// frame are exchanged before applying the complete horizontal gate group.
// The gate may populate a previously numerically zero q_mid sector. A bounded
// full physical pair and TWO ZnPairWorkspace vectors bound the fallback path.
// The orbit kernel uses the same memory admission and verifies physical phases.
NativeZnGateMatrices ApplyScalapackZnHorizontalZZ(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnTwoColumnLayout&,
    const std::vector<NativeGemmMatrixView>&,double coupling_dt,NativeZnGateOptions={});

// Exact tensor-coordinate permutation, not an exchange interaction. Target
// must retain external bonds and swap the two physical charge spaces. This
// routes actual owners directly: new q_mid=qL+k2, row=l+dL*p2,
// column=p1+dP1*r. Two swaps recover the input, including complex phases.
NativeZnGateMatrices SwapScalapackZnColumns(const ScalapackNativeGemm&,
    const symmetry::ZnTwoColumnLayout& source,
    const std::vector<NativeGemmMatrixView>&,
    const symmetry::ZnTwoColumnLayout& target,NativeZnGateOptions={});

} // namespace sam::platform
#endif
