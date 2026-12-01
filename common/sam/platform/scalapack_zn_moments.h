#ifndef SAM_PLATFORM_SCALAPACK_ZN_MOMENTS_H_
#define SAM_PLATFORM_SCALAPACK_ZN_MOMENTS_H_

#include "platform/scalapack_native_gemm.h"
#include "symmetry/zn_tensor_layout.h"
#include <array>
#include <functional>
#include <limits>

namespace sam::platform {

enum class NativeZnMomentPath { kCompact, kStreamed, kDistributed };

struct NativeZnMomentOptions {
  std::size_t compact_limit_bytes = 8U << 20;
  // Automatic uses the remaining workspace AND total ledger headroom.
  // An explicit positive value is an additional ceiling; zero disables it.
  std::size_t streamed_limit_bytes = std::numeric_limits<std::size_t>::max();
  // Zero lets the workspace and geometry determine the batch width.
  std::size_t max_batch_terms = 0;
  // Zero uses as many workers as there are available ranks and physical terms.
  std::size_t max_workers = 0;
  bool reuse_environment = true;
  // Use existing rank-local threads for independent streamed tensor mapping.
  bool parallel_route_mapping = true;
  // Opt-in bound on same-node output lanes; max_workers still caps total ranks.
  std::size_t max_team_ranks = 1;
};

struct NativeZnMomentStatistics {
  NativeZnMomentPath path = NativeZnMomentPath::kDistributed;
  std::uint64_t physical_terms = 0, batches = 0, last_batch_terms = 0;
  std::uint64_t local_gemm_calls = 0, distributed_gemm_calls = 0;
  std::uint64_t member_gemm_calls = 0;
  // Shape-based GEMM work units, summed over the advance. The member
  // count records work actually issued by this rank.
  double member_gemm_work = 0, estimated_max_work = 0, estimated_mean_work = 0;
  double worst_batch_max_over_mean = 0;
  std::uint64_t environment_reductions = 0, result_reductions = 0;
  std::uint64_t route_counts_calls = 0, route_payload_calls = 0, route_agreement_calls = 0;
  // Rank-local wire bytes include route entry headers. Collective counts
  // are per communicator, and GEMM counts are for the entire advance.
  std::uint64_t route_wire_sent_bytes = 0, route_wire_received_bytes = 0;
  std::size_t admitted_workspace_bytes = 0;
  // Rank-local elapsed intervals. Route subintervals are included in route_seconds.
  double pack_seconds = 0, route_seconds = 0, local_gemm_seconds = 0, reduction_seconds = 0;
  double scheduling_seconds = 0;
  double route_pack_seconds = 0, route_communication_seconds = 0;
  double route_mapping_seconds=0,route_send_pack_seconds=0,route_receive_apply_seconds=0;
  std::size_t world_ranks=0, worker_ranks=0, budget_cap_bytes=0;
  std::size_t fixed_workspace_bytes=0, cached_environment_bytes=0;
  bool active_worker=false, environment_reused=false;
  // Groups/lanes describe local contractions; distributed JSON marks them N/A.
  // actual_compute_ranks counts members issuing at least one GEMM/PZGEMM.
  std::size_t worker_groups=0,team_width=1,actual_compute_ranks=0;
  // Panels count completed world-route logical deliveries. Local byte counts
  // are rank-local participating buffer sizes, not network wire traffic.
  std::uint64_t world_panel_deliveries=0,local_distribution_calls=0,local_distribution_bytes=0;
  std::uint64_t stripe_reduction_bytes=0,cache_assembly_bytes=0,cache_handoffs=0,cache_materializations=0;
  std::uint64_t team_map_changes=0;
  double local_distribution_seconds=0,stripe_reduction_seconds=0,cache_assembly_seconds=0,cache_handoff_seconds=0;
  std::size_t left_canonical_prefix=0;
  bool canonical_prefix_requested=false,canonical_prefix_used=false;
  // Streamed mapping policy. Small frames and the all-local route can be serial.
  bool parallel_route_mapping=false;
  const char* streamed_decline_reason="not_attempted";
  // Explicit environment transport is separate from physical tensor routing.
  NativeTensorStatistics environment_route;
  NativeGemmStatistics distributed_gemm;
  std::uint64_t reduction_payload_bytes=0, environment_route_passes=0;
  double team_setup_seconds=0, environment_transfer_seconds=0, total_seconds=0;
};

// Callback is synchronous and runs inside an existing failure-coordinated
// phase. It may write bounded local records, but must not call MPI or retain
// borrowed pointers. A blocking BLAS/MPI call has no internal progress event.
struct NativeZnMomentProgress {
  const char* stage="begin";
  std::size_t completed_terms=0,total_terms=0;
  double elapsed_seconds=0;
  const NativeZnMomentStatistics* statistics=nullptr;
};
using NativeZnMomentProgressObserver=std::function<void(const NativeZnMomentProgress&)>;

// moments[q][0,1,2] are E0,E1,E2 for a neutral (charge-preserving)
// observable. Every nonempty matrix has shape (d_q,d_q). A zero-dimensional
// charge has three default empty views, never a zero-sized PBLAS descriptor.
struct NativeZnMomentEnvironment {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::vector<std::size_t> bond_dimensions;
  std::vector<std::array<NativeGemmMatrixView,3>> moments;
  // This advance only. Counts each collective PZGEMM once or sums ordinary
  // ZGEMMs performed on distinct physical terms across all members.
  std::uint64_t gemm_calls=0;
  NativeZnMomentStatistics statistics{};
};

// One open-chain boundary vector: exactly one charge has multiplicity one.
// Allocates E0=1, E1=E2=0 with actual native padding and resident leases.
NativeZnMomentEnvironment InitializeScalapackZnMoments(
    const ScalapackNativeGemm&,const symmetry::ZnChargeSpace& boundary,
    std::size_t tile=1);

// All members invoke it collectively on the same session. Input views borrow
// caller storage and are not modified. tensors follow layout.blocks() order;
// their full global shape is (dL*dP,dR), row=left+dL*physical, column=right.
// total_z[q][p] supplies a REAL DIAGONAL total-column-Z eigenvalue within each
// physical charge. This API does not handle a neutral but nondiagonal operator.
//
// For each physical p, the transfer implements
// E0' += A_p^H E0 A_p
// E1' += A_p^H(E1 + m E0) A_p
// E2' += A_p^H(E2 + 2m E1 + m^2 E0) A_p.
// No global dense tensor is constructed; no per-charge normalization occurs.
// Output is independent resident storage. Small columns (8 MiB packed scratch
// by default) replicate only the allowed blocks and neutral environments.
// Distinct MPI members contract disjoint physical terms with local BLAS, then
// collectively sum the three right environments. Larger columns route
// bounded batches of physical slices to distinct workers and reuse the
// left environments across all batches. Native distributed GEMMs are used
// if this workspace cannot be admitted. Distributed Gram reuse is enabled
// by default (SAM_ZN_MOMENT_REUSE=0 disables it).
NativeZnMomentEnvironment AdvanceScalapackZnMoments(
    const ScalapackNativeGemm&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& total_z,
    const NativeZnMomentEnvironment& left,std::size_t output_tile=1);

// An explicit per-member packed scratch ceiling. Zero forces the distributed
// route. If any member cannot reserve the compact workspace, all use that route.
// This overload retains the compact-or-distributed policy for existing callers.
NativeZnMomentEnvironment AdvanceScalapackZnMoments(
    const ScalapackNativeGemm&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& total_z,
    const NativeZnMomentEnvironment& left,std::size_t output_tile,
    std::size_t compact_limit_bytes);

// The three routes use a collective choice. A zero ceiling disables the
// corresponding local path. Both ceilings and max_batch_terms must agree.
NativeZnMomentEnvironment AdvanceScalapackZnMoments(
    const ScalapackNativeGemm&,const symmetry::ZnTensorLayout&,
    const std::vector<NativeGemmMatrixView>& tensors,
    const std::vector<std::vector<double>>& total_z,
    const NativeZnMomentEnvironment& left,std::size_t output_tile,
    const NativeZnMomentOptions&);

struct NativeZnMoments {
  double norm2=0,mz=0,mz2=0;
  // Imaginary residuals divided by norm2, norm2*N, norm2*N^2 respectively.
  // Scaling by the observable bound remains meaningful when real mz is zero.
  std::array<double,3> imaginary_relative_residual{};
};

// Requires a singleton right boundary, not an uncontracted bond trace.
// Returns mz=<sum Z>/N and mz2=<(sum Z)^2>/N^2; rejects nonfinite values,
// nonpositive norm, or imaginary residual above the supplied tolerance.
NativeZnMoments FinalizeScalapackZnMoments(
    const ScalapackNativeGemm&,const NativeZnMomentEnvironment&,
    std::size_t total_sites,double imaginary_tolerance=1e-11);

// Owns the environment so a cached replicated value cannot become stale through
// externally mutable matrix views. Session and input views must outlive calls.
// All session members construct, advance, finalize and destroy together.
// A nonzero left_canonical_prefix certifies that the first that many advances
// follow the MPS from the open left boundary through left isometries. The
// runtime supplies its actual center index; the center itself is general.
class NativeZnMomentSweep final {
 public:
  NativeZnMomentSweep(const ScalapackNativeGemm&,const symmetry::ZnChargeSpace&,
      std::size_t tile=1,NativeZnMomentOptions={},std::size_t left_canonical_prefix=0);
  ~NativeZnMomentSweep();
  NativeZnMomentSweep(const NativeZnMomentSweep&)=delete;
  NativeZnMomentSweep& operator=(const NativeZnMomentSweep&)=delete;
  NativeZnMomentStatistics Advance(const symmetry::ZnTensorLayout&,
      const std::vector<NativeGemmMatrixView>&,
      const std::vector<std::vector<double>>&,
      const NativeZnMomentProgressObserver& = {});
  NativeZnMoments Finalize(std::size_t total_sites,double imaginary_tolerance=1e-11);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sam::platform
#endif
