#ifndef SAM_PLATFORM_SCALAPACK_ZN_FACTORIZATION_H_
#define SAM_PLATFORM_SCALAPACK_ZN_FACTORIZATION_H_

#include "local/zn_truncation.h"
#include "platform/scalapack_native_factorization.h"
#include "symmetry/zn_tensor_layout.h"
#include <string>

namespace sam::platform {

struct NativeZnSectorSvdResult {
  bool spectrum_complete=true;
  std::shared_ptr<const local::MemoryReservation> projected_spectrum_lease;
  std::vector<double> projected_spectrum;
  std::size_t partial_attempts=0,partial_subspace=0,partial_power_steps=0,verified_prefix=0;
  long double input_frobenius_weight=0;
  double projection_residual_upper=0,missing_after_prefix_upper=0;
  double projection_bound_failure_probability=0,maximum_retained_relative_residual=0;
  double retained_absolute_residual_frobenius=0,retained_normalized_residual_frobenius=0;
  // Optional original (unnormalized) COMPLETE spectrum for an auditable split.
  // This is moved from the provider with its original resident reservation.
  std::shared_ptr<const local::MemoryReservation> complete_spectrum_lease;
  std::vector<double> complete_spectrum;
  // The reservation outlives its compact lambda allocation.
  std::shared_ptr<const local::MemoryReservation> spectrum_lease;
  std::vector<double> lambda;
  NativeGemmMatrixView u, vh;
  std::size_t full_rank=0, retained_rank=0;
  // Native measurements are rank-local; grouped nonowners have no measurement.
  // No diagnostic broadcast is implied. Randomized/owner-only paths may be absent.
  NativeSvdStatistics statistics;
  bool native_statistics_available() const noexcept { return statistics.actual_core_ranks!=0; }
};

struct NativeZnSvdResult {
  // Charges sector descriptors and the persistent charge-rank decision.
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::vector<NativeZnSectorSvdResult> sectors;
  local::ZnTruncationDecision truncation;
  long double log_total_norm=0, log_kept_norm=0, log_applied_scale=0;
  bool lambda_normalized=false;
  bool partial_svd_used=false;
  // Combined factor-and-split only: U/Vh have been consumed into MPS blocks.
  // Diagnostics and lambda retain their usual meaning; factor views are empty.
  bool factors_consumed_by_split=false;
  double partial_solver_seconds=0;
  // Diagnostic for choices within a numerically unresolved, tiny-weight band.
  // This is NOT a true-state or complete-trajectory error bound.
  long double partial_cutoff_band_weight=0;
  double partial_cutoff_band_distance_bound=0;
  std::string partial_fallback_reason;
};

// Numerical adapter for the single-column Zn swap runtime.
// All members of session invoke this collectively in the same order. Entries
// are q=0,...,n-1 on this one session/grid; an absent sector is exactly a default
// NativeGemmMatrixView{}. Nonempty inputs are private owned, origin-zero native
// matrices; no two input storage ranges may overlap. Input bytes are destroyed
// by SVD and must be treated as unusable after the first provider call, including
// failure. Caller ownership/leases are retained, not silently released.
//
// The default solves sectors sequentially using balanced ScaLAPACK SVD.
// SAM_ZN_OWNER_SVD=1 allows compact sectors (short side <=1024, long side <=8192,
// admitted against a conservative per-element workspace budget) to
// gather to distinct ranks and solve concurrently with singleton LAPACK
// ZGESDD in batches. SAM_ZN_SELECTIVE_SVD=1 permits a single bidiagonalization
// with dqds full spectrum and selected vectors on sufficiently large owners
// with zero truncation tolerance and no reflection pairing. Unresolved cuts
// are solved again with ZGESDD on fresh copies of the original inputs.
// Both paths return the COMPLETE spectrum and at most dmax factor
// vectors; one global SelectZnTruncation then allocates total chi across charges.
// q with retained_rank==0 has empty lambda and default u/vh; it is never passed
// to the native nonempty-factor compaction API. Reflection matching is optional
// and requires independent caller certification; this does not implement D_n
// basis construction or guarantee reflection parity within self-partner charges.
//
// workspace_limit_bytes is the native provider's frozen workspace argument;
// this adapter subtracts its live temporary metadata before forwarding it and
// admits its global selector under the same remaining envelope. As in the
// existing provider contract, native safety, retained TAU and subgroup metadata
// can be charged separately. It is NOT an aggregate workspace/total-memory cap;
// the shared ledger remains the authority for all allocations. Persistent
// spectra/factors are resident ledger charges. The caller's budgets MUST cover
// provider-specific extra workspace as well as all borrowed input allocations,
// every already solved sector's provisional factors and complete spectra, the
// current sector's provider peak, and old/new compact-output overlap. The owner
// path also charges its singleton matrix, local ZGESDD buffers and route packets.
//
// If normalize_retained, every lambda uses ONE global 1/sqrt(kept_weight) scale;
// otherwise lambda remains raw. U/VH are never rescaled. The original complete-
// spectrum weights and log norms remain available in the returned statistics.
// SAM_ZN_PARTIAL_SVD=1 explicitly enables the adaptive distributed prefix
// backend for large fixed-chi, unpaired splits. This backend records an
// incomplete projected spectrum, input Frobenius weights, independent
// posterior tail checks and retained-vector residuals. In that mode the
// legacy retain_complete_spectra flag retains the AVAILABLE spectrum with
// spectrum_complete=false; it never fills an unknown tail with zeros.
NativeZnSvdResult FactorizeScalapackZnSvdConsuming(
    const ScalapackNativeGemm& session,
    const std::vector<NativeGemmMatrixView>& charge_inputs,
    const local::ZnTruncationConfig& truncation,
    std::size_t workspace_limit_bytes,
    bool normalize_retained=true,
    NativeWideSvdRoute wide_route=NativeWideSvdRoute::kNativeLq,
    bool retain_complete_spectra=false);

namespace detail {
struct SectorGroupRequest;
// One runtime-scoped entry, never global. The exact parent session identity
// owns the topology/ledger contract. No numerical inputs or ranges persist.
// Parent must outlive this context and must not be moved/reassigned while the
// context is nonempty. Clear implementation collectively before replacing it.
struct NativeZnSectorExecutionContext {
  const ScalapackNativeGemm* parent=nullptr;
  const void* parent_grid_identity=nullptr;
  std::size_t groups=0;
  std::size_t session_builds=0,session_hits=0;
  std::shared_ptr<void> implementation;
  // Fixed parent topology/ledger ceilings only; no input or mutable headroom.
  // Kept separate so changing subgroup membership does not rediscover nodes.
  std::shared_ptr<void> completion_topology;
};
struct NativeZnFactorPlacement {
  std::shared_ptr<const local::MemoryReservation> metadata_lease;
  std::shared_ptr<void> lifetime;
  // nullptr means this parent member owns no factors for that sector.
  std::vector<const ScalapackNativeGemm*> sources;
};
NativeZnSvdResult FactorizeScalapackZnConfiguredSvdConsuming(
    const ScalapackNativeGemm& session,
    const std::vector<NativeGemmMatrixView>& inputs,
    const local::ZnTruncationConfig& config,std::size_t workspace_limit,
    bool normalize,bool retain_spectra,SectorGroupRequest,bool allow_partial,NativeWideSvdRoute,
    const symmetry::ZnTwoColumnLayout* swap_layout=nullptr,
    NativeZnFactorPlacement* placement=nullptr,NativeZnSectorExecutionContext* context=nullptr);
// Internal combined consumer entry; incomplete/unsupported routes leave
// placement empty and retain the ordinary world-factor contract.
NativeZnSvdResult FactorizeScalapackZnSvdToConsumer(
    const ScalapackNativeGemm&,const std::vector<NativeGemmMatrixView>&,
    const symmetry::ZnTwoColumnLayout&,const local::ZnTruncationConfig&,
    std::size_t workspace_limit,bool normalize,bool retain_spectra,bool swapped,
    NativeZnFactorPlacement&,NativeZnSectorExecutionContext*);
}

// Equal physical spaces only: permutation is fused with world-to-sector-group
// transfer. Requires multiple sector groups; all solves receive
// the permuted matrix in the subgroup. Does not materialize a world copy.
NativeZnSvdResult FactorizeScalapackZnSwappedSvdConsuming(
    const ScalapackNativeGemm&,const std::vector<NativeGemmMatrixView>&,
    const symmetry::ZnTwoColumnLayout&,const local::ZnTruncationConfig&,
    std::size_t workspace_limit,bool normalize=true,bool retain_spectra=false);

}  // namespace sam::platform
#endif
