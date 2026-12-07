#ifndef SAM_MPO_MEASUREMENT_NATIVE_MPO_H_
#define SAM_MPO_MEASUREMENT_NATIVE_MPO_H_

#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "native_lane_cost.h"
#include "native_lane_model.h"
#include "native_lane_diagnostics.h"
#include "native_operator_format.h"
#include "native_mps_site_map.h"
#include "native_column_team_profile.h"
#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <memory>
#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

namespace sam::platform {struct NativeZnSwapState;}
namespace sam::mpo_measurement {
namespace production_cost {class Session;}
struct SpinMpoTensor {
  std::size_t left_dim=0, right_dim=0;
  // ((left*4 + pauli)*right_dim + right); Pauli order I,X,Y,Z.
  std::vector<double> coefficients;
};
class PhysicalOperatorSource;
struct MpoQuery {
  std::vector<SpinMpoTensor> spins;
  std::shared_ptr<const PhysicalOperatorSource> physical_source{};
};
struct Options {
  std::size_t tile=32, frame_elements=4096, right_panel=1;
  // Per-rank scratch ceiling for each operation. Resident arrays and the
  // optional route cache have separate ledger reservations.
  std::size_t workspace_limit_bytes=0;
  // Experimental: opt in only for explicitly qualified comparisons.
  bool enable_identity_shortcuts=false;
  // Use bounded charge-basis column operators when their preparation fits.
  bool enable_grouped_columns=false;
  std::size_t compiled_cache_limit_bytes=64u<<20;
  // Optional profiling prefix. Both coordinates are one-based. Stop before
  // the selected column-local ket panel. Both zero request the complete query.
  std::size_t profile_column=0, profile_panel=0;
  bool enable_prepared_routes=false;
  // Separately admitted workspace for column-local route plans and buffers.
  // Zero elects the original streaming route, even when the option is enabled.
  std::size_t prepared_cache_limit_bytes=0;
  // Optional positive widths per stored MPS site. Empty uses right_panel.
  std::vector<std::size_t> column_right_panels;
  // Zero selects from nonempty output tiles. Explicit teams may be idle.
  std::size_t column_groups=1;
  std::array<std::size_t,2> column_grid{0,0};
  // Optional whole-column physical factor cache, including rank-local metadata.
  // Zero or insufficient allowance loads one G at each application.
  std::size_t operator_cache_limit_bytes=0;
  // Finite per-rank budget for batch result, topology, traversal and profile metadata.
  std::size_t batch_metadata_limit_bytes=64u<<20;
  // Borrowed for an authenticated resident-team service or its native control.
  production_cost::Session* production_model=nullptr;
};
struct SourceWorkspaceRejection {
  std::size_t factor,consumer_rank,consumer_size;
  std::size_t required_bytes,measurement_limit_bytes,source_limit_bytes;
  bool mpi_wire_count_exceeded;
};
struct Statistics {
  struct FileInput {
    artifact::ReadStatistics file;
    platform::NativeTensorStatistics route;
    std::size_t route_calls=0,head_scatter_calls=0,head_sent_bytes=0,head_received_bytes=0;
    double head_scatter_seconds=0;
    // Cache-miss acquisition, including destination allocation and source Fill.
    // File read/hash, head scatter and file route are contained in this interval.
    double source_acquisition_seconds=0;
  } operator_input;
  // First source admission rejection on this rank, including for a declined plan.
  std::optional<SourceWorkspaceRejection> source_workspace_rejection;
  std::size_t columns=0, panels=0, ket_gemms=0, operator_gemms=0, bra_gemms=0;
  std::size_t identity_columns=0, identity_spin_applications_skipped=0;
  double ket_seconds=0, operator_seconds=0, bra_seconds=0, route_seconds=0;
  platform::NativeTensorStatistics routes;
  platform::NativeGemmStatistics gemm;
  std::size_t grouped_columns=0, grouped_panels=0, grouped_operator_gemms=0;
  std::size_t grouped_fallback_columns=0;
  std::size_t logical_columns=0,double_sites=0,first_column_factors=0,second_column_factors=0;
  MpsSite active_site{};
  std::size_t active_factor_count=0;
  std::array<std::size_t,4> grouped_panels_selected{}; // right,J,V,W
  std::size_t active_streaming_total_bound=0; // absolute rank-local ledger charge, excluding optional factor cache
  std::size_t grouped_projections=0,grouped_panel_copies=0,grouped_add_routes=0;
  double grouped_prepare_seconds=0;
  std::size_t compiled_physical_columns=0,compiled_factor_reductions=0;
  std::size_t compiled_factor_reduce_payload_bytes=0;
  double compiled_factor_reduce_seconds=0;
  std::size_t ket_batches=0,ket_layout_builds=0,ket_layout_reuses=0,bra_layout_borrows=0;
  std::size_t prepared_route_builds=0, prepared_route_hits=0;
  std::size_t prepared_route_fallbacks=0, prepared_route_aliases=0;
  std::uint64_t prepared_index_exchange_calls=0, prepared_index_exchange_bytes=0;
  double prepared_index_exchange_seconds=0;
  // Exact complex multiply-add count before internal GEMM tiling.
  std::uint64_t multiply_adds=0;
  std::size_t nested_columns=0,team_creations=0,replication_calls=0,publication_calls=0;
  std::uint64_t leader_gemm_calls=0; // One representative per executing team; summable over query ranks.
  // The child kernel wall interval includes its contractions, routes, input and coordination.
  double team_create_seconds=0,team_stage_seconds=0,team_kernel_seconds=0,team_publish_seconds=0;
  platform::NativeTensorStatistics column_replication,column_publication;
  // One entry per executed column when a topology is requested; copies share its lease.
  std::shared_ptr<ColumnTeamProfile> column_teams{};
  std::size_t operator_source_loads=0,operator_source_local_bytes=0,operator_cache_hits=0;
  std::size_t operator_cache_peak_bytes=0,operator_cache_peak_metadata_bytes=0;

  void RecordOperatorStage(double elapsed,double routes_before,double acquisition_before) {
    operator_seconds+=std::max(0.,elapsed-(route_seconds-routes_before)-
        (operator_input.source_acquisition_seconds-acquisition_before));
  }
};
struct Progress {
  const char* stage="begin";
  std::size_t column=0, panel=0;
  const Statistics* statistics=nullptr;
  // Borrowed owner-local environment only during a completed explicit mapped site.
  const std::vector<platform::NativeDistributedTensor>* environment=nullptr;
  // This rank's child intervals, borrowed only during mapped parent publication.
  const std::vector<ColumnLaneInterval>* child_intervals=nullptr;
  // A completed logical leaf is durable observer evidence even if a later
  // branch rejects. The complete batch is published only on successful return.
  std::optional<std::size_t> batch_query{};
  std::optional<std::complex<double>> batch_value{};
  // Representative query of the current physical batch site, including a shared prefix.
  std::optional<std::size_t> site_query{};
  bool shared_site=false;
};
using ProgressObserver=std::function<void(const Progress&)>;
struct Result {
  std::complex<double> expectation{};
  Statistics statistics;
  // A requested prefix has no scientific expectation.
  bool profile_boundary_reached=false;
  // In a batch this leaf may start at an already evaluated prefix (or replay
  // a complete scalar). This is its actual prefix cost, summed over team leaders.
  std::size_t prefix_gemm_calls=0;
};
// Collective on the session communicator; input remains read-only. Expectation
// is unnormalized. Failed calls never publish a usable result. Observer must
// not call MPI or retain any borrowed progress pointers.
// This state-only entry assumes canonical logical sites in the low-bit-first
// column order. A physical catalog with a different permutation is rejected.
Result Contract(const platform::ScalapackNativeGemm&,
    const std::vector<platform::NativeZnTensor>&, const MpoQuery&,
    const Options&, const ProgressObserver& = {});

Result Contract(const platform::ScalapackNativeGemm&,const platform::NativeZnSwapState&,
    const MpsSiteMap&,const MpoQuery&,const Options&,const ProgressObserver& = {});
struct BatchResult {
  std::optional<local::MemoryReservation> result_storage;
  std::vector<Result> results;         // Input order; statistics count only per-query work.
  std::vector<double> query_seconds;   // Rank-local elapsed suffix (or full fallback).
  Statistics shared_statistics;       // Actual shared contractions.
  Statistics authentication_statistics; // Optional cold-file acquisitions, no GEMMs.
  double shared_seconds=0;
  std::size_t shared_columns=0,cache_hits=0,saved_columns=0,saved_gemm_calls=0;
  std::size_t cache_bytes=0;           // Peak simultaneous rank-local retained payload + descriptors.
  std::size_t executed_sites=0,executed_columns=0,saved_sites=0;
  std::size_t cache_misses=0,cache_budget_rejections=0,unverified_edges=0;
  std::size_t cache_limit_rejections=0,cache_headroom_rejections=0;
  std::size_t scalar_replays=0; // Exact complete leaf served from its already leased result slot.
  double batch_seconds=0,authentication_seconds=0;
  bool sealed=false;
  const char* fallback_reason="none";
};
// A collective batch of complete queries on the same borrowed immutable MPS.
// Retains complete grouped-site environments within this call. The per-rank
// cache limit may differ. Declined branches resume at the deepest retained ancestor.
BatchResult ContractBatch(const platform::ScalapackNativeGemm&,
    const std::vector<platform::NativeZnTensor>&,const std::vector<MpoQuery>&,
    const Options&,std::size_t prefix_cache_limit_bytes,const ProgressObserver& = {});

BatchResult ContractBatch(const platform::ScalapackNativeGemm&,const platform::NativeZnSwapState&,
    const MpsSiteMap&,const std::vector<MpoQuery>&,const Options&,std::size_t,const ProgressObserver& = {});

struct PrefixVerification {bool matched=false;Statistics statistics;double seconds=0;};
PrefixVerification VerifySharedPrefix(const platform::ScalapackNativeGemm&,const platform::NativeZnSwapState&,
    const MpsSiteMap&,const MpoQuery&,const MpoQuery&,const Options&,std::size_t cut,std::size_t authentication_limit);
struct Continuation {
  std::size_t first=0;
  std::vector<platform::NativeDistributedTensor> input;
  // Collective main-thread checkpoint, after a complete grouped-site output.
  // Unlike ProgressObserver, this callback may communicate with another team.
  std::function<void(std::size_t,const std::vector<platform::NativeDistributedTensor>&)> checkpoint;
};
// Caller authenticates source, complete prefix and transfer identity. This
// entry checks every local environment descriptor before consuming the cut.
BatchResult ContractContinuation(const platform::ScalapackNativeGemm&,const platform::NativeZnSwapState&,
    const MpsSiteMap&,const MpoQuery&,const Options&,Continuation&,const ProgressObserver& = {});

// A bounded column slice is diagnostic work, never a complete expectation.
// All ket right charges are included, with the same absolute right-column
// interval clipped to each charge's multiplicity. All bra physical charges
// and outgoing bra indices are retained for the selected incoming charge pair.
struct ColumnLaneOptions {
  std::size_t column=0,left_bra=0,left_ket=0,first=0,width=1;
  std::size_t groups=1;
  std::array<std::size_t,2> grid{1,1};
  double relative_tolerance=1e-10;
  bool balanced=false;
  bool adaptive=false;
  bool repeated=false; // Warm distribution, then OLD1/NEW1/NEW2/OLD2 on one reference.
  bool optimized_pair=false;
  std::vector<std::vector<ColumnLaneInterval>> reference_intervals{};
  bool grid_cost=false; // Paired child-grid cost and direct input mapping in every child arm.
  bool unified_cost=false;
};
struct ColumnLaneArm {
  double elapsed_seconds=0,staging_seconds=0,kernel_seconds=0,publish_seconds=0;
  double diagnostics_seconds=0; // Observed snapshot and journal costs, included in elapsed.
  Statistics statistics;
  platform::NativeTensorStatistics transfers;
  platform::NativeTensorStatistics replication_transfers,publication_transfers;
  std::vector<LaneDiagnostic> diagnostics;
  std::size_t group_id=0,group_tasks=0;
  std::vector<ColumnLaneInterval> intervals;
  const char* policy="parent";
  double predicted_seconds=0;
  std::size_t predicted_gemm_calls=0,predicted_route_elements=0,predicted_pieces=0;
  std::size_t predicted_critical_local_macs=0;
  std::shared_ptr<lane_model::Arm> unified{};
};
struct ColumnLaneTrial {
  const char* label="";
  ColumnLaneArm arm;
  std::size_t compared_elements=0;
  double max_abs_difference=0,relative_difference=0;
};
struct ColumnLaneComparison {
  double prefix_seconds=0;
  Statistics prefix_statistics;
  ColumnLaneArm baseline,candidate,coarse;
  std::size_t coarse_compared_elements=0;
  double coarse_max_abs_difference=0,coarse_relative_difference=0;
  std::size_t task_count=0,compared_elements=0;
  double max_abs_difference=0,reference_norm=0,relative_difference=0;
  double calibration_seconds=0,planning_seconds=0;
  double unified_telemetry_seconds=0; // Rank-local OLD boundary packing, admission and reduction.
  const char* fallback_reason="none";
  std::vector<lane_cost::Model> models;
  std::shared_ptr<lane_model::Calibration> unified{};
  ColumnLaneArm warmup;
  std::vector<ColumnLaneTrial> trials;
};
// Development observer for an independent partial-environment oracle. Outputs
// have order^2 slots, indexed by outgoing (bra,ket) charge, with compact right
// columns starting at `first`. May inspect local entries but must not call MPI.
using ColumnOutputObserver=std::function<void(
    const std::vector<platform::NativeDistributedTensor>&,bool candidate)>;
// Restores neither state nor operators. Builds the earlier columns once, then
// compares the exact same slice on the parent session and disjoint child teams.
// Every timing is rank-local; report maxima for wall time, not sums over teams.
ColumnLaneComparison CompareColumnLanes(const platform::ScalapackNativeGemm&,
    const std::vector<platform::NativeZnTensor>&,const MpoQuery&,const Options&,
    const ColumnLaneOptions&,const ProgressObserver& = {},const ColumnOutputObserver& = {},
    const LaneDiagnosticObserver& = {});
}  // namespace sam::mpo_measurement
#endif
