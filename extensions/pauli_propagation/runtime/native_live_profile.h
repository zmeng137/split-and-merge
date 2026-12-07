#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_PROFILE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_PROFILE_H_
#include "native_worker_io.h"
#include "native_core_compat.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
namespace sam::mpo_measurement::live {
inline worker_io::J ForwardOperationProfile(const platform::NativeZnSwapOperationRecord& e,
                                           const distributed::SwapOperation& op){
  const auto& c=e.center_statistics;const auto& m=e.column_statistics;const auto& r=m.route;
  const auto details=core_compat::GateDetails(e);using J=worker_io::J;
  return {{"operation",e.operation},{"step",e.step},{"kind",static_cast<unsigned>(op.kind)},
    {"wall_seconds",e.elapsed_seconds},{"max_rank_seconds",e.maximum_member_seconds},
    {"compiler_matrix_bound",{op.matrix_rows_bound,op.matrix_columns_bound}},
    {"resident_bytes",e.resident_bytes},{"workspace_bytes",e.workspace_bytes},{"peak_total_bytes",e.peak_total_bytes},
    {"log_retained_weight_product",static_cast<double>(e.log_retained_weight_product)},
    {"gate",{{"physical_seconds",e.gate_physical_seconds},{"route_seconds",e.gate_route_seconds},
      {"mapping_seconds",details?J(details->mapping):J(nullptr)},
      {"packing_seconds",details?J(details->packing):J(nullptr)},
      {"explicit_mpi_seconds",details?J(details->communication):J(nullptr)},
      {"sent_bytes",e.gate_wire_sent_bytes},{"details_available",details.has_value()},
      {"counts_calls",details?J(details->counts):J(nullptr)},
      {"payload_calls",details?J(details->payloads):J(nullptr)}}},
    {"center",{{"hops",e.center_hops},{"groups",c.groups},{"factor_seconds",c.factor_seconds},
      {"absorb_seconds",c.absorb_seconds},{"input_route_seconds",c.input_route_seconds},
      {"output_route_seconds",c.output_route_seconds},{"validation_seconds",c.validation_seconds},
      {"explicit_mpi_seconds",c.input_route.redistribution_communication_seconds+c.output_route.redistribution_communication_seconds},
      {"input_sent_bytes",c.input_route.redistribution_wire_sent_bytes},{"output_sent_bytes",c.output_route.redistribution_wire_sent_bytes}}},
    {"column",{{"merge_seconds",m.merge_seconds},{"allocation_seconds",m.allocation_seconds},
      {"route_prepare_seconds",m.route_prepare_seconds},{"route_validation_seconds",m.route_validation_seconds},
      {"route_seconds",r.redistribution_seconds},{"mapping_seconds",r.redistribution_mapping_seconds},
      {"explicit_mpi_seconds",r.redistribution_communication_seconds},{"sent_bytes",r.redistribution_wire_sent_bytes},
      {"gemm_library_seconds",r.gemm_details.library_seconds},{"gemm_calls",r.gemm_calls}}},
    {"timing_scope","rank-local nested timers; internal ScaLAPACK MPI not separately observed"}};
}
inline worker_io::J ForwardSplitProfile(const platform::NativeZnSvdResult& result){
  worker_io::J rows=worker_io::J::array();
  for(const auto& sector:result.sectors){
    const auto& s=sector.statistics;
    rows.push_back({{"full_rank",sector.full_rank},{"retained_rank",sector.retained_rank},
      {"available",sector.native_statistics_available()},{"factor_shape",{s.actual_factor_m,s.actual_factor_n}},
      {"core_shape",{s.actual_core_m,s.actual_core_n}},{"core_ranks",s.actual_core_ranks},
      {"core_grid",{s.actual_core_grid_rows,s.actual_core_grid_columns}},
      {"core_svd_seconds",1e-9*s.core_svd_nanoseconds},{"qr_lq_seconds",1e-9*s.qr_lq_nanoseconds},
      {"backtransform_seconds",1e-9*s.backtransform_nanoseconds},{"core_route_seconds",1e-9*s.core_route_nanoseconds},
      {"core_sent_bytes",s.core_wire_bytes},{"gemm_library_seconds",s.gemm_details.library_seconds}});
  }
  return {{"sectors",std::move(rows)},{"retained_rank",result.truncation.retained_rank},
    {"relative_discarded_weight",result.truncation.relative_discarded_weight},
    {"partial_svd_used",result.partial_svd_used},{"partial_solver_seconds",result.partial_solver_seconds}};
}
}
#endif
