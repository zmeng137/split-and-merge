#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_HISTORY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_HISTORY_H_
#include "native_mpo.h"
#include "json.hpp"
#include <string_view>

namespace sam::mpo_measurement::live {
struct StepTiming {
  double evolution=0.,ordinary=0.;
  std::size_t operations=0;
  void Record(bool measurement,double seconds){
    (measurement?ordinary:evolution)+=seconds;++operations;
  }
};

// A mapped site issues site_planning before its work and column_complete after it.
// Keep only that pair of snapshots. Each immutable row is published immediately.
class SiteHistory {
  using J=nlohmann::json;
  using S=std::size_t;
  using Clocks=std::array<double,28>;
  static Clocks Sample(const Statistics& s){
    return {s.ket_seconds,s.operator_seconds,s.bra_seconds,s.gemm.library_seconds,
      s.gemm.protocol_seconds,s.routes.redistribution_communication_seconds,s.team_create_seconds,
      s.team_stage_seconds,s.team_kernel_seconds,s.team_publish_seconds,
      s.column_replication.redistribution_communication_seconds,s.column_publication.redistribution_communication_seconds,
      s.operator_input.source_acquisition_seconds,s.route_seconds,s.routes.redistribution_mapping_seconds,
      s.routes.redistribution_packing_seconds,s.routes.redistribution_send_pack_seconds,
      s.routes.redistribution_receive_apply_seconds,s.routes.redistribution_setup_seconds,
      s.routes.redistribution_agreement_seconds,s.routes.redistribution_counts_exchange_seconds,
      s.routes.redistribution_payload_exchange_seconds,s.prepared_index_exchange_seconds,
      s.gemm.preparation_seconds,s.gemm.finite_seconds,s.operator_input.file.payload_read_seconds,
      s.grouped_prepare_seconds,s.compiled_factor_reduce_seconds};
  }
  Clocks before_{};
  using Counts=std::array<S,20>;
  static Counts Count(const Statistics& s){return {s.prepared_route_builds,s.prepared_route_hits,
    s.prepared_route_fallbacks,s.routes.redistribution_coordinate_decodes,s.routes.redistribution_frames,
    s.routes.redistribution_counts_exchange_calls,s.routes.redistribution_payload_exchange_calls,
    s.routes.redistribution_wire_sent_bytes,s.column_replication.redistribution_wire_sent_bytes,
    s.column_publication.redistribution_wire_sent_bytes,s.multiply_adds,s.compiled_physical_columns,
    s.ket_batches,s.ket_layout_builds,s.ket_layout_reuses,s.bra_layout_borrows,
    s.compiled_factor_reductions,s.compiled_factor_reduce_payload_bytes,
    s.gemm.protocol_collectives,s.gemm.preparations};}
  Counts counts_{};
  lane_diagnostics::Snapshot process_{};
  S column_=0,query_=0,calls_=0,completed_=0;
  bool shared_=false,active_=false;
 public:
  S completed()const{return completed_;}
  void Begin(const Progress& e){
    if(active_||!e.site_query||!e.statistics)throw std::logic_error("invalid batch site history boundary");
    column_=e.column;query_=*e.site_query;shared_=e.shared_site;
    before_=Sample(*e.statistics);counts_=Count(*e.statistics);process_=lane_diagnostics::Read();
    calls_=e.statistics->gemm.calls;active_=true;
  }
  J Finish(const Progress& e,const std::array<S,2>& direct_grid){
    if(!active_||!e.site_query||column_!=e.column||query_!=*e.site_query||shared_!=e.shared_site||!e.statistics)
      throw std::logic_error("unmatched batch site history boundary");
    active_=false;++completed_;
    constexpr std::array<const char*,28> names={"ket","operator","bra","gemm_library","gemm_explicit_protocol",
      "route_explicit_communication","team_create","team_stage","team_kernel","team_publish",
      "staging_explicit_mpi","publication_explicit_mpi","acquisition","route","route_mapping",
      "route_packing","route_send_pack","route_receive_apply","route_setup","route_agreement",
      "route_counts_exchange","route_payload_exchange","route_index_exchange","gemm_prepare","gemm_finite",
      "operator_payload_read","column_prepare","compiled_factor_reduce"};
    const auto& stats=*e.statistics;const auto after=Sample(stats);
    J seconds=J::object();
    for(S i=0;i<names.size();++i)seconds[names[i]]=after[i]-before_[i];
    const auto process=lane_diagnostics::Difference("site",process_,lane_diagnostics::Read());
    constexpr std::array<const char*,20> count_names={"prepared_builds","prepared_hits","prepared_fallbacks",
      "coordinate_decodes","route_frames","count_exchanges","payload_exchanges","sent_bytes",
      "stage_sent_bytes","publish_sent_bytes","complex_mac","compiled_columns","ket_batches",
      "ket_layout_builds","ket_layout_reuses","bra_layout_borrows","compiled_factor_reductions",
      "compiled_factor_reduce_payload_bytes","gemm_protocol_collectives","gemm_preparations"};
    J counters=J::object();const auto counts=Count(stats);
    for(S i=0;i<counts.size();++i)counters[count_names[i]]=counts[i]-counts_[i];
    ColumnTeamSelection selection{column_,0,1,direct_grid};
    if(stats.column_teams){
      selection=stats.column_teams->selections.back();
      if(selection.column!=column_)throw std::logic_error("recorded site topology differs");
    }
    return {{"ordinal",completed_},{"site",column_},{"representative_query",query_},{"shared",shared_},
      {"seconds",std::move(seconds)},{"gemm_calls",stats.gemm.calls-calls_},{"counters",std::move(counters)},
      {"wall_seconds",process.wall_seconds},{"process",{{"available",process.process_available},
        {"user_seconds",process.user_seconds},{"system_seconds",process.system_seconds},
        {"minor_faults",process.minor_faults},{"major_faults",process.major_faults},
        {"voluntary_switches",process.voluntary_switches},{"involuntary_switches",process.involuntary_switches},
        {"schedstat_available",process.schedstat_available},{"leader_sched_wait_ns",process.sched_wait_ns}}},
      {"selection_recorded",bool(stats.column_teams)},{"group",selection.group},{"groups",selection.groups},
      {"grid",selection.grid},{"grid_cost_mac_scan_summa_route_stage_merge",selection.grid_cost},
      {"grid_planning_seconds",selection.grid_planning_seconds}};
  }
};
}
#endif
