#ifndef SAM_MEASUREMENT_NUMERICAL_PROGRESS_H_
#define SAM_MEASUREMENT_NUMERICAL_PROGRESS_H_
#include "measurement/transfer_backend.h"
#include "measurement/async_progress_output.h"
#include "json.hpp"
#include <fstream>
#include <string>
#include <stdexcept>

inline nlohmann::ordered_json NumericalStatisticsJson(
    const sam::measurement::TransferBackendStatistics& s) {
  return {{"suffix_cache_builds",s.suffix_cache_builds},{"suffix_cache_hits",s.suffix_cache_hits},
      {"suffix_cache_evictions",s.suffix_cache_evictions},{"suffix_cache_skips",s.suffix_cache_skips},
      {"suffix_cache_dots",s.suffix_cache_dots},
      {"pzgemm_calls",s.pzgemm_calls},{"panels",s.panels},
      {"imported_values",s.imported_values},{"explicit_remote_sent_bytes",s.remote_sent_bytes},
      {"layout_changes",s.layout_changes},{"pack_seconds",s.pack_seconds},
      {"route_frames",s.route_frames},{"redistribution_frames",s.redistribution_frames},
      {"scatter_route_frames",s.scatter_route_frames},{"gather_route_frames",s.gather_route_frames},
      {"fused_closure_queries",s.fused_closure_queries},{"shared_right_gemm_reuses",s.shared_right_gemm_reuses},
      {"route_workspace_reuses",s.route_workspace_reuses},{"agreement_seconds",s.agreement_seconds},
      {"route_metadata_seconds",s.route_metadata_seconds},{"route_pack_local_seconds",s.route_pack_local_seconds},
      {"route_payload_seconds",s.route_payload_seconds},{"route_apply_seconds",s.route_apply_seconds},
      {"route_allocation_seconds",s.route_allocation_seconds},
      {"redistribution_mapping_seconds",s.redistribution_mapping_seconds},
      {"redistribution_setup_seconds",s.redistribution_setup_seconds},
      {"redistribution_send_pack_seconds",s.redistribution_send_pack_seconds},
      {"redistribution_receive_apply_seconds",s.redistribution_receive_apply_seconds},
      {"redistribution_agreement_seconds",s.redistribution_agreement_seconds},
      {"redistribution_agreement_calls",s.redistribution_agreement_calls},
      {"agreement_calls",s.agreement_calls},
      {"probability_route_plans",s.probability_route_plans},
      {"probability_route_calls",s.probability_route_calls},
      {"probability_route_bytes",s.probability_route_bytes},
      {"probability_route_pack_seconds",s.probability_route_pack_seconds},
      {"probability_route_seconds",s.probability_route_seconds},
      {"boundary_imports",s.boundary_imports},{"boundary_exports",s.boundary_exports},
      {"shared_input_reuses",s.shared_input_reuses},{"shared_environment_reuses",s.shared_environment_reuses},
      {"shared_gemm_reuses",s.shared_gemm_reuses},{"local_routed_values",s.local_routed_values},
      {"paired_panel_reuses",s.paired_panel_reuses},{"selected_prefix_rows",s.selected_prefix_rows},
      {"initial_distribution_builds",s.initial_distribution_builds},{"initial_distribution_hits",s.initial_distribution_hits},
      {"streamed_weight_panels",s.streamed_weight_panels},{"peak_weight_panel_values",s.peak_weight_panel_values},
      {"distributed_cdf_panels",s.distributed_cdf_panels},{"shared_prefix_rows",s.shared_prefix_rows},
      {"cdf_threads_max",s.cdf_threads_max},{"cdf_seconds",s.cdf_seconds},
      {"probability_buffer_seconds",s.probability_buffer_seconds},
      {"probability_reduce_seconds",s.probability_reduce_seconds},
      {"probability_reduce_calls",s.probability_reduce_calls},{"probability_reduce_values",s.probability_reduce_values},
      {"local_dot_calls",s.local_dot_calls},{"local_dot_batches",s.local_dot_batches},
      {"local_contraction_seconds",s.local_contraction_seconds},
      {"panel_source_reuses",s.panel_source_reuses},{"local_panel_views",s.local_panel_views},
      {"peer_panel_exchanges",s.peer_panel_exchanges},{"peer_panel_reuses",s.peer_panel_reuses},
      {"peer_panel_bytes",s.peer_panel_bytes},{"peer_panel_seconds",s.peer_panel_seconds},
      {"panel_permutation_plans",s.panel_permutation_plans},{"peer_panel_pack_seconds",s.peer_panel_pack_seconds},
      {"deferred_local_groups",s.deferred_local_groups},
      {"closed_cache_batches",s.closed_cache_batches},{"closed_cache_local_values",s.closed_cache_local_values},
      {"closed_cache_groups",s.closed_cache_groups},
      {"terminal_cache_batches",s.terminal_cache_batches},{"terminal_cache_imports",s.terminal_cache_imports},
      {"terminal_cache_hits",s.terminal_cache_hits},{"terminal_cache_local_values",s.terminal_cache_local_values},
      {"terminal_cache_groups",s.terminal_cache_groups},{"terminal_cache_evictions",s.terminal_cache_evictions},
      {"spin_prefix_batches",s.spin_prefix_batches},{"spin_prefix_sites",s.spin_prefix_sites},
      {"spin_prefix_source_imports",s.spin_prefix_source_imports},
      {"spin_prefix_source_reuses",s.spin_prefix_source_reuses},{"spin_prefix_products",s.spin_prefix_products},
      {"ready_group_waves",s.ready_group_waves},{"ready_group_jobs",s.ready_group_jobs},
      {"ready_group_maximum",s.ready_group_maximum},
      {"ready_group_admission_skips",s.ready_group_admission_skips},
      {"ready_group_source_values",s.ready_group_source_values},
      {"ready_group_source_reuses",s.ready_group_source_reuses},
      {"ready_group_compute_seconds",s.ready_group_compute_seconds},
      {"ready_group_wait_seconds",s.ready_group_wait_seconds},
      {"gemm_library_seconds",s.gemm_library_seconds},{"gemm_finite_seconds",s.gemm_finite_seconds},
      {"gemm_preparation_seconds",s.gemm_preparation_seconds},{"gemm_protocol_seconds",s.gemm_protocol_seconds},
      {"gemm_protocol_collectives",s.gemm_protocol_collectives},{"gemm_finite_collectives",s.gemm_finite_collectives},
      {"kernel_seconds",s.kernel_seconds},{"communication_seconds",s.communication_seconds}};
}

// Rank-local writer only. Caller coordinates any I/O failure at its next
// existing operation boundary. It never communicates or scans tensor payloads.
class NumericalProgressWriter {
 public:
  NumericalProgressWriter(const std::string& path,std::size_t rank,bool asynchronous=false)
      : file_(path),rank_(rank) {
    if(!file_)throw std::runtime_error("cannot open numerical progress log");
    if(asynchronous)output_=std::make_unique<sam::measurement::AsyncProgressOutput>(
        [this](const std::string& line){Write(line);});
  }
  static constexpr std::size_t BufferedBytes(){return sam::measurement::AsyncProgressOutput::BufferedBytes();}
  void Flush(){if(output_)output_->Flush();else{file_.flush();if(!file_)throw std::runtime_error("numerical progress flush failed");}}
  void Record(const sam::measurement::TransferProgress& e,double seconds) {
    if(output_)output_->Check();
    const std::string stage=e.stage?e.stage:"",phase=e.phase?e.phase:"";
    const bool changed=stage!=stage_||e.block!=block_||e.batch_begin!=batch_;
    const bool boundary=phase=="begin"||phase=="end"||phase=="group_compute_done"||
        phase=="group_agreement_done"||phase=="group_return_begin"||phase=="group_return_done";
    if(!written_||changed||phase=="begin") {
      kernel_written_=false;stage_start_=seconds;
      baseline_=NumericalStatisticsJson(e.totals);
    }
    const bool first_kernel=phase=="kernel_begin"&&!kernel_written_;
    if(written_&&!changed&&!boundary&&!first_kernel&&seconds-last_<30.)return;
    const auto totals=NumericalStatisticsJson(e.totals);
    auto delta=totals;
    for(auto it=delta.begin();it!=delta.end();++it) {
      if(it.key()=="peak_weight_panel_values"||it.key()=="cdf_threads_max"||it.key()=="ready_group_maximum")continue;
      if(it.value().is_number_unsigned())
        it.value()=it.value().get<std::uint64_t>()-baseline_.at(it.key()).get<std::uint64_t>();
      else it.value()=it.value().get<double>()-baseline_.at(it.key()).get<double>();
    }
    const nlohmann::ordered_json row{
      {"schema","sam.measurement.numerical_progress.v1"},{"rank",rank_},
      {"stage",stage},{"phase",phase},{"elapsed_seconds",seconds},
      {"stage_elapsed_seconds",seconds-stage_start_},{"stage_numerical",delta},
      {"block",e.block},{"query",e.query},{"panel",e.panel},{"panel_count",e.panel_count},
      {"batch_begin",e.batch_begin},{"query_id",e.query_id},
      {"group_id",e.group_id},{"group_count",e.group_count},
      {"group_rank",e.group_rank},{"group_size",e.group_size},{"ready_job_id",e.ready_job_id},
      {"ready_wave_id",e.ready_wave_id},{"group_queries",e.group_queries},
      {"group_estimated_work",e.group_estimated_work},{"group_source_reused",e.group_source_reused},
      {"sampling_shots",e.sampling_shots},{"sampling_rows",e.sampling_rows},
      {"fixed_completed",e.fixed_completed},{"fixed_requested",e.fixed_requested},
      {"fixed_nodes_completed",e.fixed_nodes_completed},{"fixed_nodes_total",e.fixed_nodes_total},
      {"gemm_shape",e.gemm_shape},{"gemm_tiles",e.gemm_tiles},{"gemm_grid",e.gemm_grid},
      {"shape",e.shape},{"process_grid",e.process_grid},{"next_grid",e.next_grid},
      {"configured_library_threads",e.configured_threads},
      {"observed_packing_threads",e.observed_packing_threads},
      {"numerical",totals}};
    auto line=row.dump();line+='\n';
    if(output_)output_->Push(std::move(line));else Write(line);
    written_=true;last_=seconds;stage_=stage;block_=e.block;batch_=e.batch_begin;
    if(phase=="kernel_begin")kernel_written_=true;
  }
 private:
  void Write(const std::string& line){file_<<line;file_.flush();if(!file_)throw std::runtime_error("numerical progress write failed");}
  std::ofstream file_;
  std::size_t rank_;
  bool written_=false;
  bool kernel_written_=false;
  double last_=0;
  double stage_start_=0;
  nlohmann::ordered_json baseline_;
  std::string stage_;
  std::size_t block_=0;
  std::size_t batch_=0;
  std::unique_ptr<sam::measurement::AsyncProgressOutput> output_;
};
#endif
