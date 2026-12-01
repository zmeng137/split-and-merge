#ifndef SAM_MEASUREMENT_NUMERICAL_PROGRESS_H_
#define SAM_MEASUREMENT_NUMERICAL_PROGRESS_H_
#include "measurement/transfer_backend.h"
#include "json.hpp"
#include <fstream>
#include <string>
#include <stdexcept>

inline nlohmann::ordered_json NumericalStatisticsJson(
    const sam::measurement::TransferBackendStatistics& s) {
  return {{"pzgemm_calls",s.pzgemm_calls},{"panels",s.panels},
      {"imported_values",s.imported_values},{"explicit_remote_sent_bytes",s.remote_sent_bytes},
      {"layout_changes",s.layout_changes},{"pack_seconds",s.pack_seconds},
      {"route_frames",s.route_frames},{"redistribution_frames",s.redistribution_frames},
      {"scatter_route_frames",s.scatter_route_frames},{"gather_route_frames",s.gather_route_frames},
      {"boundary_imports",s.boundary_imports},{"boundary_exports",s.boundary_exports},
      {"shared_input_reuses",s.shared_input_reuses},{"shared_environment_reuses",s.shared_environment_reuses},
      {"shared_gemm_reuses",s.shared_gemm_reuses},{"local_routed_values",s.local_routed_values},
      {"paired_panel_reuses",s.paired_panel_reuses},{"selected_prefix_rows",s.selected_prefix_rows},
      {"streamed_weight_panels",s.streamed_weight_panels},{"peak_weight_panel_values",s.peak_weight_panel_values},
      {"distributed_cdf_panels",s.distributed_cdf_panels},{"shared_prefix_rows",s.shared_prefix_rows},
      {"cdf_threads_max",s.cdf_threads_max},{"cdf_seconds",s.cdf_seconds},
      {"probability_buffer_seconds",s.probability_buffer_seconds},
      {"probability_reduce_seconds",s.probability_reduce_seconds},
      {"probability_reduce_calls",s.probability_reduce_calls},{"probability_reduce_values",s.probability_reduce_values},
      {"local_dot_calls",s.local_dot_calls},{"local_contraction_seconds",s.local_contraction_seconds},
      {"gemm_library_seconds",s.gemm_library_seconds},{"gemm_finite_seconds",s.gemm_finite_seconds},
      {"gemm_preparation_seconds",s.gemm_preparation_seconds},{"gemm_protocol_seconds",s.gemm_protocol_seconds},
      {"gemm_protocol_collectives",s.gemm_protocol_collectives},{"gemm_finite_collectives",s.gemm_finite_collectives},
      {"kernel_seconds",s.kernel_seconds},{"communication_seconds",s.communication_seconds}};
}

// Rank-local writer only. Caller coordinates any I/O failure at its next
// existing operation boundary. It never communicates or scans tensor payloads.
class NumericalProgressWriter {
 public:
  NumericalProgressWriter(const std::string& path,std::size_t rank)
      : file_(path),rank_(rank) {
    if(!file_)throw std::runtime_error("cannot open numerical progress log");
  }
  void Record(const sam::measurement::TransferProgress& e,double seconds) {
    const std::string stage=e.stage?e.stage:"",phase=e.phase?e.phase:"";
    const bool changed=stage!=stage_||e.block!=block_;
    const bool boundary=phase=="begin"||phase=="end";
    if(changed||phase=="begin")kernel_written_=false;
    const bool first_kernel=phase=="kernel_begin"&&!kernel_written_;
    if(written_&&!changed&&!boundary&&!first_kernel&&seconds-last_<30.)return;
    const nlohmann::ordered_json row{
      {"schema","sam.measurement.numerical_progress.v1"},{"rank",rank_},
      {"stage",stage},{"phase",phase},{"elapsed_seconds",seconds},
      {"block",e.block},{"query",e.query},{"panel",e.panel},{"panel_count",e.panel_count},
      {"batch_begin",e.batch_begin},{"query_id",e.query_id},
      {"sampling_shots",e.sampling_shots},{"sampling_rows",e.sampling_rows},
      {"gemm_shape",e.gemm_shape},{"gemm_tiles",e.gemm_tiles},{"gemm_grid",e.gemm_grid},
      {"shape",e.shape},{"process_grid",e.process_grid},{"next_grid",e.next_grid},
      {"configured_library_threads",e.configured_threads},
      {"observed_packing_threads",e.observed_packing_threads},
      {"numerical",NumericalStatisticsJson(e.totals)}};
    file_<<row.dump()<<'\n';file_.flush();
    if(!file_)throw std::runtime_error("numerical progress write failed");
    written_=true;last_=seconds;stage_=stage;block_=e.block;
    if(phase=="kernel_begin")kernel_written_=true;
  }
 private:
  std::ofstream file_;
  std::size_t rank_;
  bool written_=false;
  bool kernel_written_=false;
  double last_=0;
  std::string stage_;
  std::size_t block_=0;
};
#endif
