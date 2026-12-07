#ifndef SAM_BENCHMARK_FRONTEND_EVENT_H_
#define SAM_BENCHMARK_FRONTEND_EVENT_H_
#include "profiling/native_operation_profile.h"
#include "third_party/json.hpp"
#include <stdexcept>
#include <string>
namespace sam::benchmark {
inline nlohmann::ordered_json FrontendBlockIdentifier(std::size_t value){
  // Regroup's transient identities can exceed JavaScript's exact integers.
  return value>UINT64_C(9007199254740991)
      ?nlohmann::ordered_json(std::to_string(value)):nlohmann::ordered_json(value);
}
inline nlohmann::ordered_json FrontendProgressEventJson(const NativeOperationSnapshot& op,
    const char* phase,const char* detail,bool running,bool failed,
    std::uint64_t begin,std::uint64_t ended,const char* event,std::uint64_t now,
    int rank,std::uint64_t sequence){
  const auto& m=op.metadata;
  const char* state=failed?"failed":running?"running":"completed";
  const auto end=running?now:ended;
  auto active=nlohmann::ordered_json::object();
  for(std::size_t i=0;i<factor_stage_counters.size();++i){
    const auto& counter=factor_stage_counters[i];
    if(counter.active&&FrontendFactorStage(static_cast<FactorStage>(i)))
      active[kFactorStageNames[i]]={{"active",counter.active},{"begin_ns",std::to_string(counter.begin)}};
  }
  auto result=nlohmann::ordered_json{
    {"schema","sam.frontend_event.v1"},{"rank",rank},{"sequence",std::to_string(sequence)},
    {"monotonic_ns",std::to_string(now)},{"event",event},
    {"scope","rank_local"},{"global_completion",false},
    {"active_factor_stages",std::move(active)},
    {"operation",{{"instance",std::to_string(op.instance)},{"kind",m.kind},
      {"layer",m.layer},{"layer_ordinal",m.layer_ordinal?nlohmann::ordered_json(*m.layer_ordinal):nlohmann::ordered_json(nullptr)},
      {"ordinal",m.ordinal},{"block",FrontendBlockIdentifier(m.block)},
      {"source_block",FrontendBlockIdentifier(m.source_block)},
      {"input_shape",m.input_shape},{"output_shape",m.output_shape},
      {"owner_ranks",m.owner_ranks},{"owner_nodes",m.owner_nodes},{"threads",m.threads},
      {"storage_grid",m.grid},{"tile",m.tile},
      {"center_from",m.center_move?nlohmann::ordered_json(m.center_from):nlohmann::ordered_json(nullptr)},
      {"center_to",m.center_move?nlohmann::ordered_json(m.center_to):nlohmann::ordered_json(nullptr)},
      {"actual_core_shape",op.statistics.actual_core_m?nlohmann::ordered_json({op.statistics.actual_core_m,op.statistics.actual_core_n}):nlohmann::ordered_json(nullptr)},
      {"actual_core_grid",op.statistics.actual_core_ranks?nlohmann::ordered_json({op.statistics.actual_core_grid_rows,op.statistics.actual_core_grid_columns}):nlohmann::ordered_json(nullptr)},
      {"actual_core_ranks",op.statistics.actual_core_ranks?nlohmann::ordered_json(op.statistics.actual_core_ranks):nlohmann::ordered_json(nullptr)}}},
    {"phase",{{"kind",phase},{"detail",detail},
      {"status",state},{"begin_ns",std::to_string(begin)},
      {"end_ns",running?nlohmann::ordered_json(nullptr):nlohmann::ordered_json(std::to_string(ended))},
      {"elapsed_ns",std::to_string(end>=begin?end-begin:0)},
      {"percent",nullptr}}}};
  if(m.frontend_boundaries&&m.selection_reason&&*m.selection_reason)
    result["operation"]["detail"]=m.selection_reason;
  if(m.physical_sites){
    if(m.physical_site_begin>m.physical_sites->size())
      throw std::invalid_argument("frontend site range is invalid");
    result["operation"]["site_ids"]=nlohmann::ordered_json::array();
    for(std::size_t i=m.physical_site_begin;i<m.physical_sites->size();++i)
      result["operation"]["site_ids"].push_back((*m.physical_sites)[i]);
  }
  return result;
}
inline nlohmann::ordered_json FrontendEventJson(const NativeOperationSnapshot& op,
    const FactorStageTransition& transition,const char* event,std::uint64_t now,
    int rank,std::uint64_t sequence){
  if(!transition.available||!FrontendFactorStage(transition.stage))
    throw std::invalid_argument("unsupported frontend factor transition");
  const char* phase=transition.stage==FactorStage::kNativeSvd?"svd":
      transition.stage==FactorStage::kBackTransform?"back_transform":"qr";
  auto result=FrontendProgressEventJson(op,phase,
      transition.stage==FactorStage::kNativeSvd?"svd":kFactorStageNames[static_cast<std::size_t>(transition.stage)],
      transition.active,transition.failed,transition.begin_ns,transition.end_ns,event,now,rank,sequence);
  const auto& execution=transition.execution;
  if(execution.available){
    result["phase"]["execution"]={{"matrix_shape",execution.shape},{"process_grid",execution.grid},
      {"tile",execution.tile},{"ranks",execution.ranks},{"kernel",execution.kernel}};
    if(transition.stage==FactorStage::kNativeSvd){
      result["operation"]["actual_core_shape"]=execution.shape;
      result["operation"]["actual_core_grid"]=execution.grid;
      result["operation"]["actual_core_ranks"]=execution.ranks;
    }
  }
  return result;
}
inline nlohmann::ordered_json FrontendOperationEventJson(const NativeOperationSnapshot& op,
    const char* event,std::uint64_t now,int rank,std::uint64_t sequence){
  return FrontendProgressEventJson(op,"operation",op.metadata.kind,op.active,op.failed,
      op.begin_ns,op.end_ns,event,now,rank,sequence);
}
}  // namespace sam::benchmark
#endif
