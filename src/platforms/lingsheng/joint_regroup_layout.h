#ifndef SAM_LINGSHENG_JOINT_REGROUP_LAYOUT_H_
#define SAM_LINGSHENG_JOINT_REGROUP_LAYOUT_H_
#include "platforms/lingsheng/parallel_regroup.h"
#include <algorithm>
#include <numeric>

namespace sam::lingsheng {
/** A producer's native tile and its downstream input limit are chosen together.
 * Only exact complete owner groups and grids participate. A shared divisor of
 * all frozen tiles preserves the existing padded memory bound. Runtime merge
 * geometry may lower the tile further after truncation; that case retains the
 * direct redistribution fallback. No rank/grid or scientific shape is changed.
 */
struct JointRegroupTilePlan final {
  std::vector<std::pair<std::uint64_t,std::uint64_t>> split_tiles, merge_limits;
  std::size_t compatible_edges=0;
};
inline JointRegroupTilePlan PlanJointRegroupTiles(const ResourcePlan& resource,
    const RegroupTransitionAssignment& assignment,const local::RegroupingPlan& topology,
    std::vector<std::pair<std::uint64_t,std::uint64_t>> split_tiles) {
  JointRegroupTilePlan result{std::move(split_tiles),{},0};
  if(resource.request.resident.version!=1 || !assignment.split_stage_id ||
      !assignment.merge_stage_id) return result;
  struct Entry { const PlannedTask* task; std::uint64_t tile; std::size_t parent; bool linked; };
  std::vector<Entry> entries;
  auto task=[&](std::uint64_t stage,std::uint64_t id)->const PlannedTask& {
    for(const auto& s:resource.stages) if(s.id==stage)
      for(const auto& t:s.tasks) if(t.id==id) return t;
    throw local::LocalInputError("joint layout refers to a missing task");
  };
  for(const auto& selection:result.split_tiles) {
    const auto& producer=task(assignment.split_stage_id,selection.first);
    if(!selection.second || producer.tile%selection.second)
      throw local::LocalInputError("joint producer tile must divide its frozen tile");
    entries.push_back({&producer,selection.second,entries.size(),false});
  }
  const auto producer_count=entries.size();
  for(const auto id:assignment.target_task_ids) if(id) {
    const auto& consumer=task(assignment.merge_stage_id,id);
    entries.push_back({&consumer,consumer.tile,entries.size(),false});
  }
  auto index=[&](std::uint64_t id) {
    for(std::size_t i=0;i<entries.size();++i) if(entries[i].task->id==id) return i;
    throw local::LocalInputError("joint layout omitted an assigned task");
  };
  auto root=[&](std::size_t i) {
    while(entries[i].parent!=i) i=entries[i].parent;
    return i;
  };
  std::vector<std::uint64_t> producers;
  for(std::size_t i=0;i<topology.source_splits().size();++i)
    for(std::size_t j=0;j<topology.source_splits()[i].refinement_segments.size();++j)
      producers.push_back(assignment.source_task_ids.at(i));
  for(std::size_t i=0;i<topology.target_merges().size();++i) {
    if(!assignment.target_task_ids.at(i)) continue;
    const auto ci=index(assignment.target_task_ids[i]);
    const auto& consumer=*entries[ci].task;
    const auto& merge=topology.target_merges()[i];
    for(std::size_t j=0;j<merge.refinement_count;++j) {
      const auto producer_id=producers.at(merge.refinement_begin+j);
      if(!producer_id) continue;
      const auto pi=index(producer_id);
      const auto& producer=*entries[pi].task;
      if(producer.ranks!=consumer.ranks || producer.process_rows!=consumer.process_rows ||
          producer.process_cols!=consumer.process_cols) continue;
      entries[root(ci)].parent=root(pi);
      entries[pi].linked=entries[ci].linked=true;
      ++result.compatible_edges;
    }
  }
  std::vector<std::uint64_t> limits(entries.size(),0);
  for(std::size_t i=0;i<entries.size();++i)
    limits[root(i)]=std::gcd(limits[root(i)],entries[i].tile);
  for(std::size_t i=0;i<producer_count;++i) result.split_tiles[i].second=limits[root(i)];
  for(std::size_t i=producer_count;i<entries.size();++i)
    if(entries[i].linked) result.merge_limits.emplace_back(entries[i].task->id,limits[root(i)]);
  return result;
}
}  // namespace sam::lingsheng
#endif
