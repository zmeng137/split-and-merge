#ifndef SAM_PLANNING_SCIENTIFIC_GEOMETRY_H_
#define SAM_PLANNING_SCIENTIFIC_GEOMETRY_H_
#include "app/sam_job_contract.h"
#include "local/local_errors.h"
#include "resource/checked_arithmetic.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>
namespace sam::planning {
using Dimension = std::uint64_t;
using Widths = std::vector<std::size_t>;
struct PairedShape { Dimension m, n, k; };
inline Dimension PhysicalDimension(std::size_t sites) {
  if (sites >= std::numeric_limits<Dimension>::digits)
    throw local::ResourceLimit("physical dimension exceeds uint64 representation");
  return Dimension{1} << sites;
}
inline Dimension BondBound(std::size_t cut, std::size_t sites, Dimension cap) {
  if (cut > sites) throw local::LocalInputError("bond cut exceeds site count");
  const auto exponent = std::min(cut, sites - cut);
  if (cap && exponent >= std::numeric_limits<Dimension>::digits) return cap;
  const auto physical = PhysicalDimension(exponent);
  return cap ? std::min(cap, physical) : physical;
}
// Paired axes are the same logical matrices consumed by the numerical runtime.
inline PairedShape SplitShape(Dimension left, std::size_t first_sites,
    std::size_t remaining_sites, Dimension right) {
  return {resource::CheckedMultiplyU64({left, PhysicalDimension(first_sites)}),
    resource::CheckedMultiplyU64({PhysicalDimension(remaining_sites), right}), 0};
}
inline PairedShape MergeShape(Dimension left, std::size_t prefix_sites,
    std::size_t next_sites, Dimension right, Dimension connector) {
  return {resource::CheckedMultiplyU64({left, PhysicalDimension(prefix_sites)}),
    resource::CheckedMultiplyU64({PhysicalDimension(next_sites), right}), connector};
}
struct CircuitTopology {
  std::vector<std::size_t> order;
  std::vector<Widths> partitions;
  std::vector<std::pair<Widths, Widths>> transitions;
};
inline std::vector<std::size_t> FlattenBlocks(const std::vector<std::vector<std::size_t>>& blocks) {
  std::vector<std::size_t> out;
  for (const auto& block : blocks) out.insert(out.end(), block.begin(), block.end());
  return out;
}
inline Widths PartitionWidths(const std::vector<std::vector<std::size_t>>& blocks) {
  Widths out;
  for (const auto& block : blocks) {
    if (block.empty()) throw local::LocalInputError("empty physical block");
    out.push_back(block.size());
  }
  return out;
}
inline CircuitTopology ReadCircuitTopology(const app::SamJobRequest& job) {
  CircuitTopology out;
  if (!job.dynamic_partition_schedule) {
    std::vector<std::vector<std::size_t>> blocks;
    for (const auto& b : job.partition_document.at("blocks"))
      blocks.push_back(b.at("physical_site_ids").get<std::vector<std::size_t>>());
    out.order = FlattenBlocks(blocks); out.partitions.push_back(PartitionWidths(blocks));
    return out;
  }
  const auto& schedule = *job.dynamic_partition_schedule;
  if (schedule.candidates.empty()) throw local::LocalInputError("dynamic partition candidates are empty");
  out.order = schedule.candidates.front().site_order;
  for (const auto& candidate : schedule.candidates) {
    if (candidate.site_order != out.order || FlattenBlocks(candidate.ordered_blocks) != out.order)
      throw local::LocalInputError("partition candidates disagree on physical basis order");
    out.partitions.push_back(PartitionWidths(candidate.ordered_blocks));
  }
  std::set<std::pair<std::size_t,std::size_t>> seen;
  for (std::size_t i = 1; i < schedule.layers.size(); ++i) {
    const auto before = schedule.layers[i-1].candidate_index, after = schedule.layers[i].candidate_index;
    if (before != after && seen.emplace(before,after).second)
      out.transitions.emplace_back(out.partitions.at(before),out.partitions.at(after));
  }
  return out;
}
inline void ValidateCircuitOperationModel(const app::SamJobRequest& job) {
  if(job.dynamic_partition_schedule) return;
  std::map<std::size_t,std::size_t> owners;
  std::size_t block_index=0;
  for(const auto& block:job.partition_document.at("blocks")) {
    for(const auto site:block.at("physical_site_ids").get<std::vector<std::size_t>>()) owners.emplace(site,block_index);
    ++block_index;
  }
  for(const auto& layer:job.circuit.layers) for(const auto& gate:layer.fused_two_site_gates) {
    if(gate.source_matrix==sam::MakeIdentity4()) continue;
    if(owners.at(gate.sites.first)!=owners.at(gate.sites.second))
      throw local::LocalInputError("fixed-partition cross-block resource model is incomplete: QR/LQ, fold and transfer phases require explicit sizing; use a validated dynamic partition schedule");
  }
}
}  // namespace sam::planning
#endif
