#include "resource/resource_inventory.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace sam::resource {
namespace {

constexpr std::uint64_t kFnvOffsetBasis = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

const char *SourceName(ResourceFactSource source) {
  switch (source) {
    case ResourceFactSource::kObserved:
      return "observed";
    case ResourceFactSource::kVersionedProfile:
      return "versioned-profile";
    case ResourceFactSource::kConservativeDefault:
      return "conservative-default";
  }
  throw sam::local::LocalInputError("unknown resource fact source");
}

void CheckBound(std::size_t size, std::size_t limit, const char *message) {
  if (size > limit) throw sam::local::ResourceLimit(message);
}

std::string CanonicalInventoryBytes(
    const std::string &version, ResourceFactSource source,
    const std::vector<NodeResourceCapacityInput> &nodes) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "schema=sam.resource.inventory.v1;\n";
  output << "version=" << version.size() << ':' << version << ";\n";
  output << "source=" << SourceName(source) << ";\n";
  output << "nodes=" << nodes.size() << ";\n";
  for (const auto &node : nodes) {
    output << "node=" << node.node_id.size() << ':' << node.node_id
           << ",hbm=" << node.hbm_bytes << ",ddr=" << node.ddr_bytes
           << ",cpus=" << node.physical_cpu_ids.size() << ':';
    for (std::size_t i = 0; i < node.physical_cpu_ids.size(); ++i) {
      if (i != 0) output << ',';
      output << node.physical_cpu_ids[i];
    }
    output << ";\n";
  }
  return output.str();
}

std::uint64_t Fnv1a64(const std::string &bytes) {
  std::uint64_t hash = kFnvOffsetBasis;
  for (const unsigned char byte : bytes) {
    hash ^= static_cast<std::uint64_t>(byte);
    hash *= kFnvPrime;
  }
  return hash;
}

const NodeResourceCapacityInput *FindNode(
    const ResourceInventory &inventory, const std::string &node_id) {
  const auto iterator = std::lower_bound(
      inventory.nodes().begin(), inventory.nodes().end(), node_id,
      [](const NodeResourceCapacityInput &node, const std::string &id) {
        return node.node_id < id;
      });
  if (iterator == inventory.nodes().end() || iterator->node_id != node_id) {
    return nullptr;
  }
  return &*iterator;
}

}  // namespace

ResourceInventory::ResourceInventory(
    std::string version, ResourceFactSource source, std::uint64_t fingerprint,
    std::vector<NodeResourceCapacityInput> nodes)
    : version_(std::move(version)),
      source_(source),
      fingerprint_(fingerprint),
      nodes_(std::move(nodes)) {}

const std::string &ResourceInventory::version() const noexcept {
  return version_;
}
ResourceFactSource ResourceInventory::source() const noexcept { return source_; }
std::uint64_t ResourceInventory::fingerprint() const noexcept {
  return fingerprint_;
}
const std::vector<NodeResourceCapacityInput> &ResourceInventory::nodes()
    const noexcept {
  return nodes_;
}
std::size_t ResourceInventory::node_count() const noexcept {
  return nodes_.size();
}

ResourceInventory BuildResourceInventory(
    std::string version, ResourceFactSource source,
    std::vector<NodeResourceCapacityInput> nodes) {
  if (version.empty() || nodes.empty()) {
    throw sam::local::LocalInputError(
        "resource inventory version and nodes must be non-empty");
  }
  SourceName(source);
  CheckBound(nodes.size(), kMaxResourceNodes,
             "resource inventory node count exceeds limit");
  for (auto &node : nodes) {
    if (node.node_id.empty() || node.physical_cpu_ids.empty() ||
        node.ddr_bytes == 0) {
      throw sam::local::LocalInputError("invalid resource node capacity");
    }
    CheckBound(node.physical_cpu_ids.size(), kMaxCpuIdsPerNode,
               "resource node CPU count exceeds limit");
    std::sort(node.physical_cpu_ids.begin(), node.physical_cpu_ids.end());
    if (std::adjacent_find(node.physical_cpu_ids.begin(),
                           node.physical_cpu_ids.end()) !=
        node.physical_cpu_ids.end()) {
      throw sam::local::LocalInputError("duplicate physical CPU in node");
    }
  }
  std::sort(nodes.begin(), nodes.end(),
            [](const auto &left, const auto &right) {
              return left.node_id < right.node_id;
            });
  for (std::size_t i = 1; i < nodes.size(); ++i) {
    if (nodes[i - 1].node_id == nodes[i].node_id) {
      throw sam::local::LocalInputError("duplicate resource node identifier");
    }
  }
  const auto fingerprint =
      Fnv1a64(CanonicalInventoryBytes(version, source, nodes));
  return ResourceInventory(std::move(version), source, fingerprint,
                           std::move(nodes));
}

ExclusiveRankQuota::ExclusiveRankQuota(
    std::string allocation_version, std::string inventory_version,
    std::uint64_t inventory_fingerprint,
    std::vector<ExclusiveRankAllocationInput> allocations)
    : allocation_version_(std::move(allocation_version)),
      inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocations_(std::move(allocations)) {}

const std::string &ExclusiveRankQuota::allocation_version() const noexcept {
  return allocation_version_;
}
const std::string &ExclusiveRankQuota::inventory_version() const noexcept {
  return inventory_version_;
}
std::uint64_t ExclusiveRankQuota::inventory_fingerprint() const noexcept {
  return inventory_fingerprint_;
}
const std::vector<ExclusiveRankAllocationInput> &
ExclusiveRankQuota::allocations() const noexcept {
  return allocations_;
}
std::size_t ExclusiveRankQuota::rank_count() const noexcept {
  return allocations_.size();
}

ExclusiveRankQuota BuildExclusiveRankQuota(
    const ResourceInventory &inventory, std::string allocation_version,
    std::vector<ExclusiveRankAllocationInput> allocations) {
  if (allocation_version.empty() || allocations.empty()) {
    throw sam::local::LocalInputError(
        "allocation version and ranks must be non-empty");
  }
  CheckBound(allocations.size(), kMaxExclusiveRanks,
             "exclusive rank count exceeds limit");
  std::sort(allocations.begin(), allocations.end(),
            [](const auto &left, const auto &right) {
              return left.world_rank < right.world_rank;
            });
  std::map<std::string, std::set<std::size_t>> owned_cpus_by_node;
  std::map<std::string, std::pair<std::size_t, std::size_t>>
      quota_totals_by_node;
  for (std::size_t i = 0; i < allocations.size(); ++i) {
    auto &allocation = allocations[i];
    if (allocation.world_rank != i || allocation.node_id.empty() ||
        allocation.exclusive_cpu_ids.empty() ||
        allocation.ddr_quota_bytes == 0) {
      throw sam::local::LocalInputError("invalid exclusive rank allocation");
    }
    CheckBound(allocation.exclusive_cpu_ids.size(), kMaxCpuIdsPerNode,
               "exclusive rank CPU count exceeds limit");
    const auto *node = FindNode(inventory, allocation.node_id);
    if (node == nullptr) {
      throw sam::local::LocalInputError("exclusive rank references unknown node");
    }
    std::sort(allocation.exclusive_cpu_ids.begin(),
              allocation.exclusive_cpu_ids.end());
    if (std::adjacent_find(allocation.exclusive_cpu_ids.begin(),
                           allocation.exclusive_cpu_ids.end()) !=
        allocation.exclusive_cpu_ids.end()) {
      throw sam::local::LocalInputError("duplicate CPU within exclusive rank");
    }
    for (const auto cpu : allocation.exclusive_cpu_ids) {
      if (!std::binary_search(node->physical_cpu_ids.begin(),
                              node->physical_cpu_ids.end(), cpu)) {
        throw sam::local::LocalInputError(
            "exclusive rank CPU is outside owning node");
      }
      if (!owned_cpus_by_node[allocation.node_id].insert(cpu).second) {
        throw sam::local::LocalInputError(
            "physical CPU is assigned to more than one rank on a node");
      }
    }

    auto &totals = quota_totals_by_node[allocation.node_id];
    totals.first = sam::local::CheckedAdd(
        {totals.first, allocation.hbm_quota_bytes});
    totals.second = sam::local::CheckedAdd(
        {totals.second, allocation.ddr_quota_bytes});
    if (totals.first > node->hbm_bytes || totals.second > node->ddr_bytes) {
      throw sam::local::LocalInputError(
          "exclusive rank quotas exceed owning-node capacity");
    }
  }
  return ExclusiveRankQuota(std::move(allocation_version), inventory.version(),
                            inventory.fingerprint(), std::move(allocations));
}

ResourceEnvelope::ResourceEnvelope(
    std::string inventory_version, std::uint64_t inventory_fingerprint,
    std::string allocation_version, std::size_t active_rank_cap,
    std::size_t exclusive_physical_cores_per_rank,
    std::size_t compute_thread_cap, std::size_t blas_thread_cap,
    std::size_t progress_threads, std::size_t hbm_bytes_per_rank,
    std::size_t ddr_bytes_per_rank,
    std::optional<std::array<std::size_t, 2>> process_grid)
    : inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocation_version_(std::move(allocation_version)),
      active_rank_cap_(active_rank_cap),
      exclusive_physical_cores_per_rank_(exclusive_physical_cores_per_rank),
      compute_thread_cap_(compute_thread_cap),
      blas_thread_cap_(blas_thread_cap),
      progress_threads_(progress_threads),
      hbm_bytes_per_rank_(hbm_bytes_per_rank),
      ddr_bytes_per_rank_(ddr_bytes_per_rank),
      process_grid_(process_grid) {}

const std::string &ResourceEnvelope::inventory_version() const noexcept {
  return inventory_version_;
}
std::uint64_t ResourceEnvelope::inventory_fingerprint() const noexcept {
  return inventory_fingerprint_;
}
const std::string &ResourceEnvelope::allocation_version() const noexcept {
  return allocation_version_;
}
std::size_t ResourceEnvelope::active_rank_cap() const noexcept {
  return active_rank_cap_;
}
std::size_t ResourceEnvelope::exclusive_physical_cores_per_rank() const noexcept {
  return exclusive_physical_cores_per_rank_;
}
std::size_t ResourceEnvelope::compute_thread_cap() const noexcept {
  return compute_thread_cap_;
}
std::size_t ResourceEnvelope::blas_thread_cap() const noexcept {
  return blas_thread_cap_;
}
std::size_t ResourceEnvelope::progress_threads() const noexcept {
  return progress_threads_;
}
std::size_t ResourceEnvelope::hbm_bytes_per_rank() const noexcept {
  return hbm_bytes_per_rank_;
}
std::size_t ResourceEnvelope::ddr_bytes_per_rank() const noexcept {
  return ddr_bytes_per_rank_;
}
std::optional<std::array<std::size_t, 2>> ResourceEnvelope::process_grid()
    const noexcept {
  return process_grid_;
}

ResourceEnvelope ResolveResourceEnvelope(
    const ResourceInventory &inventory,
    const ExclusiveRankQuota &exclusive_quota, const ResourceCaps &caps) {
  if (exclusive_quota.inventory_version() != inventory.version() ||
      exclusive_quota.inventory_fingerprint() != inventory.fingerprint()) {
    throw sam::local::LocalInputError(
        "exclusive quota is bound to a different resource inventory");
  }
  if (caps.expected_nodes.has_value() &&
      *caps.expected_nodes != inventory.node_count()) {
    throw sam::local::LocalInputError(
        "resource inventory node-count expectation does not match");
  }
  if (caps.expected_world_ranks.has_value() &&
      *caps.expected_world_ranks != exclusive_quota.rank_count()) {
    throw sam::local::LocalInputError(
        "exclusive world-rank expectation does not match");
  }
  if (!caps.expected_ranks_by_node.empty()) {
    CheckBound(caps.expected_ranks_by_node.size(), kMaxResourceNodes,
               "rank-by-node expectation count exceeds limit");
    auto expectations = caps.expected_ranks_by_node;
    std::sort(expectations.begin(), expectations.end(),
              [](const auto &left, const auto &right) {
                return left.node_id < right.node_id;
              });
    if (expectations.size() != inventory.node_count()) {
      throw sam::local::LocalInputError(
          "rank-by-node expectations do not cover every inventory node");
    }
    std::map<std::string, std::size_t> actual_ranks_by_node;
    for (const auto &allocation : exclusive_quota.allocations()) {
      ++actual_ranks_by_node[allocation.node_id];
    }
    for (std::size_t i = 0; i < expectations.size(); ++i) {
      const auto &expectation = expectations[i];
      if (expectation.node_id.empty() || expectation.ranks == 0 ||
          FindNode(inventory, expectation.node_id) == nullptr) {
        throw sam::local::LocalInputError(
            "invalid rank-by-node expectation");
      }
      if (i != 0 && expectations[i - 1].node_id == expectation.node_id) {
        throw sam::local::LocalInputError(
            "duplicate rank-by-node expectation");
      }
      const auto actual = actual_ranks_by_node.find(expectation.node_id);
      if (actual == actual_ranks_by_node.end() ||
          actual->second != expectation.ranks) {
        throw sam::local::LocalInputError(
            "rank-by-node expectation does not match allocation");
      }
    }
  }

  if (caps.max_active_ranks.has_value() && *caps.max_active_ranks == 0) {
    throw sam::local::LocalInputError("maximum active ranks must be positive");
  }
  if (caps.max_compute_threads_per_rank.has_value() &&
      *caps.max_compute_threads_per_rank == 0) {
    throw sam::local::LocalInputError(
        "maximum compute threads per rank must be positive");
  }
  if (caps.max_blas_threads.has_value() && *caps.max_blas_threads == 0) {
    throw sam::local::LocalInputError("maximum BLAS threads must be positive");
  }
  if (caps.ddr_bytes_per_rank.has_value() &&
      *caps.ddr_bytes_per_rank == 0) {
    throw sam::local::LocalInputError("DDR byte cap must be positive");
  }

  std::size_t active_ranks = exclusive_quota.rank_count();
  if (caps.max_active_ranks.has_value()) {
    active_ranks = std::min(active_ranks, *caps.max_active_ranks);
  }
  std::size_t cores = std::numeric_limits<std::size_t>::max();
  std::size_t hbm = std::numeric_limits<std::size_t>::max();
  std::size_t ddr = std::numeric_limits<std::size_t>::max();
  for (const auto &rank : exclusive_quota.allocations()) {
    cores = std::min(cores, rank.exclusive_cpu_ids.size());
    hbm = std::min(hbm, rank.hbm_quota_bytes);
    ddr = std::min(ddr, rank.ddr_quota_bytes);
  }
  if (caps.progress_threads >= cores) {
    throw sam::local::LocalInputError("progress threads consume rank CPUs");
  }
  std::size_t compute = cores - caps.progress_threads;
  if (caps.max_compute_threads_per_rank.has_value()) {
    compute = std::min(compute, *caps.max_compute_threads_per_rank);
  }
  std::size_t blas = compute;
  if (caps.max_blas_threads.has_value()) {
    blas = std::min(blas, *caps.max_blas_threads);
  }
  if (caps.hbm_bytes_per_rank.has_value()) {
    hbm = std::min(hbm, *caps.hbm_bytes_per_rank);
  }
  if (caps.ddr_bytes_per_rank.has_value()) {
    ddr = std::min(ddr, *caps.ddr_bytes_per_rank);
  }
  if (caps.process_grid.has_value()) {
    const auto rows = (*caps.process_grid)[0];
    const auto columns = (*caps.process_grid)[1];
    if (rows == 0 || columns == 0) {
      throw sam::local::LocalInputError(
          "process-grid dimensions must be positive");
    }
    const auto grid_ranks = sam::local::CheckedMultiply({rows, columns});
    if (grid_ranks > active_ranks) {
      throw sam::local::LocalInputError(
          "process-grid rank count exceeds active-rank cap");
    }
  }
  return ResourceEnvelope(
      inventory.version(), inventory.fingerprint(),
      exclusive_quota.allocation_version(), active_ranks, cores, compute, blas,
      caps.progress_threads, hbm, ddr, caps.process_grid);
}

std::string DescribeResourceInventory(const ResourceInventory &inventory) {
  return CanonicalInventoryBytes(inventory.version(), inventory.source(),
                                 inventory.nodes());
}

std::string DescribeExclusiveRankQuota(const ExclusiveRankQuota &quota) {
  std::ostringstream output;
  output.imbue(std::locale::classic());
  output << "allocation=" << quota.allocation_version().size() << ':'
         << quota.allocation_version() << ";\n";
  output << "inventory=" << quota.inventory_version().size() << ':'
         << quota.inventory_version() << ";\n";
  output << "fingerprint=" << std::hex << std::setfill('0') << std::setw(16)
         << quota.inventory_fingerprint() << std::dec << ";\n";
  output << "ranks=" << quota.rank_count() << ";\n";
  for (const auto &rank : quota.allocations()) {
    output << "rank=" << rank.world_rank << ",node=" << rank.node_id.size()
           << ':' << rank.node_id << ",numa=" << rank.numa_id
           << ",hbm=" << rank.hbm_quota_bytes
           << ",ddr=" << rank.ddr_quota_bytes << ",cpus="
           << rank.exclusive_cpu_ids.size() << ':';
    for (std::size_t i = 0; i < rank.exclusive_cpu_ids.size(); ++i) {
      if (i != 0) output << ',';
      output << rank.exclusive_cpu_ids[i];
    }
    output << ";\n";
  }
  return output.str();
}

}  // namespace sam::resource
