#include "distributed/process_group_placement.h"

#include "local/local_errors.h"

#include <algorithm>
#include <utility>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint8_t value, std::uint64_t *hash) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    HashByte(static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)),
             hash);
  }
}

void HashSize(std::size_t value, std::uint64_t *hash) noexcept {
  HashU64(static_cast<std::uint64_t>(value), hash);
}

void HashString(const std::string &value, std::uint64_t *hash) noexcept {
  HashSize(value.size(), hash);
  for (const unsigned char byte : value) HashByte(byte, hash);
}

}  // namespace

PlacedLogicalRank::PlacedLogicalRank(
    std::size_t logical_rank,
    sam::resource::ExclusiveRankAllocationInput allocation)
    : logical_rank_(logical_rank), allocation_(std::move(allocation)) {}

std::size_t PlacedLogicalRank::logical_rank() const noexcept {
  return logical_rank_;
}
std::size_t PlacedLogicalRank::world_rank() const noexcept {
  return allocation_.world_rank;
}
const std::string &PlacedLogicalRank::node_id() const noexcept {
  return allocation_.node_id;
}
std::size_t PlacedLogicalRank::numa_id() const noexcept {
  return allocation_.numa_id;
}
const std::vector<std::size_t> &PlacedLogicalRank::exclusive_cpu_ids()
    const noexcept {
  return allocation_.exclusive_cpu_ids;
}
std::size_t PlacedLogicalRank::hbm_quota_bytes() const noexcept {
  return allocation_.hbm_quota_bytes;
}
std::size_t PlacedLogicalRank::ddr_quota_bytes() const noexcept {
  return allocation_.ddr_quota_bytes;
}

ProcessGroupPlacement::ProcessGroupPlacement(
    std::string process_group_id, std::string inventory_version,
    std::uint64_t inventory_fingerprint, std::string allocation_version,
    std::vector<PlacedLogicalRank> ranks, std::uint64_t fingerprint)
    : process_group_id_(std::move(process_group_id)),
      inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocation_version_(std::move(allocation_version)),
      ranks_(std::move(ranks)),
      fingerprint_(fingerprint) {}

const std::string &ProcessGroupPlacement::process_group_id() const noexcept {
  return process_group_id_;
}
const std::string &ProcessGroupPlacement::inventory_version() const noexcept {
  return inventory_version_;
}
std::uint64_t ProcessGroupPlacement::inventory_fingerprint() const noexcept {
  return inventory_fingerprint_;
}
const std::string &ProcessGroupPlacement::allocation_version() const noexcept {
  return allocation_version_;
}
const std::vector<PlacedLogicalRank> &ProcessGroupPlacement::ranks()
    const noexcept {
  return ranks_;
}
std::uint64_t ProcessGroupPlacement::fingerprint() const noexcept {
  return fingerprint_;
}

ProcessGroupPlacement BuildProcessGroupPlacement(
    const sam::resource::ResourceInventory &inventory,
    const sam::resource::ExclusiveRankQuota &quota,
    ProcessGroupPlacementInput input) {
  if (input.process_group_id.empty() ||
      input.world_ranks_by_logical_rank.empty() ||
      quota.inventory_version() != inventory.version() ||
      quota.inventory_fingerprint() != inventory.fingerprint()) {
    throw sam::local::LocalInputError(
        "process-group placement does not match scheduler allocation");
  }
  std::vector<std::size_t> sorted = input.world_ranks_by_logical_rank;
  std::sort(sorted.begin(), sorted.end());
  if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
    throw sam::local::LocalInputError(
        "process-group world ranks must be unique");
  }

  std::vector<PlacedLogicalRank> placed;
  placed.reserve(input.world_ranks_by_logical_rank.size());
  for (std::size_t logical_rank = 0;
       logical_rank < input.world_ranks_by_logical_rank.size();
       ++logical_rank) {
    const std::size_t world_rank = input.world_ranks_by_logical_rank[logical_rank];
    const auto found = std::lower_bound(
        quota.allocations().begin(), quota.allocations().end(), world_rank,
        [](const auto &allocation, std::size_t rank) {
          return allocation.world_rank < rank;
        });
    if (found == quota.allocations().end() || found->world_rank != world_rank) {
      throw sam::local::LocalInputError(
          "process-group world rank is outside scheduler allocation");
    }
    placed.push_back(PlacedLogicalRank(logical_rank, *found));
  }

  std::uint64_t fingerprint = kFnvOffset;
  HashString("sam.process_group_placement.v1", &fingerprint);
  HashString(input.process_group_id, &fingerprint);
  HashString(inventory.version(), &fingerprint);
  HashU64(inventory.fingerprint(), &fingerprint);
  HashString(quota.allocation_version(), &fingerprint);
  HashSize(placed.size(), &fingerprint);
  for (const auto &rank : placed) {
    HashSize(rank.logical_rank(), &fingerprint);
    HashSize(rank.world_rank(), &fingerprint);
    HashString(rank.node_id(), &fingerprint);
    HashSize(rank.numa_id(), &fingerprint);
    HashSize(rank.exclusive_cpu_ids().size(), &fingerprint);
    for (const auto cpu : rank.exclusive_cpu_ids()) HashSize(cpu, &fingerprint);
    HashSize(rank.hbm_quota_bytes(), &fingerprint);
    HashSize(rank.ddr_quota_bytes(), &fingerprint);
  }
  return ProcessGroupPlacement(
      std::move(input.process_group_id), inventory.version(),
      inventory.fingerprint(), quota.allocation_version(), std::move(placed),
      fingerprint);
}

}  // namespace sam::distributed
