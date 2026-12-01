#include "distributed/distributed_product_state_bootstrap.h"
#include "contracts/json_no_allocation_teardown.h"

#include "distributed/tensor_shard.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace sam::distributed {
#ifdef SAM_FACTOR_BOOTSTRAP_TEST_FAULTS
namespace detail {void FactorBootstrapTestAllocationBoundary(std::size_t);}
#endif
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kPayloadFnvOffset =
    UINT64_C(14695981039346656037);

void HashByte(std::uint64_t *hash, std::uint8_t value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashWord(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<std::uint8_t>((value >> shift) & UINT64_C(0xff)));
  }
}

void HashString(std::uint64_t *hash, std::string_view value) noexcept {
  HashWord(hash, value.size());
  for (const unsigned char byte : value) {
    HashByte(hash, byte);
  }
}

void HashPayloadDouble(std::uint64_t *hash, double value) noexcept {
  static_assert(sizeof(double) == sizeof(std::uint64_t),
                "complex128 checksum requires binary64 storage");
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  HashWord(hash, bits);
}

void HashPartitionBlocks(
    std::uint64_t *hash,
    const std::vector<DistributedPartitionBlockInput> &blocks) noexcept {
  HashWord(hash, blocks.size());
  for (const auto &block : blocks) {
    HashWord(hash, block.block_id);
    HashWord(hash, block.physical_site_ids.size());
    for (const std::size_t site : block.physical_site_ids) {
      HashWord(hash, site);
    }
  }
}

std::size_t BlockDimension(
    const DistributedPartitionBlockInput &block) {
  return sam::local::CheckedPowerOfTwo(block.physical_site_ids.size());
}

void ValidatePartition(
    const CircuitIR &circuit,
    const DistributedPartitionIdentityInput &partition) {
  if (partition.partition_generation != 0 ||
      partition.source_circuit_fingerprint != circuit.fingerprint ||
      partition.ordered_blocks.empty()) {
    throw sam::local::LocalInputError(
        "distributed product partition identity is invalid");
  }
  const std::uint64_t expected =
      ComputeDistributedBootstrapPartitionFingerprint(
          circuit.fingerprint, partition.partition_generation,
          partition.ordered_blocks);
  if (partition.partition_fingerprint != expected) {
    throw sam::local::LocalInputError(
        "distributed product partition fingerprint is stale");
  }

  std::vector<bool> covered(circuit.num_sites, false);
  std::size_t previous_block_id = 0;
  bool have_previous = false;
  for (const auto &block : partition.ordered_blocks) {
    if (block.physical_site_ids.empty() ||
        (have_previous && block.block_id <= previous_block_id)) {
      throw sam::local::LocalInputError(
          "distributed product partition order is not canonical");
    }
    BlockDimension(block);
    for (const std::size_t site : block.physical_site_ids) {
      if (site >= circuit.num_sites || covered[site]) {
        throw sam::local::LocalInputError(
            "distributed product partition site ownership is invalid");
      }
      covered[site] = true;
    }
    previous_block_id = block.block_id;
    have_previous = true;
  }
  if (std::find(covered.begin(), covered.end(), false) != covered.end()) {
    throw sam::local::LocalInputError(
        "distributed product partition must cover every site");
  }
}

std::vector<DistributedProductShardAssignment> ValidateAndCanonicalizePlan(
    const DistributedPartitionIdentityInput &partition,
    const DistributedProductStateBootstrapPlan &plan,
    std::size_t runtime_rank) {
  const std::size_t world_size = plan.runtime_to_logical_rank.size();
  if (world_size == 0 || runtime_rank >= world_size ||
      plan.process_group_id.empty() || plan.shards.empty() ||
      plan.shards.size() > kMaxLogicalTensorShards) {
    throw sam::local::LocalInputError(
        "distributed product bootstrap plan identity is invalid");
  }
  std::vector<bool> logical_seen(world_size, false);
  for (const std::size_t logical_rank : plan.runtime_to_logical_rank) {
    if (logical_rank >= world_size || logical_seen[logical_rank]) {
      throw sam::local::LocalInputError(
          "runtime-to-logical rank order must be a permutation");
    }
    logical_seen[logical_rank] = true;
  }

  std::vector<DistributedProductShardAssignment> shards = plan.shards;
  std::sort(shards.begin(), shards.end(), [](const auto &left,
                                             const auto &right) {
    if (left.block_id != right.block_id) {
      return left.block_id < right.block_id;
    }
    if (left.basis_begin != right.basis_begin) {
      return left.basis_begin < right.basis_begin;
    }
    return left.shard_id < right.shard_id;
  });
  std::unordered_set<std::size_t> shard_ids;
  shard_ids.reserve(shards.size());
  std::size_t shard_cursor = 0;
  for (const auto &block : partition.ordered_blocks) {
    const std::size_t dimension = BlockDimension(block);
    std::size_t expected_begin = 0;
    while (shard_cursor < shards.size() &&
           shards[shard_cursor].block_id == block.block_id) {
      const auto &shard = shards[shard_cursor];
      if (shard.basis_count == 0 || shard.basis_begin != expected_begin ||
          shard.basis_count > dimension - expected_begin ||
          shard.owner_logical_rank >= world_size ||
          !shard_ids.insert(shard.shard_id).second) {
        throw sam::local::LocalInputError(
            "distributed product shard coverage is invalid");
      }
      expected_begin += shard.basis_count;
      ++shard_cursor;
    }
    if (expected_begin != dimension) {
      throw sam::local::LocalInputError(
          "distributed product shards must cover every block exactly");
    }
  }
  if (shard_cursor != shards.size()) {
    throw sam::local::LocalInputError(
        "distributed product shard references an unknown block");
  }
  return shards;
}

std::size_t ProductBasis(const CircuitIR &circuit,
                         const DistributedPartitionBlockInput &block) {
  std::size_t basis = 0;
  for (std::size_t local = 0; local < block.physical_site_ids.size(); ++local) {
    if (circuit.initial_bitstring.at(block.physical_site_ids[local]) == '1') {
      basis |= std::size_t{1} << local;
    }
  }
  return basis;
}

std::vector<sam::Complex> ShardPayload(std::size_t basis,
                                       std::size_t begin,
                                       std::size_t count) {
  std::vector<sam::Complex> payload(count, sam::Complex{0.0, 0.0});
  if (basis >= begin && basis - begin < count) {
    payload[basis - begin] = sam::Complex{1.0, 0.0};
  }
  return payload;
}

std::uint64_t PowerModulo64(std::uint64_t base,
                            std::size_t exponent) noexcept {
  std::uint64_t result = 1;
  while (exponent != 0) {
    if ((exponent & std::size_t{1}) != 0) {
      result *= base;
    }
    base *= base;
    exponent >>= 1;
  }
  return result;
}

void AdvanceZeroComplexes(std::uint64_t *hash,
                          std::size_t count) noexcept {
  const std::uint64_t one_zero_complex = PowerModulo64(kFnvPrime, 16);
  *hash *= PowerModulo64(one_zero_complex, count);
}

std::uint64_t ProductShardChecksum(std::size_t basis, std::size_t begin,
                                   std::size_t count) noexcept {
  std::uint64_t hash = kPayloadFnvOffset;
  if (basis < begin || basis - begin >= count) {
    AdvanceZeroComplexes(&hash, count);
    return hash;
  }
  const std::size_t local_basis = basis - begin;
  AdvanceZeroComplexes(&hash, local_basis);
  HashPayloadDouble(&hash, 1.0);
  hash *= PowerModulo64(kFnvPrime, 8);  // Imaginary component is zero.
  AdvanceZeroComplexes(&hash, count - local_basis - 1);
  return hash;
}

std::uint64_t CanonicalStateIdentity(
    const CircuitIR &circuit,
    const DistributedPartitionIdentityInput &partition) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-product-state.v1");
  HashString(&hash, circuit.fingerprint);
  HashString(&hash, circuit.initial_bitstring);
  HashWord(&hash, partition.partition_fingerprint);
  HashWord(&hash, partition.partition_generation);
  HashPartitionBlocks(&hash, partition.ordered_blocks);
  return hash;
}

std::uint64_t ExecutionPlanFingerprint(
    std::uint64_t state_identity,
    const DistributedProductStateBootstrapPlan &plan,
    const std::vector<DistributedProductShardAssignment> &shards) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-product-bootstrap-plan.v1");
  HashWord(&hash, state_identity);
  HashString(&hash, plan.process_group_id);
  HashWord(&hash, plan.runtime_to_logical_rank.size());
  for (const std::size_t rank : plan.runtime_to_logical_rank) {
    HashWord(&hash, rank);
  }
  HashWord(&hash, shards.size());
  for (const auto &shard : shards) {
    HashWord(&hash, shard.shard_id);
    HashWord(&hash, shard.block_id);
    HashWord(&hash, shard.basis_begin);
    HashWord(&hash, shard.basis_count);
    HashWord(&hash, shard.owner_logical_rank);
  }
  return hash;
}

}  // namespace

std::uint64_t ComputeDistributedBootstrapPartitionFingerprint(
    const std::string &circuit_fingerprint,
    std::uint64_t partition_generation,
    const std::vector<DistributedPartitionBlockInput> &ordered_blocks) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.distributed-bootstrap-partition.v1");
  HashString(&hash, circuit_fingerprint);
  HashWord(&hash, partition_generation);
  HashPartitionBlocks(&hash, ordered_blocks);
  return hash;
}

DistributedProductStateBootstrapResult::
    DistributedProductStateBootstrapResult(
        DistributedBlockMps state, std::uint64_t canonical_state_identity,
        std::uint64_t execution_plan_fingerprint) noexcept
    : state_(std::move(state)),
      canonical_state_identity_(canonical_state_identity),
      execution_plan_fingerprint_(execution_plan_fingerprint) {}

const DistributedBlockMps &DistributedProductStateBootstrapResult::state()
    const noexcept {
  return state_;
}

DistributedBlockMps DistributedProductStateBootstrapResult::ReleaseState()
    && noexcept {
  return std::move(state_);
}

std::uint64_t
DistributedProductStateBootstrapResult::canonical_state_identity()
    const noexcept {
  return canonical_state_identity_;
}

std::uint64_t
DistributedProductStateBootstrapResult::execution_plan_fingerprint()
    const noexcept {
  return execution_plan_fingerprint_;
}

DistributedProductStateBootstrapResult BuildDistributedProductState(
    const CircuitIR &circuit, DistributedPartitionIdentityInput partition,
    const DistributedProductStateBootstrapPlan &plan,
    std::size_t runtime_rank,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger) {
  CircuitIR authenticated;
  sam::ScopedOwnedJsonTeardown authenticated_cleanup(authenticated.provenance);
  try {
    authenticated = ValidateCircuitIRObject(circuit);
  } catch (const std::invalid_argument &error) {
    throw sam::local::LocalInputError(error.what());
  }
#ifdef SAM_FACTOR_BOOTSTRAP_TEST_FAULTS
  detail::FactorBootstrapTestAllocationBoundary(1);
#endif
  if (ledger == nullptr) {
    throw sam::local::LocalInputError(
        "distributed product bootstrap requires a memory ledger");
  }
  ValidatePartition(authenticated, partition);
  const auto shards =
      ValidateAndCanonicalizePlan(partition, plan, runtime_rank);
  const std::size_t logical_rank =
      plan.runtime_to_logical_rank.at(runtime_rank);
  const std::size_t world_size = plan.runtime_to_logical_rank.size();

  std::vector<LogicalTensorShard> manifest;
  std::vector<LocalTensorShardInput> local_payloads;
  manifest.reserve(shards.size());
  for (const auto &assignment : shards) {
    const auto found = std::find_if(
        partition.ordered_blocks.begin(), partition.ordered_blocks.end(),
        [&assignment](const auto &block) {
          return block.block_id == assignment.block_id;
        });
    const std::size_t basis = ProductBasis(authenticated, *found);
    const std::uint64_t checksum = ProductShardChecksum(
        basis, assignment.basis_begin, assignment.basis_count);
    const auto shape = BuildTensorShape(
        {1, BlockDimension(*found), 1},
        DistributedScalarType::kComplex128);
    const auto range = BuildTensorIndexRange(
        shape, {0, assignment.basis_begin, 0},
        {1, assignment.basis_count, 1});
    const LogicalTensorShard logical =
        BuildLogicalTensorShard(LogicalTensorShardInput{
        assignment.shard_id, assignment.block_id, 0, shape, range,
        plan.process_group_id, assignment.owner_logical_rank,
        checksum});
    manifest.push_back(logical);
    if (assignment.owner_logical_rank == logical_rank) {
      auto payload = ShardPayload(basis, assignment.basis_begin,
                                  assignment.basis_count);
      if (ComputeComplex128Checksum(payload) != checksum) {
        throw sam::local::InternalFault(
            "distributed product sparse checksum is inconsistent");
      }
      local_payloads.push_back(
          LocalTensorShardInput{assignment.shard_id, std::move(payload)});
    }
  }

  std::vector<DistributedSchmidtBondInput> bonds;
  bonds.reserve(partition.ordered_blocks.size() - 1);
  for (std::size_t index = 1; index < partition.ordered_blocks.size(); ++index) {
    bonds.push_back(DistributedSchmidtBondInput{
        partition.ordered_blocks[index - 1].block_id,
        partition.ordered_blocks[index].block_id,
        {1.0}});
  }
  const std::uint64_t state_identity =
      CanonicalStateIdentity(authenticated, partition);
  const std::uint64_t plan_fingerprint =
      ExecutionPlanFingerprint(state_identity, plan, shards);
  auto state = DistributedBlockMps::CreateFormal(
      std::move(partition), 0, logical_rank, world_size, std::move(manifest),
      std::move(local_payloads), std::move(bonds), ledger);
  return DistributedProductStateBootstrapResult(
      std::move(state), state_identity, plan_fingerprint);
}

}  // namespace sam::distributed
