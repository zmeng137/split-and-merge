#include "measurement/born_sampling.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstring>
#include <limits>
#include <random>
#include <map>
#include <unordered_map>

namespace sam::measurement {
namespace {

constexpr std::uint64_t kSamplingEvent = UINT64_C(0x5354414745375301);
constexpr std::uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kGolden = UINT64_C(0x9e3779b97f4a7c15);
constexpr std::uint64_t kBlockSalt = UINT64_C(0xd1b54a32d192ed03);

void HashU64(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash = (*hash ^ ((value >> shift) & UINT64_C(0xff))) * kFnvPrime;
  }
}

std::uint64_t RequestFingerprint(const std::size_t shots,
                                 const std::uint64_t seed) noexcept {
  std::uint64_t result = kFnvOffset;
  HashU64(&result, shots);
  HashU64(&result, seed);
  return result;
}

std::uint64_t SplitMix64(std::uint64_t value) noexcept {
  value += kGolden;
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

double CounterUniform(const std::uint64_t seed,
                      const std::uint64_t request_fingerprint,
                      const std::size_t shot,
                      const std::size_t block) noexcept {
  std::uint64_t counter = seed ^ request_fingerprint;
  counter ^= kGolden * (static_cast<std::uint64_t>(shot) + 1);
  counter ^= kBlockSalt * (static_cast<std::uint64_t>(block) + 1);
  const std::uint64_t random = SplitMix64(counter);
  return static_cast<double>(random >> 11) * 0x1.0p-53;
}

std::uint64_t GenerateSeed() {
  std::random_device device;
  const std::uint64_t high = static_cast<std::uint64_t>(device());
  const std::uint64_t low = static_cast<std::uint64_t>(device());
  return (high << 32) ^ low;
}

distributed::CollectiveOperationKey SamplingKey(
    const distributed::CollectiveTransport &transport,
    const std::uint64_t request_fingerprint, const std::uint64_t phase) {
  return distributed::BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), request_fingerprint,
       kSamplingEvent, phase, 0});
}

template <typename Function>
void RunSamplingAgreedLocal(distributed::CollectiveTransport &transport,
                            const std::uint64_t fingerprint,
                            std::uint64_t *phase, Function function) {
  const auto key = SamplingKey(transport, fingerprint, (*phase)++);
  auto status = distributed::NoDistributedFailure();
  try { function(); }
  catch (const std::bad_alloc &) {
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kResource, transport.logical_rank(),
        key.event_id(), key.phase_ordinal());
  } catch (const local::ResourceLimit &) {
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kResource, transport.logical_rank(),
        key.event_id(), key.phase_ordinal());
  } catch (const local::LocalInputError &) {
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kShape, transport.logical_rank(),
        key.event_id(), key.phase_ordinal());
  } catch (const local::NumericalFailure &) {
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kNonFinite, transport.logical_rank(),
        key.event_id(), key.phase_ordinal());
  } catch (...) {
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kBackend, transport.logical_rank(),
        key.event_id(), key.phase_ordinal());
  }
  const auto agreed = transport.Agree(key, status);
  if (!agreed.ok()) {
    if (agreed.code() == distributed::DistributedFailureCode::kResource)
      throw local::ResourceLimit("sampling allocation failed on a rank");
    if (agreed.code() == distributed::DistributedFailureCode::kShape)
      throw local::LocalInputError("sampling local input is invalid");
    if (agreed.code() == distributed::DistributedFailureCode::kNonFinite)
      throw local::NumericalFailure("sampling conditional distribution is invalid");
    throw local::InternalFault("sampling local work failed on a rank");
  }
}

std::uint64_t BroadcastRootWord(distributed::CollectiveTransport &transport,
                                const std::uint64_t request_fingerprint,
                                std::uint64_t *phase,
                                const std::uint64_t root_value) {
  distributed::FixedMetadataWords local;
  RunSamplingAgreedLocal(transport, request_fingerprint, phase, [&] {
    local = {transport.logical_rank() == 0 ? root_value : UINT64_C(0)};
  });
  const auto gathered = transport.ExchangeFixedWords(
      SamplingKey(transport, request_fingerprint, (*phase)++), local, 1);
  if (gathered.size() != transport.logical_size()) {
    throw local::InternalFault(
        "sampling metadata broadcast returned the wrong size");
  }
  return gathered.front();
}

void BroadcastChoices(distributed::CollectiveTransport &transport,
                       const distributed::CollectiveOperationKey &key,
                       const std::size_t owner,
                       distributed::FixedMetadataWords &choices) {
  if (transport.supports_direct_fixed_word_broadcast()) {
    transport.BroadcastFixedWords(key, owner, choices);
    return;
  }
  // Compatibility for existing adapters. SamplingWorkspaceBytes already
  // admits logical_size * batch_size metadata words for this bounded fallback.
  const auto expected = distributed::ValidateFixedMetadataWordCounts(
      choices.size(), choices.size(), transport.logical_size());
  const auto gathered = transport.ExchangeFixedWords(key, choices, choices.size());
  if (owner >= transport.logical_size() || gathered.size() != expected)
    throw local::InternalFault("sampling choice exchange returned the wrong shape");
  std::copy_n(gathered.begin() + owner * choices.size(), choices.size(),
              choices.begin());
}

// Weights have already been checked and roundoff-clamped by their owner.
std::size_t Draw(const sam::Complex *weights, const std::size_t count,
                 const double uniform) {
  double total = 0.0;
  for (std::size_t i = 0; i < count; ++i) total += weights[i].real();
  if (!std::isfinite(total) || total <= 0.0) {
    throw local::NumericalFailure(
        "sampling conditional distribution has zero mass");
  }
  const double threshold = uniform * total;
  double cumulative = 0.0;
  for (std::size_t index = 0; index < count; ++index) {
    cumulative += weights[index].real();
    if (threshold < cumulative || index + 1 == count) return index;
  }
  throw local::InternalFault("sampling draw did not select a candidate");
}

std::uint64_t ExecutionFingerprint(
    const SamplingExecutionPlan &plan,
    const std::vector<std::size_t> &observed_threads) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashU64(&hash, UINT64_C(0x73616d706c657631));
  HashU64(&hash, plan.plan_fingerprint);
  HashU64(&hash, observed_threads.size());
  for (std::size_t rank = 0; rank < observed_threads.size(); ++rank) {
    HashU64(&hash, rank);
    HashU64(&hash, observed_threads[rank]);
  }
  return hash;
}

void RecordObservedThreads(const SamplingExecutionPlan &plan,
                           const std::size_t logical_rank,
                           const std::size_t observed,
                           std::size_t *local_observed,
                           std::uint64_t *local_failure) noexcept {
  if (observed == 0) return;
  const auto planned = plan.planned_threads_per_rank[logical_rank];
  if (observed > planned) {
    *local_failure = std::max(*local_failure, UINT64_C(2));
  }
  if (plan.distributed_numerical_backend) {
    // Small panels may use fewer packing workers than the admitted library
    // thread ceiling. This is an observed packing maximum, not a BLAS count.
    *local_observed = std::max(*local_observed, observed);
    return;
  }
  if (plan.request.threads_per_rank.kind ==
          SamplingParallelValueKind::kExplicit &&
      observed != planned) {
    *local_failure = std::max(*local_failure, UINT64_C(1));
  }
  if (*local_observed != 0 && *local_observed != observed) {
    *local_failure = std::max(*local_failure, UINT64_C(2));
  }
  if (*local_observed == 0) *local_observed = observed;
}

}  // namespace

SamplingResult SampleBorn(const SamplingRequest &request,
                          DistributedTransfer &transfer,
                          distributed::CollectiveTransport &transport) {
  const SamplingRankCapacity compatible_capacity{
      1, std::numeric_limits<std::size_t>::max(), false};
  SamplingRuntimeRequest runtime{};
  std::uint64_t phase = std::numeric_limits<std::uint64_t>::max();
  RunSamplingAgreedLocal(transport, request.shots, &phase, [&] {
    runtime = {LegacySerialSamplingParallelism(),
        std::vector<SamplingRankCapacity>(transport.logical_size(),
                                         compatible_capacity)};
  });
  return SampleBorn(request, runtime, transfer, transport);
}

SamplingResult SampleBorn(const SamplingRequest &request,
                          const SamplingRuntimeRequest &runtime,
                          DistributedTransfer &transfer,
                          distributed::CollectiveTransport &transport) {
  if (request.shots == 0 || transfer.bit_order_site_ids().empty() ||
      transport.logical_size() == 0) {
    throw local::LocalInputError("sampling request/runtime is invalid");
  }
  std::uint64_t phase = 0;
  std::uint64_t root_seed = 0;
  RunSamplingAgreedLocal(transport, request.shots, &phase, [&] {
    if (transport.logical_rank() == 0)
      root_seed = request.seed.has_value() ? *request.seed : GenerateSeed();
  });
  const std::uint64_t seed =
      BroadcastRootWord(transport, request.shots, &phase, root_seed);
  const std::uint64_t request_fingerprint =
      RequestFingerprint(request.shots, seed);
  transfer.OwnedRightEnvironments();
  SamplingWorkspaceProfile workspace_profile{};
  RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
    workspace_profile=transfer.sampling_workspace_profile();
  });
  std::vector<SamplingRankCapacity> live_capacities;
  if(workspace_profile.distributed_numerical_backend)
    live_capacities=transfer.RefreshSamplingCapacities(runtime.rank_capacities,
        runtime.parallelism.batch_size.kind==SamplingParallelValueKind::kExplicit ?
            std::min(request.shots,runtime.parallelism.batch_size.explicit_value):1);
  SamplingExecutionPlan plan{};
  RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
    plan = PlanSamplingExecution(runtime.parallelism, request.shots,
        workspace_profile, workspace_profile.distributed_numerical_backend ?
            live_capacities:runtime.rank_capacities);
  });
  const auto logical_rank = transport.logical_rank();
  if (logical_rank >= plan.planned_threads_per_rank.size() ||
      logical_rank >= plan.workspace_bytes_per_rank.size()) {
    throw local::InternalFault("sampling plan omits the local rank");
  }
  auto sampling_workspace = transfer.ReserveSamplingWorkspace(
      plan.workspace_bytes_per_rank[logical_rank]);
  static_cast<void>(sampling_workspace);
  const auto local_threads = plan.planned_threads_per_rank[logical_rank];

  std::unordered_map<std::size_t, std::size_t> bit_positions;
  SamplingResult result{};
  RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
  for (std::size_t position = 0;
       position < transfer.bit_order_site_ids().size(); ++position) {
    bit_positions.emplace(transfer.bit_order_site_ids()[position], position);
  }

  result = {
      seed,
      std::string(kSamplingRngVersion),
      {},
      {plan, std::vector<std::size_t>(transport.logical_size(), 0), 0}};
  if(logical_rank==0&&!runtime.retain_bitstrings&&!runtime.completed_batch)
    throw local::LocalInputError("sampling requires a retained or streamed output");
  if(runtime.retain_bitstrings)result.bitstrings.reserve(request.shots);
  result.sample_fingerprint=kFnvOffset;
  });
  std::size_t local_observed_threads = 0;
  std::uint64_t local_observed_failure = 0;
  for (std::size_t batch_begin = 0; batch_begin < request.shots;
       batch_begin += plan.planned_batch_size) {
    const std::size_t batch_size =
        std::min(plan.planned_batch_size, request.shots - batch_begin);
    std::vector<sam::Complex> prefixes;
    std::vector<std::string> batch_bitstrings;
    std::vector<std::size_t> prefix_groups;
    RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
      prefixes.assign(batch_size, {1.0, 0.0});
      if(workspace_profile.streaming_weights)prefix_groups.assign(batch_size,0);
      if(runtime.retain_bitstrings||logical_rank==0)batch_bitstrings.assign(batch_size,
          std::string(transfer.bit_order_site_ids().size(), '0'));
    });
    for (std::size_t block = 0; block < transfer.block_count(); ++block) {
      const bool streamed=workspace_profile.streaming_weights;
      const auto owner = transfer.block_owner_rank(block);
      distributed::FixedMetadataWords choice_words;
      std::vector<std::size_t> choices;
      std::vector<double> selected_masses,uniforms;
      RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
        choice_words.resize(local::CheckedMultiply({batch_size,streamed?std::size_t{2}:std::size_t{1}}));
        choices.resize(batch_size);
        if(streamed){selected_masses.resize(batch_size);if(logical_rank==owner){uniforms.resize(batch_size);
          for(std::size_t slot=0;slot<batch_size;++slot)uniforms[slot]=CounterUniform(seed,request_fingerprint,batch_begin+slot,block);}}
      });
      std::size_t physical_dimension=0;
      if(streamed) {
        const auto sampled=transfer.SampleBlockStream(block,batch_size,prefixes,uniforms,local_threads,prefix_groups,batch_begin);
        physical_dimension=sampled.physical_dimension;
        RecordObservedThreads(plan,logical_rank,sampled.observed_threads,&local_observed_threads,&local_observed_failure);
        if(logical_rank==owner)for(std::size_t slot=0;slot<batch_size;++slot) {
          choice_words[slot]=sampled.indices[slot];
          static_assert(sizeof(double)==sizeof(std::uint64_t),"sampling mass wire ABI differs");
          std::memcpy(&choice_words[batch_size+slot],&sampled.selected_masses[slot],sizeof(double));
        }
      } else {
        const auto weights=transfer.BatchedConditionalBlockWeights(block,batch_size,prefixes,local_threads,false);
        physical_dimension=weights.physical_dimension;
        RecordObservedThreads(plan,logical_rank,weights.observed_threads,&local_observed_threads,&local_observed_failure);
        RunSamplingAgreedLocal(transport,request_fingerprint,&phase,[&]{
          if(logical_rank==owner)for(std::size_t slot=0;slot<batch_size;++slot)
            choice_words[slot]=Draw(weights.values.data()+slot*physical_dimension,physical_dimension,
                CounterUniform(seed,request_fingerprint,batch_begin+slot,block));
        });
      }
      BroadcastChoices(transport,
          SamplingKey(transport, request_fingerprint, phase++), owner,
          choice_words);
      for (std::size_t slot = 0; slot < batch_size; ++slot) {
        if (choice_words[slot] > static_cast<std::uint64_t>(
                std::numeric_limits<std::size_t>::max())) {
          throw local::InternalFault("sampling choice does not fit size_t");
        }
        choices[slot] = static_cast<std::size_t>(choice_words[slot]);
        if(streamed)std::memcpy(&selected_masses[slot],&choice_words[batch_size+slot],sizeof(double));
      }
      const auto &sites = transfer.block_site_ids(block);
      for (std::size_t slot = 0; slot < batch_size; ++slot) {
        if (choices[slot] >= physical_dimension) {
          throw local::InternalFault(
              "sampling selected block index is invalid");
        }
        for (std::size_t local_site = 0; local_site < sites.size();
             ++local_site) {
          const auto found = bit_positions.find(sites[local_site]);
          if (found == bit_positions.end()) {
            throw local::InternalFault("sampling block site is absent");
          }
          if(runtime.retain_bitstrings||logical_rank==0)batch_bitstrings[slot][found->second] =
              ((choices[slot] >> local_site) & std::size_t{1}) == 0 ? '0'
                                                                    : '1';
        }
      }
      if(block+1==transfer.block_count())continue;
      if(streamed)RunSamplingAgreedLocal(transport,request_fingerprint,&phase,[&]{
        std::map<std::pair<std::size_t,std::size_t>,std::size_t> histories;
        for(std::size_t shot=0;shot<batch_size;++shot){
          const auto key=std::make_pair(prefix_groups[shot],choices[shot]);
          const auto inserted=histories.emplace(key,histories.size());
          prefix_groups[shot]=inserted.first->second;
        }
      });
      auto advanced = streamed ? transfer.AdvanceSharedSamplePrefixes(
          block,batch_size,choices,prefixes,local_threads,selected_masses,prefix_groups) :
          transfer.AdvanceBlockPrefixesImpl(block,batch_size,choices,prefixes,local_threads,true);
      RecordObservedThreads(plan,logical_rank,advanced.observed_threads,
                            &local_observed_threads,&local_observed_failure);
      prefixes=std::move(advanced.values);
    }
    RunSamplingAgreedLocal(transport,request_fingerprint,&phase,[&]{
      if(logical_rank==0) {
        for(const auto& bits:batch_bitstrings){for(unsigned char c:bits)result.sample_fingerprint=(result.sample_fingerprint^c)*kFnvPrime;
          result.sample_fingerprint=(result.sample_fingerprint^static_cast<unsigned char>('\n'))*kFnvPrime;}
        if(runtime.completed_batch)runtime.completed_batch(batch_begin,batch_bitstrings);
      }
      if(runtime.retain_bitstrings)for(auto& bits:batch_bitstrings)result.bitstrings.push_back(std::move(bits));
      result.sample_count+=batch_size;
    });
  }

  distributed::FixedMetadataWords local_observed_words;
  RunSamplingAgreedLocal(transport, request_fingerprint, &phase, [&] {
    local_observed_words = {local_observed_threads, local_observed_failure,result.sample_fingerprint};
  });
  const auto observed_words = transport.ExchangeFixedWords(
      SamplingKey(transport, request_fingerprint, phase++),
      local_observed_words, 3);
  if (observed_words.size() !=
      local::CheckedMultiply({transport.logical_size(), std::size_t{3}})) {
    throw local::InternalFault(
        "sampling observed-thread exchange returned the wrong size");
  }
  std::uint64_t global_observed_failure = 0;
  for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
    if (observed_words[rank * 3] >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::size_t>::max()) ||
        observed_words[rank * 3 + 1] > 2) {
      throw local::InternalFault(
          "sampling observed thread count does not fit size_t");
    }
    result.execution.observed_threads_per_rank[rank] =
        static_cast<std::size_t>(observed_words[rank * 3]);
    global_observed_failure =
        std::max(global_observed_failure, observed_words[rank * 3 + 1]);
  }
  if (global_observed_failure == 2) {
    throw local::InternalFault(
        "sampling observed thread evidence is inconsistent");
  }
  if (global_observed_failure == 1) {
    throw local::ResourceLimit(
        "explicit sampling thread team was not provided");
  }
  result.sample_fingerprint=observed_words[2];
  result.execution.execution_fingerprint = ExecutionFingerprint(
      result.execution.plan, result.execution.observed_threads_per_rank);
  return result;
}

}  // namespace sam::measurement
