#include "distributed/product_adaptive_occurrence_executor.h"

#include "distributed/distributed_mps_transaction.h"
#include "distributed/route_planning_memory.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace sam::distributed {
namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void HashByte(std::uint64_t *hash, const unsigned char value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, const std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash,
             static_cast<unsigned char>((value >> shift) & UINT64_C(0xff)));
  }
}

std::uint64_t DomainFingerprint(const std::string_view value) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashU64(&hash, value.size());
  for (const char byte : value) {
    HashByte(&hash, static_cast<unsigned char>(byte));
  }
  return hash;
}

CollectiveOperationKey OperationKey(
    const CollectiveTransport &transport, const std::uint64_t task_fingerprint,
    const std::uint64_t event, const std::uint64_t phase,
    const std::uint64_t state_generation) {
  return BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), task_fingerprint, event, phase,
       state_generation});
}

DistributedFailureRecord CurrentFailure(
    const CollectiveTransport &transport, const CollectiveOperationKey &key) {
  try {
    throw;
  } catch (const sam::local::ResourceLimit &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  } catch (const std::bad_alloc &) {
    return BuildDistributedFailure(DistributedFailureCode::kResource,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  } catch (const sam::local::NumericalFailure &) {
    return BuildDistributedFailure(DistributedFailureCode::kBackend,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  } catch (const sam::local::LocalInputError &) {
    return BuildDistributedFailure(DistributedFailureCode::kShape,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  } catch (const sam::local::InternalFault &) {
    return BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  } catch (...) {
    return BuildDistributedFailure(DistributedFailureCode::kTransportFatal,
                                   transport.logical_rank(), key.event_id(),
                                   key.phase_ordinal());
  }
}

[[noreturn]] void ThrowAgreedFailure(
    const DistributedFailureRecord &failure, const char *phase) {
  static_cast<void>(phase);
  switch (failure.code()) {
    case DistributedFailureCode::kResource:
      throw sam::local::ResourceLimit(
          "product occurrence resource preparation failed");
    case DistributedFailureCode::kShape:
      throw sam::local::LocalInputError(
          "product occurrence geometry preparation failed");
    case DistributedFailureCode::kBackend:
    case DistributedFailureCode::kNonFinite:
      throw sam::local::NumericalFailure(
          "product occurrence backend query failed");
    case DistributedFailureCode::kProtocolMismatch:
    case DistributedFailureCode::kTransportFatal:
    case DistributedFailureCode::kNone:
      throw sam::local::InternalFault(
          "product occurrence rank agreement failed");
  }
  throw sam::local::InternalFault("unknown product preparation failure");
}

void RequireAgreedSuccess(const DistributedFailureRecord &agreed,
                          const char *phase) {
  if (!agreed.ok()) ThrowAgreedFailure(agreed, phase);
}

void AgreeWords(const CollectiveTransport &transport_view,
                CollectiveTransport *transport,
                const std::uint64_t task_fingerprint,
                const std::uint64_t state_generation,
                const std::uint64_t event,
                const FixedMetadataWords &local_words,
                const char *phase_name) {
  auto local = NoDistributedFailure();
  bool exact = false;
  try {
    const auto gathered = transport->ExchangeFixedWords(
        OperationKey(transport_view, task_fingerprint, event, 1,
                     state_generation),
        local_words, local_words.size());
    const std::size_t expected = ValidateFixedMetadataWordCounts(
        local_words.size(), local_words.size(), transport->logical_size());
    exact = gathered.size() == expected;
    for (std::size_t rank = 0; exact && rank < transport->logical_size();
         ++rank) {
      const auto begin = gathered.begin() + static_cast<std::ptrdiff_t>(
                                               rank * local_words.size());
      exact = std::equal(local_words.begin(), local_words.end(), begin);
    }
  } catch (...) {
    const auto terminal_key = OperationKey(
        transport_view, task_fingerprint, event, 2, state_generation);
    local = CurrentFailure(*transport, terminal_key);
  }
  if (!exact && local.ok()) {
    const auto terminal_key = OperationKey(
        transport_view, task_fingerprint, event, 2, state_generation);
    local = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch,
        transport->logical_rank(), terminal_key.event_id(),
        terminal_key.phase_ordinal());
  }
  RequireAgreedSuccess(
      transport->Agree(OperationKey(transport_view, task_fingerprint, event, 2,
                                    state_generation),
                       local),
      phase_name);
}

class SingleUsePreparedProvider final : public AdaptiveOccurrencePlanProvider {
 public:
  explicit SingleUsePreparedProvider(PreparedProductOccurrence *prepared)
      : prepared_(prepared) {}

  AdaptiveOccurrencePlanInput Build(
      const sam::local::CrossBlockGateTask &,
      const DistributedBlockMps &) override {
    if (prepared_ == nullptr || used_) {
      throw sam::local::InternalFault(
          "product occurrence provider was consumed more than once");
    }
    used_ = true;
    return prepared_->TakeInput();
  }

 private:
  PreparedProductOccurrence *prepared_;
  bool used_ = false;
};

}  // namespace

class ProductAdaptiveOccurrenceExecutor::Impl final {
 public:
  Impl(const sam::resource::ResourceInventory &inventory_value,
       const sam::resource::ExclusiveRankQuota &quota_value,
       const sam::resource::ResourceEnvelope &resources_value,
       const FixedPartitionBackendFactory &backends_value,
       const ProcessGroupPlacement &placement_value,
       const sam::resource::AdaptiveCoreSvdPolicyConfig &policy_value,
       ProductOccurrencePlanningConfig config_value,
       CollectiveTransport &transport_value,
       const ProcessPeakMemoryTelemetry &telemetry_value,
       std::shared_ptr<sam::local::MemoryLedger> ledger_value,
       sam::benchmark::PerformanceProfileRecorder *performance_profile_value)
      : inventory(inventory_value), quota(quota_value),
        resources(resources_value), backends(backends_value),
        placement(placement_value), policy(policy_value),
        config(std::move(config_value)), transport(transport_value),
        telemetry(telemetry_value), ledger(std::move(ledger_value)),
        performance_profile(performance_profile_value) {
    if (ledger == nullptr || transport.logical_size() != quota.rank_count() ||
        transport.logical_size() != placement.ranks().size() ||
        transport.process_group_fingerprint() != placement.fingerprint()) {
      throw sam::local::LocalInputError(
          "product occurrence executor bindings are inconsistent");
    }
  }

  const sam::resource::ResourceInventory &inventory;
  const sam::resource::ExclusiveRankQuota &quota;
  const sam::resource::ResourceEnvelope &resources;
  const FixedPartitionBackendFactory &backends;
  const ProcessGroupPlacement &placement;
  const sam::resource::AdaptiveCoreSvdPolicyConfig &policy;
  ProductOccurrencePlanningConfig config;
  CollectiveTransport &transport;
  const ProcessPeakMemoryTelemetry &telemetry;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  sam::benchmark::PerformanceProfileRecorder *performance_profile;
  AdaptiveOccurrenceObserver *observer = nullptr;
  std::optional<AdaptiveOccurrenceCommitObservation> last_observation;
};

ProductAdaptiveOccurrenceExecutor::ProductAdaptiveOccurrenceExecutor(
    const sam::resource::ResourceInventory &inventory,
    const sam::resource::ExclusiveRankQuota &quota,
    const sam::resource::ResourceEnvelope &resources,
    const FixedPartitionBackendFactory &backends,
    const ProcessGroupPlacement &placement,
    const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
    ProductOccurrencePlanningConfig config, CollectiveTransport &transport,
    const ProcessPeakMemoryTelemetry &telemetry,
    std::shared_ptr<sam::local::MemoryLedger> ledger,
    sam::benchmark::PerformanceProfileRecorder *performance_profile)
    : impl_(std::make_unique<Impl>(
          inventory, quota, resources, backends, placement, policy,
          std::move(config), transport, telemetry, std::move(ledger),
          performance_profile)) {}

ProductAdaptiveOccurrenceExecutor::~ProductAdaptiveOccurrenceExecutor() =
    default;
ProductAdaptiveOccurrenceExecutor::ProductAdaptiveOccurrenceExecutor(
    ProductAdaptiveOccurrenceExecutor &&) noexcept = default;
ProductAdaptiveOccurrenceExecutor &ProductAdaptiveOccurrenceExecutor::operator=(
    ProductAdaptiveOccurrenceExecutor &&) noexcept = default;

bool ProductAdaptiveOccurrenceExecutor::BindAdaptiveOccurrenceObserver(
    AdaptiveOccurrenceObserver *observer) noexcept {
  impl_->observer = observer;
  return true;
}

const AdaptiveOccurrenceCommitObservation *
ProductAdaptiveOccurrenceExecutor::LastAdaptiveOccurrenceCommitObservation()
    const noexcept {
  return impl_->last_observation.has_value() ? &*impl_->last_observation
                                             : nullptr;
}

DistributedOccurrencePublicationReceipt
ProductAdaptiveOccurrenceExecutor::ExecuteAndCommit(
    const sam::local::CrossBlockGateTask &task, DistributedBlockMps *state) {
  RoutePlanningMemoryScope route_memory(
      impl_->backends.maximum_temporary_bytes(), impl_->ledger);
  impl_->last_observation.reset();
  const std::uint64_t task_fingerprint =
      CanonicalCrossBlockTaskFingerprint(task);
  const std::uint64_t state_generation =
      state == nullptr ? 0 : state->state_generation();
  const std::uint64_t geometry_event = DomainFingerprint(
      "sam.product-occurrence.geometry-preparation.v1");

  std::optional<ProductOccurrenceGeometry> geometry;
  FixedMetadataWords geometry_words;
  std::optional<std::size_t> query_budget;
  auto local_geometry = NoDistributedFailure();
  const auto geometry_key = OperationKey(
      impl_->transport, task_fingerprint, geometry_event, 0,
      state_generation);
  try {
    if (state == nullptr) {
      throw sam::local::LocalInputError(
          "product occurrence state must not be null");
    }
    geometry.emplace(
        PrepareProductOccurrenceGeometry(task, *state, impl_->config));
    query_budget = sam::local::CheckedAdd(
        {impl_->resources.hbm_bytes_per_rank(),
         impl_->resources.ddr_bytes_per_rank()});
    if (const auto limit = impl_->backends.maximum_temporary_bytes()) {
      query_budget = std::min(*query_budget, *limit);
    }
    geometry_words.push_back(geometry->fingerprint());
    geometry_words.push_back(*query_budget);
  } catch (...) {
    local_geometry = CurrentFailure(impl_->transport, geometry_key);
  }
  RequireAgreedSuccess(impl_->transport.Agree(geometry_key, local_geometry),
                       "product geometry");
  if (!geometry.has_value() || !query_budget.has_value()) {
    throw sam::local::InternalFault(
        "agreed product geometry preparation lost its value");
  }
  AgreeWords(impl_->transport, &impl_->transport, task_fingerprint,
             state_generation, geometry_event, geometry_words,
             "product geometry fingerprint");

  const std::uint64_t query_event = DomainFingerprint(
      "sam.product-occurrence.query-result-preparation.v1");
  const auto query_key = OperationKey(
      impl_->transport, task_fingerprint, query_event, 0, state_generation);
  std::optional<PreparedProductOccurrence> prepared;
  std::unique_ptr<RuntimeCapabilitySnapshot> snapshot;
  std::unique_ptr<AdaptiveCoreSvdExecutionSession> session;
  FixedMetadataWords query_words;
  auto local_query = NoDistributedFailure();
  try {
    prepared.emplace(BuildPreparedProductOccurrence(
        *geometry, impl_->backends, *query_budget));
    snapshot.reset(new RuntimeCapabilitySnapshot(BuildRuntimeCapabilitySnapshot(
        RuntimeCapabilitySnapshotInput{
            "sam.product-occurrence.runtime-capability.v1", &impl_->inventory,
            &impl_->quota, &impl_->resources, &prepared->mappings(),
            &prepared->registry(), &impl_->backends, &impl_->placement,
            &impl_->policy, impl_->telemetry.Sample(),
            impl_->transport.process_group_fingerprint()})));
    session.reset(new AdaptiveCoreSvdExecutionSession(
        BeginAdaptiveCoreSvdExecutionSession(*snapshot)));
    query_words.push_back(prepared->fingerprint());
    query_words.push_back(snapshot->fingerprint());
  } catch (...) {
    local_query = CurrentFailure(impl_->transport, query_key);
  }
  RequireAgreedSuccess(impl_->transport.Agree(query_key, local_query),
                       "product query");
  if (!prepared.has_value() || snapshot == nullptr || session == nullptr) {
    throw sam::local::InternalFault(
        "agreed product query preparation lost its value");
  }
  AgreeWords(impl_->transport, &impl_->transport, task_fingerprint,
             state_generation, query_event, query_words,
             "product query fingerprint");

  SingleUsePreparedProvider provider(&*prepared);
  AdaptiveDistributedOccurrenceExecutor delegate(
      *snapshot, impl_->resources, prepared->mappings(), prepared->registry(),
      impl_->backends, impl_->placement, impl_->policy, provider, session.get(),
      impl_->transport, impl_->telemetry, impl_->ledger);
  if (!delegate.BindAdaptiveOccurrenceObserver(impl_->observer)) {
    throw sam::local::InternalFault(
        "adaptive occurrence observer binding was rejected");
  }
  auto receipt = delegate.ExecuteAndCommit(task, state);
  const auto *observation =
      delegate.LastAdaptiveOccurrenceCommitObservation();
  if (observation != nullptr) impl_->last_observation = *observation;
  return receipt;
}

}  // namespace sam::distributed
