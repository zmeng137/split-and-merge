#include "distributed/adaptive_core_svd_orchestrator.h"
#include "distributed/route_planning_memory.h"

#include "contracts/sam_types.h"
#include "distributed/distributed_svd_back_transform.h"
#include "distributed/distributed_svd_retention.h"
#include "distributed/factorization_to_gate_redistribution.h"
#include "distributed/forward_factorization_redistribution.h"
#include "distributed/local_core_svd_execution.h"
#include "distributed/physical_endpoint_map.h"
#include "local/local_errors.h"
#include "local/lapack_factorization_backend.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#ifdef SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS
#include <iostream>
#endif
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>

namespace sam::distributed {

#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
namespace test_support {
namespace {

thread_local void (*g_source_allocation_probe)() = nullptr;
thread_local void (*g_rank_resident_allocation_probe)() = nullptr;
thread_local void (*g_rank_metadata_allocation_probe)() = nullptr;
thread_local void (*g_successor_materialization_probe)() = nullptr;
thread_local void (*g_post_retention_binding_allocation_probe)() = nullptr;
thread_local void (*g_distributed_provider_preparation_probe)() = nullptr;
thread_local void (*g_replan_preparation_probe)() = nullptr;
thread_local void (*g_terminal_preparation_probe)(
    AdaptiveOccurrenceTerminalPreparationPoint) = nullptr;

}  // namespace

void SetAdaptiveOccurrenceSourceAllocationProbe(void (*probe)()) noexcept {
  g_source_allocation_probe = probe;
}

void SetAdaptiveOccurrenceRankResidentAllocationProbe(
    void (*probe)()) noexcept {
  g_rank_resident_allocation_probe = probe;
}

void SetAdaptiveOccurrenceRankMetadataAllocationProbe(
    void (*probe)()) noexcept {
  g_rank_metadata_allocation_probe = probe;
}

void SetAdaptiveOccurrenceSuccessorMaterializationProbe(
    void (*probe)()) noexcept {
  g_successor_materialization_probe = probe;
}

void SetAdaptiveOccurrencePostRetentionBindingAllocationProbe(
    void (*probe)()) noexcept {
  g_post_retention_binding_allocation_probe = probe;
}

void SetAdaptiveOccurrenceDistributedProviderPreparationProbe(
    void (*probe)()) noexcept {
  g_distributed_provider_preparation_probe = probe;
}

void SetAdaptiveOccurrenceReplanPreparationProbe(void (*probe)()) noexcept {
  g_replan_preparation_probe = probe;
}

void SetAdaptiveOccurrenceTerminalPreparationProbe(
    void (*probe)(AdaptiveOccurrenceTerminalPreparationPoint)) noexcept {
  g_terminal_preparation_probe = probe;
}

}  // namespace test_support
#endif

namespace {

constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::uint64_t kRankMetadataProtocolVersion = UINT64_C(2);
constexpr std::size_t kRankMetadataWordCount = 15;
constexpr std::size_t kTelemetryWordCount = 4;

void HashByte(std::uint64_t *hash, unsigned char value) noexcept {
  *hash ^= value;
  *hash *= kFnvPrime;
}

void HashU64(std::uint64_t *hash, std::uint64_t value) noexcept {
  for (unsigned int shift = 0; shift < 64; shift += 8) {
    HashByte(hash, static_cast<unsigned char>((value >> shift) & 0xffU));
  }
}

void HashString(std::uint64_t *hash, std::string_view value) noexcept {
  HashU64(hash, static_cast<std::uint64_t>(value.size()));
  for (const char byte : value) {
    HashByte(hash, static_cast<unsigned char>(byte));
  }
}

std::uint64_t CanonicalDoubleBits(const double value) noexcept {
  std::uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

std::uint64_t RetentionDecisionFingerprint(
    const sam::local::TruncationDecision &decision) {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.adaptive-occurrence.retention-decision.v1");
  HashU64(&hash, static_cast<std::uint64_t>(decision.kind()));
  HashU64(&hash, decision.full_rank());
  HashU64(&hash, decision.retained_rank());
  HashU64(&hash, CanonicalDoubleBits(decision.relative_discarded_weight()));
  HashU64(&hash,
          CanonicalDoubleBits(decision.minimum_retained_singular_value()));
  HashU64(&hash, decision.tolerance_satisfied() ? 1U : 0U);
  HashU64(&hash, decision.hit_dmax() ? 1U : 0U);
  HashU64(&hash, decision.source_spectrum_bits().size());
  for (const auto bits : decision.source_spectrum_bits()) {
    HashU64(&hash, bits);
  }
  return hash;
}

std::uint64_t TelemetryReceiptFingerprint(
    const ProcessPeakMemorySample &sample,
    const std::uint64_t successor_generation,
    const std::uint64_t task_fingerprint,
    const std::uint64_t operation_ordinal) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.adaptive-occurrence.telemetry-receipt.v1");
  HashU64(&hash, successor_generation);
  HashU64(&hash, task_fingerprint);
  HashU64(&hash, operation_ordinal);
  HashString(&hash, sample.adapter_id.view());
  HashU64(&hash, static_cast<std::uint64_t>(sample.scope));
  HashU64(&hash, sample.peak_bytes.has_value() ? 1U : 0U);
  HashU64(&hash, sample.peak_bytes.value_or(0));
  return hash;
}

std::uint64_t StringFingerprint(std::string_view value) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, value);
  return hash;
}

#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
void InvokeSourceAllocationProbe() {
  if (test_support::g_source_allocation_probe != nullptr) {
    test_support::g_source_allocation_probe();
  }
}
#endif

void InvokeRankResidentAllocationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_rank_resident_allocation_probe != nullptr) {
    test_support::g_rank_resident_allocation_probe();
  }
#endif
}

void InvokeRankMetadataAllocationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_rank_metadata_allocation_probe != nullptr) {
    test_support::g_rank_metadata_allocation_probe();
  }
#endif
}

void InvokeSuccessorMaterializationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_successor_materialization_probe != nullptr) {
    test_support::g_successor_materialization_probe();
  }
#endif
}

void InvokePostRetentionBindingAllocationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_post_retention_binding_allocation_probe != nullptr) {
    test_support::g_post_retention_binding_allocation_probe();
  }
#endif
}

void InvokeDistributedProviderPreparationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_distributed_provider_preparation_probe != nullptr) {
    test_support::g_distributed_provider_preparation_probe();
  }
#endif
}

void InvokeReplanPreparationProbe() {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_replan_preparation_probe != nullptr) {
    test_support::g_replan_preparation_probe();
  }
#endif
}

void InvokeTerminalPreparationProbe(
    test_support::AdaptiveOccurrenceTerminalPreparationPoint point) {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  if (test_support::g_terminal_preparation_probe != nullptr) {
    test_support::g_terminal_preparation_probe(point);
  }
#else
  static_cast<void>(point);
#endif
}

bool UnsignedLess(const std::string &left, const std::string &right) {
  return std::lexicographical_compare(
      left.begin(), left.end(), right.begin(), right.end(),
      [](char a, char b) {
        return static_cast<unsigned char>(a) <
               static_cast<unsigned char>(b);
      });
}

bool RecordLess(const sam::resource::CoreSvdBackendCapability &left,
                const sam::resource::CoreSvdBackendCapability &right) {
  if (left.mapping_id() != right.mapping_id()) {
    return UnsignedLess(left.mapping_id(), right.mapping_id());
  }
  if (left.layout_version() != right.layout_version()) {
    return UnsignedLess(left.layout_version(), right.layout_version());
  }
  return UnsignedLess(left.backend_id(), right.backend_id());
}

bool KnownPlacement(sam::resource::CoreSvdPlacement placement) noexcept {
  switch (placement) {
    case sam::resource::CoreSvdPlacement::kLocalNode:
    case sam::resource::CoreSvdPlacement::kDistributed:
      return true;
  }
  return false;
}

bool KnownReadiness(
    sam::resource::CoreSvdBackendReadiness readiness) noexcept {
  switch (readiness) {
    case sam::resource::CoreSvdBackendReadiness::kInterfaceOnly:
    case sam::resource::CoreSvdBackendReadiness::kPlatformVerified:
      return true;
  }
  return false;
}

bool KnownSelectionReason(
    sam::resource::AdaptiveCoreSvdSelectionReason reason) noexcept {
  switch (reason) {
    case sam::resource::AdaptiveCoreSvdSelectionReason::kLocalCurrentPrediction:
    case sam::resource::AdaptiveCoreSvdSelectionReason::kLocalHysteresisReentry:
    case sam::resource::AdaptiveCoreSvdSelectionReason::kDistributedCurrentPrediction:
    case sam::resource::AdaptiveCoreSvdSelectionReason::kDistributedFeedbackHold:
    case sam::resource::AdaptiveCoreSvdSelectionReason::kDistributedLocalUnavailable:
      return true;
  }
  return false;
}

bool KnownTelemetryScope(
    sam::resource::AdaptiveMemoryTelemetryScope scope) noexcept {
  switch (scope) {
    case sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable:
    case sam::resource::AdaptiveMemoryTelemetryScope::kProcessPeak:
    case sam::resource::AdaptiveMemoryTelemetryScope::kJobOrCgroupPeak:
    case sam::resource::AdaptiveMemoryTelemetryScope::kProviderAllocatorPeak:
      return true;
  }
  return false;
}

void RequireInputPointers(const RuntimeCapabilitySnapshotInput &input) {
  if (input.inventory == nullptr || input.quota == nullptr ||
      input.resources == nullptr || input.mapping_table == nullptr ||
      input.registry == nullptr || input.backends == nullptr ||
      input.placement == nullptr || input.policy == nullptr) {
    throw sam::local::LocalInputError(
        "runtime capability snapshot input contains a null owner");
  }
}

void ValidateTelemetryIdentity(const ProcessPeakMemorySample &sample) {
  if (sample.adapter_id.value().empty() || !KnownTelemetryScope(sample.scope) ||
      (sample.scope ==
           sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable) !=
          !sample.peak_bytes.has_value()) {
    throw sam::local::LocalInputError(
        "runtime telemetry identity is inconsistent");
  }
}

void ValidateResourceBindings(const RuntimeCapabilitySnapshotInput &input) {
  const auto &inventory = *input.inventory;
  const auto &quota = *input.quota;
  const auto &resources = *input.resources;
  const auto &placement = *input.placement;
  if (quota.inventory_version() != inventory.version() ||
      quota.inventory_fingerprint() != inventory.fingerprint() ||
      resources.inventory_version() != inventory.version() ||
      resources.inventory_fingerprint() != inventory.fingerprint() ||
      resources.allocation_version() != quota.allocation_version() ||
      placement.inventory_version() != inventory.version() ||
      placement.inventory_fingerprint() != inventory.fingerprint() ||
      placement.allocation_version() != quota.allocation_version() ||
      placement.fingerprint() != input.process_group_fingerprint ||
      placement.ranks().empty() || resources.active_rank_cap() == 0 ||
      resources.active_rank_cap() > quota.rank_count() ||
      placement.ranks().size() > resources.active_rank_cap()) {
    throw sam::local::LocalInputError(
        "runtime resource allocation provenance does not bind exactly");
  }

  std::size_t minimum_cores = std::numeric_limits<std::size_t>::max();
  std::size_t minimum_hbm = std::numeric_limits<std::size_t>::max();
  std::size_t minimum_ddr = std::numeric_limits<std::size_t>::max();
  for (const auto &allocation : quota.allocations()) {
    minimum_cores =
        std::min(minimum_cores, allocation.exclusive_cpu_ids.size());
    minimum_hbm = std::min(minimum_hbm, allocation.hbm_quota_bytes);
    minimum_ddr = std::min(minimum_ddr, allocation.ddr_quota_bytes);
  }
  if (resources.exclusive_physical_cores_per_rank() > minimum_cores ||
      resources.progress_threads() >= minimum_cores ||
      resources.compute_thread_cap() >
          minimum_cores - resources.progress_threads() ||
      resources.blas_thread_cap() > resources.compute_thread_cap() ||
      resources.hbm_bytes_per_rank() > minimum_hbm ||
      resources.ddr_bytes_per_rank() > minimum_ddr) {
    throw sam::local::LocalInputError(
        "runtime resource envelope exceeds the exclusive quota");
  }
  if (const auto grid = resources.process_grid()) {
    const auto grid_ranks = sam::local::CheckedMultiply(
        {(*grid)[0], (*grid)[1]});
    if (grid_ranks > resources.active_rank_cap()) {
      throw sam::local::LocalInputError(
          "runtime process grid exceeds the active-rank cap");
    }
  }
  for (const auto &placed : placement.ranks()) {
    if (placed.world_rank() >= quota.allocations().size()) {
      throw sam::local::LocalInputError(
          "runtime placement references an unallocated rank");
    }
    const auto &allocation = quota.allocations()[placed.world_rank()];
    if (placed.node_id() != allocation.node_id ||
        placed.numa_id() != allocation.numa_id ||
        placed.exclusive_cpu_ids() != allocation.exclusive_cpu_ids ||
        placed.hbm_quota_bytes() != allocation.hbm_quota_bytes ||
        placed.ddr_quota_bytes() != allocation.ddr_quota_bytes) {
      throw sam::local::LocalInputError(
          "runtime placement does not match the exclusive quota");
    }
  }
}

void ValidateLocalBackend(const sam::local::LocalMathBackend &backend) {
  const auto &descriptor = backend.descriptor();
  const auto kind = static_cast<int>(descriptor.kind);
  if (kind < 0 || kind > 4 || descriptor.name.empty() ||
      descriptor.integer_abi != sam::local::LapackIntegerAbi::kLp64 ||
      descriptor.complex128_bytes != sizeof(sam::Complex) ||
      descriptor.complex128_alignment != alignof(sam::Complex) ||
      !descriptor.supports_thin_complex_svd) {
    throw sam::local::LocalInputError(
        "verified local core SVD factory binding is incompatible");
  }
}

void ValidateDistributedBackend(
    const std::string &backend_id,
    const DistributedSvdBackend &backend) {
  const auto &capabilities = backend.capabilities();
  const auto kind = static_cast<int>(capabilities.kind);
  if (kind < 0 || kind > 3 || capabilities.backend_id != backend_id ||
      capabilities.provider_version.empty() ||
      capabilities.build_manifest.empty() ||
      capabilities.validation_manifest.empty() ||
      capabilities.readiness != DistributedSvdReadiness::kPlatformVerified ||
      capabilities.integer_abi != DistributedSvdIntegerAbi::kLp64 ||
      capabilities.complex128_bytes != sizeof(sam::Complex) ||
      capabilities.complex128_alignment != alignof(sam::Complex) ||
      !capabilities.supports_economy_complex_svd ||
      !capabilities.supports_block_cyclic_layout ||
      !capabilities.supports_exact_workspace_estimate) {
    throw sam::local::LocalInputError(
        "verified distributed core SVD factory binding is incompatible");
  }
}

struct CapabilityRecordValues {
  std::string mapping_id;
  std::string layout_version;
  std::string backend_id;
  std::string factory_identity;
  sam::resource::CoreSvdPlacement placement;
  sam::resource::CoreSvdBackendReadiness readiness;
  bool executable;
  std::uint64_t provider_kind;
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  std::string integer_abi;
  bool supports_thin_svd;
  bool supports_block_cyclic;
  bool supports_exact_workspace;
};

CapabilityRecordValues BuildCapabilityRecordValues(
    const sam::resource::CoreSvdBackendCapability &capability,
    const FixedPartitionBackendFactory &factory) {
  if (!KnownPlacement(capability.placement()) ||
      !KnownReadiness(capability.readiness())) {
    throw sam::local::LocalInputError(
        "runtime registry contains an unknown capability enum");
  }
  const auto *local = factory.FindLocalCoreSvd(capability.backend_id());
  const auto *distributed =
      factory.FindDistributedCoreSvd(capability.backend_id());
  const bool verified = capability.readiness() ==
                        sam::resource::CoreSvdBackendReadiness::
                            kPlatformVerified;

  if (capability.placement() ==
      sam::resource::CoreSvdPlacement::kLocalNode) {
    if (distributed != nullptr || (verified && local == nullptr)) {
      throw sam::local::LocalInputError(
          "registry local placement conflicts with the factory family");
    }
    if (local != nullptr && verified) ValidateLocalBackend(*local);
    const auto *descriptor = local == nullptr ? nullptr : &local->descriptor();
    return CapabilityRecordValues{
        capability.mapping_id(), capability.layout_version(),
        capability.backend_id(),
        descriptor == nullptr ? "" : descriptor->name,
        capability.placement(), capability.readiness(),
        verified,
        descriptor == nullptr
            ? 0
            : static_cast<std::uint64_t>(descriptor->kind) + UINT64_C(1),
        "", "", "",
        descriptor == nullptr ? 0 : descriptor->complex128_bytes,
        descriptor == nullptr ? 0 : descriptor->complex128_alignment,
        descriptor == nullptr ? "" : "lp64", descriptor != nullptr &&
            descriptor->supports_thin_complex_svd,
        false, false};
  }

  if (local != nullptr || (verified && distributed == nullptr)) {
    throw sam::local::LocalInputError(
        "registry distributed placement conflicts with the factory family");
  }
  if (distributed != nullptr && verified) {
    ValidateDistributedBackend(capability.backend_id(), *distributed);
  }
  const auto *declaration =
      distributed == nullptr ? nullptr : &distributed->capabilities();
  return CapabilityRecordValues{
      capability.mapping_id(), capability.layout_version(),
      capability.backend_id(),
      declaration == nullptr ? "" : declaration->backend_id,
      capability.placement(), capability.readiness(),
      verified,
      declaration == nullptr
          ? 0
          : static_cast<std::uint64_t>(declaration->kind) + UINT64_C(1),
      declaration == nullptr ? "" : declaration->provider_version,
      declaration == nullptr ? "" : declaration->build_manifest,
      declaration == nullptr ? "" : declaration->validation_manifest,
      declaration == nullptr ? 0 : declaration->complex128_bytes,
      declaration == nullptr ? 0 : declaration->complex128_alignment,
      declaration == nullptr ? "" : "lp64",
      declaration != nullptr && declaration->supports_economy_complex_svd,
      declaration != nullptr && declaration->supports_block_cyclic_layout,
      declaration != nullptr &&
          declaration->supports_exact_workspace_estimate};
}

void HashCapabilityRecord(std::uint64_t *hash,
                          const RuntimeCapabilityRecord &record) noexcept {
  HashString(hash, record.mapping_id());
  HashString(hash, record.layout_version());
  HashString(hash, record.backend_id());
  HashString(hash, record.factory_identity());
  HashU64(hash, static_cast<std::uint64_t>(record.placement()));
  HashU64(hash, static_cast<std::uint64_t>(record.readiness()));
  HashU64(hash, record.executable() ? 1U : 0U);
  HashU64(hash, record.provider_kind());
  HashString(hash, record.provider_version());
  HashString(hash, record.build_manifest());
  HashString(hash, record.validation_manifest());
  HashU64(hash, static_cast<std::uint64_t>(record.complex128_bytes()));
  HashU64(hash, static_cast<std::uint64_t>(record.complex128_alignment()));
  HashString(hash, record.integer_abi());
  HashU64(hash, record.supports_thin_svd() ? 1U : 0U);
  HashU64(hash, record.supports_block_cyclic() ? 1U : 0U);
  HashU64(hash, record.supports_exact_workspace() ? 1U : 0U);
}

std::uint64_t BuildSnapshotFingerprint(
    const RuntimeCapabilitySnapshotInput &input,
    const std::vector<RuntimeCapabilityRecord> &records,
    std::uint64_t quota_fingerprint, std::uint64_t mapping_table_fingerprint,
    RuntimeExecutionMode mode) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.runtime-capability-snapshot.v1");
  HashString(&hash, input.schema_version);
  HashString(&hash, input.inventory->version());
  HashU64(&hash, input.inventory->fingerprint());
  HashString(&hash, input.quota->allocation_version());
  HashU64(&hash, quota_fingerprint);
  HashU64(&hash, static_cast<std::uint64_t>(input.quota->rank_count()));
  HashU64(&hash, static_cast<std::uint64_t>(input.resources->active_rank_cap()));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.resources->exclusive_physical_cores_per_rank()));
  HashU64(&hash,
          static_cast<std::uint64_t>(input.resources->compute_thread_cap()));
  HashU64(&hash,
          static_cast<std::uint64_t>(input.resources->blas_thread_cap()));
  HashU64(&hash,
          static_cast<std::uint64_t>(input.resources->progress_threads()));
  HashU64(&hash,
          static_cast<std::uint64_t>(input.resources->hbm_bytes_per_rank()));
  HashU64(&hash,
          static_cast<std::uint64_t>(input.resources->ddr_bytes_per_rank()));
  const auto grid = input.resources->process_grid();
  HashU64(&hash, grid.has_value() ? 1U : 0U);
  if (grid) {
    HashU64(&hash, static_cast<std::uint64_t>((*grid)[0]));
    HashU64(&hash, static_cast<std::uint64_t>((*grid)[1]));
  }
  HashString(&hash, input.mapping_table->version());
  HashU64(&hash, mapping_table_fingerprint);
  HashString(&hash, input.registry->version());
  HashString(&hash, input.placement->process_group_id());
  HashU64(&hash, input.process_group_fingerprint);
  HashU64(&hash,
          static_cast<std::uint64_t>(input.placement->ranks().size()));
  HashString(&hash, input.policy->version());
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->local_exit_watermark().numerator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->local_exit_watermark().denominator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->local_reentry_watermark().numerator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->local_reentry_watermark().denominator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->required_low_water_decisions()));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->forced_distributed_decisions()));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->absolute_safety_reserve_bytes()));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->fractional_safety_reserve().numerator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->fractional_safety_reserve().denominator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->maximum_family_entries()));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->serious_underprediction_ratio().numerator));
  HashU64(&hash, static_cast<std::uint64_t>(
                     input.policy->serious_underprediction_ratio().denominator));
  for (const auto scope : {
           sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable,
           sam::resource::AdaptiveMemoryTelemetryScope::kProcessPeak,
           sam::resource::AdaptiveMemoryTelemetryScope::kJobOrCgroupPeak,
           sam::resource::AdaptiveMemoryTelemetryScope::kProviderAllocatorPeak}) {
    HashU64(&hash, input.policy->Accepts(scope) ? 1U : 0U);
  }
  HashString(&hash, input.telemetry_identity.adapter_id.value());
  HashU64(&hash,
          static_cast<std::uint64_t>(input.telemetry_identity.scope));
  HashU64(&hash, input.telemetry_identity.peak_bytes.has_value() ? 1U : 0U);
  HashU64(&hash, static_cast<std::uint64_t>(mode));
  HashU64(&hash, static_cast<std::uint64_t>(records.size()));
  for (const auto &record : records) HashCapabilityRecord(&hash, record);
  return hash;
}

void ValidateTransportBinding(const RuntimeCapabilitySnapshot &snapshot,
                              const CollectiveTransport &transport) {
  if (transport.process_group_fingerprint() !=
          snapshot.process_group_fingerprint() ||
      transport.logical_size() != snapshot.logical_world_size() ||
      transport.logical_size() == 0 ||
      transport.logical_rank() >= transport.logical_size()) {
    throw sam::local::LocalInputError(
        "collective transport does not match the capability snapshot");
  }
}

DistributedFailureRecord ProtocolStatus(
    bool ok, const CollectiveTransport &transport,
    const CollectiveOperationKey &key) {
  return ok ? NoDistributedFailure()
            : BuildDistributedFailure(
                  DistributedFailureCode::kProtocolMismatch,
                  transport.logical_rank(), key.event_id(),
                  key.phase_ordinal());
}

FixedMetadataWords EncodeRankMetadata(
    const RuntimeCapabilitySnapshot &snapshot,
    const AdaptiveCoreSvdRankMetadata &metadata) {
  return FixedMetadataWords{
      kRankMetadataProtocolVersion,
      snapshot.fingerprint(),
      metadata.state_fingerprint(),
      metadata.task_fingerprint(),
      metadata.state_generation(),
      metadata.partition_fingerprint(),
      metadata.candidate_set_fingerprint(),
      static_cast<std::uint64_t>(metadata.selected_placement()),
      StringFingerprint(metadata.selected_backend_id()),
      metadata.selected_candidate_index(),
      static_cast<std::uint64_t>(metadata.selection_reason()),
      metadata.selected_plan_fingerprint(),
      metadata.schedule_fingerprint(),
      metadata.feedback_revision_fingerprint(),
      metadata.operation_ordinal()};
}

ProcessPeakMemorySample UnavailableAggregateSample() {
  return ProcessPeakMemorySample{
      ProcessPeakMemoryAdapterId("rank-aggregate-unavailable.v1"),
      sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable,
      std::nullopt};
}

}  // namespace

RuntimeCapabilityRecord::RuntimeCapabilityRecord(
    std::string mapping_id, std::string layout_version,
    std::string backend_id, std::string factory_identity,
    sam::resource::CoreSvdPlacement placement,
    sam::resource::CoreSvdBackendReadiness readiness, bool executable,
    std::uint64_t provider_kind,
    std::string provider_version, std::string build_manifest,
    std::string validation_manifest, std::size_t complex128_bytes,
    std::size_t complex128_alignment, std::string integer_abi,
    bool supports_thin_svd, bool supports_block_cyclic,
    bool supports_exact_workspace)
    : mapping_id_(std::move(mapping_id)),
      layout_version_(std::move(layout_version)),
      backend_id_(std::move(backend_id)),
      factory_identity_(std::move(factory_identity)),
      placement_(placement),
      readiness_(readiness),
      executable_(executable),
      provider_kind_(provider_kind),
      provider_version_(std::move(provider_version)),
      build_manifest_(std::move(build_manifest)),
      validation_manifest_(std::move(validation_manifest)),
      complex128_bytes_(complex128_bytes),
      complex128_alignment_(complex128_alignment),
      integer_abi_(std::move(integer_abi)),
      supports_thin_svd_(supports_thin_svd),
      supports_block_cyclic_(supports_block_cyclic),
      supports_exact_workspace_(supports_exact_workspace) {}

const std::string &RuntimeCapabilityRecord::mapping_id() const noexcept {
  return mapping_id_;
}
const std::string &RuntimeCapabilityRecord::layout_version() const noexcept {
  return layout_version_;
}
const std::string &RuntimeCapabilityRecord::backend_id() const noexcept {
  return backend_id_;
}
const std::string &RuntimeCapabilityRecord::factory_identity() const noexcept {
  return factory_identity_;
}
sam::resource::CoreSvdPlacement RuntimeCapabilityRecord::placement()
    const noexcept {
  return placement_;
}
sam::resource::CoreSvdBackendReadiness RuntimeCapabilityRecord::readiness()
    const noexcept {
  return readiness_;
}
bool RuntimeCapabilityRecord::executable() const noexcept {
  return executable_;
}
std::uint64_t RuntimeCapabilityRecord::provider_kind() const noexcept {
  return provider_kind_;
}
const std::string &RuntimeCapabilityRecord::provider_version() const noexcept {
  return provider_version_;
}
const std::string &RuntimeCapabilityRecord::build_manifest() const noexcept {
  return build_manifest_;
}
const std::string &RuntimeCapabilityRecord::validation_manifest()
    const noexcept {
  return validation_manifest_;
}
std::size_t RuntimeCapabilityRecord::complex128_bytes() const noexcept {
  return complex128_bytes_;
}
std::size_t RuntimeCapabilityRecord::complex128_alignment() const noexcept {
  return complex128_alignment_;
}
const std::string &RuntimeCapabilityRecord::integer_abi() const noexcept {
  return integer_abi_;
}
bool RuntimeCapabilityRecord::supports_thin_svd() const noexcept {
  return supports_thin_svd_;
}
bool RuntimeCapabilityRecord::supports_block_cyclic() const noexcept {
  return supports_block_cyclic_;
}
bool RuntimeCapabilityRecord::supports_exact_workspace() const noexcept {
  return supports_exact_workspace_;
}

RuntimeCapabilitySnapshot::RuntimeCapabilitySnapshot(
    std::string schema_version, std::string inventory_version,
    std::uint64_t inventory_fingerprint, std::string allocation_version,
    std::uint64_t quota_fingerprint,
    std::string mapping_table_version,
    std::uint64_t mapping_table_fingerprint, std::string registry_version,
    std::string policy_version, std::string process_group_id,
    std::uint64_t process_group_fingerprint,
    std::size_t logical_world_size, RuntimeExecutionMode mode,
    std::string telemetry_adapter_id,
    sam::resource::AdaptiveMemoryTelemetryScope telemetry_scope,
    bool telemetry_available,
    std::vector<RuntimeCapabilityRecord> capabilities,
    std::uint64_t fingerprint)
    : schema_version_(std::move(schema_version)),
      inventory_version_(std::move(inventory_version)),
      inventory_fingerprint_(inventory_fingerprint),
      allocation_version_(std::move(allocation_version)),
      quota_fingerprint_(quota_fingerprint),
      mapping_table_version_(std::move(mapping_table_version)),
      mapping_table_fingerprint_(mapping_table_fingerprint),
      registry_version_(std::move(registry_version)),
      policy_version_(std::move(policy_version)),
      process_group_id_(std::move(process_group_id)),
      process_group_fingerprint_(process_group_fingerprint),
      logical_world_size_(logical_world_size),
      mode_(mode),
      telemetry_adapter_id_(std::move(telemetry_adapter_id)),
      telemetry_scope_(telemetry_scope),
      telemetry_available_(telemetry_available),
      capabilities_(std::move(capabilities)),
      fingerprint_(fingerprint) {}

const std::string &RuntimeCapabilitySnapshot::schema_version() const noexcept {
  return schema_version_;
}
const std::string &RuntimeCapabilitySnapshot::inventory_version()
    const noexcept {
  return inventory_version_;
}
std::uint64_t RuntimeCapabilitySnapshot::inventory_fingerprint()
    const noexcept {
  return inventory_fingerprint_;
}
const std::string &RuntimeCapabilitySnapshot::allocation_version()
    const noexcept {
  return allocation_version_;
}
std::uint64_t RuntimeCapabilitySnapshot::quota_fingerprint() const noexcept {
  return quota_fingerprint_;
}
const std::string &RuntimeCapabilitySnapshot::mapping_table_version()
    const noexcept {
  return mapping_table_version_;
}
std::uint64_t RuntimeCapabilitySnapshot::mapping_table_fingerprint()
    const noexcept {
  return mapping_table_fingerprint_;
}
const std::string &RuntimeCapabilitySnapshot::registry_version()
    const noexcept {
  return registry_version_;
}
const std::string &RuntimeCapabilitySnapshot::policy_version() const noexcept {
  return policy_version_;
}
const std::string &RuntimeCapabilitySnapshot::process_group_id()
    const noexcept {
  return process_group_id_;
}
std::uint64_t RuntimeCapabilitySnapshot::process_group_fingerprint()
    const noexcept {
  return process_group_fingerprint_;
}
std::size_t RuntimeCapabilitySnapshot::logical_world_size() const noexcept {
  return logical_world_size_;
}
RuntimeExecutionMode RuntimeCapabilitySnapshot::mode() const noexcept {
  return mode_;
}
const std::string &RuntimeCapabilitySnapshot::telemetry_adapter_id()
    const noexcept {
  return telemetry_adapter_id_;
}
sam::resource::AdaptiveMemoryTelemetryScope
RuntimeCapabilitySnapshot::telemetry_scope() const noexcept {
  return telemetry_scope_;
}
bool RuntimeCapabilitySnapshot::telemetry_available() const noexcept {
  return telemetry_available_;
}
const std::vector<RuntimeCapabilityRecord> &
RuntimeCapabilitySnapshot::capabilities() const noexcept {
  return capabilities_;
}
std::uint64_t RuntimeCapabilitySnapshot::fingerprint() const noexcept {
  return fingerprint_;
}

RuntimeCapabilitySnapshot BuildRuntimeCapabilitySnapshot(
    RuntimeCapabilitySnapshotInput input) {
  RequireInputPointers(input);
  if (input.schema_version.empty()) {
    throw sam::local::LocalInputError(
        "runtime capability schema version is empty");
  }
  ValidateTelemetryIdentity(input.telemetry_identity);
  ValidateResourceBindings(input);

  std::vector<const sam::resource::CoreSvdBackendCapability *> order;
  order.reserve(input.registry->capabilities().size());
  for (const auto &capability : input.registry->capabilities()) {
    order.push_back(&capability);
  }
  std::sort(order.begin(), order.end(),
            [](const auto *left, const auto *right) {
              return RecordLess(*left, *right);
            });
  std::vector<RuntimeCapabilityRecord> records;
  records.reserve(order.size());
  bool has_verified_local = false;
  bool has_verified_distributed = false;
  for (const auto *capability : order) {
    auto values = BuildCapabilityRecordValues(*capability, *input.backends);
    RuntimeCapabilityRecord record(
        std::move(values.mapping_id), std::move(values.layout_version),
        std::move(values.backend_id), std::move(values.factory_identity),
        values.placement, values.readiness,
        values.executable, values.provider_kind,
        std::move(values.provider_version),
        std::move(values.build_manifest),
        std::move(values.validation_manifest), values.complex128_bytes,
        values.complex128_alignment, std::move(values.integer_abi),
        values.supports_thin_svd, values.supports_block_cyclic,
        values.supports_exact_workspace);
    has_verified_local =
        has_verified_local ||
        (record.executable() &&
         record.placement() == sam::resource::CoreSvdPlacement::kLocalNode);
    has_verified_distributed =
        has_verified_distributed ||
        (record.executable() &&
         record.placement() == sam::resource::CoreSvdPlacement::kDistributed);
    records.push_back(record);
  }
  if (!has_verified_local) {
    throw sam::local::LocalInputError(
        "runtime capability snapshot lacks a verified local baseline");
  }
  const std::string mapping_description =
      sam::resource::DescribeCertifiedMappingTable(*input.mapping_table);
  const std::uint64_t quota_fingerprint = StringFingerprint(
      sam::resource::DescribeExclusiveRankQuota(*input.quota));
  const std::uint64_t mapping_fingerprint =
      StringFingerprint(mapping_description);
  const RuntimeExecutionMode mode =
      has_verified_distributed
          ? RuntimeExecutionMode::kDistributedAllocationCapable
          : RuntimeExecutionMode::kSingleProcessLocalCapable;
  const std::uint64_t fingerprint = BuildSnapshotFingerprint(
      input, records, quota_fingerprint, mapping_fingerprint, mode);
  return RuntimeCapabilitySnapshot(
      std::move(input.schema_version), input.inventory->version(),
      input.inventory->fingerprint(), input.quota->allocation_version(),
      quota_fingerprint,
      input.mapping_table->version(), mapping_fingerprint,
      input.registry->version(), input.policy->version(),
      input.placement->process_group_id(), input.process_group_fingerprint,
      input.placement->ranks().size(), mode,
      input.telemetry_identity.adapter_id.value(),
      input.telemetry_identity.scope,
      input.telemetry_identity.peak_bytes.has_value(), std::move(records),
      fingerprint);
}

AdaptiveCoreSvdExecutionSession::AdaptiveCoreSvdExecutionSession(
    std::uint64_t snapshot_fingerprint,
    sam::resource::AdaptiveCoreSvdFeedbackState feedback,
    std::uint64_t operation_ordinal,
    std::uint64_t feedback_revision_fingerprint)
    : snapshot_fingerprint_(snapshot_fingerprint),
      feedback_(std::move(feedback)),
      operation_ordinal_(operation_ordinal),
      feedback_revision_fingerprint_(feedback_revision_fingerprint) {}

std::uint64_t AdaptiveCoreSvdExecutionSession::snapshot_fingerprint()
    const noexcept {
  return snapshot_fingerprint_;
}
const sam::resource::AdaptiveCoreSvdFeedbackState &
AdaptiveCoreSvdExecutionSession::feedback() const noexcept {
  return feedback_;
}
std::uint64_t AdaptiveCoreSvdExecutionSession::operation_ordinal()
    const noexcept {
  return operation_ordinal_;
}
std::uint64_t
AdaptiveCoreSvdExecutionSession::feedback_revision_fingerprint()
    const noexcept {
  return feedback_revision_fingerprint_;
}

AdaptiveCoreSvdExecutionSession BeginAdaptiveCoreSvdExecutionSession(
    const RuntimeCapabilitySnapshot &snapshot) {
  std::uint64_t revision = kFnvOffset;
  HashString(&revision, "sam.adaptive-core-svd-feedback.empty.v1");
  HashU64(&revision, snapshot.fingerprint());
  HashU64(&revision, 1);
  return AdaptiveCoreSvdExecutionSession(
      snapshot.fingerprint(),
      sam::resource::EmptyAdaptiveCoreSvdFeedbackState(), 1, revision);
}

AdaptiveCoreSvdRankMetadata::AdaptiveCoreSvdRankMetadata(
    std::uint64_t state_fingerprint, std::uint64_t task_fingerprint,
    std::uint64_t state_generation,
    std::uint64_t partition_fingerprint,
    std::uint64_t candidate_set_fingerprint,
    sam::resource::CoreSvdPlacement selected_placement,
    std::string selected_backend_id,
    std::uint64_t selected_candidate_index,
    sam::resource::AdaptiveCoreSvdSelectionReason selection_reason,
    std::uint64_t selected_plan_fingerprint,
    std::uint64_t schedule_fingerprint,
    std::uint64_t feedback_revision_fingerprint,
    std::uint64_t operation_ordinal)
    : state_fingerprint_(state_fingerprint),
      task_fingerprint_(task_fingerprint),
      state_generation_(state_generation),
      partition_fingerprint_(partition_fingerprint),
      candidate_set_fingerprint_(candidate_set_fingerprint),
      selected_placement_(selected_placement),
      selected_backend_id_(std::move(selected_backend_id)),
      selected_candidate_index_(selected_candidate_index),
      selection_reason_(selection_reason),
      selected_plan_fingerprint_(selected_plan_fingerprint),
      schedule_fingerprint_(schedule_fingerprint),
      feedback_revision_fingerprint_(feedback_revision_fingerprint),
      operation_ordinal_(operation_ordinal) {}

AdaptiveCoreSvdRankMetadata BuildAdaptiveCoreSvdRankMetadata(
    std::uint64_t state_fingerprint, std::uint64_t task_fingerprint,
    std::uint64_t state_generation,
    std::uint64_t partition_fingerprint,
    std::uint64_t candidate_set_fingerprint,
    sam::resource::CoreSvdPlacement selected_placement,
    std::string selected_backend_id,
    std::uint64_t selected_candidate_index,
    sam::resource::AdaptiveCoreSvdSelectionReason selection_reason,
    std::uint64_t selected_plan_fingerprint,
    std::uint64_t schedule_fingerprint,
    std::uint64_t feedback_revision_fingerprint,
    std::uint64_t operation_ordinal) {
  if (!KnownPlacement(selected_placement) ||
      !KnownSelectionReason(selection_reason) || selected_backend_id.empty() ||
      operation_ordinal == 0) {
    throw sam::local::LocalInputError(
        "adaptive core SVD rank metadata is invalid");
  }
  return AdaptiveCoreSvdRankMetadata(
      state_fingerprint, task_fingerprint, state_generation,
      partition_fingerprint, candidate_set_fingerprint, selected_placement,
      std::move(selected_backend_id), selected_candidate_index,
      selection_reason, selected_plan_fingerprint, schedule_fingerprint,
      feedback_revision_fingerprint, operation_ordinal);
}

std::uint64_t AdaptiveCoreSvdRankMetadata::state_fingerprint()
    const noexcept {
  return state_fingerprint_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::task_fingerprint() const noexcept {
  return task_fingerprint_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::state_generation() const noexcept {
  return state_generation_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::partition_fingerprint()
    const noexcept {
  return partition_fingerprint_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::candidate_set_fingerprint()
    const noexcept {
  return candidate_set_fingerprint_;
}
sam::resource::CoreSvdPlacement
AdaptiveCoreSvdRankMetadata::selected_placement() const noexcept {
  return selected_placement_;
}
const std::string &AdaptiveCoreSvdRankMetadata::selected_backend_id()
    const noexcept {
  return selected_backend_id_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::selected_candidate_index()
    const noexcept {
  return selected_candidate_index_;
}
sam::resource::AdaptiveCoreSvdSelectionReason
AdaptiveCoreSvdRankMetadata::selection_reason() const noexcept {
  return selection_reason_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::selected_plan_fingerprint()
    const noexcept {
  return selected_plan_fingerprint_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::schedule_fingerprint()
    const noexcept {
  return schedule_fingerprint_;
}
std::uint64_t
AdaptiveCoreSvdRankMetadata::feedback_revision_fingerprint() const noexcept {
  return feedback_revision_fingerprint_;
}
std::uint64_t AdaptiveCoreSvdRankMetadata::operation_ordinal()
    const noexcept {
  return operation_ordinal_;
}

void AgreeAdaptiveCoreSvdRankMetadata(
    const RuntimeCapabilitySnapshot &snapshot,
    const AdaptiveCoreSvdRankMetadata &metadata,
    CollectiveTransport &transport) {
  ValidateTransportBinding(snapshot, transport);
  const std::uint64_t event =
      StringFingerprint("sam.adaptive-core-svd.rank-metadata.v2");
  std::uint64_t binding = kFnvOffset;
  HashString(&binding, "sam.adaptive-core-svd.rank-metadata-binding.v2");
  HashU64(&binding, snapshot.fingerprint());
  HashU64(&binding, metadata.schedule_fingerprint());
  HashU64(&binding, metadata.operation_ordinal());
  const auto operation_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), binding, event, phase,
         metadata.state_generation()});
  };
  const auto require_phase = [&](const DistributedFailureRecord &agreed) {
    if (agreed.ok()) return;
    if (agreed.code() == DistributedFailureCode::kResource) {
      throw sam::local::ResourceLimit(
          "adaptive core SVD rank metadata allocation failed");
    }
    if (agreed.code() == DistributedFailureCode::kShape) {
      throw sam::local::LocalInputError(
          "adaptive core SVD rank metadata preparation failed");
    }
    throw sam::local::InternalFault(
        "adaptive core SVD rank metadata protocol mismatch");
  };

  std::optional<FixedMetadataWords> local;
  auto local_preparation = NoDistributedFailure();
  try {
    InvokeRankMetadataAllocationProbe();
    local.emplace(EncodeRankMetadata(snapshot, metadata));
  } catch (const std::bad_alloc &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 0);
  } catch (const sam::local::LocalInputError &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kShape, transport.logical_rank(), event, 0);
  } catch (...) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kTransportFatal, transport.logical_rank(),
        event, 0);
  }
  require_phase(transport.Agree(operation_key(0), local_preparation));
  if (!local.has_value()) {
    throw sam::local::InternalFault(
        "adaptive core SVD rank metadata preparation disappeared");
  }

  const auto gathered = transport.ExchangeFixedWords(
      operation_key(1), *local, kRankMetadataWordCount);
  auto local_terminal = NoDistributedFailure();
  try {
    InvokeRankMetadataAllocationProbe();
    const std::size_t expected = ValidateFixedMetadataWordCounts(
        kRankMetadataWordCount, kRankMetadataWordCount,
        transport.logical_size());
    bool exact = gathered.size() == expected;
    if (exact) {
      for (std::size_t rank = 0; rank < transport.logical_size() && exact;
           ++rank) {
        const auto begin = gathered.begin() +
                           static_cast<std::ptrdiff_t>(
                               rank * kRankMetadataWordCount);
        exact = std::equal(local->begin(), local->end(), begin);
      }
    }
    if (!exact) {
      local_terminal = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch,
          transport.logical_rank(), event, 2);
    }
  } catch (const std::bad_alloc &) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 2);
  } catch (...) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), event, 2);
  }
  require_phase(transport.Agree(operation_key(2), local_terminal));
}

namespace {

void AgreeMaterializedSuccessorBinding(
    const RuntimeCapabilitySnapshot &snapshot,
    const FixedPartitionExecutionSchedule &schedule, std::size_t retained_rank,
    const GateLayout &left_layout, const GateLayout &right_layout,
    const FactorizationToGateRedistributionPlan &left_reverse,
    const FactorizationToGateRedistributionPlan &right_reverse,
    CollectiveTransport &transport) {
  const std::uint64_t binding_event = StringFingerprint(
      "sam.adaptive-occurrence.post-retention-binding.v1");
  const auto operation_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule.fingerprint(),
         binding_event, phase, schedule.state_generation()});
  };
  const auto require_phase = [&](const DistributedFailureRecord &agreed) {
    if (agreed.ok()) return;
    if (agreed.code() == DistributedFailureCode::kResource &&
        agreed.event_id() == binding_event) {
      throw sam::local::ResourceLimit(
          "post-retention binding metadata allocation failed");
    }
    throw sam::local::InternalFault(
        "post-retention binding does not agree across ranks");
  };

  std::optional<FixedMetadataWords> local;
  auto local_preparation = NoDistributedFailure();
  try {
    InvokePostRetentionBindingAllocationProbe();
    local.emplace(FixedMetadataWords{
        UINT64_C(1), static_cast<std::uint64_t>(retained_rank),
        left_layout.fingerprint(), right_layout.fingerprint(),
        left_reverse.fingerprint(), right_reverse.fingerprint()});
  } catch (const std::bad_alloc &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(),
        binding_event, 0);
  }
  require_phase(transport.Agree(operation_key(0), local_preparation));
  if (!local.has_value()) {
    throw sam::local::InternalFault(
        "post-retention binding metadata disappeared");
  }

  const auto gathered = transport.ExchangeFixedWords(
      operation_key(1), *local, local->size());
  auto local_terminal = NoDistributedFailure();
  const std::size_t expected = ValidateFixedMetadataWordCounts(
      local->size(), local->size(), transport.logical_size());
  bool exact = gathered.size() == expected;
  for (std::size_t rank = 0; exact && rank < transport.logical_size(); ++rank) {
    const auto begin = gathered.begin() +
                       static_cast<std::ptrdiff_t>(rank * local->size());
    exact = std::equal(local->begin(), local->end(), begin);
  }
  if (!exact) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
        binding_event, 2);
  }
  require_phase(transport.Agree(operation_key(2), local_terminal));
}

}  // namespace

ProcessPeakMemorySample AggregateAdaptiveCoreSvdProcessPeakMemory(
    const RuntimeCapabilitySnapshot &snapshot, std::uint64_t state_generation,
    std::uint64_t task_fingerprint, std::uint64_t operation_ordinal,
    const ProcessPeakMemorySample &local_sample,
    CollectiveTransport &transport) {
  ValidateTransportBinding(snapshot, transport);
  if (operation_ordinal == 0) {
    throw sam::local::LocalInputError(
        "telemetry operation ordinal must be positive");
  }
  static_assert(sizeof(std::size_t) <= sizeof(std::uint64_t),
                "telemetry wire words must represent size_t");
  std::uint64_t binding = kFnvOffset;
  HashString(&binding, "sam.adaptive-core-svd.telemetry-binding.v1");
  HashU64(&binding, snapshot.fingerprint());
  HashU64(&binding, task_fingerprint);
  const std::uint64_t event =
      StringFingerprint("sam.adaptive-core-svd.telemetry.v1");
  const auto operation_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), binding, event, phase,
         state_generation});
  };
  const auto require_phase = [&](const DistributedFailureRecord &failure,
                                 const char *site) {
    if (failure.ok()) return;
    if (failure.code() == DistributedFailureCode::kResource) {
      throw sam::local::ResourceLimit(site);
    }
    throw sam::local::InternalFault(site);
  };

  std::optional<FixedMetadataWords> local;
  auto local_preparation = NoDistributedFailure();
  try {
    InvokeTerminalPreparationProbe(
        test_support::AdaptiveOccurrenceTerminalPreparationPoint::
            kTelemetryWire);
    const bool available = local_sample.peak_bytes.has_value();
    local.emplace(FixedMetadataWords{
        StringFingerprint(local_sample.adapter_id.value()),
        static_cast<std::uint64_t>(local_sample.scope), available ? 1U : 0U,
        available ? static_cast<std::uint64_t>(*local_sample.peak_bytes) : 0U});
  } catch (const std::bad_alloc &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 0);
  }
  require_phase(transport.Agree(operation_key(0), local_preparation),
                "telemetry wire preparation failed");
  if (!local.has_value()) {
    throw sam::local::InternalFault(
        "telemetry wire disappeared after preparation agreement");
  }

  const auto gathered = transport.ExchangeFixedWords(
      operation_key(1), *local, kTelemetryWordCount);
  std::optional<ProcessPeakMemorySample> result;
  auto local_terminal = NoDistributedFailure();
  try {
    const std::size_t expected = ValidateFixedMetadataWordCounts(
        kTelemetryWordCount, kTelemetryWordCount, transport.logical_size());
    bool valid = gathered.size() == expected &&
                 !local_sample.adapter_id.value().empty();
    std::uint64_t maximum = 0;
    bool all_available = true;
    bool matches_snapshot = snapshot.telemetry_available();
    const std::uint64_t snapshot_adapter_hash =
        StringFingerprint(snapshot.telemetry_adapter_id());
    const std::uint64_t snapshot_scope =
        static_cast<std::uint64_t>(snapshot.telemetry_scope());
    if (valid) {
      for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
        const std::size_t offset = rank * kTelemetryWordCount;
        const std::uint64_t adapter_hash = gathered[offset];
        const std::uint64_t scope_word = gathered[offset + 1];
        const std::uint64_t available_word = gathered[offset + 2];
        const std::uint64_t peak_word = gathered[offset + 3];
        const auto scope = static_cast<
            sam::resource::AdaptiveMemoryTelemetryScope>(scope_word);
        const bool word_valid =
            KnownTelemetryScope(scope) && available_word <= 1 &&
            peak_word <= static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max()) &&
            ((available_word == 0 &&
              scope ==
                  sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable &&
              peak_word == 0) ||
             (available_word == 1 &&
              scope !=
                  sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable));
        valid = valid && word_valid;
        matches_snapshot = matches_snapshot &&
                           adapter_hash == snapshot_adapter_hash &&
                           scope_word == snapshot_scope;
        all_available = all_available && available_word == 1;
        maximum = std::max(maximum, peak_word);
      }
    }
    InvokeTerminalPreparationProbe(
        test_support::AdaptiveOccurrenceTerminalPreparationPoint::
            kTelemetryDecode);
    if (!valid) {
      local_terminal = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch,
          transport.logical_rank(), event, 2);
    } else if (!matches_snapshot || !all_available) {
      result.emplace(UnavailableAggregateSample());
    } else {
      result.emplace(ProcessPeakMemorySample{
          local_sample.adapter_id, local_sample.scope,
          static_cast<std::size_t>(maximum)});
    }
  } catch (const sam::local::ResourceLimit &) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 2);
  } catch (const std::bad_alloc &) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 2);
  } catch (...) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), event, 2);
  }
  require_phase(transport.Agree(operation_key(2), local_terminal),
                "telemetry terminal preparation failed");
  if (!result.has_value()) {
    throw sam::local::InternalFault(
        "telemetry result disappeared after terminal agreement");
  }
  static_assert(std::is_nothrow_move_constructible_v<
                ProcessPeakMemorySample>);
  return std::move(*result);
}

class AdaptiveOccurrencePlanInput::Impl final {
 public:
  explicit Impl(const AdaptiveOccurrencePlanInputSource &source)
      : schedule_version(source.schedule_version),
        partition_fingerprint(source.partition_fingerprint),
        local_root_logical_rank(source.local_root_logical_rank),
        maximum_chunk_elements(source.maximum_chunk_elements),
        left_target_local_position(source.left_target_local_position),
        right_target_local_position(source.right_target_local_position),
        reserved_local_core_gather_event_id(
            source.reserved_local_core_gather_event_id),
        common_events(source.common_events),
        shape(*source.shape),
        left_gate_layout(*source.left_gate_layout),
        right_gate_layout(*source.right_gate_layout),
        left_factorization_layout(*source.left_factorization_layout),
        right_factorization_layout(*source.right_factorization_layout),
        core_layout(*source.core_layout),
        left_successor_layout(*source.left_successor_layout),
        right_successor_layout(*source.right_successor_layout),
        middle_lambda(source.middle_lambda),
        truncation(source.truncation),
        publication_reserve_bytes(source.publication_reserve_bytes),
        publication_class(source.publication_class) {}

  std::string schedule_version;
  std::uint64_t partition_fingerprint;
  std::size_t local_root_logical_rank;
  std::size_t maximum_chunk_elements;
  std::size_t left_target_local_position;
  std::size_t right_target_local_position;
  std::uint64_t reserved_local_core_gather_event_id;
  FixedPartitionScheduleEvents common_events;
  sam::resource::CrossBlockFactorizationShape shape;
  GateLayout left_gate_layout;
  GateLayout right_gate_layout;
  FactorizationLayout left_factorization_layout;
  FactorizationLayout right_factorization_layout;
  FactorizationLayout core_layout;
  GateLayout left_successor_layout;
  GateLayout right_successor_layout;
  std::vector<double> middle_lambda;
  std::optional<sam::local::TruncationConfig> truncation;
  std::size_t publication_reserve_bytes;
  DistributedPublicationClass publication_class;
};

AdaptiveOccurrencePlanInput::AdaptiveOccurrencePlanInput(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AdaptiveOccurrencePlanInput::AdaptiveOccurrencePlanInput(
    AdaptiveOccurrencePlanInput &&) noexcept = default;
AdaptiveOccurrencePlanInput &AdaptiveOccurrencePlanInput::operator=(
    AdaptiveOccurrencePlanInput &&) noexcept = default;
AdaptiveOccurrencePlanInput::~AdaptiveOccurrencePlanInput() = default;

const std::string &AdaptiveOccurrencePlanInput::schedule_version()
    const noexcept { return impl_->schedule_version; }
std::uint64_t AdaptiveOccurrencePlanInput::partition_fingerprint()
    const noexcept { return impl_->partition_fingerprint; }
std::size_t AdaptiveOccurrencePlanInput::local_root_logical_rank()
    const noexcept { return impl_->local_root_logical_rank; }
std::size_t AdaptiveOccurrencePlanInput::maximum_chunk_elements()
    const noexcept { return impl_->maximum_chunk_elements; }
std::size_t AdaptiveOccurrencePlanInput::left_target_local_position()
    const noexcept {
  return impl_->left_target_local_position;
}
std::size_t AdaptiveOccurrencePlanInput::right_target_local_position()
    const noexcept {
  return impl_->right_target_local_position;
}
std::uint64_t AdaptiveOccurrencePlanInput::reserved_local_core_gather_event_id()
    const noexcept { return impl_->reserved_local_core_gather_event_id; }
const FixedPartitionScheduleEvents &
AdaptiveOccurrencePlanInput::common_events() const noexcept {
  return impl_->common_events;
}
const sam::resource::CrossBlockFactorizationShape &
AdaptiveOccurrencePlanInput::shape() const noexcept { return impl_->shape; }
const GateLayout &AdaptiveOccurrencePlanInput::left_gate_layout()
    const noexcept { return impl_->left_gate_layout; }
const GateLayout &AdaptiveOccurrencePlanInput::right_gate_layout()
    const noexcept { return impl_->right_gate_layout; }
const FactorizationLayout &
AdaptiveOccurrencePlanInput::left_factorization_layout() const noexcept {
  return impl_->left_factorization_layout;
}
const FactorizationLayout &
AdaptiveOccurrencePlanInput::right_factorization_layout() const noexcept {
  return impl_->right_factorization_layout;
}
const FactorizationLayout &AdaptiveOccurrencePlanInput::core_layout()
    const noexcept { return impl_->core_layout; }
const GateLayout &AdaptiveOccurrencePlanInput::left_successor_layout()
    const noexcept { return impl_->left_successor_layout; }
const GateLayout &AdaptiveOccurrencePlanInput::right_successor_layout()
    const noexcept { return impl_->right_successor_layout; }

namespace {

GateLayout MaterializeSuccessorLayout(const GateLayout &prototype,
                                      std::size_t retained_rank,
                                      std::size_t bond_axis) {
  if (retained_rank == 0 || bond_axis >= 3) {
    throw sam::local::LocalInputError(
        "adaptive successor retained rank is invalid");
  }
  std::vector<LogicalTensorShard> materialized;
  materialized.reserve(prototype.shards().size());
  for (const auto &shard : prototype.shards()) {
    const auto &shape = shard.global_shape();
    const auto &range = shard.logical_range();
    if (shape.rank() != 3 ||
        shape.scalar_type() != DistributedScalarType::kComplex128 ||
        shard.checksum() != 0 || range.begin().at(bond_axis) != 0 ||
        range.extent().at(bond_axis) != shape.extents().at(bond_axis)) {
      throw sam::local::LocalInputError(
          "adaptive successor prototype must own its complete bond axis");
    }
    auto extents = shape.extents();
    auto begin = range.begin();
    auto extent = range.extent();
    extents.at(bond_axis) = retained_rank;
    extent.at(bond_axis) = retained_rank;
    const auto successor_shape =
        BuildTensorShape(std::move(extents), DistributedScalarType::kComplex128);
    const auto successor_shard = BuildLogicalTensorShard(
        {shard.shard_id(), shard.block_id(), shard.generation(),
         successor_shape,
         BuildTensorIndexRange(successor_shape, std::move(begin),
                               std::move(extent)),
         shard.process_group_id(), shard.owner_rank(), 0});
    materialized.push_back(successor_shard);
  }
  return BuildGateLayout(prototype.version(), prototype.process_group_id(),
                         prototype.world_size(), std::move(materialized), true);
}

}  // namespace

GateLayout AdaptiveOccurrencePlanInput::BuildLeftSuccessorLayout(
    std::size_t retained_rank) const {
  return MaterializeSuccessorLayout(impl_->left_successor_layout,
                                    retained_rank, 2);
}

GateLayout AdaptiveOccurrencePlanInput::BuildRightSuccessorLayout(
    std::size_t retained_rank) const {
  return MaterializeSuccessorLayout(impl_->right_successor_layout,
                                    retained_rank, 0);
}

const std::vector<double> &AdaptiveOccurrencePlanInput::middle_lambda()
    const noexcept { return impl_->middle_lambda; }
const std::optional<sam::local::TruncationConfig> &
AdaptiveOccurrencePlanInput::truncation() const noexcept {
  return impl_->truncation;
}
std::size_t AdaptiveOccurrencePlanInput::publication_reserve_bytes()
    const noexcept { return impl_->publication_reserve_bytes; }
DistributedPublicationClass AdaptiveOccurrencePlanInput::publication_class()
    const noexcept { return impl_->publication_class; }

AdaptiveOccurrencePlanInput BuildAdaptiveOccurrencePlanInput(
    AdaptiveOccurrencePlanInputSource source) {
  if (source.schedule_version.empty() || source.maximum_chunk_elements == 0 ||
      source.reserved_local_core_gather_event_id == 0 ||
      source.shape == nullptr || source.left_gate_layout == nullptr ||
      source.right_gate_layout == nullptr ||
      source.left_factorization_layout == nullptr ||
      source.right_factorization_layout == nullptr ||
      source.core_layout == nullptr ||
      source.left_successor_layout == nullptr ||
      source.right_successor_layout == nullptr ||
      source.middle_lambda.empty() ||
      source.common_events.local_core_gather.has_value() ||
      source.left_gate_layout->shards().empty() ||
      source.right_gate_layout->shards().empty()) {
    throw sam::local::LocalInputError(
        "adaptive occurrence logical input is incomplete");
  }
  const detail::PhysicalEndpointMap left_endpoint(
      source.left_gate_layout->shards().front().global_shape().extents()[1],
      source.left_target_local_position);
  const detail::PhysicalEndpointMap right_endpoint(
      source.right_gate_layout->shards().front().global_shape().extents()[1],
      source.right_target_local_position);
  static_cast<void>(left_endpoint);
  static_cast<void>(right_endpoint);
  return AdaptiveOccurrencePlanInput(
      std::make_unique<AdaptiveOccurrencePlanInput::Impl>(source));
}

ReplanRequired::ReplanRequired(
    std::string message,
    sam::resource::AdaptiveCoreSvdOperationIdentity operation,
    std::uint64_t selected_plan_fingerprint,
    std::uint64_t agreed_failure_phase,
    std::uint64_t feedback_fingerprint)
    : sam::local::ResourceLimit(std::move(message)),
      operation_(std::move(operation)),
      selected_plan_fingerprint_(selected_plan_fingerprint),
      agreed_failure_phase_(agreed_failure_phase),
      feedback_fingerprint_(feedback_fingerprint) {}
const sam::resource::AdaptiveCoreSvdOperationIdentity &
ReplanRequired::operation() const noexcept { return operation_; }
std::uint64_t ReplanRequired::selected_plan_fingerprint() const noexcept {
  return selected_plan_fingerprint_;
}
std::uint64_t ReplanRequired::agreed_failure_phase() const noexcept {
  return agreed_failure_phase_;
}
std::uint64_t ReplanRequired::feedback_fingerprint() const noexcept {
  return feedback_fingerprint_;
}

namespace {

std::uint64_t StateFingerprint(const DistributedBlockMps &state) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, state.source_circuit_fingerprint());
  HashU64(&hash, state.partition_generation());
  HashU64(&hash, state.state_generation());
  HashString(&hash, state.process_group_id());
  for (const auto &shard : state.manifest()) {
    HashU64(&hash, shard.shard_id());
    HashU64(&hash, shard.block_id());
    HashU64(&hash, shard.checksum());
  }
  return hash;
}

std::uint64_t DoubleBits(const double value) noexcept {
  static_assert(sizeof(double) == sizeof(std::uint64_t));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void HashScheduleEvents(std::uint64_t *hash,
                        const FixedPartitionScheduleEvents &events) {
  HashU64(hash, events.left_redistribution);
  HashU64(hash, events.right_redistribution);
  HashU64(hash, events.left_orthogonalization);
  HashU64(hash, events.right_orthogonalization);
  HashU64(hash, events.core_construction);
  HashU64(hash, events.local_core_gather.has_value() ? 1U : 0U);
  HashU64(hash, events.local_core_gather.value_or(0));
  HashU64(hash, events.core_svd);
  HashU64(hash, events.left_back_transform);
  HashU64(hash, events.right_back_transform);
  HashU64(hash, events.left_reverse_redistribution);
  HashU64(hash, events.right_reverse_redistribution);
  HashU64(hash, events.candidate_construction);
  HashU64(hash, events.manifest_exchange);
  HashU64(hash, events.candidate_agreement);
  HashU64(hash, events.commit_ready);
}

std::uint64_t AdaptiveOccurrencePlanningInputFingerprint(
    const AdaptiveOccurrencePlanInput &input,
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state) {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.adaptive-occurrence.planning-input.v2");
  HashU64(&hash, StateFingerprint(state));
  HashU64(&hash, CanonicalCrossBlockTaskFingerprint(task));
  HashString(&hash, input.schedule_version());
  HashU64(&hash, input.partition_fingerprint());
  HashU64(&hash, input.local_root_logical_rank());
  HashU64(&hash, input.maximum_chunk_elements());
  HashU64(&hash, input.left_target_local_position());
  HashU64(&hash, input.right_target_local_position());
  HashU64(&hash, input.reserved_local_core_gather_event_id());
  HashScheduleEvents(&hash, input.common_events());
  const auto &shape = input.shape();
  HashU64(&hash, shape.left_site_count());
  HashU64(&hash, shape.right_site_count());
  HashU64(&hash, shape.chi_left());
  HashU64(&hash, shape.chi_middle());
  HashU64(&hash, shape.chi_right());
  HashU64(&hash, input.left_gate_layout().fingerprint());
  HashU64(&hash, input.right_gate_layout().fingerprint());
  HashU64(&hash, input.left_factorization_layout().fingerprint());
  HashU64(&hash, input.right_factorization_layout().fingerprint());
  HashU64(&hash, input.core_layout().fingerprint());
  HashU64(&hash, input.left_successor_layout().fingerprint());
  HashU64(&hash, input.right_successor_layout().fingerprint());
  HashU64(&hash, input.middle_lambda().size());
  for (const double value : input.middle_lambda()) {
    HashU64(&hash, DoubleBits(value));
  }
  HashU64(&hash, input.truncation().has_value() ? 1U : 0U);
  if (input.truncation().has_value()) {
    HashU64(&hash, input.truncation()->dmax);
    HashU64(&hash, DoubleBits(input.truncation()->trunc_tol));
    if(input.truncation()->fixed_rank)HashU64(&hash,UINT64_C(0x424f4e444f4e4c59));
  }
  HashU64(&hash, input.publication_reserve_bytes());
  HashU64(&hash, static_cast<std::uint64_t>(input.publication_class()));
  return hash;
}

void AgreeAdaptiveOccurrencePlanningInput(
    const RuntimeCapabilitySnapshot &snapshot,
    const std::uint64_t planning_input_fingerprint,
    const std::uint64_t state_generation,
    CollectiveTransport &transport) {
  const auto event =
      StringFingerprint("sam.adaptive-occurrence.planning-input-agreement.v1");
  const auto key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), planning_input_fingerprint, event,
       0, state_generation});
  const auto agreed = transport.Agree(key, NoDistributedFailure());
  if (!agreed.ok()) {
    throw sam::local::InternalFault(
        "adaptive occurrence planning input does not agree across ranks");
  }
}

std::uint64_t ManifestFingerprint(const DistributedBlockMps &state) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.adaptive-occurrence.manifest.v1");
  for (const auto &shard : state.manifest()) {
    HashU64(&hash, shard.shard_id());
    HashU64(&hash, shard.block_id());
    HashU64(&hash, shard.checksum());
  }
  return hash;
}

std::vector<std::size_t> GatherRankResidentBytes(
    std::size_t local, std::uint64_t binding,
    const RuntimeCapabilitySnapshot &snapshot,
    CollectiveTransport &transport) {
  const auto event =
      StringFingerprint("sam.adaptive-occurrence.rank-resident-vector.v2");
  const auto require_phase = [&](const DistributedFailureRecord &agreed) {
    if (agreed.ok()) return;
    if (agreed.code() == DistributedFailureCode::kResource &&
        agreed.event_id() == event &&
        (agreed.phase_ordinal() == 0 || agreed.phase_ordinal() == 2)) {
      throw sam::local::ResourceLimit(
          "adaptive rank resident metadata allocation failed");
    }
    throw sam::local::InternalFault(
        "adaptive rank resident metadata protocol failed");
  };
  const auto preparation_key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), binding, event, 0, 0});
  std::optional<FixedMetadataWords> local_words;
  auto local_preparation = NoDistributedFailure();
  try {
    InvokeRankResidentAllocationProbe();
    local_words.emplace(
        FixedMetadataWords{static_cast<std::uint64_t>(local)});
  } catch (const std::bad_alloc &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event,
        0);
  }
  require_phase(transport.Agree(preparation_key, local_preparation));

  const auto exchange_key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), binding, event, 1, 0});
  const FixedMetadataWords gathered = transport.ExchangeFixedWords(
      exchange_key, *local_words, 1);

  std::optional<std::vector<std::size_t>> rank_resident_bytes;
  auto local_terminal = NoDistributedFailure();
  try {
    InvokeRankResidentAllocationProbe();
    const std::size_t expected = ValidateFixedMetadataWordCounts(
        1, 1, transport.logical_size());
    bool valid = gathered.size() == expected;
    rank_resident_bytes.emplace();
    rank_resident_bytes->reserve(gathered.size());
    if (valid) {
      for (const auto word : gathered) {
        if (word > static_cast<std::uint64_t>(
                       std::numeric_limits<std::size_t>::max())) {
          valid = false;
          break;
        }
        rank_resident_bytes->push_back(static_cast<std::size_t>(word));
      }
    }
    if (!valid) {
      local_terminal = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch,
          transport.logical_rank(), event, 2);
    }
  } catch (const std::bad_alloc &) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event,
        2);
  }
  const auto terminal_key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), binding, event, 2, 0});
  require_phase(transport.Agree(terminal_key, local_terminal));
  return std::move(*rank_resident_bytes);
}

enum class AgreedResourceOutcome {
  kResourceRejected,
  kAllocatorFailure,
};

struct AgreedResourceFailure {
  AgreedResourceOutcome outcome;
  std::uint64_t phase;
};

class CollectiveSafeResourceFailure final : public std::exception {
 public:
  CollectiveSafeResourceFailure(AgreedResourceOutcome outcome,
                                std::uint64_t phase,
                                std::size_t failing_rank) noexcept
      : outcome_(outcome), phase_(phase), failing_rank_(failing_rank) {}
  const char *what() const noexcept override {
    return "collective-safe adaptive occurrence resource failure";
  }
  AgreedResourceOutcome outcome() const noexcept { return outcome_; }
  std::uint64_t phase() const noexcept { return phase_; }
  std::size_t failing_rank() const noexcept { return failing_rank_; }

 private:
  AgreedResourceOutcome outcome_;
  std::uint64_t phase_;
  std::size_t failing_rank_;
};

template <typename Operation>
auto RunAgreedPrecommitPhase(
    const RuntimeCapabilitySnapshot &snapshot,
    const std::uint64_t schedule_binding,
    const std::uint64_t state_generation, const std::uint64_t event,
    const std::uint64_t agreement_phase,
    const std::uint64_t resource_failure_phase,
    const std::uint64_t allocator_failure_phase,
    CollectiveTransport &transport, Operation operation) {
  using Result = decltype(operation());
  std::optional<Result> result;
  std::optional<AgreedResourceOutcome> local_resource_outcome;
  std::optional<CollectiveSafeResourceFailure> nested_resource_failure;
  auto local = NoDistributedFailure();
  try {
    result.emplace(operation());
  } catch (const CollectiveSafeResourceFailure &failure) {
    nested_resource_failure.emplace(failure);
  } catch (const sam::local::ResourceLimit &) {
    local_resource_outcome = AgreedResourceOutcome::kResourceRejected;
  } catch (const std::bad_alloc &) {
    local_resource_outcome = AgreedResourceOutcome::kAllocatorFailure;
  } catch (const sam::local::NumericalFailure &error) {
#ifdef SAM_STAGE4_GENERIC_FACTORY_TEST_HOOKS
    std::cerr << "adaptive occurrence numerical diagnostic rank="
              << transport.logical_rank() << " event=" << event
              << " phase=" << agreement_phase
              << " message=" << error.what() << '\n';
#endif
    local = BuildDistributedFailure(
        DistributedFailureCode::kBackend, transport.logical_rank(), event,
        agreement_phase);
  } catch (const sam::local::LocalInputError &) {
    local = BuildDistributedFailure(
        DistributedFailureCode::kShape, transport.logical_rank(), event,
        agreement_phase);
  } catch (const sam::local::InternalFault &) {
    local = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), event, agreement_phase);
  } catch (...) {
    local = BuildDistributedFailure(
        DistributedFailureCode::kTransportFatal, transport.logical_rank(),
        event, agreement_phase);
  }

  const auto key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), schedule_binding, event,
       agreement_phase, state_generation});
  const auto agreed = transport.Agree(key, local);
  if (!agreed.ok()) {
    result.reset();
    if (agreed.code() == DistributedFailureCode::kBackend ||
        agreed.code() == DistributedFailureCode::kNonFinite) {
      throw sam::local::NumericalFailure(
          "adaptive occurrence numerical phase failed");
    }
    if (agreed.code() == DistributedFailureCode::kShape) {
      throw sam::local::LocalInputError(
          "adaptive occurrence shape phase failed");
    }
    throw sam::local::InternalFault(
        "adaptive occurrence protocol phase failed");
  }
  if (nested_resource_failure.has_value()) {
    throw *nested_resource_failure;
  }
  const auto agree_resource_phase = [&](const std::uint64_t phase,
                                        const AgreedResourceOutcome outcome) {
    const auto resource_key = BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule_binding, event, phase,
         state_generation});
    const auto local_resource =
        local_resource_outcome.has_value() &&
                *local_resource_outcome == outcome
            ? BuildDistributedFailure(
                  DistributedFailureCode::kResource,
                  transport.logical_rank(), resource_key.event_id(),
                  resource_key.phase_ordinal())
            : NoDistributedFailure();
    const auto agreed_resource = transport.Agree(resource_key, local_resource);
    if (agreed_resource.ok()) return;
    result.reset();
    if (agreed_resource.code() != DistributedFailureCode::kResource ||
        agreed_resource.event_id() != resource_key.event_id() ||
        agreed_resource.phase_ordinal() != resource_key.phase_ordinal()) {
      throw sam::local::InternalFault(
          "adaptive occurrence resource phase failed");
    }
    throw CollectiveSafeResourceFailure(
        outcome, phase, agreed_resource.logical_rank());
  };
  agree_resource_phase(resource_failure_phase,
                       AgreedResourceOutcome::kResourceRejected);
  agree_resource_phase(allocator_failure_phase,
                       AgreedResourceOutcome::kAllocatorFailure);
  if (!result.has_value()) {
    throw sam::local::InternalFault(
        "adaptive occurrence agreed result disappeared");
  }
  return std::move(*result);
}

void AgreeDistributedRetentionBinding(
    const RuntimeCapabilitySnapshot &snapshot,
    const FixedPartitionExecutionSchedule &schedule,
    const DistributedSvdRetentionPlan &retention_plan,
    CollectiveTransport &transport,
    const std::uint64_t allocator_failure_phase) {
  const auto *source_plan = schedule.distributed_svd_plan();
  const std::uint64_t event = StringFingerprint(
      "sam.adaptive-occurrence.distributed-retention-binding.v1");
  const auto operation_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule.fingerprint(), event,
         phase, schedule.state_generation()});
  };
  const auto require_phase = [&](const DistributedFailureRecord &agreed) {
    if (agreed.ok()) return;
    if (agreed.code() == DistributedFailureCode::kResource &&
        agreed.event_id() == event &&
        (agreed.phase_ordinal() == 0 || agreed.phase_ordinal() == 2)) {
      throw CollectiveSafeResourceFailure(
          AgreedResourceOutcome::kAllocatorFailure,
          allocator_failure_phase, agreed.logical_rank());
    }
    throw sam::local::InternalFault(
        "distributed retention authority does not agree across ranks");
  };

  std::optional<FixedMetadataWords> local;
  auto local_preparation = NoDistributedFailure();
  try {
    if (source_plan == nullptr ||
        retention_plan.source_plan_fingerprint() !=
            source_plan->fingerprint()) {
      throw sam::local::LocalInputError(
          "distributed retention authority belongs to another SVD plan");
    }
    local.emplace(FixedMetadataWords{
        UINT64_C(1), retention_plan.source_plan_fingerprint(),
        retention_plan.fingerprint(),
        static_cast<std::uint64_t>(
            retention_plan.decision().retained_rank())});
  } catch (const std::bad_alloc &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 0);
  } catch (const sam::local::LocalInputError &) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kShape, transport.logical_rank(), event, 0);
  } catch (...) {
    local_preparation = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
        event, 0);
  }
  require_phase(transport.Agree(operation_key(0), local_preparation));
  if (!local.has_value()) {
    throw sam::local::InternalFault(
        "distributed retention authority preparation disappeared");
  }

  const auto gathered = transport.ExchangeFixedWords(
      operation_key(1), *local, local->size());
  auto local_terminal = NoDistributedFailure();
  try {
    const std::size_t expected = ValidateFixedMetadataWordCounts(
        local->size(), local->size(), transport.logical_size());
    bool exact = gathered.size() == expected;
    for (std::size_t rank = 0; exact && rank < transport.logical_size();
         ++rank) {
      const auto begin = gathered.begin() + static_cast<std::ptrdiff_t>(
                                                 rank * local->size());
      exact = std::equal(local->begin(), local->end(), begin);
    }
    if (!exact) {
      local_terminal = BuildDistributedFailure(
          DistributedFailureCode::kProtocolMismatch,
          transport.logical_rank(), event, 2);
    }
  } catch (const std::bad_alloc &) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kResource, transport.logical_rank(), event, 2);
  } catch (...) {
    local_terminal = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
        event, 2);
  }
  require_phase(transport.Agree(operation_key(2), local_terminal));
}

struct PreparedOccurrenceInput final {
  std::uint64_t initial_generation;
  std::uint64_t initial_manifest;
  std::size_t initial_resident;
  std::size_t initial_workspace;
  std::unique_ptr<AdaptiveOccurrencePlanInput> input;
};

static_assert(std::is_nothrow_move_constructible_v<PreparedOccurrenceInput>);

struct PreparedOccurrenceEntry final {
  std::uint64_t initial_generation;
  std::uint64_t initial_manifest;
  std::size_t initial_resident;
  std::size_t initial_workspace;
  std::unique_ptr<AdaptiveOccurrencePlanInput> input;
  std::size_t local_index;
  std::optional<std::size_t> distributed_index;
  std::unique_ptr<sam::resource::CoreSvdPlan> local_bound;
  std::unique_ptr<sam::resource::CoreSvdPlan> distributed_bound;
  std::unique_ptr<FixedPartitionExecutionSchedule> local_schedule;
  std::unique_ptr<FixedPartitionExecutionSchedule> distributed_schedule;
};

static_assert(std::is_nothrow_move_constructible_v<PreparedOccurrenceEntry>);

constexpr std::uint64_t kRuntimeResidentPreflightPhase = 1;
constexpr std::uint64_t kRuntimeWorkspacePreflightPhase = 2;
constexpr std::uint64_t kLeftSourceResourcePhase = 3;
constexpr std::uint64_t kLeftSourceAllocatorPhase = 4;
constexpr std::uint64_t kRightSourceResourcePhase = 5;
constexpr std::uint64_t kRightSourceAllocatorPhase = 6;
constexpr std::uint64_t kLeftOrthogonalizationResourcePhase = 7;
constexpr std::uint64_t kLeftOrthogonalizationAllocatorPhase = 8;
constexpr std::uint64_t kRightOrthogonalizationResourcePhase = 9;
constexpr std::uint64_t kRightOrthogonalizationAllocatorPhase = 10;
constexpr std::uint64_t kCoreConstructionResourcePhase = 11;
constexpr std::uint64_t kCoreConstructionAllocatorPhase = 12;
constexpr std::uint64_t kSelectedSvdRetentionResourcePhase = 13;
constexpr std::uint64_t kSelectedSvdRetentionAllocatorPhase = 14;
constexpr std::uint64_t kBackTransformResourcePhase = 15;
constexpr std::uint64_t kBackTransformAllocatorPhase = 16;
constexpr std::uint64_t kSuccessorMaterializationResourcePhase = 17;
constexpr std::uint64_t kSuccessorMaterializationAllocatorPhase = 18;

struct RuntimeMemoryRequirement final {
  std::size_t additional_resident_bytes;
  std::size_t additional_workspace_bytes;
};

using RuntimeMemoryAuthority =
    std::vector<std::vector<RuntimeMemoryRequirement>>;

struct RankedMemoryPhase final {
  AdaptiveOccurrenceMemoryPhaseRecord record;
  RuntimeMemoryRequirement runtime;
};

std::size_t RequiredResidentBytes(
    const std::vector<RuntimeMemoryRequirement> &requirements) {
  std::size_t required = 0;
  for (const auto &requirement : requirements) {
    required = std::max(required, requirement.additional_resident_bytes);
  }
  return required;
}

std::size_t RequiredWorkspaceBytes(
    const std::vector<RuntimeMemoryRequirement> &requirements) {
  std::size_t required = 0;
  for (const auto &requirement : requirements) {
    required = std::max(required, requirement.additional_workspace_bytes);
  }
  return required;
}

std::optional<AgreedResourceFailure> AgreeRuntimeResourcePreflight(
    const std::size_t phase_count,
    const RuntimeMemoryAuthority &requirements_by_rank,
    std::uint64_t schedule_fingerprint, std::uint64_t state_generation,
    const RuntimeCapabilitySnapshot &snapshot,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport,
    std::optional<std::size_t> maximum_temporary_bytes = std::nullopt) {
  const std::uint64_t event =
      StringFingerprint("sam.adaptive-occurrence.resource-preflight.v1");
  std::uint64_t local_failure_phase = 0;
  auto local_protocol = NoDistributedFailure();
  try {
    if (phase_count == 0 ||
        requirements_by_rank.size() != transport.logical_size() ||
        transport.logical_rank() >= requirements_by_rank.size() ||
        std::any_of(requirements_by_rank.begin(),
                    requirements_by_rank.end(),
                    [&](const auto &requirements) {
                      return requirements.size() != phase_count;
                    })) {
      throw sam::local::InternalFault(
          "adaptive occurrence runtime memory authority is incomplete");
    }
    const auto &requirements =
        requirements_by_rank[transport.logical_rank()];
    if (maximum_temporary_bytes) {
      std::size_t numerical_allowance = 0;
      for (const auto& requirement : requirements) {
        const auto bytes = sam::local::CheckedAdd({requirement.additional_resident_bytes,
                                                   requirement.additional_workspace_bytes});
        numerical_allowance = std::max(numerical_allowance, bytes);
        if (bytes > *maximum_temporary_bytes) {
          throw sam::local::ResourceLimit(
              "world occurrence exceeds frozen temporary allowance");
        }
      }
      // Retain this allowance for metadata growth in later reverse planning.
      // The ledger already holds metadata, so its headroom check below adds
      // only the selected numerical phase requirements.
      SetRouteNumericalAllowance(numerical_allowance);
    }
    const auto headroom = ledger->available_headroom();
    if (RequiredResidentBytes(requirements) >
        headroom.available_resident_bytes) {
      local_failure_phase = kRuntimeResidentPreflightPhase;
    } else if (RequiredWorkspaceBytes(requirements) >
               headroom.available_workspace_bytes) {
      local_failure_phase = kRuntimeWorkspacePreflightPhase;
    }
  } catch (const sam::local::ResourceLimit &) {
    local_failure_phase = kRuntimeWorkspacePreflightPhase;
  } catch (const std::bad_alloc &) {
    local_failure_phase = kRuntimeWorkspacePreflightPhase;
  } catch (...) {
    const auto protocol_key = BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule_fingerprint, event, 0,
         state_generation});
    local_protocol = BuildDistributedFailure(
        DistributedFailureCode::kProtocolMismatch, transport.logical_rank(),
        protocol_key.event_id(), protocol_key.phase_ordinal());
  }
  const auto protocol_key = BuildCollectiveOperationKey(
      {snapshot.process_group_fingerprint(), schedule_fingerprint, event, 0,
       state_generation});
  if (!transport.Agree(protocol_key, local_protocol).ok()) {
    throw sam::local::InternalFault(
        "adaptive occurrence resource preflight agreement failed");
  }
  for (const std::uint64_t phase : {kRuntimeResidentPreflightPhase,
                                    kRuntimeWorkspacePreflightPhase}) {
    const auto key = BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule_fingerprint, event,
         phase, state_generation});
    const auto local =
        local_failure_phase == phase
            ? BuildDistributedFailure(
                  DistributedFailureCode::kResource,
                  transport.logical_rank(), key.event_id(),
                  key.phase_ordinal())
            : NoDistributedFailure();
    const auto agreed = transport.Agree(key, local);
    if (agreed.ok()) continue;
    if (agreed.code() != DistributedFailureCode::kResource ||
        agreed.event_id() != key.event_id() ||
        agreed.phase_ordinal() != key.phase_ordinal()) {
      throw sam::local::InternalFault(
          "adaptive occurrence resource preflight agreement failed");
    }
    return AgreedResourceFailure{
        AgreedResourceOutcome::kResourceRejected, phase};
  }
  return std::nullopt;
}

const RuntimeCapabilityRecord &FindSnapshotCapability(
    const RuntimeCapabilitySnapshot &snapshot,
    const sam::resource::CoreSvdPlanningCandidate &candidate) {
  const auto &request = candidate.resource().request();
  for (const auto &record : snapshot.capabilities()) {
    if (record.mapping_id() == request.mapping_id() &&
        record.layout_version() == request.layout_version() &&
        record.backend_id() == candidate.capability()->backend_id()) {
      return record;
    }
  }
  throw sam::local::InternalFault(
      "selected core SVD capability escaped the frozen snapshot");
}

std::uint64_t BoundPlanFingerprint(
    const sam::resource::CoreSvdPlan &plan) noexcept {
  return StringFingerprint(sam::resource::DescribeCoreSvdPlan(plan));
}

std::size_t EffectiveBudget(
    const sam::resource::FactorizationMappingRequest &request,
    const sam::resource::ResourceEnvelope &resources) noexcept {
  return request.memory_tier() == sam::resource::MemoryTier::kHbm
             ? resources.hbm_bytes_per_rank()
             : resources.ddr_bytes_per_rank();
}

RankedMemoryPhase MakePhase(
    sam::resource::CoreSvdPlacement placement,
    AdaptiveOccurrenceMemoryPhase phase,
    sam::resource::AdaptiveCoreSvdMemoryBreakdownInput components,
    bool exact_workspace, std::size_t additional_resident_bytes,
    std::size_t additional_workspace_bytes) {
  return {{placement, phase, components,
           sam::local::CheckedAdd(
               {components.current_resident_shards_bytes,
                components.candidate_rollback_bytes,
                components.orthogonalization_bytes,
                components.core_input_bytes,
                components.backend_workspace_bytes,
                components.output_factors_bytes,
                components.redistribution_staging_bytes,
                components.communication_staging_bytes,
                components.publication_reserve_bytes}),
           exact_workspace},
          {additional_resident_bytes, additional_workspace_bytes}};
}

struct CandidateMemoryModel {
  std::vector<AdaptiveOccurrenceMemoryPhaseRecord> phases;
  RuntimeMemoryAuthority runtime_requirements_by_rank;
  std::uint64_t authority_fingerprint;
  std::size_t maximum_retained_rank;
};

struct PreparedReplanTransition final {
  sam::resource::AdaptiveCoreSvdFeedbackState next_feedback;
  std::uint64_t next_ordinal;
  std::uint64_t revision;
  FixedMetadataWords metadata;
  std::exception_ptr exception;
};

static_assert(std::is_nothrow_move_constructible_v<PreparedReplanTransition>);
static_assert(std::is_nothrow_move_assignable_v<
              sam::resource::AdaptiveCoreSvdFeedbackState>);

constexpr std::size_t kReplanSemanticPhaseCount = 18;

std::size_t ReplanTransitionIndex(const AgreedResourceFailure &failure) {
  if (failure.phase == 0 || failure.phase > kReplanSemanticPhaseCount) {
    throw sam::local::InternalFault(
        "adaptive occurrence replan phase is outside the frozen protocol");
  }
  const std::size_t outcome_offset =
      failure.outcome == AgreedResourceOutcome::kAllocatorFailure
          ? kReplanSemanticPhaseCount
          : 0;
  return outcome_offset + static_cast<std::size_t>(failure.phase - 1);
}

std::uint64_t ReplanFeedbackFingerprint(
    const sam::resource::AdaptiveCoreSvdFeedbackState &feedback,
    const sam::resource::AdaptiveCoreSvdOperationIdentity &identity) noexcept {
  std::uint64_t hash = kFnvOffset;
  HashString(&hash, "sam.adaptive-occurrence.replan-feedback.v1");
  HashU64(&hash, feedback.family_entry_count());
  HashU64(&hash, feedback.calibration_ppm_for(identity).value_or(0));
  HashU64(&hash,
          feedback.forced_distributed_remaining_for(identity).value_or(0));
  HashU64(&hash, feedback.low_water_count_for(identity).value_or(0));
  HashU64(&hash,
          feedback.last_observation_ordinal_for(identity).value_or(0));
  HashU64(
      &hash,
      feedback.last_selected_placement_for(identity).has_value()
          ? static_cast<std::uint64_t>(
                *feedback.last_selected_placement_for(identity)) + 1U
          : 0U);
  return hash;
}

void AgreePreparedReplanTransition(
    const RuntimeCapabilitySnapshot &snapshot,
    const FixedPartitionExecutionSchedule &schedule,
    const PreparedReplanTransition &transition, bool entry_state_unchanged,
    CollectiveTransport &transport) {
  const std::uint64_t event = StringFingerprint(
      "sam.adaptive-occurrence.replan-transaction.v1");
  const auto operation_key = [&](const std::uint64_t phase) {
    return BuildCollectiveOperationKey(
        {snapshot.process_group_fingerprint(), schedule.fingerprint(), event,
         phase, schedule.state_generation()});
  };
  const auto preparation_key = operation_key(0);
  const bool prepared = entry_state_unchanged && transition.exception != nullptr &&
                        transition.metadata.size() == 7;
  const auto preparation = transport.Agree(
      preparation_key, ProtocolStatus(prepared, transport, preparation_key));
  if (!preparation.ok()) {
    throw sam::local::InternalFault(
        "adaptive occurrence replan preparation does not agree");
  }

  const auto gathered = transport.ExchangeFixedWords(
      operation_key(1), transition.metadata, transition.metadata.size());
  const std::size_t expected = ValidateFixedMetadataWordCounts(
      transition.metadata.size(), transition.metadata.size(),
      transport.logical_size());
  bool exact = gathered.size() == expected;
  for (std::size_t rank = 0; exact && rank < transport.logical_size(); ++rank) {
    const auto begin = gathered.begin() + static_cast<std::ptrdiff_t>(
                                               rank * transition.metadata.size());
    exact = std::equal(transition.metadata.begin(), transition.metadata.end(),
                       begin);
  }
  const auto terminal_key = operation_key(2);
  const auto terminal = transport.Agree(
      terminal_key, ProtocolStatus(exact, transport, terminal_key));
  if (!terminal.ok()) {
    throw sam::local::InternalFault(
        "adaptive occurrence replan transition does not agree");
  }
}

struct PreparedOccurrenceSelection final {
  std::unique_ptr<CandidateMemoryModel> local_memory_model;
  std::unique_ptr<CandidateMemoryModel> distributed_memory_model;
  std::unique_ptr<sam::resource::AdaptiveCoreSvdCandidate> local_candidate;
  std::unique_ptr<sam::resource::AdaptiveCoreSvdCandidate>
      distributed_candidate;
  std::unique_ptr<sam::resource::AdaptiveCoreSvdSelection> selection;
  std::uint64_t candidate_set_fingerprint;
  std::vector<PreparedReplanTransition> replan_transitions;
};

static_assert(std::is_nothrow_move_constructible_v<PreparedOccurrenceSelection>);

struct PreparedBackTransform final {
  std::unique_ptr<DistributedSvdBackTransformCandidate> candidate;
  std::size_t workspace_bytes;
  std::size_t candidate_resident_bytes;
};

static_assert(std::is_nothrow_move_constructible_v<PreparedBackTransform>);

struct PreparedSuccessorMaterialization final {
  std::unique_ptr<GateLayout> left_layout;
  std::unique_ptr<GateLayout> right_layout;
  std::unique_ptr<FactorizationToGateRedistributionPlan> left_reverse;
  std::unique_ptr<FactorizationToGateRedistributionPlan> right_reverse;
  AdaptiveOccurrencePostRetentionDiagnostics diagnostics;
};

static_assert(
    std::is_nothrow_move_constructible_v<PreparedSuccessorMaterialization>);

struct PreparedOccurrenceNumericalResult final {
  std::unique_ptr<DistributedSvdBackTransformCandidate> back_transform;
  PreparedSuccessorMaterialization successor;
  double reconstruction_residual;
  std::size_t retained_rank;
};

static_assert(
    std::is_nothrow_move_constructible_v<PreparedOccurrenceNumericalResult>);

struct PreparedSuccessfulOccurrenceCommit final {
  sam::resource::AdaptiveCoreSvdFeedbackState next_feedback;
  std::uint64_t next_ordinal;
  std::uint64_t revision;
  std::uint64_t retention_decision_fingerprint;
  std::uint64_t telemetry_receipt_fingerprint;
  AdaptiveOccurrenceDiagnostics diagnostics;
};

static_assert(std::is_nothrow_move_constructible_v<
              PreparedSuccessfulOccurrenceCommit>);
static_assert(std::is_nothrow_move_assignable_v<
              sam::resource::AdaptiveCoreSvdFeedbackState>);
static_assert(
    std::is_nothrow_move_assignable_v<AdaptiveOccurrenceDiagnostics>);
static_assert(std::is_nothrow_move_constructible_v<
              DistributedOccurrencePublicationReceipt>);

struct PreparedDistributedRetention final {
  std::unique_ptr<DistributedSvdRetentionPlan> plan;
  std::unique_ptr<DistributedRetainedSvdResult> result;
};

static_assert(
    std::is_nothrow_move_constructible_v<PreparedDistributedRetention>);

void HashMemoryComponents(
    std::uint64_t *hash,
    const sam::resource::AdaptiveCoreSvdMemoryBreakdownInput &value) noexcept {
  HashU64(hash, value.current_resident_shards_bytes);
  HashU64(hash, value.candidate_rollback_bytes);
  HashU64(hash, value.orthogonalization_bytes);
  HashU64(hash, value.core_input_bytes);
  HashU64(hash, value.backend_workspace_bytes);
  HashU64(hash, value.output_factors_bytes);
  HashU64(hash, value.redistribution_staging_bytes);
  HashU64(hash, value.communication_staging_bytes);
  HashU64(hash, value.publication_reserve_bytes);
}

RankedMemoryPhase SelectRankWiseMaximumPhase(
    std::vector<RankedMemoryPhase> candidates) {
  if (candidates.empty()) {
    throw sam::local::InternalFault(
        "adaptive occurrence memory phase has no rank view");
  }
  return *std::max_element(
      candidates.begin(), candidates.end(),
      [](const auto &left, const auto &right) {
        return left.record.simultaneous_bytes < right.record.simultaneous_bytes;
      });
}

std::vector<std::size_t> GatePayloadBytesByRank(const GateLayout &layout,
                                                std::size_t rank_count) {
  std::vector<std::size_t> bytes(rank_count, 0);
  for (const auto &shard : layout.shards()) {
    if (shard.owner_rank() >= rank_count) {
      throw sam::local::InternalFault(
          "adaptive gate memory owner is outside the process group");
    }
    bytes[shard.owner_rank()] = sam::local::CheckedAdd(
        {bytes[shard.owner_rank()],
         sam::local::CheckedMultiply(
             {shard.logical_range().element_count(), sizeof(sam::Complex)})});
  }
  return bytes;
}

std::vector<std::size_t> FactorizationMatrixBytesByRank(
    const FactorizationLayout &layout) {
  std::vector<std::size_t> bytes(layout.rank_order().size(), 0);
  for (const std::size_t logical_rank : layout.rank_order()) {
    if (logical_rank >= bytes.size()) {
      throw sam::local::InternalFault(
          "adaptive factorization memory rank is outside the process group");
    }
    bytes[logical_rank] = sam::local::CheckedMultiply(
        {BlockCyclicLocalElementCount(
             layout.global_matrix_shape(), layout.process_grid(),
             layout.tile_shape(), layout.rank_order(), logical_rank),
         sizeof(sam::Complex)});
  }
  return bytes;
}

std::size_t CheckedProviderWorkspace(std::size_t total,
                                     std::size_t output) {
  if (output > total) {
    throw sam::local::InternalFault(
        "adaptive provider output exceeds its total memory estimate");
  }
  return total - output;
}

struct BackTransformApplyMemory final {
  std::vector<OrthogonalizationApplyResourceEstimate> left;
  std::vector<OrthogonalizationApplyResourceEstimate> right;
  std::vector<std::size_t> peak_by_rank;
};

BackTransformApplyMemory PlanBackTransformApplyMemory(
    const FixedPartitionExecutionSchedule &schedule,
    const std::size_t retained_rank,
    const DistributedOrthogonalizationBackend &backend) {
  const auto &left = schedule.left_orthogonalization();
  const auto &right = schedule.right_orthogonalization();
  const auto core_shape = schedule.core_construction().core_shape();
  const std::size_t left_thin_rank = left.triangular_shape()[0];
  const std::size_t right_thin_rank = right.triangular_shape()[1];
  if (retained_rank == 0 || left_thin_rank == 0 || right_thin_rank == 0 ||
      core_shape[0] % left_thin_rank != 0 ||
      core_shape[1] % right_thin_rank != 0 ||
      left.rank_order() != right.rank_order()) {
    throw sam::local::InternalFault(
        "adaptive Apply-memory geometry is incompatible");
  }
  const std::size_t left_physical_extent = core_shape[0] / left_thin_rank;
  const std::size_t right_physical_extent = core_shape[1] / right_thin_rank;
  const auto left_input_shape = std::array<std::size_t, 2>{
      left_thin_rank,
      sam::local::CheckedMultiply({left_physical_extent, retained_rank})};
  const auto left_output_shape = std::array<std::size_t, 2>{
      left.implicit_shape()[0], left_input_shape[1]};
  const auto right_input_shape = std::array<std::size_t, 2>{
      sam::local::CheckedMultiply({retained_rank, right_physical_extent}),
      right_thin_rank};
  const auto right_output_shape = std::array<std::size_t, 2>{
      right_input_shape[0], right.implicit_shape()[1]};
  auto left_memory =
      backend.RankApplyMemory(left, left_input_shape, left_output_shape);
  auto right_memory =
      backend.RankApplyMemory(right, right_input_shape, right_output_shape);
  if (left_memory.size() != left.rank_order().size() ||
      right_memory.size() != left.rank_order().size()) {
    throw sam::local::InternalFault(
        "adaptive Apply-memory rank views disagree");
  }
  std::vector<std::size_t> peak_by_rank(left.rank_order().size(), 0);
  for (const std::size_t logical_rank : left.rank_order()) {
    peak_by_rank[logical_rank] =
        std::max(left_memory[logical_rank].total_staging_bytes,
                 right_memory[logical_rank].total_staging_bytes);
  }
  return {std::move(left_memory), std::move(right_memory),
          std::move(peak_by_rank)};
}

CandidateMemoryModel BuildMemoryPhases(
    sam::resource::CoreSvdPlacement placement,
    const FixedPartitionExecutionSchedule &schedule,
    const AdaptiveOccurrencePlanInput &input,
    const sam::local::CrossBlockGateTask &task,
    const std::vector<std::size_t> &current_resident_by_rank,
    const RuntimeCapabilityRecord &capability,
    const FixedPartitionBackendFactory &backends) {
  const auto &left = schedule.left_orthogonalization().estimate();
  const auto &right = schedule.right_orthogonalization().estimate();
  const auto &core = schedule.core_construction().estimate();
  const std::size_t left_output = sam::local::CheckedAdd(
      {left.implicit_factor_bytes_per_rank,
       left.triangular_factor_bytes_per_rank});
  const std::size_t right_output = sam::local::CheckedAdd(
      {right.implicit_factor_bytes_per_rank,
       right.triangular_factor_bytes_per_rank});
  const std::size_t all_factor_outputs =
      sam::local::CheckedAdd({left_output, right_output});
  const std::size_t implicit_factor_carry = sam::local::CheckedAdd(
      {left.implicit_factor_bytes_per_rank,
       right.implicit_factor_bytes_per_rank});
  const std::size_t left_provider_workspace = CheckedProviderWorkspace(
      left.total_peak_bytes_per_rank, left_output);
  const std::size_t right_provider_workspace = CheckedProviderWorkspace(
      right.total_peak_bytes_per_rank, right_output);
  const std::size_t core_workspace = sam::local::CheckedAdd(
      {core.temporary_bytes_per_rank,
       core.communication_staging_bytes_per_rank,
       core.safety_reserve_bytes_per_rank});
  const bool exact_workspace =
      placement == sam::resource::CoreSvdPlacement::kLocalNode
          ? backends.FindLocalCoreSvd(schedule.core_svd_backend_id()) != nullptr
          : capability.supports_exact_workspace();
  const std::size_t maximum_retained_rank =
      schedule.distributed_svd_plan() == nullptr
          ? std::min(schedule.core_construction().core_shape()[0],
                     schedule.core_construction().core_shape()[1])
          : schedule.distributed_svd_plan()->full_rank();
  const auto apply_memory = PlanBackTransformApplyMemory(
      schedule, maximum_retained_rank, backends.orthogonalization());
  const auto left_successor =
      input.BuildLeftSuccessorLayout(maximum_retained_rank);
  const auto right_successor =
      input.BuildRightSuccessorLayout(maximum_retained_rank);
  const auto left_reverse = PlanFactorizationToGateRedistribution(
      FactorizationToGateSide::kLeft, schedule.left_orthogonalization(),
      left_successor, task.left_block_id(), maximum_retained_rank,
      input.left_target_local_position(),
      input.maximum_chunk_elements(),
      schedule.events().left_reverse_redistribution);
  const auto right_reverse = PlanFactorizationToGateRedistribution(
      FactorizationToGateSide::kRight, schedule.right_orthogonalization(),
      right_successor, task.right_block_id(), maximum_retained_rank,
      input.right_target_local_position(),
      input.maximum_chunk_elements(),
      schedule.events().right_reverse_redistribution);
  if (left_reverse.destination_elements_per_rank().size() !=
      right_reverse.destination_elements_per_rank().size()) {
    throw sam::local::InternalFault(
        "adaptive reverse memory rank views disagree");
  }
  const std::size_t rank_count =
      left_reverse.destination_elements_per_rank().size();
  if (current_resident_by_rank.size() != rank_count) {
    throw sam::local::InternalFault(
        "adaptive resident memory rank views disagree");
  }
  if (apply_memory.peak_by_rank.size() != rank_count) {
    throw sam::local::InternalFault(
        "adaptive Apply-memory rank count disagrees with reverse planning");
  }
  const auto left_source_bytes =
      GatePayloadBytesByRank(input.left_gate_layout(), rank_count);
  const auto right_source_bytes =
      GatePayloadBytesByRank(input.right_gate_layout(), rank_count);
  const auto left_destination_bytes = FactorizationMatrixBytesByRank(
      input.left_factorization_layout());
  const auto right_destination_bytes = FactorizationMatrixBytesByRank(
      input.right_factorization_layout());
  if (left_destination_bytes.size() != rank_count ||
      right_destination_bytes.size() != rank_count) {
    throw sam::local::InternalFault(
        "adaptive factorization memory rank views disagree");
  }
  std::vector<std::size_t> reverse_destination_bytes(rank_count);
  for (std::size_t rank = 0; rank < rank_count; ++rank) {
    reverse_destination_bytes[rank] = sam::local::CheckedMultiply(
        {sam::local::CheckedAdd(
             {left_reverse.destination_elements_per_rank()[rank],
              right_reverse.destination_elements_per_rank()[rank]}),
         sizeof(sam::Complex)});
  }
  const std::size_t reverse_staging_bytes = sam::local::CheckedMultiply(
      {std::max(left_reverse.maximum_staging_elements(),
                right_reverse.maximum_staging_elements()),
       sizeof(sam::Complex)});

  std::optional<LocalCoreSvdMemoryPlan> local_memory;
  std::vector<DistributedFoldedSvdBackTransformRankMemory> folded_memory;
  if (placement == sam::resource::CoreSvdPlacement::kLocalNode) {
    const auto *math = backends.FindLocalCoreSvd(schedule.core_svd_backend_id());
    if (math == nullptr) {
      throw sam::local::InternalFault(
          "adaptive local memory authority backend disappeared");
    }
    sam::local::LapackExactFactorizationBackend lapack(*math);
    local_memory.emplace(
        PlanLocalCoreSvdMemory(schedule, input.core_layout(), lapack));
    if (local_memory->rank_memory().size() != rank_count) {
      throw sam::local::InternalFault(
          "adaptive local memory rank views disagree");
    }
  } else {
    if (schedule.distributed_svd_plan() == nullptr) {
      throw sam::local::InternalFault(
          "adaptive distributed memory authority plan disappeared");
    }
    folded_memory = PlanMaximumFoldedDistributedSvdBackTransformRankMemory(
        schedule, maximum_retained_rank, input.maximum_chunk_elements());
    if (folded_memory.size() != rank_count) {
      throw sam::local::InternalFault(
          "adaptive folded memory rank views disagree");
    }
  }

  const std::size_t left_redistribution_staging =
      schedule.left_redistribution().peak_staging_bytes_per_rank();
  const std::size_t right_redistribution_staging =
      schedule.right_redistribution().peak_staging_bytes_per_rank();
  const std::size_t core_known_resident_input = sam::local::CheckedAdd(
      {left.triangular_factor_bytes_per_rank,
       right.triangular_factor_bytes_per_rank,
       sam::local::CheckedMultiply(
           {input.middle_lambda().size(), sizeof(double)}),
       sam::local::CheckedMultiply({std::size_t{16}, sizeof(sam::Complex)})});
  if (core.resident_bytes_per_rank < core_known_resident_input) {
    throw sam::local::InternalFault(
        "adaptive core memory omits its known resident inputs");
  }
  const std::size_t core_extra_resident =
      core.resident_bytes_per_rank - core_known_resident_input;

  std::vector<AdaptiveOccurrenceMemoryPhaseRecord> phases;
  RuntimeMemoryAuthority runtime_requirements_by_rank(rank_count);
  phases.reserve(6);
  for (auto &requirements : runtime_requirements_by_rank) {
    requirements.reserve(6);
  }
  std::vector<RankedMemoryPhase> redistribution_rank_views;
  std::vector<RankedMemoryPhase> orthogonalization_rank_views;
  std::vector<RankedMemoryPhase> core_rank_views;
  std::vector<RankedMemoryPhase> svd_rank_views;
  std::vector<RankedMemoryPhase> fold_rank_views;
  std::vector<RankedMemoryPhase> reverse_rank_views;
  redistribution_rank_views.reserve(2 * rank_count);
  orthogonalization_rank_views.reserve(2 * rank_count);
  core_rank_views.reserve(rank_count);
  svd_rank_views.reserve(rank_count);
  fold_rank_views.reserve(rank_count);
  reverse_rank_views.reserve(rank_count);
  const auto append_selected = [&](std::vector<RankedMemoryPhase> views,
                                   const std::size_t views_per_rank) {
    if (views_per_rank == 0 ||
        views.size() !=
            sam::local::CheckedMultiply({rank_count, views_per_rank})) {
      throw sam::local::InternalFault(
          "adaptive occurrence runtime rank views are incomplete");
    }
    auto selected = SelectRankWiseMaximumPhase(views);
    phases.push_back(std::move(selected.record));
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
      RuntimeMemoryRequirement requirement{0, 0};
      for (std::size_t view = 0; view < views_per_rank; ++view) {
        const auto &candidate = views[rank * views_per_rank + view].runtime;
        requirement.additional_resident_bytes = std::max(
            requirement.additional_resident_bytes,
            candidate.additional_resident_bytes);
        requirement.additional_workspace_bytes = std::max(
            requirement.additional_workspace_bytes,
            candidate.additional_workspace_bytes);
      }
      runtime_requirements_by_rank[rank].push_back(requirement);
    }
  };
  for (std::size_t rank = 0; rank < rank_count; ++rank) {
    const std::size_t current_resident = current_resident_by_rank[rank];
    redistribution_rank_views.push_back(MakePhase(
        placement, AdaptiveOccurrenceMemoryPhase::kRedistribution,
        {current_resident, 0, 0, 0, 0, 0,
         sam::local::CheckedAdd({left_source_bytes[rank],
                                 left_destination_bytes[rank],
                                 left_redistribution_staging}),
         0, 0},
        exact_workspace, left_source_bytes[rank],
        sam::local::CheckedAdd(
            {left_destination_bytes[rank], left_redistribution_staging})));
    redistribution_rank_views.push_back(MakePhase(
        placement, AdaptiveOccurrenceMemoryPhase::kRedistribution,
        {current_resident, 0, left_output, 0, 0, 0,
         sam::local::CheckedAdd({right_source_bytes[rank],
                                 right_destination_bytes[rank],
                                 right_redistribution_staging}),
         0, 0},
        exact_workspace,
        sam::local::CheckedAdd({left_output, right_source_bytes[rank]}),
        sam::local::CheckedAdd(
            {right_destination_bytes[rank], right_redistribution_staging})));
    orthogonalization_rank_views.push_back(MakePhase(
        placement, AdaptiveOccurrenceMemoryPhase::kOrthogonalization,
        {current_resident, 0, 0, 0, left.total_peak_bytes_per_rank, 0,
         left_source_bytes[rank], 0, 0},
        exact_workspace,
        sam::local::CheckedAdd({left_source_bytes[rank], left_output}),
        left_provider_workspace));
    orthogonalization_rank_views.push_back(MakePhase(
        placement, AdaptiveOccurrenceMemoryPhase::kOrthogonalization,
        {current_resident, 0, left_output, 0,
         right.total_peak_bytes_per_rank, 0, right_source_bytes[rank], 0, 0},
        exact_workspace,
        sam::local::CheckedAdd(
            {left_output, right_source_bytes[rank], right_output}),
        right_provider_workspace));
    core_rank_views.push_back(MakePhase(
        placement, AdaptiveOccurrenceMemoryPhase::kCoreConstruction,
        {current_resident, 0, implicit_factor_carry,
         core.total_peak_bytes_per_rank, 0, 0, 0, 0, 0}, exact_workspace,
        sam::local::CheckedAdd(
            {all_factor_outputs, core.output_bytes_per_rank,
             core_extra_resident}),
        core_workspace));
  }
  append_selected(std::move(redistribution_rank_views), 2);
  append_selected(std::move(orthogonalization_rank_views), 2);
  append_selected(std::move(core_rank_views), 1);
  if (placement == sam::resource::CoreSvdPlacement::kLocalNode) {
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
      const std::size_t current_resident = current_resident_by_rank[rank];
      const auto &memory = local_memory->rank_memory()[rank];
      const std::size_t back_transform_staging =
          apply_memory.peak_by_rank[rank];
      const std::size_t candidate_tail = sam::local::CheckedAdd(
          {reverse_destination_bytes[rank],
           sam::local::CheckedMultiply(
               {maximum_retained_rank, sizeof(double)})});
      svd_rank_views.push_back(MakePhase(
          placement, AdaptiveOccurrenceMemoryPhase::kSvd,
          {current_resident, 0, all_factor_outputs,
           core.output_bytes_per_rank, memory.peak_bytes, 0, 0, 0, 0},
          exact_workspace,
          sam::local::CheckedAdd({all_factor_outputs,
                                  core.output_bytes_per_rank,
                                  memory.output_resident_bytes}),
          memory.transient_workspace_bytes));
      fold_rank_views.push_back(MakePhase(
          placement, AdaptiveOccurrenceMemoryPhase::kRetentionBackTransform,
          {current_resident, 0, all_factor_outputs, 0,
           back_transform_staging,
           sam::local::CheckedAdd(
                {memory.output_resident_bytes, candidate_tail}),
            0, 0, 0}, exact_workspace,
          sam::local::CheckedAdd(
              {all_factor_outputs, memory.output_resident_bytes,
               candidate_tail}),
          back_transform_staging));
      reverse_rank_views.push_back(MakePhase(
          placement,
          AdaptiveOccurrenceMemoryPhase::kReverseRedistributionCandidate,
          {current_resident, reverse_destination_bytes[rank],
            0, 0, 0, candidate_tail, reverse_staging_bytes, 0,
            0}, exact_workspace,
          sam::local::CheckedAdd(
              {reverse_destination_bytes[rank], candidate_tail}),
          reverse_staging_bytes));
    }
  } else {
    const auto &estimate = schedule.distributed_svd_plan()->estimate();
    const std::size_t provider_workspace = sam::local::CheckedAdd(
        {estimate.temporary_bytes_per_rank,
         estimate.communication_staging_bytes_per_rank,
         estimate.safety_reserve_bytes_per_rank});
    for (std::size_t rank = 0; rank < rank_count; ++rank) {
      const std::size_t current_resident = current_resident_by_rank[rank];
      const auto &folded = folded_memory[rank];
      const std::size_t back_transform_staging =
          apply_memory.peak_by_rank[rank];
      svd_rank_views.push_back(MakePhase(
          placement, AdaptiveOccurrenceMemoryPhase::kSvd,
          {current_resident, 0, all_factor_outputs, 0,
           estimate.total_peak_bytes_per_rank, 0, 0, 0, 0},
          exact_workspace,
          sam::local::CheckedAdd(
              {all_factor_outputs, estimate.resident_bytes_per_rank,
               estimate.output_bytes_per_rank}),
          provider_workspace));
      fold_rank_views.push_back(MakePhase(
          placement, AdaptiveOccurrenceMemoryPhase::kRetentionBackTransform,
          {current_resident, 0, all_factor_outputs, 0,
           sam::local::CheckedAdd(
               {folded.workspace_bytes, back_transform_staging}),
           sam::local::CheckedAdd(
                {estimate.output_bytes_per_rank,
                 folded.candidate_tail_resident_bytes}),
            0, 0, 0}, exact_workspace,
          sam::local::CheckedAdd(
              {all_factor_outputs, estimate.output_bytes_per_rank,
               folded.candidate_tail_resident_bytes}),
          sam::local::CheckedAdd(
              {folded.workspace_bytes, back_transform_staging})));
      reverse_rank_views.push_back(MakePhase(
          placement,
          AdaptiveOccurrenceMemoryPhase::kReverseRedistributionCandidate,
          {current_resident, reverse_destination_bytes[rank],
           0, 0, 0, folded.candidate_tail_resident_bytes,
            reverse_staging_bytes, 0, 0}, exact_workspace,
          sam::local::CheckedAdd({reverse_destination_bytes[rank],
                                  folded.candidate_tail_resident_bytes}),
          reverse_staging_bytes));
    }
  }
  append_selected(std::move(svd_rank_views), 1);
  append_selected(std::move(fold_rank_views), 1);
  append_selected(std::move(reverse_rank_views), 1);

  std::uint64_t authority = kFnvOffset;
  HashString(&authority, "sam.adaptive-occurrence.memory-authority.v4");
  HashU64(&authority, static_cast<std::uint64_t>(placement));
  HashU64(&authority, input.left_successor_layout().fingerprint());
  HashU64(&authority, input.right_successor_layout().fingerprint());
  HashU64(&authority, maximum_retained_rank);
  HashU64(&authority, left_successor.fingerprint());
  HashU64(&authority, right_successor.fingerprint());
  HashU64(&authority, left_reverse.fingerprint());
  HashU64(&authority, right_reverse.fingerprint());
  for (std::size_t rank = 0; rank < rank_count; ++rank) {
    HashU64(&authority, current_resident_by_rank[rank]);
    HashU64(&authority, left_source_bytes[rank]);
    HashU64(&authority, right_source_bytes[rank]);
    HashU64(&authority, left_destination_bytes[rank]);
    HashU64(&authority, right_destination_bytes[rank]);
    const auto &left_apply = apply_memory.left[rank];
    const auto &right_apply = apply_memory.right[rank];
    HashU64(&authority, left_apply.implicit_conversion_bytes);
    HashU64(&authority, left_apply.input_conversion_bytes);
    HashU64(&authority, left_apply.output_work_bytes);
    HashU64(&authority, left_apply.total_staging_bytes);
    HashU64(&authority, right_apply.implicit_conversion_bytes);
    HashU64(&authority, right_apply.input_conversion_bytes);
    HashU64(&authority, right_apply.output_work_bytes);
    HashU64(&authority, right_apply.total_staging_bytes);
    HashU64(&authority, apply_memory.peak_by_rank[rank]);
  }
  if (local_memory.has_value()) {
    HashU64(&authority, local_memory->fingerprint());
    for (const auto &rank : local_memory->rank_memory()) {
      HashU64(&authority, rank.dense_input_bytes);
      HashU64(&authority, rank.backend_workspace_bytes);
      HashU64(&authority, rank.output_resident_bytes);
      HashU64(&authority, rank.communication_staging_bytes);
      HashU64(&authority, rank.transient_workspace_bytes);
      HashU64(&authority, rank.peak_bytes);
    }
  } else {
    const auto &plan = *schedule.distributed_svd_plan();
    const auto &estimate = plan.estimate();
    HashU64(&authority, plan.fingerprint());
    HashU64(&authority, estimate.resident_bytes_per_rank);
    HashU64(&authority, estimate.temporary_bytes_per_rank);
    HashU64(&authority, estimate.output_bytes_per_rank);
    HashU64(&authority, estimate.communication_staging_bytes_per_rank);
    HashU64(&authority, estimate.safety_reserve_bytes_per_rank);
    HashU64(&authority, estimate.total_peak_bytes_per_rank);
    for (const auto &rank : folded_memory) {
      HashU64(&authority, rank.fold_input_bytes);
      HashU64(&authority, rank.transport_staging_bytes);
      HashU64(&authority, rank.apply_input_bytes);
      HashU64(&authority, rank.apply_output_bytes);
      HashU64(&authority, rank.candidate_tail_resident_bytes);
      HashU64(&authority, rank.workspace_bytes);
      HashU64(&authority, rank.peak_bytes);
    }
  }
  for (const auto bytes : reverse_destination_bytes) {
    HashU64(&authority, bytes);
  }
  HashU64(&authority, reverse_staging_bytes);
  for (std::size_t index = 0; index < phases.size(); ++index) {
    const auto &phase = phases[index];
    HashU64(&authority, static_cast<std::uint64_t>(phase.phase));
    HashMemoryComponents(&authority, phase.components);
    HashU64(&authority, phase.simultaneous_bytes);
    HashU64(&authority, phase.exact_workspace ? 1U : 0U);
  }
  for (std::size_t rank = 0; rank < runtime_requirements_by_rank.size();
       ++rank) {
    HashU64(&authority, rank);
    for (const auto &requirement : runtime_requirements_by_rank[rank]) {
      HashU64(&authority, requirement.additional_resident_bytes);
      HashU64(&authority, requirement.additional_workspace_bytes);
    }
  }
  return {std::move(phases), std::move(runtime_requirements_by_rank), authority,
          maximum_retained_rank};
}

sam::resource::AdaptiveCoreSvdCandidate BuildAdaptiveCandidate(
    const sam::resource::CoreSvdPlan &bound,
    const RuntimeCapabilitySnapshot &snapshot,
    const sam::resource::ResourceEnvelope &resources,
    const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
    const std::vector<AdaptiveOccurrenceMemoryPhaseRecord> &phases) {
  const auto &selected = bound.selected();
  const auto &request = selected.resource().request();
  const auto &capability = FindSnapshotCapability(snapshot, selected);
  const auto largest = std::max_element(
      phases.begin(), phases.end(),
      [](const auto &left, const auto &right) {
        return left.simultaneous_bytes < right.simultaneous_bytes;
      });
  const auto memory = sam::resource::BuildAdaptiveCoreSvdMemoryBreakdown(
      largest->components, policy);
  std::ostringstream scalar_abi;
  scalar_abi << "complex128:" << capability.complex128_bytes() << ':'
             << capability.complex128_alignment();
  std::uint64_t backend_build = kFnvOffset;
  HashString(&backend_build, capability.provider_version());
  HashString(&backend_build, capability.build_manifest());
  HashString(&backend_build, capability.factory_identity());
  const bool workspace = largest->exact_workspace;
  const auto identity = sam::resource::BuildAdaptiveCoreSvdOperationIdentity(
      {capability.backend_id(), backend_build,
       StringFingerprint(capability.validation_manifest()),
       capability.placement(), request.method(), scalar_abi.str(),
       capability.integer_abi(),
       workspace
           ? std::string("exact-workspace-query.v1")
           : std::string("workspace-query-unavailable.v1"),
       request.process_grid(), request.layout_version(),
       bound.problem().rows(), bound.problem().columns(),
       BoundPlanFingerprint(bound)});
  const bool model = selected.resource().model_feasible();
  const bool verified = capability.executable();
  std::string rejection;
  if (!workspace) rejection = "exact workspace evidence unavailable";
  else if (!model) rejection = "certified mapping is not model feasible";
  else if (!verified) rejection = "provider is not executable";
  return sam::resource::BuildAdaptiveCoreSvdCandidate(
      identity, memory, EffectiveBudget(request, resources), verified,
      workspace, model, std::move(rejection));
}

sam::Matrix4 CanonicalLeftRightGate(
    const sam::local::CrossBlockGateTask &task) {
  if (task.first_endpoint().side() == sam::local::BlockSide::kLeft &&
      task.second_endpoint().side() == sam::local::BlockSide::kRight) {
    return task.matrix();
  }
  if (task.first_endpoint().side() != sam::local::BlockSide::kRight ||
      task.second_endpoint().side() != sam::local::BlockSide::kLeft) {
    throw sam::local::LocalInputError(
        "cross-block gate endpoints do not identify left and right blocks");
  }
  sam::Matrix4 gate{};
  for (std::size_t input_left = 0; input_left < 2; ++input_left) {
    for (std::size_t input_right = 0; input_right < 2; ++input_right) {
      for (std::size_t output_left = 0; output_left < 2; ++output_left) {
        for (std::size_t output_right = 0; output_right < 2; ++output_right) {
          gate[sam::Matrix4Index(input_left, input_right, output_left,
                                 output_right)] =
              task.matrix()[sam::Matrix4Index(
                  input_right, input_left, output_right, output_left)];
        }
      }
    }
  }
  return gate;
}

FixedPartitionExecutionSchedule BuildOccurrenceSchedule(
    const AdaptiveOccurrencePlanInput &input,
    const sam::local::CrossBlockGateTask &task,
    const DistributedBlockMps &state,
    const sam::resource::CoreSvdPlan &bound,
    const sam::resource::ResourceEnvelope &resources,
    const ProcessGroupPlacement &placement,
    const FixedPartitionBackendFactory &backends) {
  const sam::local::EndpointBinding *left_endpoint = nullptr;
  const sam::local::EndpointBinding *right_endpoint = nullptr;
  for (const auto *endpoint :
       {&task.first_endpoint(), &task.second_endpoint()}) {
    if (endpoint->side() == sam::local::BlockSide::kLeft) {
      left_endpoint = endpoint;
    } else if (endpoint->side() == sam::local::BlockSide::kRight) {
      right_endpoint = endpoint;
    }
  }
  if (left_endpoint == nullptr || right_endpoint == nullptr ||
      left_endpoint->local_position() !=
          input.left_target_local_position() ||
      right_endpoint->local_position() !=
          input.right_target_local_position()) {
    throw sam::local::LocalInputError(
        "adaptive occurrence task and endpoint geometry disagree");
  }
  auto events = input.common_events();
  std::vector<std::size_t> participants;
  if (bound.placement() == sam::resource::CoreSvdPlacement::kLocalNode) {
    participants.push_back(input.local_root_logical_rank());
    events.local_core_gather = input.reserved_local_core_gather_event_id();
  } else {
    participants = input.core_layout().rank_order();
    events.local_core_gather = std::nullopt;
  }
  auto left = PlanGateToFactorizationRedistribution(
      input.left_gate_layout(), input.left_factorization_layout(),
      input.left_target_local_position(), input.maximum_chunk_elements(),
      events.left_redistribution);
  auto right = PlanGateToFactorizationRedistribution(
      input.right_gate_layout(), input.right_factorization_layout(),
      input.right_target_local_position(), input.maximum_chunk_elements(),
      events.right_redistribution);
  const auto gate = CanonicalLeftRightGate(task);
  return BuildFixedPartitionExecutionSchedule(
      {input.schedule_version(), state.source_circuit_fingerprint(),
       input.partition_fingerprint(), state.state_generation(),
       task.layer_index(), task.gate_ordinal(), std::move(participants),
       input.maximum_chunk_elements(), events},
      bound, resources, placement, input.shape(), input.left_gate_layout(),
      input.right_gate_layout(), input.left_factorization_layout(),
      input.right_factorization_layout(), input.core_layout(),
      std::move(left), std::move(right), input.middle_lambda(), gate,
      backends);
}

class CountingSvdObserver final : public sam::local::ActualSvdCallObserver {
 public:
  void BeforeBackendSvd(sam::local::ExactFactorizationMethod,
                        std::size_t, std::size_t) override { ++before; }
  void AfterBackendSvd(sam::local::ExactFactorizationMethod,
                       std::size_t) noexcept override { ++after; }
  std::size_t before = 0;
  std::size_t after = 0;
};

void ValidateDistributedProviderEntry(
    const DistributedSvdBackend &backend,
    const DistributedMatrixShardView &matrix,
    const DistributedSvdExecutionPlan &plan) {
  const auto &capabilities = backend.capabilities();
  const auto &layout = matrix.layout();
  const std::size_t logical_rank = matrix.logical_rank();
  if (capabilities.readiness !=
          DistributedSvdReadiness::kPlatformVerified ||
      plan.backend_id() != capabilities.backend_id ||
      plan.provider_version() != capabilities.provider_version ||
      plan.build_manifest() != capabilities.build_manifest ||
      plan.validation_manifest() != capabilities.validation_manifest ||
      plan.process_group_id() != layout.process_group_id() ||
      plan.input_layout_fingerprint() != layout.fingerprint() ||
      plan.global_shape() != layout.global_matrix_shape() ||
      plan.process_grid() != layout.process_grid() ||
      plan.tile_shape() != layout.tile_shape() ||
      plan.rank_order() != layout.rank_order() ||
      logical_rank >= plan.input_elements_per_rank().size() ||
      matrix.local_payload().size() !=
          plan.input_elements_per_rank()[logical_rank]) {
    throw sam::local::LocalInputError(
        "distributed provider entry does not match its frozen plan");
  }
}

DistributedOrthogonalizationResult ExecuteOrthogonalization(
    const DistributedBlockMps &state, const GateLayout &gate,
    const FactorizationLayout &layout, const RedistributionPlan &redistribution,
    const OrthogonalizationPlan &plan, std::uint64_t event,
    std::uint64_t resource_failure_phase,
    std::uint64_t allocator_failure_phase,
    std::uint64_t schedule_fingerprint,
    const RuntimeCapabilitySnapshot &snapshot,
    const FixedPartitionBackendFactory &backends,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
  static_cast<void>(RunAgreedPrecommitPhase(
      snapshot, schedule_fingerprint, state.state_generation(), event, 0,
      resource_failure_phase, allocator_failure_phase, transport, [&]() {
        InvokeSourceAllocationProbe();
        return true;
      }));
  constexpr std::uint64_t kAdapterSupportPhase = 1;
#else
  static_cast<void>(resource_failure_phase);
  static_cast<void>(allocator_failure_phase);
  constexpr std::uint64_t kAdapterSupportPhase = 0;
#endif
  auto matrix = ExecuteForwardFactorizationRedistribution(
      state, gate, layout, redistribution,
      BuildCollectiveOperationKey(
          {snapshot.process_group_fingerprint(), schedule_fingerprint, event,
           kAdapterSupportPhase, state.state_generation()}),
      ledger, transport);
  const auto view = BuildDistributedMatrixShardView(
      layout, transport.logical_rank(), matrix.local_payload());
  return backends.orthogonalization().Factorize(view, plan);
}

}  // namespace

#ifdef SAM_ADAPTIVE_OCCURRENCE_TEST_HOOKS
namespace test_support {

std::optional<std::uint64_t> AgreeAdaptiveOccurrenceRuntimeMemoryForTest(
    const std::vector<
        std::vector<AdaptiveOccurrenceRuntimeMemoryRequirement>> &authority,
    const RuntimeCapabilitySnapshot &snapshot,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger,
    CollectiveTransport &transport) {
  RuntimeMemoryAuthority internal;
  internal.reserve(authority.size());
  std::size_t phase_count = 0;
  for (const auto &rank : authority) {
    if (phase_count == 0) phase_count = rank.size();
    std::vector<RuntimeMemoryRequirement> requirements;
    requirements.reserve(rank.size());
    for (const auto &requirement : rank) {
      requirements.push_back({requirement.additional_resident_bytes,
                              requirement.additional_workspace_bytes});
    }
    internal.push_back(std::move(requirements));
  }
  const auto failure = AgreeRuntimeResourcePreflight(
      phase_count, internal,
      StringFingerprint("sam.adaptive-occurrence.runtime-memory-test.v1"), 0,
      snapshot, ledger, transport);
  return failure.has_value()
             ? std::optional<std::uint64_t>{failure->phase}
             : std::nullopt;
}

}  // namespace test_support
#endif

class AdaptiveDistributedOccurrenceExecutor::Impl final {
 public:
  Impl(const RuntimeCapabilitySnapshot &snapshot,
       const sam::resource::ResourceEnvelope &resources,
       const sam::resource::CertifiedMappingTable &mappings,
       const sam::resource::CoreSvdBackendRegistry &registry,
       const FixedPartitionBackendFactory &backends,
       const ProcessGroupPlacement &placement,
       const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
       AdaptiveOccurrencePlanProvider &provider,
       AdaptiveCoreSvdExecutionSession *session,
       CollectiveTransport &transport,
       const ProcessPeakMemoryTelemetry &telemetry,
       std::shared_ptr<sam::local::MemoryLedger> ledger)
      : snapshot(snapshot), resources(resources), mappings(mappings),
        registry(registry), backends(backends), placement(placement),
        policy(policy), provider(provider), session(session),
        transport(transport), telemetry(telemetry), ledger(std::move(ledger)) {
    if (this->session == nullptr || this->ledger == nullptr ||
        this->session->snapshot_fingerprint() != snapshot.fingerprint()) {
      throw sam::local::LocalInputError(
          "adaptive occurrence executor bindings are inconsistent");
    }
  }

  const RuntimeCapabilitySnapshot &snapshot;
  const sam::resource::ResourceEnvelope &resources;
  const sam::resource::CertifiedMappingTable &mappings;
  const sam::resource::CoreSvdBackendRegistry &registry;
  const FixedPartitionBackendFactory &backends;
  const ProcessGroupPlacement &placement;
  const sam::resource::AdaptiveCoreSvdPolicyConfig &policy;
  AdaptiveOccurrencePlanProvider &provider;
  AdaptiveCoreSvdExecutionSession *session;
  CollectiveTransport &transport;
  const ProcessPeakMemoryTelemetry &telemetry;
  std::shared_ptr<sam::local::MemoryLedger> ledger;
  AdaptiveOccurrenceObserver *observer = nullptr;
  std::optional<AdaptiveOccurrenceCommitObservation> last_observation;
  AdaptiveOccurrenceDiagnostics diagnostics;
};

AdaptiveDistributedOccurrenceExecutor::AdaptiveDistributedOccurrenceExecutor(
    const RuntimeCapabilitySnapshot &snapshot,
    const sam::resource::ResourceEnvelope &resources,
    const sam::resource::CertifiedMappingTable &mappings,
    const sam::resource::CoreSvdBackendRegistry &registry,
    const FixedPartitionBackendFactory &backends,
    const ProcessGroupPlacement &placement,
    const sam::resource::AdaptiveCoreSvdPolicyConfig &policy,
    AdaptiveOccurrencePlanProvider &provider,
    AdaptiveCoreSvdExecutionSession *session,
    CollectiveTransport &transport,
    const ProcessPeakMemoryTelemetry &telemetry,
    std::shared_ptr<sam::local::MemoryLedger> ledger)
    : impl_(std::make_unique<Impl>(
          snapshot, resources, mappings, registry, backends, placement, policy,
          provider, session, transport, telemetry, std::move(ledger))) {}
AdaptiveDistributedOccurrenceExecutor::~AdaptiveDistributedOccurrenceExecutor() =
    default;
bool AdaptiveDistributedOccurrenceExecutor::BindAdaptiveOccurrenceObserver(
    AdaptiveOccurrenceObserver *observer) noexcept {
  impl_->observer = observer;
  return true;
}
const AdaptiveOccurrenceCommitObservation *
AdaptiveDistributedOccurrenceExecutor::
    LastAdaptiveOccurrenceCommitObservation() const noexcept {
  return impl_->last_observation.has_value() ? &*impl_->last_observation
                                             : nullptr;
}
const AdaptiveOccurrenceDiagnostics &
AdaptiveDistributedOccurrenceExecutor::last_diagnostics() const noexcept {
  return impl_->diagnostics;
}

DistributedOccurrencePublicationReceipt
AdaptiveDistributedOccurrenceExecutor::ExecuteAndCommit(
    const sam::local::CrossBlockGateTask &task, DistributedBlockMps *state) {
  impl_->diagnostics = {};
  impl_->last_observation = std::nullopt;
  auto &diagnostics = impl_->diagnostics;
  std::uint64_t entry_binding = kFnvOffset;
  HashString(&entry_binding, "sam.adaptive-occurrence.entry-binding.v1");
  HashU64(&entry_binding, impl_->snapshot.fingerprint());
  HashU64(&entry_binding, impl_->session->operation_ordinal());
  const std::uint64_t entry_input_event =
      StringFingerprint("sam.adaptive-occurrence.entry.v1");
  const auto initial_route_workspace = RoutePlanningWorkspaceBytes(impl_->ledger);
  PreparedOccurrenceInput prepared_input = [&]() {
    try {
      return RunAgreedPrecommitPhase(
          impl_->snapshot, entry_binding, 0, entry_input_event, 0, 101, 102,
          impl_->transport, [&]() {
            if (state == nullptr || !state->formal_bound() ||
                state->process_group_id() !=
                    impl_->placement.process_group_id() ||
                state->world_size() != impl_->transport.logical_size() ||
                state->logical_rank() != impl_->transport.logical_rank()) {
              throw sam::local::LocalInputError(
                  "adaptive occurrence state binding is invalid");
            }
            PreparedOccurrenceInput entry{
                state->state_generation(), ManifestFingerprint(*state),
                impl_->ledger->resident_bytes(),
                impl_->ledger->workspace_bytes(), nullptr};
            diagnostics.trace.reserve(24);
            diagnostics.memory_phases.reserve(12);
            diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kProviderInput);
            entry.input = std::make_unique<AdaptiveOccurrencePlanInput>(
                impl_->provider.Build(task, *state));
            return entry;
          });
    } catch (const CollectiveSafeResourceFailure &) {
      throw sam::local::ResourceLimit(
          "adaptive occurrence entry preparation failed");
    }
  }();
  const std::uint64_t planning_input_fingerprint =
      AdaptiveOccurrencePlanningInputFingerprint(
          *prepared_input.input, task, *state);
  AgreeAdaptiveOccurrencePlanningInput(
      impl_->snapshot, planning_input_fingerprint,
      prepared_input.initial_generation, impl_->transport);
  const std::uint64_t planning_event =
      StringFingerprint("sam.adaptive-occurrence.planning.v1");
  PreparedOccurrenceEntry prepared = [&]() {
    try {
      return RunAgreedPrecommitPhase(
          impl_->snapshot, planning_input_fingerprint,
          prepared_input.initial_generation, planning_event, 0, 101, 102,
          impl_->transport, [&]() {
            PreparedOccurrenceEntry entry{
                prepared_input.initial_generation,
                prepared_input.initial_manifest,
                prepared_input.initial_resident,
                prepared_input.initial_workspace,
                std::move(prepared_input.input), 0, std::nullopt, nullptr,
                nullptr, nullptr, nullptr};
            const auto problem = sam::local::BuildFactorizationProblem(
                entry.input->shape().core_rows(),
                entry.input->shape().core_columns(),
                std::min(entry.input->shape().core_rows(),
                         entry.input->shape().core_columns()));
            diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kPlanner);
            ++diagnostics.planner_call_count;
            const auto unbound = sam::resource::PlanCoreSvd(
                problem, impl_->resources, impl_->mappings, impl_->registry);
            diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kPlacementSelection);
            const auto local_index =
                sam::resource::BestExecutableCoreSvdCandidateIndex(
                    unbound, sam::resource::CoreSvdPlacement::kLocalNode);
            if (!local_index.has_value()) {
              throw sam::local::ResourceLimit(
                  "adaptive occurrence requires an executable local baseline");
            }
            entry.local_index = *local_index;
            entry.distributed_index =
                sam::resource::BestExecutableCoreSvdCandidateIndex(
                    unbound, sam::resource::CoreSvdPlacement::kDistributed);
            const auto local_bound =
                sam::resource::BindCoreSvdCandidate(unbound, entry.local_index);
            entry.local_bound =
                std::make_unique<sam::resource::CoreSvdPlan>(local_bound);
            if (entry.distributed_index.has_value()) {
              const auto distributed_bound = sam::resource::BindCoreSvdCandidate(
                  unbound, *entry.distributed_index);
              entry.distributed_bound =
                  std::make_unique<sam::resource::CoreSvdPlan>(
                      distributed_bound);
            }
            entry.local_schedule =
                std::make_unique<FixedPartitionExecutionSchedule>(
                    BuildOccurrenceSchedule(
                        *entry.input, task, *state, *entry.local_bound,
                        impl_->resources, impl_->placement, impl_->backends));
            ++diagnostics.local_schedule_count;
            if (entry.distributed_bound != nullptr) {
              entry.distributed_schedule =
                  std::make_unique<FixedPartitionExecutionSchedule>(
                      BuildOccurrenceSchedule(
                          *entry.input, task, *state,
                          *entry.distributed_bound, impl_->resources,
                          impl_->placement, impl_->backends));
              ++diagnostics.distributed_schedule_count;
            }
            diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kSchedules);
            return entry;
          });
    } catch (const CollectiveSafeResourceFailure &) {
      throw sam::local::ResourceLimit(
          "adaptive occurrence planning preparation failed");
    }
  }();
  const std::uint64_t initial_generation = prepared.initial_generation;
  const std::uint64_t initial_manifest = prepared.initial_manifest;
  const std::size_t initial_resident = prepared.initial_resident;
  const std::size_t initial_workspace = prepared.initial_workspace;
  auto &input = *prepared.input;
  const std::size_t local_index = prepared.local_index;
  const auto distributed_index = prepared.distributed_index;
  auto &local_bound = *prepared.local_bound;
  auto &distributed_bound = prepared.distributed_bound;
  auto &local_schedule = prepared.local_schedule;
  auto &distributed_schedule = prepared.distributed_schedule;
  const auto current_resident_by_rank = GatherRankResidentBytes(
      state->local_resident_bytes(), StateFingerprint(*state), impl_->snapshot,
      impl_->transport);
  std::uint64_t selection_binding = entry_binding;
  HashString(&selection_binding, "sam.adaptive-occurrence.selection-binding.v1");
  HashU64(&selection_binding, StateFingerprint(*state));
  const std::uint64_t selection_event =
      StringFingerprint("sam.adaptive-occurrence.selection.v1");
  PreparedOccurrenceSelection prepared_selection = [&]() {
    try {
      return RunAgreedPrecommitPhase(
          impl_->snapshot, selection_binding, state->state_generation(),
          selection_event, 0, 103, 104, impl_->transport, [&]() {
            PreparedOccurrenceSelection value{nullptr, nullptr, nullptr,
                                              nullptr, nullptr, 0, {}};
            value.local_memory_model =
                std::make_unique<CandidateMemoryModel>(BuildMemoryPhases(
                    sam::resource::CoreSvdPlacement::kLocalNode,
                    *local_schedule, input, task, current_resident_by_rank,
                    FindSnapshotCapability(impl_->snapshot,
                                           local_bound.selected()),
                    impl_->backends));
            diagnostics.memory_phases.insert(
                diagnostics.memory_phases.end(),
                value.local_memory_model->phases.begin(),
                value.local_memory_model->phases.end());
            const auto local_value = BuildAdaptiveCandidate(
                local_bound, impl_->snapshot, impl_->resources, impl_->policy,
                value.local_memory_model->phases);
            value.local_candidate =
                std::make_unique<sam::resource::AdaptiveCoreSvdCandidate>(
                    local_value);
            if (distributed_bound != nullptr) {
              value.distributed_memory_model =
                  std::make_unique<CandidateMemoryModel>(BuildMemoryPhases(
                      sam::resource::CoreSvdPlacement::kDistributed,
                      *distributed_schedule, input, task,
                      current_resident_by_rank,
                      FindSnapshotCapability(impl_->snapshot,
                                             distributed_bound->selected()),
                      impl_->backends));
              diagnostics.memory_phases.insert(
                  diagnostics.memory_phases.end(),
                  value.distributed_memory_model->phases.begin(),
                  value.distributed_memory_model->phases.end());
              const auto distributed_value = BuildAdaptiveCandidate(
                  *distributed_bound, impl_->snapshot, impl_->resources,
                  impl_->policy, value.distributed_memory_model->phases);
              value.distributed_candidate =
                  std::make_unique<sam::resource::AdaptiveCoreSvdCandidate>(
                      distributed_value);
            }
            diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kAdaptiveSelection);
            const auto selection_value =
                sam::resource::SelectAdaptiveCoreSvdRoute(
                    *value.local_candidate, value.distributed_candidate.get(),
                    impl_->session->feedback(), impl_->policy);
            value.selection =
                std::make_unique<sam::resource::AdaptiveCoreSvdSelection>(
                    selection_value);
            value.candidate_set_fingerprint = kFnvOffset;
            HashU64(&value.candidate_set_fingerprint,
                    value.local_candidate->identity().plan_fingerprint());
            HashU64(&value.candidate_set_fingerprint,
                    value.local_memory_model->authority_fingerprint);
            if (value.distributed_candidate != nullptr) {
              HashU64(
                  &value.candidate_set_fingerprint,
                  value.distributed_candidate->identity().plan_fingerprint());
              HashU64(&value.candidate_set_fingerprint,
                      value.distributed_memory_model->authority_fingerprint);
            }
            InvokeReplanPreparationProbe();
            if (impl_->session->operation_ordinal() ==
                std::numeric_limits<std::uint64_t>::max()) {
              throw sam::local::ResourceLimit(
                  "adaptive occurrence ordinal cannot advance");
            }
            const auto &transition_candidate =
                selection_value.placement() ==
                        sam::resource::CoreSvdPlacement::kLocalNode
                    ? *value.local_candidate
                    : *value.distributed_candidate;
            const std::uint64_t next_ordinal =
                impl_->session->operation_ordinal() + 1;
            value.replan_transitions.reserve(
                2 * kReplanSemanticPhaseCount);
            for (const auto transition_outcome : {
                     AgreedResourceOutcome::kResourceRejected,
                     AgreedResourceOutcome::kAllocatorFailure}) {
              const auto observation_outcome =
                  transition_outcome ==
                          AgreedResourceOutcome::kAllocatorFailure
                      ? sam::resource::AdaptiveMemoryObservationOutcome::
                            kAllocatorFailure
                      : sam::resource::AdaptiveMemoryObservationOutcome::
                            kResourceRejected;
              const auto observation =
                  sam::resource::BuildAdaptiveCoreSvdHighWaterObservation(
                      {transition_candidate.identity(),
                       transition_candidate.memory().complete_peak_bytes(),
                       transition_candidate.effective_budget_bytes(),
                       std::nullopt, std::nullopt,
                       sam::resource::AdaptiveMemoryTelemetryScope::
                           kUnavailable,
                       false, observation_outcome,
                       impl_->session->operation_ordinal()});
              const auto outcome_feedback =
                  sam::resource::UpdateAdaptiveCoreSvdFeedback(
                      selection_value.next_state(), observation,
                      impl_->policy);
              for (std::uint64_t phase = 1;
                   phase <= kReplanSemanticPhaseCount; ++phase) {
                auto next_feedback = outcome_feedback;
                std::uint64_t revision =
                    impl_->session->feedback_revision_fingerprint_;
                HashU64(&revision, next_ordinal);
                HashU64(&revision,
                        transition_candidate.identity().plan_fingerprint());
                HashU64(&revision, phase);
                HashU64(&revision,
                        static_cast<std::uint64_t>(observation_outcome));
                const auto feedback_fingerprint = ReplanFeedbackFingerprint(
                    next_feedback, transition_candidate.identity());
                auto exception = std::make_exception_ptr(ReplanRequired(
                    transition_outcome ==
                            AgreedResourceOutcome::kAllocatorFailure
                        ? "adaptive occurrence allocator failure requires "
                          "replanning"
                        : "adaptive occurrence resource rejection requires "
                          "replanning",
                    transition_candidate.identity(),
                    transition_candidate.identity().plan_fingerprint(), phase,
                    revision));
                value.replan_transitions.push_back(
                    {std::move(next_feedback), next_ordinal, revision,
                     FixedMetadataWords{
                         UINT64_C(1),
                         static_cast<std::uint64_t>(transition_outcome), phase,
                         transition_candidate.identity().plan_fingerprint(),
                         revision, next_ordinal, feedback_fingerprint},
                     std::move(exception)});
              }
            }
            return value;
          });
    } catch (const CollectiveSafeResourceFailure &) {
      throw sam::local::ResourceLimit(
          "adaptive occurrence selection preparation failed");
    }
  }();
  const auto &local_memory_model = *prepared_selection.local_memory_model;
  const auto &local_phases = local_memory_model.phases;
  const auto &local_candidate = *prepared_selection.local_candidate;
  const auto &distributed_memory_model =
      prepared_selection.distributed_memory_model;
  const auto &distributed_candidate = prepared_selection.distributed_candidate;
  const auto &selection = *prepared_selection.selection;
  diagnostics.selected_placement = selection.placement();
  diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kExactBinding);
  const bool local =
      selection.placement() == sam::resource::CoreSvdPlacement::kLocalNode;
  const auto &selected_bound = local ? local_bound : *distributed_bound;
  const auto &selected_candidate =
      local ? local_candidate : *distributed_candidate;
  const auto &schedule = local ? *local_schedule : *distributed_schedule;
  const std::size_t selected_index =
      local ? local_index : *distributed_index;
  const std::uint64_t candidate_set =
      prepared_selection.candidate_set_fingerprint;
  AgreeAdaptiveCoreSvdRankMetadata(
      impl_->snapshot,
      BuildAdaptiveCoreSvdRankMetadata(
          StateFingerprint(*state), CanonicalCrossBlockTaskFingerprint(task),
          state->state_generation(), input.partition_fingerprint(),
          candidate_set, selection.placement(), selected_bound.backend_id(),
          selected_index, selection.reason(),
          selected_candidate.identity().plan_fingerprint(),
          schedule.fingerprint(),
          impl_->session->feedback_revision_fingerprint(),
          impl_->session->operation_ordinal()),
      impl_->transport);
  diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kRankAgreement);

  const auto &selected_phases =
      local ? local_phases : distributed_memory_model->phases;
  const auto throw_replan = [&](const AgreedResourceFailure &failure) -> void {
    if (prepared_selection.replan_transitions.size() !=
        2 * kReplanSemanticPhaseCount) {
      throw sam::local::InternalFault(
          "adaptive occurrence replan transitions disappeared");
    }
    auto &transition = prepared_selection.replan_transitions.at(
        ReplanTransitionIndex(failure));
    const auto current_workspace = impl_->ledger->workspace_bytes();
    const auto current_route_workspace = RoutePlanningWorkspaceBytes(impl_->ledger);
    const bool workspace_unchanged =
        current_route_workspace >= initial_route_workspace &&
        current_workspace >= current_route_workspace &&
        initial_workspace >= initial_route_workspace &&
        current_workspace - current_route_workspace ==
            initial_workspace - initial_route_workspace;
    const bool entry_state_unchanged =
        state->state_generation() == initial_generation &&
        ManifestFingerprint(*state) == initial_manifest &&
        impl_->ledger->resident_bytes() == initial_resident &&
        workspace_unchanged;
    AgreePreparedReplanTransition(impl_->snapshot, schedule, transition,
                                  entry_state_unchanged, impl_->transport);
    impl_->session->feedback_ = std::move(transition.next_feedback);
    impl_->session->operation_ordinal_ = transition.next_ordinal;
    impl_->session->feedback_revision_fingerprint_ = transition.revision;
    std::rethrow_exception(transition.exception);
  };
  const auto run_component =
      [&](const char *event_domain, const std::uint64_t resource_phase,
          const std::uint64_t allocator_phase, auto operation) {
        return RunAgreedPrecommitPhase(
            impl_->snapshot, schedule.fingerprint(), state->state_generation(),
            StringFingerprint(event_domain), 0, resource_phase,
            allocator_phase, impl_->transport, std::move(operation));
      };
  const auto resource_failure = AgreeRuntimeResourcePreflight(
      selected_phases.size(),
      (local ? local_memory_model
             : *distributed_memory_model)
          .runtime_requirements_by_rank,
      schedule.fingerprint(), state->state_generation(), impl_->snapshot,
      impl_->ledger, impl_->transport,
      impl_->backends.maximum_temporary_bytes());
  if (resource_failure.has_value()) {
    throw_replan(*resource_failure);
  }
  if (impl_->observer != nullptr &&
      !impl_->observer->OnNumericalPayloadStarted(
          state->state_generation())) {
    throw sam::local::InternalFault(
        "adaptive occurrence observer rejected the numerical boundary");
  }

  std::optional<PreparedOccurrenceNumericalResult> prepared_numerical;
  try {
    std::unique_ptr<DistributedSvdBackTransformCandidate> back_transform;
    std::size_t actual_fold_workspace_bytes = 0;
    std::size_t actual_fold_candidate_resident_bytes = 0;
    {
    diagnostics.trace.push_back(
        AdaptiveOccurrenceTraceStep::kLeftRedistribution);
    auto left_factors = run_component(
        "sam.adaptive-occurrence.left-orthogonalization-terminal.v1",
        kLeftOrthogonalizationResourcePhase,
        kLeftOrthogonalizationAllocatorPhase, [&]() {
          return ExecuteOrthogonalization(
              *state, input.left_gate_layout(),
              input.left_factorization_layout(), schedule.left_redistribution(),
              schedule.left_orthogonalization(),
              schedule.events().left_redistribution,
              kLeftSourceResourcePhase, kLeftSourceAllocatorPhase,
              schedule.fingerprint(), impl_->snapshot, impl_->backends,
              impl_->ledger, impl_->transport);
        });
    diagnostics.trace.push_back(
        AdaptiveOccurrenceTraceStep::kLeftOrthogonalization);
    diagnostics.trace.push_back(
        AdaptiveOccurrenceTraceStep::kRightRedistribution);
    auto right_factors = run_component(
        "sam.adaptive-occurrence.right-orthogonalization-terminal.v1",
        kRightOrthogonalizationResourcePhase,
        kRightOrthogonalizationAllocatorPhase, [&]() {
          return ExecuteOrthogonalization(
              *state, input.right_gate_layout(),
              input.right_factorization_layout(),
              schedule.right_redistribution(),
              schedule.right_orthogonalization(),
              schedule.events().right_redistribution,
              kRightSourceResourcePhase, kRightSourceAllocatorPhase,
              schedule.fingerprint(), impl_->snapshot, impl_->backends,
              impl_->ledger, impl_->transport);
        });
    diagnostics.trace.push_back(
        AdaptiveOccurrenceTraceStep::kRightOrthogonalization);

    const auto build_core = [&]() {
      return run_component(
          "sam.adaptive-occurrence.core-construction-terminal.v1",
          kCoreConstructionResourcePhase,
          kCoreConstructionAllocatorPhase, [&]() {
            const auto gate = CanonicalLeftRightGate(task);
            return impl_->backends.core_construction().Construct(
                left_factors.triangular_factor(), input.middle_lambda(),
                gate, right_factors.triangular_factor(),
                schedule.core_construction(), impl_->transport.logical_rank());
          });
    };

    std::optional<PreparedBackTransform> prepared_back_transform;

    if (local) {
      const auto *math = impl_->backends.FindLocalCoreSvd(
          schedule.core_svd_backend_id());
      if (math == nullptr) {
        throw sam::local::InternalFault(
            "selected local core SVD backend disappeared");
      }
      sam::local::LapackExactFactorizationBackend backend(*math);
      auto retained = [&]() {
        auto core = build_core();
        diagnostics.trace.push_back(
            AdaptiveOccurrenceTraceStep::kCoreConstruction);
        auto result = run_component(
            "sam.adaptive-occurrence.selected-svd-retention-terminal.v1",
            kSelectedSvdRetentionResourcePhase,
            kSelectedSvdRetentionAllocatorPhase, [&]() {
              return ExecuteLocalCoreSvd(
                  core, schedule, input.core_layout(), input.truncation(),
                  backend, impl_->transport, impl_->ledger);
            });
        ++diagnostics.local_backend_call_count;
        diagnostics.trace.push_back(
            AdaptiveOccurrenceTraceStep::kSelectedSvd);
        diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kRetention);
        return result;
      }();
      prepared_back_transform.emplace(run_component(
          "sam.adaptive-occurrence.back-transform-terminal.v1",
          kBackTransformResourcePhase, kBackTransformAllocatorPhase, [&]() {
            const auto apply_memory = PlanBackTransformApplyMemory(
                schedule, retained.decision().retained_rank(),
                impl_->backends.orthogonalization());
            auto candidate =
                std::make_unique<DistributedSvdBackTransformCandidate>(
                    ExecuteLocalCoreSvdBackTransform(
                        retained, left_factors, right_factors,
                        impl_->backends.orthogonalization(),
                        impl_->backends.orthogonalization(),
                        schedule.left_orthogonalization(),
                        schedule.right_orthogonalization(), impl_->ledger));
            const auto workspace = *std::max_element(
                apply_memory.peak_by_rank.begin(),
                apply_memory.peak_by_rank.end());
            const auto resident = candidate->resident_component_bytes();
            return PreparedBackTransform{
                std::move(candidate), workspace,
                sam::local::CheckedAdd(
                    {resident[0], resident[1], resident[2]})};
          }));
    } else {
      const auto *backend = impl_->backends.FindDistributedCoreSvd(
          schedule.core_svd_backend_id());
      if (backend == nullptr || schedule.distributed_svd_plan() == nullptr) {
        throw sam::local::InternalFault(
            "selected distributed core SVD backend disappeared");
      }
      auto prepared_retention = [&]() {
        auto core = build_core();
        diagnostics.trace.push_back(
            AdaptiveOccurrenceTraceStep::kCoreConstruction);
        static_cast<void>(run_component(
            "sam.adaptive-occurrence.distributed-provider-preflight.v1",
            kSelectedSvdRetentionResourcePhase,
            kSelectedSvdRetentionAllocatorPhase, [&]() {
              InvokeDistributedProviderPreparationProbe();
              const auto core_view = BuildDistributedMatrixShardView(
                  input.core_layout(), impl_->transport.logical_rank(),
                  core.local_payload());
              ValidateDistributedProviderEntry(
                  *backend, core_view, *schedule.distributed_svd_plan());
              return true;
            }));
        auto prepared = run_component(
            "sam.adaptive-occurrence.selected-svd-retention-terminal.v1",
            kSelectedSvdRetentionResourcePhase,
            kSelectedSvdRetentionAllocatorPhase, [&]() {
              const auto core_view = BuildDistributedMatrixShardView(
                  input.core_layout(), impl_->transport.logical_rank(),
                  core.local_payload());
              CountingSvdObserver observer;
              auto full = backend->Factorize(
                  core_view, *schedule.distributed_svd_plan(), observer);
              if (observer.before != 1 || observer.after != 1) {
                throw sam::local::InternalFault(
                    "distributed provider violated the one-call observer "
                    "contract");
              }
              const auto retention_plan = input.truncation().has_value()
                  ? PlanTruncatedDistributedSvdRetention(
                        *schedule.distributed_svd_plan(),
                        full.singular_values(), *input.truncation())
                  : PlanExactDistributedSvdRetention(
                        *schedule.distributed_svd_plan(),
                        full.singular_values());
              auto retained = RetainDistributedSvdResult(
                  full, retention_plan, impl_->ledger);
              return PreparedDistributedRetention{
                  std::make_unique<DistributedSvdRetentionPlan>(
                      retention_plan),
                  std::make_unique<DistributedRetainedSvdResult>(
                      std::move(retained))};
            });
        ++diagnostics.distributed_backend_call_count;
        diagnostics.trace.push_back(
            AdaptiveOccurrenceTraceStep::kSelectedSvd);
        diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kRetention);
        return prepared;
      }();
      if (prepared_retention.plan == nullptr ||
          prepared_retention.result == nullptr) {
        throw sam::local::InternalFault(
            "distributed retention result disappeared");
      }
      AgreeDistributedRetentionBinding(
          impl_->snapshot, schedule, *prepared_retention.plan,
          impl_->transport, kSelectedSvdRetentionAllocatorPhase);
      prepared_back_transform.emplace(run_component(
          "sam.adaptive-occurrence.back-transform-terminal.v1",
          kBackTransformResourcePhase, kBackTransformAllocatorPhase, [&]() {
            const auto back_plan = PlanFoldedDistributedSvdBackTransform(
                schedule, *prepared_retention.plan,
                input.maximum_chunk_elements());
            const auto apply_memory = PlanBackTransformApplyMemory(
                schedule, back_plan.retained_rank(),
                impl_->backends.orthogonalization());
            if (apply_memory.peak_by_rank.size() !=
                back_plan.rank_memory().size()) {
              throw sam::local::InternalFault(
                  "actual folded Apply-memory rank views disagree");
            }
            std::size_t workspace = 0;
            std::size_t candidate_resident = 0;
            for (std::size_t rank = 0;
                 rank < back_plan.rank_memory().size(); ++rank) {
              workspace = std::max(
                  workspace,
                  sam::local::CheckedAdd(
                      {back_plan.rank_memory()[rank].workspace_bytes,
                       apply_memory.peak_by_rank[rank]}));
              candidate_resident = std::max(
                  candidate_resident,
                  back_plan.rank_memory()[rank]
                      .candidate_tail_resident_bytes);
            }
            auto candidate =
                std::make_unique<DistributedSvdBackTransformCandidate>(
                    ExecuteFoldedDistributedSvdBackTransform(
                        *prepared_retention.result, back_plan, left_factors,
                        right_factors,
                        impl_->backends.orthogonalization(),
                        impl_->backends.orthogonalization(), impl_->transport,
                        impl_->ledger));
            return PreparedBackTransform{std::move(candidate), workspace,
                                         candidate_resident};
          }));
    }
    if (!prepared_back_transform.has_value() ||
        prepared_back_transform->candidate == nullptr) {
      throw sam::local::InternalFault(
          "adaptive occurrence back-transform result disappeared");
    }
    back_transform = std::move(prepared_back_transform->candidate);
    actual_fold_workspace_bytes = prepared_back_transform->workspace_bytes;
    actual_fold_candidate_resident_bytes =
        prepared_back_transform->candidate_resident_bytes;
    }
    diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kBackTransform);
    const double reconstruction_residual = std::sqrt(std::max(
        0.0, back_transform->decision().relative_discarded_weight()));
    const std::size_t retained_rank =
        back_transform->decision().retained_rank();
    auto successor_materialization = run_component(
        "sam.adaptive-occurrence.successor-materialization-terminal.v1",
        kSuccessorMaterializationResourcePhase,
        kSuccessorMaterializationAllocatorPhase, [&]() {
          InvokeSuccessorMaterializationProbe();
          const auto left_layout =
              input.BuildLeftSuccessorLayout(retained_rank);
          const auto right_layout =
              input.BuildRightSuccessorLayout(retained_rank);
          auto left_plan = PlanFactorizationToGateRedistribution(
              FactorizationToGateSide::kLeft,
              schedule.left_orthogonalization(), left_layout,
              task.left_block_id(), retained_rank,
              input.left_target_local_position(),
              input.maximum_chunk_elements(),
              schedule.events().left_reverse_redistribution);
          auto right_plan = PlanFactorizationToGateRedistribution(
              FactorizationToGateSide::kRight,
              schedule.right_orthogonalization(), right_layout,
              task.right_block_id(), retained_rank,
              input.right_target_local_position(),
              input.maximum_chunk_elements(),
              schedule.events().right_reverse_redistribution);
          if (left_plan.destination_elements_per_rank().size() !=
              right_plan.destination_elements_per_rank().size()) {
            throw sam::local::InternalFault(
                "post-retention reverse memory rank views disagree");
          }
          std::size_t reverse_destination_bytes = 0;
          for (std::size_t rank = 0;
               rank < left_plan.destination_elements_per_rank().size();
               ++rank) {
            reverse_destination_bytes = std::max(
                reverse_destination_bytes,
                sam::local::CheckedMultiply(
                    {sam::local::CheckedAdd(
                         {left_plan.destination_elements_per_rank()[rank],
                          right_plan.destination_elements_per_rank()[rank]}),
                     sizeof(sam::Complex)}));
          }
          const std::size_t reverse_staging_bytes =
              sam::local::CheckedMultiply(
                  {std::max(left_plan.maximum_staging_elements(),
                            right_plan.maximum_staging_elements()),
                   sizeof(sam::Complex)});
          const auto post_retention =
              AdaptiveOccurrencePostRetentionDiagnostics{
                  retained_rank,
                  actual_fold_workspace_bytes,
                  actual_fold_candidate_resident_bytes,
                  reverse_destination_bytes,
                  reverse_staging_bytes,
                  left_layout.fingerprint(),
                  right_layout.fingerprint(),
                  left_plan.fingerprint(),
                  right_plan.fingerprint()};
          return PreparedSuccessorMaterialization{
              std::make_unique<GateLayout>(left_layout),
              std::make_unique<GateLayout>(right_layout),
              std::make_unique<FactorizationToGateRedistributionPlan>(
                  std::move(left_plan)),
              std::make_unique<FactorizationToGateRedistributionPlan>(
                  std::move(right_plan)),
              post_retention};
        });
    prepared_numerical.emplace(PreparedOccurrenceNumericalResult{
        std::move(back_transform), std::move(successor_materialization),
        reconstruction_residual, retained_rank});
  } catch (const CollectiveSafeResourceFailure &failure) {
    throw_replan({failure.outcome(), failure.phase()});
  }
  if (!prepared_numerical.has_value() ||
      prepared_numerical->back_transform == nullptr ||
      prepared_numerical->successor.left_layout == nullptr ||
      prepared_numerical->successor.right_layout == nullptr ||
      prepared_numerical->successor.left_reverse == nullptr ||
      prepared_numerical->successor.right_reverse == nullptr) {
    throw sam::local::InternalFault(
        "adaptive occurrence numerical result disappeared");
  }
  auto &back_transform = prepared_numerical->back_transform;
  const auto &left_successor = *prepared_numerical->successor.left_layout;
  const auto &right_successor = *prepared_numerical->successor.right_layout;
  const auto &left_reverse = *prepared_numerical->successor.left_reverse;
  const auto &right_reverse = *prepared_numerical->successor.right_reverse;
  const std::size_t retained_rank = prepared_numerical->retained_rank;
  const double reconstruction_residual =
      prepared_numerical->reconstruction_residual;
  const double relative_discarded_weight =
      back_transform->decision().relative_discarded_weight();
  diagnostics.post_retention = prepared_numerical->successor.diagnostics;
  AgreeMaterializedSuccessorBinding(
      impl_->snapshot, schedule, retained_rank, left_successor,
      right_successor, left_reverse, right_reverse, impl_->transport);
  diagnostics.trace.push_back(
      AdaptiveOccurrenceTraceStep::kReverseRedistribution);
  auto successor = BuildDistributedMpsSuccessorCandidate(
      *state, std::move(*back_transform), schedule,
      left_successor, right_successor,
      left_reverse, right_reverse, impl_->transport, impl_->ledger);
  diagnostics.trace.push_back(
      AdaptiveOccurrenceTraceStep::kSuccessorCandidate);
  diagnostics.trace.push_back(AdaptiveOccurrenceTraceStep::kFinalAgreement);
  const std::uint64_t successor_generation = successor.successor_generation();
  const std::uint64_t task_fingerprint =
      CanonicalCrossBlockTaskFingerprint(task);
  const auto sample = AggregateAdaptiveCoreSvdProcessPeakMemory(
      impl_->snapshot, successor_generation, task_fingerprint,
      impl_->session->operation_ordinal(), impl_->telemetry.Sample(),
      impl_->transport);
  auto prepared_success = [&]() {
    const std::uint64_t event = StringFingerprint(
        "sam.adaptive-occurrence.successful-terminal-preparation.v1");
    try {
      return RunAgreedPrecommitPhase(
          impl_->snapshot, schedule.fingerprint(), state->state_generation(),
          event, 0, 201, 202, impl_->transport, [&]() {
            InvokeTerminalPreparationProbe(
                test_support::AdaptiveOccurrenceTerminalPreparationPoint::
                    kFeedback);
            const auto observation =
                sam::resource::BuildAdaptiveCoreSvdHighWaterObservation(
                    {selected_candidate.identity(),
                     selected_candidate.memory().complete_peak_bytes(),
                     selected_candidate.effective_budget_bytes(),
                     sample.peak_bytes, std::nullopt, sample.scope,
                     sample.peak_bytes.has_value(),
                     sam::resource::AdaptiveMemoryObservationOutcome::kSuccess,
                     impl_->session->operation_ordinal()});
            auto next_feedback =
                sam::resource::UpdateAdaptiveCoreSvdFeedback(
                    selection.next_state(), observation, impl_->policy);
            const std::uint64_t next_ordinal = sam::local::CheckedAdd(
                {impl_->session->operation_ordinal(), UINT64_C(1)});
            std::uint64_t revision =
                impl_->session->feedback_revision_fingerprint_;
            HashU64(&revision, next_ordinal);
            HashU64(&revision,
                    selected_candidate.identity().plan_fingerprint());
            HashU64(&revision, sample.peak_bytes.value_or(0));
            auto next_diagnostics = diagnostics;
            ++next_diagnostics.commit_call_count;
            next_diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kCommit);
            next_diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kTelemetry);
            next_diagnostics.trace.push_back(
                AdaptiveOccurrenceTraceStep::kFeedback);
            return PreparedSuccessfulOccurrenceCommit{
                std::move(next_feedback), next_ordinal, revision,
                RetentionDecisionFingerprint(back_transform->decision()),
                TelemetryReceiptFingerprint(
                    sample, successor_generation, task_fingerprint,
                    impl_->session->operation_ordinal()),
                std::move(next_diagnostics)};
          });
    } catch (const CollectiveSafeResourceFailure &) {
      throw sam::local::ResourceLimit(
          "adaptive occurrence terminal preparation failed");
    }
  }();

  const AdaptiveOccurrenceCommitObservation prepared_observation{
      state->state_generation(), successor_generation, task_fingerprint, 0,
      selection.placement(),
      selected_candidate.identity().plan_fingerprint(),
      schedule.fingerprint(), prepared_success.retention_decision_fingerprint,
      back_transform->decision().full_rank(), retained_rank,
      relative_discarded_weight,
      back_transform->decision().tolerance_satisfied(),
      back_transform->decision().hit_dmax(), prepared_success.revision,
      prepared_success.telemetry_receipt_fingerprint,
      impl_->session->operation_ordinal()};

  auto receipt = CommitDistributedMpsSuccessorForPublication(
      state, std::move(successor), task, schedule, impl_->transport,
      reconstruction_residual, input.publication_class());
  impl_->session->feedback_ = std::move(prepared_success.next_feedback);
  impl_->session->operation_ordinal_ = prepared_success.next_ordinal;
  impl_->session->feedback_revision_fingerprint_ = prepared_success.revision;
  diagnostics = std::move(prepared_success.diagnostics);
  impl_->last_observation = prepared_observation;
  return receipt;
}

}  // namespace sam::distributed
