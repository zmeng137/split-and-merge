#include "measurement/measurement_recovery.h"

#include "contracts/sha256.h"
#include "distributed/physical_axis_recovery_placement.h"
#include "distributed/native_checkpoint_v1_recovery.h"
#include "experiment/stage6_result_bundle.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <exception>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>

namespace sam::measurement {
namespace {

constexpr std::uint64_t kMeasurementSourceEvent =
    UINT64_C(0x53414d4d53524337);
constexpr std::uint64_t kSourceReadPhase = 0;
constexpr std::uint64_t kSourceIdentityPhase = 1;
constexpr std::uint64_t kSourcePlacementPhase = 2;
constexpr char kMeasurementProcessGroupId[] = "sam-stage7-measurement.v1";

[[noreturn]] void Invalid(const char *message) {
  throw sam::local::LocalInputError(message);
}

distributed::CollectiveOperationKey SourceKey(
    const distributed::CollectiveTransport &transport,
    const std::uint64_t phase) {
  return distributed::BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(), UINT64_C(0x535243370001),
       kMeasurementSourceEvent, phase, 0});
}

nlohmann::ordered_json ReadJson(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) Invalid("Stage 7 cannot open a required Stage 6 document");
  nlohmann::ordered_json result;
  try {
    input >> result;
  } catch (const nlohmann::json::exception &) {
    Invalid("Stage 7 required Stage 6 document is invalid JSON");
  }
  if (input.bad()) Invalid("Stage 7 cannot read a required Stage 6 document");
  return result;
}

std::size_t UnsignedSize(const nlohmann::ordered_json &value,
                         const char *message) {
  std::uint64_t result = 0;
  if (value.is_number_unsigned()) {
    result = value.get<std::uint64_t>();
  } else if (value.is_number_integer()) {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value < 0) Invalid(message);
    result = static_cast<std::uint64_t>(signed_value);
  } else {
    Invalid(message);
  }
  if (result > std::numeric_limits<std::size_t>::max()) Invalid(message);
  return static_cast<std::size_t>(result);
}

std::optional<std::size_t> OptionalSize(
    const nlohmann::ordered_json &value, const char *message) {
  if (value.is_null()) return std::nullopt;
  return UnsignedSize(value, message);
}

distributed::CompiledOperationKind ParseOperationKind(
    const std::string &name) {
  if (name == "one_site") {
    return distributed::CompiledOperationKind::kOneSite;
  }
  if (name == "within_block_two_site") {
    return distributed::CompiledOperationKind::kWithinBlockTwoSite;
  }
  if (name == "cross_block_two_site") {
    return distributed::CompiledOperationKind::kCrossBlockTwoSite;
  }
  if (name == "skipped_identity") {
    return distributed::CompiledOperationKind::kSkippedIdentity;
  }
  Invalid("Stage 7 compiled operation kind is invalid");
}

std::vector<distributed::CompiledLayerReceipt> ParseCompiledExecution(
    const nlohmann::ordered_json &document) {
  if (!document.is_object() ||
      document.value("schema", std::string{}) !=
          "sam.compiled_execution.v1" ||
      !document.contains("layers") || !document.at("layers").is_array()) {
    Invalid("Stage 7 compiled execution shape is invalid");
  }
  std::vector<distributed::CompiledLayerReceipt> result;
  for (const auto &layer : document.at("layers")) {
    if (!layer.is_object() ||
        layer.value("schema", std::string{}) !=
            distributed::kCompiledLayerReceiptSchema ||
        !layer.contains("operations") ||
        !layer.at("operations").is_array()) {
      Invalid("Stage 7 compiled layer receipt is invalid");
    }
    std::vector<distributed::CompiledOperationReceipt> operations;
    for (const auto &operation : layer.at("operations")) {
      if (!operation.is_object()) {
        Invalid("Stage 7 compiled operation receipt is invalid");
      }
      std::vector<std::size_t> ordered_sites;
      for (const auto &site : operation.at("ordered_sites")) {
        ordered_sites.push_back(
            UnsignedSize(site, "Stage 7 compiled site is invalid"));
      }
      std::optional<std::string> skip_reason;
      if (!operation.at("skip_reason").is_null()) {
        skip_reason = operation.at("skip_reason").get<std::string>();
      }
      distributed::CompiledOperationReceipt receipt;
      receipt.operation_id=operation.at("operation_id").get<std::string>();
      receipt.kind=ParseOperationKind(operation.at("kind").get<std::string>());
      receipt.source_gate_ids=operation.at("source_gate_ids").get<std::vector<std::string>>();
      receipt.ordered_sites=std::move(ordered_sites);
      receipt.matrix_sha256=operation.at("matrix_sha256").get<std::string>();
      receipt.wave_ordinal=OptionalSize(operation.at("wave_ordinal"),"Stage 7 wave ordinal is invalid");
      receipt.task_ordinal=OptionalSize(operation.at("task_ordinal"),"Stage 7 task ordinal is invalid");
      receipt.fusion_order=operation.at("fusion_order").get<std::string>();
      receipt.skip_reason=std::move(skip_reason);
      receipt.matrix=operation.at("matrix");
      operations.push_back(std::move(receipt));
    }
    result.push_back(
        {UnsignedSize(layer.at("layer_ordinal"),
                      "Stage 7 layer ordinal is invalid"),
         layer.at("circuit_fingerprint").get<std::string>(),
         layer.at("plan_fingerprint").get<std::uint64_t>(),
         std::move(operations)});
  }
  return result;
}

void ValidateCompiledBinding(
    const std::vector<distributed::CompiledLayerReceipt> &compiled,
    const distributed::CanonicalDistributedCheckpointV2Header &header) {
  if (compiled.size() != header.identity.completed_layer_count ||
      compiled.empty()) {
    Invalid("Stage 7 compiled execution count is detached from checkpoint");
  }
  for (std::size_t ordinal = 0; ordinal < compiled.size(); ++ordinal) {
    if (compiled[ordinal].layer_ordinal != ordinal ||
        compiled[ordinal].circuit_fingerprint !=
            header.identity.source_circuit_fingerprint) {
      Invalid("Stage 7 compiled execution identity is detached from checkpoint");
    }
  }
  if (compiled.back().plan_fingerprint !=
          header.identity.final_layer_fingerprint ||
      compiled.back().plan_fingerprint !=
          header.provenance.layer_plan_fingerprint) {
    Invalid("Stage 7 final compiled plan is detached from checkpoint");
  }
}

template <typename Record>
void ValidateNormalizationFields(const nlohmann::ordered_json &json,
                                 const Record &record) {
  if (UnsignedSize(json.at("source_generation"),
                   "Stage 7 normalization source is invalid") !=
          record.source_generation ||
      UnsignedSize(json.at("normalized_generation"),
                   "Stage 7 normalization generation is invalid") !=
          record.normalized_generation ||
      json.at("measured_pre_normalization_norm2").get<double>() !=
          record.measured_pre_normalization_norm2 ||
      json.at("scale").get<double>() != record.scale ||
      UnsignedSize(json.at("anchor_block_id"),
                   "Stage 7 normalization anchor is invalid") !=
          record.anchor_block_id ||
      json.at("normalization_fingerprint").get<std::uint64_t>() !=
          record.normalization_fingerprint) {
    Invalid("Stage 7 final normalization evidence is detached");
  }
}

void ValidateFinalEvidence(
    const nlohmann::ordered_json &norm_document,
    const nlohmann::ordered_json &normalization_document,
    const distributed::CanonicalDistributedCheckpointV2Header &header) {
  if (norm_document.value("schema", std::string{}) !=
          "sam.stage6.norm_evidence.v1" ||
      normalization_document.value("schema", std::string{}) !=
          "sam.stage6.final_normalization.v1" ||
      !norm_document.contains("evidence") ||
      !normalization_document.contains("record") ||
      !std::holds_alternative<distributed::DerivedNormalizedEvidence>(
          header.norm_evidence) ||
      !std::holds_alternative<distributed::AppliedNormalizationRecord>(
          header.normalization)) {
    Invalid("Stage 7 source lacks final normalization evidence");
  }
  const auto &derived =
      std::get<distributed::DerivedNormalizedEvidence>(header.norm_evidence);
  const auto &applied =
      std::get<distributed::AppliedNormalizationRecord>(header.normalization);
  const auto &norm = norm_document.at("evidence");
  const auto &normalization = normalization_document.at("record");
  if (norm.value("kind", std::string{}) != "DerivedNormalizedEvidence" ||
      normalization.value("kind", std::string{}) !=
          "AppliedNormalizationRecord") {
    Invalid("Stage 7 final normalization kind is invalid");
  }
  ValidateNormalizationFields(norm, derived);
  ValidateNormalizationFields(normalization, applied);
  const long double normalized =
      static_cast<long double>(derived.measured_pre_normalization_norm2) *
      derived.scale * derived.scale;
  if (derived.normalized_generation != header.generation ||
      derived.source_generation >= header.generation ||
      !std::isfinite(normalized) || std::abs(normalized - 1.0L) > 1e-12L) {
    Invalid("Stage 7 normalization evidence does not establish norm one");
  }
}

struct SourceDocuments final {
  std::optional<sam::Stage6RecoveryInspection> inspection;
  nlohmann::ordered_json compiled_json;
  nlohmann::ordered_json norm_json;
  nlohmann::ordered_json normalization_json;
  std::vector<distributed::CompiledLayerReceipt> compiled;
  std::string bundle_manifest_sha256;
  bool warnings;
  std::optional<std::filesystem::path> native_checkpoint;
  std::string native_manifest_sha256;
};

SourceDocuments ReadSourceDocuments(const std::filesystem::path &root, std::size_t metadata_budget) {
  SourceDocuments result;
  try {
    result.inspection.emplace(sam::InspectStage6ResultBundleForRecovery(root, metadata_budget));
  } catch (const sam::Stage6BundleError &error) {
    throw sam::local::LocalInputError(error.what());
  }
  const auto status = ReadJson(root / "status.json");
  const std::string status_name = status.value("status", std::string{});
  if (!status.value("stage7_eligible", false) ||
      (status_name != "Complete" &&
       status_name != "CompletedWithWarnings")) {
    Invalid("Stage 7 source status is ineligible");
  }
  result.compiled_json = ReadJson(root / "compiled_execution.json");
  result.norm_json = ReadJson(root / "norm_evidence.json");
  result.normalization_json = ReadJson(root / "final_normalization.json");
  result.compiled = ParseCompiledExecution(result.compiled_json);
  result.bundle_manifest_sha256 =
      sam::Sha256Hex(sam::ComputeFileSha256(root / "bundle_manifest.json"));
  result.warnings = status_name == "CompletedWithWarnings";
  if (std::filesystem::exists(root / "FINAL.native.json")) {
    result.native_checkpoint = sam::ResolveStage6NativeCheckpoint(root, metadata_budget);
    result.native_manifest_sha256 = ReadJson(root / "FINAL.native.json").at("manifest_sha256").get<std::string>();
  }
  return result;
}

distributed::FixedMetadataWords SourceIdentityWords(
    const SourceDocuments &source) {
  const auto digest = sam::ParseSha256Hex(source.bundle_manifest_sha256);
  distributed::FixedMetadataWords words;
  words.reserve(5);
  for (std::size_t word = 0; word < 4; ++word) {
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < 8; ++byte) {
      value |= static_cast<std::uint64_t>(digest[word * 8 + byte])
               << (byte * 8);
    }
    words.push_back(value);
  }
  words.push_back(source.warnings ? 1 : 0);
  return words;
}

distributed::RecoveryPlacementPlan BuildMeasurementRecoveryPlan(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const MeasurementRuntimeLimits &limits,
    const distributed::CollectiveTransport &transport) {
  if (limits.memory_bytes_per_rank == 0 || limits.io_tile_bytes == 0 ||
      limits.transfer_tile_elements == 0 || transport.logical_size() == 0) {
    Invalid("Stage 7 runtime limits are invalid");
  }
  return distributed::BuildPhysicalAxisRecoveryPlacement(
      header, transport.logical_size(), kMeasurementProcessGroupId,
      limits.memory_bytes_per_rank, limits.io_tile_bytes);
}

std::vector<std::size_t> BitOrder(
    const distributed::CanonicalDistributedCheckpointV2Header &header) {
  std::set<std::size_t> sites;
  std::size_t count = 0;
  for (const auto &block : header.logical_blocks) {
    count = sam::local::CheckedAdd({count, block.physical_site_ids.size()});
    sites.insert(block.physical_site_ids.begin(), block.physical_site_ids.end());
  }
  if (sites.size() != count) Invalid("Stage 7 checkpoint repeats a site");
  return {sites.begin(), sites.end()};
}

}  // namespace

#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
namespace detail {
distributed::RecoveryPlacementPlan BuildMeasurementRecoveryPlanForTest(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const MeasurementRuntimeLimits &limits,
    const distributed::CollectiveTransport &transport) {
  return BuildMeasurementRecoveryPlan(header, limits, transport);
}
}  // namespace detail
#endif

MeasurementSnapshot::MeasurementSnapshot(
    distributed::RecoveredDistributedCheckpointV2 recovered,
    std::vector<std::size_t> bit_order_site_ids,
    std::vector<distributed::CompiledLayerReceipt> compiled_execution,
    nlohmann::ordered_json compiled_execution_json,
    std::string source_bundle_sha256, const bool source_had_warnings)
    : recovered_(std::move(recovered)),
      bit_order_site_ids_(std::move(bit_order_site_ids)),
      compiled_execution_(std::move(compiled_execution)),
      compiled_execution_json_(std::move(compiled_execution_json)),
      source_bundle_sha256_(std::move(source_bundle_sha256)),
      source_had_warnings_(source_had_warnings) {}

const distributed::DistributedBlockMps &MeasurementSnapshot::state()
    const noexcept {
  return resident_ ? resident_->state() : borrowed_resident_ ? borrowed_resident_->state() : recovered_->state;
}

const distributed::CanonicalDistributedCheckpointV2Header &
MeasurementSnapshot::header() const noexcept {
  return resident_header_ ? *resident_header_ : recovered_->header;
}

const std::vector<std::size_t> &MeasurementSnapshot::bit_order_site_ids()
    const noexcept {
  return bit_order_site_ids_;
}

const std::vector<distributed::CompiledLayerReceipt> &
MeasurementSnapshot::compiled_execution() const noexcept {
  return compiled_execution_;
}

const nlohmann::ordered_json &MeasurementSnapshot::compiled_execution_json()
    const noexcept {
  return compiled_execution_json_;
}

const std::string &MeasurementSnapshot::source_bundle_sha256() const noexcept {
  return source_bundle_sha256_;
}

bool MeasurementSnapshot::source_had_warnings() const noexcept {
  return source_had_warnings_;
}

MeasurementSnapshot::MeasurementSnapshot(
    const distributed::CommittedGenerationSnapshot *resident,
    distributed::CanonicalDistributedCheckpointV2Header header,
    std::vector<distributed::CompiledLayerReceipt> compiled_execution,
    nlohmann::ordered_json compiled_execution_json, bool warnings)
    : borrowed_resident_(resident), resident_header_(std::move(header)),
      bit_order_site_ids_(BitOrder(*resident_header_)),
      compiled_execution_(std::move(compiled_execution)),
      compiled_execution_json_(std::move(compiled_execution_json)),
      source_had_warnings_(warnings) {}

bool MeasurementSnapshot::resident() const noexcept { return resident_.has_value() || borrowed_resident_ != nullptr; }
bool MeasurementSnapshot::right_canonical() const noexcept { return resident(); }
nlohmann::ordered_json MeasurementSnapshot::source_provenance() const {
  if (!resident()) return {{"kind", "verified_stage6_bundle"},
                           {"bundle_sha256", source_bundle_sha256_}};
  return {{"kind", "resident_final_state"}, {"generation", state().state_generation()},
          {"storage_fingerprint", state().storage_fingerprint()},
          {"snapshot_fingerprint", (resident_ ? resident_->canonical_identity_fingerprint() : borrowed_resident_->canonical_identity_fingerprint())},
          {"source_circuit_fingerprint", state().source_circuit_fingerprint()}};
}

MeasurementSnapshot BindResidentMeasurementSnapshot(
    const distributed::DistributedBlockMps &state,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled_execution,
    const nlohmann::ordered_json &compiled_execution_json,
    distributed::CollectiveTransport &transport, bool warnings) {
  auto frozen = distributed::BindCommittedGenerationSnapshot(state, transport);
  auto result = BindResidentMeasurementSnapshot(frozen, std::move(header),
      std::move(compiled_execution), std::move(compiled_execution_json), transport, warnings);
  result.resident_.emplace(std::move(frozen));
  result.borrowed_resident_ = nullptr;
  return result;
}

MeasurementSnapshot BindResidentMeasurementSnapshot(
    const distributed::CommittedGenerationSnapshot &frozen,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled_execution,
    const nlohmann::ordered_json &compiled_execution_json,
    distributed::CollectiveTransport &transport, bool warnings) {
  const auto &state = frozen.state();
  std::optional<MeasurementSnapshot> snapshot;
  auto status = distributed::NoDistributedFailure();
  std::exception_ptr error;
  try {
    const auto *proof = state.native_storage()
        ? state.native_storage()->right_canonical_evidence() : nullptr;
    const auto *normalization = std::get_if<distributed::AppliedNormalizationRecord>(&header.normalization);
    const auto *norm = std::get_if<distributed::DerivedNormalizedEvidence>(&header.norm_evidence);
    if (proof == nullptr || proof->generation() != state.state_generation() ||
        proof->storage_fingerprint() != state.native_storage()->fingerprint() ||
        header.generation != state.state_generation() ||
        header.partition_generation != state.partition_generation() ||
        header.identity.source_circuit_fingerprint != state.source_circuit_fingerprint() ||
        normalization == nullptr || norm == nullptr ||
        normalization->normalized_generation != header.generation ||
        norm->normalized_generation != header.generation ||
        normalization->normalization_fingerprint != proof->normalization_fingerprint() ||
        norm->normalization_fingerprint != proof->normalization_fingerprint() ||
        !std::isfinite(normalization->scale) || normalization->scale <= 0 ||
        !std::isfinite(norm->measured_pre_normalization_norm2) || norm->measured_pre_normalization_norm2 <= 0 ||
        std::abs(static_cast<long double>(norm->scale) * norm->scale * norm->measured_pre_normalization_norm2 - 1.0L) > 1e-12L ||
        normalization->scale != norm->scale ||
        normalization->source_generation != norm->source_generation ||
        normalization->measured_pre_normalization_norm2 != norm->measured_pre_normalization_norm2 ||
        normalization->anchor_block_id != norm->anchor_block_id) {
      Invalid("resident measurement requires generation-bound normalized right-canonical authority");
    }
    const auto &native = state.native_storage()->blocks();
    const auto &partition = state.partition_identity()->ordered_blocks();
    if (header.logical_blocks.size() != native.size()) Invalid("resident measurement header block count differs");
    for (std::size_t b=0;b<native.size();++b) {
      if (header.logical_blocks[b].block_id != native[b].block_id ||
          header.logical_blocks[b].extents != native[b].canonical_shape ||
          header.logical_blocks[b].physical_site_ids != partition[b].physical_site_ids)
        Invalid("resident measurement header geometry differs");
    }
    ValidateCompiledBinding(compiled_execution, header);
    snapshot.emplace(MeasurementSnapshot(&frozen, header, compiled_execution, compiled_execution_json, warnings));
  } catch (...) {
    error=std::current_exception();
    status=distributed::BuildDistributedFailure(distributed::DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), kMeasurementSourceEvent, 3);
  }
  if (!transport.Agree(SourceKey(transport, 3), status).ok()) {
    if (error) std::rethrow_exception(error);
    Invalid("resident measurement authority rejected on peer rank");
  }
  return std::move(*snapshot);
}

MeasurementSnapshot LoadMeasurementSnapshotImpl(
    const std::filesystem::path &stage6_result,
    const MeasurementRuntimeLimits &limits,
    distributed::CollectiveTransport &transport,
    distributed::DistributedCheckpointIo *checkpoint_io,
    const std::shared_ptr<local::MemoryLedger> &ledger) {
  std::optional<SourceDocuments> source;
  std::exception_ptr source_error;
  auto status = distributed::NoDistributedFailure();
  try {
    source.emplace(ReadSourceDocuments(stage6_result, limits.memory_bytes_per_rank));
  } catch (...) {
    source_error = std::current_exception();
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), kMeasurementSourceEvent, kSourceReadPhase);
  }
  if (!transport.Agree(SourceKey(transport, kSourceReadPhase), status).ok()) {
    if (source_error) std::rethrow_exception(source_error);
    Invalid("Stage 7 source verification failed on a peer rank");
  }
  const auto identity = SourceIdentityWords(*source);
  const auto all_identity = transport.ExchangeFixedWords(
      SourceKey(transport, kSourceIdentityPhase), identity, identity.size());
  for (std::size_t rank = 0; rank < transport.logical_size(); ++rank) {
    if (!std::equal(identity.begin(), identity.end(),
                    all_identity.begin() + rank * identity.size())) {
      Invalid("Stage 7 source bundle identity differs across ranks");
    }
  }

  distributed::CanonicalDistributedCheckpointV2Header inspected_header;
  if (source->native_checkpoint) {
    bool ready = true;
    try { inspected_header = distributed::InspectNativeCheckpointV1(
        *source->native_checkpoint, limits.memory_bytes_per_rank).header; }
    catch (...) { ready = false; }
    const auto inspection_status = ready ? distributed::NoDistributedFailure() :
        distributed::BuildDistributedFailure(distributed::DistributedFailureCode::kProtocolMismatch,
            transport.logical_rank(), kMeasurementSourceEvent, 4);
    if (!transport.Agree(SourceKey(transport, 4), inspection_status).ok())
      Invalid("native measurement checkpoint metadata inspection failed");
  } else {
    if (!checkpoint_io) Invalid("canonical measurement checkpoint requires an I/O backend");
    inspected_header = distributed::InspectPublishedDistributedCheckpointV2(
        *checkpoint_io, transport, ledger, limits.memory_bytes_per_rank).header;
  }
  std::optional<distributed::RecoveryPlacementPlan> placement;
  std::exception_ptr placement_error;
  status = distributed::NoDistributedFailure();
  try {
    ValidateCompiledBinding(source->compiled, inspected_header);
    ValidateFinalEvidence(source->norm_json, source->normalization_json,
                          inspected_header);
    placement.emplace(
        BuildMeasurementRecoveryPlan(inspected_header, limits, transport));
  } catch (const sam::local::ResourceLimit &) {
    placement_error = std::current_exception();
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kResource,
        transport.logical_rank(), kMeasurementSourceEvent,
        kSourcePlacementPhase);
  } catch (...) {
    placement_error = std::current_exception();
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), kMeasurementSourceEvent,
        kSourcePlacementPhase);
  }
  if (!transport.Agree(SourceKey(transport, kSourcePlacementPhase), status)
           .ok()) {
    if (placement_error) std::rethrow_exception(placement_error);
    Invalid("Stage 7 checkpoint placement failed on a peer rank");
  }

  auto recovered = source->native_checkpoint
      ? distributed::RecoverNativeCheckpointV1(*source->native_checkpoint, *placement,
            transport, ledger, limits.memory_bytes_per_rank)
      : distributed::RecoverDistributedCheckpointV2(*checkpoint_io, *placement, transport, ledger,
            nullptr, nullptr, source->inspection->checkpoint_sha256());
  if (source->native_checkpoint) {
    bool unchanged = false;
    try { unchanged = sam::Sha256Hex(sam::ComputeFileSha256(
        *source->native_checkpoint / "manifest.json")) == source->native_manifest_sha256; }
    catch (...) {}
    const auto integrity = unchanged ? distributed::NoDistributedFailure() :
        distributed::BuildDistributedFailure(distributed::DistributedFailureCode::kProtocolMismatch,
            transport.logical_rank(), kMeasurementSourceEvent, 5);
    if (!transport.Agree(SourceKey(transport, 5), integrity).ok())
      Invalid("native checkpoint manifest changed during measurement recovery");
  }
  std::exception_ptr final_error;
  status = distributed::NoDistributedFailure();
  try {
    sam::VerifyStage6RecoverySourceUnchanged(*source->inspection, stage6_result);
    if (recovered.header.checksums.header_sha256 !=
          inspected_header.checksums.header_sha256 ||
      recovered.header.checksums.payload_sha256 !=
          inspected_header.checksums.payload_sha256 ||
      recovered.header.generation != inspected_header.generation) {
      Invalid("Stage 7 recovered checkpoint differs from inspected authority");
    }
  } catch (...) {
    final_error = std::current_exception();
    status = distributed::BuildDistributedFailure(
        distributed::DistributedFailureCode::kProtocolMismatch,
        transport.logical_rank(), kMeasurementSourceEvent, 6);
  }
  if (!transport.Agree(SourceKey(transport, 6), status).ok()) {
    if (final_error) std::rethrow_exception(final_error);
    Invalid("Stage 7 source changed during recovery on a peer rank");
  }
  return MeasurementSnapshot(
      std::move(recovered), BitOrder(inspected_header),
      std::move(source->compiled), std::move(source->compiled_json),
      std::move(source->bundle_manifest_sha256), source->warnings);
}

MeasurementSnapshot LoadMeasurementSnapshot(
    const std::filesystem::path &stage6_result, const MeasurementRuntimeLimits &limits,
    distributed::CollectiveTransport &transport, distributed::DistributedCheckpointIo &checkpoint_io,
    const std::shared_ptr<local::MemoryLedger> &ledger) {
  return LoadMeasurementSnapshotImpl(stage6_result, limits, transport, &checkpoint_io, ledger);
}
MeasurementSnapshot LoadNativeMeasurementSnapshot(
    const std::filesystem::path &stage6_result, const MeasurementRuntimeLimits &limits,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger) {
  return LoadMeasurementSnapshotImpl(stage6_result, limits, transport, nullptr, ledger);
}

}  // namespace sam::measurement
