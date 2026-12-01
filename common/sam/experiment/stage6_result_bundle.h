#ifndef SAM_EXPERIMENT_STAGE6_RESULT_BUNDLE_H_
#define SAM_EXPERIMENT_STAGE6_RESULT_BUNDLE_H_

#include "contracts/resolved_circuit.h"
#include "contracts/sha256.h"
#include "distributed/canonical_distributed_checkpoint_v2.h"
#include "distributed/native_checkpoint_v1.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/dynamic_partition_program.h"
#include "experiment/circuit_ir_v2_adapter.h"

#include "json.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sam {

enum class Stage6RunStatus {
  kComplete,
  kCompletedWithWarnings,
  kFailed,
  kIncompleteDiagnostic,
};

const char *Stage6RunStatusName(Stage6RunStatus status) noexcept;
const char *Stage6RunStatusDisplayName(Stage6RunStatus status) noexcept;
bool Stage6RunStatusIsStage7Eligible(Stage6RunStatus status) noexcept;

enum class Stage6BundleErrorCode {
  kInvalidInput,
  kDestinationExists,
  kIoFailure,
  kHashMismatch,
  kInvalidBundle,
};

const char *Stage6BundleErrorCodeName(Stage6BundleErrorCode code) noexcept;

class Stage6BundleError final : public std::runtime_error {
 public:
  Stage6BundleError(Stage6BundleErrorCode code, const std::string &message);
  Stage6BundleErrorCode code() const noexcept;

 private:
  Stage6BundleErrorCode code_;
};

namespace local { class MemoryLedger; }
namespace distributed { class PublishedCompletedFactorRun; }

// Borrowed private publication must outlive the synchronous bundle call. The
// other fields are expected original run inputs, checked against the real journal.
struct Stage6FactorArtifactInput final {
  std::filesystem::path completion_journal;
  std::reference_wrapper<const distributed::PublishedCompletedFactorRun> publication;
  distributed::runner::RetentionPolicy retention;
  distributed::runner::NormSchedule norm_schedule;
  bool verify_after_normalization = true;
  bool local_gate_flush = false;
  std::optional<distributed::DynamicPartitionSchedule> dynamic_schedule;
  std::shared_ptr<local::MemoryLedger> verification_ledger;
  std::size_t maximum_index_bytes = 1024 * 1024;
  std::size_t maximum_journal_bytes = 4 * 1024 * 1024;
  std::size_t io_tile_bytes = 65536;
};

struct Stage6BundleInput final {
  ResolvedCircuit resolved_circuit;
  CircuitIrV2Adaptation v2;
  std::vector<distributed::CompiledLayerReceipt> compiled_execution;
  nlohmann::ordered_json source_manifest;
  nlohmann::ordered_json run_manifest;
  std::filesystem::path final_checkpoint;
  std::vector<std::filesystem::path> runner_receipts;
  Stage6RunStatus status = Stage6RunStatus::kComplete;
  std::vector<std::filesystem::path> diagnostic_files{};
  std::optional<Stage6FactorArtifactInput> factor_artifact = std::nullopt;
  std::size_t checkpoint_metadata_budget_bytes =
      distributed::kCheckpointV2DefaultMetadataBudgetBytes;
  std::shared_ptr<const distributed::NativeCheckpointV1Receipt> native_checkpoint = nullptr;
};

/// Evidence belongs to one verified publication transaction, not a global cache.
class VerifiedStage6BundleReceipt final {
 public:
  const std::string& manifest_sha256() const noexcept;
 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
  explicit VerifiedStage6BundleReceipt(std::shared_ptr<const Impl> impl);
  friend VerifiedStage6BundleReceipt PublishStage6ResultBundleVerified(
      const Stage6BundleInput&, const std::filesystem::path&);
  friend void VerifyStage6ResultBundleUnchanged(
      const VerifiedStage6BundleReceipt&, const std::filesystem::path&);
};

VerifiedStage6BundleReceipt PublishStage6ResultBundleVerified(
    const Stage6BundleInput& input,
    const std::filesystem::path& final_directory);
/// Rechecks transaction-bound identity and exact membership; mutation fails closed.
void VerifyStage6ResultBundleUnchanged(
    const VerifiedStage6BundleReceipt& receipt,
    const std::filesystem::path& final_directory);

/// Publishes a new immutable same-parent directory; an existing destination is
/// never replaced or merged.
void PublishStage6ResultBundle(
    const Stage6BundleInput &input,
    const std::filesystem::path &final_directory);

/// Rehashes the detached bundle manifest and validates status-marker rules.
void VerifyStage6ResultBundle(
    const std::filesystem::path &final_directory,
    std::size_t checkpoint_metadata_budget_bytes =
        distributed::kCheckpointV2DefaultMetadataBudgetBytes);

/// Metadata-only authority for a recovery transaction, not a verified MPS.
/// The expected legacy file digest must be checked by streaming recovery before
/// any state is exposed. Native chunk integrity remains recovery's responsibility.
class Stage6RecoveryInspection final {
 public:
  const std::optional<Sha256Digest>& checkpoint_sha256() const noexcept;
 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
  explicit Stage6RecoveryInspection(std::shared_ptr<const Impl> impl);
  friend Stage6RecoveryInspection InspectStage6ResultBundleForRecovery(
      const std::filesystem::path&, std::size_t);
  friend void VerifyStage6RecoverySourceUnchanged(
      const Stage6RecoveryInspection&, const std::filesystem::path&);
};
Stage6RecoveryInspection InspectStage6ResultBundleForRecovery(
    const std::filesystem::path& final_directory,
    std::size_t checkpoint_metadata_budget_bytes =
        distributed::kCheckpointV2DefaultMetadataBudgetBytes);
void VerifyStage6RecoverySourceUnchanged(
    const Stage6RecoveryInspection& inspection,
    const std::filesystem::path& final_directory);

std::filesystem::path ResolveStage6NativeCheckpoint(
    const std::filesystem::path& stage6,
    std::size_t maximum_metadata_bytes = 64U << 20U);

#if defined(SAM_STAGE6_RESULT_BUNDLE_TEST_HOOKS)
enum class Stage6BundleTestFault {
  kNone,
  kFailAfterFirstPayloadWrite,
  kCorruptBeforeHashVerification,
  kForceRenameNoReplaceUnsupported,
  kForceRenameNoReplaceIneligible,
  kFailFallbackRename,
  kFailFallbackRenameWithForeignMarker,
  kFallbackRenameCommittedThenEio,
  kFailAfterPublishAndQuarantine,
  kFailQuarantineParentFlushAfterRename,
  kReplaceCheckpointSourceAfterCopy,
  kSubstituteCheckpointBeforeStageVerification,
  kMutateCheckpointBeforeFinalVerification,
};

void SetStage6BundleTestFault(Stage6BundleTestFault fault) noexcept;

/// Resets bounded-checkpoint-I/O instrumentation used by focused tests.
void ResetStage6BundleCheckpointIoStatistics() noexcept;

/// Largest checkpoint read/copy buffer observed since the last reset.
std::size_t Stage6BundleMaximumCheckpointIoBufferBytes() noexcept;

std::uintmax_t Stage6BundleCheckpointCopySourceBytes() noexcept;
std::uintmax_t Stage6BundleCheckpointSourceRescanBytes() noexcept;
/// Bytes supplied to the independent semantic readback verifier.
std::uintmax_t Stage6BundleCheckpointSemanticReadBytes() noexcept;
#endif

}  // namespace sam

#endif  // SAM_EXPERIMENT_STAGE6_RESULT_BUNDLE_H_
