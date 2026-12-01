#ifndef SAM_MEASUREMENT_MEASUREMENT_RECOVERY_H_
#define SAM_MEASUREMENT_MEASUREMENT_RECOVERY_H_

#include "distributed/distributed_checkpoint_v2.h"
#include "distributed/distributed_layer_plan.h"

#include "json.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sam::measurement {

struct MeasurementRuntimeLimits final {
  std::size_t memory_bytes_per_rank;
  std::size_t io_tile_bytes;
  std::size_t transfer_tile_elements;
};

/// Move-only immutable Stage 6 authority and verified distributed state.
/// All constructors establish generation-bound normalization evidence; disk
/// loaders verify consumed payload bytes before exposing this authority.
class MeasurementSnapshot final {
 public:
  MeasurementSnapshot(MeasurementSnapshot &&) noexcept = default;
  MeasurementSnapshot &operator=(MeasurementSnapshot &&) noexcept = default;
  MeasurementSnapshot(const MeasurementSnapshot &) = delete;
  MeasurementSnapshot &operator=(const MeasurementSnapshot &) = delete;

  const distributed::DistributedBlockMps &state() const noexcept;
  const distributed::CanonicalDistributedCheckpointV2Header &header()
      const noexcept;
  const std::vector<std::size_t> &bit_order_site_ids() const noexcept;
  const std::vector<distributed::CompiledLayerReceipt> &compiled_execution()
      const noexcept;
  const nlohmann::ordered_json &compiled_execution_json() const noexcept;
  const std::string &source_bundle_sha256() const noexcept;
  bool source_had_warnings() const noexcept;
  bool right_canonical() const noexcept;
  bool resident() const noexcept;
  nlohmann::ordered_json source_provenance() const;

 private:
  MeasurementSnapshot(
      distributed::RecoveredDistributedCheckpointV2 recovered,
      std::vector<std::size_t> bit_order_site_ids,
      std::vector<distributed::CompiledLayerReceipt> compiled_execution,
      nlohmann::ordered_json compiled_execution_json,
      std::string source_bundle_sha256, bool source_had_warnings);
  friend MeasurementSnapshot LoadMeasurementSnapshot(
      const std::filesystem::path &, const MeasurementRuntimeLimits &,
      distributed::CollectiveTransport &, distributed::DistributedCheckpointIo &,
      const std::shared_ptr<local::MemoryLedger> &);
  friend MeasurementSnapshot LoadMeasurementSnapshotImpl(
      const std::filesystem::path &, const MeasurementRuntimeLimits &,
      distributed::CollectiveTransport &, distributed::DistributedCheckpointIo *,
      const std::shared_ptr<local::MemoryLedger> &);

  MeasurementSnapshot(const distributed::CommittedGenerationSnapshot *resident,
      distributed::CanonicalDistributedCheckpointV2Header header,
      std::vector<distributed::CompiledLayerReceipt> compiled_execution,
      nlohmann::ordered_json compiled_execution_json, bool warnings);
  friend MeasurementSnapshot BindResidentMeasurementSnapshot(
      const distributed::DistributedBlockMps &,
      const distributed::CanonicalDistributedCheckpointV2Header &,
      const std::vector<distributed::CompiledLayerReceipt> &, const nlohmann::ordered_json &,
      distributed::CollectiveTransport &, bool);
  friend MeasurementSnapshot BindResidentMeasurementSnapshot(
      const distributed::CommittedGenerationSnapshot &,
      const distributed::CanonicalDistributedCheckpointV2Header &,
      const std::vector<distributed::CompiledLayerReceipt> &, const nlohmann::ordered_json &,
      distributed::CollectiveTransport &, bool);
  const distributed::CommittedGenerationSnapshot *borrowed_resident_ = nullptr;
  std::optional<distributed::RecoveredDistributedCheckpointV2> recovered_;
  std::optional<distributed::CommittedGenerationSnapshot> resident_;
  std::optional<distributed::CanonicalDistributedCheckpointV2Header> resident_header_;
  std::vector<std::size_t> bit_order_site_ids_;
  std::vector<distributed::CompiledLayerReceipt> compiled_execution_;
  nlohmann::ordered_json compiled_execution_json_;
  std::string source_bundle_sha256_;
  bool source_had_warnings_;
};

/// Acquires a read lease; state must outlive this snapshot. Header metadata may
/// be prepared before disk publication. No file or numerical payload is read.
MeasurementSnapshot BindResidentMeasurementSnapshot(
    const distributed::DistributedBlockMps &state,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled_execution,
    const nlohmann::ordered_json &compiled_execution_json,
    distributed::CollectiveTransport &transport, bool warnings = false);

/// Borrows an existing immutable lease shared with a read-only checkpoint writer.
/// The supplied committed snapshot must outlive this measurement snapshot.
MeasurementSnapshot BindResidentMeasurementSnapshot(
    const distributed::CommittedGenerationSnapshot &frozen,
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const std::vector<distributed::CompiledLayerReceipt> &compiled_execution,
    const nlohmann::ordered_json &compiled_execution_json,
    distributed::CollectiveTransport &transport, bool warnings = false);

MeasurementSnapshot LoadMeasurementSnapshot(
    const std::filesystem::path &stage6_result,
    const MeasurementRuntimeLimits &limits,
    distributed::CollectiveTransport &transport,
    distributed::DistributedCheckpointIo &checkpoint_io,
    const std::shared_ptr<local::MemoryLedger> &ledger);

/// Independent verified recovery of a Stage 6 native-checkpoint reference.
MeasurementSnapshot LoadNativeMeasurementSnapshot(
    const std::filesystem::path &stage6_result,
    const MeasurementRuntimeLimits &limits,
    distributed::CollectiveTransport &transport,
    const std::shared_ptr<local::MemoryLedger> &ledger);

#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
namespace detail {
distributed::RecoveryPlacementPlan BuildMeasurementRecoveryPlanForTest(
    const distributed::CanonicalDistributedCheckpointV2Header &header,
    const MeasurementRuntimeLimits &limits,
    const distributed::CollectiveTransport &transport);
}  // namespace detail
#endif

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_MEASUREMENT_RECOVERY_H_
