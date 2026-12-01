#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LAYER_WAVE_TRANSACTION_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LAYER_WAVE_TRANSACTION_H_

#include "distributed/distributed_block_mps.h"
#include "local/memory_budget.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}  // namespace sam::benchmark

namespace sam::distributed {

class DistributedLayerPlan;
class DistributedWithinBlockGateExecutionPlan;

class CollectiveTransport;

#if defined(SAM_STAGE5_WITHIN_BLOCK_TEST_HOOKS)
/// Counts full candidate payload scans on the calling execution thread.
std::size_t LayerWavePayloadScansForTest() noexcept;
void RecordLayerWavePayloadScanForTest() noexcept;
#endif

/// One rank-local replacement whose resident lease follows its payload.
struct DistributedLayerWaveReplacementInput {
  std::size_t shard_id;
  std::vector<sam::Complex> payload;
  sam::local::MemoryReservation reservation;
};

/// Complete move-only successor for one atomic within-block wave.
class DistributedLayerWaveTransaction final {
 public:
  DistributedLayerWaveTransaction(DistributedLayerWaveTransaction &&other)
      noexcept;
  DistributedLayerWaveTransaction &operator=(
      DistributedLayerWaveTransaction &&other) noexcept;
  DistributedLayerWaveTransaction(const DistributedLayerWaveTransaction &) =
      delete;
  DistributedLayerWaveTransaction &operator=(
      const DistributedLayerWaveTransaction &) = delete;
  ~DistributedLayerWaveTransaction();

  std::uint64_t source_generation() const noexcept;
  std::uint64_t successor_generation() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::size_t local_new_resident_bytes() const noexcept;

 private:
  /// Executor-only ownership boundary. No mutable payload or receipt escapes.
  struct OwnedReplacement : DistributedLayerWaveReplacementInput {
    OwnedReplacement(const DistributedBlockMps &source,
                     DistributedLayerWaveReplacementInput input);
    std::uint64_t checksum;
    const DistributedBlockMps *source;
    std::uint64_t generation;
  };
  static bool CheckReplacement(const DistributedLayerWaveReplacementInput &input,
                               const DistributedBlockMps &current,
                               std::uint64_t checksum);
  static bool CheckReplacement(const OwnedReplacement &input,
                               const DistributedBlockMps &current,
                               std::uint64_t checksum);
  static DistributedLayerWaveTransaction AssembleOwned(
      const DistributedBlockMps &current,
      const std::vector<std::size_t> &replaced_block_ids,
      std::vector<OwnedReplacement> replacements,
      const std::vector<std::uint64_t> &checksums, std::uint64_t fingerprint,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);
  template <typename Replacement>
  static DistributedLayerWaveTransaction AssembleImpl(
      const DistributedBlockMps &current,
      const std::vector<std::size_t> &replaced_block_ids,
      std::vector<Replacement> replacements,
      const std::vector<std::uint64_t> &successor_manifest_checksums,
      std::uint64_t wave_fingerprint,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      std::shared_ptr<detail::DistributedCommitControl> control);
  friend void ExecuteAndCommitDistributedWithinBlockGateWave(
      DistributedBlockMps *, const DistributedLayerPlan &,
      const DistributedWithinBlockGateExecutionPlan &, CollectiveTransport &,
      const std::shared_ptr<sam::local::MemoryLedger> &,
      sam::benchmark::PerformanceProfileRecorder *);
  DistributedLayerWaveTransaction(
      DistributedBlockMps successor,
      std::shared_ptr<detail::DistributedCommitControl> control,
      std::uint64_t source_generation, std::uint64_t successor_generation,
      std::uint64_t fingerprint, std::uint64_t wave_fingerprint,
      std::size_t local_new_resident_bytes) noexcept;
  static DistributedLayerWaveTransaction Assemble(
      const DistributedBlockMps &current,
      const std::vector<std::size_t> &replaced_block_ids,
      std::vector<DistributedLayerWaveReplacementInput> replacements,
      const std::vector<std::uint64_t> &successor_manifest_checksums,
      std::uint64_t wave_fingerprint,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger);
  static DistributedLayerWaveTransaction AssembleUsingAcquiredControl(
      const DistributedBlockMps &current,
      const std::vector<std::size_t> &replaced_block_ids,
      std::vector<DistributedLayerWaveReplacementInput> replacements,
      const std::vector<std::uint64_t> &successor_manifest_checksums,
      std::uint64_t wave_fingerprint,
      const std::shared_ptr<sam::local::MemoryLedger> &ledger,
      std::shared_ptr<detail::DistributedCommitControl> control);
  bool Matches(const DistributedBlockMps &state) const noexcept;
  void CommitInto(DistributedBlockMps *state) noexcept;
  void Release() noexcept;
  friend DistributedLayerWaveTransaction BuildDistributedLayerWaveTransaction(
      const DistributedBlockMps &, const std::vector<std::size_t> &,
      std::vector<DistributedLayerWaveReplacementInput>,
      const std::vector<std::uint64_t> &, std::uint64_t,
      const std::shared_ptr<sam::local::MemoryLedger> &);
  friend void CommitDistributedLayerWaveTransaction(
      DistributedBlockMps *, DistributedLayerWaveTransaction &&,
      CollectiveTransport &, std::uint64_t);
  friend void CommitDistributedLayerWaveTransactionForTest(
      DistributedBlockMps *, DistributedLayerWaveTransaction &&) noexcept;
  friend class FinalNormalizationCandidate;

  DistributedBlockMps successor_;
  std::shared_ptr<detail::DistributedCommitControl> control_;
  bool active_;
  std::uint64_t source_generation_;
  std::uint64_t successor_generation_;
  std::uint64_t fingerprint_;
  std::uint64_t wave_fingerprint_;
  std::size_t local_new_resident_bytes_;
};

/// Builds a complete successor while sharing every unchanged allocation.
DistributedLayerWaveTransaction BuildDistributedLayerWaveTransaction(
    const DistributedBlockMps &current,
    const std::vector<std::size_t> &replaced_block_ids,
    std::vector<DistributedLayerWaveReplacementInput> replacements,
    const std::vector<std::uint64_t> &successor_manifest_checksums,
    std::uint64_t wave_fingerprint,
    const std::shared_ptr<sam::local::MemoryLedger> &ledger);

/// Commits after one final rank-wide identity agreement.
void CommitDistributedLayerWaveTransaction(
    DistributedBlockMps *state, DistributedLayerWaveTransaction &&transaction,
    CollectiveTransport &transport, std::uint64_t commit_event_id);

/// Test-only no-transport commit for focused storage/ledger ownership tests.
void CommitDistributedLayerWaveTransactionForTest(
    DistributedBlockMps *state,
    DistributedLayerWaveTransaction &&transaction) noexcept;

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_LAYER_WAVE_TRANSACTION_H_
