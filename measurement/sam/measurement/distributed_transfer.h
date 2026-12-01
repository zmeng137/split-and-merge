#ifndef SAM_MEASUREMENT_DISTRIBUTED_TRANSFER_H_
#define SAM_MEASUREMENT_DISTRIBUTED_TRANSFER_H_

#include "contracts/sam_types.h"
#include "distributed/collective_transport.h"
#include "distributed/distributed_block_mps.h"
#include "local/memory_budget.h"
#include "measurement/measurement_recovery.h"
#include "measurement/sampling_execution_plan.h"
#include "measurement/transfer_backend.h"

#include <cstddef>
#include <memory>
#include <limits>
#include <optional>
#include <vector>

namespace sam::benchmark {
class PerformanceProfileRecorder;
}

namespace sam::measurement {

struct SamplingResult;
struct SamplingRuntimeRequest;
struct SamplingRequest;

enum class LocalSpinOp { kIdentity, kSx, kSy, kSz };

struct SiteOperator final {
  std::size_t site_id;
  LocalSpinOp op;
};

/// Independent read-only contractions that can share physical slices/prefixes.
struct ContractionQuery final {
  enum class Kind { kAmplitude, kExpectation };
  Kind kind;
  std::vector<std::size_t> physical_indices;
  std::vector<SiteOperator> operators;
};

struct ContractionBatchEvidence final {
  std::size_t query_count = 0;
  std::size_t batch_count = 0;
  std::size_t mixed_batch_count = 0;
  std::size_t maximum_batch_size = 0;
  std::size_t unique_block_contractions = 0;
  std::size_t prefix_cache_hits = 0;
  std::size_t prefix_cache_entries = 0;
  std::size_t prefix_cache_bytes_per_rank = 0;
  std::size_t right_environment_closures = 0;
  std::size_t physical_slice_fetches = 0;
  std::size_t workspace_bytes_per_rank = 0;
  std::vector<std::size_t> planned_threads_per_rank;
  std::vector<std::size_t> observed_threads_per_rank;
  bool distributed_numerical_backend = false;
  bool shared_query_graph = false;
  std::size_t graph_nodes = 0, graph_output_aliases = 0, graph_scalar_closures = 0;
  TransferBackendStatistics numerical;
};

struct ContractionBatchResult final {
  std::vector<sam::Complex> values;
  ContractionBatchEvidence execution;
};

struct TransferOptions final {
  std::size_t transfer_tile_elements;
  double negative_roundoff_absolute;
  double hermitian_imag_absolute;
  double hermitian_imag_relative;
  std::shared_ptr<TransferBackend> numerical_backend = nullptr;
  // Rank-local publication; exceptions join the existing closure agreement.
  std::function<void(std::size_t, sam::Complex)> completed_query = {};
  // Caller must authenticate this observation against this immutable state and
  // generation. No value is inferred from storage/gauge labels.
  std::optional<double> verified_norm_squared = std::nullopt;
};

/// Slot-major conditional weights produced by one block owner.
struct BatchedConditionalWeights final {
  std::size_t batch_size;
  std::size_t physical_dimension;
  std::vector<sam::Complex> values;
  std::size_t observed_threads;
};

struct StreamedBlockChoices final {
  std::size_t physical_dimension=0,observed_threads=0;
  std::vector<std::size_t> indices;
  std::vector<double> selected_masses;
};

/// Slot-major prefixes delivered to the next block owner.
struct BatchedBlockPrefixes final {
  std::size_t batch_size;
  std::size_t boundary_elements;
  std::vector<sam::Complex> values;
  std::size_t observed_threads;
};

/// Contracts an immutable canonical block MPS without assembling a dense state.
class DistributedTransfer final {
 public:
  /// Holds one conservative sampling workspace reservation for a full run.
  class SamplingWorkspace final {
   public:
    SamplingWorkspace(SamplingWorkspace &&) noexcept;
    SamplingWorkspace &operator=(SamplingWorkspace &&) noexcept;
    SamplingWorkspace(const SamplingWorkspace &) = delete;
    SamplingWorkspace &operator=(const SamplingWorkspace &) = delete;
    ~SamplingWorkspace();

   private:
    struct State;
    explicit SamplingWorkspace(std::unique_ptr<State> state);
    friend class DistributedTransfer;
    std::unique_ptr<State> state_;
  };

  DistributedTransfer(const MeasurementSnapshot &snapshot,
                      const TransferOptions options,
                      distributed::CollectiveTransport &transport,
                      const std::shared_ptr<local::MemoryLedger> &ledger,
                      sam::benchmark::PerformanceProfileRecorder
                          *performance_profile = nullptr)
      : DistributedTransfer(snapshot.state(), snapshot.bit_order_site_ids(),
                            options, transport, ledger, performance_profile,
                            InternalTag{}, snapshot.right_canonical()) {}

  /// External checkpoint measurements use the already verified recovery.
  /// No gauge/normalization shortcut is inferred from its storage format.
  /// Recovery and its immutable state must outlive this transfer.
  DistributedTransfer(const distributed::RecoveredDistributedCheckpointV2& recovered,
                      const std::vector<std::size_t>& bit_order_site_ids,
                      const TransferOptions options,
                      distributed::CollectiveTransport& transport,
                      const std::shared_ptr<local::MemoryLedger>& ledger,
                      sam::benchmark::PerformanceProfileRecorder* profile=nullptr)
      : DistributedTransfer(recovered.state,bit_order_site_ids,options,transport,
                            ledger,profile,InternalTag{},false) {}

#if defined(SAM_STAGE7_MEASUREMENT_TEST_HOOKS) && \
    SAM_STAGE7_MEASUREMENT_TEST_HOOKS == 1
  /// Test-only entry point for independently constructed canonical states.
  DistributedTransfer(
      const distributed::DistributedBlockMps &state,
      const std::vector<std::size_t> &bit_order_site_ids,
      const TransferOptions options,
      distributed::CollectiveTransport &transport,
      const std::shared_ptr<local::MemoryLedger> &ledger,
      sam::benchmark::PerformanceProfileRecorder
          *performance_profile = nullptr, bool right_canonical_for_test = false)
      : DistributedTransfer(state, bit_order_site_ids, options, transport,
                            ledger, performance_profile, InternalTag{}, right_canonical_for_test) {}
#endif

  DistributedTransfer(DistributedTransfer &&) noexcept;
  DistributedTransfer &operator=(DistributedTransfer &&) noexcept;
  DistributedTransfer(const DistributedTransfer &) = delete;
  DistributedTransfer &operator=(const DistributedTransfer &) = delete;
  ~DistributedTransfer();

  sam::Complex ContractAmplitude(
      const std::vector<std::size_t> &block_physical_indices) const;
  sam::Complex ContractExpectation(
      const std::vector<SiteOperator> &ordered_right_to_left) const;
  /// Local arithmetic is parallel; all communication remains on this caller.
  ContractionBatchResult ContractBatch(
      const std::vector<ContractionQuery> &queries,
      const std::vector<SamplingRankCapacity> &rank_capacities,
      std::size_t maximum_batch_size = 0) const;

  struct OwnedRightEnvironment final {
    std::size_t block_ordinal;
    std::size_t rows;
    std::size_t columns;
    std::vector<sam::Complex> values;
  };

  // Prepared environments are also reused by ContractBatch to close general
  // MPS observables at their last operator block, without a gauge assumption.
  const std::vector<OwnedRightEnvironment> &OwnedRightEnvironments() const;
  /// Collective metadata-only policy, followed by shared environment construction
  /// only when early fixed closure is useful and conservative memory admission
  /// succeeds on every rank. True means closure is available (new, cached, or
  /// trusted right canonical); false means preparation was unnecessary or skipped
  /// for memory. The optional cap is this rank's caller-supplied workspace limit.
  bool PrepareFixedEnvironments(
      const std::vector<ContractionQuery>& queries,
      std::size_t available_workspace_bytes =
          std::numeric_limits<std::size_t>::max()) const;
  std::vector<double> ConditionalBlockWeights(
      std::size_t block_ordinal,
      const std::vector<sam::Complex> &left_prefix) const;
  std::vector<sam::Complex> AdvanceBlockPrefix(
      std::size_t block_ordinal, std::size_t physical_index,
      const std::vector<sam::Complex> &left_prefix) const;
  /// Reports conservative geometry without reserving memory or communicating.
  SamplingWorkspaceProfile sampling_workspace_profile() const;
  std::vector<SamplingRankCapacity> RefreshSamplingCapacities(
      const std::vector<SamplingRankCapacity>& capacities,
      std::size_t minimum_batch_size = 1) const;
  /// Reserves the complete conservative workspace before the first batch.
  SamplingWorkspace ReserveSamplingWorkspace(std::size_t bytes) const;
  /// Computes and validates conditional weights on the block owner.
  /// By default returns the table on all ranks; with broadcast_values=false,
  /// nonowners receive an empty values vector (shape metadata is unchanged).
  BatchedConditionalWeights BatchedConditionalBlockWeights(
      std::size_t block_ordinal, std::size_t batch_size,
      const std::vector<sam::Complex> &left_prefixes,
      std::size_t threads_per_rank, bool broadcast_values = true) const;
  bool SupportsStreamingSampling() const noexcept;
  // Optional dense ids must identify identical complete sampled histories;
  // equality of only the latest physical index is insufficient. Empty ids
  // preserve independent rows. The immutable source/environment are shared.
  StreamedBlockChoices SampleBlockStream(std::size_t block,std::size_t batch,
      const std::vector<sam::Complex>& prefixes,const std::vector<double>& uniforms,
      std::size_t threads,const std::vector<std::size_t>& prefix_groups = {},
      std::size_t batch_begin = 0) const;
  /// Owner responsible for a block's conditional contraction and choice.
  std::size_t block_owner_rank(std::size_t block_ordinal) const;
  /// Advances independent prefix slots and delivers them to the next owner.
  BatchedBlockPrefixes BatchedAdvanceBlockPrefixes(
      std::size_t block_ordinal, std::size_t batch_size,
      const std::vector<std::size_t> &physical_indices,
      const std::vector<sam::Complex> &left_prefixes,
      std::size_t threads_per_rank) const;
  /// Validates a Hermitian scalar and canonicalizes accepted roundoff to real.
  sam::Complex RequireHermitian(sam::Complex value) const;

  const std::vector<std::size_t> &bit_order_site_ids() const noexcept;
  std::size_t block_count() const noexcept;
  const std::vector<std::size_t> &block_site_ids(
      std::size_t block_ordinal) const;

 private:
  friend SamplingResult SampleBorn(const SamplingRequest &,
      const SamplingRuntimeRequest &, DistributedTransfer &,
      distributed::CollectiveTransport &);
  BatchedBlockPrefixes AdvanceSharedSamplePrefixes(
      std::size_t block,std::size_t batch,const std::vector<std::size_t>& physical,
      const std::vector<sam::Complex>& prefixes,std::size_t threads,
      const std::vector<double>& masses,const std::vector<std::size_t>& histories) const;
  // Only SampleBorn may assert that its choices were collectively broadcast.
  BatchedBlockPrefixes AdvanceBlockPrefixesImpl(
      std::size_t block_ordinal, std::size_t batch_size,
      const std::vector<std::size_t> &physical_indices,
      const std::vector<sam::Complex> &left_prefixes,
      std::size_t threads_per_rank, bool choices_broadcast,
      const std::vector<double>* selected_masses=nullptr) const;
  bool ContractGraph(const std::vector<ContractionQuery>&,
      const std::vector<SamplingRankCapacity>&, std::size_t, std::size_t,
      ContractionBatchResult&) const;
  struct InternalTag final {};
  struct Impl;

  DistributedTransfer(
      const distributed::DistributedBlockMps &state,
      const std::vector<std::size_t> &bit_order_site_ids,
      TransferOptions options, distributed::CollectiveTransport &transport,
      const std::shared_ptr<local::MemoryLedger> &ledger,
      sam::benchmark::PerformanceProfileRecorder *performance_profile,
      InternalTag, bool right_canonical);

  std::unique_ptr<Impl> impl_;
};

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_DISTRIBUTED_TRANSFER_H_
