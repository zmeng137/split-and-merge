#ifndef SAM_DISTRIBUTED_FACTOR_LAYER_EXECUTOR_H_
#define SAM_DISTRIBUTED_FACTOR_LAYER_EXECUTOR_H_
#include "distributed/factor_mps_transaction.h"
#include "distributed/distributed_layer_compiler.h"
namespace sam::distributed {
class FactorLayerWaveCandidate;
class CommittedFactorLayerWave;
// Private whole-layer program plus one exact current source binding. Compilation
// evidence is kept distinct from actual committed-wave authority. No payload is
// retained by a program or receipt; only its admitted metadata remains shared.
class FactorLayerPlan final {
 public:
  FactorLayerPlan(FactorLayerPlan&&) noexcept=default;
  FactorLayerPlan& operator=(FactorLayerPlan&&) noexcept=default;
  FactorLayerPlan(const FactorLayerPlan&)=delete;
  FactorLayerPlan& operator=(const FactorLayerPlan&)=delete;
  bool valid() const noexcept {return static_cast<bool>(data_);}
  std::uint64_t fingerprint() const noexcept;
  std::uint64_t source_fingerprint() const noexcept;
  std::uint64_t source_revision() const noexcept;
  std::size_t metadata_reserved_bytes() const noexcept;
  const DistributedLayerPlan& compiled_plan() const;
  const CompiledLayerReceipt& compiled_receipt() const;
  const FactorGateBatch& next_batch() const;
 private:
  struct Data;
  explicit FactorLayerPlan(std::shared_ptr<const Data>) noexcept;
  std::shared_ptr<const Data> data_;
  friend FactorLayerPlan CompileFactorLayer(const FactorGenerationSnapshot&,const CircuitIR&,
      runner::RetentionPolicy,runner::NormSchedule,const DistributedLayerCompilerContext&,CollectiveTransport&,const CircuitLoweringLineage*);
  friend FactorLayerPlan AdvanceFactorLayerPlan(const FactorGenerationSnapshot&,CommittedFactorLayerWave&&,CollectiveTransport&);
  friend FactorLayerWaveCandidate BuildFactorLayerWaveCandidate(FactorGenerationSnapshot&&,FactorLayerPlan&&,CollectiveTransport&);
  friend class CommittedFactorLayerWave;
};
class FactorLayerWaveCandidate final {
 public:
  FactorLayerWaveCandidate(FactorLayerWaveCandidate&&) noexcept=default;
  FactorLayerWaveCandidate& operator=(FactorLayerWaveCandidate&&) noexcept=default;
  FactorLayerWaveCandidate(const FactorLayerWaveCandidate&)=delete;
  FactorLayerWaveCandidate& operator=(const FactorLayerWaveCandidate&)=delete;
  bool valid() const noexcept {return candidate_.valid() && plan_.valid();}
 private:
  FactorLayerWaveCandidate(FactorSuccessorCandidate&&,FactorLayerPlan&&) noexcept;
  FactorSuccessorCandidate candidate_;
  FactorLayerPlan plan_;
  friend FactorLayerWaveCandidate BuildFactorLayerWaveCandidate(FactorGenerationSnapshot&&,FactorLayerPlan&&,CollectiveTransport&);
  friend CommittedFactorLayerWave CommitFactorLayerWave(DistributedFactorBlockMps*,FactorLayerWaveCandidate&&,CollectiveTransport&);
};
// Issued only after the represented wave is actually committed. layer_complete
// describes this program's last wave; it does not finalize a circuit/run/output.
class CommittedFactorLayerWave final {
 public:
  CommittedFactorLayerWave(CommittedFactorLayerWave&&) noexcept=default;
  CommittedFactorLayerWave& operator=(CommittedFactorLayerWave&&) noexcept=default;
  CommittedFactorLayerWave(const CommittedFactorLayerWave&)=delete;
  CommittedFactorLayerWave& operator=(const CommittedFactorLayerWave&)=delete;
  bool valid() const noexcept {return plan_.valid();}
  bool layer_complete() const;
  std::size_t wave_ordinal() const;
  const CompiledLayerReceipt& compiled_receipt() const;
  std::uint64_t successor_fingerprint() const noexcept {return commit_.successor_fingerprint;}
  std::uint64_t successor_generation() const noexcept {return commit_.successor_generation;}
 private:
  CommittedFactorLayerWave(FactorLayerPlan&&,FactorCommitReceipt) noexcept;
  FactorLayerPlan plan_;
  FactorCommitReceipt commit_;
  friend FactorLayerPlan AdvanceFactorLayerPlan(const FactorGenerationSnapshot&,CommittedFactorLayerWave&&,CollectiveTransport&);
  friend CommittedFactorLayerWave CommitFactorLayerWave(DistributedFactorBlockMps*,FactorLayerWaveCandidate&&,CollectiveTransport&);
};
// Execution compilation requires a real layer boundary. No origin generation is
// inferred from progress. Cross-logical tasks reject before the first append.
FactorLayerPlan CompileFactorLayer(const FactorGenerationSnapshot&,const CircuitIR&,
    runner::RetentionPolicy,runner::NormSchedule,const DistributedLayerCompilerContext&,CollectiveTransport&,
    const CircuitLoweringLineage* lineage=nullptr);
// An actual prior commit and its exact successor snapshot authorize advancement.
// Intervening normalization/regroup reject. Fresh midlayer compilation cannot
// reconstruct this authority without the original program and actual receipt.
FactorLayerPlan AdvanceFactorLayerPlan(const FactorGenerationSnapshot&,CommittedFactorLayerWave&&,CollectiveTransport&);
FactorLayerWaveCandidate BuildFactorLayerWaveCandidate(FactorGenerationSnapshot&&,FactorLayerPlan&&,CollectiveTransport&);
CommittedFactorLayerWave CommitFactorLayerWave(DistributedFactorBlockMps*,FactorLayerWaveCandidate&&,CollectiveTransport&);
}
#endif
