#ifndef SAM_DISTRIBUTED_FACTOR_COMPLETED_RUN_CHECKPOINT_H_
#define SAM_DISTRIBUTED_FACTOR_COMPLETED_RUN_CHECKPOINT_H_
#include "distributed/factor_run_session.h"
#include "distributed/factor_checkpoint_v1.h"
namespace sam::distributed {
struct FactorCompletedRunCheckpointOptions final {
  FactorCheckpointV1Options checkpoint;
  std::size_t maximum_journal_bytes=4*1024*1024;
};
enum class FactorCompletedRunPublicationStage:std::uint8_t {
  kCheckpoint,kJournal,kComplete,kDurabilityUncertain,kInvalid=255
};
class PublishedCompletedFactorRun;
// Owns a frozen immutable final source and admitted journal bytes. The completed
// run may be moved/destroyed after Begin. Both I/O objects must outlive the attempt.
// SAMFPC1 alone is not completed publication: the journal is the final commit
// marker. A product can publish both within its surrounding staging directory.
class FactorCompletedRunPublication final {
 public:
  FactorCompletedRunPublication(FactorCompletedRunPublication&&) noexcept;
  FactorCompletedRunPublication& operator=(FactorCompletedRunPublication&&) noexcept;
  ~FactorCompletedRunPublication() noexcept;
  FactorCompletedRunPublication(const FactorCompletedRunPublication&)=delete;
  FactorCompletedRunPublication& operator=(const FactorCompletedRunPublication&)=delete;
  bool valid()const noexcept;
  FactorCompletedRunPublicationStage stage()const noexcept;
  std::uint64_t source_fingerprint()const noexcept;
  std::uint64_t run_configuration_fingerprint()const noexcept;
  std::size_t journal_bytes()const noexcept;
 private:
  struct Data;std::unique_ptr<Data> data_;
  explicit FactorCompletedRunPublication(std::unique_ptr<Data>)noexcept;
  friend FactorCompletedRunPublication BeginFactorCompletedRunPublication(
      const InMemoryCompletedFactorRun&,const FactorCompletedRunCheckpointOptions&,
      CollectiveTransport&,DistributedCheckpointIo&,DistributedCheckpointIo&,
      const std::shared_ptr<local::MemoryLedger>&);
  friend void AdvanceFactorCompletedRunPublication(FactorCompletedRunPublication*,CollectiveTransport&);
  friend PublishedCompletedFactorRun FinishFactorCompletedRunPublication(FactorCompletedRunPublication&&,CollectiveTransport&);
};
// SAMFCJ1 container, internal schema version 2: encodes the actual flush setting.
// Private issuance after actual durable I/O; no decoder or resume API can mint it.
class PublishedCompletedFactorRun final {
 public:
  PublishedCompletedFactorRun(PublishedCompletedFactorRun&&)noexcept=default;
  PublishedCompletedFactorRun& operator=(PublishedCompletedFactorRun&&)noexcept=default;
  PublishedCompletedFactorRun(const PublishedCompletedFactorRun&)=delete;
  PublishedCompletedFactorRun& operator=(const PublishedCompletedFactorRun&)=delete;
  const FactorCheckpointV1Receipt& checkpoint()const noexcept{return checkpoint_;}
  const Sha256Digest& journal_digest()const noexcept{return journal_digest_;}
  std::uint64_t journal_request_identity()const noexcept{return journal_request_;}
  std::uint64_t run_configuration_fingerprint()const noexcept{return configuration_;}
  std::size_t journal_bytes()const noexcept{return journal_bytes_;}
  bool local_gate_flush_enabled()const noexcept{return local_gate_flush_;}
 private:
  PublishedCompletedFactorRun(FactorCheckpointV1Receipt,Sha256Digest,std::uint64_t,std::uint64_t,std::size_t,bool)noexcept;
  FactorCheckpointV1Receipt checkpoint_;Sha256Digest journal_digest_;
  std::uint64_t journal_request_,configuration_;std::size_t journal_bytes_;bool local_gate_flush_;
  friend PublishedCompletedFactorRun FinishFactorCompletedRunPublication(FactorCompletedRunPublication&&,CollectiveTransport&);
};
FactorCompletedRunPublication BeginFactorCompletedRunPublication(
    const InMemoryCompletedFactorRun&,const FactorCompletedRunCheckpointOptions&,
    CollectiveTransport&,DistributedCheckpointIo& checkpoint,DistributedCheckpointIo& journal,
    const std::shared_ptr<local::MemoryLedger>&);
// One component per call. Checkpoint success is retained across journal failure.
// Ordinary failure preserves explicit retry. Uncertain publication is terminal.
void AdvanceFactorCompletedRunPublication(FactorCompletedRunPublication*,CollectiveTransport&);
PublishedCompletedFactorRun FinishFactorCompletedRunPublication(FactorCompletedRunPublication&&,CollectiveTransport&);
}
#endif
