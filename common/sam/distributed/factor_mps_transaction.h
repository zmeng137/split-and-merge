#ifndef SAM_DISTRIBUTED_FACTOR_MPS_TRANSACTION_H_
#define SAM_DISTRIBUTED_FACTOR_MPS_TRANSACTION_H_
#include "distributed/distributed_factor_block_mps.h"
#include "distributed/collective_transport.h"
#include "local/local_errors.h"
#include <cstdio>
#include <new>
#include "contracts/circuit_ir.h"
namespace sam::distributed {
class FactorSourcePairBinding;
class FactorNumericalRegroupAccess;
class FactorFinalNormalizationAccess;
class FactorLocalGateFlushAccess;
struct FactorGateBatch final {
  std::uint64_t expected_source_generation;
  std::uint64_t successor_generation;
  std::size_t layer_ordinal;
  std::size_t wave_ordinal;
  std::vector<FactorGateOccurrence> occurrences;
};
class FactorGenerationSnapshot final {
 public:
  FactorGenerationSnapshot(FactorGenerationSnapshot&&) noexcept;
  FactorGenerationSnapshot& operator=(FactorGenerationSnapshot&&) noexcept;
  FactorGenerationSnapshot(const FactorGenerationSnapshot&)=delete;
  FactorGenerationSnapshot& operator=(const FactorGenerationSnapshot&)=delete;
  ~FactorGenerationSnapshot() noexcept;
  bool valid() const noexcept {return control_!=nullptr;}
  std::uint64_t fingerprint() const;
  std::uint64_t generation() const;
  const std::vector<ImmutableFactorTensor>& factors() const;
  const FactorStorageIdentity& storage_identity() const;
  const std::vector<ImmutableFactorDiagonal>& diagonals() const;
  const std::vector<FactorGateOccurrence>& gate_tape() const;
  const FactorProgress& progress() const;
  const FactorStateLimits& limits() const;
  std::uint64_t representation_revision() const;
  std::size_t logical_rank() const;
  std::size_t world_size() const;
  const std::string& process_group_id() const;
  const std::shared_ptr<sam::local::MemoryLedger>& memory_ledger() const;
 private:
  FactorGenerationSnapshot(std::shared_ptr<const detail::FactorStateData>,std::shared_ptr<detail::FactorCommitControl>) noexcept;
  void Release() noexcept;
  std::shared_ptr<const detail::FactorStateData> data_;
  std::shared_ptr<detail::FactorCommitControl> control_;
  friend FactorGenerationSnapshot BindFactorGenerationSnapshot(const DistributedFactorBlockMps&,CollectiveTransport&);
  friend class FactorNumericalRegroupAccess;
  friend class FactorFinalNormalizationAccess;
  friend class FactorLocalGateFlushAccess;
  friend FactorSuccessorCandidate BuildFactorLogicalRegroupCandidate(FactorGenerationSnapshot&&,DistributedPartitionIdentityInput,CollectiveTransport&);
  friend FactorSuccessorCandidate BuildFactorGateAppendCandidate(FactorGenerationSnapshot&&,const sam::CircuitIR&,const FactorGateBatch&,CollectiveTransport&);
  friend FactorCommitReceipt CommitFactorSuccessor(DistributedFactorBlockMps*,FactorSuccessorCandidate&&,CollectiveTransport&);
  friend class FactorSourcePairBinding;
  friend FactorSourcePairBinding BindFactorSourcePair(const FactorGenerationSnapshot&,std::size_t,CollectiveTransport&);
};
// Source provenance only: a complete two-factor logical root, its immutable
// physical pieces/diagonals and exact intersecting tape occurrences. This is
// neither a numerical execution receipt nor permission to publish children.
// Binding retains source storage but does not keep a generation frozen.
class FactorSourcePairBinding final {
 public:
  FactorSourcePairBinding(const FactorSourcePairBinding&)=default;
  FactorSourcePairBinding& operator=(const FactorSourcePairBinding&)=default;
  std::uint64_t fingerprint() const noexcept;
  std::uint64_t source_fingerprint() const noexcept;
  std::uint64_t source_generation() const noexcept;
  std::uint64_t source_revision() const noexcept;
  const FactorStorageIdentity& source_storage_identity() const noexcept;
  std::size_t left_factor_index() const noexcept;
  const ImmutableFactorTensor& left_factor() const noexcept;
  const ImmutableFactorTensor& right_factor() const noexcept;
  const ImmutableFactorDiagonal& connector() const noexcept;
  // nullptr denotes the open left boundary (unit scalar). Existing values
  // are strictly positive; no inverse cutoff or alternate Lambda is allowed.
  const ImmutableFactorDiagonal* old_left_lambda() const noexcept;
  const std::vector<std::size_t>& consumed_tape_indices() const noexcept;
  const std::vector<std::size_t>& preserved_tape_indices() const noexcept;
  const FactorGateOccurrence& gate_occurrence(std::size_t) const;
  void ValidateSource(const FactorGenerationSnapshot&) const;
 private:
  struct Data;
  explicit FactorSourcePairBinding(std::shared_ptr<const Data>);
  std::shared_ptr<const Data> data_;
  friend FactorSourcePairBinding BindFactorSourcePair(const FactorGenerationSnapshot&,std::size_t,CollectiveTransport&);
};
FactorSourcePairBinding BindFactorSourcePair(const FactorGenerationSnapshot&,
    std::size_t left_factor_id,CollectiveTransport&);
// Publication telemetry only; this is not scientific retention evidence.
struct FactorCommitReceipt final {
  std::uint64_t source_fingerprint,successor_fingerprint;
  std::uint64_t source_generation,successor_generation,successor_revision;
  std::size_t retained_factor_count,retained_diagonal_count,appended_gate_count;
};
class FactorSuccessorCandidate final {
 public:
  FactorSuccessorCandidate(FactorSuccessorCandidate&&) noexcept=default;
  FactorSuccessorCandidate& operator=(FactorSuccessorCandidate&&) noexcept=default;
  FactorSuccessorCandidate(const FactorSuccessorCandidate&)=delete;
  FactorSuccessorCandidate& operator=(const FactorSuccessorCandidate&)=delete;
  bool valid() const noexcept {return source_.valid() && successor_!=nullptr;}
 private:
  FactorSuccessorCandidate(FactorGenerationSnapshot&&,std::shared_ptr<const detail::FactorStateData>,std::size_t) noexcept;
  FactorGenerationSnapshot source_;
  std::shared_ptr<const detail::FactorStateData> successor_;
  std::size_t appended_;
  friend class FactorNumericalRegroupAccess;
  friend class FactorFinalNormalizationAccess;
  friend class FactorLocalGateFlushAccess;
  friend FactorSuccessorCandidate BuildFactorLogicalRegroupCandidate(FactorGenerationSnapshot&&,DistributedPartitionIdentityInput,CollectiveTransport&);
  friend FactorSuccessorCandidate BuildFactorGateAppendCandidate(FactorGenerationSnapshot&&,const sam::CircuitIR&,const FactorGateBatch&,CollectiveTransport&);
  friend FactorCommitReceipt CommitFactorSuccessor(DistributedFactorBlockMps*,FactorSuccessorCandidate&&,CollectiveTransport&);
};
FactorGenerationSnapshot BindFactorGenerationSnapshot(const DistributedFactorBlockMps&,CollectiveTransport&);
FactorSuccessorCandidate BuildFactorLogicalRegroupCandidate(FactorGenerationSnapshot&&,DistributedPartitionIdentityInput,CollectiveTransport&);
FactorSuccessorCandidate BuildFactorGateAppendCandidate(FactorGenerationSnapshot&&,const sam::CircuitIR&,const FactorGateBatch&,CollectiveTransport&);
FactorCommitReceipt CommitFactorSuccessor(DistributedFactorBlockMps*,FactorSuccessorCandidate&&,CollectiveTransport&);
namespace detail {
// Fixed protocol namespace; request identities are agreed as data before use.
inline CollectiveOperationKey FactorKey(CollectiveTransport& t,std::uint64_t event,std::uint64_t phase) {
  return BuildCollectiveOperationKey({t.process_group_fingerprint(),UINT64_C(0x464143544f525631),event,phase,0});
}
template<class F> void FactorPhase(CollectiveTransport& t,std::uint64_t event,std::uint64_t phase,F&& f) {
  auto status=NoDistributedFailure();
  // Keep the original local cause alive through agreement without allocating.
  // Only the agreed failing rank emits it; successful phases remain silent.
  char cause[512];
  cause[0]='\0';
  try {f();}
  catch(const std::bad_alloc& e) {
    status=BuildDistributedFailure(DistributedFailureCode::kResource,t.logical_rank(),event,phase);
    std::snprintf(cause,sizeof(cause),"%s",e.what());
  }
  catch(const sam::local::ResourceLimit& e) {
    status=BuildDistributedFailure(DistributedFailureCode::kResource,t.logical_rank(),event,phase);
    std::snprintf(cause,sizeof(cause),"%s",e.what());
  }
  catch(const std::exception& e) {
    status=BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,t.logical_rank(),event,phase);
    std::snprintf(cause,sizeof(cause),"%s",e.what());
  }
  catch(...) {
    status=BuildDistributedFailure(DistributedFailureCode::kProtocolMismatch,t.logical_rank(),event,phase);
    std::snprintf(cause,sizeof(cause),"%s","non-standard exception");
  }
  const auto agreed=t.Agree(FactorKey(t,event,phase),status);
  if(agreed.ok() && !status.ok()) throw sam::local::InternalFault("factor transport accepted a local failure");
  if(!agreed.ok()) {
    if(!status.ok() && t.logical_rank()==agreed.logical_rank()) {
      std::fprintf(stderr,"SAM_FACTOR_PHASE_FAILURE rank=%zu event=0x%016llx phase=%llu cause=%s\n",
          t.logical_rank(),static_cast<unsigned long long>(event),
          static_cast<unsigned long long>(phase),cause);
    }
    if(agreed.code()==DistributedFailureCode::kResource)
      throw sam::local::ResourceLimit("factor state collective resource admission failed");
    throw sam::local::LocalInputError("factor state collective preparation failed");
  }
}
void FactorAgreeIdentity(CollectiveTransport&,std::uint64_t event,std::uint64_t phase,std::uint64_t identity);
}
}  // namespace sam::distributed
#endif

