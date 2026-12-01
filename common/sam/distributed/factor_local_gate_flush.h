#ifndef SAM_DISTRIBUTED_FACTOR_LOCAL_GATE_FLUSH_H_
#define SAM_DISTRIBUTED_FACTOR_LOCAL_GATE_FLUSH_H_
#include "distributed/factor_mps_transaction.h"
#include <limits>
namespace sam::distributed {
struct FactorLocalGateFlushOptions final {
  std::size_t maximum_multiply_adds=std::numeric_limits<std::size_t>::max();
  std::size_t maximum_panel_elements=65536;
  // Zero keeps the original single-gate reference route. At most six active
  // bits and the actual panel cap; grouping requires an exact byte-saving proof.
  std::size_t maximum_batch_active_bits=6;
  std::size_t maximum_batch_proof_bytes=65536;
};
struct FactorLocalGateFlushStatistics final {
  std::uint64_t outbound_payload_bytes=0,inbound_payload_bytes=0;
  std::size_t local_gate_orbits=0,local_multiply_adds=0,maximum_panel_elements=0;
};
class FactorLocalGateFlushPlan final {
 public:
  bool valid() const noexcept{return !!data_;}
  bool has_work() const noexcept;
  bool requires_payload_routing() const noexcept;
  std::uint64_t fingerprint() const noexcept;
  std::uint64_t source_fingerprint() const noexcept;
  std::size_t local_candidate_bytes() const noexcept;
  const std::vector<std::size_t>& selected_tape_indices() const;
  const std::vector<std::size_t>& retained_tape_indices() const;
 private:
  struct Data;
  explicit FactorLocalGateFlushPlan(std::shared_ptr<const Data> d):data_(std::move(d)){}
  std::shared_ptr<const Data> data_;
  friend FactorLocalGateFlushPlan PlanFactorLocalGateFlush(const FactorGenerationSnapshot&,const FactorLocalGateFlushOptions&,CollectiveTransport&);
  friend class FactorLocalGateFlushAccess;
};
class CommittedFactorLocalGateFlush;
class FactorLocalGateFlushCandidate final {
 public:
  FactorLocalGateFlushCandidate(FactorLocalGateFlushCandidate&&) noexcept=default;
  FactorLocalGateFlushCandidate& operator=(FactorLocalGateFlushCandidate&&) noexcept=default;
  bool valid() const noexcept{return candidate_.valid();}
  std::size_t consumed_gate_count() const noexcept{return consumed_;}
  std::uint64_t plan_fingerprint() const noexcept{return plan_;}
  const FactorLocalGateFlushStatistics& statistics() const noexcept{return statistics_;}
 private:
  FactorLocalGateFlushCandidate(FactorSuccessorCandidate&& c,std::size_t n,std::uint64_t p,FactorLocalGateFlushStatistics stats) noexcept:candidate_(std::move(c)),consumed_(n),plan_(p),statistics_(stats){}
  FactorSuccessorCandidate candidate_;
  std::size_t consumed_;
  std::uint64_t plan_;
  FactorLocalGateFlushStatistics statistics_;
  friend class FactorLocalGateFlushAccess;
  friend class CommittedFactorLocalGateFlush;
  friend CommittedFactorLocalGateFlush CommitFactorLocalGateFlush(DistributedFactorBlockMps*,FactorLocalGateFlushCandidate&&,CollectiveTransport&);
};
class CommittedFactorLocalGateFlush final {
 public:
  const FactorCommitReceipt& commit() const noexcept{return commit_;}
  std::size_t consumed_gate_count() const noexcept{return consumed_;}
  std::uint64_t plan_fingerprint() const noexcept{return plan_;}
  const FactorLocalGateFlushStatistics& statistics() const noexcept{return statistics_;}
 private:
  CommittedFactorLocalGateFlush(FactorCommitReceipt c,std::size_t n,std::uint64_t p,FactorLocalGateFlushStatistics stats) noexcept:commit_(c),consumed_(n),plan_(p),statistics_(stats){}
  FactorCommitReceipt commit_;
  std::size_t consumed_;
  std::uint64_t plan_;
  FactorLocalGateFlushStatistics statistics_;
  friend CommittedFactorLocalGateFlush CommitFactorLocalGateFlush(DistributedFactorBlockMps*,FactorLocalGateFlushCandidate&&,CollectiveTransport&);
};
FactorLocalGateFlushPlan PlanFactorLocalGateFlush(const FactorGenerationSnapshot&,const FactorLocalGateFlushOptions&,CollectiveTransport&);
// The source is moved only after all gates, checksums and private state agree.
// No-work plans are inspected by the coordinator rather than committed.
FactorLocalGateFlushCandidate BuildFactorLocalGateFlushCandidate(FactorGenerationSnapshot&&,const FactorLocalGateFlushPlan&,CollectiveTransport&);
CommittedFactorLocalGateFlush CommitFactorLocalGateFlush(DistributedFactorBlockMps*,FactorLocalGateFlushCandidate&&,CollectiveTransport&);
}
#endif
