#ifndef SAM_DISTRIBUTED_FACTOR_CHECKPOINT_V1_H_
#define SAM_DISTRIBUTED_FACTOR_CHECKPOINT_V1_H_
#include "distributed/factor_mps_transaction.h"
#include "distributed/distributed_checkpoint_io.h"
#include "contracts/sha256.h"
#include <limits>
#include <stdexcept>
namespace sam::distributed {
struct FactorCheckpointV1Options final {
  // Opaque association supplied by the authenticated caller, not numerical proof.
  std::uint64_t scientific_configuration_fingerprint;
  std::size_t maximum_index_bytes=1024*1024;
  std::size_t io_tile_bytes=64*1024;
  std::uint64_t native_offset_max=std::numeric_limits<std::int64_t>::max();
};
class FactorCheckpointDurabilityUncertain final:public std::runtime_error {
 public:
  explicit FactorCheckpointDurabilityUncertain(std::uint64_t request)
      :std::runtime_error("SAMFPC1 publication may exist but durability is uncertain"),request_(request){}
  std::uint64_t request_identity() const noexcept{return request_;}
 private:std::uint64_t request_;
};
class FactorCheckpointV1Receipt final {
 public:
  std::uint64_t source_fingerprint() const noexcept{return source_;}
  std::uint64_t generation() const noexcept{return generation_;}
  std::uint64_t scientific_configuration_fingerprint() const noexcept{return configuration_;}
  std::uint64_t total_bytes() const noexcept{return bytes_;}
  std::uint64_t request_identity() const noexcept{return request_;}
  const sam::Sha256Digest& index_digest() const noexcept{return index_;}
  const sam::Sha256Digest& payload_digest() const noexcept{return payload_;}
 private:
  FactorCheckpointV1Receipt(std::uint64_t s,std::uint64_t g,std::uint64_t c,std::uint64_t b,std::uint64_t r,
      sam::Sha256Digest i,sam::Sha256Digest p) noexcept:source_(s),generation_(g),configuration_(c),bytes_(b),request_(r),index_(i),payload_(p){}
  std::uint64_t source_,generation_,configuration_,bytes_,request_;
  sam::Sha256Digest index_,payload_;
  friend FactorCheckpointV1Receipt PublishFactorCheckpointV1(const FactorGenerationSnapshot&,
      const FactorCheckpointV1Options&,CollectiveTransport&,DistributedCheckpointIo&);
};
// Holds the caller's live frozen snapshot throughout staged write, readback,
// no-replace publication and directory sync. Ordinary failure preserves it.
FactorCheckpointV1Receipt PublishFactorCheckpointV1(const FactorGenerationSnapshot&,
    const FactorCheckpointV1Options&,CollectiveTransport&,DistributedCheckpointIo&);
// First version recovers exact original world/owners and a fresh freeze control.
// Verifies both byte digests and every object before a formal state can escape.
DistributedFactorBlockMps RecoverFactorCheckpointV1(DistributedCheckpointIo&,
    const FactorCheckpointV1Options&,const std::string& expected_source_circuit_fingerprint,
    CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&);
}
#endif
