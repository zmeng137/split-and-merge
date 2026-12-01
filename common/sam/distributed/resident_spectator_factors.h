#ifndef SAM_DISTRIBUTED_RESIDENT_SPECTATOR_FACTORS_H_
#define SAM_DISTRIBUTED_RESIDENT_SPECTATOR_FACTORS_H_
#include "distributed/active_bits_factorization_plan.h"
#include "distributed/collective_transport.h"
#include "distributed/distributed_orthogonalization.h"
#include "local/memory_budget.h"
#include <memory>
namespace sam::distributed {
class FactorSourceLayoutPlan;
class ResidentSpectatorOwnerEmbedding;
struct ResidentSpectatorSettings {
  std::uint64_t schedule_fingerprint;
  std::size_t maximum_message_elements=4096;
  std::size_t maximum_metadata_bytes=262144;
};
// Provider-owned Q and triangular factor, never converted to a boundary Gamma.
// This is a numerical leaf preparation, not a formal-state publication receipt.
class ResidentSpectatorFactors final {
 public:
  ResidentSpectatorFactors(ResidentSpectatorFactors&&) noexcept=default;
  ResidentSpectatorFactors& operator=(ResidentSpectatorFactors&&)=delete;
  ResidentSpectatorFactors(const ResidentSpectatorFactors&)=delete;
  ResidentSpectatorFactors& operator=(const ResidentSpectatorFactors&)=delete;
  const OrthogonalizationPlan& plan() const noexcept {return *plan_;}
  const DistributedImplicitOrthogonalFactor& implicit_factor() const noexcept {return factors_.implicit_factor();}
  const DistributedTriangularFactor& triangular_factor() const noexcept {return factors_.triangular_factor();}
  std::uint64_t active_plan_fingerprint() const noexcept {return active_;}
  std::uint64_t source_layout_fingerprint() const noexcept {return source_layout_;}
  std::uint64_t source_generation() const noexcept {return generation_;}
  std::uint64_t source_digest() const noexcept {return digest_;}
  std::size_t logical_rank() const noexcept {return rank_;}
  std::size_t resident_bytes() const noexcept {return implicit_lease_.bytes()+triangular_lease_.bytes()+metadata_lease_.bytes();}
  void ValidateSource(const PersistentDistributedTensorView&,const ActiveBitsFactorizationPlan&) const;
  // Compact provider ranks remain compact; these bind their actual global source.
  bool owner_embedded() const noexcept {return plan_ && embedding_!=0;}
  std::uint64_t owner_embedding_fingerprint() const noexcept {return plan_?embedding_:0;}
  std::uint64_t global_source_fingerprint() const noexcept {return plan_?global_source_:0;}
  std::uint64_t compact_transport_fingerprint() const noexcept {return plan_?compact_transport_:0;}
  void ValidateSource(const FactorSourceLayoutPlan&,const ResidentSpectatorOwnerEmbedding&) const;
 private:
  ResidentSpectatorFactors(std::unique_ptr<const OrthogonalizationPlan>,
      DistributedOrthogonalizationResult, sam::local::MemoryReservation,
      sam::local::MemoryReservation,sam::local::MemoryReservation,
      std::uint64_t active,std::uint64_t layout,std::uint64_t generation,
      std::uint64_t digest,std::size_t rank) noexcept;
  friend ResidentSpectatorFactors PrepareResidentSpectatorFactors(
      const PersistentDistributedTensorView&, const ActiveBitsFactorizationPlan&,
      const ResidentSpectatorSettings&, const DistributedOrthogonalizationBackend&,
      CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&);
  friend ResidentSpectatorFactors PrepareResidentSpectatorFactors(
      const FactorSourceLayoutPlan&,const ResidentSpectatorOwnerEmbedding&,
      const ResidentSpectatorSettings&,const DistributedOrthogonalizationBackend&,
      CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&);
  sam::local::MemoryReservation implicit_lease_,triangular_lease_,metadata_lease_;
  std::unique_ptr<const OrthogonalizationPlan> plan_;
  DistributedOrthogonalizationResult factors_;
  std::uint64_t active_,source_layout_,generation_,digest_;
  std::size_t rank_;
  std::uint64_t embedding_=0,global_source_=0,compact_transport_=0;
};
ResidentSpectatorFactors PrepareResidentSpectatorFactors(
    const PersistentDistributedTensorView&, const ActiveBitsFactorizationPlan&,
    const ResidentSpectatorSettings&, const DistributedOrthogonalizationBackend&,
    CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&);
// Members only: callers coordinate full-world readiness before entering the
// actual owner communicator. Nonmembers hold no factors/plan/provider output.
ResidentSpectatorFactors PrepareResidentSpectatorFactors(
    const FactorSourceLayoutPlan&,const ResidentSpectatorOwnerEmbedding&,
    const ResidentSpectatorSettings&,const DistributedOrthogonalizationBackend&,
    CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&);
} // namespace sam::distributed
#endif
