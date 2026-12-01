#ifndef SAM_DISTRIBUTED_FACTOR_NORM_H_
#define SAM_DISTRIBUTED_FACTOR_NORM_H_
#include "distributed/factor_mps_transaction.h"
#include <utility>
namespace sam::platform {class MpiFactorRunAccess;}
namespace sam::distributed {
struct FactorNormOptions final {
  std::size_t spectator_tile_count=16;
  std::size_t transfer_tile_elements=4096;
  std::size_t maximum_active_register_elements=4096;
  double imaginary_absolute_tolerance=1e-13;
  double imaginary_relative_tolerance=1e-12;
  // Combined resident capacity of two selected G-column panels and a Gram
  // slice. No full G is formed; the existing hard admission cap is unchanged.
  std::size_t maximum_gate_operator_elements=65536;
  std::size_t maximum_pair_multiply_adds=std::size_t{1}<<36;
};
class VerifiedFactorNorm;
class FactorNormPlan final {
 public:
  bool valid() const noexcept {return static_cast<bool>(data_);}
  std::uint64_t fingerprint() const noexcept;
  std::uint64_t source_fingerprint() const noexcept;
  std::uint64_t generation() const noexcept;
  std::size_t workspace_bytes() const noexcept;
 private:
  struct Data;
  explicit FactorNormPlan(std::shared_ptr<const Data>) noexcept;
  std::shared_ptr<const Data> data_;
  friend FactorNormPlan PlanFactorNorm(const FactorGenerationSnapshot&,const FactorNormOptions&,CollectiveTransport&);
  friend VerifiedFactorNorm ComputeFactorNorm(const FactorGenerationSnapshot&,const FactorNormPlan&,CollectiveTransport&);
};
class VerifiedFactorNorm final {
 public:
  VerifiedFactorNorm(const VerifiedFactorNorm&)=delete;
  VerifiedFactorNorm& operator=(const VerifiedFactorNorm&)=delete;
  VerifiedFactorNorm(VerifiedFactorNorm&& other) noexcept
      :squared_(other.squared_),imaginary_(other.imaginary_),source_(other.source_),
       plan_(other.plan_),generation_(other.generation_),valid_(std::exchange(other.valid_,false)){}
  VerifiedFactorNorm& operator=(VerifiedFactorNorm&& other) noexcept {
    if(this!=&other){squared_=other.squared_;imaginary_=other.imaginary_;source_=other.source_;
      plan_=other.plan_;generation_=other.generation_;valid_=std::exchange(other.valid_,false);}
    return *this;
  }
  bool valid() const noexcept {return valid_;}
  double squared_norm() const noexcept {return squared_;}
  double imaginary_residual() const noexcept {return imaginary_;}
  std::uint64_t source_fingerprint() const noexcept {return source_;}
  std::uint64_t plan_fingerprint() const noexcept {return plan_;}
  std::uint64_t generation() const noexcept {return generation_;}
 private:
  VerifiedFactorNorm(double s,double i,std::uint64_t f,std::uint64_t p,std::uint64_t g) noexcept
      :squared_(s),imaginary_(i),source_(f),plan_(p),generation_(g){}
  double squared_,imaginary_;
  std::uint64_t source_,plan_,generation_;
  bool valid_=true;
  friend class sam::platform::MpiFactorRunAccess;
  friend VerifiedFactorNorm ComputeFactorNorm(const FactorGenerationSnapshot&,const FactorNormPlan&,CollectiveTransport&);
};
// Gates may lie inside a leaf or a disjoint adjacent pair. Each leaf active
// register stays on its original owner; pair operators and work are bounded.
// Connected components spanning three leaves reject before numerical payload.
FactorNormPlan PlanFactorNorm(const FactorGenerationSnapshot&,const FactorNormOptions&,CollectiveTransport&);
// The caller retains a live freeze. Only local leaf panels and squared-bond
// environments are allocated; only environments cross ranks. No tape is omitted.
VerifiedFactorNorm ComputeFactorNorm(const FactorGenerationSnapshot&,const FactorNormPlan&,CollectiveTransport&);
}
#endif
