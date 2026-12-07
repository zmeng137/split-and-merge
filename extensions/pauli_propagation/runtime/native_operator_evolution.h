#pragma once
#include "native_operator_algebra.h"
#include "parallel/scalapack_native_tensor.h"
#include "parallel/scalapack_native_factorization.h"
#include <functional>
#include <memory>
#include <string>

namespace sam::mpo_measurement::inverse {
namespace p = sam::platform;
struct Gate {std::vector<S> sites; std::vector<C> forward;};
struct ReverseLayer {S step; std::string physical_prefix_sha256; std::vector<Gate> gates;};
struct OperatorWindow {
  std::string program_sha256,window_sha256,query_id;
  S source_step,target_step;
  std::vector<S> physical_order;
  std::vector<unsigned> logical_pauli;
  std::vector<ReverseLayer> reverse_layers;
};
struct PreparationAdmission;
struct EvolutionOptions {
  S tile,frame_elements,factor_workspace_bytes,route_workspace_bytes,metadata_limit_bytes_per_rank;
  const PreparationAdmission* preparation=nullptr;
};
struct Cut {
  S step,gate,cut,m,n,kept;
  bool routing_swap;
  double smallest_kept,first_discarded,discarded_l2;
  double seconds;
  S ledger_peak;
  p::NativeSvdStatistics backend;
};
struct Progress {
  S step,gate,cut,m,n;
  const char* stage;
  bool completed;
  double seconds;
  S ranks,ledger_peak;
  p::NativeTensorStatistics route;
};
// Observer callbacks are synchronous and local. A collective visitor must agree
// local failures before entering its own collectives. All borrows end on return.
using Observer=std::function<void(const Progress&)>;
struct OperatorChain {
  std::shared_ptr<const sam::local::MemoryReservation> metadata_lease;
  std::vector<p::NativeDistributedTensor> spins;
  // Weak witnesses only for allocations returned by the native factor provider.
  std::vector<std::weak_ptr<const void>> factor_backings;
  std::vector<S> order;
  S center=0;
  std::unique_ptr<Cut[]> cuts;
  S cut_count=0,cut_capacity=0;
  S metadata_admission_bytes=0;
  OperatorChain()=default;
  OperatorChain(OperatorChain&&)=default;
  OperatorChain& operator=(OperatorChain&&)=delete;
};
using LayerVisitor=std::function<void(S,const std::string&,const OperatorChain&)>;
using SpinVisitor=std::function<void(S,S,const p::NativeDistributedTensor&,double)>;
OperatorChain EvolveOperator(const p::ScalapackNativeGemm&,const OperatorWindow&,
                             const EvolutionOptions&,const Observer& = {},const LayerVisitor& = {});
void VisitOperatorSpins(const p::ScalapackNativeGemm&,const OperatorChain&,const SpinVisitor&);
namespace detail {
// Internal consuming primitives. The caller already admitted private chain
// storage, agreed the request and validated its current-team descriptors.
// A failure invalidates the chain. Shared/public inputs are forbidden.
void MovePrivateCenter(const p::ScalapackNativeGemm&,OperatorChain&,S target,
                       const EvolutionOptions&,const Observer&,S step,S gate);
void SplitPrivatePair(const p::ScalapackNativeGemm&,OperatorChain&,S at,
                      p::NativeDistributedTensor&,const EvolutionOptions&,const Observer&,
                      S step,S gate,bool swap);
}
}
