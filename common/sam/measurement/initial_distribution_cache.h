#ifndef SAM_MEASUREMENT_INITIAL_DISTRIBUTION_CACHE_H_
#define SAM_MEASUREMENT_INITIAL_DISTRIBUTION_CACHE_H_
#include "contracts/sam_types.h"
#include "local/memory_budget.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
namespace sam::measurement {
// Owner-only immutable initial conditional weights. An uncommitted reservation
// may be prepared before batch planning, but incomplete builds are never hits.
class InitialDistributionCache {
 public:
  bool Ready(std::uint64_t generation,double norm,std::size_t dimension)const{
    return complete_&&Matches(generation,norm,dimension);
  }
  void Trim(const std::shared_ptr<local::MemoryLedger>& ledger,
      std::size_t minimum_remaining){
    if(memory_&&(!memory_->BelongsTo(ledger)||Available(ledger)<minimum_remaining))Clear();
  }
  bool Prepare(const std::shared_ptr<local::MemoryLedger>& ledger,
      std::uint64_t generation,double norm,std::size_t dimension,
      std::size_t minimum_remaining=0,
      std::size_t capacity=std::numeric_limits<std::size_t>::max()){
    Trim(ledger,minimum_remaining);
    if(memory_&&Matches(generation,norm,dimension))return true;
    Clear();
    // Optional caching must decline impossible sizes, not fail an otherwise
    // streamable calculation through checked multiplication or allocation.
    const auto available=std::min(Available(ledger),capacity);
    if(!dimension||dimension>available/8/sizeof(sam::Complex))return false;
    const auto bytes=dimension*sizeof(sam::Complex);
    if(minimum_remaining>available||bytes>available-minimum_remaining)return false;
    memory_.emplace(ledger->ReserveWorkspace(bytes));memory_->MakePersistent();
    values_.resize(dimension);generation_=generation;norm_=norm;return true;
  }
  void Clear(){complete_=false;std::vector<sam::Complex>().swap(values_);memory_.reset();}
  std::vector<sam::Complex>& values(){return values_;}
  const std::vector<sam::Complex>& values()const{return values_;}
  void Commit(){complete_=true;}
 private:
  bool Matches(std::uint64_t generation,double norm,std::size_t dimension)const{
    return memory_&&generation_==generation&&norm_==norm&&values_.size()==dimension;
  }
  static std::size_t Available(const std::shared_ptr<local::MemoryLedger>& ledger){
    const auto h=ledger->available_headroom();
    auto available=std::min(h.available_workspace_bytes,h.available_resident_bytes);
    if(h.available_total_bytes)available=std::min(available,*h.available_total_bytes);
    return available;
  }
  std::optional<local::MemoryReservation> memory_;
  std::vector<sam::Complex> values_;
  std::uint64_t generation_=0;double norm_=0;bool complete_=false;
};
}
#endif
