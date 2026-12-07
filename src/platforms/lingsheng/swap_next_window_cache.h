#ifndef SAM_LINGSHENG_SWAP_NEXT_WINDOW_CACHE_H_
#define SAM_LINGSHENG_SWAP_NEXT_WINDOW_CACHE_H_
#include "platforms/lingsheng/swap_job_plan.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include <map>
namespace sam::lingsheng::swap_layout {
struct NextWindowDestination {
  PlannedResidentOwner producer,target;
  std::array<std::size_t,2> producer_grid{};
  std::size_t producer_tile=0;
  bool initialize=false,prefer_owner_grid=false;
  std::optional<platform::NativeTensorLayout> source_layout;
};
struct NextWindow {
  bool merge=false;
  platform::NativeTensorLayout admitted;
  std::vector<std::vector<std::size_t>> gates;
  std::vector<platform::NativeTensorLayout> merge_inputs;
  std::optional<platform::NativeTensorLayout> terminal;
  std::array<std::size_t,2> source_grid{};
  std::size_t packed_frame=0,exchange_frame=0;
  std::optional<NextWindowDestination> destination;
};
// Exact, length-delimited semantic values; no digest or borrowed plan state.
inline std::vector<std::uint64_t> NextWindowKey(const NextWindow& window) {
  using U=std::uint64_t;std::vector<U> key{U(window.merge)};
  const auto vector=[&](const auto& values){key.push_back(values.size());key.insert(key.end(),values.begin(),values.end());};
  const auto layout=[&](const platform::NativeTensorLayout& value){vector(value.extents);vector(value.row_axes);vector(value.column_axes);key.push_back(value.tile);};
  const auto optional_layout=[&](const auto& value){key.push_back(bool(value));if(value)layout(*value);};
  const auto owner=[&](const PlannedResidentOwner& value){key.insert(key.end(),{value.id,value.first_node,value.nodes,value.threads,value.process_rows,value.process_cols});vector(value.ranks);};
  layout(window.admitted);key.push_back(window.gates.size());for(const auto& gate:window.gates)vector(gate);
  key.push_back(window.merge_inputs.size());for(const auto& input:window.merge_inputs)layout(input);
  optional_layout(window.terminal);vector(window.source_grid);key.insert(key.end(),{window.packed_frame,window.exchange_frame,U(bool(window.destination))});
  if(window.destination){const auto& d=*window.destination;owner(d.producer);owner(d.target);vector(d.producer_grid);key.insert(key.end(),{d.producer_tile,U(d.initialize),U(d.prefer_owner_grid)});optional_layout(d.source_layout);}
  return key;
}
class NextWindowCache {
 public:
  template<class Search> platform::NativeTensorLayout Resolve(std::vector<std::uint64_t> key,Search search) {
    const auto found=entries_.find(key);if(found!=entries_.end())return found->second;
    auto result=search();
    // Runtime retained shapes are not a finite tile domain. Keep a bounded,
    // transaction-owned set of exact decisions; failures never evict success.
    if(entries_.size()==256)entries_.erase(entries_.begin());
    entries_.insert_or_assign(std::move(key),result);return result;
  }
  std::size_t Size()const{return entries_.size();}
 private:
  std::map<std::vector<std::uint64_t>,platform::NativeTensorLayout> entries_;
};
inline platform::NativeTensorLayout ResolveNextWindow(const NextWindow& window,NextWindowCache* cache=nullptr) {
  const auto search=[&]{
    platform::NativeTensorGateWindowPlacement destination;
    if(window.destination)destination=[&](const platform::NativeTensorLayout& candidate){
      const auto& d=*window.destination;const auto shape=platform::NativeTensorMatrixShape(candidate);
      const auto grid=SwapNativeStorageGrid(d.target,shape,candidate.tile,d.prefer_owner_grid);
      const bool transfer=!d.initialize&&(d.producer.ranks!=d.target.ranks||d.producer_grid!=grid||d.producer_tile!=candidate.tile||
          (d.source_layout&&!platform::native_runtime::SameLayout(*d.source_layout,candidate)));
      return platform::NativeTensorGateWindowDestination{grid,transfer?local::CheckedMultiply({shape[0],shape[1]}):0};
    };
    if(window.merge)return platform::native_runtime::PlanMpsMergeWindow(window.merge_inputs.at(0),window.merge_inputs.at(1),window.admitted,window.gates,window.terminal,window.source_grid,window.packed_frame,window.exchange_frame,destination?&destination:nullptr);
    return platform::native_runtime::PlanWindow(window.admitted,window.gates,nullptr,nullptr,window.terminal?&*window.terminal:nullptr,window.source_grid,window.packed_frame,window.exchange_frame,destination?&destination:nullptr).layout;
  };
  return cache?cache->Resolve(NextWindowKey(window),search):search();
}
}
#endif
