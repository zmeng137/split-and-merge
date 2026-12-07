#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_TEAMS_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_TEAMS_H_
#include "native_live_topology.h"
#include "native_column_lanes.h"
#include "symmetry/distributed/scalapack_zn_swap_runtime.h"
namespace sam::mpo_measurement::live {
class Teams {
  using S=std::size_t;
  const std::vector<Layout>& layouts_;
  std::optional<local::MemoryReservation> descriptors_;
  MPI_Comm owned_=MPI_COMM_NULL;
  std::optional<platform::ScalapackNativeGemm> child_;
  std::optional<platform::NativeZnSwapState> copy_;
  const platform::NativeZnSwapState& original_;
 public:
  const platform::ScalapackNativeGemm& world;
  S count=0,id=0;
  std::array<S,2> grid{};
  MPI_Comm comm=MPI_COMM_NULL;
  platform::NativeTensorStatistics distribution{};
  Teams(const platform::ScalapackNativeGemm&,const platform::NativeZnSwapState&,
        const std::vector<Layout>&,S frame,S workspace);
  ~Teams();
  Teams(const Teams&)=delete;
  Teams& operator=(const Teams&)=delete;
  S owner(S group,S row,S column,S tile)const{return layouts_[group].Owner(row,column,tile);}
  const auto& local()const{return child_?*child_:world;}
  const auto& state()const{return copy_?*copy_:original_;}
  bool borrowed()const{return !child_;}
  const Layout& layout(S group)const{return layouts_.at(group);}
};
}
#endif
