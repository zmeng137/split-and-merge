#ifndef SAM_MPO_MEASUREMENT_NATIVE_LIVE_SERVICE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LIVE_SERVICE_H_
#include "native_live_teams.h"
#include "native_mpo.h"
#include "native_worker_io.h"

namespace sam::mpo_measurement::live {
worker_io::J WaitPinnedConfiguration(const platform::ScalapackNativeGemm&,const std::filesystem::path&,
    const std::string& stem,std::size_t cap,double deadline);
struct LocalExit {
  std::filesystem::path folder;
  worker_io::J identity;
  std::size_t sequence=0,rank=0;
  void Publish()const;
};
// config pin is delivered by the allocation owner after it received the actual source.
LocalExit Serve(Teams&,const MpsSiteMap&,const worker_io::J& source,const worker_io::J& team,
    const worker_io::J& observed,const worker_io::J& actual_budget,const std::string& layout_pin,
    const std::filesystem::path& inbox,const std::string& preparation_plan,double deadline);
}
#endif
