#include "platform/zn_projected_core_settings.h"
#include "local/zn_partial_effort.h"
#include <cassert>
#include <iostream>
int main(){
  using namespace sam::platform::experimental;
  const auto automatic=AgreedZnProjectedCoreSettings(2,2,false,{0,0,0},{0,0,0},16,16);
  for(std::size_t parent:{1,3,14,64,1120})for(std::size_t w:{33,256,513,3000,8192}){
    const auto grid=sam::resource::SquareGrid(parent),child=automatic.CoreGrid(w,grid);
    const auto resolved=automatic.Resolved(w,grid);
    assert(child==resolved.CoreGrid(w,grid));
    assert(automatic.CoreRanks(w,parent)==resolved.CoreRanks(w,parent));
    assert(!resolved.automatic);
    for(std::size_t growth:{1,20,300,1500}){
      const auto start=sam::resource::AutomaticCoreIntervalStart(w,growth,growth,parent,16);
      for(std::size_t k=start;k<=growth;++k)
        assert(automatic.CoreGrid(w+k,grid)==automatic.CoreGrid(w+growth,grid));
      if(start>1)assert(automatic.CoreGrid(w+start-1,grid)!=automatic.CoreGrid(w+growth,grid));
    }
  }
  const auto explicit_core=AgreedZnProjectedCoreSettings(2,2,false,{4,2,2},{4,2,2},16,16);
  assert(explicit_core.CoreRanks(512,64)==4);
  for(bool early:{false,true})for(bool compact:{false,true})for(bool retry:{false,true}){
    auto policy=sam::local::ZnDefaultPartialEffort(1024);
    policy.early_exit=early;policy.compact_width=compact;policy.retry_prefix=retry;
    for(std::size_t m:{0,16,512,1024,9362,299638})for(std::size_t n:{0,17,700,9371,299664}){
      auto d=sam::local::ZnPlanInitialSvdWork(m,n,1024,7,1e-10,policy);
      auto old=sam::local::ZnPlanPrefixEffort(1024,std::min(m,n),7,compact,1e-10);
      assert(d.prefix.cap==old.cap&&d.prefix.extra==old.extra&&d.powers==(early?2:8));
      const bool old_partial=sam::local::ZnPrefixEffortAdmitted(std::min(m,n),old.baseline,old.cap,old.extra,1e-10)&&
          !(policy.thin_direct&&!retry&&m&&n&&sam::local::ZnPreferThinComplete(m,n,1024,7,1e-10));
      assert(d.partial==old_partial);
    }
  }
  std::cout<<"PASS core admission/execution agreement, retry-provider intervals, initial numeric-policy equivalence\n";
}
