#include "local/zn_partial_effort.h"
#include "local/zn_prefix_truncation.h"
#include <iostream>
#include <stdexcept>
using S=std::size_t;
void Check(bool ok){if(!ok)throw std::runtime_error("Zn effort policy regression");}
int main(){
  using namespace sam::local;
  Check(!ZnDefaultPartialEffort(256).early_exit&&!ZnDefaultPartialEffort(1024).early_exit);
  Check(ZnDefaultPartialEffort(4096).early_exit&&!ZnDefaultPartialEffort(4096).compact_width);
  Check(ZnInitialPrefixCap(4096,75000,7,true)==732);
  Check(ZnInitialOversampling(732,1024)==366);
  Check(ZnInitialPrefixCap(4096,75000,7,false)==1024);
  Check(ZnInitialPrefixCap(4096,0,7,true)==0);
  Check(ZnInitialPrefixCap(4096,75000,1,true)==1024);
  // More early checks must not cause a premature complete-SVD fallback.
  S cap=732,extra=366,powers=2;
  Check(!ZnRefinePartialEffort(4096,1024,585,false,0,cap,extra,powers)&&powers==4);
  Check(!ZnRefinePartialEffort(4096,1024,585,false,0,cap,extra,powers)&&powers==8);
  Check(!ZnRefinePartialEffort(4096,1024,585,false,0,cap,extra,powers)&&cap==1024&&extra==1024);
  Check(!ZnRefinePartialEffort(4096,1024,585,false,1,cap,extra,powers)&&powers==12);
  Check(!ZnRefinePartialEffort(4096,1024,585,false,2,cap,extra,powers)&&powers==16);
  Check(ZnRefinePartialEffort(4096,1024,585,false,3,cap,extra,powers));
  // A concentrated sector must expand; never impose chi / charge_count as a cap.
  cap=732;extra=366;powers=2;
  Check(!ZnRefinePartialEffort(4096,1024,732,true,0,cap,extra,powers)&&cap==1024);
  powers=8;
  Check(!ZnRefinePartialEffort(4096,1024,1024,true,1,cap,extra,powers)&&cap==2048);
  std::vector<std::vector<double>> prefix{{10,9},{1,0.5}};
  ZnTruncationConfig cfg;cfg.dmax=3;
  auto insufficient=SelectZnPrefixTruncation(prefix,{4,4},{250,2},{8,0.1},cfg);
  Check(!insufficient.sufficient[0]);
  auto enough=SelectZnPrefixTruncation({{10,9,8,0.1},{1,0.5}},{4,4},{245.01L,2},{0,0.1},cfg);
  Check(enough.all_sufficient&&enough.decision.retained_by_charge[0]==3&&enough.decision.retained_by_charge[1]==0);
  cap=732;extra=366;powers=2;
  Check(ZnPrepareBoundaryRefinement(1024,cap,extra,powers)&&powers==4);
  Check(ZnPrepareBoundaryRefinement(1024,cap,extra,powers)&&powers==8);
  Check(ZnPrepareBoundaryRefinement(1024,cap,extra,powers)&&cap==1024);
  Check(!ZnPrepareBoundaryRefinement(1024,cap,extra,powers));
  cap=2048;extra=2048;powers=8;
  Check(ZnRefineCutoffEffort(8192,149000,cap,extra,powers)&&powers==12);
  Check(ZnRefineCutoffEffort(8192,149000,cap,extra,powers)&&cap==4096&&extra==4096);
  Check(!ZnRefineCutoffEffort(8192,149000,cap,extra,powers));
  cap=2500;extra=2500;powers=12;
  Check(!ZnRefineCutoffEffort(10000,182000,cap,extra,powers));
  std::cout<<"PASS Zn effort early checks, uneven spectra, zero sectors and fallback budget\n";
}
