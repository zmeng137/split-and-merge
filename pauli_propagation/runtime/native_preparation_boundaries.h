#pragma once
#include <string_view>

namespace sam::mpo_measurement::inverse {
// The caller supplies monotonic seconds at existing operation boundaries.
class PreparationProgressClock {
 public:
  template<class Sink> void Record(double now,bool force,Sink sink){
    if(!force&&now<next_)return;
    sink();
    next_=now+30.;
  }
 private:
  double next_=0;
};
inline bool PreparationCommandInTime(std::string_view operation,double unix_now,double deadline){
  return operation=="STOP" || (operation=="WORK" && unix_now<deadline);
}
}
