#pragma once
#include <mpi.h>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "symmetry/distributed/zn_projected_core_settings.h"

namespace sam::platform::experimental {
inline int LocalZnProjectedCoreMode(){
  const auto* env=std::getenv("SAM_ZN_PROJECTED_CORE");
  if(!env||std::strcmp(env,"owner")==0)return 0;
  return std::strcmp(env,"group")==0?1:std::strcmp(env,"auto")==0?2:-1;
}
inline int LocalZnProjectedCoreInteger(const char* name){
  const char* text=std::getenv(name);
  if(!text)return 0;
  if(!*text)return -1;
  int value=0;
  for(;*text;++text){
    if(*text<'0'||*text>'9'||value>(INT_MAX-(*text-'0'))/10)return -1;
    value=value*10+(*text-'0');
  }
  return value?value:-1;
}
inline std::array<int,3> LocalZnProjectedCoreRequest(){
  return {LocalZnProjectedCoreInteger("SAM_ZN_PROJECTED_CORE_RANKS"),
      LocalZnProjectedCoreInteger("SAM_ZN_PROJECTED_CORE_ROWS"),
      LocalZnProjectedCoreInteger("SAM_ZN_PROJECTED_CORE_COLUMNS")};
}
inline int LocalZnProjectedCoreThreads(){
  return LocalZnProjectedCoreMode()==2?LocalZnProjectedCoreInteger("SAM_ZN_RESOURCE_THREADS"):16;
}
// Stand-alone projected kernel entry. Production combines these fields with
// existing split and randomized-range agreements.
inline ZnProjectedCoreSettings ReadZnProjectedCoreSettings(MPI_Comm comm){
  const int mode=LocalZnProjectedCoreMode();const auto request=LocalZnProjectedCoreRequest();
  const int threads=LocalZnProjectedCoreThreads();
  const int values[]{mode,-mode,std::getenv("SAM_ZN_PARTIAL_TRACE") ? -1 : 0,
      request[0],-request[0],request[1],-request[1],request[2],-request[2],threads,-threads};
  int minima[11]{};
  if(MPI_Allreduce(values,minima,11,MPI_INT,MPI_MIN,comm)!=MPI_SUCCESS)
    throw std::runtime_error("projected core mode agreement failed");
  return AgreedZnProjectedCoreSettings(minima[0],-minima[1],minima[2]<0,
      {minima[3],minima[5],minima[7]},{-minima[4],-minima[6],-minima[8]},minima[9],-minima[10]);
}
} // namespace sam::platform::experimental
