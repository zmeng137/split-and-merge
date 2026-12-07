#include "app/sam_product_stage.h"
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
namespace sam::app {
namespace { void Need(bool ok,const char* message) { if(!ok)throw std::runtime_error(message); } }
void AgreeProductStage(MPI_Comm world,void (*work)(void*),void* value) {
  int rank=0;Need(MPI_Comm_rank(world,&rank)==MPI_SUCCESS,"product MPI rank failed");
  std::exception_ptr error;char message[2048]{};
  try { work(value); } catch(const std::exception& e) {
    error=std::current_exception();std::snprintf(message,sizeof(message),"%s",e.what());
  } catch(...) { error=std::current_exception();std::snprintf(message,sizeof(message),"unknown product stage exception"); }
  int failed=error?rank:std::numeric_limits<int>::max(),first=failed;
  Need(MPI_Allreduce(&failed,&first,1,MPI_INT,MPI_MIN,world)==MPI_SUCCESS,"product stage agreement failed");
  if(first==std::numeric_limits<int>::max()) return;
  Need(MPI_Bcast(message,sizeof(message),MPI_CHAR,first,world)==MPI_SUCCESS,"product failure message broadcast failed");
  if(error) std::rethrow_exception(error);
  throw std::runtime_error("product rank "+std::to_string(first)+": "+message);
}
}
