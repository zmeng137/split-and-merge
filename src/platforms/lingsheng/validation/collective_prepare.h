#ifndef SAM_LINGSHENG_VALIDATION_COLLECTIVE_PREPARE_H_
#define SAM_LINGSHENG_VALIDATION_COLLECTIVE_PREPARE_H_
#include <mpi.h>
#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>
#include <string_view>
namespace sam::lingsheng::validation {
/// Run local preparation, then agree success before entering any next collective.
template<class F> void CollectivePrepare(MPI_Comm comm,const char* phase,F body) {
  std::exception_ptr failure;
  try {
    (void)phase;
    body();
  } catch(...) { failure=std::current_exception(); }
  int local=failure?1:0,any=0;
  if(MPI_Allreduce(&local,&any,1,MPI_INT,MPI_MAX,comm)!=MPI_SUCCESS)
    throw std::runtime_error("qualification preparation agreement failed");
  if(any) {
    if(failure)std::rethrow_exception(failure);
    throw std::runtime_error("another rank rejected qualification preparation");
  }
}
}
#endif
