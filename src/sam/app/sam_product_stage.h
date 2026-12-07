#ifndef SAM_APP_SAM_PRODUCT_STAGE_H_
#define SAM_APP_SAM_PRODUCT_STAGE_H_
#include <mpi.h>
#include <type_traits>
#include <memory>
namespace sam::app {
// Agree a local preparation or I/O exception before the next collective. The
// first failing rank's bounded actual error is propagated to all ranks.
void AgreeProductStage(MPI_Comm,void (*)(void*),void*);
// Borrow the callable. Converting a capturing lambda into std::function here
// could allocate before the agreement and strand peers after a local failure.
template<class Work> void AgreeProductStage(MPI_Comm world,Work&& work) {
  using Callable=std::remove_reference_t<Work>;
  AgreeProductStage(world,[](void* value) {(*static_cast<Callable*>(value))();},
      const_cast<void*>(static_cast<const void*>(std::addressof(work))));
}
}
#endif
