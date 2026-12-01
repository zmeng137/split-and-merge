#ifndef SAM_PLATFORM_SECTOR_GROUP_RUNTIME_POLICY_H_
#define SAM_PLATFORM_SECTOR_GROUP_RUNTIME_POLICY_H_

#include "sector_group_plan.h"
#include <mpi.h>

namespace sam::platform { class ScalapackNativeGemm; }

namespace sam::platform::detail {

// Configuration and the final execution plan are agreed on the parent
// communicator before any rank can branch into a subgroup.
SectorGroupRequest ReadNativeZnSectorGroupRequest(MPI_Comm comm,
    SectorGridSize order, SectorGridSize ranks);
struct NativeZnSectorExecutionContext;
// Complete single-group/unsupported-layout routes keep their old solver, but
// an explicitly requested completion policy must still validate node limits.
void ValidateNativeZnCompletionNoop(const ScalapackNativeGemm&,
    NativeZnSectorExecutionContext*);

}  // namespace sam::platform::detail
#endif
