#ifndef SAM_LINGSHENG_RUN_DISPATCH_H_
#define SAM_LINGSHENG_RUN_DISPATCH_H_
#include "app/sam_product_mpi_main.h"
#include "app/sam_run_cli.h"
#include "platforms/lingsheng/swap_run.h"
namespace sam::lingsheng {
using CircuitRunBody=int (*)(const app::SamProductMpiContext&,const app::SamRunArguments&);
/// argv starts with run; shared parsing and plan selection happen after MPI init.
int RunUnifiedMain(int,char**,CircuitRunBody,const SwapRunGuard* = nullptr,bool allow_job=false);
}
#endif
