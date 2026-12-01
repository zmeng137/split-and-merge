#ifndef SAM_LINGSHENG_ZN_SWAP_RUN_H_
#define SAM_LINGSHENG_ZN_SWAP_RUN_H_
namespace sam::lingsheng {
// argv[0] is the command name, followed by exactly --config FILE. MPI/thread
// lifecycle is owned by the existing SamProductMpiMain entry point.
int RunZnSwapMain(int argc,char** argv);
}
#endif
