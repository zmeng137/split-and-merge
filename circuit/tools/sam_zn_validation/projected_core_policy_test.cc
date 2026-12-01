#include "platform/zn_projected_core_policy.h"
#include "platform/zn_checked_reconstruction.h"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
void Set(const char* value) {
#ifdef _WIN32
  if (_putenv_s("SAM_ZN_PROJECTED_CORE", value ? value : "") != 0) std::abort();
#else
  if (value ? setenv("SAM_ZN_PROJECTED_CORE", value, 1) : unsetenv("SAM_ZN_PROJECTED_CORE")) std::abort();
#endif
}
void Check(bool ok) { if (!ok) throw std::runtime_error("projected core policy assertion failed"); }
void SetSubgroup(const char* ranks,const char* rows,const char* columns) {
  const char* names[]{"SAM_ZN_PROJECTED_CORE_RANKS","SAM_ZN_PROJECTED_CORE_ROWS","SAM_ZN_PROJECTED_CORE_COLUMNS"};
  const char* values[]{ranks,rows,columns};
  for(int i=0;i<3;++i){
#ifdef _WIN32
    Check(_putenv_s(names[i],values[i]?values[i]:"")==0);
#else
    Check((values[i]?setenv(names[i],values[i],1):unsetenv(names[i]))==0);
#endif
  }
}
}  // namespace
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  try {
    int rank=0, ranks=0;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    Check(ranks>=2);
    using sam::platform::experimental::ReadZnProjectedCoreSettings;
    using sam::platform::experimental::ReadZnCheckedPolicy;
    for (const char* mode : {static_cast<const char*>(nullptr),"owner","group"}) {
      Set(mode);
      const auto policy=ReadZnProjectedCoreSettings(MPI_COMM_WORLD);
      Check(policy.Group(ranks,ranks)==(mode && std::string(mode)=="group"));
      Check(!policy.Group(ranks-1,ranks) && !policy.Group(8,1));
      Check(ReadZnCheckedPolicy(MPI_COMM_WORLD).projected_core.group==policy.group);
    }
    for (const char* other : {"group","invalid",""}) {
      // Empty values are indistinguishable from unset in the Windows CRT.
#ifdef _WIN32
      if (!*other) continue;
#endif
      Set(rank==0 ? "owner" : other);
      bool rejected=false;
      try { (void)ReadZnProjectedCoreSettings(MPI_COMM_WORLD); }
      catch (const std::invalid_argument&) { rejected=true; }
      Check(rejected);
      rejected=false;
      try { (void)ReadZnCheckedPolicy(MPI_COMM_WORLD); }
      catch (const std::invalid_argument&) { rejected=true; }
      Check(rejected);
    }
    Set("group");SetSubgroup("2","1","2");
    const auto subset=ReadZnProjectedCoreSettings(MPI_COMM_WORLD);
    Check(subset.CoreRanks(2,ranks)==2&&subset.CoreGrid(2,{1,std::size_t(ranks)})==std::array<std::size_t,2>{1,2});
    Check(ReadZnCheckedPolicy(MPI_COMM_WORLD).projected_core.ranks==2);
    for(const auto extent : {std::array<std::size_t,2>{1,std::size_t(ranks)},{8,1}}){
      bool rejected=false;
      try{(void)subset.CoreRanks(extent[0],extent[1]);}catch(const std::invalid_argument&){rejected=true;}
      Check(rejected);
    }
    for(const auto values : {std::array<const char*,3>{"2","1",nullptr},
        {"2","2","2"},{"0","1","1"},{"-1","1","1"},{"2147483648","1","1"}}){
      SetSubgroup(values[0],values[1],values[2]);bool rejected=false;
      try{(void)ReadZnProjectedCoreSettings(MPI_COMM_WORLD);}catch(const std::invalid_argument&){rejected=true;}
      Check(rejected);
    }
    SetSubgroup(rank?"2":"3",rank?"1":"3",rank?"2":"1");
    bool rejected=false;
    try{(void)ReadZnCheckedPolicy(MPI_COMM_WORLD);}catch(const std::invalid_argument&){rejected=true;}
    Check(rejected);
    SetSubgroup("2","1","2");Set("owner");rejected=false;
    try{(void)ReadZnProjectedCoreSettings(MPI_COMM_WORLD);}catch(const std::invalid_argument&){rejected=true;}
    Check(rejected);
    SetSubgroup(nullptr,nullptr,nullptr);Set(nullptr);
    if (!rank) std::puts("SAM_PROJECTED_CORE_POLICY PASS");
    return MPI_Finalize();
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what()); MPI_Abort(MPI_COMM_WORLD,2); return 2;
  }
}
