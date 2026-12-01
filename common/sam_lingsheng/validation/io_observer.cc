#include <mpi.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include "json.hpp"
#include "benchmark/native_startup_trace.h"

// Link wrappers observe direct calls in the SAM executable, not vendor internals.
namespace {
using Json=nlohmann::ordered_json;
constexpr std::array<std::uint64_t,5> kUpper{4096,65536,1U<<20,16U<<20,UINT64_MAX};
struct Bin { std::atomic<std::uint64_t> calls{0},requested{0},completed{0},failed{0},unavailable{0},nanoseconds{0}; };
std::array<std::array<Bin,5>,4> bins;
std::atomic<bool> active{false},overflow{false};
int rank=-1;
void Add(std::atomic<std::uint64_t>& target,std::uint64_t value) noexcept {
  if(target.fetch_add(value,std::memory_order_relaxed)>UINT64_MAX-value)overflow=true;
}
void Record(std::size_t op,std::size_t requested,std::size_t completed,bool failed,
            std::chrono::steady_clock::time_point begin,bool completion_available=true) noexcept {
  std::size_t index=0;while(requested>kUpper[index])++index;
  auto& bin=bins[op][index];Add(bin.calls,1);Add(bin.requested,requested);
  Add(bin.completed,completed);Add(bin.failed,failed?1:0);
  Add(bin.unavailable,completion_available?0:1);
  Add(bin.nanoseconds,static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now()-begin).count()));
}
bool Publish() noexcept {
  try {
    const char* target=std::getenv("SAM_VALIDATION_TELEMETRY_DIR");
    if(!target || !*target || !std::filesystem::path(target).is_absolute())return false;
    Json document{{"schema","sam.lingsheng-io-memory-observation.v1"},{"world_rank",rank},
      {"scope","direct SAM POSIX/MPI checkpoint calls between MPI initialization and finalization"},
      {"vendor_internal_io","unavailable"},{"overflow",overflow.load()},
      {"rss_scope","per-process lifetime VmHWM from getrusage; not a simultaneous node peak"},
      {"process_peak_rss_bytes",nullptr},{"operations",Json::array()}};
    struct rusage usage{};
    if(getrusage(RUSAGE_SELF,&usage)==0 && usage.ru_maxrss>0)
      document["process_peak_rss_bytes"]=static_cast<std::uint64_t>(usage.ru_maxrss)*1024;
    const std::array<const char*,4> names{"pread","pwrite","MPI_File_read_at","MPI_File_write_at"};
    for(std::size_t op=0;op<bins.size();++op) {
      Json rows=Json::array();
      for(std::size_t i=0;i<kUpper.size();++i) {
        const auto& b=bins[op][i];
        rows.push_back({{"request_upper_bytes",i+1==kUpper.size()?Json(nullptr):Json(kUpper[i])},
          {"calls",b.calls.load()},{"requested_bytes",b.requested.load()},
          {"completed_bytes",b.unavailable.load()?Json(nullptr):Json(b.completed.load())},
          {"known_completed_bytes",b.completed.load()},{"completion_unavailable_calls",b.unavailable.load()},
          {"failed_calls",b.failed.load()},
          {"wall_nanoseconds",b.nanoseconds.load()}});
      }
      document["operations"].push_back({{"operation",names[op]},{"bins",rows}});
    }
    const auto bytes=document.dump()+"\n";
    const auto path=std::filesystem::path(target)/("rank-"+std::to_string(rank)+".json");
    const int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
    if(fd<0)return false;
    std::size_t offset=0;bool ok=true;
    while(offset<bytes.size()) {
      const auto count=write(fd,bytes.data()+offset,bytes.size()-offset);
      if(count<0 && errno==EINTR)continue;
      if(count<=0){ok=false;break;}offset+=static_cast<std::size_t>(count);
    }
    if(fsync(fd)!=0)ok=false;
    if(close(fd)!=0)ok=false;
    return ok && !overflow;
  } catch(...) { return false; }
}
}
extern "C" {
int __real_MPI_Init_thread(int*,char***,int,int*);
int __real_MPI_Finalize();
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __real_pwrite(int,const void*,size_t,off_t);
int __real_MPI_File_read_at(MPI_File,MPI_Offset,void*,int,MPI_Datatype,MPI_Status*);
int __real_MPI_File_write_at(MPI_File,MPI_Offset,const void*,int,MPI_Datatype,MPI_Status*);
int __wrap_MPI_Init_thread(int* argc,char*** argv,int required,int* provided) {
  using sam::benchmark::RecordNativeStartup;
  using Stage=sam::benchmark::NativeStartupStage;
  RecordNativeStartup(Stage::kMpiRealInitBegin);
  const int code=__real_MPI_Init_thread(argc,argv,required,provided);
  RecordNativeStartup(Stage::kMpiRealInitEnd);
  if(code==MPI_SUCCESS) {
    PMPI_Comm_rank(MPI_COMM_WORLD,&rank);
    const char* target=std::getenv("SAM_VALIDATION_TELEMETRY_DIR");
    const int enabled=target&&*target?1:0;
    int minimum=0,maximum=0;
    const auto agree=[&](int* value,MPI_Op op,Stage begin,Stage end) {
      RecordNativeStartup(begin);
      const int result=PMPI_Allreduce(&enabled,value,1,MPI_INT,op,MPI_COMM_WORLD);
      RecordNativeStartup(end);
      return result;
    };
    if(agree(&minimum,MPI_MIN,Stage::kTelemetryMinBegin,Stage::kTelemetryMinEnd)!=MPI_SUCCESS||
       agree(&maximum,MPI_MAX,Stage::kTelemetryMaxBegin,Stage::kTelemetryMaxEnd)!=MPI_SUCCESS||minimum!=maximum) {
      PMPI_Abort(MPI_COMM_WORLD,94);
      RecordNativeStartup(Stage::kMpiWrapperReturn);return MPI_ERR_OTHER;
    }
    active=enabled!=0;
  }
  RecordNativeStartup(Stage::kMpiWrapperReturn);
  return code;
}
int __wrap_MPI_Finalize() {
  if(active.exchange(false)) {
    int ok=Publish()?1:0,all=0;
    if(PMPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||!all) {
      PMPI_Abort(MPI_COMM_WORLD,93);return MPI_ERR_OTHER;
    }
  }
  return __real_MPI_Finalize();
}
ssize_t __wrap_pread(int fd,void* data,size_t count,off_t offset) {
  if(!active)return __real_pread(fd,data,count,offset);
  const auto begin=std::chrono::steady_clock::now();
  const auto result=__real_pread(fd,data,count,offset);const int saved=errno;
  Record(0,count,result<0?0:static_cast<std::size_t>(result),result<0,begin);errno=saved;return result;
}
ssize_t __wrap_pwrite(int fd,const void* data,size_t count,off_t offset) {
  if(!active)return __real_pwrite(fd,data,count,offset);
  const auto begin=std::chrono::steady_clock::now();
  const auto result=__real_pwrite(fd,data,count,offset);const int saved=errno;
  Record(1,count,result<0?0:static_cast<std::size_t>(result),result<0,begin);errno=saved;return result;
}
int __wrap_MPI_File_read_at(MPI_File file,MPI_Offset offset,void* data,int count,MPI_Datatype type,MPI_Status* status) {
  if(!active)return __real_MPI_File_read_at(file,offset,data,count,type,status);
  MPI_Status actual{};const auto begin=std::chrono::steady_clock::now();
  const int code=__real_MPI_File_read_at(file,offset,data,count,type,&actual);
  const int saved=errno;
  int size=0,done=0;PMPI_Type_size(type,&size);
  const bool available=code==MPI_SUCCESS&&PMPI_Get_count(&actual,MPI_BYTE,&done)==MPI_SUCCESS&&done>=0;
  Record(2,static_cast<std::size_t>(count>0?count:0)*static_cast<std::size_t>(size>0?size:0),
      available?static_cast<std::size_t>(done):0,code!=MPI_SUCCESS,begin,available);
  if(status!=MPI_STATUS_IGNORE)*status=actual;
  errno=saved;return code;
}
int __wrap_MPI_File_write_at(MPI_File file,MPI_Offset offset,const void* data,int count,MPI_Datatype type,MPI_Status* status) {
  if(!active)return __real_MPI_File_write_at(file,offset,data,count,type,status);
  MPI_Status actual{};const auto begin=std::chrono::steady_clock::now();
  const int code=__real_MPI_File_write_at(file,offset,data,count,type,&actual);
  const int saved=errno;
  int size=0,done=0;PMPI_Type_size(type,&size);
  const bool available=code==MPI_SUCCESS&&PMPI_Get_count(&actual,MPI_BYTE,&done)==MPI_SUCCESS&&done>=0;
  Record(3,static_cast<std::size_t>(count>0?count:0)*static_cast<std::size_t>(size>0?size:0),
      available?static_cast<std::size_t>(done):0,code!=MPI_SUCCESS,begin,available);
  if(status!=MPI_STATUS_IGNORE)*status=actual;
  errno=saved;return code;
}
}
