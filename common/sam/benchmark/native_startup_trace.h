#ifndef SAM_BENCHMARK_NATIVE_STARTUP_TRACE_H_
#define SAM_BENCHMARK_NATIVE_STARTUP_TRACE_H_

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>

namespace sam::benchmark {

enum class NativeStartupStage {
  kMainEntry, kProfileSetupBegin, kProfileSetupEnd, kMpiCallBegin, kMpiCallEnd,
  kMpiRealInitBegin, kMpiRealInitEnd, kTelemetryMinBegin, kTelemetryMinEnd,
  kTelemetryMaxBegin, kTelemetryMaxEnd, kMpiWrapperReturn,
  kLiveProbeBegin, kLiveProbeEnd
};

// Startup-thread-only supplemental diagnostics. No MPI, profiler, worker, heap
// allocation or scientific acceptance depends on this recorder. Main entry is
// after dynamic constructors, not evidence of constructor entry.
class NativeStartupTrace final {
 public:
  static constexpr unsigned kMaximumRecords = 32;
  static constexpr std::size_t kMaximumRecordBytes = 320;
  NativeStartupTrace() noexcept {
    const char* mirror=std::getenv("SAM_NATIVE_STARTUP_TRACE_STDERR");
    if(mirror!=nullptr && std::strcmp(mirror,"0")!=0 && std::strcmp(mirror,"1")!=0) {
      Error("invalid diagnostic stderr mode");return;
    }
    mirror_=mirror!=nullptr && std::strcmp(mirror,"1")==0;
    const char* root=std::getenv("SAM_NATIVE_STARTUP_TRACE_ROOT");
    if(root==nullptr)root=std::getenv("SAM_LIVE_PROBE_ROOT");
    if(root==nullptr || *root=='\0')return;
    const char* value=std::getenv("OMPI_COMM_WORLD_RANK");
    if(value==nullptr || *value=='\0' || (value[0]=='0' && value[1]!='\0')) {
      Error("invalid launcher rank");return;
    }
    rank_=0;
    for(std::size_t i=0;value[i]!='\0';++i) {
      if(i>=10 || value[i]<'0' || value[i]>'9' || rank_>(INT_MAX-(value[i]-'0'))/10) {
        rank_=-1;Error("invalid launcher rank");return;
      }
      rank_=rank_*10+(value[i]-'0');
    }
    pid_=::getpid();
    // First native evidence precedes every trace-path operation. This write is
    // bounded, but a blocked stderr sink can still block startup.
    if(mirror_) {
      char marker[128];
      const int count=std::snprintf(marker,sizeof(marker),
          "SAM startup trace native_entry_before_trace_open rank=%d pid=%ld\n",rank_,static_cast<long>(pid_));
      if(count>0 && static_cast<std::size_t>(count)<sizeof(marker)) {
        const auto ignored=::write(STDERR_FILENO,marker,static_cast<std::size_t>(count));
        (void)ignored;
      }
    }
    const auto length=::strnlen(root,4097);
    if(length<2 || length>4096 || root[0]!='/' || root[length-1]=='/') {
      Error("invalid diagnostic root");return;
    }
    std::size_t begin=1;
    for(std::size_t i=1;i<=length;++i) {
      if(i<length && (static_cast<unsigned char>(root[i])<32 || root[i]==127)) {
        Error("invalid diagnostic root");return;
      }
      if(i==length || root[i]=='/') {
        const auto n=i-begin;
        if(n==0 || (n==1 && root[begin]=='.') ||
           (n==2 && root[begin]=='.' && root[begin+1]=='.')) {
          Error("invalid diagnostic root");return;
        }
        begin=i+1;
      }
    }
    const int directory=::open(root,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if(directory<0){Error("diagnostic root unavailable");return;}
    char name[96];
    const int count=std::snprintf(name,sizeof(name),"startup-rank-%d-pid-%ld.jsonl",rank_,static_cast<long>(pid_));
    if(count>0 && static_cast<std::size_t>(count)<sizeof(name))
      fd_=::openat(directory,name,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    const int closed=::close(directory);
    if(fd_<0){Error("fresh diagnostic file unavailable");return;}
    if(closed!=0){Error("diagnostic directory close failed");Close();}
  }
  NativeStartupTrace(const NativeStartupTrace&)=delete;
  NativeStartupTrace& operator=(const NativeStartupTrace&)=delete;
  ~NativeStartupTrace() noexcept { const int saved=errno;Close();errno=saved; }

  void Record(NativeStartupStage stage) noexcept {
    if(fd_<0)return;
    const char* name=Name(stage);
    if(name==nullptr){Error("invalid diagnostic stage");Close();return;}
    struct timespec now{};
    if(::clock_gettime(CLOCK_MONOTONIC,&now)!=0 || now.tv_sec<0) {
      Error("monotonic clock unavailable");Close();return;
    }
    const auto ns=static_cast<unsigned long long>(now.tv_sec)*1000000000ULL+
                  static_cast<unsigned long long>(now.tv_nsec);
    char line[kMaximumRecordBytes];
    const int count=std::snprintf(line,sizeof(line),
        "{\"schema\":\"sam.native-startup.v1\",\"rank\":%d,\"pid\":%ld,\"sequence\":%u,"
        "\"monotonic_ns\":%llu,\"stage\":\"%s\"}\n",rank_,static_cast<long>(pid_),records_,ns,name);
    if(count<=0 || static_cast<std::size_t>(count)>=sizeof(line)) {
      Error("diagnostic record overflow");Close();return;
    }
    if(mirror_) {
      const auto ignored=::write(STDERR_FILENO,line,static_cast<std::size_t>(count));
      (void)ignored;
    }
    std::size_t offset=0;
    // Bound retries as well as record count; never spin on failing diagnostic I/O.
    for(unsigned attempt=0;offset<static_cast<std::size_t>(count) && attempt<8;++attempt) {
      const auto written=::write(fd_,line+offset,static_cast<std::size_t>(count)-offset);
      if(written<0 && errno==EINTR)continue;
      if(written<=0)break;
      offset+=static_cast<std::size_t>(written);
    }
    if(offset!=static_cast<std::size_t>(count)) {
      Error("diagnostic write failed");Close();return;
    }
    ++records_;
    if(records_==kMaximumRecords){Error("diagnostic record capacity reached");Close();}
    else if(stage==NativeStartupStage::kLiveProbeEnd)Close();
  }
 private:
  static const char* Name(NativeStartupStage stage) noexcept {
    switch(stage) {
      case NativeStartupStage::kMainEntry:return "main_entry";
      case NativeStartupStage::kProfileSetupBegin:return "profile_setup_begin";
      case NativeStartupStage::kProfileSetupEnd:return "profile_setup_end";
      case NativeStartupStage::kMpiCallBegin:return "mpi_call_begin";
      case NativeStartupStage::kMpiCallEnd:return "mpi_call_end";
      case NativeStartupStage::kMpiRealInitBegin:return "mpi_real_init_begin";
      case NativeStartupStage::kMpiRealInitEnd:return "mpi_real_init_end";
      case NativeStartupStage::kTelemetryMinBegin:return "telemetry_min_begin";
      case NativeStartupStage::kTelemetryMinEnd:return "telemetry_min_end";
      case NativeStartupStage::kTelemetryMaxBegin:return "telemetry_max_begin";
      case NativeStartupStage::kTelemetryMaxEnd:return "telemetry_max_end";
      case NativeStartupStage::kMpiWrapperReturn:return "mpi_wrapper_return";
      case NativeStartupStage::kLiveProbeBegin:return "live_probe_begin";
      case NativeStartupStage::kLiveProbeEnd:return "live_probe_end";
    }
    return nullptr;
  }
  void Error(const char* reason) noexcept {
    if(reported_)return;
    reported_=true;
    char message[192];
    const int count=std::snprintf(message,sizeof(message),"SAM startup trace rank=%d: %s (diagnostic only)\n",rank_,reason);
    if(count>0 && static_cast<std::size_t>(count)<sizeof(message)) {
      const auto ignored=::write(STDERR_FILENO,message,static_cast<std::size_t>(count));
      (void)ignored;
    }
  }
  void Close() noexcept {
    if(fd_>=0){const int fd=fd_;fd_=-1;if(::close(fd)!=0)Error("diagnostic file close failed");}
  }
  int fd_=-1,rank_=-1;
  pid_t pid_=0;
  unsigned records_=0;
  bool reported_=false;
  bool mirror_=false;
};

inline void RecordNativeStartup(NativeStartupStage stage) noexcept {
  const int saved=errno;
  static NativeStartupTrace trace;
  trace.Record(stage);
  errno=saved;
}

}  // namespace sam::benchmark
#endif
