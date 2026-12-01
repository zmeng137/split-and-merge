#ifndef SAM_MPO_MEASUREMENT_NATIVE_LANE_DIAGNOSTICS_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LANE_DIAGNOSTICS_H_

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>
#if defined(__linux__)
#include <cerrno>
#include <dirent.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace sam::mpo_measurement {
constexpr std::size_t lane_thread_limit=128;
struct LaneThread {
  std::uint64_t tid=0,starttime=0,user_ticks=0,system_ticks=0;
  bool schedstat_available=false;
  std::uint64_t sched_run_ns=0,sched_wait_ns=0,sched_slices=0;
  const char* status="unmatched";
};
struct LaneThreadDiagnostic {
  bool enabled=false,begin_available=false,end_available=false,begin_truncated=false,end_truncated=false;
  std::size_t begin_unreadable=0,end_unreadable=0,begin_count=0,end_count=0;
  long ticks_per_second=0;
  std::vector<LaneThread> entries;
};
struct LaneDiagnostic {
  const char* stage="";
  double wall_seconds=0;
  // Process counters include all threads. RSS is the lifetime high water
  // mark at the end of the phase (Linux KiB), not a delta or cgroup peak.
  bool process_available=false,schedstat_available=false;
  double user_seconds=0,system_seconds=0;
  std::uint64_t minor_faults=0,major_faults=0,voluntary_switches=0,involuntary_switches=0,peak_rss_kib=0;
  // Scheduler counters cover only the process leader (the MPI caller).
  std::uint64_t sched_run_ns=0,sched_wait_ns=0,sched_slices=0;
  // Present only for the completed replicate_plan phase.
  std::size_t route_frame=0,route_receive_capacity=0;
  bool route_optimized=false,direct_address=false;
  LaneThreadDiagnostic thread_cpu;
};
using LaneDiagnosticObserver=std::function<void(const char*,const LaneDiagnostic&)>;

namespace lane_diagnostics {
using Clock=std::chrono::steady_clock;
struct Snapshot : LaneDiagnostic { Clock::time_point stamp{}; };
#if defined(__linux__)
inline bool SchedulerStatsEnabled() {
  auto* file=std::fopen("/proc/sys/kernel/sched_schedstats","r");
  if(!file)return false;
  int enabled=0;
  const bool ok=std::fscanf(file,"%d",&enabled)==1 && enabled==1;
  std::fclose(file);return ok;
}
#endif
struct ThreadSnapshot {
  bool available=false,truncated=false;
  std::size_t unreadable=0;
  long ticks_per_second=0;
  std::vector<LaneThread> entries;
};
inline bool Unsigned(std::string_view s,std::uint64_t& value) {
  const auto read=std::from_chars(s.data(),s.data()+s.size(),value);
  return read.ec==std::errc{}&&read.ptr==s.data()+s.size();
}
// Linux proc_pid_stat(5) field 2 can contain spaces and closing parentheses.
inline bool ParseThreadStat(std::string_view line,LaneThread& out) {
  const auto open=line.find(" ("),close=line.rfind(") ");
  if(open==line.npos||close==line.npos||close<=open||!Unsigned(line.substr(0,open),out.tid))return false;
  line.remove_prefix(close+2);
  for(int field=3;field<=22;++field) {
    const auto space=line.find_first_of(" \r\n");
    const auto token=line.substr(0,space);
    if(token.empty())return false;
    if(field==14&&!Unsigned(token,out.user_ticks))return false;
    if(field==15&&!Unsigned(token,out.system_ticks))return false;
    if(field==22)return Unsigned(token,out.starttime);
    if(space==line.npos)return false;
    line.remove_prefix(space+1);
  }
  return false;
}
inline ThreadSnapshot ReadThreads() {
  ThreadSnapshot result;
#if defined(__linux__)
  result.ticks_per_second=sysconf(_SC_CLK_TCK);
  struct CloseDir {void operator()(DIR* dir)const {closedir(dir);}};
  std::unique_ptr<DIR,CloseDir> dir(opendir("/proc/self/task"));
  if(!dir||result.ticks_per_second<=0){result.ticks_per_second=0;return result;}
  result.available=true;result.entries.reserve(lane_thread_limit);
  const bool scheduler=SchedulerStatsEnabled();
  for(;;) {
    errno=0;
    const auto* ent=readdir(dir.get());
    if(!ent){if(errno)result.truncated=true;break;}
    std::uint64_t tid=0;
    if(!Unsigned(ent->d_name,tid))continue;
    if(result.entries.size()+result.unreadable==lane_thread_limit){result.truncated=true;break;}
    char path[96],buffer[4096];
    std::snprintf(path,sizeof(path),"/proc/self/task/%llu/stat",static_cast<unsigned long long>(tid));
    LaneThread item;
    bool valid=false;
    if(auto* f=std::fopen(path,"r")) {
      const auto n=std::fread(buffer,1,sizeof(buffer),f);
      valid=n<sizeof(buffer)&&!std::ferror(f)&&ParseThreadStat(std::string_view(buffer,n),item)&&item.tid==tid;
      std::fclose(f);
    }
    if(!valid){++result.unreadable;continue;}
    if(scheduler) {
      std::snprintf(path,sizeof(path),"/proc/self/task/%llu/schedstat",static_cast<unsigned long long>(tid));
      if(auto* f=std::fopen(path,"r")) {
        unsigned long long run=0,wait=0,slices=0;
        if(std::fscanf(f,"%llu %llu %llu",&run,&wait,&slices)==3) {
          item.schedstat_available=true;item.sched_run_ns=run;item.sched_wait_ns=wait;item.sched_slices=slices;
        }
        std::fclose(f);
      }
    }
    result.entries.push_back(item);
  }
#endif
  return result;
}
inline LaneThreadDiagnostic ThreadDifference(const ThreadSnapshot& a,const ThreadSnapshot& b) {
  LaneThreadDiagnostic result;
  result.enabled=true;result.begin_available=a.available;result.end_available=b.available;
  result.begin_truncated=a.truncated;result.end_truncated=b.truncated;
  result.begin_unreadable=a.unreadable;result.end_unreadable=b.unreadable;
  result.begin_count=a.entries.size();result.end_count=b.entries.size();
  result.ticks_per_second=a.available?a.ticks_per_second:b.ticks_per_second;
  result.entries.reserve(a.entries.size()+b.entries.size());
  const auto find=[](const auto& entries,const LaneThread& t) {
    return std::find_if(entries.begin(),entries.end(),[&](const LaneThread& v){return v.tid==t.tid&&v.starttime==t.starttime;});
  };
  for(const auto& last:b.entries) {
    LaneThread d;d.tid=last.tid;d.starttime=last.starttime;
    const auto it=find(a.entries,last);
    if(it==a.entries.end())d.status=a.available&&!a.truncated&&!a.unreadable?"new":"unmatched";
    else if(last.user_ticks<it->user_ticks||last.system_ticks<it->system_ticks||a.ticks_per_second!=b.ticks_per_second)
      d.status="counter_unavailable";
    else {
      d.status="matched";d.user_ticks=last.user_ticks-it->user_ticks;d.system_ticks=last.system_ticks-it->system_ticks;
      if(it->schedstat_available&&last.schedstat_available&&last.sched_run_ns>=it->sched_run_ns&&
          last.sched_wait_ns>=it->sched_wait_ns&&last.sched_slices>=it->sched_slices) {
        d.schedstat_available=true;d.sched_run_ns=last.sched_run_ns-it->sched_run_ns;
        d.sched_wait_ns=last.sched_wait_ns-it->sched_wait_ns;d.sched_slices=last.sched_slices-it->sched_slices;
      }
    }
    result.entries.push_back(d);
  }
  for(const auto& first:a.entries)if(find(b.entries,first)==b.entries.end()) {
    LaneThread d;d.tid=first.tid;d.starttime=first.starttime;
    d.status=b.available&&!b.truncated&&!b.unreadable?"exited":"unmatched";result.entries.push_back(d);
  }
  return result;
}
inline Snapshot Read() {
  Snapshot s;
#if defined(__linux__)
  rusage usage{};
  if(getrusage(RUSAGE_SELF,&usage)==0 && usage.ru_minflt>=0 && usage.ru_majflt>=0 &&
      usage.ru_nvcsw>=0 && usage.ru_nivcsw>=0 && usage.ru_maxrss>=0) {
    s.process_available=true;
    s.user_seconds=double(usage.ru_utime.tv_sec)+double(usage.ru_utime.tv_usec)*1.e-6;
    s.system_seconds=double(usage.ru_stime.tv_sec)+double(usage.ru_stime.tv_usec)*1.e-6;
    s.minor_faults=usage.ru_minflt;s.major_faults=usage.ru_majflt;s.peak_rss_kib=usage.ru_maxrss;
    s.voluntary_switches=usage.ru_nvcsw;s.involuntary_switches=usage.ru_nivcsw;
  }
  if(auto* file=SchedulerStatsEnabled()?std::fopen("/proc/self/schedstat","r"):nullptr) {
    unsigned long long run=0,wait=0,slices=0;
    if(std::fscanf(file,"%llu %llu %llu",&run,&wait,&slices)==3) {
      s.schedstat_available=true;
      s.sched_run_ns=run;s.sched_wait_ns=wait;s.sched_slices=slices;
    }
    std::fclose(file);
  }
#endif
  s.stamp=Clock::now();return s;
}
inline LaneDiagnostic Difference(const char* stage,const Snapshot& a,const Snapshot& b) {
  LaneDiagnostic d;
  d.stage=stage;d.wall_seconds=std::chrono::duration<double>(b.stamp-a.stamp).count();
  if(a.process_available && b.process_available && b.user_seconds>=a.user_seconds &&
      b.system_seconds>=a.system_seconds && b.minor_faults>=a.minor_faults && b.major_faults>=a.major_faults &&
      b.voluntary_switches>=a.voluntary_switches && b.involuntary_switches>=a.involuntary_switches &&
      b.peak_rss_kib>=a.peak_rss_kib) {
    d.process_available=true;d.user_seconds=b.user_seconds-a.user_seconds;
    d.system_seconds=b.system_seconds-a.system_seconds;d.peak_rss_kib=b.peak_rss_kib;
    d.minor_faults=b.minor_faults-a.minor_faults;d.major_faults=b.major_faults-a.major_faults;
    d.voluntary_switches=b.voluntary_switches-a.voluntary_switches;
    d.involuntary_switches=b.involuntary_switches-a.involuntary_switches;
  }
  if(a.schedstat_available && b.schedstat_available && b.sched_run_ns>=a.sched_run_ns &&
      b.sched_wait_ns>=a.sched_wait_ns && b.sched_slices>=a.sched_slices) {
    d.schedstat_available=true;d.sched_run_ns=b.sched_run_ns-a.sched_run_ns;
    d.sched_wait_ns=b.sched_wait_ns-a.sched_wait_ns;d.sched_slices=b.sched_slices-a.sched_slices;
  }
  return d;
}
// Diagnostics are opt-in. Delay observer/allocation failures until the next
// safe world boundary, so other ranks are never stranded in a child collective.
class Recorder {
 public:
  Recorder(bool enabled,const char* label,std::vector<LaneDiagnostic>& records,const LaneDiagnosticObserver& observer,bool threads=false)
      :enabled_(enabled),threads_(threads),label_(label),records_(records),observer_(observer) {}
  void Begin(bool route=false) {
    if(!enabled_||error_)return;
    const auto start=Clock::now();
    try {
      route_threads_=threads_&&route;
      if(route_threads_)thread_before_=ReadThreads();
      before_=Read();
    } catch(...) {error_=std::current_exception();return;}
    overhead_+=std::chrono::duration<double>(before_.stamp-start).count();
  }
  void End(const char* stage,std::size_t frame=0,std::size_t receive_capacity=0,bool optimized=false,bool direct=false) {
    if(!enabled_||error_)return;
    const auto end=Clock::now();
    try {
      auto after=Read();after.stamp=end;
      records_.push_back(Difference(stage,before_,after));
      auto& record=records_.back();record.route_frame=frame;
      record.route_receive_capacity=receive_capacity;record.route_optimized=optimized;record.direct_address=direct;
      if(route_threads_)record.thread_cpu=ThreadDifference(thread_before_,ReadThreads());
      if(observer_)observer_(label_,records_.back());
    } catch(...) {error_=std::current_exception();}
    overhead_+=std::chrono::duration<double>(Clock::now()-end).count();
  }
  void Check()const { if(error_)std::rethrow_exception(error_); }
  double seconds()const { return overhead_; }
 private:
  bool enabled_,threads_,route_threads_=false;
  ThreadSnapshot thread_before_;
  const char* label_;
  std::vector<LaneDiagnostic>& records_;
  const LaneDiagnosticObserver& observer_;
  Snapshot before_;
  std::exception_ptr error_;
  double overhead_=0;
};
} // namespace lane_diagnostics
} // namespace sam::mpo_measurement
#endif
