#ifndef SAM_BENCHMARK_COMPUTE_PROBE_RESOURCES_H_
#define SAM_BENCHMARK_COMPUTE_PROBE_RESOURCES_H_

#include <cstdint>
#include <vector>
#include "json.hpp"
#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#endif

namespace sam::benchmark {

/** Actual calling-thread mask; an empty mask is unavailable, never all CPUs. */
inline std::vector<int> ComputeProbeCpuMask() {
  std::vector<int> result;
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) return result;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &mask)) result.push_back(cpu);
#endif
  return result;
}

inline bool ComputeProbeBind(const std::vector<int> &cpus) noexcept {
#if defined(__linux__)
  cpu_set_t mask;
  CPU_ZERO(&mask);
  for (int cpu : cpus) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    CPU_SET(cpu, &mask);
  }
  return !cpus.empty() && ::sched_setaffinity(0, sizeof(mask), &mask) == 0;
#else
  (void)cpus;
  return false;
#endif
}

/** Low-frequency calling-thread CPU/rusage snapshot (not whole process). */
struct ComputeProbeResources final {
  bool available = false;
  std::uint64_t cpu_ns = 0;
  std::uint64_t voluntary = 0;
  std::uint64_t involuntary = 0;
  std::uint64_t minor_faults = 0;
  std::uint64_t major_faults = 0;
};

inline ComputeProbeResources ComputeProbeReadResources() noexcept {
  ComputeProbeResources result;
#if defined(__linux__)
  timespec cpu{};
  rusage usage{};
  if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu) != 0 ||
      ::getrusage(RUSAGE_THREAD, &usage) != 0) return result;
  result.available = true;
  result.cpu_ns = static_cast<std::uint64_t>(cpu.tv_sec) * UINT64_C(1000000000) +
                  static_cast<std::uint64_t>(cpu.tv_nsec);
  result.voluntary = static_cast<std::uint64_t>(usage.ru_nvcsw);
  result.involuntary = static_cast<std::uint64_t>(usage.ru_nivcsw);
  result.minor_faults = static_cast<std::uint64_t>(usage.ru_minflt);
  result.major_faults = static_cast<std::uint64_t>(usage.ru_majflt);
#endif
  return result;
}

inline nlohmann::ordered_json ComputeProbeResourceDelta(
    const ComputeProbeResources &begin, const ComputeProbeResources &end) {
  if (!begin.available || !end.available)
    return {{"state", "UNAVAILABLE"}, {"reason", "thread_resource_query_failed"}};
  if (end.cpu_ns < begin.cpu_ns || end.voluntary < begin.voluntary ||
      end.involuntary < begin.involuntary || end.minor_faults < begin.minor_faults ||
      end.major_faults < begin.major_faults)
    return {{"state", "FAILED"}, {"reason", "thread_resource_counter_regressed"}};
  return {{"state", "MEASURED"}, {"thread_cpu_nanoseconds", end.cpu_ns - begin.cpu_ns},
          {"voluntary_context_switches", end.voluntary - begin.voluntary},
          {"involuntary_context_switches", end.involuntary - begin.involuntary},
          {"minor_faults", end.minor_faults - begin.minor_faults},
          {"major_faults", end.major_faults - begin.major_faults}};
}
}  // namespace sam::benchmark
#endif
