#ifndef SAM_BENCHMARK_PROFILED_EXTERNAL_CALL_H_
#define SAM_BENCHMARK_PROFILED_EXTERNAL_CALL_H_

#include "profiling/performance_profile.h"

#include <cstdint>
#include <utility>

namespace sam::benchmark {

/// Control helpers on the active MPI-funneled thread need no pointer plumbing.
template <class Callable>
int InvokeActiveSamMpiCall(const NativeMpiOperation operation,
                          const ProfileSourceSite source_site,
                          Callable &&call) noexcept;

/// Invokes one SAM-owned MPI call and records its complete native wall time.
template <class Callable>
int InvokeSamMpiCall(PerformanceProfileRecorder *recorder,
                     const NativeMpiOperation operation,
                     const ProfileSourceSite source_site,
                     const LogicalPayloadBytes logical_bytes,
                     Callable &&call) noexcept {
  if (recorder == nullptr) return std::forward<Callable>(call)();
  const std::uint64_t begin = recorder->Now();
  const ProfileScopeId scope = recorder->BeginExclusiveAt(
      ExclusiveCategoryForMpiCall(MpiCallClassForOperation(operation)),
      source_site, begin);
  const int status = std::forward<Callable>(call)();
  const std::uint64_t end = recorder->Now();
  recorder->EndExclusiveAt(scope, end);
  recorder->RecordNative(operation, source_site, begin, end, logical_bytes,
                         status);
  return status;
}

template <class Callable>
int InvokeActiveSamMpiCall(const NativeMpiOperation operation,
                          const ProfileSourceSite source_site,
                          Callable &&call) noexcept {
  return InvokeSamMpiCall(
      ActivePerformanceProfileRecorder(), operation, source_site,
      {LogicalPayloadState::kUnavailable, 0, 0,
       UnavailableReason::kNotReportedByRuntime}, std::forward<Callable>(call));
}

}  // namespace sam::benchmark

#endif  // SAM_BENCHMARK_PROFILED_EXTERNAL_CALL_H_
