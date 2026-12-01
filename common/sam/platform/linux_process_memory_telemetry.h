#ifndef SAM_PLATFORM_LINUX_PROCESS_MEMORY_TELEMETRY_H_
#define SAM_PLATFORM_LINUX_PROCESS_MEMORY_TELEMETRY_H_

#include "distributed/process_peak_memory_telemetry.h"

#include <memory>
#include <string_view>

namespace sam::platform {

/// Stable identity of the strict Linux proc-status VmHWM adapter.
inline constexpr char kLinuxProcStatusVmHwmAdapterId[] =
    "linux.proc-status-vmhwm.v1";

/// Parses exactly one strict VmHWM field and normalizes kB to bytes.
sam::distributed::ProcessPeakMemorySample ParseLinuxProcStatusVmHwm(
    std::string_view proc_status);

/// Builds the Linux process-status peak-memory adapter.
std::unique_ptr<sam::distributed::ProcessPeakMemoryTelemetry>
BuildLinuxProcessPeakMemoryTelemetry();

}  // namespace sam::platform

#endif  // SAM_PLATFORM_LINUX_PROCESS_MEMORY_TELEMETRY_H_
