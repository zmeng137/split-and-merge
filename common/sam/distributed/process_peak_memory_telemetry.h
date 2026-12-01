#ifndef SAM_DISTRIBUTED_PROCESS_PEAK_MEMORY_TELEMETRY_H_
#define SAM_DISTRIBUTED_PROCESS_PEAK_MEMORY_TELEMETRY_H_

#include "resource/adaptive_core_svd_policy.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace sam::distributed {

/// Immutable owning adapter identity with allocation-free noexcept copies.
///
/// The shared immutable string is allocated before sampling. Samples retain
/// ownership independently of the telemetry adapter, so value() and view()
/// never refer to adapter-owned storage that can disappear first.
class ProcessPeakMemoryAdapterId final {
 public:
  explicit ProcessPeakMemoryAdapterId(std::string value);
  ProcessPeakMemoryAdapterId(const ProcessPeakMemoryAdapterId &) noexcept =
      default;
  ProcessPeakMemoryAdapterId &operator=(
      const ProcessPeakMemoryAdapterId &) noexcept = default;
  ProcessPeakMemoryAdapterId(ProcessPeakMemoryAdapterId &&other) noexcept;
  ProcessPeakMemoryAdapterId &operator=(
      ProcessPeakMemoryAdapterId &&other) noexcept;

  /// Returns the owned immutable string for caller inspection.
  const std::string &value() const noexcept;
  /// Returns a view valid until this object is next assigned or destroyed.
  /// Other identity and sample copies retain their own shared ownership.
  std::string_view view() const noexcept;

 private:
  std::shared_ptr<const std::string> value_;
};

bool operator==(const ProcessPeakMemoryAdapterId &left,
                const ProcessPeakMemoryAdapterId &right) noexcept;
bool operator!=(const ProcessPeakMemoryAdapterId &left,
                const ProcessPeakMemoryAdapterId &right) noexcept;
bool operator==(const ProcessPeakMemoryAdapterId &left,
                std::string_view right) noexcept;
bool operator!=(const ProcessPeakMemoryAdapterId &left,
                std::string_view right) noexcept;
bool operator==(std::string_view left,
                const ProcessPeakMemoryAdapterId &right) noexcept;
bool operator!=(std::string_view left,
                const ProcessPeakMemoryAdapterId &right) noexcept;

/// One normalized process peak-memory observation and its provenance.
struct ProcessPeakMemorySample {
  ProcessPeakMemoryAdapterId adapter_id;
  sam::resource::AdaptiveMemoryTelemetryScope scope;
  std::optional<std::size_t> peak_bytes;
};

/// Platform-neutral source of process peak-memory observations.
class ProcessPeakMemoryTelemetry {
 public:
  virtual ~ProcessPeakMemoryTelemetry() = default;

  /// Returns one observation; platform failures are normalized, not thrown.
  virtual ProcessPeakMemorySample Sample() const noexcept = 0;
};

/// Builds a stable adapter that always reports unavailable telemetry.
std::unique_ptr<ProcessPeakMemoryTelemetry>
BuildUnavailableProcessPeakMemoryTelemetry(std::string adapter_id);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_PROCESS_PEAK_MEMORY_TELEMETRY_H_
