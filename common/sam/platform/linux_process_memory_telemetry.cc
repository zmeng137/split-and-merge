#include "platform/linux_process_memory_telemetry.h"

#include <charconv>
#include <cstddef>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace sam::platform {
namespace {

using sam::distributed::ProcessPeakMemorySample;
using sam::distributed::ProcessPeakMemoryTelemetry;
using sam::distributed::ProcessPeakMemoryAdapterId;
using sam::resource::AdaptiveMemoryTelemetryScope;

ProcessPeakMemorySample UnavailableSample(
    const ProcessPeakMemoryAdapterId &adapter_id) noexcept {
  return ProcessPeakMemorySample{adapter_id,
                                 AdaptiveMemoryTelemetryScope::kUnavailable,
                                 std::nullopt};
}

bool IsHorizontalWhitespace(const char value) noexcept {
  return value == ' ' || value == '\t' || value == '\r';
}

void RemoveLeadingWhitespace(std::string_view *text) noexcept {
  while (!text->empty() && IsHorizontalWhitespace(text->front())) {
    text->remove_prefix(1);
  }
}

bool ParseVmHwmValue(std::string_view field,
                     std::size_t *peak_bytes) noexcept {
  RemoveLeadingWhitespace(&field);
  const std::size_t digit_count = field.find_first_not_of("0123456789");
  const std::size_t token_size =
      digit_count == std::string_view::npos ? field.size() : digit_count;
  if (token_size == 0U) {
    return false;
  }

  const std::string_view value_token = field.substr(0U, token_size);
  field.remove_prefix(token_size);
  if (field.empty() || !IsHorizontalWhitespace(field.front())) {
    return false;
  }
  RemoveLeadingWhitespace(&field);

  constexpr std::string_view kUnit = "kB";
  if (field.size() < kUnit.size() || field.substr(0U, kUnit.size()) != kUnit) {
    return false;
  }
  field.remove_prefix(kUnit.size());
  RemoveLeadingWhitespace(&field);
  if (!field.empty()) {
    return false;
  }

  std::size_t value_kb = 0U;
  const auto parsed = std::from_chars(
      value_token.data(), value_token.data() + value_token.size(), value_kb,
      10);
  if (parsed.ec != std::errc{} ||
      parsed.ptr != value_token.data() + value_token.size()) {
    return false;
  }
  constexpr std::size_t kBytesPerKb = 1024U;
  if (value_kb > std::numeric_limits<std::size_t>::max() / kBytesPerKb) {
    return false;
  }
  *peak_bytes = value_kb * kBytesPerKb;
  return true;
}

ProcessPeakMemorySample ParseLinuxProcStatusVmHwmWithIdentity(
    const std::string_view proc_status,
    const ProcessPeakMemoryAdapterId &adapter_id) noexcept {
  std::size_t matching_fields = 0U;
  std::string_view field;
  std::size_t line_begin = 0U;

  while (line_begin <= proc_status.size()) {
    const std::size_t line_end = proc_status.find('\n', line_begin);
    const std::size_t line_size =
        line_end == std::string_view::npos
            ? proc_status.size() - line_begin
            : line_end - line_begin;
    const std::string_view line = proc_status.substr(line_begin, line_size);
    constexpr std::string_view kFieldPrefix = "VmHWM:";
    if (line.size() >= kFieldPrefix.size() &&
        line.substr(0U, kFieldPrefix.size()) == kFieldPrefix) {
      ++matching_fields;
      field = line.substr(kFieldPrefix.size());
    }
    if (line_end == std::string_view::npos) {
      break;
    }
    line_begin = line_end + 1U;
  }

  std::size_t peak_bytes = 0U;
  if (matching_fields != 1U || !ParseVmHwmValue(field, &peak_bytes)) {
    return UnavailableSample(adapter_id);
  }
  return ProcessPeakMemorySample{adapter_id,
                                 AdaptiveMemoryTelemetryScope::kProcessPeak,
                                 peak_bytes};
}

#if defined(__linux__)
std::string ReadSelfProcStatus() {
  std::ifstream input("/proc/self/status", std::ios::in | std::ios::binary);
  if (!input.is_open()) {
    throw std::ios_base::failure("cannot open /proc/self/status");
  }

  std::ostringstream contents;
  contents << input.rdbuf();
  if (input.bad() || contents.bad()) {
    throw std::ios_base::failure("cannot read /proc/self/status");
  }
  return contents.str();
}
#endif

class LinuxProcessPeakMemoryTelemetry final
    : public ProcessPeakMemoryTelemetry {
 public:
  explicit LinuxProcessPeakMemoryTelemetry(
      ProcessPeakMemoryAdapterId adapter_id,
      std::function<std::string()> reader)
      : adapter_id_(std::move(adapter_id)), reader_(std::move(reader)) {}

  ProcessPeakMemorySample Sample() const noexcept override {
    try {
      return ParseLinuxProcStatusVmHwmWithIdentity(reader_(), adapter_id_);
    } catch (...) {
      return UnavailableSample(adapter_id_);
    }
  }

 private:
  const ProcessPeakMemoryAdapterId adapter_id_;
  const std::function<std::string()> reader_;
};

}  // namespace

ProcessPeakMemorySample ParseLinuxProcStatusVmHwm(
    const std::string_view proc_status) {
  const ProcessPeakMemoryAdapterId adapter_id{
      std::string(kLinuxProcStatusVmHwmAdapterId)};
  return ParseLinuxProcStatusVmHwmWithIdentity(proc_status, adapter_id);
}

std::unique_ptr<ProcessPeakMemoryTelemetry>
BuildLinuxProcessPeakMemoryTelemetry() {
#if defined(__linux__)
  return std::make_unique<LinuxProcessPeakMemoryTelemetry>(
      ProcessPeakMemoryAdapterId(
          std::string(kLinuxProcStatusVmHwmAdapterId)),
      ReadSelfProcStatus);
#else
  return sam::distributed::BuildUnavailableProcessPeakMemoryTelemetry(
      kLinuxProcStatusVmHwmAdapterId);
#endif
}

#ifdef SAM_STAGE3D_TELEMETRY_TEST_HOOKS
std::unique_ptr<ProcessPeakMemoryTelemetry>
BuildLinuxProcessPeakMemoryTelemetryForTesting(
    std::function<std::string()> reader) {
  return std::make_unique<LinuxProcessPeakMemoryTelemetry>(
      ProcessPeakMemoryAdapterId(
          std::string(kLinuxProcStatusVmHwmAdapterId)),
      std::move(reader));
}
#endif

}  // namespace sam::platform
