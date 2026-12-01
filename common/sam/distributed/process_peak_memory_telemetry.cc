#include "distributed/process_peak_memory_telemetry.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace sam::distributed {
namespace {

class UnavailableProcessPeakMemoryTelemetry final
    : public ProcessPeakMemoryTelemetry {
 public:
  explicit UnavailableProcessPeakMemoryTelemetry(
      ProcessPeakMemoryAdapterId adapter_id)
      : adapter_id_(std::move(adapter_id)) {}

  ProcessPeakMemorySample Sample() const noexcept override {
    return ProcessPeakMemorySample{
        adapter_id_,
        sam::resource::AdaptiveMemoryTelemetryScope::kUnavailable,
        std::nullopt};
  }

 private:
  const ProcessPeakMemoryAdapterId adapter_id_;
};

}  // namespace

ProcessPeakMemoryAdapterId::ProcessPeakMemoryAdapterId(std::string value)
    : value_(std::make_shared<const std::string>(std::move(value))) {}

ProcessPeakMemoryAdapterId::ProcessPeakMemoryAdapterId(
    ProcessPeakMemoryAdapterId &&other) noexcept
    : value_(other.value_) {}

ProcessPeakMemoryAdapterId &ProcessPeakMemoryAdapterId::operator=(
    ProcessPeakMemoryAdapterId &&other) noexcept {
  if (this != &other) {
    value_ = other.value_;
  }
  return *this;
}

const std::string &ProcessPeakMemoryAdapterId::value() const noexcept {
  return *value_;
}

std::string_view ProcessPeakMemoryAdapterId::view() const noexcept {
  return *value_;
}

bool operator==(const ProcessPeakMemoryAdapterId &left,
                const ProcessPeakMemoryAdapterId &right) noexcept {
  return left.view() == right.view();
}

bool operator!=(const ProcessPeakMemoryAdapterId &left,
                const ProcessPeakMemoryAdapterId &right) noexcept {
  return !(left == right);
}

bool operator==(const ProcessPeakMemoryAdapterId &left,
                const std::string_view right) noexcept {
  return left.view() == right;
}

bool operator!=(const ProcessPeakMemoryAdapterId &left,
                const std::string_view right) noexcept {
  return !(left == right);
}

bool operator==(const std::string_view left,
                const ProcessPeakMemoryAdapterId &right) noexcept {
  return right == left;
}

bool operator!=(const std::string_view left,
                const ProcessPeakMemoryAdapterId &right) noexcept {
  return !(left == right);
}

std::unique_ptr<ProcessPeakMemoryTelemetry>
BuildUnavailableProcessPeakMemoryTelemetry(std::string adapter_id) {
  return std::make_unique<UnavailableProcessPeakMemoryTelemetry>(
      ProcessPeakMemoryAdapterId(std::move(adapter_id)));
}

}  // namespace sam::distributed
