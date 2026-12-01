#ifndef SAM_APP_SAM_MEASURE_OPTIONS_H_
#define SAM_APP_SAM_MEASURE_OPTIONS_H_

#include "measurement/sampling_execution_plan.h"

#include <cstddef>
#include <string>
#include <vector>

namespace sam::app {

/// Fully normalized public Stage 7 command-line options.
struct SamMeasureOptions final {
  std::string stage6_result;
  std::string request;
  std::size_t memory_bytes_per_rank;
  std::string result;
  measurement::SamplingParallelismRequest sampling_parallelism;
};

/// Parses a complete argv vector without consulting the filesystem or runtime.
SamMeasureOptions ParseSamMeasureOptions(
    const std::vector<std::string> &arguments);

}  // namespace sam::app

#endif  // SAM_APP_SAM_MEASURE_OPTIONS_H_
