#ifndef SAM_MEASUREMENT_MEASUREMENT_RESULT_BUNDLE_H_
#define SAM_MEASUREMENT_MEASUREMENT_RESULT_BUNDLE_H_

#include "measurement/measurement_session.h"

#include "json.hpp"

#include <filesystem>

namespace sam::measurement {

void PublishMeasurementResultBundle(
    const MeasurementRunResult &result, const MeasurementRequest &request,
    const MeasurementSnapshot &snapshot,
    const nlohmann::ordered_json &runtime,
    const std::filesystem::path &destination);

void VerifyMeasurementResultBundle(
    const std::filesystem::path &destination);

#if defined(SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS) && \
    SAM_STAGE7_RESULT_BUNDLE_TEST_HOOKS == 1
enum class MeasurementBundleTestFault { kNone, kFailAfterResultWrite, kReplaceResultBeforeVerification };
void SetMeasurementBundleTestFault(MeasurementBundleTestFault fault) noexcept;
#endif

}  // namespace sam::measurement

#endif  // SAM_MEASUREMENT_MEASUREMENT_RESULT_BUNDLE_H_
