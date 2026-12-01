#pragma once
#include "benchmark/zn_matched_resume.h"
namespace sam::benchmark {
// Read a pinned stored state for measurement, preserving the exact original
// metadata. This entry does not certify compatibility for future evolution.
platform::NativeZnSwapContinuation ReadZnSavedMeasurement(
    const platform::ScalapackNativeGemm&,const distributed::SwapProgram&,
    const platform::NativeZnStateExportContext&,const ZnMatchedResumeRequest&,
    std::size_t,ZnResumeReadStatistics*);
}
