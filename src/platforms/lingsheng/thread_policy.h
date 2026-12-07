#ifndef SAM_LINGSHENG_THREAD_POLICY_H_
#define SAM_LINGSHENG_THREAD_POLICY_H_
#include "platforms/lingsheng/group_execution.h"

namespace sam::lingsheng {
enum class BlasThreadApi { kKml, kOpenBlas };
/** Uses the selected library's documented setter/getter, and restores it.
 * No library is loaded by this function; symbols must belong to linked DSOs.
 */
std::unique_ptr<ScopedThreadPolicy> ApplyThreadPolicy(
    BlasThreadApi api, std::uint64_t threads);
}  // namespace sam::lingsheng
#endif
