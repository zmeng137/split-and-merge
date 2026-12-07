#ifndef SAM_X86_PARALLEL_MEMORY_H_
#define SAM_X86_PARALLEL_MEMORY_H_

#include "app/sam_job_contract.h"
#include "json.hpp"
#include <cstdint>

namespace sam::x86 {
// Conservative allocation envelope for the existing persistent parallel
// circuit route on 1N/8R/1T. This is independent of admission budgets and is
// not an RSS/cgroup measurement. Does not allocate numerical tensor payloads.
nlohmann::ordered_json BuildParallelCircuitMemory(const app::SamJobRequest& job);
void RequireParallelCircuitMemory(const nlohmann::ordered_json& estimate,
    std::uint64_t rank_ceiling, std::uint64_t node_ceiling);
}

#endif
