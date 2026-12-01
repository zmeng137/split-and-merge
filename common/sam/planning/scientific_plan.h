#ifndef SAM_PLANNING_SCIENTIFIC_PLAN_H_
#define SAM_PLANNING_SCIENTIFIC_PLAN_H_
#include "json.hpp"
#include "distributed/swap_program.h"
#include <filesystem>
namespace sam::planning {
distributed::SwapProgram PrepareSwapProgramForPlanning(const nlohmann::ordered_json& job,
    const nlohmann::ordered_json* scientific_report=nullptr);
// Input is a normalized scientific job; allocation fields are ignored.
nlohmann::ordered_json BuildScientificPlan(const nlohmann::ordered_json& job,
    const std::filesystem::path& job_file);
void ValidateScientificPlan(const nlohmann::ordered_json& report,
    const nlohmann::ordered_json& job, const std::filesystem::path& job_file);
int RunScientificPlanCli(int argc, char** argv, bool allow_swap,
    std::size_t maximum_sites = 0);
}
#endif
