#ifndef SAM_LINGSHENG_LAUNCH_PLAN_VIEW_H_
#define SAM_LINGSHENG_LAUNCH_PLAN_VIEW_H_
#include "platforms/lingsheng/resource_plan.h"
#include "platforms/lingsheng/authenticated_swap_resources.h"
#include "json.hpp"
#include <filesystem>
#include <optional>
#include <memory>
#include <mpi.h>
namespace sam::lingsheng {
struct SwapJobPlan;
struct PlannedSamJob;
SwapJobPlan DecodeSwapLaunchPlanStructure(const nlohmann::ordered_json&,
    const std::filesystem::path& plan_path,const nlohmann::ordered_json& companion);
// The digest is supplied by the trusted frozen launch command, independently
// of receipt contents. This is an immutable-attempt capability, not a signature
// against a malicious process with write access to the same account.
struct SwapPlanReceiptInput {
  std::string bytes, expected_sha256;
  std::filesystem::path production_binary, qualification_tool;
};
std::string CreateSwapPlanReceipt(const std::string& plan_bytes,
    const std::filesystem::path& plan_path,const std::string& companion_bytes,
    const std::filesystem::path& production_binary,const std::filesystem::path& qualification_tool);
struct AuthenticatedLaunchPlanView {
  ResourcePlan resources;
  std::filesystem::path expected_context_path;
  std::optional<std::size_t> scheduler_allocation_limit_bytes;
  std::string scientific_fingerprint;
  std::shared_ptr<const AuthenticatedSwapResources> swap_resources{};
};
AuthenticatedLaunchPlanView AuthenticateLaunchPlan(const nlohmann::ordered_json&,
    const std::filesystem::path& plan_path,const nlohmann::ordered_json& companion,
    std::shared_ptr<const SwapJobPlan>* swap_plan=nullptr,
    std::shared_ptr<const PlannedSamJob>* circuit_plan=nullptr);
AuthenticatedLaunchPlanView AuthenticateLaunchPlanWithReceipt(const std::string& plan_bytes,
    const std::filesystem::path& plan_path,const std::string& companion_bytes,
    const SwapPlanReceiptInput&,std::shared_ptr<const SwapJobPlan>* swap_plan=nullptr);
// Exact collective agreement precedes rank-zero receipt validation or, without
// a receipt, one deterministic swap rebuild. Followers decode only the attested
// bytes. Other schemas retain their independent full validation on every rank.
AuthenticatedLaunchPlanView AuthenticateLaunchPlanCollectively(MPI_Comm,
    const std::string& plan_bytes,const std::filesystem::path& plan_path,
    const std::string& companion_bytes,
    std::shared_ptr<const SwapJobPlan>* swap_plan=nullptr,
    const SwapPlanReceiptInput* receipt=nullptr,
    std::shared_ptr<const PlannedSamJob>* circuit_plan=nullptr);
}
#endif
