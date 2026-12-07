#ifndef SAM_LINGSHENG_AUTHENTICATED_SWAP_RESOURCES_H_
#define SAM_LINGSHENG_AUTHENTICATED_SWAP_RESOURCES_H_
#include "platforms/lingsheng/swap_job_plan.h"
#include <memory>
#include <mpi.h>
namespace sam::lingsheng {
struct AuthenticatedLaunchPlanView;
struct SwapPlanReceiptInput;
struct PlannedSamJob;
// Immutable resource authority, minted only after collective full verification
// or checked consumption of a trusted, digest-pinned preparation receipt.
// It owns the exact checked plan; no raw-plan/bool constructor.
// This never attests current hardware, provider, allocation or receipt facts.
class AuthenticatedSwapResources final {
 public:
  AuthenticatedSwapResources(const AuthenticatedSwapResources&)=default;
  const ResourcePlan& resources()const {return plan_->resources;}
  const SwapJobPlan& swap_plan()const {return *plan_;}
 private:
  explicit AuthenticatedSwapResources(std::shared_ptr<const SwapJobPlan> plan):plan_(std::move(plan)){}
  const std::shared_ptr<const SwapJobPlan> plan_;
  friend AuthenticatedLaunchPlanView AuthenticateLaunchPlanCollectively(MPI_Comm,
      const std::string&,const std::filesystem::path&,const std::string&,
      std::shared_ptr<const SwapJobPlan>*,const SwapPlanReceiptInput*,
      std::shared_ptr<const PlannedSamJob>*);
};
}
#endif
