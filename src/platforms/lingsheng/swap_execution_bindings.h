#ifndef SAM_LINGSHENG_SWAP_EXECUTION_BINDINGS_H_
#define SAM_LINGSHENG_SWAP_EXECUTION_BINDINGS_H_
#include "platforms/lingsheng/swap_job_plan.h"
#include "mps/swap/mpi_swap_mps_runtime.h"
#include <map>
namespace sam::lingsheng {
enum class SwapMemoryAccounting { kPlannedPeakAdmission, kAllocationAccounting };
// Borrow one authenticated frozen plan for the entire engine lifetime. Callback
// options borrow this object; neither the plan nor the binding may move.
class SwapExecutionBindings final {
 public:
  explicit SwapExecutionBindings(const SwapJobPlan&,SwapMemoryAccounting = SwapMemoryAccounting::kPlannedPeakAdmission);
  SwapExecutionBindings(const SwapExecutionBindings&)=delete;
  SwapExecutionBindings& operator=(const SwapExecutionBindings&)=delete;
  platform::SwapNativeExecutionOptions Options();
  void SetOperation(std::size_t);
  void PrepareCores(platform::MpiSwapMpsRuntime&,
      distributed::CollectiveTransport* = nullptr);
  // Local metadata/ledger check; caller coordinates failure at its existing
  // world boundary. No tensor values are scanned and no MPI is added here.
  void ValidatePublished(const platform::MpiSwapMpsRuntime&)const;
  const std::vector<platform::NativeCoreSvdLayout>& cores()const noexcept{return cores_;}
 private:
  const SwapJobPlan& plan_;
  SwapMemoryAccounting memory_accounting_;
  std::size_t ordinal_=0;
  bool cores_prepared_=false;
  std::vector<platform::NativeCoreSvdLayout> cores_;
  std::vector<std::uint64_t> operation_tiles_;
  std::map<std::uint64_t,std::uint64_t> storage_tiles_;
};
}
#endif
