#ifndef SAM_X86_CIRCUIT_ADAPTER_H_
#define SAM_X86_CIRCUIT_ADAPTER_H_

#include "app/sam_job_entry.h"
#include "platforms/lingsheng/job_plan.h"
#include <filesystem>

namespace sam::x86 {
void ConfigureSerialCircuitDeployment(lingsheng::ResourcePlanRequest&);
lingsheng::PlannedSamJob ReadSerialCircuitPlan(
    const std::string& plan_bytes, const std::filesystem::path& plan_path,
    const app::SamJobRequest& job);

class SerialCircuitAdapter final : public app::SamJobExecutionAdapter {
 public:
  explicit SerialCircuitAdapter(std::filesystem::path path) : path_(std::move(path)) {}
  std::size_t MaximumInputBytes() const noexcept override { return 16U << 20; }
  std::unique_ptr<app::SamDistributedExecutionExtension> BuildExtension(
      const app::SamJobRequest&, MPI_Comm,
      benchmark::PerformanceProfileRecorder*) const override;
 private:
  std::filesystem::path path_;
};
}  // namespace sam::x86
#endif
