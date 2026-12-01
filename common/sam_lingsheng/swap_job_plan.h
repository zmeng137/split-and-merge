#ifndef SAM_LINGSHENG_SWAP_JOB_PLAN_H_
#define SAM_LINGSHENG_SWAP_JOB_PLAN_H_
#include "distributed/swap_program.h"
#include "sam_lingsheng/resource_plan.h"
#include <filesystem>
#include <string>
namespace sam::lingsheng {
struct SwapOperationBinding {
  std::size_t ordinal{};
  std::uint64_t compute_owner{};
  std::vector<std::uint64_t> task_ids;
  std::vector<std::uint64_t> before_owners,after_owners;
  std::vector<std::uint64_t> before_storage,after_storage;
};
struct SwapStorageBinding {
  std::uint64_t storage_id{},owner_id{};
  std::size_t operation{},block{};
  std::vector<std::size_t> columns;
  MpsBlockBound bound;
  std::vector<std::size_t> row_axes={},column_axes={};
  std::uint64_t tile=0;
  bool prefer_owner_grid=false;
};
struct SwapJobPlan {
  distributed::SwapProgram program;
  ResourcePlanRequest deployment;
  ResourcePlan resources;
  std::filesystem::path output_root,context_path;
  std::vector<SwapOperationBinding> operations;
  std::vector<SwapStorageBinding> storage;
  std::size_t moment_tile=1,moment_panel_cap=1,moment_workspace_bytes=0;
  bool prefer_resident_moments=false;
  std::size_t moment_frame_elements=4096;
};
SwapJobPlan BuildSwapJobResourcePlan(const distributed::SwapProgram&,
    ResourcePlanRequest,const std::filesystem::path& artifact_path,
    const std::filesystem::path& output_root);
torus::Json SwapJobPlanToJson(const SwapJobPlan&);
// Production consumes an already structurally decoded or freshly compiled program.
SwapJobPlan BuildPreparedSwapJobResourcePlan(const distributed::SwapProgram&,
    ResourcePlanRequest,const std::filesystem::path&,const std::filesystem::path&);
torus::Json SwapJobPlanStructureToJson(const SwapJobPlan&);
// v2 direct launch artifact: only resource.mps_slices diagnostic table omitted.
torus::Json SwapLaunchPlanToJson(const SwapJobPlan&);
bool IsSwapJobPlanSchema(const std::string& schema);
SwapJobPlan SwapJobPlanFromJson(const torus::Json&,
    const std::filesystem::path& artifact_path);
// Finite source/NEXT domain from an authenticated/rebuilt plan. Core tiles
// remain explicitly qualified by each frozen PlannedTask::core_svd binding.
std::vector<std::uint64_t> SwapNativeTileDomain(const SwapJobPlan&);
// Finite same-owner storage domain; numerical tasks retain their frozen grid.
std::array<std::size_t,2> SwapNativeStorageGrid(const PlannedResidentOwner&,
    std::array<std::size_t,2> shape,std::size_t tile,bool prefer_owner_grid=false);
// Scientific helpers are in distributed/swap_program.h; aliases keep frontend
// access beside the job-plan API without a second parsing implementation.
using distributed::ParseSwapIsingSpec;
using distributed::SwapSpecToJson;
}  // namespace sam::lingsheng
#endif
