#include "app/sam_job_entry.h"
#include "app/sam_plan_cli.h"
#include "io/sam_collective_file_io.h"
#include "core/strict_json.h"
#include "json.hpp"
#include "planning/scientific_plan.h"
#include "platforms/x86/run_cli.h"
#include "platforms/x86/plan.h"
#include "platforms/x86/circuit_adapter.h"
#include "platforms/x86/parallel_memory.h"
#include "runtime/runtime_memory_budget.h"
#include "platforms/x86/swap_adapter.h"
#include "platforms/lingsheng/swap_plan_cli.h"
#include "platforms/lingsheng/run_dispatch.h"
#include "app/sam_product_stage.h"
#include <mpi.h>
#include <omp.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();

namespace {
void CheckInput(const sam::app::SamJobRequest& job) {
  if (job.schema != sam::app::SamJobSchema::kV2)
    throw std::invalid_argument("x86 profile requires sam.job.v2");
  if (job.circuit.num_sites > 27)
    throw std::invalid_argument("x86 test profile supports at most 27 sites");
  if (job.stage6.expected_mpi_ranks != 8)
    throw std::invalid_argument("x86 profile requires total MPI ranks R=8");
  if (!job.stage6.memory_bytes_per_rank || !job.stage6.platform_validation)
    throw std::invalid_argument("x86 profile requires resolved memory and qualification");
  // Circuit-specific checks; Torus uses the shared swap contract and guard.
}

class Guard final : public sam::app::SamJobInputGuard {
 public:
  explicit Guard(std::optional<std::filesystem::path> plan = std::nullopt)
      : plan_(std::move(plan)) {}
  void Validate(const sam::app::SamJobRequest& job, MPI_Comm world,
                const std::string& input_bytes) const override {
    int size = 0;
    if (MPI_Comm_size(world, &size) != MPI_SUCCESS)
      throw std::runtime_error("cannot read MPI world size");
    const int local_plan = plan_ ? 1 : 0;
    int plan_ranks = 0;
    if (MPI_Allreduce(&local_plan, &plan_ranks, 1, MPI_INT, MPI_SUM, world) != MPI_SUCCESS)
      throw std::runtime_error("cannot agree x86 launch mode");
    if (plan_ranks != 0 && plan_ranks != size)
      throw std::invalid_argument("x86 --plan/--job mode differs across ranks");
    const auto plan_bytes = plan_ ? sam::app::ReadAgreedProductTextFile(
        world, plan_->string(), nullptr, 16U << 20U) : std::string{};
    // All ranks enter the host collective before potentially divergent local checks.
    MPI_Comm shared = MPI_COMM_NULL;
    if (MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared)
        != MPI_SUCCESS) throw std::runtime_error("cannot determine shared-memory host");
    int host_size = 0;
    const int status = MPI_Comm_size(shared, &host_size);
    const int free_status = MPI_Comm_free(&shared);
    if (status != MPI_SUCCESS || free_status != MPI_SUCCESS || size != 8 || host_size != size)
      throw std::invalid_argument("x86 requires eight MPI ranks on one shared-memory host");
    sam::app::AgreeProductStage(world,[&]{
      CheckInput(job);
      if (job.stage6.regroup_mode == "serial_incremental_qr" && !plan_)
        throw std::invalid_argument("x86 serial requires --plan with native resource admission; prepare a new task");
      if (plan_) sam::x86::ValidateLaunchPlan(plan_bytes, input_bytes, job);
    });
    if (job.stage6.regroup_mode == "parallel") {
      // Re-admit legacy --job/--plan launches too, using the live host/cgroup
      // ceiling that the persistent runtime will use before any tensor exists.
      const auto memory=sam::platform::ResolveCollectiveRuntimeMemoryBudget(
          world,job.stage6.memory_bytes_per_rank,
          sam::platform::RuntimeMemoryReservePolicy::kTenPercent);
      sam::x86::RequireParallelCircuitMemory(sam::x86::BuildParallelCircuitMemory(job),
          memory.resolved_bytes_per_rank,memory.resolved_bytes_per_rank*8);
    }
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    openblas_set_num_threads(1);
    if (omp_get_max_threads() != 1 || openblas_get_num_threads() != 1)
      throw std::runtime_error("cannot enforce numerical threads T=1");
  }
 private:
  const std::optional<std::filesystem::path> plan_;
};
int RunCircuit(const sam::app::SamProductMpiContext& context,const sam::app::SamRunArguments& args) {
  std::optional<std::filesystem::path> plan;
  std::vector<std::string> words;std::vector<char*> argv;
  sam::app::AgreeProductStage(context.world,[&]{
    if(args.values.count("--plan"))plan=std::filesystem::absolute(args.values.at("--plan")).lexically_normal();
    const auto job=plan?plan->string()+".job.json":args.values.at("--job");
    words=sam::app::BuildSamJobRunArguments(args,job,false);
    for(auto& word:words)argv.push_back(word.data());
    argv.push_back(nullptr);
  });
  std::unique_ptr<sam::x86::SerialCircuitAdapter> adapter;
  if (plan) {
    const auto bytes=sam::app::ReadAgreedProductTextFile(context.world,plan->string(),nullptr,16U << 20);
    sam::app::AgreeProductStage(context.world,[&]{
      if (sam::ParseStrictJson(bytes).contains("native_circuit_plan"))
        adapter=std::make_unique<sam::x86::SerialCircuitAdapter>(*plan);
    });
  }
  const Guard guard(std::move(plan));
  auto child=context;child.argc=static_cast<int>(words.size());child.argv=argv.data();
  return sam::app::RunSamJobInContext(child,adapter.get(),&guard);
}
}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << "sam.out science-plan --job FILE --output FILE\n"
                   "sam.out plan --job FILE --deployment FILE --output PLAN [--scientific-plan FILE] [--diagnostic-retention] [--performance-profile] [--performance-profile-capacity N]\n"
                   "sam.out run --plan PLAN [LingSheng run options]\n"
                   "sam.out run --job FILE [LingSheng run options] (legacy)\n"
                   "sam.out inspect --job FILE\n"
                   "Sycamore and Torus share science-plan / plan / run; swap-plan and swap-run are legacy aliases\n"
                   "Torus plan: optional --result-root DIRECTORY (default: PLAN sibling result/)\n"
                   "x86: fixed 1N/8R/1T; --resume is parsed but checkpoint resume is unsupported\n";
      return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "science-plan")
      return sam::planning::RunScientificPlanCli(argc, argv, true, 27);
    if (argc >= 2 && (std::string(argv[1]) == "plan" || std::string(argv[1]) == "swap-plan")) {
      const auto args=sam::app::ParseSamPlanArguments(argc,argv);
      if(std::string(argv[1])=="swap-plan"||sam::lingsheng::IsSwapInput(args.values.at("--job")))
        return sam::lingsheng::PlanSwap(args,sam::x86::ConfigureSwapDeployment);
      return sam::x86::Plan(args);
    }
    if(argc>=2&&std::string(argv[1])=="swap-run") {
      const sam::x86::SwapGuard guard;
      return sam::lingsheng::RunSwapMain(argc-1,argv+1,&guard);
    }
    if (argc >= 2 && std::string(argv[1]) == "run") {
      const sam::x86::SwapGuard guard;
      return sam::lingsheng::RunUnifiedMain(argc-1,argv+1,RunCircuit,&guard,true);
    }
    if (argc != 4 || std::string(argv[1]) != "inspect" || std::string(argv[2]) != "--job")
      throw std::invalid_argument("usage: sam.out plan --job FILE --deployment FILE --output PLAN | run --plan PLAN [LingSheng run options] | science-plan --job FILE --output FILE | inspect --job FILE (legacy: run --job FILE); see --help");
    const auto path = std::filesystem::absolute(argv[3]);
    if (std::filesystem::file_size(path) > (64U << 20U))
      throw std::invalid_argument("job JSON exceeds 64 MiB");
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open job JSON");
    const std::string bytes((std::istreambuf_iterator<char>(input)), {});
    const auto job = sam::app::ParseSamJobRequest(sam::ParseStrictJson(bytes), path);
    CheckInput(job);
    std::cout << nlohmann::ordered_json{{"schema", "sam.x86-inspection.v1"},
      {"job_id", job.job_id}, {"num_sites", job.circuit.num_sites},
      {"circuit_fingerprint", job.circuit.fingerprint}, {"job_fingerprint", job.fingerprint},
      {"expected_mpi_ranks", job.stage6.expected_mpi_ranks}, {"threads", 1},
      {"circuit_ir_v2", sam::ToCanonicalJson(job.circuit, true)}}.dump() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "sam-x86: " << error.what() << '\n';
    return 2;
  }
}
