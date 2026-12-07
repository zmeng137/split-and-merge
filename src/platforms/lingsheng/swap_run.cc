#include "platforms/lingsheng/swap_run.h"
#include "platforms/lingsheng/swap_job_plan.h"
#include "platforms/lingsheng/swap_moment_placements.h"
#include "platforms/lingsheng/swap_execution_bindings.h"
#include "platforms/lingsheng/direct_swap_runtime.h"
#include "app/sam_product_mpi_main.h"
#include "profiling/sam_profile_capacity.h"
#include "app/sam_swap_product_service.h"
#include "app/sam_product_stage.h"
#include "runtime/product_platform_build_identity.h"
#include "runtime/generic_mpi_qualification.h"
#include "core/sha256.h"
#include "core/strict_json.h"
#include "profiling/post_startup_trace.h"
#include <algorithm>
#include <numeric>
namespace sam::lingsheng {
namespace {
using S=std::size_t;
class Body final:public app::SamProductMpiBody {
  const SwapRunGuard* guard_;
 public:
  explicit Body(const SwapRunGuard* guard):guard_(guard){}
  int Run(const app::SamProductMpiContext& context)const override{
    DirectSwapLaunchArguments arguments;
    app::AgreeProductStage(context.world,[&]{arguments=ParseDirectSwapRunArguments(context.argc,context.argv,1,guard_==nullptr);if(guard_)guard_->Configure(arguments);});
    const auto launch=ReadDirectSwapLaunch(context.world,arguments,context.performance_profile);
    app::AgreeProductStage(context.world,[&]{
      if(context.profile_root && !launch.plan.resources.request.budget.performance_profile_enabled)
        throw std::invalid_argument("profile memory was not admitted; regenerate Torus plan with --performance-profile");
      if(context.profile_root != arguments.performance_profile_root ||
          context.profile_root.has_value() != (context.performance_profile != nullptr))
        throw std::invalid_argument("Torus profile root and recorder must agree");
      if(context.performance_profile != nullptr)
        app::RequireSamProfileIntervalCapacity(context.profile_interval_capacity,
            launch.plan.resources.request.budget.performance_profile_interval_capacity);
    });
    if(guard_)app::AgreeProductStage(context.world,[&]{guard_->Validate(context.world,launch);});
    const SwapJobPlan* plan=nullptr;
    app::SwapProductOutput output;
    app::AgreeProductStage(context.world,[&]{
      plan=&launch.plan;
      output.root=plan->output_root;output.input_bytes=launch.companion_bytes;output.plan_bytes=launch.plan_bytes;
      output.source_commit=app::SamProductCompiledSourceCommit();output.executable_sha256=Sha256Hex(ComputeFileSha256(std::filesystem::canonical("/proc/self/exe")));
      const auto descriptor=platform::ReadCompiledProductPlatformDescriptor();output.provider_identity=descriptor.identity.provider_fingerprint+"/build="+descriptor.identity.build_fingerprint;
      if(context.profile_root)context.profile_identity=app::BuildSamProductProfileIdentity(plan->program.fingerprint,launch.companion_bytes,*context.profile_root);
    });
    auto prepared=PrepareDirectSwapRuntime(context.world,launch,context.performance_profile);
    SwapExecutionBindings bindings(*plan,SwapMemoryAccounting::kAllocationAccounting);
    platform::SwapNativeExecutionOptions options;
    app::AgreeProductStage(context.world,[&]{options=bindings.Options();
      output.before_operation=[&](S ordinal){bindings.SetOperation(ordinal);};
    });
    platform::MpiSwapMpsRuntime engine(context.world,prepared->ledger,std::move(options),prepared->native_policy,prepared->transport.get());
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kNativeGroupsBegin,benchmark::PostStartupIdentity(launch.plan_bytes));
    bindings.PrepareCores(engine,prepared->transport.get());
    output.after_operation=[&]{bindings.ValidatePublished(engine);};
    platform::NativeResidentBlockPlacement measurement;
    app::AgreeProductStage(context.world,[&]{measurement.owners.resize(plan->resources.world_ranks);std::iota(measurement.owners.begin(),measurement.owners.end(),0);
      measurement.grid=platform::DefaultGenericMpiQualificationGrid(plan->resources.world_ranks);measurement.tile=plan->moment_tile;
      measurement.threads=plan->resources.threads_per_rank;measurement.nodes=plan->resources.required_nodes;
      output.moments.max_physical_panel=plan->moment_panel_cap;output.moments.max_workspace_bytes=plan->moment_workspace_bytes;output.moments.frame_elements=plan->moment_frame_elements;output.moments.prefer_source_groups=plan->prefer_resident_moments;
    });
    output.moments.compute_group=engine.GetGroup(measurement,prepared->transport.get(),true);
    {
    std::vector<platform::NativeResidentBlockPlacement> moment_placements;std::optional<local::MemoryReservation> placement_memory;
    app::AgreeProductStage(context.world,[&]{moment_placements=SwapMomentPlacements(*plan);
      auto bytes=platform::native_runtime::Mul(moment_placements.capacity(),sizeof(platform::NativeResidentBlockPlacement));
      for(const auto& p:moment_placements)bytes=platform::native_runtime::Add(bytes,platform::native_runtime::Mul(p.owners.capacity(),sizeof(S)));
      platform::native_runtime::Require(bytes<=platform::native_runtime::Mul(moment_placements.size(),platform::native_runtime::Add(512,platform::native_runtime::Mul(plan->resources.world_ranks,sizeof(S)))),"moment placement metadata capacity exceeds admission");
      placement_memory.emplace(prepared->ledger->ReserveWorkspace(bytes));
      output.moments.prepared_group_memory=std::make_shared<local::MemoryReservation>(prepared->ledger->ReserveWorkspace(platform::native_runtime::Mul(moment_placements.size(),sizeof(std::shared_ptr<platform::native_runtime::Group>))));
      output.moments.prepared_groups.reserve(moment_placements.size());platform::native_runtime::Require(output.moments.prepared_groups.capacity()<=moment_placements.size(),"moment prepared group capacity exceeds admission");});
    const auto prior_group_count=engine.prepared_group_count();
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kMomentGroupsBegin,moment_placements.size());
    for(const auto& p:moment_placements)output.moments.prepared_groups.push_back(engine.GetGroup(p,prepared->transport.get(),true));
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kMomentGroupsEnd,engine.prepared_group_count()-prior_group_count);
    }
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kNativeGroupsEnd,benchmark::PostStartupIdentity(launch.plan_bytes));
    benchmark::RecordPostStartup(benchmark::PostStartupStage::kScientificReady,benchmark::PostStartupIdentity(launch.plan_bytes));
    (void)app::RunDecodedSwapScientificProduct(context.world,plan->program,engine,output);return 0;
  }
};
}
int RunSwapMain(int argc,char** argv,const SwapRunGuard* guard){const Body body(guard);return app::RunSamProductMpiMain(argc,argv,body);}
int RunSwapInContext(const app::SamProductMpiContext& context,const SwapRunGuard* guard){return Body(guard).Run(context);}
}
