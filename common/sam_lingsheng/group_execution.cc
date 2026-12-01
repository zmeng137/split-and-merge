#include "sam_lingsheng/group_execution.h"
#include "local/local_errors.h"
#include "sam_lingsheng/resident_storage_tile.h"
#include "distributed/collective_safe_factorization.h"
#include <algorithm>
#include <exception>
#include <map>
#include <numeric>

namespace sam::lingsheng {
#if defined(SAM_LINGSHENG_EXECUTION_TEST_HOOKS)
namespace test_support {
namespace { thread_local FaultProbe fault_probe = nullptr; }
void SetFaultProbe(FaultProbe probe) noexcept { fault_probe=probe; }
void FireFaultProbe(FaultPoint point) { if(fault_probe) fault_probe(point); }
}  // namespace test_support
#endif
namespace {
using namespace distributed;
constexpr std::uint64_t kEvent = UINT64_C(0x4c5347524f555031);
void Require(bool ok, const char* message) {
  if (!ok) throw local::LocalInputError(message);
}
const PlannedStage& Stage(const ResourcePlan& plan, std::uint64_t id) {
  const auto found = std::find_if(plan.stages.begin(), plan.stages.end(),
      [id](const auto& s) { return s.id == id; });
  Require(found != plan.stages.end(), "unknown frozen execution stage");
  return *found;
}
const MatrixTask& Matrix(const ResourcePlan& plan, std::uint64_t stage,
                         std::uint64_t task) {
  for (const auto& s : plan.request.stages)
    if (s.id == stage)
      for (const auto& t : s.tasks) if (t.id == task) return t;
  throw local::LocalInputError("unknown frozen matrix task");
}
FactorizationLayout Layout(const ExecutionGroup& group, std::size_t m,
                           std::size_t n) {
  std::vector<std::size_t> order(group.task.ranks.size());
  std::iota(order.begin(), order.end(), 0);
  return distributed::detail::FinalizeFactorizationLayout(
      "lingsheng-envelope-v1", group.placement->process_group_id(), 0,
      BuildTensorShape({m,1,n}, DistributedScalarType::kComplex128),
      FactorizationSide::kRegroupSplit, {m,n},
      {group.task.process_rows,group.task.process_cols},
      {group.task.tile,group.task.tile}, order, 1, false);
}
std::size_t QueryShape(const ResourcePlan& plan, std::uint64_t stage,
                       ExecutionGroup& group, MatrixOperation operation,
                       const MatrixShape& matrix) {
  auto& backends = *group.backends;
  std::optional<FactorizationLayout> svd_layout;
  std::optional<BlockCyclicMatrixLayoutV1> left,right,output;
  AgreeGroupPhase(*group.transport,stage,7,[&] {
    Require(backends.thread_policy &&
            backends.thread_policy->applied_threads() == group.task.threads,
            "group thread policy is not applied");
    if (operation == MatrixOperation::kSvd) {
      Require(backends.svd.has_value(), "group has no qualified SVD provider");
      const auto layout=Layout(group,matrix.m,matrix.n);
      svd_layout.emplace(layout);
      return;
    }
    Require(backends.gemm.has_value(), "group has no qualified GEMM provider");
    left.emplace(BuildBlockCyclicMatrixLayoutV1(
        Layout(group,matrix.m,matrix.k),*group.placement));
    right.emplace(BuildBlockCyclicMatrixLayoutV1(
        Layout(group,matrix.k,matrix.n),*group.placement));
    output.emplace(BuildBlockCyclicMatrixLayoutV1(
        Layout(group,matrix.m,matrix.n),*group.placement));
  });
  if (svd_layout) {
    std::optional<DistributedSvdLocalPlanPreparation> preparation;
    preparation.emplace(PrepareDistributedSvdPlanLocal(
        *backends.svd,*svd_layout,plan.rank_memory_ceiling,
        backends.svd->supports_consuming_factorization()
            ? DistributedSvdInputLifetime::kConsumedAfterProviderCopy
            : DistributedSvdInputLifetime::kBorrowed));
    AgreeGroupPhase(*group.transport,stage,9,[&] {
      if (!preparation->ready()) std::rethrow_exception(preparation->local_exception());
    });
    return FinalizeDistributedSvdPlanCollective(*backends.svd,std::move(*preparation))
        .estimate().total_peak_bytes_per_rank;
  }
  return PlanDistributedGemmConsuming(*backends.gemm,*left,*right,*output,
                            plan.rank_memory_ceiling).estimate().total_peak_bytes_per_rank;
}

std::size_t Query(const ResourcePlan& plan, std::uint64_t stage,
                  ExecutionGroup& group) {
  const auto& task = Matrix(plan,stage,group.task.id);
  // Do not allocate a shape list outside the per-shape collective preparation.
  // A local allocation failure here could skip the next collective on one rank.
  std::size_t peak = QueryShape(plan,stage,group,task.operation,{task.m,task.n,task.k});
  for (const auto& shape : task.subsequent_shapes) {
    peak = std::max(peak, QueryShape(plan,stage,group,task.operation,shape));
  }
  return peak;
}
}  // namespace

void AgreeGroupPhase(distributed::CollectiveTransport& transport,
                     std::uint64_t schedule, std::uint64_t phase,
                     const std::function<void()>& body) {
  std::exception_ptr caught;
  try { body(); } catch (...) { caught = std::current_exception(); }
  AgreeGroupPreparation(transport,schedule,phase,caught);
}

void AgreeGroupPreparation(distributed::CollectiveTransport& transport,
                           std::uint64_t schedule,std::uint64_t phase,
                           std::exception_ptr caught) {
  auto failure = distributed::NoDistributedFailure();
  if (caught) {
    auto code = distributed::DistributedFailureCode::kBackend;
    try { std::rethrow_exception(caught); }
    catch (const local::ResourceLimit&) { code = distributed::DistributedFailureCode::kResource; }
    catch (const std::bad_alloc&) { code = distributed::DistributedFailureCode::kResource; }
    catch (const local::LocalInputError&) { code = distributed::DistributedFailureCode::kShape; }
    catch (const local::NumericalFailure&) { code = distributed::DistributedFailureCode::kNonFinite; }
    catch (...) {}
    failure = distributed::BuildDistributedFailure(code,transport.logical_rank(),kEvent,phase);
  }
  const auto shared = transport.Agree(distributed::BuildCollectiveOperationKey(
      {transport.process_group_fingerprint(),schedule ? schedule : 1,kEvent,phase,1}),failure);
  if (shared.ok()) return;
  // Local detail is preserved on the failing rank; all peers throw the same category.
  if (caught) std::rethrow_exception(caught);
  const auto message = "independent regroup phase failed: " + std::to_string(phase);
  if (shared.code() == distributed::DistributedFailureCode::kResource)
    throw local::ResourceLimit(message);
  if (shared.code() == distributed::DistributedFailureCode::kShape)
    throw local::LocalInputError(message);
  if (shared.code() == distributed::DistributedFailureCode::kNonFinite)
    throw local::NumericalFailure(message);
  throw local::InternalFault(message);
}

std::vector<ExecutionGroup> BuildExecutionGroups(
    const ResourcePlan& plan, std::uint64_t stage_id, MPI_Comm mpi_world,
    const resource::ResourceInventory& inventory,
    const resource::ExclusiveRankQuota& quota, GroupBackendBuilder& builder,
    distributed::CollectiveTransport& world,
    const std::shared_ptr<local::MemoryLedger>& ledger,
    benchmark::PerformanceProfileRecorder* recorder,
    const std::vector<std::pair<std::uint64_t,std::uint64_t>>& tile_overrides) {
  std::vector<ExecutionGroup> result;
  if (!stage_id) return result;
  AgreeGroupPhase(world,stage_id,1,[&] {
    const auto& stage = Stage(plan,stage_id);
    result.reserve(stage.tasks.size());
    for (const auto& task : stage.tasks) {
      std::vector<std::size_t> ranks(task.ranks.begin(),task.ranks.end());
      const auto placement = BuildProcessGroupPlacement(inventory,quota,
          {"lingsheng-stage-"+std::to_string(stage_id)+"-task-"+std::to_string(task.id),ranks});
      auto actual=task;
      for(const auto& selection:tile_overrides) if(selection.first==task.id) {
        Require(selection.second>0 && selection.second<=task.tile,"runtime tile exceeds frozen tile");
        actual.tile=selection.second;
      }
      result.push_back({actual,std::make_shared<const ProcessGroupPlacement>(placement),nullptr,std::nullopt});
    }
  });
  // All world ranks finish every constructor before any subgroup kernel work.
  for (auto& group : result)
    group.transport = platform::BuildMpiCollectiveTransport(mpi_world,*group.placement,
        static_cast<std::size_t>(std::numeric_limits<int>::max()),recorder);
  AgreeGroupPhase(world,stage_id,2,[&] {
    for (auto& group : result) {
      if (!group.transport) continue;
      AgreeGroupPhase(*group.transport,stage_id,2,[&] {
        group.backends.emplace(builder.Build(group.task,*group.transport,
                                             *group.placement,ledger,recorder));
        Require(group.backends->thread_policy &&
                group.backends->thread_policy->applied_threads()==group.task.threads,
                "builder did not apply the subgroup thread policy");
        const auto allowance=local::CheckedAdd({group.task.matrix_factor_bytes_per_rank,
                                                group.task.workspace_bytes_per_rank});
        auto* transport=group.transport.get();
        auto agreement=[transport,stage_id](std::exception_ptr failure) {
          AgreeGroupPreparation(*transport,stage_id,10,failure);
        };
        if(group.backends->svd) group.backends->svd->SetPlanningGuard(allowance,agreement);
        if(group.backends->gemm) group.backends->gemm->SetPlanningGuard(allowance,agreement);
      });
    }
  });
  return result;
}

bool AdmitRuntimeGemmLayout(const ResourcePlan& plan,std::uint64_t stage,
    ExecutionGroup& group,const PlannedTask& actual,const MatrixShape& shape,
    CollectiveTransport& world) {
  bool admitted=true;
  AgreeGroupPhase(world,stage,60,[&] {
    Require(actual.ranks==group.task.ranks && actual.id==group.task.id &&
        actual.threads==group.task.threads,"runtime GEMM changed frozen group membership");
    Require(MatrixTaskAdmitsShape(Matrix(plan,stage,actual.id),shape.m,shape.n,shape.k),
        "runtime GEMM exceeds frozen scientific shape");
    if(!group.transport) return;
    try {
      std::optional<BlockCyclicMatrixLayoutV1> left,right,output;
      AgreeGroupPhase(*group.transport,stage,61,[&] {
        std::vector<std::size_t> order(actual.ranks.size()); std::iota(order.begin(),order.end(),0);
        auto layout=[&](std::size_t m,std::size_t n) {
          const auto f=distributed::detail::FinalizeFactorizationLayout(
              "lingsheng-runtime-gemm-v1",group.placement->process_group_id(),0,
              BuildTensorShape({m,1,n},DistributedScalarType::kComplex128),
              FactorizationSide::kRegroupSplit,{m,n},{actual.process_rows,actual.process_cols},
              RuntimeMatrixTiles(actual),order,1,false);
          return BuildBlockCyclicMatrixLayoutV1(f,*group.placement);
        };
        left.emplace(layout(shape.m,shape.k)); right.emplace(layout(shape.k,shape.n));
        output.emplace(layout(shape.m,shape.n));
      });
      const auto queried=PlanDistributedGemmConsuming(*group.backends->gemm,*left,*right,*output,
          plan.rank_memory_ceiling);
      AgreeGroupPhase(*group.transport,stage,62,[&] {
        std::size_t elements=0;
        for(std::size_t rank=0;rank<actual.ranks.size();++rank)
          elements=std::max(elements,local::CheckedAdd({left->local_shape(rank).element_count,
              right->local_shape(rank).element_count,output->local_shape(rank).element_count}));
        // Inputs, output and direct redistribution can coexist. Preserve the
        // frozen planner's three-copy bound using ACTUAL native local extents.
        const auto native_bytes=local::CheckedAdd({local::CheckedMultiply(
            {elements,std::size_t{3},sizeof(sam::Complex)}),
            queried.estimate().temporary_bytes_per_rank,queried.estimate().safety_reserve_bytes_per_rank});
        if(native_bytes>group.task.temporary_bytes_per_rank)
          throw local::ResourceLimit("native GEMM local coexistence exceeds frozen temporary allowance");
      });
    } catch(const local::ResourceLimit&) { admitted=false; }
  });
  std::vector<std::uint64_t> local_words;
  AgreeGroupPhase(world,stage,63,[&] { local_words={admitted ? UINT64_C(1) : UINT64_C(0)}; });
  const auto words=world.ExchangeFixedWords(BuildCollectiveOperationKey(
      {world.process_group_fingerprint(),stage,UINT64_C(0x4f574e455247454d),actual.id,1}),local_words,1);
  AgreeGroupPhase(world,stage,64,[&] {
    Require(words.size()==world.logical_size(),"native GEMM admission agreement has invalid width");
    for(const auto value:words) Require(value<=1,"native GEMM admission agreement is invalid");
  });
  return std::all_of(words.begin(),words.end(),[](auto value){return value==1;});
}

void AdmitExecutionGroups(const ResourcePlan& plan, std::uint64_t stage,
                         std::vector<ExecutionGroup>& groups,
                         distributed::CollectiveTransport& world,
                         const std::shared_ptr<local::MemoryLedger>& ledger,
                         std::size_t anticipated_resident_bytes) {
  std::size_t temporary = 0;
  AgreeGroupPhase(world,stage,3,[&] {
    for (auto& group : groups) {
      if (!group.transport) continue;
      AgreeGroupPhase(*group.transport,stage,3,[&] {
        const auto queried = Query(plan,stage,group);
        const auto allowed = local::CheckedAdd({group.task.matrix_factor_bytes_per_rank,
                                                group.task.workspace_bytes_per_rank});
        if (queried > allowed)
          throw local::ResourceLimit("actual subgroup backend workspace exceeds frozen envelope");
        temporary = group.task.temporary_bytes_per_rank;
      });
    }
  });
  std::vector<std::uint64_t> words;
  AgreeGroupPhase(world,stage,4,[&] {
    // Frozen peaks include old, refined, candidate, and all temporary storage.
    const auto resident = local::CheckedAdd({ledger->resident_bytes(),ledger->workspace_bytes()});
    const auto guards = local::CheckedAdd({plan.request.budget.runtime_guard_bytes,
                                          plan.request.budget.communication_guard_bytes});
    const auto current = local::CheckedAdd({resident,temporary,guards,anticipated_resident_bytes});
    const auto peak = std::max<std::size_t>(current,plan.rank_peak_bytes.at(world.logical_rank()));
    if (peak > plan.rank_memory_ceiling) throw local::ResourceLimit("actual rank memory exceeds frozen ceiling");
    words = {peak};
  });
  const auto peaks = world.ExchangeFixedWords(distributed::BuildCollectiveOperationKey(
      {world.process_group_fingerprint(),stage ? stage : 1,kEvent,5,1}),words,1);
  AgreeGroupPhase(world,stage,6,[&] {
    for (std::size_t node=0;node<plan.required_nodes;++node) {
      std::size_t bytes=0;
      for (std::size_t slot=0;slot<plan.ranks_per_node;++slot)
        bytes=local::CheckedAdd({bytes,peaks.at(node*plan.ranks_per_node+slot)});
      if(bytes>plan.node_memory_ceiling) throw local::ResourceLimit("actual node memory exceeds frozen ceiling");
    }
  });
}
}  // namespace sam::lingsheng
