#ifndef SAM_BENCHMARK_FACTOR_STAGE_PROFILE_H_
#define SAM_BENCHMARK_FACTOR_STAGE_PROFILE_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>

namespace sam::benchmark {
enum class FactorStage : std::size_t {
  kWeight, kQrLq, kCoreRoute, kRetainedRoute, kPrimme, kMatvec,
  kBackTransform, kChildPacking, kLeafFlush, kLocalGemm,
  kNativeSvd, kNativeGemm, kNativeRedistribution, kNativeGate,
  kNativeSplit, kNativeMerge, kNativeCoreRoute, kNativeSvdCompact, kNativeLayoutPlan,
  kOrthogonalWorkspace, kOrthogonalFactor, kOrthogonalExtract,
  kOrthogonalGenerateQ, kOrthogonalFinite, kOrthogonalApplyQ, kNativeActivation, kCount
};
inline constexpr std::array<const char*,static_cast<std::size_t>(FactorStage::kCount)> kFactorStageNames{
  "weight", "qr_lq", "core_route", "retained_route", "primme", "matvec",
  "back_transform", "child_packing", "leaf_flush", "local_gemm",
  "pzgesvd", "pzgemm", "native_redistribution", "native_gate",
  "native_split", "native_merge", "core_route_native", "svd_compact", "native_layout_plan",
  "orthogonal_workspace", "orthogonal_factor", "orthogonal_extract",
  "orthogonal_generate_q", "orthogonal_finite", "orthogonal_apply_q", "native_activation"};
struct FactorStageCounter final {
  std::uint64_t calls=0,nanoseconds=0,failures=0,active=0,begin=0;
};
inline thread_local std::array<FactorStageCounter,kFactorStageNames.size()> factor_stage_counters{};
inline std::uint64_t FactorStageClock()noexcept{return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());}
struct FactorStageObserver final {
  void* state=nullptr;
  void (*publish)(void*,const char*)noexcept=nullptr;
  std::uint64_t (*clock)()noexcept=FactorStageClock;
};
inline thread_local FactorStageObserver factor_stage_observer{};
// Borrowed only during a synchronous observer call. Coarse boundaries have a
// separate compact frontend stream; the large diagnostic stream stays sampled.
struct FactorStageExecution {
  bool available=false;
  std::array<std::size_t,2> shape{},grid{},tile{};
  std::size_t ranks=0;
  const char* kernel="";
};
struct FactorStageTransition {
  bool available=false,failed=false,active=false;
  FactorStage stage=FactorStage::kCount;
  std::uint64_t begin_ns=0,end_ns=0;
  FactorStageExecution execution{};
};
inline thread_local FactorStageTransition factor_stage_transition{};
inline bool FrontendFactorStage(FactorStage stage) noexcept {
  return stage==FactorStage::kQrLq||stage==FactorStage::kNativeSvd||
      stage==FactorStage::kOrthogonalFactor||stage==FactorStage::kOrthogonalGenerateQ||
      stage==FactorStage::kBackTransform;
}

// Local, fixed-size telemetry only. No reductions, numerical validation or
// per-product file writes; long operator sessions request periodic progress.
// The live sink applies a shared 30-second limit before serialization.
class ScopedFactorStage final {
 public:
  explicit ScopedFactorStage(FactorStage stage,bool milestones=true,
      FactorStageExecution execution={}) noexcept
      :observer_(factor_stage_observer),stage_(stage),milestones_(milestones),
       exceptions_(std::uncaught_exceptions()),execution_(execution) {
    if(!observer_.publish)return;
    auto& c=Counter();start_=observer_.clock();if(c.active++==0)c.begin=start_;
    if(milestones_)Publish("factor_stage_start",true,false,0);
  }
  ~ScopedFactorStage() noexcept {
    if(!observer_.publish)return;
    auto& c=Counter();const auto now=observer_.clock();++c.calls;
    if(now>=start_)c.nanoseconds+=now-start_;
    const bool failed=failed_||std::uncaught_exceptions()>exceptions_;
    if(failed)++c.failures;
    --c.active;
    Publish(failed?"factor_stage_failed":milestones_?"factor_stage_end":"factor_progress",false,failed,now);
  }
  ScopedFactorStage(const ScopedFactorStage&)=delete;
  ScopedFactorStage& operator=(const ScopedFactorStage&)=delete;
  void MarkFailed()noexcept{failed_=true;}
 private:
  void Publish(const char* event,bool active,bool failed,std::uint64_t end) noexcept {
    const auto previous=factor_stage_transition;
    factor_stage_transition={true,failed,active,stage_,start_,end,execution_};
    observer_.publish(observer_.state,event);
    factor_stage_transition=previous;
  }
  FactorStageCounter& Counter()noexcept{return factor_stage_counters[static_cast<std::size_t>(stage_)];}
  FactorStageObserver observer_;FactorStage stage_;bool milestones_;int exceptions_;std::uint64_t start_=0;bool failed_=false;
  FactorStageExecution execution_;
};
}  // namespace sam::benchmark
#endif
