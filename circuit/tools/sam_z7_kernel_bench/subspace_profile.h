#pragma once
// Benchmark-only instrumentation, injected into a frozen isolated source tree.
// No extra synchronization is introduced inside the measured iteration.
#include "benchmark/factor_stage_profile.h"
#include "platform/scalapack_native_gemm.h"
#include <array>
#include <cstdlib>
#include <utility>

namespace sam_subspace_profile {
constexpr std::size_t phases=10, mpi_kinds=33;
enum Phase { AllocateZ, AhQ, ReleaseQ, QrZ, ReleaseZ, AllocateY, AV, ReleaseV, QrY, ReleaseY };
struct MpiCount { double seconds=0; unsigned long long calls=0,payload_bytes=0; };
constexpr std::size_t qr_regions=6;
enum QrRegion { Wrapper, Geqrf, Ungqr, Gemr2d, GeqrfQuery, UngqrQuery };
struct QrCount {
  double seconds=0;
  unsigned long long calls=0;
  std::array<MpiCount,mpi_kinds> mpi{};
};
struct PhaseCount {
  double seconds=0;
  unsigned long long calls=0;
  unsigned long long resident_increase_bytes=0,resident_decrease_bytes=0;
  std::array<MpiCount,mpi_kinds> mpi{};
  std::array<QrCount,qr_regions> qr{};
  std::array<double,sam::benchmark::kFactorStageNames.size()> factor_seconds{};
  std::array<unsigned long long,sam::benchmark::kFactorStageNames.size()> factor_calls{};
};
struct State { bool active=false,in_mpi=false; int phase=0,qr_region=Wrapper; std::array<PhaseCount,phases> counts{}; };
extern thread_local State state;
class Run {
 public:
  Run(const sam::platform::ScalapackNativeGemm&,const sam::platform::NativeGemmMatrixView&,
      std::size_t width,std::size_t first,std::size_t last);
  ~Run();
  template<class F> void Measure(Phase phase,F&& f) {
    if(!enabled_){f();return;}
    state.phase=phase;
    const auto before=sam::benchmark::factor_stage_counters;
    const auto resident=session_.ledger()->resident_bytes();
    const double begin=PMPI_Wtime();
    f();
    auto& count=state.counts[phase];count.seconds+=PMPI_Wtime()-begin;++count.calls;
    const auto after_resident=session_.ledger()->resident_bytes();
    if(after_resident>resident)count.resident_increase_bytes+=after_resident-resident;
    else count.resident_decrease_bytes+=resident-after_resident;
    for(std::size_t i=0;i<before.size();++i){
      const auto& after=sam::benchmark::factor_stage_counters[i];
      count.factor_seconds[i]+=(after.nanoseconds-before[i].nanoseconds)*1e-9;
      count.factor_calls[i]+=after.calls-before[i].calls;
    }
  }
  sam::platform::NativeGemmStatistics* GemmStats(bool forward) {
    return enabled_?&gemm_[forward?1:0]:nullptr;
  }
  void Finish();
 private:
  const sam::platform::ScalapackNativeGemm& session_;
  std::array<std::size_t,2> shape_;
  std::size_t width_,first_,last_,resident_before_=0,workspace_before_=0;
  bool enabled_=false,finished_=false;
  double begin_=0;
  long faults_before_=0;
  sam::benchmark::FactorStageObserver observer_{};
  std::array<sam::platform::NativeGemmStatistics,2> gemm_{};
};
} // namespace sam_subspace_profile
