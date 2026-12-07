#include "optimization_compatibility.h"
#include "symmetry/distributed/zn_randomized_svd.h"
#include "symmetry/distributed/zn_boundary_certification.h"
#include "symmetry/distributed/zn_checked_reconstruction.h"
#include "symmetry/distributed/sector_parallel/sector_parallel_runtime.h"
#include <algorithm>
#include <numeric>

namespace optimization_compatibility {
namespace {
namespace ex=native::experimental;
using Policy=native::detail::ZnSvdOrientation;
constexpr Size kKeep=8,kModes=16;
double Sigma(Size mode){return mode<kModes?std::ldexp(1.,-int(mode)):0.;}
Wide Entry(Size i,Size j,Shape shape,bool tall=false,double scale=1){
  if(tall){std::swap(i,j);std::swap(shape[0],shape[1]);}
  if(i>=kModes||j!=3*i+7)return {};
  const Wide phase=i%2?Wide(0,-1):Wide(.6L,.8L);
  const auto value=phase*static_cast<long double>(scale*Sigma(i));
  return tall?std::conj(value):value;
}
Json Verify(const Session& s,const Matrix& input,const native::NativeSvdResult& f,bool tall=false,double scale=1){
  Check(f.u.shape==Shape{input.shape[0],kKeep}&&f.vh.shape==Shape{kKeep,input.shape[1]},"restored factors have wrong original shape");
  const auto u=Dense(s,&s,f.u,f.u.shape),vh=Dense(s,&s,f.vh,f.vh.shape);
  for(Size k=0;k<kKeep;++k)Check(std::abs(f.singular_values[k]-scale*Sigma(k))<kTolerance,"oriented singular value differs from analytic value");
  long double error=0,residual=0,expected_tail=0,gram=0;
  for(Size k=kKeep;k<kModes;++k)expected_tail+=std::pow(static_cast<long double>(scale*Sigma(k)),2);
  for(Size j=0;j<kKeep;++j)for(Size i=0;i<kKeep;++i){
    Wide left{},right{};
    for(Size k=0;k<input.shape[0];++k)left+=std::conj(u[k+input.shape[0]*i])*u[k+input.shape[0]*j];
    for(Size k=0;k<input.shape[1];++k)right+=vh[i+kKeep*k]*std::conj(vh[j+kKeep*k]);
    gram=std::max({gram,std::abs(left-Wide(i==j)),std::abs(right-Wide(i==j))});
  }
  for(Size i=s.logical_rank();i<input.shape[0];i+=s.logical_size())for(Size j=0;j<input.shape[1];++j){
    Wide reconstructed{};
    for(Size k=0;k<kKeep;++k)reconstructed+=u[i+input.shape[0]*k]*static_cast<long double>(f.singular_values[k])*vh[k+kKeep*j];
    const auto a=Entry(i,j,input.shape,tall,scale);
    const auto optimal=(tall?j:i)<kKeep?a:Wide{};
    error+=std::norm(reconstructed-optimal);residual+=std::norm(reconstructed-a);
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE,&error,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE,&residual,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator()));
  Check(std::sqrt(error)<kTolerance&&std::abs(residual-expected_tail)<kTolerance&&gram<kTolerance,
      "phase-sensitive optimal reconstruction, discarded weight or factor Gram mismatch");
  return {{"reconstruction_frobenius",double(std::sqrt(error))},{"residual_weight",double(residual)},
      {"analytic_discarded_weight",double(expected_tail)},{"gram_error",double(gram)}};
}
Json Timed(const Session& s,const Matrix& a,Policy policy,Size workspace,ex::PartialSvdRangeCache& cache,
           Size extra,Size powers,bool tall=false){
  Mpi(MPI_Barrier(s.borrowed_communicator()));const auto begin=MPI_Wtime();
  auto result=ex::RandomizedSvd(s,a,kKeep,extra,powers,workspace,20261113,false,true,true,&cache,
      nullptr,1e-12,workspace,policy);
  const double local=MPI_Wtime()-begin;double elapsed=0;
  Mpi(MPI_Allreduce(&local,&elapsed,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator()));
  auto evidence=Verify(s,a,result.factors,tall);
  Check(result.total_weight>0&&result.factors.singular_values.size()==kKeep+extra&&
      result.projection_bound_failure_probability==1e-12,"prefix/probe semantics changed");
  Check(*std::max_element(result.relative_triplet_residual.begin(),result.relative_triplet_residual.end())<kTolerance,
      "retained residual criterion changed");
  evidence["whole_operation_seconds"]=elapsed;evidence["solver_seconds"]=result.seconds;
  evidence["validation_seconds"]=result.validation_seconds;
  evidence["input_adjoint_seconds"]=result.input_adjoint_seconds;evidence["output_adjoint_seconds"]=result.output_adjoint_seconds;
  evidence["orientation"]=result.used_adjoint?"adjoint":"native";
  evidence["prepared_reused"]=result.reused_adjoint;evidence["range_reused_powers"]=result.reused_power_steps;
  evidence["transfer_workspace_bytes"]=result.adjoint_workspace_bytes;
  evidence["row_cache_active"]=result.row_cache_statistics.active;
  evidence["row_cache_memory_fallback"]=result.row_cache_statistics.memory_fallback;
  evidence["row_cache_workspace_bytes"]=result.row_cache_statistics.workspace_bytes;
  evidence["original_residual_max"]=result.original_residual_max;evidence["oriented_residual_max"]=result.oriented_residual_max;
  evidence["projection_bound"]=result.projection_residual_upper;
  evidence["missing_sigma_upper"]=std::hypot(result.factors.singular_values[kKeep],result.projection_residual_upper);
  evidence["prefix_size"]=result.factors.singular_values.size();evidence["total_weight"]=double(result.total_weight);
  if(policy==Policy::kAuto&&!tall&&powers==8&&extra==24){
    const auto boundary=ex::MeasureZnBoundarySector(s,a,result.factors,result.total_weight,2026111301);
    Check(result.projection_residual_upper<Sigma(kKeep)*1e-3&&boundary.tail_upper>=Sigma(kKeep)*(1-1e-10),
        "oversampled Q complement was incorrectly substituted for returned-prefix tail");
    evidence["original_prefix_tail_upper"]=boundary.tail_upper;
    evidence["boundary_left_residual"]=boundary.left_residual;evidence["boundary_right_residual"]=boundary.right_residual;
  }
  return evidence;
}
Json BoundaryDistancePolicy(const Session& s){
  // Diagonal A has an exact rank-one truncation diag(1,0). Rotate both
  // full-prefix bases by the same complex unitary to leave a small nonzero
  // residual and an exact complementary dimension of zero.
  constexpr double next=.999;
  constexpr long double angle=2e-5L;
  const long double sine=std::sin(angle),cosine=std::cos(angle);
  const auto entry=[&](Size i,Size j){return Wide(i==j?(i==0?1.:next):0.);};
  const auto unitary=[&](Size i,Size j){return i==j?Wide(cosine):Wide(0,sine);};
  const auto a=Allocate(s,{2,2},1,entry);
  native::NativeSvdResult factors;
  factors.singular_values={1.,next};
  factors.u=Allocate(s,{2,2},1,unitary);
  factors.vh=Allocate(s,{2,2},1,[&](Size i,Size j){return std::conj(unitary(j,i));});
  const long double weight=ex::NormSquared(s,a);
  const auto evidence=ex::MeasureZnBoundarySector(s,a,factors,weight,2026111302);
  Check(evidence.left_residual>2e-8L&&evidence.left_residual<4e-8L&&
      evidence.right_residual>2e-8L&&evidence.right_residual<4e-8L&&evidence.tail_upper<1e-8L,
      "same-input fixture lost the separated gap or nontrivial two-sided residual");

  TraceCapture capture;
  constexpr std::array<const char*,3> settings{nullptr,"0","1"};
  constexpr std::array<double,3> limits{1e-5,1e-5,1e-3};
  Json decisions=Json::array();
  double seconds=0,accepted_bound=0;
  for(Size i=0;i<settings.size();++i){
    Setting("SAM_ZN_SVD_CUTOFF_MILLI",settings[i]);
    const auto checked=ex::ReadZnCheckedPolicy(s.borrowed_communicator());
    Check(checked.cutoff_limit==limits[i],"same-input fixture did not obtain the agreed cutoff setting");
    const bool accepted=ex::AcceptZnBoundaryCertificate(s,{evidence},1.,next,1.L,checked.cutoff_limit,
        MPI_Wtime(),seconds,accepted_bound);
    Check(accepted==(i==2),"same measured evidence must reject at 1e-5 and accept at 1e-3");
    decisions.push_back({{"cutoff_milli",settings[i]?settings[i]:"UNSET"},
        {"configured_limit",checked.cutoff_limit},{"accepted",accepted}});
  }
  const auto traces=Events(capture.Finish(),"sam.zn_boundary_certificate");
  Check(traces.size()==settings.size(),"missing same-input boundary certificate traces");
  for(Size i=0;i<traces.size();++i){
    const auto limit=std::stod(traces[i].at("limit").get<std::string>());
    const auto distance=std::stod(traces[i].at("distance_bound").get<std::string>());
    Check(limit==limits[i]&&std::abs(distance-accepted_bound)<1e-18&&FieldSize(traces[i],"accepted")==Size(i==2),
        "same-input fine certificate trace disagrees with agreed limit or measured bound");
    decisions[i]["trace_limit"]=limit;
    decisions[i]["distance_bound"]=distance;
  }
  Check(accepted_bound>7e-5&&accepted_bound<9e-5,"measured fine bound lost its margin between limits");

  const auto u=Dense(s,&s,factors.u,{2,2}),vh=Dense(s,&s,factors.vh,{2,2});
  std::array<Wide,4> rank_one{};
  long double candidate_weight=0,residual_weight=0,error_squared=0;
  for(Size j=0;j<2;++j)for(Size i=0;i<2;++i){
    const auto x=u[i]*static_cast<long double>(factors.singular_values[0])*vh[2*j];
    rank_one[i+2*j]=x;
    candidate_weight+=std::norm(x);residual_weight+=std::norm(x-entry(i,j));
  }
  for(Size i=0;i<rank_one.size();++i)
    error_squared+=std::norm(rank_one[i]/std::sqrt(candidate_weight)-Wide(i==0));
  const long double actual_distance=std::sqrt(error_squared);
  const long double reference_distance=std::sqrt(2.L)*sine;
  const long double exact_discarded=static_cast<long double>(next)*next;
  const long double reference_residual=exact_discarded+2*(1-static_cast<long double>(next))*sine*sine;
  Check(actual_distance>1e-5L&&actual_distance<accepted_bound&&
      std::abs(actual_distance-reference_distance)<kTolerance,
      "normalized rank-one reconstruction differs from the analytic reference or certificate bound");
  Check(std::abs(weight-(1+exact_discarded))<kTolerance&&
      residual_weight>exact_discarded&&std::abs(residual_weight-reference_residual)<2e-15L,
      "rank-one residual weight disagrees with the known optimal discarded weight and rotation excess");
  return {{"decisions",std::move(decisions)},{"rank_one_normalized_error",double(actual_distance)},
      {"analytic_rank_one_normalized_error",double(reference_distance)},
      {"residual_weight",double(residual_weight)},{"analytic_rotated_residual_weight",double(reference_residual)},
      {"optimal_discarded_weight",double(exact_discarded)},
      {"residual_weight_excess",double(residual_weight-exact_discarded)},
      {"left_residual_upper",double(evidence.left_residual)},{"right_residual_upper",double(evidence.right_residual)},
      {"prefix_tail_upper",double(evidence.tail_upper)}};
}
Json Controls(const Session& s){
  const Shape shape{257,16385};constexpr Size tile=32,width=32;
  auto a=Allocate(s,shape,tile,[&](Size i,Size j){return Entry(i,j,shape);});
  // Same immutable complex input and same finite cap for both routes. Derive
  // a budget between their exact cache footprints, rather than tune timings.
  const auto native_bytes=native::detail::ZnRowCacheBytes(shape[0],shape[1],width,tile,s.grid(),0,s.safety_reserve_bytes());
  const auto auto_bytes=native::detail::ZnRowCacheBytes(shape[1],shape[0],width,tile,s.grid(),0,s.safety_reserve_bytes());
  Check(auto_bytes<native_bytes,"fixture lacks cache-admission separation");
  const Size workspace=auto_bytes+(native_bytes-auto_bytes)/2;
  ex::PartialSvdRangeCache cache;
  auto old=Timed(s,a,Policy::kNative,workspace,cache,24,8);cache={};
  auto first=Timed(s,a,Policy::kAuto,workspace,cache,24,8);
  Check(!old.at("row_cache_active").get<bool>()&&old.at("row_cache_memory_fallback").get<bool>()&&
      first.at("row_cache_active").get<bool>()&&!first.at("row_cache_memory_fallback").get<bool>(),"wide orientation did not actually change cache execution");
  const auto prepared=cache.oriented.lifetime;const auto* data=cache.oriented.data;
  auto power=Timed(s,a,Policy::kAuto,workspace,cache,24,12);
  Check(cache.oriented.data==data&&cache.oriented.lifetime==prepared&&power.at("prepared_reused")==true&&
      power.at("range_reused_powers")==8,"power retry rebuilt AH or discarded useful range");
  auto wider=Timed(s,a,Policy::kAuto,workspace,cache,40,12);
  Check(cache.oriented.data==data&&cache.oriented.lifetime==prepared&&wider.at("prepared_reused")==true&&
      wider.at("range_reused_powers")==0,"width retry rebuilt AH or reused wrong-width range");
  auto changed=Allocate(s,shape,tile,[&](Size i,Size j){return Entry(i,j,shape,false,.5);});
  auto changed_result=ex::RandomizedSvd(s,changed,kKeep,24,8,workspace,20261113,false,true,true,&cache,
      nullptr,1e-12,workspace,Policy::kAuto);
  Check(!changed_result.reused_adjoint&&!changed_result.reused_power_steps&&cache.oriented.lifetime!=prepared,
      "different immutable input reused a prepared matrix or range");
  auto changed_proof=Verify(s,changed,changed_result.factors,false,.5);
  cache={};changed={};changed_result={};
  const Shape tallshape{2053,257};
  auto tall=Allocate(s,tallshape,tile,[&](Size i,Size j){return Entry(i,j,tallshape,true);});
  auto tallproof=Timed(s,tall,Policy::kAuto,kWorkspace,cache,24,8,true);
  Check(tallproof.at("orientation")=="native"&&!cache.oriented.data,"tall matrix changed orientation");cache={};

  const Shape small{65,513};
  auto full_input=Allocate(s,small,tile,[&](Size i,Size j){return Entry(i,j,small);});
  bool reused=false;Size bytes=0;
  Mpi(MPI_Barrier(s.borrowed_communicator()));const double full_begin=MPI_Wtime();
  auto oriented=ex::PrepareZnSvdInput(s,full_input,kWorkspace,Policy::kAuto,cache,reused,bytes);
  native::NativeSvdStatistics fullstats;
  auto full=native::FactorizeScalapackNativeBalancedSvdConsuming(s,oriented,kKeep,kWorkspace,nullptr,&fullstats);
  ex::RestoreZnSvdFactors(s,full,kWorkspace);cache={};oriented={};
  const double full_local=MPI_Wtime()-full_begin;double full_seconds=0;
  Mpi(MPI_Allreduce(&full_local,&full_seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator()));
  auto fullproof=Verify(s,full_input,full);
  Check(full.singular_values.size()==65&&fullstats.actual_factor_m==513&&fullstats.actual_factor_n==65,
      "complete AH route lost full spectrum or used original wide shape");
  auto native_input=Allocate(s,small,tile,[&](Size i,Size j){return Entry(i,j,small);});
  auto native_full=native::FactorizeScalapackNativeBalancedSvdConsuming(s,native_input,kKeep,kWorkspace);
  for(Size i=0;i<65;++i)Check(std::abs(full.singular_values[i]-native_full.singular_values[i])<kTolerance,
      "complete orientation disagrees with independent native full-SVD control");
  fullproof["whole_operation_seconds"]=full_seconds;fullproof["spectrum_size"]=full.singular_values.size();
  fullproof["factor_shape"]={fullstats.actual_factor_m,fullstats.actual_factor_n};
  fullproof["input_adjoint_workspace_bytes"]=bytes;

  // Narrow return-value regression: reuse the existing small immutable input
  // on two real groups. The oracle independently broadcasts the actual root's
  // returned scalars; it neither alters solver diagnostics nor scans a matrix.
  Setting("SAM_ZN_SVD_ORIENTATION","auto");
  native::detail::SectorGridOptions diagnostic_grid;
  diagnostic_grid.mode=native::detail::SectorGridMode::kForcedColumns;
  diagnostic_grid.forced_columns=1;
  native::detail::NativeZnFactorPlacement diagnostic_placement;
  const auto grouped=sector_parallel::FactorizeParallelWorld(s,{full_input,full_input},
      {kKeep,0,false},kWorkspace,{2,false,0,false},nullptr,&diagnostic_placement,nullptr,
      diagnostic_grid,true);
  const auto* groups=static_cast<const sector_parallel::Groups*>(diagnostic_placement.lifetime.get());
  Check(groups&&groups->count==2,"diagnostic return regression did not instantiate two groups");
  std::uint64_t owners=0,nonowners=0;
  Json diagnostic_sync=Json::array();
  for(Size q=0;q<grouped.sectors.size();++q){
    const auto& returned=grouped.sectors[q];
    const std::array<double,4> actual{returned.input_adjoint_seconds,returned.output_adjoint_seconds,
        returned.original_residual_max,returned.oriented_residual_max};
    auto expected=actual;
    Mpi(MPI_Bcast(expected.data(),int(expected.size()),MPI_DOUBLE,groups->Root(q),s.borrowed_communicator()));
    Check(actual==expected,"grouped orientation diagnostics differ between owner and nonowner");
    Check(expected[0]>0&&expected[1]>0&&expected[2]==0&&expected[3]==0&&
        grouped.complete[q]&&returned.used_adjoint,"complete orientation diagnostic semantics differ");
    if(groups->Owns(q))++owners;else ++nonowners;
    diagnostic_sync.push_back({{"q",q},{"owner_root",groups->Root(q)},{"scalars",expected}});
  }
  Mpi(MPI_Allreduce(MPI_IN_PLACE,&owners,1,MPI_UINT64_T,MPI_SUM,s.borrowed_communicator()));
  Mpi(MPI_Allreduce(MPI_IN_PLACE,&nonowners,1,MPI_UINT64_T,MPI_SUM,s.borrowed_communicator()));
  Check(owners&&nonowners,"diagnostic scalar check lacked owners or nonowners");
  fullproof["grouped_diagnostic_sync"]=std::move(diagnostic_sync);
  fullproof["diagnostic_owner_observations"]=owners;
  fullproof["diagnostic_nonowner_observations"]=nonowners;

  auto bad=Allocate(s,{2,3},1,[](Size i,Size j){return Wide(i==j?2.-double(i):0.);});
  auto failed=ex::RandomizedSvd(s,bad,1,0,0,kWorkspace,20261113,false,true,true,nullptr,
      nullptr,1e-12,kWorkspace,Policy::kAuto);
  Check(failed.original_residual_max<kTolerance&&failed.oriented_residual_max>.1&&
      failed.relative_triplet_residual[0]>=failed.oriented_residual_max&&failed.projection_residual_upper>.1,
      "bad right subspace escaped via nearly exact original residual");
  const auto negative_original=failed.original_residual_max,negative_oriented=failed.oriented_residual_max;
  const auto negative_retained=failed.relative_triplet_residual[0];
  // Finite metadata and unchanged shapes do not excuse a restoration error.
  LocalEntries(s,failed.factors.u,[](Size,Size,auto& z){z.real=-z.real;z.imag=-z.imag;});
  ex::MeasureZnTripletResidual(s,bad,failed);
  Check(failed.relative_triplet_residual[0]>.1,"original-only factor corruption escaped restored residual");
  return {{"grid",s.grid()},{"comparison_workspace_bytes",workspace},{"shape",shape},
      {"native",std::move(old)},{"auto",std::move(first)},{"power_retry",std::move(power)},
      {"width_retry",std::move(wider)},{"changed_input",std::move(changed_proof)},{"tall",std::move(tallproof)},
      {"full",std::move(fullproof)},{"negative_original_residual",negative_original},
      {"negative_oriented_residual",negative_oriented},{"negative_retained_residual",negative_retained},
      {"corrupted_restored_original_residual",failed.relative_triplet_residual[0]},
      {"boundary_distance_policy",BoundaryDistancePolicy(s)}};
}
} // namespace
Json OriginalOrientation(){
  Json results=Json::array();
  for(const Shape grid:{Shape{8,1},Shape{4,2}}){
    auto ledger=sam::local::MemoryLedger::Create({512*kMiB,512*kMiB,kRankLimit});
    {
      Sizes order(kRanks);std::iota(order.rbegin(),order.rend(),Size{0});
      auto assembly=native::BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,kMiB);
      auto s=assembly.TakeBackend();results.push_back(Controls(s));
    }
    Check(!ledger->resident_bytes()&&!ledger->workspace_bytes(),"orientation controls leaked ledger ownership");
  }
  return {{"expected_subcases",2},{"observed_subcases",results.size()},{"results",std::move(results)},
      {"coverage",{{"same_input_native_auto",true},{"original_and_oriented_residual",true},{"complete_spectrum",true},
       {"power_and_width_prepared_reuse",true},{"changed_input_invalidation",true},{"forced_cols1_cols2",true},
       {"independent_complex_reconstruction",true},{"actual_cache_admission_change",true},
       {"fine_certificate_same_input_thresholds",true},{"fine_certificate_analytic_rank_one_reference",true}}}};
}
} // namespace optimization_compatibility


namespace optimization_compatibility {
namespace {
long double RowError(const std::vector<Wide>& got,const std::vector<Wide>& want){
  long double sum=0;for(Size i=0;i<got.size();++i)sum+=std::norm(got[i]-want[i]);
  return std::sqrt(sum);
}
Json RowControl(const Session& s,Size n,Size tile,bool zero,Size limit,bool explicit_core){
  std::vector<Wide> expected(n);
  for(Size j=0;j<n;++j)expected[j]=zero?Wide{}:
      n==2?(j?Wide(12):Wide(3,4)):Wide(1+double(j),.5-double(j));
  long double weight=0;for(const auto z:expected)weight+=std::norm(z);
  const auto input=[&]{return Allocate(s,{1,n},tile,[&](Size,Size j){return expected[j];});};
  auto a=input();
  auto orth=native::FactorizeScalapackNativeOrthogonalConsuming(s,a,native::NativeOrthogonalization::kLq,limit);
  const auto l=Dense(s,&s,orth.triangular,{1,1}),q=Dense(s,&s,orth.q,{1,n});
  std::vector<Wide> reconstructed(n);long double qnorm=0;
  for(Size j=0;j<n;++j){reconstructed[j]=l[0]*q[j];qnorm+=std::norm(q[j]);}
  const long double lq_error=RowError(reconstructed,expected),q_error=std::abs(qnorm-1),l_error=std::abs(std::abs(l[0])-std::sqrt(weight));
  if(s.logical_rank()==0){
    const Json proof{{"grid",s.grid()},{"n",n},{"tile",tile},{"lq_error",double(lq_error)},
        {"q_gram_error",double(q_error)},{"l_magnitude_error",double(l_error)}};
    std::printf("SAM_SINGLE_ROW_LQ %s\n",proof.dump().c_str());std::fflush(stdout);
  }
  Check(std::isfinite(lq_error)&&std::isfinite(q_error)&&std::isfinite(l_error)&&
      std::max({lq_error,q_error,l_error})<kTolerance,"one-row LQ independent reconstruction or Gram failed");
  orth={};a={};
  auto b=input();native::NativeSvdStatistics stats;
  native::NativeCoreSvdLayout core;core.ranks=1;core.grid={1,1};core.tile=1;core.parent_ranks={3};
  auto svd=native::FactorizeScalapackNativeBalancedSvdConsuming(s,b,1,limit,explicit_core?&core:nullptr,&stats);
  const auto u=Dense(s,&s,svd.u,{1,1}),vh=Dense(s,&s,svd.vh,{1,n});
  long double vnorm=0;
  for(Size j=0;j<n;++j){reconstructed[j]=u[0]*static_cast<long double>(svd.singular_values[0])*vh[j];vnorm+=std::norm(vh[j]);}
  const auto svd_error=RowError(reconstructed,expected),u_error=std::abs(std::norm(u[0])-1),v_error=std::abs(vnorm-1);
  const auto sigma_error=std::abs(static_cast<long double>(svd.singular_values[0])-std::sqrt(weight));
  Json evidence{{"grid",s.grid()},{"n",n},{"tile",tile},{"zero",zero},{"default_limit",limit==std::numeric_limits<Size>::max()},
      {"explicit_nonprefix_core",explicit_core},{"lq_error",double(lq_error)},{"q_gram_error",double(q_error)},
      {"l_magnitude_error",double(l_error)},{"svd_error",double(svd_error)},{"u_gram_error",double(u_error)},
      {"v_gram_error",double(v_error)},{"sigma_error",double(sigma_error)},
      {"full_spectrum",svd.singular_values.size()==1},{"adjoint_qr",stats.used_wide_adjoint_qr}};
  evidence["accepted"]=std::isfinite(svd_error)&&std::isfinite(u_error)&&std::isfinite(v_error)&&std::isfinite(sigma_error)&&
      std::max({lq_error,q_error,l_error,svd_error,u_error,v_error,sigma_error})<kTolerance&&svd.singular_values.size()==1;
  if(s.logical_rank()==0){std::printf("SAM_SINGLE_ROW %s\n",evidence.dump().c_str());std::fflush(stdout);}
  Check(evidence["accepted"].get<bool>(),"one-row LQ/SVD independent reconstruction or Gram failed");
  return evidence;
}
Json RowControls(){
  Json rows=Json::array();
  for(const Shape grid:{Shape{4,2},Shape{8,1}}){
    auto ledger=sam::local::MemoryLedger::Create({512*kMiB,512*kMiB,kRankLimit});
    {
      Sizes order(kRanks);std::iota(order.rbegin(),order.rend(),Size{0});
      auto assembly=native::BuildScalapackNativeGemmForAssembly(MPI_COMM_WORLD,grid,order,ledger,kMiB);
      auto s=assembly.TakeBackend();
      struct Config {Size n,tile;bool zero;};
      for(const auto config:std::array<Config,5>{{{2,1,false},{5,2,false},{65,32,false},{1,1,false},{5,2,true}}}){
        for(const auto limit:{kWorkspace,std::numeric_limits<Size>::max()})
          rows.push_back(RowControl(s,config.n,config.tile,config.zero,limit,config.n==2&&limit==kWorkspace));
      }
      auto a=Allocate(s,{1,5},2,[](Size,Size j){return Wide(1+double(j),1);});
      const auto resident=ledger->resident_bytes(),workspace=ledger->workspace_bytes();
      for(bool complete:{false,true}){
        bool rejected=false;
        try{
          if(complete)(void)native::FactorizeScalapackNativeBalancedSvdConsuming(s,a,1,1);
          else (void)native::FactorizeScalapackNativeOrthogonalConsuming(s,a,native::NativeOrthogonalization::kLq,1);
        }catch(const std::exception&){rejected=true;}
        int all=rejected;Mpi(MPI_Allreduce(MPI_IN_PLACE,&all,1,MPI_INT,MPI_MIN,s.borrowed_communicator()));
        Check(all&&ledger->resident_bytes()==resident&&ledger->workspace_bytes()==workspace,"one-row tight workspace did not reject coherently or leaked ledger");
      }
    }
    Check(!ledger->resident_bytes()&&!ledger->workspace_bytes(),"one-row controls leaked ledger");
  }
  return rows;
}
} // namespace
Json Orientation(){
  auto rows=RowControls();
  auto result=OriginalOrientation();
  result["single_row_controls"]=std::move(rows);
  result["single_row_tight_workspace_rejected"]=true;
  return result;
}
} // namespace optimization_compatibility
