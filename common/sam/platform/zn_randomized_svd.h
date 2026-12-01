#pragma once
#include "platform/local_threaded_scan.h"
#include "platform/zn_communication_profile.h"
#include "platform/scalapack_native_factorization.h"
#include "platform/zn_projected_owner_svd.h"
#include "platform/zn_svd_row_cache.h"
#include "platform/zn_svd_orientation.h"
#include "local/local_errors.h"
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <map>
#include <string>
#include <cstdio>
#include <cstdlib>

namespace sam::platform::experimental {
using Size=std::size_t;
inline Size GlobalIndex(Size local,Size process,Size processes,Size tile) {
  return (local/tile*processes+process)*tile+local%tile;
}
inline std::uint64_t Mix(std::uint64_t x) {
  x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
  x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);
}
inline long double NormSquared(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a) {
  const auto l=s.LocalLayout(a.global_shape,a.tile);
  long double local=detail::LocalComplexNormSquared(a.data,l.local_rows,l.local_columns,a.leading_dimension),total=0;
  if(MPI_Allreduce(&local,&total,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("projection input norm reduction failed");
  return total;
}
// Keep the panel maximum near 2^target before applying A or A*. All probes
// share a single exponent, so their relative amplitudes and the final maximum
// have the original Gaussian law. Empty local owners contribute the identities.
inline void RescaleProjectionPanel(const ScalapackNativeGemm& s,NativeGemmMatrixView& v,
    int target,long double& removed_exponent) {
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  double peak=0,smallest=std::numeric_limits<double>::infinity();
  for(Size j=0;j<l.local_columns;++j)for(Size i=0;i<l.local_rows;++i){
    const auto z=v.data[j*v.leading_dimension+i];
    for(const double x:{std::abs(z.real),std::abs(z.imag)}){
      if(!std::isfinite(x))peak=std::numeric_limits<double>::infinity();
      else if(x!=0){peak=std::max(peak,x);smallest=std::min(smallest,x);}
    }
  }
  const double local_extrema[]{peak,-smallest};double global[2]{};
  if(MPI_Allreduce(local_extrema,global,2,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("projection panel scale reduction failed");
  if(!std::isfinite(global[0]))throw std::runtime_error("nonfinite projection panel");
  if(global[0]==0)return;
  const int shift=target-std::ilogb(global[0]);
  if(shift==0)return;
  if(std::scalbn(-global[1],shift)==0)
    throw std::runtime_error("projection panel rescaling would erase a nonzero component");
  const bool ordinary=shift>=std::numeric_limits<double>::min_exponent-1&&
      shift<std::numeric_limits<double>::max_exponent;
  const double scale=ordinary?std::scalbn(1.,shift):1.;
  for(Size j=0;j<l.local_columns;++j)for(Size i=0;i<l.local_rows;++i){
    auto& z=v.data[j*v.leading_dimension+i];
    if(ordinary){z.real*=scale;z.imag*=scale;}
    else {z.real=std::scalbn(z.real,shift);z.imag=std::scalbn(z.imag,shift);}
  }
  removed_exponent-=shift;
}
// Independent posterior probe of E=(I-QQ*)A, following the Gaussian norm-
// estimation approach of Halko/Martinsson/Tropp (SIAM Review 2011).
// For standard complex Gaussian probes g_i and p power steps,
// Pr(max_i |v*g_i| < t)=(1-exp(-t*t))^r. Therefore
// ||E|| <= (max_i ||E(E*E)^p g_i|| / t)^(1/(2p+1)) with failure <= delta.
// This is a probabilistic exact-arithmetic statement, not an interval bound
// for floating point or a state-fidelity estimate. The fixed PRNG seed makes
// the numerical experiment reproducible; the Gaussian model is explicit.
inline double ProjectionResidualBound(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,const NativeGemmMatrixView& q,
    long double total_weight,std::uint64_t seed,Size probes=32,Size powers=2,double delta=1e-12) {
  const Size m=a.shape[0],n=a.shape[1],width=q.shape[1],tile=a.tile;
  std::optional<local::MemoryReservation> lease;
  std::vector<long double> local,sum;
  OwnerPhase(s.borrowed_communicator(),[&]{
    if(!m||!n||!width||q.shape[0]!=m||!probes||
       probes>static_cast<Size>(std::numeric_limits<int>::max())||
       powers==std::numeric_limits<Size>::max()||!(delta>0&&delta<1)||
       !std::isfinite(total_weight)||total_weight<0)
      throw std::invalid_argument("invalid projection residual geometry, weight or probe parameters");
    lease.emplace(s.ledger()->ReserveWorkspace(local::CheckedMultiply({2,probes,sizeof(long double)})));
    local.resize(probes);sum.resize(probes);
  });
  const long double anorm=std::sqrt(total_weight);
  // Split the operator's exponent across both sides of GEMM. Applying a
  // reciprocal norm as GEMM alpha could overflow before BLAS applies alpha.
  const int norm_exponent=anorm>0?std::ilogb(anorm):0;
  // A nonzero entry is at least one binary64 subnormal. At most m*n
  // complex entries contribute, each with two binary64 components.
  if(norm_exponent<std::numeric_limits<double>::min_exponent-std::numeric_limits<double>::digits||
     norm_exponent>std::numeric_limits<double>::max_exponent+std::numeric_limits<Size>::digits+1)
    throw std::runtime_error("projection input weight incompatible with binary64 matrix");
  const int target=-(norm_exponent/2);
  long double removed_exponent=-target;
  auto x=AllocateCollective(s,{n,probes},tile);
  const auto layout=s.LocalLayout(x.global_shape,tile);
  constexpr double pi=3.141592653589793238462643383279502884;
  for(Size j=0;j<layout.local_columns;++j)for(Size i=0;i<layout.local_rows;++i){
    const Size row=GlobalIndex(i,layout.process_row,s.grid()[0],tile);
    const Size col=GlobalIndex(j,layout.process_column,s.grid()[1],tile);
    const auto counter=seed+2*(row*probes+col);
    const double u=(static_cast<double>(Mix(counter)>>11)+0.5)/9007199254740992.0;
    const double v=(static_cast<double>(Mix(counter+1)>>11)+0.5)/9007199254740992.0;
    const double radius=std::sqrt(-std::log(u)),angle=2*pi*v;
    x.data[j*x.leading_dimension+i]={std::scalbn(radius*std::cos(angle),target),
                                     std::scalbn(radius*std::sin(angle),target)};
  }
  auto y=AllocateCollective(s,{m,probes},tile);
  auto h=AllocateCollective(s,{width,probes},tile);
  const auto project=[&](NativeGemmMatrixView& v){
    // Two projections reduce numerical contamination by large retained modes.
    for(int pass=0;pass<2;++pass){
      s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},q,v,{0,0},h);
      s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{-1,0},q,h,{1,0},v);
    }
  };
  for(Size step=0;step<=powers;++step){
    s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,x,{0,0},y);
    project(y);
    if(total_weight==0){
      // GEMM has now validated both views. A squared norm can vanish on a
      // host with narrow long double; certify zero only for an exact zero A.
      const auto l=s.LocalLayout(a.global_shape,tile);
      int nonzero=0,any=0;
      for(Size j=0;j<l.local_columns&&!nonzero;++j){
        const Size col=GlobalIndex(j,l.process_column,s.grid()[1],tile);
        if(col<a.origin[1]||col-a.origin[1]>=n)continue;
        for(Size i=0;i<l.local_rows&&!nonzero;++i){
          const Size row=GlobalIndex(i,l.process_row,s.grid()[0],tile);
          const auto z=a.data[j*a.leading_dimension+i];
          nonzero=row>=a.origin[0]&&row-a.origin[0]<m&&(z.real!=0||z.imag!=0);
        }
      }
      if(MPI_Allreduce(&nonzero,&any,1,MPI_INT,MPI_MAX,s.borrowed_communicator())!=MPI_SUCCESS)
        throw local::InternalFault("zero projection input agreement failed");
      if(any)throw std::runtime_error("zero projection input weight for a nonzero matrix");
      return 0;
    }
    if(step<powers){
      project(y);
      RescaleProjectionPanel(s,y,target,removed_exponent);
      s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,y,{0,0},x);
      RescaleProjectionPanel(s,x,target,removed_exponent);
    }
  }
  // An extended-exponent accumulator covers the entire binary64 square
  // range plus any row count; then the original SUM needs no extra MAX.
  constexpr bool wide_square=
      std::numeric_limits<long double>::min_exponent-std::numeric_limits<long double>::digits<=
        2*(std::numeric_limits<double>::min_exponent-std::numeric_limits<double>::digits)&&
      std::numeric_limits<long double>::max_exponent>=
        2*std::numeric_limits<double>::max_exponent+std::numeric_limits<Size>::digits+1;
  if constexpr(!wide_square)RescaleProjectionPanel(s,y,0,removed_exponent);
  const auto yl=s.LocalLayout(y.global_shape,tile);
  for(Size j=0;j<yl.local_columns;++j){
    const Size col=GlobalIndex(j,yl.process_column,s.grid()[1],tile);
    for(Size i=0;i<yl.local_rows;++i){const auto z=y.data[j*y.leading_dimension+i];
      local[col]+=static_cast<long double>(z.real)*z.real+static_cast<long double>(z.imag)*z.imag;}
  }
  if(MPI_Allreduce(local.data(),sum.data(),static_cast<int>(probes),MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("projection probe norms reduction failed");
  const long double maxnorm=std::sqrt(*std::max_element(sum.begin(),sum.end()));
  const long double log_probability=std::log(static_cast<long double>(delta))/probes;
  const long double threshold=std::sqrt(log_probability < -std::log(2.L)?
      -std::log1p(-std::exp(log_probability)):-std::log(-std::expm1(log_probability)));
  const long double bound=maxnorm==0?0:std::exp2((std::log2(maxnorm)-std::log2(threshold)+
      removed_exponent)/(2.L*powers+1));
  const long double guard=64.L*std::numeric_limits<double>::epsilon()*std::max(m,n)*anorm;
  const long double upper=bound*(1+1e-10L)+guard;
  if(!(threshold>0)||!std::isfinite(threshold)||!std::isfinite(upper)||
      upper>std::numeric_limits<double>::max())
    throw std::runtime_error("unrepresentable projection residual estimate");
  const double rounded=static_cast<double>(upper);
  return rounded<upper?std::nextafter(rounded,std::numeric_limits<double>::infinity()):rounded;
}
struct PartialSvd {
  std::shared_ptr<const local::MemoryReservation> diagnostic_lease;
  NativeSvdResult factors;
  long double total_weight=0;
  std::vector<double> relative_triplet_residual,absolute_triplet_residual;
  double seconds=0,validation_seconds=0;
  Size subspace_size=0,power_steps=0,materialized_prefix_size=0;
  double projection_residual_upper=0;
  double projection_bound_failure_probability=0;
  std::map<std::string,double> stage_seconds;
  Size reused_power_steps=0;
  bool used_adjoint=false,reused_adjoint=false;
  Size adjoint_workspace_bytes=0;
  double input_adjoint_seconds=0,output_adjoint_seconds=0;
  double original_residual_max=0,oriented_residual_max=0;
  ZnSvdRowCacheStatistics row_cache_statistics;
};
// Scoped to one immutable split input. Never share this cache across tensor
// mutations. Holding the input lifetime prevents an allocator-address match
// from reusing a range for another matrix. Width/grid changes invalidate it.
struct PartialSvdRangeCache {
  NativeGemmMatrixView original,oriented;
  NativeGemmMatrixView input,q;
  Size power_steps=0,width=0;
  long double total_weight=0;
  void ClearRange(){input={};q={};power_steps=width=0;total_weight=0;}
};
inline bool SamePartialInput(const NativeGemmMatrixView& a,const NativeGemmMatrixView& b){
  return a.data==b.data&&a.lifetime==b.lifetime&&a.grid_identity==b.grid_identity&&
      a.global_shape==b.global_shape&&a.origin==b.origin&&a.shape==b.shape&&
      a.tile==b.tile&&a.leading_dimension==b.leading_dimension;
}
inline detail::ZnSvdOrientation AgreeZnSvdOrientation(MPI_Comm comm,detail::ZnSvdOrientation policy){
  const int value=static_cast<int>(policy),settings[2]{value,-value};int agreed[2]{};
  if(MPI_Allreduce(settings,agreed,2,MPI_INT,MPI_MIN,comm)!=MPI_SUCCESS)
    throw local::InternalFault("Zn orientation agreement failed");
  if(agreed[0]!=-agreed[1])throw std::invalid_argument("inconsistent SAM_ZN_SVD_ORIENTATION");
  return policy;
}
inline detail::ZnSvdOrientation ReadZnSvdOrientation(MPI_Comm comm){
  auto policy=detail::ZnSvdOrientation::kNative;
  OwnerPhase(comm,[&]{policy=detail::ParseZnSvdOrientation(std::getenv("SAM_ZN_SVD_ORIENTATION"));});
  return AgreeZnSvdOrientation(comm,policy);
}
inline NativeGemmMatrixView PrepareZnSvdInput(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,Size workspace_limit,detail::ZnSvdOrientation policy,
    PartialSvdRangeCache& cache,bool& reused,Size& transfer_bytes){
  reused=false;transfer_bytes=0;
  if(!detail::ZnUseAdjoint(a.shape[0],a.shape[1],policy)){
    if(cache.oriented.data)cache={};
    return a;
  }
  const int local_reuse=SamePartialInput(cache.original,a)&&cache.oriented.data;int all_reuse=0;
  if(MPI_Allreduce(&local_reuse,&all_reuse,1,MPI_INT,MPI_MIN,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("prepared Zn input agreement failed");
  if(all_reuse){reused=true;return cache.oriented;}
  cache={};
  cache.oriented=AdjointScalapackNativeMatrix(s,a,workspace_limit,&transfer_bytes);
  cache.original=a;
  return cache.oriented;
}
inline void RestoreZnSvdFactors(const ScalapackNativeGemm& s,NativeSvdResult& factors,Size workspace_limit){
  auto u=AdjointScalapackNativeMatrix(s,factors.vh,workspace_limit);factors.vh={};
  auto vh=AdjointScalapackNativeMatrix(s,factors.u,workspace_limit);factors.u={};
  factors.u=std::move(u);factors.vh=std::move(vh);
}
// Complete factorization may overwrite A. Candidate certificates still need
// the original mixed-batch input, so give the consuming solver private storage.
// Adjoint preparation already owns a separate matrix and needs no second copy.
inline NativeGemmMatrixView PreserveZnCompleteInput(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& original,const NativeGemmMatrixView& prepared,bool certify){
  if(!certify||!SamePartialInput(original,prepared))return prepared;
  const double begin=MPI_Wtime();
  OwnerPhase(s.borrowed_communicator(),[&]{
    if(original.origin!=std::array<Size,2>{0,0}||original.shape!=original.global_shape)
      throw std::invalid_argument("complete certificate requires a whole immutable input");
  });
  auto copy=AllocateCollective(s,original.shape,original.tile);
  const auto layout=s.LocalLayout(original.global_shape,original.tile);
  for(Size j=0;j<layout.local_columns;++j)for(Size i=0;i<layout.local_rows;++i)
    copy.data[j*copy.leading_dimension+i]=original.data[j*original.leading_dimension+i];
  if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
    std::fprintf(stderr,"[sam.zn_complete_input_copy] scope=rank_local seconds=%.9g local_entries=%zu\n",
        MPI_Wtime()-begin,local::CheckedMultiply({layout.local_rows,layout.local_columns}));
    std::fflush(stderr);
  }
  return copy;
}
inline bool ReusePartialRangeEnabled(MPI_Comm comm) {
  int enabled=1;
  OwnerPhase(comm,[&]{if(const char* x=std::getenv("SAM_ZN_SVD_REUSE")){
    const std::string value(x);
    if(value!="0"&&value!="1")throw std::invalid_argument("SAM_ZN_SVD_REUSE must be 0 or 1");
    enabled=value=="1";
  }});
  int low=0,high=0;
  MPI_Allreduce(&enabled,&low,1,MPI_INT,MPI_MIN,comm);
  MPI_Allreduce(&enabled,&high,1,MPI_INT,MPI_MAX,comm);
  if(low!=high)throw std::invalid_argument("inconsistent SAM_ZN_SVD_REUSE across ranks");
  return enabled!=0;
}
// Reused for native and restored factors: always evaluate the supplied
// matrix in its own coordinates, never infer this equation by transposition.
inline void MeasureZnTripletResidual(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,PartialSvd& out){
  const Size m=a.shape[0],keep=out.factors.u.shape[1],tile=a.tile;
  auto av=AllocateCollective(s,{m,keep},tile);
  s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kConjugateTranspose,{1,0},a,out.factors.vh,{0,0},av);
  auto l=s.LocalLayout(av.global_shape,tile);
  std::vector<double> residual,total;
  OwnerPhase(s.borrowed_communicator(),[&]{residual.resize(keep);total.resize(keep);});
  for(Size j=0;j<l.local_columns;++j) {
    const Size gj=GlobalIndex(j,l.process_column,s.grid()[1],tile);
    for(Size i=0;i<l.local_rows;++i) {
      const auto x=av.data[j*av.leading_dimension+i],v=out.factors.u.data[j*out.factors.u.leading_dimension+i];
      const double sigma=out.factors.singular_values[gj];
      residual[gj]+=(x.real-sigma*v.real)*(x.real-sigma*v.real)+(x.imag-sigma*v.imag)*(x.imag-sigma*v.imag);
    }
  }
  MPI_Allreduce(residual.data(),total.data(),static_cast<int>(keep),MPI_DOUBLE,MPI_SUM,s.borrowed_communicator());
  for(Size j=0;j<keep;++j){
    total[j]=std::sqrt(total[j]);
    residual[j]=total[j]/std::max(out.factors.singular_values[j],1e-300);
  }
  out.absolute_triplet_residual=std::move(total);
  out.relative_triplet_residual=std::move(residual);
}
// Research candidate only: a projected prefix, never a complete spectrum.
// A is preserved. The caller must validate convergence and global charge
// selection before allowing this candidate to replace a production split.
inline PartialSvd RandomizedSvdNative(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    Size keep,Size oversampling,Size power_steps,Size workspace_limit,std::uint64_t seed=20261107,bool krylov=false,bool fast_core=false,bool certify=false,
    PartialSvdRangeCache* cache=nullptr,NativeGemmStatistics* gemm_statistics=nullptr,
    double projection_delta=1e-12,Size row_cache_workspace_limit=std::numeric_limits<Size>::max(),
    std::optional<ZnProjectedCoreSettings> projected_core=std::nullopt) {
  // Optional rank-local benchmark sink. Production callers keep the ambient
  // capture (if any); no new agreement/reduction or timing is introduced here.
  std::optional<ScopedNativeGemmStatisticsCapture> gemm_capture;
  if(gemm_statistics)gemm_capture.emplace(gemm_statistics);
  if(!keep||keep>std::min(a.shape[0],a.shape[1])||oversampling>std::min(a.shape[0],a.shape[1])-keep)
    throw std::invalid_argument("partial SVD subspace exceeds matrix rank");
  const Size m=a.shape[0],n=a.shape[1],tile=a.tile;
  Size width=keep+oversampling;
  PartialSvd out;out.subspace_size=width;out.power_steps=power_steps;out.materialized_prefix_size=keep;
  int row_cache_enabled=0,adjoint_cache_enabled=0;
  OwnerPhase(s.borrowed_communicator(),[&]{
    out.diagnostic_lease=std::make_shared<local::MemoryReservation>(s.ledger()->ReserveResident((16U<<10)+4*keep*sizeof(double)));
    if(const char* text=std::getenv("SAM_ZN_SVD_ROW_CACHE")){
      const std::string value(text);if(value!="0"&&value!="1")throw std::invalid_argument("SAM_ZN_SVD_ROW_CACHE must be 0 or 1");row_cache_enabled=value=="1";
    }
    if(const char* text=std::getenv("SAM_ZN_SVD_ADJOINT_CACHE")){
      const std::string value(text);if(value!="0"&&value!="1")throw std::invalid_argument("SAM_ZN_SVD_ADJOINT_CACHE must be 0 or 1");adjoint_cache_enabled=value=="1";
    }
  });
  MPI_Barrier(s.borrowed_communicator());const double started=MPI_Wtime();
  double last=started;
  const auto mark=[&](const std::string& name) {
    const double now=MPI_Wtime(),local=now-last;double maximum=0;
    MPI_Allreduce(&local,&maximum,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
    OwnerPhase(s.borrowed_communicator(),[&]{out.stage_seconds[name]=maximum;});last=MPI_Wtime();
    if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_partial_stage] name=%s seconds=%.9g m=%zu n=%zu width=%zu\n",name.c_str(),maximum,m,n,width);std::fflush(stderr);
    }
  };
  int reuse=cache&&!krylov&&cache->q.data&&cache->input.data==a.data&&
      cache->input.lifetime==a.lifetime&&cache->input.grid_identity==a.grid_identity&&
      cache->input.global_shape==a.global_shape&&cache->input.origin==a.origin&&
      cache->input.shape==a.shape&&cache->input.tile==a.tile&&
      cache->input.leading_dimension==a.leading_dimension&&cache->width==width&&
      cache->power_steps<=power_steps;
  // Fold the optional-cache setting proof into the existing reuse reduction;
  // disabled/default mode adds no call-boundary or per-GEMM collectives.
  const int core_mode=projected_core?(projected_core->automatic?2:int(projected_core->group)):LocalZnProjectedCoreMode();
  const int core_threads=projected_core?(projected_core->threads<=INT_MAX?int(projected_core->threads):-1):LocalZnProjectedCoreThreads();
  const bool core_trace=projected_core?projected_core->trace:std::getenv("SAM_ZN_PARTIAL_TRACE")!=nullptr;
  const auto core_request=projected_core?std::array<int,3>{
      projected_core->ranks<=INT_MAX?int(projected_core->ranks):-1,
      projected_core->grid[0]<=INT_MAX?int(projected_core->grid[0]):-1,
      projected_core->grid[1]<=INT_MAX?int(projected_core->grid[1]):-1}:LocalZnProjectedCoreRequest();
  // Bound every panel and projected solver before allocating the random range
  // or consuming a cached Q. Krylov projects the concatenation of its blocks.
  const bool krylov_fits=!krylov||power_steps<std::min(m,n)/width;
  const Size projected_width=krylov&&krylov_fits?width*(power_steps+1):width;
  bool core_shape_fits=false;
  try{
    const auto candidate=AgreedZnProjectedCoreSettings(core_mode,core_mode,core_trace,core_request,core_request,core_threads,core_threads);
    const bool group=candidate.Group(projected_width,s.logical_size());
    core_shape_fits=local::ZnProjectedCoreShapeFits(projected_width,tile,
        group?candidate.CoreGrid(projected_width,s.grid()):s.grid(),group);
  }catch(const std::invalid_argument&){} // Agree malformed/mixed settings before throwing.
  const bool shape_fits=krylov_fits&&local::ZnRangeShapeFits(m,n,projected_width,tile,s.grid())&&
      (!fast_core||core_shape_fits);
  int agreements[]{reuse,row_cache_enabled,-row_cache_enabled,adjoint_cache_enabled,-adjoint_cache_enabled,
      core_mode,-core_mode,-int(core_trace),int(shape_fits),core_request[0],-core_request[0],
      core_request[1],-core_request[1],core_request[2],-core_request[2],core_threads,-core_threads},agreed[17]{};
  if(MPI_Allreduce(agreements,agreed,17,MPI_INT,MPI_MIN,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("partial SVD settings agreement failed");
  const int all_reuse=agreed[0];
  if(agreed[1]!=-agreed[2])throw std::invalid_argument("inconsistent SAM_ZN_SVD_ROW_CACHE");
  if(agreed[3]!=-agreed[4])throw std::invalid_argument("inconsistent SAM_ZN_SVD_ADJOINT_CACHE");
  const auto core_settings=AgreedZnProjectedCoreSettings(agreed[5],-agreed[6],agreed[7]<0,
      {agreed[9],agreed[11],agreed[13]},{-agreed[10],-agreed[12],-agreed[14]},agreed[15],-agreed[16]);
  if(!agreed[8])
    throw std::invalid_argument("partial SVD exceeds LP64 range or projected solver geometry");
  NativeGemmMatrixView q,y;
  Size first_power=0;
  if(all_reuse){
    q=std::move(cache->q);first_power=cache->power_steps;
    out.total_weight=cache->total_weight;out.reused_power_steps=first_power;
  }else out.total_weight=NormSquared(s,a);
  if(cache)cache->ClearRange();
  mark("input_norm");
  // Cold setup is inside this complete-SVD timer. Cache is scoped to this
  // immutable A, not shared across different splits or numerical retries.
  std::optional<ZnSvdRowPanelCache> row_cache;
  Size mandatory_resident=0,mandatory_workspace=0,maximum_cache_bytes=std::numeric_limits<Size>::max();
  if(row_cache_enabled)OwnerPhase(s.borrowed_communicator(),[&]{
    const auto local=[&](Size rows,Size cols){return std::max<Size>(1,s.LocalLayout({rows,cols},tile).storage_elements);};
    // Cached panels are released before certification/projection/core SVD.
    // Their later workspaces must not veto an otherwise safe range cache.
    mandatory_resident=detail::ZnMemoryMul(sizeof(ScalapackComplex128),
        detail::ZnRangePhaseTemporaryElements(m,n,width,local));
    try{maximum_cache_bytes=detail::ZnRowCacheBytes(m,n,width,tile,s.grid(),0,s.safety_reserve_bytes());}
    catch(const std::overflow_error&){} // optional cache will collectively decline
  });
  if(row_cache_enabled&&!krylov&&(!all_reuse||first_power<power_steps)&&
      maximum_cache_bytes<=std::min(workspace_limit,row_cache_workspace_limit)){
    const auto left=QueryNativeQrLqWorkspace(s,{m,width},tile,NativeOrthogonalization::kQr);
    const auto right=power_steps>first_power?QueryNativeQrLqWorkspace(s,{n,width},tile,NativeOrthogonalization::kQr):0;
    OwnerPhase(s.borrowed_communicator(),[&]{mandatory_workspace=detail::ZnMemoryAdd(s.safety_reserve_bytes(),std::max(left,right));});
  }
  row_cache.emplace(s,a,width,std::min(workspace_limit,row_cache_workspace_limit),
      row_cache_enabled&&!krylov&&(!all_reuse||first_power<power_steps),&out.row_cache_statistics,mandatory_resident,mandatory_workspace);
  // Continue the same starting random range using only the additional powers.
  // A new-width retry still starts from a fresh range.
  if(!all_reuse){
  auto omega=AllocateCollective(s,{n,width},tile);
  const auto ol=s.LocalLayout(omega.global_shape,tile);
  for(Size j=0;j<ol.local_columns;++j)for(Size i=0;i<ol.local_rows;++i) {
    const auto row=GlobalIndex(i,ol.process_row,s.grid()[0],tile);
    const auto col=GlobalIndex(j,ol.process_column,s.grid()[1],tile);
    const auto bits=Mix(seed+row*width+col);
    omega.data[j*omega.leading_dimension+i]={(bits&1)?1.0:-1.0,(bits&2)?1.0:-1.0};
  }
  y=AllocateCollective(s,{m,width},tile);
  if(!row_cache->Multiply(omega,y))s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,omega,{0,0},y);
  omega={};
  mark("initial_range_gemm");
  q=GenerateScalapackNativeQrConsuming(s,y,workspace_limit);
  y={};
  mark("initial_qr");
  }
  if(krylov) {
    const Size block=width,total_width=projected_width;
    if(block%(s.grid()[1]*tile)||total_width>std::min(m,n))
      throw std::invalid_argument("Krylov block must align with process-column cycle and fit matrix");
    auto basis=AllocateCollective(s,{m,total_width},tile);
    const auto ql=s.LocalLayout(q.global_shape,tile);
    const auto append=[&](const NativeGemmMatrixView& source,Size start) {
      const Size local_start=start/s.grid()[1];
      for(Size j=0;j<ql.local_columns;++j)for(Size i=0;i<ql.local_rows;++i)
        basis.data[(local_start+j)*basis.leading_dimension+i]=source.data[j*source.leading_dimension+i];
    };
    append(q,0);q={};
    for(Size step=0;step<power_steps;++step) {
      auto current=basis;current.origin={0,step*block};current.shape={m,block};
      auto z=AllocateCollective(s,{n,block},tile);
      s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,current,{0,0},z);
      y=AllocateCollective(s,{m,block},tile);
      s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,z,{0,0},y);
      z={};auto prior=basis;prior.shape={m,(step+1)*block};
      auto h=AllocateCollective(s,{prior.shape[1],block},tile);
      for(int pass=0;pass<2;++pass) {
        s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},prior,y,{0,0},h);
        s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{-1,0},prior,h,{1,0},y);
      }
      h={};auto orth=GenerateScalapackNativeQrConsuming(s,y,workspace_limit);
      y={};append(orth,(step+1)*block);orth={};
    }
    q=std::move(basis);width=total_width;out.subspace_size=width;
  } else for(Size step=first_power;step<power_steps;++step) {
    auto z=AllocateCollective(s,{n,width},tile);
    if(!adjoint_cache_enabled||!row_cache->MultiplyAdjoint(q,z))
      s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,q,{0,0},z);
    q={};auto v=GenerateScalapackNativeQrConsuming(s,z,workspace_limit);
    z={};
    y=AllocateCollective(s,{m,width},tile);
    if(!row_cache->Multiply(v,y))s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,v,{0,0},y);
    v={};q=GenerateScalapackNativeQrConsuming(s,y,workspace_limit);
    y={};
  }
  // No later operation uses cached A panels. Release their workspace
  // before certificate/projected-core allocations; preserve accumulated stats.
  row_cache.reset();
  mark("subspace_iteration");
  if(s.logical_rank()==0&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
    const auto& r=out.row_cache_statistics;
    std::fprintf(stderr,"[sam.zn_row_cache] scope=rank_local logical_rank=%zu attempted=%d active=%d memory_fallback=%d"
        " adjoint_requested=%d workspace_bytes=%" PRIu64 " forward_calls=%" PRIu64 " adjoint_calls=%" PRIu64
        " adjoint_count_fallbacks=%" PRIu64 " setup_seconds=%.9g a_gather_seconds=%.9g b_gather_seconds=%.9g"
        " forward_pack_seconds=%.9g forward_blas_seconds=%.9g adjoint_pack_seconds=%.9g adjoint_blas_seconds=%.9g"
        " adjoint_reduce_seconds=%.9g adjoint_reduce_send_buffer_bytes=%" PRIu64 " adjoint_reduce_recv_buffer_bytes=%" PRIu64
        " finite_seconds=%.9g agreement_seconds=%.9g\n",
        s.logical_rank(),r.attempted,r.active,r.memory_fallback,adjoint_cache_enabled,r.workspace_bytes,r.calls,r.adjoint_calls,
        r.adjoint_count_fallbacks,r.setup_seconds,r.a_collective_seconds,r.b_collective_seconds,r.packing_seconds,r.blas_seconds,
        r.adjoint_packing_seconds,r.adjoint_blas_seconds,r.adjoint_reduce_seconds,r.adjoint_reduce_send_bytes,r.adjoint_reduce_recv_bytes,
        r.finite_seconds,r.agreement_seconds);
    std::fflush(stderr);
  }
  if(cache&&!krylov){cache->input=a;cache->q=q;cache->power_steps=power_steps;
    cache->width=width;cache->total_weight=out.total_weight;}
  if(certify){
    out.projection_bound_failure_probability=projection_delta;
    out.projection_residual_upper=ProjectionResidualBound(s,a,q,out.total_weight,
        Mix(seed^0x73a12c04ef991a8bULL),32,2,projection_delta);
    mark("independent_projection_bound");
  }
  auto b=AllocateCollective(s,{width,n},tile);
  s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},q,a,{0,0},b);
  mark("projection");
  NativeCoreSvdLayout core;core.ranks=1;core.grid={1,1};core.tile=tile;
  auto reduced=fast_core?ProjectedSvdFastAgreed(s,b,keep,workspace_limit,m,core_settings):
      FactorizeScalapackNativeBalancedSvdConsuming(s,b,keep,workspace_limit,&core);
  mark("projected_svd");
  b={};auto u=AllocateCollective(s,{m,keep},tile);
  s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},q,reduced.u,{0,0},u);
  q={};reduced.u=std::move(u);
  mark("backtransform");
  out.factors=std::move(reduced);
  const double elapsed=MPI_Wtime()-started;
  MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
  const double check_started=MPI_Wtime();
  MeasureZnTripletResidual(s,a,out);
  out.original_residual_max=*std::max_element(out.relative_triplet_residual.begin(),out.relative_triplet_residual.end());
  const double check=MPI_Wtime()-check_started;
  MPI_Allreduce(&check,&out.validation_seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
  return out;
}
// Input preparation is operation-local, independently of range reuse. Only
// Q is invalidated for a new width. Both residual equations are necessary:
// the restored A*V-U*S equation alone can be small by projected algebra.
inline PartialSvd RandomizedSvd(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    Size keep,Size oversampling,Size power_steps,Size workspace_limit,std::uint64_t seed=20261107,
    bool krylov=false,bool fast_core=false,bool certify=false,PartialSvdRangeCache* cache=nullptr,
    NativeGemmStatistics* gemm_statistics=nullptr,double projection_delta=1e-12,
    Size row_cache_workspace_limit=std::numeric_limits<Size>::max(),
    std::optional<detail::ZnSvdOrientation> orientation=std::nullopt,bool reuse_range=true,
    std::optional<ZnProjectedCoreSettings> projected_core=std::nullopt){
  std::optional<ScopedNativeGemmStatisticsCapture> gemm_capture;
  if(gemm_statistics)gemm_capture.emplace(gemm_statistics);
  const auto policy=orientation?AgreeZnSvdOrientation(s.borrowed_communicator(),*orientation):ReadZnSvdOrientation(s.borrowed_communicator());
  const bool adjoint=detail::ZnUseAdjoint(a.shape[0],a.shape[1],policy);
  PartialSvdRangeCache owned;
  auto& prepared=cache?*cache:owned;
  if(!reuse_range)prepared.ClearRange();
  bool reused=false;Size transfer_bytes=0;
  const double begin=MPI_Wtime();
  const auto input=PrepareZnSvdInput(s,a,workspace_limit,policy,prepared,reused,transfer_bytes);
  const double transfer=MPI_Wtime()-begin;
  auto out=RandomizedSvdNative(s,input,keep,oversampling,power_steps,workspace_limit,seed,
      krylov,fast_core,certify,cache&&reuse_range?&prepared:nullptr,nullptr,projection_delta,row_cache_workspace_limit,projected_core);
  out.used_adjoint=adjoint;out.reused_adjoint=reused;out.adjoint_workspace_bytes=transfer_bytes;
  if(!adjoint)return out;
  MPI_Allreduce(&transfer,&out.input_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
  const double restore_begin=MPI_Wtime();
  RestoreZnSvdFactors(s,out.factors,workspace_limit);
  const double restore=MPI_Wtime()-restore_begin;
  MPI_Allreduce(&restore,&out.output_adjoint_seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
  out.seconds+=out.input_adjoint_seconds+out.output_adjoint_seconds;
  const double check_begin=MPI_Wtime();
  auto oriented_absolute=std::move(out.absolute_triplet_residual);
  auto oriented_relative=std::move(out.relative_triplet_residual);
  MeasureZnTripletResidual(s,a,out);
  out.original_residual_max=*std::max_element(out.relative_triplet_residual.begin(),out.relative_triplet_residual.end());
  out.oriented_residual_max=*std::max_element(oriented_relative.begin(),oriented_relative.end());
  for(Size i=0;i<keep;++i){
    out.absolute_triplet_residual[i]=detail::ZnConservativeTripletResidual(out.absolute_triplet_residual[i],oriented_absolute[i]);
    out.relative_triplet_residual[i]=detail::ZnConservativeTripletResidual(out.relative_triplet_residual[i],oriented_relative[i]);
  }
  const double check=MPI_Wtime()-check_begin;double maximum=0;
  MPI_Allreduce(&check,&maximum,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
  out.validation_seconds+=maximum;
  // ||(I-QQ*) A^H|| = ||A (I-QQ*)||. The projected singular
  // values and hypot(next_sigma, projection_bound) tail bound are unchanged.
  return out;
}
} // namespace sam::platform::experimental
