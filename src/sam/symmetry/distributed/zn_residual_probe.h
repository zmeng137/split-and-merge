#pragma once
#include "symmetry/distributed/zn_randomized_svd.h"
#include "symmetry/zn_residual_probe.h"

namespace sam::platform::experimental {
struct ZnResidualProbeResult {
  long double rms=0,roundoff_rms=0;
  double seconds=0;
  Size samples=0;
  std::uint64_t seed=0;
};
// A separate domain from range construction and projection certification.
// The caller must advance trial for every tested candidate, including retry
// candidates, and must not train/adapt that candidate on these probe values.
inline std::uint64_t ZnResidualProbeSeed(std::uint64_t base,std::uint64_t trial,std::uint64_t sector){
  return Mix(base^0x726573696475616cULL)^Mix(trial^0x70726f6265747269ULL)^
      Mix(sector^0x736563746f727265ULL);
}
inline std::array<double,2> ZnResidualProbeEntry(std::uint64_t seed,Size row,Size column){
  const auto key=Mix(seed^Mix(static_cast<std::uint64_t>(row)^0x726f776761757373ULL)^
      Mix(static_cast<std::uint64_t>(column)^0x636f6c6761757373ULL));
  return local::ZnResidualProbeGaussian(Mix(key^0x7265616c70726f62ULL),Mix(key^0x696d616770726f62ULL));
}
// Two norms at once. Local LASSQ states are rescaled by a shared maximum;
// neither squaring a large input nor a subtractive norm identity is needed.
inline std::array<long double,2> ZnResidualProbeNorms(const ScalapackNativeGemm& s,
    const std::array<local::ZnResidualProbeScaledNorm,2>& local_norm,
    std::array<long double,2> counts){
  const long double scales[]{local_norm[0].scale,local_norm[1].scale};
  long double largest[2]{},sums[2]{},total[2]{};
  if(MPI_Allreduce(scales,largest,2,MPI_LONG_DOUBLE,MPI_MAX,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("residual probe norm scale reduction failed");
  for(Size j=0;j<2;++j)if(largest[j]){const auto ratio=scales[j]/largest[j];sums[j]=local_norm[j].sum*ratio*ratio;}
  if(MPI_Allreduce(sums,total,2,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("residual probe norm sum reduction failed");
  std::array<long double,2> result{};
  for(Size j=0;j<2;++j){
    const auto g=local::ZnResidualProbeGamma(16*counts[j]+s.logical_size()+64,
        std::numeric_limits<long double>::epsilon()/2);
    result[j]=largest[j]*std::sqrt(total[j])*(1+g);
    if(!std::isfinite(result[j]))throw std::runtime_error("nonfinite residual probe norm");
  }
  return result;
}
// Estimates the residual of exactly the supplied retained factors, without
// constructing E or m*n temporary storage. input_weight is the already
// measured ||A||F^2 from NormSquared on the same immutable matrix; its positive
// accumulation error is inflated below. All outputs are group replicated.
inline ZnResidualProbeResult ZnMeasureResidualProbe(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,const NativeSvdResult& f,Size kept,
    long double input_weight,std::uint64_t seed,Size samples=1024,Size panel_columns=256){
  const auto comm=s.borrowed_communicator();const double started=MPI_Wtime();
  const Size m=a.shape[0],n=a.shape[1];
  OwnerPhase(comm,[&]{
    if(!m||!n||!samples||!panel_columns||!std::isfinite(input_weight)||input_weight<0||
       a.origin!=std::array<Size,2>{0,0}||a.shape!=a.global_shape||
       (kept&&(f.u.origin!=std::array<Size,2>{0,0}||f.vh.origin!=std::array<Size,2>{0,0}||
       f.u.shape[0]!=m||f.vh.shape[1]!=n||kept>f.u.shape[1]||kept>f.vh.shape[0]||
       kept>f.singular_values.size()||a.tile!=f.u.tile||a.tile!=f.vh.tile)))
      throw std::invalid_argument("invalid residual probe geometry or settings");
    for(Size j=0;j<kept;++j)if(!std::isfinite(f.singular_values[j])||f.singular_values[j]<0)
      throw std::invalid_argument("invalid residual probe singular value");
  });
  // Existing callers agree samples/panel/seed in their parent policy; all
  // remaining matrix metadata is checked by the native GEMM protocol.
  const auto input_gamma=local::ZnResidualProbeGamma(
      8*static_cast<long double>(m)*n+s.logical_size()+64,std::numeric_limits<long double>::epsilon()/2);
  const auto anorm=std::sqrt(input_weight)*(1+input_gamma);
  std::array<local::ZnResidualProbeScaledNorm,2> factor_norms{};
  OwnerPhase(comm,[&]{if(kept){
    const auto ul=s.LocalLayout(f.u.global_shape,f.u.tile),vl=s.LocalLayout(f.vh.global_shape,f.vh.tile);
    for(Size j=0;j<ul.local_columns;++j){const auto col=GlobalIndex(j,ul.process_column,s.grid()[1],a.tile);
      if(col>=kept)continue;
      for(Size i=0;i<ul.local_rows;++i){const auto z=f.u.data[j*f.u.leading_dimension+i];factor_norms[0].Add(z.real);factor_norms[0].Add(z.imag);}}
    for(Size j=0;j<vl.local_columns;++j)for(Size i=0;i<vl.local_rows;++i){
      const auto row=GlobalIndex(i,vl.process_row,s.grid()[0],a.tile);if(row>=kept)continue;
      const auto z=f.vh.data[j*f.vh.leading_dimension+i];const long double sigma=f.singular_values[row];
      factor_norms[1].Add(sigma*z.real);factor_norms[1].Add(sigma*z.imag);}
  }});
  const auto factors=ZnResidualProbeNorms(s,factor_norms,
      {static_cast<long double>(m)*kept,static_cast<long double>(kept)*n});
  const Size capacity=std::min(samples,panel_columns);
  auto omega=AllocateCollective(s,{n,capacity},a.tile);
  auto residual=AllocateCollective(s,{m,capacity},a.tile);
  NativeGemmMatrixView projected;if(kept)projected=AllocateCollective(s,{kept,capacity},a.tile);
  auto u=f.u,v=f.vh;u.shape[1]=kept;v.shape[0]=kept;
  long double residual_norm=0,error_norm=0;
  for(Size first=0;first<samples;){
    const Size width=std::min(capacity,samples-first);
    omega.shape[1]=residual.shape[1]=width;if(kept)projected.shape[1]=width;
    std::array<local::ZnResidualProbeScaledNorm,2> norms{};
    const auto ol=s.LocalLayout(omega.global_shape,a.tile),rl=s.LocalLayout(residual.global_shape,a.tile);
    OwnerPhase(comm,[&]{
      for(Size j=0;j<ol.local_columns;++j){const Size col=GlobalIndex(j,ol.process_column,s.grid()[1],a.tile);
        if(col>=width)continue;
        for(Size i=0;i<ol.local_rows;++i){const Size row=GlobalIndex(i,ol.process_row,s.grid()[0],a.tile);
          const auto z=ZnResidualProbeEntry(seed,row,first+col);
          omega.data[j*omega.leading_dimension+i]={z[0],z[1]};norms[0].Add(z[0]);norms[0].Add(z[1]);}}
    });
    s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},a,omega,{0,0},residual);
    if(kept){
      s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{1,0},v,omega,{0,0},projected);
      const auto pl=s.LocalLayout(projected.global_shape,a.tile);
      OwnerPhase(comm,[&]{
        for(Size j=0;j<pl.local_columns;++j){if(GlobalIndex(j,pl.process_column,s.grid()[1],a.tile)>=width)continue;
          for(Size i=0;i<pl.local_rows;++i){const Size row=GlobalIndex(i,pl.process_row,s.grid()[0],a.tile);
            auto& z=projected.data[j*projected.leading_dimension+i];const double sigma=f.singular_values[row];
            z.real*=sigma;z.imag*=sigma;
            if(!std::isfinite(z.real)||!std::isfinite(z.imag))throw std::runtime_error("nonfinite scaled residual probe");}}
      });
      s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,{-1,0},u,projected,{1,0},residual);
    }
    OwnerPhase(comm,[&]{
      for(Size j=0;j<rl.local_columns;++j){if(GlobalIndex(j,rl.process_column,s.grid()[1],a.tile)>=width)continue;
        for(Size i=0;i<rl.local_rows;++i){const auto z=residual.data[j*residual.leading_dimension+i];
          norms[1].Add(z.real);norms[1].Add(z.imag);}}
    });
    const auto measured=ZnResidualProbeNorms(s,norms,{static_cast<long double>(n)*width,static_cast<long double>(m)*width});
    residual_norm=std::hypot(residual_norm,measured[1]);
    error_norm=std::hypot(error_norm,local::ZnResidualProbeRoundoff(n,kept,anorm,factors[0],factors[1],measured[0]));
    first+=width;
  }
  // Panels occupy disjoint sample columns, hence their norm/error envelopes
  // combine in quadrature. Include the final extended-precision aggregation.
  const auto aggregation=1+local::ZnResidualProbeGamma(8*static_cast<long double>(samples/capacity+1)+32,
      std::numeric_limits<long double>::epsilon()/2);
  ZnResidualProbeResult result;result.samples=samples;result.seed=seed;
  result.rms=residual_norm/std::sqrt(static_cast<long double>(samples))*aggregation;
  result.roundoff_rms=error_norm/std::sqrt(static_cast<long double>(samples))*aggregation;
  const double elapsed=MPI_Wtime()-started;
  if(MPI_Allreduce(&elapsed,&result.seconds,1,MPI_DOUBLE,MPI_MAX,comm)!=MPI_SUCCESS)
    throw local::InternalFault("residual probe timing reduction failed");
  return result;
}
} // namespace sam::platform::experimental
