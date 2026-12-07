#pragma once
#include "symmetry/zn_boundary_certificate.h"
#include "symmetry/zn_boundary_cluster_certificate.h"
#include "symmetry/distributed/zn_boundary_products.h"

namespace sam::platform::experimental {
// The evidence and both packed reduction buffers coexist with sector kernels.
inline Size ZnBoundaryMetadataBytes(Size sectors) {
  return local::CheckedMultiply({sectors,sizeof(local::ZnBoundarySectorEvidence)+14*sizeof(long double)});
}
inline bool ReadZnBoundaryCertificateEnabled(MPI_Comm comm,bool ordered_retry=false) {
  int enabled=0;
  OwnerPhase(comm,[&]{if(const auto* value=std::getenv("SAM_ZN_BOUNDARY_CERT")){
    const std::string text(value);
    if(text!="0"&&text!="1")throw std::invalid_argument("SAM_ZN_BOUNDARY_CERT must be0or1");
    enabled=text=="1";
  }});
  int low=0,high=0;
  MPI_Allreduce(&enabled,&low,1,MPI_INT,MPI_MIN,comm);
  MPI_Allreduce(&enabled,&high,1,MPI_INT,MPI_MAX,comm);
  if(low!=high)throw std::invalid_argument("boundary certificate switch differs across ranks");
  // Ordered retries use the regular cutoff and residual tests. An unresolved
  // cutoff exhausts the random ladder and is refused before a full retry.
  return enabled!=0&&!ordered_retry;
}
inline void RequireZnBoundaryFactorGeometry(const NativeGemmMatrixView& a,const NativeSvdResult& factors) {
  const Size prefix=factors.u.shape[1];
  if(!prefix||factors.vh.shape[0]!=prefix||factors.singular_values.size()<prefix||
     factors.u.shape[0]!=a.shape[0]||factors.vh.shape[1]!=a.shape[1])
    throw std::invalid_argument("boundary certificate factor geometry differs");
}
inline double MeasureZnBoundaryPrefixTail(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,const NativeSvdResult& factors,long double weight,
    std::uint64_t seed,double delta) {
  OwnerPhase(s.borrowed_communicator(),[&]{
    RequireZnBoundaryFactorGeometry(a,factors);
    if(!std::isfinite(weight)||weight<0)throw std::invalid_argument("invalid boundary input weight");
    for(const auto* view:{&a,&factors.u,&factors.vh})
      if(view->origin!=std::array<Size,2>{0,0}||view->shape!=view->global_shape||view->tile!=a.tile)
        throw std::invalid_argument("boundary certificate requires full matching views");
    double previous=std::numeric_limits<double>::infinity();
    for(Size j=0;j<factors.u.shape[1];++j){
      const double sigma=factors.singular_values[j];
      if(!std::isfinite(sigma)||sigma<0||sigma>previous)
        throw local::NumericalFailure("invalid boundary prefix spectrum");
      previous=sigma;
    }
    // A and U are checked by the probe's existing GEMM boundaries. Vh is not
    // used by that probe, so validate its local storage before reading it.
    const auto& vh=factors.vh;
    if(vh.grid_identity!=s.grid_identity()||!vh.lifetime||!vh.lease||
       !vh.lease->BelongsTo(s.ledger()))
      throw std::invalid_argument("boundary right factor session or storage lease differs");
    if(local::CheckedMultiply({vh.storage_elements,sizeof(ScalapackComplex128)})>vh.lease->bytes())
      throw std::invalid_argument("boundary right factor exceeds storage reservation");
    const auto layout=s.LocalLayout(vh.global_shape,vh.tile);
    if(vh.leading_dimension<layout.leading_dimension||
       vh.leading_dimension>static_cast<Size>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("boundary right factor leading dimension is invalid");
    const Size required=layout.local_elements?
        local::CheckedMultiply({vh.leading_dimension,layout.local_columns}):0;
    if(vh.storage_elements<required||(vh.storage_elements&&!vh.data)||
       (vh.data&&reinterpret_cast<std::uintptr_t>(vh.data)%alignof(ScalapackComplex128)))
      throw std::invalid_argument("boundary right factor local storage is invalid");
    if(!detail::LocalComplexAllFinite(vh.data,layout.local_rows,layout.local_columns,
                                    vh.leading_dimension))
      throw local::NumericalFailure("nonfinite boundary right factor");
  });
  return ProjectionResidualBound(s,a,factors.u,weight,seed,32,2,delta);
}
inline local::ZnBoundarySectorEvidence MeasureZnBoundarySector(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,const NativeSvdResult& factors,long double weight,
    std::uint64_t seed,Size panel=32,double tail_delta=1e-12,
    std::optional<double> measured_tail=std::nullopt) {
  using Op=NativeGemmOperation;
  const auto comm=s.borrowed_communicator();const Size prefix=factors.u.shape[1];
  std::vector<double> sigma;std::optional<local::MemoryReservation> lease;
  OwnerPhase(comm,[&]{
    RequireZnBoundaryFactorGeometry(a,factors);
    if(measured_tail&&(!std::isfinite(*measured_tail)||*measured_tail<0))
      throw local::NumericalFailure("invalid reused boundary tail");
    lease.emplace(s.ledger()->ReserveWorkspace(local::CheckedMultiply({prefix,sizeof(double)})));
    sigma.assign(factors.singular_values.begin(),factors.singular_values.begin()+prefix);
  });
  local::ZnBoundarySectorEvidence out;
  boundary::OperandNorms norms(s);
  double previous=MPI_Wtime();
  const auto mark=[&](const char* name){
    const auto now=MPI_Wtime();
    if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_boundary_stage] name=%s seconds=%.9g prefix=%zu panel=%zu\n",name,now-previous,prefix,panel);std::fflush(stderr);
    }
    previous=now;
  };
  {
    const auto product=boundary::ControlledProduct(s,a,Op::kNoTranspose,factors.vh,Op::kConjugateTranspose,panel,nullptr,&norms);
    out.left_residual=boundary::ResidualUpper(s,product,factors.u,sigma,false,&norms);
  }
  mark("left_residual");
  {
    const auto product=boundary::ControlledProduct(s,a,Op::kConjugateTranspose,factors.u,Op::kNoTranspose,panel,nullptr,&norms);
    out.right_residual=boundary::ResidualUpper(s,product,factors.vh,sigma,true,&norms);
  }
  mark("right_residual");
  {
    const auto product=boundary::ControlledProduct(s,factors.u,Op::kConjugateTranspose,factors.u,Op::kNoTranspose,panel,&sigma,&norms);
    const auto gram=boundary::GramUpper(s,product,sigma);
    out.left_gram=gram.unweighted;out.left_weighted_gram=gram.weighted;
  }
  mark("left_gram");
  {
    const auto product=boundary::ControlledProduct(s,factors.vh,Op::kNoTranspose,factors.vh,Op::kConjugateTranspose,panel,&sigma,&norms);
    const auto gram=boundary::GramUpper(s,product,sigma);
    out.right_gram=gram.unweighted;out.right_weighted_gram=gram.weighted;
  }
  mark("right_gram");
  if(out.left_gram>=1||out.right_gram>=1){out.tail_upper=std::sqrt(weight);return out;}
  // Independent after-prefix complement check, using exactly the existing
  // 32-probe, p2 Gaussian/floating diagnostic model. With Pu the exact
  // projector onto range(U), (I-UU*)^2 A has two orthogonal output components:
  // (I-Pu)A and Ubar(I-U*U)^2 Ubar*A. Its norm upper-bounds the complement
  // required by the scalar certificate even when U is not exactly orthogonal.
  // This does NOT turn the old floating probe into an interval enclosure.
  out.tail_upper=measured_tail?*measured_tail:
      ProjectionResidualBound(s,a,factors.u,weight,seed,32,2,tail_delta);
  if(!measured_tail)mark("independent_prefix_tail");
  return out;
}
inline bool AcceptZnBoundaryCertificate(const ScalapackNativeGemm& s,
    const std::vector<local::ZnBoundarySectorEvidence>& evidence,double lowest,double highest,
    long double kept_weight,double distance_limit,double begin,double& seconds,double& distance_bound,
    const std::vector<std::vector<double>>* spectra=nullptr,
    const std::vector<Size>* retained=nullptr,bool* unresolved_prefix_tail=nullptr) {
  auto certificate=local::CheckZnBoundaryCertificate(evidence,lowest,highest,kept_weight,distance_limit);
  if(!certificate.accepted&&spectra&&retained){
    OwnerPhase(s.borrowed_communicator(),[&]{
      Size count=0;for(const auto k:*retained)count=local::CheckedAdd({count,k});
      auto lease=s.ledger()->ReserveWorkspace(local::CheckedMultiply({count,sizeof(double)}));
      certificate=local::CheckZnBoundaryClusterCertificate(evidence,*spectra,*retained,kept_weight,distance_limit);
    });
  }
  const double elapsed=MPI_Wtime()-begin;
  double maximum=0;
  if(MPI_Allreduce(&elapsed,&maximum,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("Zn boundary certificate timing agreement failed");
  seconds+=maximum;
  if(!s.logical_rank()){
    std::fprintf(stderr,"[sam.zn_boundary_certificate] accepted=%d eta=%.18Lg epsilon=%.18Lg output_correction=%.18Lg distance_bound=%.18Lg limit=%.9g seconds=%.9g reason=%s model=fp64_blas_gaussian_diagnostic_not_interval\n",
        int(certificate.accepted),certificate.eta,certificate.epsilon,certificate.output_correction,
        certificate.distance_bound,distance_limit,maximum,certificate.reason);
    std::fflush(stderr);
    long double tail=0;for(const auto& e:evidence)tail=std::max(tail,e.tail_upper);
    std::fprintf(stderr,"[sam.zn_boundary_decision] gap=%.18Lg required_gap=%.18Lg tail_upper=%.18Lg strong_rank=%zu ambiguous_retained_rank=%zu ambiguous_weight=%.18Lg strong_gap=%.18Lg accepted=%d distance_bound=%.18Lg limit=%.9g\n",
        static_cast<long double>(lowest)-highest,2*certificate.epsilon,tail,
        certificate.certified_strong_rank,certificate.ambiguous_retained_rank,
        certificate.ambiguous_weight,certificate.strong_gap,int(certificate.accepted),certificate.distance_bound,distance_limit);
    std::fflush(stderr);
  }
  if(unresolved_prefix_tail)*unresolved_prefix_tail=certificate.reason==local::kZnUnresolvedPrefixTail;
  if(certificate.accepted)distance_bound=double(certificate.distance_bound);
  return certificate.accepted;
}
} // namespace sam::platform::experimental
