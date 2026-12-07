#pragma once
// Fused evidence for matching proof prefixes; retained factors are unchanged.
#include "symmetry/distributed/zn_boundary_certification.h"
#include "symmetry/zn_prefix_transport_bound.h"
#include <array>
#include <optional>

namespace sam::platform::experimental::prefix_measurement {
namespace ex=sam::platform::experimental;
namespace boundary=ex::boundary;
namespace transport=sam::local::prefix_transport;
using sam::platform::NativeGemmMatrixView;
using sam::platform::NativeGemmOperation;
using sam::platform::NativeSvdResult;
using sam::platform::ScalapackNativeGemm;
using Size=std::size_t;

// Audit quantities are exposed so native controls can compare full_upper with
// the original ResidualUpper on the SAME Product, and compare subset measured
// residuals against independent dense/column residuals. They are not acceptance
// decisions and do not replace the original product/rounding error envelopes.
struct ResidualAudit {
  std::array<Size,2> prefixes{};
  long double full_sum_squares=0,full_measured=0;
  std::array<long double,2> subset_sum_squares{},subset_measured{};
  long double product_error=0,weighted_reference_norm_upper=0,full_allowance=0;
  long double full_upper=0;
  std::array<long double,2> subset_upper{};
  Size original_scalar_reduction_calls=0,additional_subset_reduction_calls=0;
};
struct PrefixEvidence {
  Size h=0;
  local::ZnBoundarySectorEvidence evidence;
  bool usable=false;
  transport::Status transport_status=transport::Status::kInvalidEvidence;
  long double sigma_next=0;
};
struct Result {
  Size retained=0,materialized_prefix=0;
  local::ZnBoundarySectorEvidence full;
  PrefixEvidence quarter,half;
  ResidualAudit left,right;
  long double matrix_norm_upper=0;
  Size norm_scans_before_transport=0,norm_scans_after_transport=0;
  Size additional_subset_reduction_calls=0;
  Size controlled_product_calls=0,original_tail_probe_calls=0;
  bool norm_upper_reused=false,measured_tail_reused=false;
};

inline std::array<Size,2> Prefixes(Size p,Size retained){
  if(!p||retained>p)throw std::invalid_argument("invalid boundary proof-prefix geometry");
  const Size remaining=p-retained;
  const Size quarter=local::CheckedAdd({retained,remaining/4+(remaining%4!=0)});
  const Size half=local::CheckedAdd({retained,remaining/2+(remaining%2!=0)});
  return {std::max<Size>(1,quarter),std::max<Size>(1,half)};
}

// Same preconditions as boundary::ResidualUpper: a validated Product and a
// full, matching reference view, with sigma covering every product column.
// Measure() below establishes these collectively before constructing products.
// This helper is intentionally exposed for SAME-product native comparisons.
// The full scan, count=1 reduction, weighted norm, and allowance retain their
// original order and expressions. Two subset accumulators add exactly ONE
// count=2 owner reduction; no transpose/GEMM/probe is added to the original path.
inline ResidualAudit ResidualUpperPrefixes(const ScalapackNativeGemm& s,const boundary::Product& p,
    const NativeGemmMatrixView& reference,const std::vector<double>& sigma,bool adjoint,
    std::array<Size,2> prefixes,boundary::OperandNorms* norms=nullptr){
  if(!prefixes[0]||!prefixes[1]||prefixes[0]>p.value.shape[1]||prefixes[1]>p.value.shape[1]||
      sigma.size()!=p.value.shape[1])
    throw std::invalid_argument("invalid residual subset extents");
  auto f=reference;
  NativeGemmMatrixView transposed;
  if(adjoint){
    const Size k=reference.shape[0];auto identity=ex::AllocateCollective(s,{k,k},reference.tile);
    const auto il=s.LocalLayout(identity.global_shape,identity.tile);
    for(Size j=0;j<il.local_columns;++j)for(Size i=0;i<il.local_rows;++i){
      const auto r=ex::GlobalIndex(i,il.process_row,s.grid()[0],identity.tile),c=ex::GlobalIndex(j,il.process_column,s.grid()[1],identity.tile);
      identity.data[j*identity.leading_dimension+i]={r==c?1.:0.,0.};
    }
    transposed=ex::AllocateCollective(s,{reference.shape[1],k},reference.tile);
    s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,
        {1,0},reference,identity,{0,0},transposed);f=transposed;
  }
  const auto l=s.LocalLayout(p.value.global_shape,p.value.tile);long double sum=0,total=0;
  long double subset_sum[2]{},subset_total[2]{};
  for(Size j=0;j<l.local_columns;++j)for(Size i=0;i<l.local_rows;++i){
    const auto col=ex::GlobalIndex(j,l.process_column,s.grid()[1],p.value.tile);
    const auto x=p.value.data[j*p.value.leading_dimension+i],y=f.data[j*f.leading_dimension+i];
    const long double re=static_cast<long double>(x.real)-static_cast<long double>(y.real)*sigma.at(col);
    const long double im=static_cast<long double>(x.imag)-static_cast<long double>(y.imag)*sigma.at(col);
    sum+=re*re+im*im;
    if(col<prefixes[0])subset_sum[0]+=re*re+im*im;
    if(col<prefixes[1])subset_sum[1]+=re*re+im*im;
  }
  if(MPI_Allreduce(&sum,&total,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("full residual owner reduction failed");
  if(MPI_Allreduce(subset_sum,subset_total,2,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator())!=MPI_SUCCESS)
    throw local::InternalFault("prefix residual owner reduction failed");
  const long double measured=std::sqrt(total),weighted=norms?norms->Get(reference,&sigma,adjoint):boundary::NormUpper(s,reference,&sigma,adjoint);
  const long double count=8*static_cast<long double>(p.value.shape[0])*p.value.shape[1]+s.logical_size()+32;
  const auto allowance=boundary::Gamma(count,std::numeric_limits<long double>::epsilon()/2)*(measured+weighted)+
      8*std::numeric_limits<double>::epsilon()*weighted;
  const auto full_upper=measured+p.error+allowance;
  if(!std::isfinite(full_upper))throw std::runtime_error("nonfinite two-sided residual");
  ResidualAudit out;out.prefixes=prefixes;out.full_sum_squares=total;out.full_measured=measured;
  out.product_error=p.error;out.weighted_reference_norm_upper=weighted;out.full_allowance=allowance;
  out.full_upper=full_upper;out.original_scalar_reduction_calls=1;out.additional_subset_reduction_calls=1;
  for(Size variant=0;variant<2;++variant){
    // For h=p use the original count=1 result exactly, even if the MPI
    // implementation chose a different reduction tree for the two subsets.
    const bool full=prefixes[variant]==p.value.shape[1];
    out.subset_sum_squares[variant]=full?total:subset_total[variant];
    out.subset_measured[variant]=full?measured:std::sqrt(subset_total[variant]);
    out.subset_upper[variant]=full?full_upper:out.subset_measured[variant]+p.error+allowance;
    if(!std::isfinite(out.subset_upper[variant])||out.subset_upper[variant]<0)
      throw std::runtime_error("nonfinite prefix two-sided residual");
  }
  return out;
}

// This adapter is the sole tail-transport call site. A mathematically reviewed
// tighter helper can replace TransportPolar without changing products/scans.
// Same-candidate unilateral full-tail provenance is the caller's obligation;
// the original Gaussian prefix probe supplies that conditional model.
inline transport::Result TransportTail(const local::ZnBoundarySectorEvidence& full,
    long double sigma_next,long double matrix_norm_upper,bool same_prefix){
  const transport::FullPrefixEvidence fields{full.left_residual,full.right_residual,
    full.left_gram,full.right_gram,full.left_weighted_gram,full.right_weighted_gram,full.tail_upper};
  return transport::TransportPolar(fields,sigma_next,matrix_norm_upper,
    same_prefix?transport::PrefixExtent::kFull:transport::PrefixExtent::kCropped,
    transport::FullTailModel::kExactLeftComplementSameCandidate);
}

// If supplied, measured_tail must be the original full-p unilateral bound for
// these SAME immutable A/U_p factors (the production Gaussian prefix probe
// satisfies the conditional model). A cropped or bilateral-only tail is not
// a valid substitute. This function adds no new random event for shorter h.
inline Result Measure(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    const NativeSvdResult& factors,long double weight,Size retained,std::uint64_t seed,
    Size panel=32,double tail_delta=1e-12,std::optional<double> measured_tail=std::nullopt){
  using Op=NativeGemmOperation;const auto comm=s.borrowed_communicator();const Size prefix=factors.u.shape[1];
  std::vector<double> sigma;std::optional<local::MemoryReservation> lease;std::array<Size,2> h{};Result out;
  // Fold all new local metadata checks into the original allocation phase.
  // Empty sectors keep their caller's existing skip semantics; this entry
  // requires the same nonempty geometry as MeasureZnBoundarySector.
  ex::OwnerPhase(comm,[&]{
    ex::RequireZnBoundaryFactorGeometry(a,factors);
    if(!a.shape[0]||!a.shape[1]||!panel||!std::isfinite(weight)||weight<0)
      throw std::invalid_argument("invalid prefix measurement matrix, panel or weight");
    if(measured_tail&&(!std::isfinite(*measured_tail)||*measured_tail<0))
      throw local::NumericalFailure("invalid reused boundary tail");
    if(!measured_tail&&(!(tail_delta>0&&tail_delta<1)||!std::isfinite(tail_delta)))
      throw std::invalid_argument("invalid prefix measurement tail failure budget");
    h=Prefixes(prefix,retained);
    for(const auto* view:{&a,&factors.u,&factors.vh}){
      if(view->origin!=std::array<Size,2>{0,0}||view->shape!=view->global_shape||view->tile!=a.tile||
          view->grid_identity!=s.grid_identity()||!view->lifetime||!view->lease||!view->lease->BelongsTo(s.ledger()))
        throw std::invalid_argument("prefix measurement requires full same-session matching views");
      const auto layout=s.LocalLayout(view->global_shape,view->tile);
      const Size required=layout.local_elements?local::CheckedMultiply({view->leading_dimension,layout.local_columns}):0;
      if(view->leading_dimension<layout.leading_dimension||view->leading_dimension>Size(std::numeric_limits<int>::max())||
          view->storage_elements<required||(view->storage_elements&&!view->data)||
          local::CheckedMultiply({view->storage_elements,sizeof(sam::platform::ScalapackComplex128)})>view->lease->bytes())
        throw std::invalid_argument("prefix measurement view exceeds its admitted storage");
    }
    lease.emplace(s.ledger()->ReserveWorkspace(local::CheckedMultiply({prefix,sizeof(double)})));
    sigma.assign(factors.singular_values.begin(),factors.singular_values.begin()+prefix);
    double previous=std::numeric_limits<double>::infinity();
    for(const double value:sigma){
      if(!std::isfinite(value)||value<0||value>previous)
        throw local::NumericalFailure("invalid prefix measurement spectrum");
      previous=value;
    }
    out.retained=retained;out.materialized_prefix=prefix;out.quarter.h=h[0];out.half.h=h[1];
    out.measured_tail_reused=measured_tail.has_value();
  });
  boundary::OperandNorms norms(s);double previous=MPI_Wtime();
  const auto mark=[&](const char* name){const auto now=MPI_Wtime();
    if(!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
      std::fprintf(stderr,"[sam.zn_boundary_prefix_stage] name=%s seconds=%.9g prefix=%zu quarter=%zu half=%zu panel=%zu\n",
        name,now-previous,prefix,h[0],h[1],panel);std::fflush(stderr);
    }
    previous=now;
  };
  {
    const auto product=boundary::ControlledProduct(s,a,Op::kNoTranspose,factors.vh,Op::kConjugateTranspose,panel,nullptr,&norms);
    ++out.controlled_product_calls;
    out.left=ResidualUpperPrefixes(s,product,factors.u,sigma,false,h,&norms);
    out.full.left_residual=out.left.full_upper;
  }
  mark("left_residual");
  {
    const auto product=boundary::ControlledProduct(s,a,Op::kConjugateTranspose,factors.u,Op::kNoTranspose,panel,nullptr,&norms);
    ++out.controlled_product_calls;
    out.right=ResidualUpperPrefixes(s,product,factors.vh,sigma,true,h,&norms);
    out.full.right_residual=out.right.full_upper;
  }
  mark("right_residual");
  {
    const auto product=boundary::ControlledProduct(s,factors.u,Op::kConjugateTranspose,factors.u,Op::kNoTranspose,panel,&sigma,&norms);
    ++out.controlled_product_calls;
    const auto gram=boundary::GramUpper(s,product,sigma);
    out.full.left_gram=gram.unweighted;out.full.left_weighted_gram=gram.weighted;
  }
  mark("left_gram");
  {
    const auto product=boundary::ControlledProduct(s,factors.vh,Op::kNoTranspose,factors.vh,Op::kConjugateTranspose,panel,&sigma,&norms);
    ++out.controlled_product_calls;
    const auto gram=boundary::GramUpper(s,product,sigma);
    out.full.right_gram=gram.unweighted;out.full.right_weighted_gram=gram.weighted;
  }
  mark("right_gram");
  out.additional_subset_reduction_calls=out.left.additional_subset_reduction_calls+out.right.additional_subset_reduction_calls;
  PrefixEvidence* variants[]{&out.quarter,&out.half};
  for(Size variant=0;variant<2;++variant){auto& target=*variants[variant];target.evidence=out.full;
    target.evidence.left_residual=out.left.subset_upper[variant];target.evidence.right_residual=out.right.subset_upper[variant];
    // Unusable evidence is deliberately fail-closed if a caller ignores flags.
    target.evidence.tail_upper=std::numeric_limits<long double>::infinity();
  }
  if(out.full.left_gram>=1||out.full.right_gram>=1){
    // Preserve the original full-prefix refusal record exactly. This is NOT
    // used as a transported norm bound or as usable shorter-prefix evidence.
    out.full.tail_upper=std::sqrt(weight);
    for(auto* variant:variants)variant->transport_status=transport::Status::kNonorthogonalPrefix;
    return out;
  }
  out.full.tail_upper=measured_tail?*measured_tail:
      ex::ProjectionResidualBound(s,a,factors.u,weight,seed,32,2,tail_delta);
  if(!measured_tail){out.original_tail_probe_calls=1;mark("independent_prefix_tail");}
  if(!std::isfinite(out.full.tail_upper)||out.full.tail_upper<0)
    throw local::NumericalFailure("nonfinite full prefix tail for transport");
  out.norm_scans_before_transport=norms.scans();
  out.matrix_norm_upper=norms.Get(a);
  out.norm_scans_after_transport=norms.scans();
  out.norm_upper_reused=out.norm_scans_before_transport==out.norm_scans_after_transport;
  if(!out.norm_upper_reused)throw local::InternalFault("prefix transport unexpectedly rescanned the immutable input norm");
  for(auto* variant:variants){const bool same=variant->h==prefix;
    variant->sigma_next=same?0:sigma.at(variant->h);
    const auto tail=TransportTail(out.full,variant->sigma_next,out.matrix_norm_upper,same);
    variant->usable=tail.usable;variant->transport_status=tail.status;
    if(tail.usable)variant->evidence.tail_upper=tail.tail_upper;
  }
  mark("prefix_tail_transport");return out;
}
} // namespace sam::platform::experimental::prefix_measurement
