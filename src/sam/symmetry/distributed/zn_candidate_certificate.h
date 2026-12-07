#pragma once
// Isolated replacement for platform/zn_candidate_certificate.h. Install only
// in a separately frozen development build; do not include both definitions.
#include "symmetry/distributed/zn_probe_acceptance.h"
#include "symmetry/distributed/zn_boundary_prefix_measurement.h"

namespace sam::platform::experimental {
struct ZnCandidateBoundaryResult {
  bool accepted=false,unresolved_prefix_tail=false;
  double distance_bound=std::numeric_limits<double>::infinity(),seconds=0;
};
namespace candidate_prefix {
// One failure slot precedes n records. Each record contains a unique-owner
// count, materialized p, seven full fields, then (usable,h,seven fields) twice.
inline constexpr Size stride=27,full_offset=2,variant_offset=9,variant_stride=9;
inline long double EncodeSize(Size value){
  const auto encoded=static_cast<long double>(value);
  const auto exclusive=std::ldexp(1.L,std::numeric_limits<Size>::digits);
  if(!std::isfinite(encoded)||encoded<0||encoded>=exclusive||
      static_cast<Size>(encoded)!=value)
    throw std::invalid_argument("proof prefix is not exactly representable in metadata");
  return encoded;
}
inline Size DecodeSize(long double value){
  const auto exclusive=std::ldexp(1.L,std::numeric_limits<Size>::digits);
  if(!std::isfinite(value)||value<0||value>=exclusive||std::floor(value)!=value)
    throw std::invalid_argument("invalid integer proof-prefix metadata");
  const auto decoded=static_cast<Size>(value);
  if(static_cast<long double>(decoded)!=value)
    throw std::invalid_argument("inexact integer proof-prefix metadata");
  return decoded;
}
inline void Pack(const local::ZnBoundarySectorEvidence& e,long double* values){
  const long double fields[]{e.left_residual,e.right_residual,e.left_gram,e.right_gram,
      e.left_weighted_gram,e.right_weighted_gram,e.tail_upper};
  std::copy(fields,fields+7,values);
}
inline local::ZnBoundarySectorEvidence Unpack(const long double* values){
  for(Size j=0;j<7;++j)if(!std::isfinite(values[j])||values[j]<0)
    throw local::NumericalFailure("nonfinite or negative proof-prefix evidence");
  return {values[0],values[1],values[2],values[3],values[4],values[5],values[6]};
}
} // namespace candidate_prefix

// The retained output, physical eligibility, random domain and full-p probe
// are unchanged. Cropped proofs use deterministic transport of that SAME
// unilateral probe event; trying both h does not spend another random budget.
template<class Owns>
inline ZnCandidateBoundaryResult CheckZnCandidateBoundary(
    const ScalapackNativeGemm& parent,const ScalapackNativeGemm& owner,
    const std::vector<NativeGemmMatrixView>& inputs,const std::vector<PartialSvd>& sectors,
    const std::vector<bool>& complete,const std::vector<std::vector<double>>& spectra,
    const local::ZnTruncationDecision& decision,const local::ZnTruncationConfig& config,
    double distance_limit,Size trial,Owns owns) {
  namespace cp=candidate_prefix;
  namespace pm=sam::platform::experimental::prefix_measurement;
  ZnCandidateBoundaryResult out;
  const auto comm=parent.borrowed_communicator();const Size n=sectors.size();
  const double begin=MPI_Wtime();
  bool eligible=true;
  std::array<std::vector<local::ZnBoundarySectorEvidence>,3> evidence;
  std::vector<long double> packed,agreed;
  std::vector<std::vector<double>> proof_spectra;
  std::optional<local::MemoryReservation> metadata;
  double lowest=std::numeric_limits<double>::infinity(),highest=0;
  Size fields=0;
  OwnerPhase(comm,[&]{
    if(!trial||!n||inputs.size()!=n||complete.size()!=n||spectra.size()!=n||
       decision.retained_by_charge.size()!=n||!local::ValidZnSvdDistanceLimit(distance_limit))
      throw std::invalid_argument("invalid same-chi candidate certificate input");
    eligible=local::ZnSameChiCertificateEligible(decision,config);
    if(!eligible)return;
    fields=local::CheckedAdd({1,local::CheckedMultiply({n,cp::stride})});
    if(fields>static_cast<Size>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("candidate certificate metadata exceeds MPI count");
    Size spectrum_values=0;
    for(const auto& spectrum:spectra)spectrum_values=local::CheckedAdd({spectrum_values,spectrum.size()});
    const auto bytes=local::CheckedAdd({
        local::CheckedMultiply({Size{2},fields,sizeof(long double)}),
        local::CheckedMultiply({Size{3},n,sizeof(local::ZnBoundarySectorEvidence)}),
        local::CheckedMultiply({n,sizeof(std::vector<double>)}),
        local::CheckedMultiply({spectrum_values,sizeof(double)})});
    metadata.emplace(parent.ledger()->ReserveWorkspace(bytes));
    for(auto& variant:evidence)variant.resize(n);
    packed.assign(fields,0);agreed.resize(fields);proof_spectra.resize(n);
    for(Size q=0;q<n;++q){
      // Reserve once: growing quarter to half cannot transiently duplicate
      // spectrum storage. All added heap allocations are inside this lease.
      proof_spectra[q].reserve(spectra[q].size());
      const auto k=decision.retained_by_charge[q];
      if(k>spectra[q].size())throw std::invalid_argument("candidate prefix does not contain retained factors");
      if(k)lowest=std::min(lowest,spectra[q][k-1]);
      if(k<spectra[q].size())highest=std::max(highest,spectra[q][k]);
      if(!owns(q))continue;
      const bool nonempty=inputs[q].shape[0]&&inputs[q].shape[1];
      Size p=0;std::array<Size,2> h{};
      if(nonempty){
        const auto& factors=sectors[q].factors;
        RequireZnBoundaryFactorGeometry(inputs[q],factors);p=factors.u.shape[1];
        if(k>p||p>spectra[q].size()||
            !std::equal(spectra[q].begin(),spectra[q].begin()+p,factors.singular_values.begin()))
          throw std::invalid_argument("proof spectrum differs from materialized candidate prefix");
        h=pm::Prefixes(p,k);
      }else if(k||!spectra[q].empty()){
        throw std::invalid_argument("empty sector has a nonempty proof spectrum or retained output");
      }
      // Validate conversions on every owner member before any owner kernel.
      const auto p_value=cp::EncodeSize(p),quarter=cp::EncodeSize(h[0]),half=cp::EncodeSize(h[1]);
      if(!owner.logical_rank()){
        auto* v=packed.data()+1+cp::stride*q;v[0]=1;v[1]=p_value;
        v[cp::variant_offset]=nonempty?0:1;v[cp::variant_offset+1]=quarter;
        v[cp::variant_offset+cp::variant_stride]=nonempty?0:1;
        v[cp::variant_offset+cp::variant_stride+1]=half;
      }
    }
  });
  if(!eligible)return out;
  const auto domain=NextZnProbeDomain(parent);
  const double delta=.5e-12/(static_cast<double>(trial)*(static_cast<double>(trial)+1));
  const char* proof_method="full";
  const auto finish_trace=[&]{
    const double elapsed=MPI_Wtime()-begin;
    if(MPI_Allreduce(&elapsed,&out.seconds,1,MPI_DOUBLE,MPI_MAX,comm)!=MPI_SUCCESS)
      throw local::InternalFault("candidate certificate timing agreement failed");
    if(!parent.logical_rank()){
      std::fprintf(stderr,"[sam.zn_same_chi_certificate] trial=%zu accepted=%d distance_bound=%.17g limit=%.9g seconds=%.9g prefix_tail=%d delta=%.17g proof_method=%s\n",
          trial,int(out.accepted),out.distance_bound,distance_limit,out.seconds,int(out.unresolved_prefix_tail),delta,proof_method);
      std::fflush(stderr);
    }
  };
  int tail_failed=0;
  try{
    for(Size q=0;q<n;++q)if(owns(q)&&inputs[q].shape[0]&&inputs[q].shape[1]){
      const double tail_begin=MPI_Wtime();
      const auto tail=MeasureZnBoundaryPrefixTail(owner,inputs[q],sectors[q].factors,
          sectors[q].total_weight,ZnResidualProbeSeed(domain,trial,q),delta/static_cast<double>(n));
      if(!owner.logical_rank()){
        packed[1+cp::stride*q+cp::full_offset+6]=tail;
        if(std::getenv("SAM_ZN_PARTIAL_TRACE")){
          std::fprintf(stderr,"[sam.zn_boundary_stage] name=independent_prefix_tail seconds=%.9g prefix=%zu panel=32\n",
              MPI_Wtime()-tail_begin,sectors[q].factors.u.shape[1]);std::fflush(stderr);
        }
      }
    }
  }catch(const std::exception& e){
    std::fprintf(stderr,"CANDIDATE_TAIL_FAILURE %s\n",e.what());tail_failed=1;
  }
  packed[0]=tail_failed;
  if(MPI_Allreduce(packed.data(),agreed.data(),static_cast<int>(fields),MPI_LONG_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)
    throw local::InternalFault("candidate tail aggregation failed");
  if(agreed[0]!=0)throw local::NumericalFailure("collective candidate tail measurement failed");
  long double largest_tail=0;
  OwnerPhase(comm,[&]{
    for(Size q=0;q<n;++q){
      const auto* v=agreed.data()+1+cp::stride*q;
      if(v[0]!=1)throw local::InternalFault("candidate sector must have exactly one contributing owner root");
      const auto p=cp::DecodeSize(v[1]),k=decision.retained_by_charge[q];
      if(p>spectra[q].size()||k>p)throw std::invalid_argument("invalid agreed materialized prefix");
      const auto expected=p?pm::Prefixes(p,k):std::array<Size,2>{};
      if(owns(q)){
        const auto local_p=inputs[q].shape[0]&&inputs[q].shape[1]?sectors[q].factors.u.shape[1]:0;
        if(local_p!=p)throw std::invalid_argument("materialized prefix differs between owner members");
      }
      for(Size variant=0;variant<2;++variant){
        const auto h=cp::DecodeSize(v[cp::variant_offset+cp::variant_stride*variant+1]);
        if(h!=expected[variant]||h>p||h<k||(p&&!h)||(!p&&(!spectra[q].empty()||h)))
          throw std::invalid_argument("invalid agreed proof-prefix geometry");
      }
      evidence[0][q].tail_upper=v[cp::full_offset+6];
      if(!std::isfinite(evidence[0][q].tail_upper)||evidence[0][q].tail_upper<0)
        throw local::NumericalFailure("nonfinite candidate prefix tail");
      largest_tail=std::max(largest_tail,evidence[0][q].tail_upper);
    }
  });
  if(local::ZnPrefixTailPrecludesCertificate(largest_tail,lowest)){
    out.unresolved_prefix_tail=true;proof_method="full_tail_precheck";
    if(!parent.logical_rank()){
      std::fprintf(stderr,"[sam.zn_boundary_precheck] trial=%zu accepted=0 full_certificate=0 reason=unresolved_prefix_tail tail_upper=%.18Lg lowest=%.17g\n",
          trial,largest_tail,lowest);std::fflush(stderr);
    }
    finish_trace();return out;
  }
  packed[0]=0;
  int failed=0;
  try{
    for(Size q=0;q<n;++q)if(owns(q)&&inputs[q].shape[0]&&inputs[q].shape[1]){
      const auto measured=pm::Measure(owner,inputs[q],sectors[q].factors,sectors[q].total_weight,
          decision.retained_by_charge[q],ZnResidualProbeSeed(domain,trial,q),32,
          delta/static_cast<double>(n),static_cast<double>(evidence[0][q].tail_upper));
      // Prevalidated extents and preallocated scalar slots make packing
      // nonthrowing on the root; no rank-local allocation precedes a kernel.
      if(!owner.logical_rank()){
        auto* v=packed.data()+1+cp::stride*q;cp::Pack(measured.full,v+cp::full_offset);
        const pm::PrefixEvidence* variants[]{&measured.quarter,&measured.half};
        for(Size variant=0;variant<2;++variant){
          auto* target=v+cp::variant_offset+cp::variant_stride*variant;
          target[0]=variants[variant]->usable?1:0;
          if(variants[variant]->usable)cp::Pack(variants[variant]->evidence,target+2);
        }
      }
    }
  }catch(const std::exception& e){
    std::fprintf(stderr,"CANDIDATE_CERTIFICATE_FAILURE %s\n",e.what());failed=1;
  }
  // Include nonroot failures and both variants in the same metadata reduction.
  packed[0]=failed;
  if(MPI_Allreduce(packed.data(),agreed.data(),static_cast<int>(fields),MPI_LONG_DOUBLE,MPI_SUM,comm)!=MPI_SUCCESS)
    throw local::InternalFault("candidate certificate aggregation failed");
  if(agreed[0]!=0)throw local::NumericalFailure("collective same-chi candidate measurement failed");
  std::array<bool,2> usable{true,true};
  OwnerPhase(comm,[&]{
    for(Size q=0;q<n;++q){const auto* v=agreed.data()+1+cp::stride*q;
      evidence[0][q]=cp::Unpack(v+cp::full_offset);
      for(Size variant=0;variant<2;++variant){const auto* target=v+cp::variant_offset+cp::variant_stride*variant;
        if(target[0]!=0&&target[0]!=1)throw local::InternalFault("invalid proof-prefix usability agreement");
        usable[variant]=usable[variant]&&target[0]==1;
        if(target[0]==1)evidence[variant+1][q]=cp::Unpack(target+2);
      }
    }
  });
  const auto trace_proof=[&](Size variant,const char* method,bool available,bool accepted){
    if(!parent.logical_rank()){
      for(Size q=0;q<n;++q){const auto* v=agreed.data()+1+cp::stride*q;
        const auto h=variant?v[cp::variant_offset+cp::variant_stride*(variant-1)+1]:v[1];
        std::fprintf(stderr,"[sam.zn_proof_prefix] trial=%zu proof_method=%s usable=%d accepted=%d q=%zu h=%.0Lf materialized=%.0Lf retained=%zu\n",
            trial,method,int(available),int(accepted),q,h,v[1],decision.retained_by_charge[q]);
      }
      std::fflush(stderr);
    }
  };
  // Accept adds elapsed to seconds. Each attempt receives a fresh local timer;
  // only finish_trace writes the one end-to-end total returned to the caller.
  double attempt_seconds=0;
  out.accepted=AcceptZnBoundaryCertificate(parent,evidence[0],lowest,highest,decision.kept_weight,
      distance_limit,MPI_Wtime(),attempt_seconds,out.distance_bound,&spectra,&decision.retained_by_charge,
      &out.unresolved_prefix_tail);
  trace_proof(0,"full",true,out.accepted);
  const bool original_unresolved=out.unresolved_prefix_tail;
  const char* methods[]{"quarter_polar_transport","half_polar_transport"};
  for(Size variant=0;variant<2&&!out.accepted;++variant){
    if(!usable[variant]){trace_proof(variant+1,methods[variant],false,false);continue;}
    double prefix_lowest=std::numeric_limits<double>::infinity(),prefix_highest=0;
    OwnerPhase(comm,[&]{
      for(Size q=0;q<n;++q){
        const auto h=cp::DecodeSize(agreed[1+cp::stride*q+cp::variant_offset+cp::variant_stride*variant+1]);
        const auto k=decision.retained_by_charge[q];
        proof_spectra[q].assign(spectra[q].begin(),spectra[q].begin()+h);
        if(k)prefix_lowest=std::min(prefix_lowest,proof_spectra[q][k-1]);
        if(k<h)prefix_highest=std::max(prefix_highest,proof_spectra[q][k]);
      }
    });
    bool variant_unresolved=false;attempt_seconds=0;
    out.accepted=AcceptZnBoundaryCertificate(parent,evidence[variant+1],prefix_lowest,prefix_highest,
        decision.kept_weight,distance_limit,MPI_Wtime(),attempt_seconds,out.distance_bound,
        &proof_spectra,&decision.retained_by_charge,&variant_unresolved);
    trace_proof(variant+1,methods[variant],true,out.accepted);
    if(out.accepted){proof_method=methods[variant];out.unresolved_prefix_tail=false;}
  }
  if(!out.accepted)out.unresolved_prefix_tail=original_unresolved;
  finish_trace();return out;
}
} // namespace sam::platform::experimental
