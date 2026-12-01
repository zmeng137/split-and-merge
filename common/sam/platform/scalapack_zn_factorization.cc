#include "platform/scalapack_zn_factorization.h"
#include "benchmark/factor_stage_profile.h"
#include "platform/zn_selective_lapack.h"
#include "platform/sector_parallel/sector_group_runtime_policy.h"
#include "local/zn_partial_effort.h"
#include "platform/mpi_uint64_sequence_agreement.h"
#include "platform/zn_truncation_trace.h"
#include "local/local_errors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <optional>

namespace sam::platform {
namespace {
using S=std::size_t;
using U=std::uint64_t;
void Require(bool ok,const char* why) { if(!ok)throw local::LocalInputError(why); }
void Mpi(int status) {
  if(status!=MPI_SUCCESS)throw local::InternalFault("Zn factorization MPI failed");
}
// Only local work belongs in this phase. The native provider coordinates its
// own collective failures; it is called outside these preparation phases.
template<class F> void Phase(MPI_Comm comm,F action) {
  int category=0,global=0;
  const auto report=[&](int code,const char* why) noexcept {
    category=code;int rank=-1;(void)MPI_Comm_rank(comm,&rank);
    std::fprintf(stderr,"[sam.zn_factorization] member_rank=%d category=%d reason=%.400s\n",rank,code,why);
    std::fflush(stderr);
  };
  try { action(); }
  catch(const std::bad_alloc& e){report(1,e.what());}
  catch(const local::ResourceLimit& e){report(1,e.what());}
  catch(const std::invalid_argument& e){report(2,e.what());}
  catch(const local::NumericalFailure& e){report(3,e.what());}
  catch(const std::exception& e){report(4,e.what());}
  catch(...){report(4,"unknown exception");}
  Mpi(MPI_Allreduce(&category,&global,1,MPI_INT,MPI_MAX,comm));
  if(global==1)throw local::ResourceLimit("Zn factorization memory admission failed on a member");
  if(global==2)throw local::LocalInputError("Zn factorization input or policy rejected on a member");
  if(global==3)throw local::NumericalFailure("Zn factorization returned invalid numerical values");
  if(global)throw local::InternalFault("Zn factorization preparation failed on a member");
}
U Bits(double x) { U bits=0;static_assert(sizeof(bits)==sizeof(x));std::memcpy(&bits,&x,sizeof(x));return bits; }
template<class F> void Agree(MPI_Comm comm,S count,F value) {
  bool equal=false;
  Mpi(detail::AllreduceUint64SequenceAgreement(comm,count,value,&equal));
  Require(equal,"Zn factorization metadata or spectrum differs across members");
}
S Product(S a,S b) { return local::CheckedMultiply({a,b}); }
S Sum(S a,S b) { return local::CheckedAdd({a,b}); }
bool Empty(const NativeGemmMatrixView& v) { return v.shape==std::array<S,2>{0,0}; }
void ValidateInput(const ScalapackNativeGemm& session,const NativeGemmMatrixView& v) {
  if(Empty(v)) {
    Require(v.global_shape==std::array<S,2>{0,0}&&v.origin==std::array<S,2>{0,0}&&
            !v.data&&!v.storage_elements&&!v.leading_dimension&&!v.tile&&
            !v.lifetime&&!v.lease&&!v.grid_identity,"Zn empty sector must be a default native view");
    return;
  }
  Require(v.shape[0]&&v.shape[1]&&v.origin==std::array<S,2>{0,0},
          "Zn nonempty sector requires positive dimensions and zero origin");
  Require(v.tile&&v.grid_identity==session.grid_identity(),"Zn input grid or tile differs from session");
  Require(v.tile<=static_cast<S>(std::numeric_limits<int>::max()),"Zn input tile exceeds LP64");
  Require(v.lifetime&&v.lease&&v.lease->BelongsTo(session.ledger()),"Zn input storage lifetime or lease missing");
  Require(Product(v.storage_elements,sizeof(ScalapackComplex128))<=v.lease->bytes(),"Zn input exceeds ledger reservation");
  for(S d=0;d<2;++d)Require(v.shape[d]<=v.global_shape[d]&&
      v.global_shape[d]<=static_cast<S>(std::numeric_limits<int>::max()),"Zn input shape exceeds native LP64 contract");
  const auto layout=session.LocalLayout(v.global_shape,v.tile);
  Require(v.leading_dimension>=layout.leading_dimension&&
          v.leading_dimension<=static_cast<S>(std::numeric_limits<int>::max()),"Zn input leading dimension invalid");
  const S elements=layout.local_elements?Product(v.leading_dimension,layout.local_columns):0;
  Require(v.storage_elements>=elements&&(!v.storage_elements||v.data),"Zn input local storage missing");
  Require(!v.data||reinterpret_cast<std::uintptr_t>(v.data)%alignof(ScalapackComplex128)==0,
          "Zn input storage is misaligned");
}
U PartialSvdMode() {
  const char* option=std::getenv("SAM_ZN_PARTIAL_SVD");
  return (!option||std::strcmp(option,"0")==0)?0:(std::strcmp(option,"1")==0?1:2);
}
bool HasPartialShape(const std::vector<NativeGemmMatrixView>& inputs,
                     const local::ZnTruncationConfig& cfg){
  // Use noncompact effort for shape admission. The configured solver
  // resolves compact width and resource limits after dispatch.
  return std::any_of(inputs.begin(),inputs.end(),[&](const auto& v){
    const S rank=std::min(v.shape[0],v.shape[1]);
    const auto effort=local::ZnPlanPrefixEffort(cfg.dmax,rank,1,false,cfg.trunc_tol);
    return local::ZnPrefixEffortAdmitted(rank,effort.baseline,effort.cap,effort.extra,cfg.trunc_tol);
  });
}
void CheckNoOverlap(const std::vector<NativeGemmMatrixView>& inputs) {
  for(S q=0;q<inputs.size();++q) {
    const auto& a=inputs[q];if(!a.storage_elements)continue;
    const auto ab=reinterpret_cast<std::uintptr_t>(a.data);
    const S bytes=Product(a.storage_elements,sizeof(ScalapackComplex128));
    Require(bytes<=std::numeric_limits<std::uintptr_t>::max()-ab,"Zn input address range overflow");
    const auto ae=ab+bytes;
    for(S p=0;p<q;++p) {
      const auto& b=inputs[p];if(!b.storage_elements)continue;
      const auto bb=reinterpret_cast<std::uintptr_t>(b.data);
      const auto be=bb+Product(b.storage_elements,sizeof(ScalapackComplex128));
      Require(ae<=bb||be<=ab,"Zn consuming sector inputs must not overlap");
    }
  }
}
// A small perturbation in the full-spectrum solver must not make a new
// decision at an unresolved cut. Each sector's original distributed matrix
// is still intact after the owner path and can be gathered again for ZGESDD.
bool UnresolvedCut(const std::vector<std::vector<double>>& spectra,
                   const std::vector<S>& counts) {
  double low = std::numeric_limits<double>::infinity(), high = -1, largest = 0;
  S full = 0;
  for (S q=0; q<spectra.size(); ++q) {
    const auto& values = spectra[q];
    if (values.empty()) continue;
    largest = std::max(largest,values.front());
    full = std::max(full,values.size());
    if (counts[q]) low = std::min(low,values[counts[q]-1]);
    if (counts[q]<values.size()) high = std::max(high,values[counts[q]]);
  }
  return high>=0 && low-high<=std::max(1e-10*low,
      32*std::numeric_limits<double>::epsilon()*full*largest);
}
#include "platform/zn_owner_svd.inc"
}  // namespace

static local::ZnTruncationConfig TruncationWithClusterPolicy(const local::ZnTruncationConfig& requested){
  auto result=requested;
  try {
    result.cluster_gap_multiplier=local::ParseZnClusterGapMultiplier(
        std::getenv("SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER"),requested.cluster_gap_multiplier);
  } catch(...) {
    // Defer rejection to the existing fixed agreement/collective Phase below.
    // A malformed option on one rank must not strand its peers in agreement.
    result.cluster_gap_multiplier=std::numeric_limits<double>::quiet_NaN();
  }
  return result;
}

static NativeZnSvdResult FactorizeZnImpl(
    const ScalapackNativeGemm& session,
    const std::vector<NativeGemmMatrixView>& inputs,
    const local::ZnTruncationConfig& requested,S workspace_limit,
    bool normalize,NativeWideSvdRoute wide_route,bool retain_complete_spectra,
    detail::NativeZnFactorPlacement* placement,detail::NativeZnSectorExecutionContext* context) {
  const auto config=TruncationWithClusterPolicy(requested);
  const auto comm=session.borrowed_communicator();
  const S n=inputs.size();
  const char* owner_option=std::getenv("SAM_ZN_OWNER_SVD");
  const U owner_mode=(!owner_option||std::strcmp(owner_option,"0")==0)?0:
      (std::strcmp(owner_option,"1")==0?1:2);
  const char* selective_option=std::getenv("SAM_ZN_SELECTIVE_SVD");
  const U selective_mode=(!selective_option||std::strcmp(selective_option,"0")==0)?0:
      (std::strcmp(selective_option,"1")==0?1:2);
  const U partial_mode=PartialSvdMode();
  // Fixed-length exact agreement occurs before n-dependent loops or branches.
  const std::array<U,14> options{n,config.dmax,Bits(config.trunc_tol),
      config.reflection_partners?1ULL:0ULL,Bits(config.partner_rtol),
      Bits(config.partner_atol),workspace_limit,normalize?1ULL:0ULL,static_cast<U>(wide_route),
      retain_complete_spectra?1ULL:0ULL,owner_mode,selective_mode,partial_mode,Bits(config.cluster_gap_multiplier)};
  Agree(comm,options.size(),[&](S i){return options[i];});
  S full_rank=0,temporary_bytes=0,selector_bytes=0;
  Phase(comm,[&] {
    Require(local::ValidZnClusterGapMultiplier(config.cluster_gap_multiplier),
            "SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER must be finite in [1,64]");
    Require(owner_mode<=1,"SAM_ZN_OWNER_SVD must be 0 or 1");
    Require(selective_mode<=1,"SAM_ZN_SELECTIVE_SVD must be 0 or 1");
    Require(partial_mode<=1,"SAM_ZN_PARTIAL_SVD must be 0 or 1");
    Require(n&&config.dmax,"Zn factorization requires sectors and positive total chi");
    Require(wide_route==NativeWideSvdRoute::kNativeLq||wide_route==NativeWideSvdRoute::kAdjointQr,
            "Zn factorization wide route invalid");
    Require(std::isfinite(config.trunc_tol)&&config.trunc_tol>=0&&config.trunc_tol<1,
            "Zn factorization truncation tolerance invalid");
    Require(std::isfinite(config.partner_atol)&&config.partner_atol>=0&&
            std::isfinite(config.partner_rtol)&&config.partner_rtol>=0,"Zn partner tolerance invalid");
    for(const auto& v:inputs) { ValidateInput(session,v);full_rank=Sum(full_rank,std::min(v.shape[0],v.shape[1])); }
    Require(full_rank>0,"Zn factorization has no nonempty sector");
    CheckNoOverlap(inputs);
    if(config.reflection_partners)for(S q=0;q<n;++q) {
      const auto& a=inputs[q];const auto& b=inputs[(n-q)%n];
      Require(std::min(a.shape[0],a.shape[1])==std::min(b.shape[0],b.shape[1]),
              "Zn reflection partner full-spectrum lengths differ");
    }
    temporary_bytes=Product(n,sizeof(NativeSvdResult)+sizeof(std::vector<double>));
    // Conservative bound for selector Group storage, stable_sort scratch and
    // long-double tail sums. Persistent retained_by_charge has its own charge.
    selector_bytes=Sum(Product(full_rank,8*sizeof(S)+4*sizeof(long double)),sizeof(long double));
    Require(temporary_bytes<workspace_limit&&selector_bytes<=workspace_limit-temporary_bytes,
            "Zn metadata and selector exceed frozen workspace limit");
  });
  for(const auto& v:inputs) {
    const std::array<U,8> shape{v.global_shape[0],v.global_shape[1],v.shape[0],v.shape[1],
        v.origin[0],v.origin[1],v.tile,Empty(v)?1ULL:0ULL};
    Agree(comm,shape.size(),[&](S i){return shape[i];});
  }

  const auto group_request=detail::ReadNativeZnSectorGroupRequest(comm,n,session.logical_size());
  // Group transfer and adaptive probes require a complete backing matrix.
  if(!config.reflection_partners&&
      std::all_of(inputs.begin(),inputs.end(),[](const auto& v){return v.shape==v.global_shape;})){
    const S active=std::count_if(inputs.begin(),inputs.end(),[](const auto& v){return !Empty(v);});
    const bool grouped=detail::ResolveSectorGroupCount(n,active,session.logical_size(),group_request)>1;
    const bool partial=partial_mode==1&&HasPartialShape(inputs,config);
    if(grouped||partial)return detail::FactorizeScalapackZnConfiguredSvdConsuming(session,inputs,config,
        partial?workspace_limit:workspace_limit-temporary_bytes,normalize,retain_complete_spectra,
        group_request,partial,wide_route,nullptr,placement,context);
  }

  if(group_request.completion)detail::ValidateNativeZnCompletionNoop(session,context);

  NativeZnSvdResult out;
  // Declaration order keeps reservations alive until their allocations die.
  std::optional<local::MemoryReservation> temporary_lease;
  std::vector<NativeSvdResult> factors;
  std::vector<std::vector<double>> spectra;
  Phase(comm,[&] {
    out.metadata_lease=std::make_shared<local::MemoryReservation>(session.ledger()->ReserveResident(
        Product(n,sizeof(NativeZnSectorSvdResult)+sizeof(S))));
    temporary_lease.emplace(session.ledger()->ReserveWorkspace(temporary_bytes));
    out.sectors.resize(n);factors.resize(n);spectra.resize(n);
    Require(out.sectors.capacity()==n&&factors.capacity()==n&&spectra.capacity()==n,
            "Zn metadata capacity exceeds reservation");
  });
  const bool use_owners=owner_mode==1&&OwnerSvdEligible(session,inputs,workspace_limit-temporary_bytes);
  // One-based on each process, including splits ineligible for the owner path.
  // In a single scheduled run this is the line number in rank-*/splits.jsonl.
  static std::atomic<S> audit_splits{0};
  const S split_number=selective_mode==1 ? audit_splits.fetch_add(1,std::memory_order_relaxed)+1 : 0;
  if(use_owners) {
    const bool selective = selective_mode==1 && !config.reflection_partners && config.trunc_tol==0 &&
        std::any_of(inputs.begin(),inputs.end(),[&](const auto& v){return SelectiveShape(v,config.dmax);});
    FactorizeOnSectorOwners(session,inputs,config.dmax,workspace_limit-temporary_bytes,selective,
                            factors,out.sectors,split_number,false);
    if (selective) {
      bool retry = false;
      Phase(comm,[&] {
        auto lease=session.ledger()->ReserveWorkspace(selector_bytes);
        for(S q=0;q<n;++q) spectra[q].swap(factors[q].singular_values);
        const auto provisional=local::SelectZnTruncation(spectra,config);
        retry=UnresolvedCut(spectra,provisional.retained_by_charge);
        for(S q=0;q<n;++q) spectra[q].swap(factors[q].singular_values);
      });
      Agree(comm,1,[&](S){return retry?1ULL:0ULL;});
      if (retry) {
        for(auto& factor:factors) factor={};
        FactorizeOnSectorOwners(session,inputs,config.dmax,workspace_limit-temporary_bytes,false,
                                factors,out.sectors,split_number,true);
      }
    }
  }
  for(S q=0;q<n;++q) {
    if(Empty(inputs[q]))continue;
    const auto& v=inputs[q];
    const S rank=std::min(v.shape[0],v.shape[1]);
    if(!use_owners) {
      factors[q]=FactorizeScalapackNativeBalancedSvdConsuming(session,v,
          std::min(config.dmax,rank),workspace_limit-temporary_bytes,nullptr,
          &out.sectors[q].statistics,wide_route);
      if (split_number && session.logical_rank()==0)
        std::fprintf(stderr,"{\"schema\":\"sam.zn_selective_sector.v1\",\"split_ordinal\":%zu,"
            "\"reporting_rank\":0,\"owner_rank\":null,\"charge\":%zu,\"m\":%zu,\"n\":%zu,"
            "\"phase\":\"initial\",\"solver\":\"balanced\",\"reason\":\"owner-ineligible\"}\n",
            split_number,q,v.shape[0],v.shape[1]);
    }
    Phase(comm,[&] {
      Require(factors[q].singular_values.size()==rank,"Zn provider returned an incomplete spectrum");
      Require(factors[q].u.shape==std::array<S,2>{v.shape[0],std::min(config.dmax,rank)}&&
              factors[q].vh.shape==std::array<S,2>{std::min(config.dmax,rank),v.shape[1]},
              "Zn provider factor shape differs from requested prefix");
      Require(factors[q].spectrum_lease&&factors[q].spectrum_lease->BelongsTo(session.ledger()),
              "Zn provider spectrum is missing its resident lease");
      out.sectors[q].full_rank=rank;
      spectra[q]=std::move(factors[q].singular_values);
    });
    // Prevent different scientific decisions from causing rank-divergent
    // compaction/empty-sector branches. Compare spectra exactly, not by hash.
    Agree(comm,rank,[&](S i){return Bits(spectra[q][i]);});
  }
  Phase(comm,[&] {
    auto selector_lease=session.ledger()->ReserveWorkspace(selector_bytes);
    out.truncation=local::SelectZnTruncation(spectra,config);
    local::RequireResolvedZnTruncation(out.truncation);
    detail::TraceZnTruncationBudget(config,out.truncation,!session.logical_rank());
    Require(out.truncation.retained_by_charge.capacity()==n,"Zn decision capacity exceeds reservation");
    out.log_total_norm=0.5L*std::log(out.truncation.total_weight);
    out.log_kept_norm=0.5L*std::log(out.truncation.kept_weight);
    out.log_applied_scale=normalize?std::log(out.truncation.renormalization_factor):0;
    out.lambda_normalized=normalize;
  });
  Agree(comm,n,[&](S q){return static_cast<U>(out.truncation.retained_by_charge[q]);});
  for(S q=0;q<n;++q) {
    auto& result=out.sectors[q];auto& factor=factors[q];
    const S kept=out.truncation.retained_by_charge[q];
    Phase(comm,[&] {
      result.retained_rank=kept;
      if(kept) {
        Require(kept<=spectra[q].size()&&kept<=factor.u.shape[1]&&kept<=factor.vh.shape[0],
                "Zn global decision exceeds materialized provider prefix");
        result.spectrum_lease=std::make_shared<local::MemoryReservation>(
            session.ledger()->ReserveResident(Product(kept,sizeof(double))));
        result.lambda.resize(kept);
        Require(result.lambda.capacity()==kept,"Zn compact lambda capacity exceeds reservation");
        const double scale=normalize?out.truncation.renormalization_factor:1;
        for(S i=0;i<kept;++i) {
          result.lambda[i]=spectra[q][i]*scale;
          if(!std::isfinite(result.lambda[i])||(spectra[q][i]>0&&result.lambda[i]==0))
            throw local::NumericalFailure("Zn lambda normalization overflow or positive-value underflow");
        }
        result.u=std::move(factor.u);result.vh=std::move(factor.vh);
      }
      // Native matrix views permit shared ownership; explicitly clear old
      // aliases before compacting (or release all factors for a dropped charge).
      factor.u={};factor.vh={};
      if(retain_complete_spectra) {
        result.complete_spectrum=std::move(spectra[q]);
        result.complete_spectrum_lease=std::move(factor.spectrum_lease);
      } else {
        std::vector<double>().swap(spectra[q]);
        factor.spectrum_lease.reset();
      }
    });
    if(kept) {
      CompactScalapackNativePrefix(session,result.u,{inputs[q].shape[0],kept});
      CompactScalapackNativePrefix(session,result.vh,{kept,inputs[q].shape[1]});
    }
  }
  return out;
}

static NativeZnSvdResult FactorizeSwappedZnImpl(
    const ScalapackNativeGemm& s,const std::vector<NativeGemmMatrixView>& input,
    const symmetry::ZnTwoColumnLayout& layout,const local::ZnTruncationConfig& requested,
    S budget,bool normalize,bool retain,
    detail::NativeZnFactorPlacement* placement,detail::NativeZnSectorExecutionContext* context){
  const auto cfg=TruncationWithClusterPolicy(requested);
  const auto comm=s.borrowed_communicator();const S n=input.size();
  const U partial_mode=PartialSvdMode();
  S temporary_bytes=0;
  const std::array<U,12> head{n,layout.order(),cfg.dmax,budget,normalize?1ULL:0ULL,retain?1ULL:0ULL,
      Bits(cfg.trunc_tol),cfg.reflection_partners,Bits(cfg.partner_rtol),Bits(cfg.partner_atol),partial_mode,
      Bits(cfg.cluster_gap_multiplier)};
  Agree(comm,head.size(),[&](S i){return head[i];});
  Phase(comm,[&]{
    Require(local::ValidZnClusterGapMultiplier(cfg.cluster_gap_multiplier),
            "SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER must be finite in [1,64]");
    Require(n&&n==layout.order()&&layout.first_physical()==layout.second_physical(),"fused swap requires equal physical spaces");
    Require(partial_mode<=1,"SAM_ZN_PARTIAL_SVD must be 0 or 1");
    Require(cfg.dmax&&!cfg.reflection_partners&&std::isfinite(cfg.trunc_tol)&&
        cfg.trunc_tol>=0&&cfg.trunc_tol<1,"unsupported fused swap truncation");
    S ranks=0;
    for(S q=0;q<n;++q){
      ValidateInput(s,input[q]);
      const auto& sec=layout.sector(q);
      const auto expected=sec.rows&&sec.columns?std::array<S,2>{sec.rows,sec.columns}:std::array<S,2>{};
      Require(input[q].shape==input[q].global_shape&&input[q].shape==expected,"fused swap input shape mismatch");
      ranks=Sum(ranks,std::min(input[q].shape[0],input[q].shape[1]));}
    temporary_bytes=Product(n,sizeof(NativeSvdResult)+sizeof(std::vector<double>));
    Require(ranks&&temporary_bytes<budget&&Sum(Product(ranks,8*sizeof(S)+4*sizeof(long double)),
        sizeof(long double))<=budget-temporary_bytes,"fused swap selector exceeds workspace");
    CheckNoOverlap(input);
  });
  Agree(comm,Product(n,6),[&](S i){const S q=i/6;switch(i%6){
    case 0:return U(layout.left().multiplicity(q));case 1:return U(layout.first_physical().multiplicity(q));
    case 2:return U(layout.right().multiplicity(q));case 3:return U(input[q].shape[0]);case 4:return U(input[q].shape[1]);
    default:return U(input[q].tile);}});
  const auto groups=detail::ReadNativeZnSectorGroupRequest(comm,n,s.logical_size());
  const S active=std::count_if(input.begin(),input.end(),[](const auto& a){return !Empty(a);});
  Require(detail::ResolveSectorGroupCount(n,active,s.logical_size(),groups)>1,"fused swap requires multiple sector groups");
  const bool partial=partial_mode==1&&HasPartialShape(input,cfg);
  return detail::FactorizeScalapackZnConfiguredSvdConsuming(s,input,cfg,
      partial?budget:budget-temporary_bytes,normalize,retain,groups,partial,
      NativeWideSvdRoute::kNativeLq,&layout,placement,context);
}
NativeZnSvdResult FactorizeScalapackZnSvdConsuming(
    const ScalapackNativeGemm& s,const std::vector<NativeGemmMatrixView>& input,
    const local::ZnTruncationConfig& cfg,S budget,bool normalize,
    NativeWideSvdRoute route,bool retain){
  return FactorizeZnImpl(s,input,cfg,budget,normalize,route,retain,nullptr,nullptr);
}
NativeZnSvdResult FactorizeScalapackZnSwappedSvdConsuming(
    const ScalapackNativeGemm& s,const std::vector<NativeGemmMatrixView>& input,
    const symmetry::ZnTwoColumnLayout& layout,const local::ZnTruncationConfig& cfg,
    S budget,bool normalize,bool retain){
  return FactorizeSwappedZnImpl(s,input,layout,cfg,budget,normalize,retain,nullptr,nullptr);
}
NativeZnSvdResult detail::FactorizeScalapackZnSvdToConsumer(
    const ScalapackNativeGemm& s,const std::vector<NativeGemmMatrixView>& input,
    const symmetry::ZnTwoColumnLayout& layout,const local::ZnTruncationConfig& cfg,
    S budget,bool normalize,bool retain,bool swapped,
    NativeZnFactorPlacement& placement,NativeZnSectorExecutionContext* context){
  placement={};
  return swapped?FactorizeSwappedZnImpl(s,input,layout,cfg,budget,normalize,retain,&placement,context):
    FactorizeZnImpl(s,input,cfg,budget,normalize,NativeWideSvdRoute::kNativeLq,retain,&placement,context);
}
}  // namespace sam::platform
