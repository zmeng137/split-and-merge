#include "symmetry/distributed/sector_parallel/sector_parallel_runtime.h"
#include "symmetry/distributed/scalapack_zn_factorization.h"
#include "symmetry/distributed/zn_adaptive_partial_svd.h"
#include "core/local_errors.h"
#include "symmetry/zn_retained_acceptance.h"
#include "symmetry/distributed/zn_truncation_trace.h"
#include "symmetry/distributed/sector_parallel/sector_completion_policy.h"

namespace sam::platform::detail {
SectorGroupRequest ReadNativeZnSectorGroupRequest(MPI_Comm comm,
    SectorGridSize order,SectorGridSize ranks){
  SectorGroupRequest request;
  experimental::OwnerPhase(comm,[&]{
    if(const char* text=std::getenv("SAM_ZN_SECTOR_GROUPS")){
      const std::string value=text;
      if(value=="auto")request.count=0;
      else {
        request.count=sector_parallel::ReadUnsigned(value);
        sector_parallel::Check(request.count>0,"explicit sector group count must be positive");
      }
    }
    if(const char* text=std::getenv("SAM_ZN_SECTOR_NODE_RANKS")){
      request.node_ranks=sector_parallel::ReadUnsigned(text);
      sector_parallel::Check(request.node_ranks>0,"sector node rank quantum must be positive");
    }
    request.completion=ParseSectorCompletionEnabled(std::getenv("SAM_ZN_SECTOR_BALANCE"));
    (void)ParseSectorCompletionPolicy(std::getenv("SAM_ZN_SECTOR_BALANCE"),
        std::getenv("SAM_ZN_SECTOR_NODE_MAX_BYTES"),std::getenv("SAM_ZN_SVD_ROW_CACHE"),
        std::getenv("SAM_ZN_SVD_ADJOINT_CACHE"));
    if(request.completion&&request.node_ranks)
      throw std::invalid_argument("completion policy conflicts with explicit whole-node sector placement");
    request.legacy=!request.completion&&!request.node_ranks&&LegacySectorGroups(order,ranks,request.count);
    (void)ResolveSectorGroupCount(order,0,ranks,request);
  });
  const std::array<std::uint64_t,6> settings{order,ranks,request.count,request.legacy,request.node_ranks,request.completion};
  sector_parallel::AgreePlan(comm,settings.size(),[&](SectorGridSize i){return settings[i];},
                            "sector grouping settings differ across ranks");
  return request;
}

void ValidateNativeZnCompletionNoop(const ScalapackNativeGemm& session,
    NativeZnSectorExecutionContext* context){
  const auto comm=session.borrowed_communicator();
  SectorCompletionPolicy policy;
  experimental::OwnerPhase(comm,[&]{
    policy=ParseSectorCompletionPolicy("completion",std::getenv("SAM_ZN_SECTOR_NODE_MAX_BYTES"),
        std::getenv("SAM_ZN_SVD_ROW_CACHE"),std::getenv("SAM_ZN_SVD_ADJOINT_CACHE"));
    if(const char* text=std::getenv("SAM_ZN_SECTOR_GRID")){
      const std::string value=text;
      if(value.rfind("rows:",0)==0)
        sector_parallel::Check(sector_parallel::ReadUnsigned(value.substr(5))==session.grid()[0],"completion no-op must use actual parent grid rows");
      else if(value.rfind("cols:",0)==0)
        sector_parallel::Check(sector_parallel::ReadUnsigned(value.substr(5))==session.grid()[1],"completion no-op must use actual parent grid columns");
      else sector_parallel::Check(value=="auto"||value=="legacy","unknown completion no-op grid policy");
    }
  });
  const std::array<std::uint64_t,4> settings{policy.maximum_node_bytes,policy.row_cache,policy.adjoint_cache,
      sector_parallel::CompletionTopologyReusable(session,context)};
  sector_parallel::AgreePlan(comm,settings.size(),[&](SectorGridSize i){return settings[i];},"completion no-op settings differ across ranks");
  const auto topology=sector_parallel::PrepareCompletionTopology(session,context);
  experimental::OwnerPhase(comm,[&]{
    auto lease=session.ledger()->ReserveWorkspace(local::CheckedMultiply({session.logical_size(),std::size_t{10},sizeof(std::size_t)}));
    SectorCompletionOptions options;options.node_by_rank=topology->node_by_rank;options.rank_total_bytes=topology->rank_total_bytes;
    options.maximum_node_bytes=policy.maximum_node_bytes;
    (void)ValidateSectorCompletionTopology(session.logical_size(),options);
    if(!session.logical_rank()&&std::getenv("SAM_ZN_GROUP_TRACE")){
      std::fprintf(stderr,"[sam.zn_completion_noop] reason=existing_parent_solver actual_grid=%zux%zu initial_matrix_estimate=NOT_APPLICABLE\n",session.grid()[0],session.grid()[1]);std::fflush(stderr);
    }
  });
}

NativeZnSvdResult FactorizeScalapackZnConfiguredSvdConsuming(
    const ScalapackNativeGemm& session,const std::vector<NativeGemmMatrixView>& inputs,
    const local::ZnTruncationConfig& config,std::size_t workspace_limit,
    bool normalize,bool retain_spectra,SectorGroupRequest groups,bool allow_partial,
    NativeWideSvdRoute wide_route,const symmetry::ZnTwoColumnLayout* swap_layout,
    NativeZnFactorPlacement* placement,NativeZnSectorExecutionContext* context){
  using S=std::size_t;const auto comm=session.borrowed_communicator();
  auto adaptive=sector_parallel::Dispatch(session,inputs,config,workspace_limit,groups,allow_partial,wide_route,swap_layout,placement,context);
  NativeZnSvdResult out;
  experimental::OwnerPhase(comm,[&]{
    out.metadata_lease=std::make_shared<local::MemoryReservation>(session.ledger()->ReserveResident(
      local::CheckedAdd({local::CheckedMultiply({inputs.size(),sizeof(NativeZnSectorSvdResult)+sizeof(S)}),S{4096}})));
    out.sectors.resize(inputs.size());out.truncation=std::move(adaptive.truncation);
    out.log_total_norm=.5L*std::log(out.truncation.total_weight);
    out.log_kept_norm=.5L*std::log(out.truncation.kept_weight);
    out.log_applied_scale=normalize?std::log(out.truncation.renormalization_factor):0;
    out.lambda_normalized=normalize;out.partial_svd_used=allow_partial;
    out.partial_solver_seconds=allow_partial?adaptive.seconds:0;out.partial_fallback_reason=adaptive.fallback_reason;
    out.partial_cutoff_band_weight=adaptive.cutoff_band_weight;
    out.partial_cutoff_band_distance_bound=adaptive.cutoff_band_distance_bound;
  });
  TraceZnTruncationBudget(config,out.truncation,!session.logical_rank());
  for(S q=0;q<inputs.size();++q){
    auto& source=adaptive.sectors[q];auto& target=out.sectors[q];
    const auto kept=out.truncation.retained_by_charge[q];
    experimental::OwnerPhase(comm,[&]{
      target.full_rank=adaptive.full_ranks[q];target.retained_rank=kept;
      target.statistics=adaptive.complete_statistics[q];
      target.spectrum_complete=adaptive.complete[q];target.partial_attempts=allow_partial?adaptive.attempts[q]:0;
      target.partial_subspace=source.subspace_size;target.partial_power_steps=source.power_steps;
      target.verified_prefix=source.materialized_prefix_size;
      target.input_frobenius_weight=source.total_weight;
      target.projection_residual_upper=source.projection_residual_upper;
      target.missing_after_prefix_upper=adaptive.missing_upper[q];
      target.projection_bound_failure_probability=source.projection_bound_failure_probability;
      if(!target.spectrum_complete){
        const bool probe_accepted=adaptive.lightweight_accepted;
        const bool boundary_accepted=adaptive.boundary_certificate_used;
        const auto check=local::RequireZnRetainedCandidate(source.relative_triplet_residual,
            source.absolute_triplet_residual,kept,source.total_weight,
            probe_accepted,adaptive.lightweight_distance_bound,
            boundary_accepted,adaptive.boundary_certificate_distance_bound);
        if(!check.accepted&&(probe_accepted||boundary_accepted)&&!session.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE")){
          std::fprintf(stderr,"[sam.zn_consumer_acceptance] q=%zu source=%s distance_bound=%.17g legacy_retained_accepted=0\n",q,probe_accepted?"independent_probe":"same_chi_boundary",probe_accepted?adaptive.lightweight_distance_bound:adaptive.boundary_certificate_distance_bound);
          std::fflush(stderr);
        }
        target.maximum_retained_relative_residual=check.maximum_relative;
        target.retained_absolute_residual_frobenius=check.absolute_frobenius;
        target.retained_normalized_residual_frobenius=check.normalized_frobenius;
      }
      if(kept){
        target.spectrum_lease=std::make_shared<local::MemoryReservation>(session.ledger()->ReserveResident(kept*sizeof(double)));
        target.lambda.resize(kept);const double scale=normalize?out.truncation.renormalization_factor:1;
        for(S i=0;i<kept;++i){
          target.lambda[i]=source.factors.singular_values[i]*scale;
          if(!std::isfinite(target.lambda[i])||(source.factors.singular_values[i]>0&&target.lambda[i]==0))
            throw local::NumericalFailure("partial Zn normalization is not finite or underflows");
        }
        target.u=std::move(source.factors.u);target.vh=std::move(source.factors.vh);
      }
      if(retain_spectra){
        if(target.spectrum_complete){
          target.complete_spectrum=std::move(source.factors.singular_values);
          target.complete_spectrum_lease=std::move(source.factors.spectrum_lease);
        }else{
          target.projected_spectrum=std::move(source.factors.singular_values);
          target.projected_spectrum_lease=std::move(source.factors.spectrum_lease);
        }
      }
    });
  }
  return out;
}
} // namespace sam::platform::detail
