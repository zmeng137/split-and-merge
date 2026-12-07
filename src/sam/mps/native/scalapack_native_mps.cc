#include "mps/native/scalapack_native_mps.h"
#include "profiling/factor_stage_profile.h"
#include "parallel/scalapack_native_factorization.h"
#include "mps/local/truncation_policy.h"
#include "core/local_errors.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <optional>
#include <cstring>
namespace sam::platform {
namespace {
using S=std::size_t;
struct SvdStatisticsScope {
  NativeTensorStatistics* target;
  NativeSvdStatistics value;
  ~SvdStatisticsScope(){
    if(!target)return;
    target->core_statistics_available=true;target->core_statistics_overflow|=value.counter_overflow;
    const auto add=[&](std::uint64_t& destination,std::uint64_t amount){
      if(amount>std::numeric_limits<std::uint64_t>::max()-destination){destination=std::numeric_limits<std::uint64_t>::max();target->core_statistics_overflow=true;}else destination+=amount;
    };
    add(target->remote_sent_values,value.core_sent_values);add(target->remote_received_values,value.core_received_values);
    add(target->redistribution_wire_sent_bytes,value.core_wire_bytes);add(target->redistribution_wire_received_bytes,value.core_received_wire_bytes);
    add(target->core_sent_values,value.core_sent_values);add(target->core_received_values,value.core_received_values);
    add(target->core_wire_bytes,value.core_wire_bytes);add(target->core_received_wire_bytes,value.core_received_wire_bytes);
    target->actual_core_m=value.actual_core_m;target->actual_core_n=value.actual_core_n;
    target->actual_core_ranks=value.actual_core_ranks;target->actual_core_grid_rows=value.actual_core_grid_rows;
    target->actual_core_grid_columns=value.actual_core_grid_columns;target->actual_core_tile=value.actual_core_tile;
    add(target->core_route_calls,value.core_route_calls);add(target->core_route_frames,value.core_route_frames);
    add(target->core_route_nanoseconds,value.core_route_nanoseconds);add(target->core_svd_nanoseconds,value.core_svd_nanoseconds);
    add(target->core_qr_lq_nanoseconds,value.qr_lq_nanoseconds);add(target->core_backtransform_nanoseconds,value.backtransform_nanoseconds);
    target->used_wide_adjoint_qr|=value.used_wide_adjoint_qr;
    target->actual_factor_m=value.actual_factor_m;target->actual_factor_n=value.actual_factor_n;
    add(target->input_adjoint_nanoseconds,value.input_adjoint_nanoseconds);add(target->output_adjoint_nanoseconds,value.output_adjoint_nanoseconds);
    target->redistribution_seconds+=static_cast<double>(value.core_route_nanoseconds)*1e-9;
    const auto& source=value.gemm_details;auto& destination=target->gemm_details;
    add(target->gemm_calls,source.calls);add(destination.calls,source.calls);
    add(destination.batches,source.batches);add(destination.preparations,source.preparations);
    add(destination.protocol_collectives,source.protocol_collectives);add(destination.finite_collectives,source.finite_collectives);
    destination.preparation_seconds+=source.preparation_seconds;destination.protocol_seconds+=source.protocol_seconds;
    destination.finite_seconds+=source.finite_seconds;destination.library_seconds+=source.library_seconds;
    if(source.preparations){
      destination.first_m=source.first_m;destination.first_n=source.first_n;destination.first_k=source.first_k;
      destination.last_m=source.last_m;destination.last_n=source.last_n;destination.last_k=source.last_k;
    }
    target->gemm_seconds+=static_cast<double>(value.backtransform_nanoseconds)*1e-9;
  }
};
void Require(bool ok,const char* message){if(!ok)throw local::LocalInputError(message);}
void Mpi(int result){if(result!=MPI_SUCCESS)throw local::InternalFault("native MPS collective failed");}
template<class F>void Phase(MPI_Comm comm,F action){
  std::exception_ptr error;int bad=0,all=0;try{action();}catch(...){error=std::current_exception();bad=1;}
  Mpi(MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,comm));
  if(all){if(error)std::rethrow_exception(error);throw local::InternalFault("native MPS peer preparation failed");}
}
S Bits(const NativeTensorLayout& l){
  Require(l.extents.size()>=3&&l.extents.size()<=64,"native MPS needs two bonds and physical bits");
  for(S i=1;i+1<l.extents.size();++i)Require(l.extents[i]==2,"native MPS physical extent is not two");
  Require(l.extents.front()&&l.extents.back(),"native MPS bond is zero");return l.extents.size()-2;
}
void ScaleRows(const ScalapackNativeGemm& s,const NativeGemmMatrixView& v,
    const std::vector<double>& weights,S bond_stride,bool inverse){
  const auto l=s.LocalLayout(v.global_shape,v.tile);
  for(S i=0;i<l.local_rows;++i){const S row=(i/v.tile*s.grid()[0]+l.process_row)*v.tile+i%v.tile;
    if(row>=v.shape[0])continue;
    const auto weight=weights.at((row/bond_stride)%weights.size());
    for(S j=0;j<l.local_columns;++j){const S col=(j/v.tile*s.grid()[1]+l.process_column)*v.tile+j%v.tile;
      if(col>=v.shape[1])continue;
      auto& value=v.data[j*v.leading_dimension+i];
      // A strict rank cap may retain null Schmidt channels. The inverse on
      // that null space is zero; multiplying by Lambda still reconstructs zero.
      if(inverse){if(weight==0){value.real=0;value.imag=0;}else{value.real/=weight;value.imag/=weight;}}else{value.real*=weight;value.imag*=weight;}
      if(!std::isfinite(value.real)||!std::isfinite(value.imag))throw local::NumericalFailure("native MPS Schmidt scaling returned nonfinite values");
    }
  }
}
}
NativeTensorLayout PlanScalapackNativeMpsSplitLayout(const NativeTensorLayout& source,S cut,S tile){
  const auto bits=Bits(source);Require(cut&&cut<bits,"native MPS cut outside physical block");
  NativeTensorLayout result;result.extents=source.extents;result.tile=tile;result.row_axes={0};
  for(S i=bits-cut+1;i<=bits;++i)result.row_axes.push_back(i);
  for(S i=1;i<=bits-cut;++i)result.column_axes.push_back(i);
  result.column_axes.push_back(bits+1);NativeTensorMatrixShape(result);
  return NativeTensorAxisPartitionEquivalent(source,result)?source:result;
}
std::array<NativeTensorLayout,2> PlanScalapackNativeMpsSplitFactorLayouts(
    const NativeTensorLayout& source,S cut,S retained,S tile){
  const auto view=PlanScalapackNativeMpsSplitLayout(source,cut,tile);
  const S bits=Bits(source);Require(retained>0,"native MPS retained rank is zero");
  std::array<NativeTensorLayout,2> result;auto& left=result[0];auto& right=result[1];
  left.extents={source.extents.front()};left.extents.insert(left.extents.end(),cut,2);
  left.extents.push_back(retained);left.tile=tile;
  for(S axis:view.row_axes)left.row_axes.push_back(axis?axis-(bits-cut):0);
  left.column_axes={cut+1};right.extents={retained};
  right.extents.insert(right.extents.end(),bits-cut,2);right.extents.push_back(source.extents.back());
  right.tile=tile;right.row_axes={0};
  for(S axis:view.column_axes)right.column_axes.push_back(axis==bits+1?bits-cut+1:axis);
  return result;
}
NativeMpsMergePreparation PrepareScalapackNativeMpsMerge(const NativeTensorLayout& left,
    const NativeTensorLayout& right,const NativeTensorLayout& next,NativeTensorMergeOutput output){
    const auto lbits=Bits(left),rbits=Bits(right);Require(Bits(next)==lbits+rbits,"native MPS merge site count differs");auto generic=next;
    // Relabel the generic concatenation's coordinates. This only changes the
    // semantic axis names; matrix storage, ownership and PZGEMM are unchanged.
    const auto convert=[&](S axis){if(axis==0||axis==lbits+rbits+1)return axis;return axis<=rbits?lbits+axis:axis-rbits;};
    for(auto& axis:generic.row_axes)axis=convert(axis);
    for(auto& axis:generic.column_axes)axis=convert(axis);
    auto tensor=PrepareScalapackNativeTensorMerge(left,right,generic,output);
    auto actual=tensor.output();
    const auto relabel=[&](S axis){if(axis==0||axis==lbits+rbits+1)return axis;return axis<=lbits?rbits+axis:axis-lbits;};
    for(auto& axis:actual.row_axes)axis=relabel(axis);
    for(auto& axis:actual.column_axes)axis=relabel(axis);
    return NativeMpsMergePreparation(std::move(tensor),std::move(actual));
}
NativeDistributedTensor MergeScalapackNativeMpsConsuming(const ScalapackNativeGemm& s,
    const NativeDistributedTensor& left,const std::vector<double>& lambda,
    const NativeDistributedTensor& right,const NativeTensorLayout& next,
    MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorRoutePolicy route_policy){
  s.ValidateCommunicator(comm);std::optional<NativeMpsMergePreparation> prepared;
  Phase(comm,[&]{prepared=PrepareScalapackNativeMpsMerge(left.layout,right.layout,next);});
  const auto passes=stats?stats->redistribution_passes:0,wire=stats?stats->redistribution_wire_sent_bytes:0;
  auto a=RedistributeScalapackNativeTensor(s,left,s,prepared->left(),comm,frame,stats,route_policy);
  auto b=RedistributeScalapackNativeTensor(s,right,s,prepared->right(),comm,frame,stats,route_policy);
  if(stats){stats->input_redistribution_passes+=stats->redistribution_passes-passes;stats->input_redistribution_wire_bytes+=stats->redistribution_wire_sent_bytes-wire;}
  return MergeScalapackNativeMpsConsuming(s,std::move(a),lambda,std::move(b),*prepared,comm,frame,stats,route_policy);
}
NativeDistributedTensor MergeScalapackNativeMpsConsuming(const ScalapackNativeGemm& s,
    NativeDistributedTensor&& left,const std::vector<double>& lambda,
    NativeDistributedTensor&& right,const NativeMpsMergePreparation& prepared,
    MPI_Comm comm,S frame,NativeTensorStatistics* stats,NativeTensorRoutePolicy route_policy){
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeMerge);
  auto result=MergeScalapackNativeTensorsConsuming(s,std::move(left),lambda,std::move(right),prepared.tensor_,comm,frame,stats,route_policy);
  Phase(comm,[&]{result.layout=prepared.output_;});return result;
}
NativeMpsSplitResult SplitScalapackNativeMpsConsuming(const ScalapackNativeGemm& s,
    const NativeDistributedTensor& source,S cut,const std::vector<double>* preceding,
    S chi,double tolerance,MPI_Comm comm,S frame,NativeTensorStatistics* stats,S workspace_limit,
    const NativeCoreSvdLayout* core_layout,NativeWideSvdRoute wide_route,NativeTensorRoutePolicy route_policy,bool fixed_rank){
  s.ValidateCommunicator(comm);
  const benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeSplit);
  NativeTensorLayout view;S bond_stride=1,decision_bytes=0;
  Phase(comm,[&]{view=PlanScalapackNativeMpsSplitLayout(source.layout,cut,source.layout.tile);
    for(auto axis=view.row_axes.rbegin();axis!=view.row_axes.rend()&&*axis!=0;++axis)bond_stride=local::CheckedMultiply({bond_stride,view.extents[*axis]});
    Require(chi>0&&std::isfinite(tolerance)&&tolerance>=0&&tolerance<1,"native MPS truncation policy invalid");
    if(preceding){Require(preceding->size()==source.layout.extents.front(),"native MPS preceding Schmidt dimension differs");for(auto x:*preceding)Require(std::isfinite(x)&&(fixed_rank?x>=0:x>0),"native MPS preceding Schmidt values are invalid");}
    const auto shape=NativeTensorMatrixShape(view);const auto k=std::min(shape[0],shape[1]);
    decision_bytes=local::CheckedAdd({local::CheckedMultiply({local::CheckedAdd({k,1}),sizeof(long double)}),local::CheckedMultiply({k,sizeof(std::uint64_t)})});
    Require(decision_bytes<=workspace_limit,"native MPS truncation workspace exceeds frozen limit");
  });
  // Bind the actual scaling/truncation inputs before the conditional collective.
  // This hashes O(chi) Schmidt metadata, never the tensor or an SVD residual.
  std::uint64_t hash=UINT64_C(14695981039346656037);
  const auto word=[&](std::uint64_t value){for(unsigned shift=0;shift<64;shift+=8){hash^=(value>>shift)&255;hash*=UINT64_C(1099511628211);}};
  word(cut);word(chi);word(preceding!=nullptr);std::uint64_t encoded=0;
  std::memcpy(&encoded,&tolerance,sizeof(encoded));word(encoded);if(fixed_rank)word(UINT64_C(0x424f4e444f4e4c59));
  if(preceding)for(double value:*preceding){std::memcpy(&encoded,&value,sizeof(encoded));word(encoded);}
  std::array<std::uint64_t,2> identity{hash,~hash},agreed{};
  Mpi(MPI_Allreduce(identity.data(),agreed.data(),2,MPI_UINT64_T,MPI_MIN,comm));
  Require(agreed[0]==~agreed[1],"native MPS split inputs differ across owners");
  auto input=RedistributeScalapackNativeTensor(s,source,s,view,comm,frame,stats,route_policy);
  if(preceding)Phase(comm,[&]{ScaleRows(s,input.matrix,*preceding,bond_stride,false);});
  NativeSvdResult full;
  {SvdStatisticsScope measured{stats,{}};
    full=FactorizeScalapackNativeBalancedSvdConsuming(s,input.matrix,chi,workspace_limit,core_layout,stats?&measured.value:nullptr,wide_route);}
  input={};NativeMpsSplitResult result;
  std::optional<local::MemoryReservation> decision_memory;
  Phase(comm,[&]{
    decision_memory.emplace(s.ledger()->ReserveWorkspace(decision_bytes));
    const auto decision=local::SelectTruncation(full.singular_values,{chi,tolerance,fixed_rank});
    result.full_rank=full.singular_values.size();result.retained_rank=decision.retained_rank();
    result.discarded_weight=result.retained_rank==result.full_rank?0:decision.relative_discarded_weight();
    result.tolerance_satisfied=decision.tolerance_satisfied();result.hit_rank_cap=decision.hit_dmax();
    result.log_kept_norm=0.5L*std::log(decision.kept_weight());
    result.log_total_norm=0.5L*std::log(decision.total_weight());
    result.smallest_retained=full.singular_values.at(result.retained_rank-1);
    result.first_discarded=result.retained_rank<result.full_rank?full.singular_values.at(result.retained_rank):0;
    result.log_native_applied_scale=result.retained_rank<result.full_rank?
        std::log(static_cast<double>(decision.renormalization_factor())):0;
    result.spectrum_lease=std::move(full.spectrum_lease);result.lambda=std::move(full.singular_values);result.lambda.resize(result.retained_rank);
    if(result.retained_rank<result.full_rank)for(auto& value:result.lambda)value*=static_cast<double>(decision.renormalization_factor());
    auto& left=result.left;auto& right=result.right;left.matrix=std::move(full.u);right.matrix=std::move(full.vh);
    // Native views intentionally permit shared ownership; explicitly clear
    // the old aliases before a tolerance-selected prefix is compacted.
    full.u={};full.vh={};
    auto layouts=PlanScalapackNativeMpsSplitFactorLayouts(source.layout,cut,result.retained_rank,source.layout.tile);
    left.layout=std::move(layouts[0]);right.layout=std::move(layouts[1]);
  });
  decision_memory.reset();
  CompactScalapackNativePrefix(s,result.left.matrix,{result.left.matrix.shape[0],result.retained_rank});
  CompactScalapackNativePrefix(s,result.right.matrix,{result.retained_rank,result.right.matrix.shape[1]});
  if(preceding)Phase(comm,[&]{ScaleRows(s,result.left.matrix,*preceding,bond_stride,true);});
  return result;
}
}
