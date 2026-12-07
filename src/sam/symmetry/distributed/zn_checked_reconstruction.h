#pragma once
#include "symmetry/distributed/zn_randomized_svd.h"
#include "symmetry/zn_reconstruction_check.h"
#include "symmetry/zn_svd_accuracy_policy.h"
#include "symmetry/zn_partial_effort.h"

namespace sam::platform::experimental {
struct ZnCheckedPolicy {
  bool no_fallback=false;
  double cutoff_limit=1e-5;
  bool refuse_complete_retry=false;
  bool retry_prefix=false;
  ZnProjectedCoreSettings projected_core{};
  bool lightweight=false;
  bool RequirePartialRetry() const { return refuse_complete_retry; }
};
inline ZnCheckedPolicy ReadZnCheckedPolicy(MPI_Comm comm) {
  int flags=0;double cutoff=1e-5;
  // Agree both independent switches together, reusing the no-fallback
  // policy's collective sequence for normal adaptive production runs.
  OwnerPhase(comm,[&]{
    const char* names[]{"SAM_ZN_SVD_CHECKED_NO_FALLBACK","SAM_ZN_SVD_CUTOFF_MILLI",
        "SAM_ZN_SVD_REFUSE_COMPLETE_RETRY","SAM_ZN_SVD_RETRY_PREFIX","SAM_ZN_SVD_LIGHTWEIGHT"};
    for(int i=0;i<5;++i)if(const char* text=std::getenv(names[i])){
      const std::string value(text);
      if(value!="0"&&value!="1")throw std::invalid_argument(std::string(names[i])+" must be 0 or 1");
      if(value=="1")flags|=1<<i;
    }
    cutoff=local::ParseZnSvdDistanceLimit(std::getenv("SAM_ZN_SVD_STATE_DISTANCE_TOL"),
                                        (flags&2)?1e-3:1e-5);
  });
  // Include the explicit distance policy in the same two agreements. Flags
  // are tiny exact integers; this adds no collective to the existing path.
  const auto core_request=LocalZnProjectedCoreRequest();
  const double values[]{double(flags),cutoff,double(LocalZnProjectedCoreMode()),
      std::getenv("SAM_ZN_PARTIAL_TRACE")?1.:0.,double(core_request[0]),
      double(core_request[1]),double(core_request[2]),double(LocalZnProjectedCoreThreads())};
  double low[8]{},high[8]{};
  const int low_status=MPI_Allreduce(values,low,8,MPI_DOUBLE,MPI_MIN,comm);
  const int high_status=MPI_Allreduce(values,high,8,MPI_DOUBLE,MPI_MAX,comm);
  if(low_status!=MPI_SUCCESS||high_status!=MPI_SUCCESS)
    throw local::InternalFault("Zn SVD checked policy agreement failed");
  if(low[0]!=high[0]||low[1]!=high[1])throw std::invalid_argument("inconsistent Zn SVD checked policy across ranks");
  return {bool(flags&1),cutoff,bool(flags&4),bool(flags&8),
      AgreedZnProjectedCoreSettings(int(low[2]),int(high[2]),high[3]>0,
          {int(low[4]),int(low[5]),int(low[6])},{int(high[4]),int(high[5]),int(high[6])},int(low[7]),int(high[7])),bool(flags&16)};
}
// Called on every parent rank before any group enters the new batch.
// Prior attempts and dimensions are synchronized by the preceding batch.
inline void RequireZnRetryAllowed(bool partial,Size previous_attempts,Size q,Size m,Size n,
                                  Size parent_rank){
  if(partial||!previous_attempts||!m||!n)return;
  if(!parent_rank){
    std::fprintf(stderr,"[sam.zn_complete_retry_refused] q=%zu m=%zu n=%zu attempt=%zu\n",
                 q,m,n,previous_attempts+1);
    std::fflush(stderr);
  }
  throw local::ZnCompleteRetryRefused();
}
template<class IsPartial>
inline void CheckZnRetryBatch(const std::vector<int>& request,const std::vector<Size>& attempts,
                             const std::vector<NativeGemmMatrixView>& inputs,Size parent_rank,
                             IsPartial is_partial){
  for(Size q=0;q<request.size();++q){
    const auto& shape=inputs[q].shape;
    if(request[q]>=0&&attempts[q]&&shape[0]&&shape[1])
      RequireZnRetryAllowed(is_partial(q,request[q]!=0),attempts[q],q,shape[0],shape[1],parent_rank);
  }
}
// Directly form A-U_kept Sigma_kept Vh_kept. In particular, do NOT subtract
// sum(sigma^2) from ||A||F^2: that loses the tiny residual we need to measure.
// One matrix-sized temporary, distributed on the existing sector grid.
inline long double ZnReconstructionResidualUpper(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,const NativeSvdResult& f,Size kept,
    long double input_weight) {
  if(!kept)return std::sqrt(input_weight);
  OwnerPhase(s.borrowed_communicator(),[&]{
    if(a.origin!=std::array<Size,2>{0,0}||a.shape!=a.global_shape||
       f.u.origin!=std::array<Size,2>{0,0}||f.vh.origin!=std::array<Size,2>{0,0}||
       kept>f.u.shape[1]||kept>f.vh.shape[0]||kept>f.singular_values.size())
      throw std::invalid_argument("invalid reconstruction input/factor geometry");
  });
  auto residual=AllocateCollective(s,a.shape,a.tile);
  const auto al=s.LocalLayout(a.global_shape,a.tile);
  for(Size j=0;j<al.local_columns;++j)for(Size i=0;i<al.local_rows;++i)
    residual.data[j*residual.leading_dimension+i]=a.data[j*a.leading_dimension+i];
  auto scaled=AllocateCollective(s,{a.shape[0],kept},a.tile);
  const auto ul=s.LocalLayout(scaled.global_shape,a.tile);
  for(Size j=0;j<ul.local_columns;++j){
    const Size col=GlobalIndex(j,ul.process_column,s.grid()[1],a.tile);
    const double sigma=f.singular_values[col];
    for(Size i=0;i<ul.local_rows;++i){const auto z=f.u.data[j*f.u.leading_dimension+i];
      scaled.data[j*scaled.leading_dimension+i]={sigma*z.real,sigma*z.imag};}
  }
  auto v=f.vh;v.shape[0]=kept;
  s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kNoTranspose,
      {-1,0},scaled,v,{1,0},residual);
  const long double measured=std::sqrt(NormSquared(s,residual));
  const auto vl=s.LocalLayout(v.global_shape,v.tile);long double local_v=0,total_v=0;
  for(Size j=0;j<vl.local_columns;++j)for(Size i=0;i<vl.local_rows;++i)
    if(GlobalIndex(i,vl.process_row,s.grid()[0],v.tile)<kept){
      const auto z=v.data[j*v.leading_dimension+i];
      local_v+=static_cast<long double>(z.real)*z.real+static_cast<long double>(z.imag)*z.imag;}
  MPI_Allreduce(&local_v,&total_v,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator());
  const long double allowance=64*std::numeric_limits<double>::epsilon()*kept*
      (std::sqrt(input_weight)+std::sqrt(NormSquared(s,scaled)*total_v));
  return measured+allowance;
}
} // namespace sam::platform::experimental
