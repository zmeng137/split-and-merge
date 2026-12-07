#pragma once
#include "symmetry/distributed/zn_randomized_svd.h"
#include "symmetry/distributed/zn_boundary_accumulation.h"
#include <limits>

namespace sam::platform::experimental::boundary {
// Small-inner PZGEMM partial products, followed by controlled extended
// accumulation. Bounds assume conventional complex128 BLAS arithmetic (no
// reduced-precision products). They are numerical error envelopes, not
// directed-rounding intervals or a qualification of opaque vendor kernels.
inline long double Gamma(long double count,long double unit) {
  const auto x=count*unit;
  if(!std::isfinite(x)||x<0||x>=.01L)throw std::invalid_argument("boundary arithmetic envelope invalid");
  return x/(1-x);
}
inline long double NormUpper(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    const std::vector<double>* column_weights=nullptr,bool adjoint=false) {
  OwnerPhase(s.borrowed_communicator(),[&]{
    if(a.origin!=std::array<Size,2>{0,0}||a.shape!=a.global_shape)
      throw std::invalid_argument("boundary norm requires full origin-zero view");
    if(column_weights&&column_weights->size()!=(adjoint?a.shape[0]:a.shape[1]))
      throw std::invalid_argument("boundary norm weight dimensions differ");
  });
  const auto l=s.LocalLayout(a.global_shape,a.tile);long double local=0,total=0;
  if(!column_weights){
    local=detail::LocalComplexNormSquared(a.data,l.local_rows,l.local_columns,a.leading_dimension);
  }else{
    const Size active=detail::local_scan::ActiveCount(a.data,l.local_rows,l.local_columns,a.leading_dimension);
    std::array<long double,detail::kMaximumLocalRanges> partials{};
    detail::ForLocalRanges(active,detail::kLocalScanGrain,[&](Size first,Size last,Size part) noexcept {
      long double sum=0;
      for(Size at=first;at<last;++at){
        const Size i=at%l.local_rows,j=at/l.local_rows;
        const auto z=a.data[j*a.leading_dimension+i];
        const Size col=adjoint?GlobalIndex(i,l.process_row,s.grid()[0],a.tile):GlobalIndex(j,l.process_column,s.grid()[1],a.tile);
        const long double w=(*column_weights)[col];
        const long double re=static_cast<long double>(z.real)*w,im=static_cast<long double>(z.imag)*w;
        sum+=re*re+im*im;
      }
      partials[part]=sum;
    });
    const auto chunks=detail::LocalRangeCount(active,detail::kLocalScanGrain);
    for(Size part=0;part<chunks;++part)local+=partials[part];
  }
  MPI_Allreduce(&local,&total,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator());
  if(!std::isfinite(total)||total<0)throw std::runtime_error("nonfinite boundary norm");
  const long double count=8*static_cast<long double>(a.shape[0])*a.shape[1]+s.logical_size()+32;
  return std::sqrt(total)*(1+Gamma(count,std::numeric_limits<long double>::epsilon()/2));
}
// Scope one instance to one certificate over immutable A/U/V/sigma. Never
// carry it across retries or tensor mutations. Input lifetime and full layout
// are part of the key; mutable product outputs must not be entered here.
class OperandNorms {
 public:
  explicit OperandNorms(const ScalapackNativeGemm& session):session_(session){}
  long double Get(const NativeGemmMatrixView& a,const std::vector<double>* weights=nullptr,bool adjoint=false){
    for(Size i=0;i<used_;++i){const auto& row=rows_[i];
      if(SamePartialInput(row.view,a)&&row.weights==weights&&row.adjoint==adjoint)return row.value;
    }
    const auto value=NormUpper(session_,a,weights,adjoint);++scans_;
    if(used_<rows_.size())rows_[used_++]={a,weights,adjoint,value};
    return value;
  }
  Size scans()const{return scans_;}
 private:
  struct Entry {NativeGemmMatrixView view;const std::vector<double>* weights=nullptr;bool adjoint=false;long double value=0;};
  const ScalapackNativeGemm& session_;
  std::array<Entry,8> rows_{};
  Size used_=0,scans_=0;
};
struct Product {
  NativeGemmMatrixView value;
  long double error=0,weighted_error=0;
};
inline Product ControlledProduct(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a,
    NativeGemmOperation ao,const NativeGemmMatrixView& b,NativeGemmOperation bo,
    Size panel,const std::vector<double>* weights=nullptr,OperandNorms* norms=nullptr) {
  const bool ah=ao==NativeGemmOperation::kConjugateTranspose,bh=bo==NativeGemmOperation::kConjugateTranspose;
  const Size m=a.shape[ah?1:0],inner=a.shape[ah?0:1],n=b.shape[bh?0:1];
  OwnerPhase(s.borrowed_communicator(),[&]{
    if(!panel||inner!=b.shape[bh?1:0]||a.tile!=b.tile||
       (ao!=NativeGemmOperation::kNoTranspose&&!ah)||(bo!=NativeGemmOperation::kNoTranspose&&!bh))
      throw std::invalid_argument("invalid boundary product geometry");
    if(weights&&weights->size()!=n)throw std::invalid_argument("invalid boundary product weights");
  });
  const auto na=norms?norms->Get(a):NormUpper(s,a);
  const auto nb=norms?norms->Get(b):NormUpper(s,b);
  const auto nwb=weights?(norms?norms->Get(b,weights,bh):NormUpper(s,b,weights,bh)):nb;
  Product out;out.value=AllocateCollective(s,{m,n},a.tile);
  auto partial=AllocateCollective(s,{m,n},a.tile);
  const auto l=s.LocalLayout(out.value.global_shape,a.tile);
  std::vector<long double> real,imag;
  std::optional<local::MemoryReservation> lease;
  OwnerPhase(s.borrowed_communicator(),[&]{
    const auto count=local::CheckedMultiply({l.local_rows,l.local_columns});
    lease.emplace(s.ledger()->ReserveWorkspace(local::CheckedMultiply({count,Size{2},sizeof(long double)})));
    real.assign(count,0);imag.assign(count,0);
  });
  if(inner){
    auto av=a,bv=b;const Size ax=ah?0:1,bx=bh?1:0;
    av.shape[ax]=std::min(panel,inner);bv.shape[bx]=av.shape[ax];
    NativeGemmPanelSequence sequence;
    sequence.count=inner/panel+(inner%panel!=0);
    sequence.origin_steps[0][ax]=panel;sequence.origin_steps[1][bx]=panel;
    sequence.final_shapes[0][ax]=inner%panel?inner%panel:panel;
    sequence.final_shapes[1][bx]=sequence.final_shapes[0][ax];
    const bool trace=!s.logical_rank()&&std::getenv("SAM_ZN_PARTIAL_TRACE");
    double last_report=trace?MPI_Wtime():0,accumulation_seconds=0;
    NativeGemmStatistics local_statistics;
    auto* statistics=ResolveNativeGemmStatistics(nullptr);
    if(!statistics&&trace)statistics=&local_statistics;
    const auto before=statistics?*statistics:NativeGemmStatistics{};
    NativeGemmPanelCallbacks callbacks;
    OwnerPhase(s.borrowed_communicator(),[&]{
      callbacks.before_frame=[](Size){};
      callbacks.after_frame=[&](Size frame){
        const double begin=trace?MPI_Wtime():0;
        sam::platform::detail::AccumulateBoundaryPanel(partial.data,l.local_rows,
            l.local_columns,partial.leading_dimension,real,imag);
        if(trace){
          const double now=MPI_Wtime();accumulation_seconds+=now-begin;
          if(now-last_report>=30){
            std::fprintf(stderr,"[sam.zn_boundary_product_progress] scope=rank_local rows=%zu inner=%zu columns=%zu panel=%zu completed_panels=%zu total_panels=%zu\n",
                m,inner,n,panel,frame+1,sequence.count);std::fflush(stderr);last_report=now;
          }
        }
      };
    });
    // Generic streaming callbacks retain per-frame input/output finite checks
    // and collective failure propagation. Descriptors and exact metadata are
    // prepared once; no panel order, GEMM operand or arithmetic bound changes.
    s.MultiplyRegularPanels(ao,bo,{1,0},av,bv,{0,0},partial,sequence,statistics,&callbacks);
    if(trace){
      std::fprintf(stderr,"[sam.zn_boundary_product_profile] scope=rank_local rows=%zu inner=%zu columns=%zu panel=%zu panels=%zu preparations=%llu protocol_collectives=%llu library_seconds=%.12g protocol_seconds=%.12g finite_seconds=%.12g accumulation_seconds=%.12g\n",
          m,inner,n,panel,sequence.count,
          (unsigned long long)(statistics->preparations-before.preparations),
          (unsigned long long)(statistics->protocol_collectives-before.protocol_collectives),
          statistics->library_seconds-before.library_seconds,statistics->protocol_seconds-before.protocol_seconds,
          statistics->finite_seconds-before.finite_seconds,accumulation_seconds);std::fflush(stderr);
    }
  }
  detail::ForLocalRanges(real.size(),detail::kLocalScanGrain,[&](Size first,Size last,Size) noexcept {
    for(Size at=first;at<last;++at){const Size i=at%l.local_rows,j=at/l.local_rows;
      out.value.data[j*out.value.leading_dimension+i]={static_cast<double>(real[at]),static_cast<double>(imag[at])};
    }
  });
  const long double unit=std::numeric_limits<double>::epsilon()/2;
  const long double g=Gamma(8*static_cast<long double>(std::min(panel,inner))+16,unit);
  const long double blocks=inner/panel+(inner%panel!=0);
  const long double accumulation=Gamma(blocks+2,std::numeric_limits<long double>::epsilon()/2)*(1+g);
  const long double cast=unit/(1-unit);
  const auto output_norm=NormUpper(s,out.value);
  out.error=(g+accumulation)*na*nb+cast*output_norm;
  out.weighted_error=weights?(g+accumulation)*na*nwb+cast*NormUpper(s,out.value,weights):out.error;
  if(!std::isfinite(out.error)||!std::isfinite(out.weighted_error))
    throw std::runtime_error("nonfinite boundary product error");
  return out;
}

// ||computed product - reference*diag(sigma)||F; reference is U or V*.
inline long double ResidualUpper(const ScalapackNativeGemm& s,const Product& p,
    const NativeGemmMatrixView& reference,const std::vector<double>& sigma,bool adjoint,OperandNorms* norms=nullptr) {
  auto f=reference;
  // The adjoint reference is obtained once using distributed multiplication
  // by a diagonal identity, avoiding a gather or an assumed local transpose.
  NativeGemmMatrixView transposed;
  if(adjoint){
    const Size k=reference.shape[0];auto identity=AllocateCollective(s,{k,k},reference.tile);
    const auto il=s.LocalLayout(identity.global_shape,identity.tile);
    for(Size j=0;j<il.local_columns;++j)for(Size i=0;i<il.local_rows;++i){
      const auto r=GlobalIndex(i,il.process_row,s.grid()[0],identity.tile),c=GlobalIndex(j,il.process_column,s.grid()[1],identity.tile);
      identity.data[j*identity.leading_dimension+i]={r==c?1.:0.,0.};
    }
    transposed=AllocateCollective(s,{reference.shape[1],k},reference.tile);
    s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,
        {1,0},reference,identity,{0,0},transposed);f=transposed;
  }
  const auto l=s.LocalLayout(p.value.global_shape,p.value.tile);long double sum=0,total=0;
  for(Size j=0;j<l.local_columns;++j)for(Size i=0;i<l.local_rows;++i){
    const auto col=GlobalIndex(j,l.process_column,s.grid()[1],p.value.tile);
    const auto x=p.value.data[j*p.value.leading_dimension+i],y=f.data[j*f.leading_dimension+i];
    const long double re=static_cast<long double>(x.real)-static_cast<long double>(y.real)*sigma.at(col);
    const long double im=static_cast<long double>(x.imag)-static_cast<long double>(y.imag)*sigma.at(col);
    sum+=re*re+im*im;
  }
  MPI_Allreduce(&sum,&total,1,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator());
  const long double measured=std::sqrt(total),weighted=norms?norms->Get(reference,&sigma,adjoint):NormUpper(s,reference,&sigma,adjoint);
  const long double count=8*static_cast<long double>(p.value.shape[0])*p.value.shape[1]+s.logical_size()+32;
  // Multiplication by exact0/1 identity performs an exact adjoint in normal
  // FP64 arithmetic; retain a small explicit scalar rounding allowance.
  const auto allowance=Gamma(count,std::numeric_limits<long double>::epsilon()/2)*(measured+weighted)+
      8*std::numeric_limits<double>::epsilon()*weighted;
  const auto result=measured+p.error+allowance;
  if(!std::isfinite(result))throw std::runtime_error("nonfinite two-sided residual");
  return result;
}
struct Gram {long double unweighted=0,weighted=0;};
inline Gram GramUpper(const ScalapackNativeGemm& s,const Product& p,const std::vector<double>& sigma) {
  const auto l=s.LocalLayout(p.value.global_shape,p.value.tile);long double sum[2]{},total[2]{};
  for(Size j=0;j<l.local_columns;++j)for(Size i=0;i<l.local_rows;++i){
    const auto row=GlobalIndex(i,l.process_row,s.grid()[0],p.value.tile),col=GlobalIndex(j,l.process_column,s.grid()[1],p.value.tile);
    const auto x=p.value.data[j*p.value.leading_dimension+i];
    const long double re=static_cast<long double>(x.real)-(row==col?1:0),im=x.imag;
    const long double square=re*re+im*im,w=sigma.at(col);
    sum[0]+=square;sum[1]+=square*w*w;
  }
  MPI_Allreduce(sum,total,2,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator());
  const long double count=10*static_cast<long double>(sigma.size())*sigma.size()+s.logical_size()+32;
  const auto g=Gamma(count,std::numeric_limits<long double>::epsilon()/2);
  long double norm=0;for(auto x:sigma)norm=std::hypot(norm,static_cast<long double>(x));
  Gram out{std::sqrt(total[0])+p.error+g*(std::sqrt(total[0])+std::sqrt(static_cast<long double>(sigma.size()))),
      std::sqrt(total[1])+p.weighted_error+g*(std::sqrt(total[1])+norm)};
  if(!std::isfinite(out.unweighted)||!std::isfinite(out.weighted))throw std::runtime_error("nonfinite Gram evidence");
  return out;
}
} // namespace sam::platform::experimental::boundary
