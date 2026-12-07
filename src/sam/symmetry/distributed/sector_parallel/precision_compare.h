#pragma once
#include "scaling_matrix_io.h"
#include <iomanip>
#include <iostream>
namespace precision_check {
using namespace sam_scaling;
inline NativeGemmMatrixView Clone(const ScalapackNativeGemm& s,const NativeGemmMatrixView& a){
 auto b=experimental::AllocateCollective(s,a.shape,a.tile);auto l=s.LocalLayout(a.global_shape,a.tile);
 for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i)b.data[j*b.leading_dimension+i]=a.data[j*a.leading_dimension+i];
 return b;
}
struct InnerResult{long double real=0,imag=0;};
inline InnerResult Inner(const ScalapackNativeGemm& s,const NativeSvdResult& a,const NativeSvdResult& b,S ka,S kb){
 if(!ka||!kb)return {};
 auto left=experimental::AllocateCollective(s,{ka,kb},a.u.tile);
 auto right=experimental::AllocateCollective(s,{ka,kb},a.u.tile);
 s.Multiply(NativeGemmOperation::kConjugateTranspose,NativeGemmOperation::kNoTranspose,{1,0},a.u,b.u,{0,0},left);
 s.Multiply(NativeGemmOperation::kNoTranspose,NativeGemmOperation::kConjugateTranspose,{1,0},a.vh,b.vh,{0,0},right);
 auto l=s.LocalLayout(left.global_shape,left.tile);long double local[2]{},sum[2]{};
 for(S j=0;j<l.local_columns;++j)for(S i=0;i<l.local_rows;++i){
  S row=experimental::GlobalIndex(i,l.process_row,s.grid()[0],left.tile),col=experimental::GlobalIndex(j,l.process_column,s.grid()[1],left.tile);
  auto x=left.data[j*left.leading_dimension+i],y=right.data[j*right.leading_dimension+i];
  long double w=static_cast<long double>(a.singular_values[row])*b.singular_values[col];
  local[0]+=w*(static_cast<long double>(x.real)*y.real+static_cast<long double>(x.imag)*y.imag);
  local[1]+=w*(static_cast<long double>(x.imag)*y.real-static_cast<long double>(x.real)*y.imag);
 }
 Mpi(MPI_Allreduce(local,sum,2,MPI_LONG_DOUBLE,MPI_SUM,s.borrowed_communicator()));return {sum[0],sum[1]};
}
inline J Compare(const ScalapackNativeGemm& s,const std::vector<NativeGemmMatrixView>& input,
 const sam::local::ZnTruncationConfig& cfg,S budget,const fs::path& file,const std::string& label,
 const std::vector<std::vector<double>>& known={}){
 Check(!input.empty(),"empty input");J record{{"case",label},{"chi",cfg.dmax},{"grid",s.grid()},{"ranks",s.logical_size()},
 {"comparison","same input; unchanged v15 adaptive backend versus complete per-sector SVD plus original global selector"},
 {"distance_limit",2e-5},{"timing_scope","factorization, checks, retries, cutoff selection and compaction; cloning and validation contraction excluded"}};
 std::vector<NativeGemmMatrixView> copies;J identities=J::array();long double total=0;
 for(auto& a:input){auto w=experimental::NormSquared(s,a);total+=w;identities.push_back(J{{"shape",a.shape},{"fingerprint",Fingerprint(s,a)},{"norm_squared",double(w)}});copies.push_back(Clone(s,a));}
 record["inputs"]=identities;
 if(!s.logical_rank()){Write(file.string()+".input",record);std::cerr<<"PRECISION partial begin "<<label<<std::endl;}
 auto adaptive=experimental::FactorizeAdaptiveZn(s,copies,cfg,budget);copies.clear();
 record["partial_seconds"]=adaptive.seconds;record["partial_retained"]=adaptive.truncation.retained_by_charge;
 record["partial_fallback"]=adaptive.fallback_reason;record["cutoff_band_distance"]=adaptive.cutoff_band_distance_bound;
 record["cutoff_band_weight"]=double(adaptive.cutoff_band_weight);record["attempts"]=adaptive.attempts;record["complete_sectors"]=adaptive.complete;
 record["partial_kept_weight"]=double(adaptive.truncation.kept_weight);
 if(!s.logical_rank()){Write(file.string()+".partial",record);std::cerr<<"PRECISION full begin "<<label<<std::endl;}
 std::vector<NativeSvdResult> full(input.size());std::vector<std::vector<double>> spectra(input.size());
 MPI_Barrier(s.borrowed_communicator());double begin=MPI_Wtime();
 for(S q=0;q<input.size();++q){
  if(!s.logical_rank())std::cerr<<"PRECISION full q="<<q<<std::endl;
  full[q]=FactorizeScalapackNativeBalancedSvdConsuming(s,input[q],std::min(cfg.dmax,std::min(input[q].shape[0],input[q].shape[1])),budget);
  spectra[q]=full[q].singular_values;
 }
 auto exact=sam::local::SelectZnTruncation(spectra,cfg);
 for(S q=0;q<full.size();++q){S k=exact.retained_by_charge[q];if(k){CompactScalapackNativePrefix(s,full[q].u,{input[q].shape[0],k});CompactScalapackNativePrefix(s,full[q].vh,{k,input[q].shape[1]});}else{full[q].u={};full[q].vh={};}}
 double elapsed=MPI_Wtime()-begin,seconds=0;MPI_Allreduce(&elapsed,&seconds,1,MPI_DOUBLE,MPI_MAX,s.borrowed_communicator());
 record["full_seconds"]=seconds;record["speedup"]=seconds/adaptive.seconds;record["full_retained"]=exact.retained_by_charge;
 record["full_kept_weight"]=double(exact.kept_weight);record["relative_kept_weight_difference"]=double((adaptive.truncation.kept_weight-exact.kept_weight)/exact.kept_weight);
 long double nr=0,nc=0,real=0,imag=0;
 for(S q=0;q<full.size();++q){
  auto kr=exact.retained_by_charge[q],kc=adaptive.truncation.retained_by_charge[q];const auto& c=adaptive.sectors[q].factors;
  auto rr=Inner(s,full[q],full[q],kr,kr),cc=Inner(s,c,c,kc,kc),rc=Inner(s,full[q],c,kr,kc);
  nr+=rr.real;nc+=cc.real;real+=rc.real;imag+=rc.imag;
 }
 Check(nr>0&&nc>0,"invalid contracted norm");const long double overlap=std::hypot(real,imag)/std::sqrt(nr*nc);
 const long double distance=std::sqrt(std::max(0.L,2-2*overlap));
 const long double nrerr=std::abs(nr-exact.kept_weight)/exact.kept_weight,ncerr=std::abs(nc-adaptive.truncation.kept_weight)/adaptive.truncation.kept_weight;
 record["full_contracted_norm_squared"]=double(nr);record["partial_contracted_norm_squared"]=double(nc);
 record["full_factor_norm_relative_error"]=double(nrerr);record["partial_factor_norm_relative_error"]=double(ncerr);
 record["normalized_overlap_abs_unclipped"]=double(overlap);record["phase_aligned_distance_roundoff_floor"]=double(distance);
 record["distance_resolution_note"]="Contractions use complex128 factors and long-double reductions; distances around 1e-8 or below can be unresolved by cancellation.";
 bool pass=std::isfinite(double(distance))&&distance<=2e-5L&&overlap<=1+1e-10L&&nrerr<=1e-9L&&ncerr<=1e-9L&&std::abs(exact.total_weight-total)<=1e-9L*total;
 if(!known.empty()){
  auto truth=sam::local::SelectZnTruncation(known,cfg);double maxerr=0;
  for(S q=0;q<known.size();++q)for(S i=0;i<known[q].size();++i)maxerr=std::max(maxerr,std::abs(spectra[q][i]-known[q][i]));
  record["known_spectrum_max_absolute_error"]=maxerr;
  record["known_optimal_kept_weight"]=double(truth.kept_weight);
  record["partial_known_kept_relative_error"]=double(std::abs(adaptive.truncation.kept_weight-truth.kept_weight)/truth.kept_weight);
  pass=pass&&maxerr<=1e-9&&std::abs(adaptive.truncation.kept_weight-truth.kept_weight)<=1e-9L*truth.kept_weight;
 }
 record["status"]=pass?"PASS":"FAIL";
 if(!s.logical_rank()){Write(file,record);std::cerr<<"PRECISION done "<<label<<" status="<<(pass?"PASS":"FAIL")<<" distance="<<double(distance)<<" speedup="<<seconds/adaptive.seconds<<std::endl;}
 return record;
}
}
