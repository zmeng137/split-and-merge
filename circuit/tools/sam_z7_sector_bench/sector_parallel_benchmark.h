#pragma once
#include "sector_parallel_algorithm.h"
namespace sector_parallel {
inline J Comparison(const ScalapackNativeGemm& world,const AdaptiveZnSvd& reference,const AdaptiveZnSvd& candidate){
 long double nr=0,nc=0,re=0,im=0;
 for(S q=0;q<reference.sectors.size();++q){
  const auto& a=reference.sectors[q].factors;const auto& b=candidate.sectors[q].factors;
  const S ka=reference.truncation.retained_by_charge[q],kb=candidate.truncation.retained_by_charge[q];
  auto aa=Inner(world,a,a,ka,ka),bb=Inner(world,b,b,kb,kb),ab=Inner(world,a,b,ka,kb);
  nr+=aa.real;nc+=bb.real;re+=ab.real;im+=ab.imag;
 }
 Check(nr>0&&nc>0,"invalid factor norm");
 long double overlap=std::hypot(re,im)/std::sqrt(nr*nc);
 const long double distance=std::sqrt(std::max(0.L,2-2*overlap));
 const long double errr=std::abs(nr-reference.truncation.kept_weight)/reference.truncation.kept_weight;
 const long double errc=std::abs(nc-candidate.truncation.kept_weight)/candidate.truncation.kept_weight;
 const long double weight=std::abs(candidate.truncation.kept_weight-reference.truncation.kept_weight)/reference.truncation.kept_weight;
 bool pass=std::isfinite(double(distance))&&overlap<=1+1e-10L&&distance<=2e-5L&&errr<=1e-9L&&errc<=1e-9L&&weight<=1e-9L;
 return J{{"status",pass?"PASS":"FAIL"},{"phase_aligned_normalized_distance",double(distance)},
 {"unclipped_normalized_overlap_abs",double(overlap)},{"reference_norm_relative_error",double(errr)},
 {"candidate_norm_relative_error",double(errc)},{"kept_weight_relative_difference",double(weight)},
 {"distance_limit",2e-5},{"weight_limit",1e-9},{"distance_resolution_note","Around1e-8 may be unresolved by contraction cancellation; not an observable error bound."}};
}

inline AdaptiveZnSvd Run(const ScalapackNativeGemm& world,const std::vector<NativeGemmMatrixView>& input,
 const sam::local::ZnTruncationConfig& cfg,S budget,S count,bool full,const std::vector<J>& fingerprints,J& record){
 // Baseline clone is validation-only: ordinary production already owns its
 // input. Grouped redistribution is required by the new layout and is timed.
 std::vector<NativeGemmMatrixView> baseline;
 if(count==1)for(const auto& a:input)baseline.push_back(Clone(world,a));
 MPI_Barrier(world.borrowed_communicator());const double begin=MPI_Wtime();
 Groups group(world,count);group.Load(count==1?baseline:input);
 double loaded=MPI_Wtime();
 for(S q=0;q<input.size();++q){
  J hash;if(group.Owns(q))hash=Fingerprint(*group.local,group.input[q]);
  std::uint64_t pair[2]{};
  if(group.Owns(q)){pair[0]=hash.at("xor").get<std::uint64_t>();pair[1]=hash.at("sum").get<std::uint64_t>();}
  Mpi(MPI_Bcast(pair,2,MPI_UINT64_T,int(group.starts[q%count]),world.borrowed_communicator()));
  Check(pair[0]==fingerprints[q].at("xor").get<std::uint64_t>()&&pair[1]==fingerprints[q].at("sum").get<std::uint64_t>(),"benchmark input changed during redistribution");
 }
 const double validated=MPI_Wtime(),verification_seconds=validated-loaded;
 AdaptiveZnSvd result;
 if(count==1&&!full)result=FactorizeAdaptiveZn(world,group.input,cfg,budget);
 else result=FactorizeGroupedZn(world,input,cfg,budget,group,full);
 double solved=MPI_Wtime();
 if(count>1){
  for(S q=0;q<input.size();++q){
   const S k=result.truncation.retained_by_charge[q];if(!k)continue;
   auto& factors=result.sectors[q].factors;
   auto left=AllocateCollective(world,{input[q].shape[0],k},input[q].tile);
   auto right=AllocateCollective(world,{k,input[q].shape[1]},input[q].tile);
   Redistribute(world,group.Owns(q)?group.local:nullptr,group.Owns(q)?&factors.u:nullptr,left.shape,left.tile,world.grid(),0,&left);
   Redistribute(world,group.Owns(q)?group.local:nullptr,group.Owns(q)?&factors.vh:nullptr,right.shape,right.tile,world.grid(),0,&right);
   factors.u=std::move(left);factors.vh=std::move(right);
  }
 }
 double gathered=MPI_Wtime();
 // Adaptive input is preserved unless the solver fell back to full SVD.
 // Full-SVD input fingerprints are checked before consuming, below in a
 // separate transfer-only smoke check; no checksum is inferred afterward.
 group.Clear();baseline.clear();
 double times[5]{loaded-begin,solved-validated,gathered-solved,MPI_Wtime()-gathered,MPI_Wtime()-begin-verification_seconds},maximum[5]{};
 Mpi(MPI_Allreduce(times,maximum,5,MPI_DOUBLE,MPI_MAX,world.borrowed_communicator()));
 record=J{{"groups",count},{"force_complete",full},{"world_grid",world.grid()},{"group_ranks",group.sizes},{"group_grids",group.grids},
 {"setup_and_input_redistribution_seconds",maximum[0]},{"solver_and_global_selection_seconds",maximum[1]},
 {"output_redistribution_seconds",maximum[2]},{"cleanup_seconds",maximum[3]},{"total_seconds",maximum[4]},
 {"input_fingerprint_validation","PASS"},{"excluded_input_validation_seconds_rank0",verification_seconds},
 {"retained_by_sector",result.truncation.retained_by_charge},{"attempts",result.attempts},{"complete",result.complete},
 {"fallback",result.fallback_reason},{"cutoff_band_distance_bound",result.cutoff_band_distance_bound},
 {"kept_weight",double(result.truncation.kept_weight)},{"total_weight",double(result.truncation.total_weight)}};
 return result;
}

inline void CheckTransfers(const ScalapackNativeGemm& world,const std::vector<NativeGemmMatrixView>& input,
 const std::vector<J>& identity,S count){
 Groups group(world,count);group.Load(input);
 for(S q=0;q<input.size();++q){
  J hash;if(group.Owns(q))hash=Fingerprint(*group.local,group.input[q]);
  std::uint64_t pair[2]{};
  if(group.Owns(q)){pair[0]=hash.at("xor").get<std::uint64_t>();pair[1]=hash.at("sum").get<std::uint64_t>();}
  Mpi(MPI_Bcast(pair,2,MPI_UINT64_T,int(group.starts[q%count]),world.borrowed_communicator()));
  Check(pair[0]==identity[q].at("xor").get<std::uint64_t>()&&pair[1]==identity[q].at("sum").get<std::uint64_t>(),"group input transfer changed bytes or coordinates");
  auto back=AllocateCollective(world,input[q].shape,input[q].tile);
  Redistribute(world,group.Owns(q)?group.local:nullptr,group.Owns(q)?&group.input[q]:nullptr,back.shape,back.tile,world.grid(),0,&back);
  Check(Fingerprint(world,back)==identity[q],"roundtrip matrix transfer changed bytes or coordinates");
 }
}

inline J Benchmark(const ScalapackNativeGemm& world,const std::vector<NativeGemmMatrixView>& input,
 const sam::local::ZnTruncationConfig& cfg,S budget,const fs::path& dir,const std::string& label,bool transfer_smoke=false){
 OwnerPhase(world.borrowed_communicator(),[&]{if(!world.logical_rank())Check(fs::create_directory(dir),"benchmark output already exists");});
 J all{{"schema","sam.sector_parallel.v1"},{"case",label},{"chi",cfg.dmax},{"ranks",world.logical_size()},
 {"nodes",world.logical_size()/16},{"threads",16},{"distance_limit",2e-5},{"cases",J::array()},
 {"timing_scope","Setup, input redistribution, per-sector solver, unchanged global chi/residual/cutoff rules, factor compaction, output redistribution and cleanup. Baseline cloning and numerical comparison excluded."},
 {"full_case_scope","Forced complete-SVD path on the same captured input; isolates full-fallback work. Does not claim a naturally triggered late-step fallback."}};
 std::vector<J> identity;J inputs=J::array();
 for(const auto& a:input){auto hash=Fingerprint(world,a);identity.push_back(hash);inputs.push_back(J{{"shape",a.shape},{"fingerprint",hash}});}
 all["inputs"]=inputs;if(!world.logical_rank())Write(dir/"input.json",all);
 if(transfer_smoke){
  for(S count:{S{3},S{7}})CheckTransfers(world,input,identity,count);
  if(!world.logical_rank())Write(dir/"transfer-check.json",J{{"status","PASS"},{"groups",{3,7}},{"check","Exact coordinate-sensitive fingerprints after forward and roundtrip redistribution"}});
 }
 bool passed=true;
 for(bool full:{false,true}){
  AdaptiveZnSvd reference;double baseline=0;
  for(S count:{S{1},S{3},S{7}}){
   const std::string name=std::string(full?"complete":"adaptive")+"-g"+std::to_string(count);
   if(!world.logical_rank())std::cerr<<"SECTOR_BENCH begin "<<name<<std::endl;
   J record;auto candidate=Run(world,input,cfg,budget,count,full,identity,record);
   if(count==1){baseline=record.at("total_seconds");record["comparison"]=Comparison(world,candidate,candidate);}
   else record["comparison"]=Comparison(world,reference,candidate);
   bool ok=record["comparison"]["status"]=="PASS";
   record["status"]=ok?"PASS":"FAIL";record["case"]=name;record["speedup_vs_same_resource_sequential"]=baseline/record.at("total_seconds").get<double>();
   all["cases"].push_back(record);passed=passed&&ok;
   if(!world.logical_rank()){Write(dir/(name+".json"),record);std::cerr<<"SECTOR_BENCH end "<<name<<" status="<<record["status"]<<" seconds="<<record["total_seconds"]<<" speedup="<<record["speedup_vs_same_resource_sequential"]<<std::endl;}
   if(count==1)reference=std::move(candidate);
  }
 }
 all["status"]=passed?"PASS":"FAIL";
 if(!world.logical_rank())Write(dir/"acceptance.json",all);
 return all;
}
} // namespace sector_parallel
