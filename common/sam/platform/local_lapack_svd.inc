// Conservative LAPACK S-mode RWORK, including the older +7*k bound.
inline S LocalSvdRealCount(S k,S longest){
  const auto square=Mul(k,k);
  return std::max(Add(Mul(5,square),Mul(7,k)),Add(Add(Mul(2,Mul(longest,k)),Mul(2,square)),k));
}
struct LocalSvdWorkspace {
  int length=0;
  S real_count=0,int_count=0,bytes=0;
};
LocalSvdWorkspace QueryLocalSvdWorkspace(int m,int n){
  const int k=std::min(m,n),query_length=-1;
  // Validate every fixed workspace offset before the Fortran query itself.
  LocalSvdWorkspace plan;
  plan.real_count=LocalSvdRealCount(S(k),S(std::max(m,n)));Integer(plan.real_count);
  plan.int_count=Mul(8,S(k));Integer(plan.int_count);
  int info=0,integers=0;N matrix{},u{},vh{},work{};double sigma=0,real=0;
  zgesdd_("S",&m,&n,&matrix,&m,&sigma,&u,&m,&vh,&k,&work,&query_length,&real,&integers,&info);
  if(info)throw sam::local::NumericalFailure("singleton SVD workspace query failed");
  plan.length=Integer(WorkSize(work.real));
  plan.bytes=sam::local::CheckedAdd({Mul(S(plan.length),sizeof(N)),
      Mul(plan.real_count,sizeof(double)),Mul(plan.int_count,sizeof(int))});
  return plan;
}
enum class LocalSvdUse { kCalibratedComplete,kSector };
// Exact singleton-core LAPACK backend. Input and full economy factors retain the same
// storage/lifetime model as PZGESVD; all LAPACK work belongs to the memory ledger.
template<void (*CheckInput)(const ScalapackNativeGemm&,const NativeGemmMatrixView&)>
NativeSvdResult LocalLapackSvd(const ScalapackNativeGemm& s,
    const NativeGemmMatrixView& a,S maximum_vectors,S workspace_limit,
    LocalSvdUse use=LocalSvdUse::kCalibratedComplete){
  const auto comm=s.borrowed_communicator();NativeSvdResult result;
  std::optional<sam::local::MemoryReservation> safety;
  Workspace<N> work;Workspace<double> real_work;Workspace<int> iwork;
  int m=0,n=0,k=0,lda=0,ldu=0,ldv=0;S keep=0;
  LocalSvdWorkspace plan;
  Phase(comm,[&]{
    Require(s.logical_size()==1&&s.grid()[0]==1&&s.grid()[1]==1,"local SVD requires singleton grid");
    CheckInput(s,a);Require(maximum_vectors>0,"local SVD vector limit is zero");
    if(use==LocalSvdUse::kSector&&a.shape[0]==a.shape[1]){
      Require(local::ZnProjectedCoreShapeFits(a.shape[0],a.tile,s.grid(),false),
          "projected singleton SVD exceeds LP64 workspace indices");
    }else{
      Require(a.shape[0]&&a.shape[1]&&std::max(a.shape[0],a.shape[1])<=8192,
          "local complete/rectangular SVD exceeds its calibrated range");
    }
    safety.emplace(s.ledger()->ReserveWorkspace(s.safety_reserve_bytes()));
    m=Integer(a.shape[0]);n=Integer(a.shape[1]);k=std::min(m,n);lda=Integer(a.leading_dimension);keep=std::min(maximum_vectors,S(k));
    plan=QueryLocalSvdWorkspace(m,n);
    RequireSvdWorkspace(plan.bytes,workspace_limit,m,n,s.grid(),a.tile,"local-provider");
    result.spectrum_lease=std::make_shared<sam::local::MemoryReservation>(s.ledger()->ReserveResident(Mul(S(k),sizeof(double))));
    result.singular_values.resize(S(k));Require(result.singular_values.capacity()==S(k),"local SVD spectrum reservation mismatch");
    result.u=Allocate(s,{S(m),S(k)},a.tile);result.vh=Allocate(s,{S(k),S(n)},a.tile);
    ldu=Integer(result.u.leading_dimension);ldv=Integer(result.vh.leading_dimension);
    real_work.Allocate(s,plan.real_count);iwork.Allocate(s,plan.int_count);
    work.Allocate(s,S(plan.length));
  });
  Metadata(comm,a,77,maximum_vectors,workspace_limit);
  int info=0;
  const double begin=MPI_Wtime();
  {benchmark::ScopedFactorStage timing(benchmark::FactorStage::kNativeSvd);
    zgesdd_("S",&m,&n,a.data,&lda,result.singular_values.data(),result.u.data,&ldu,result.vh.data,&ldv,work.values.get(),&plan.length,real_work.values.get(),iwork.values.get(),&info);
    Info(comm,info);
  }
  Phase(comm,[&]{for(S i=0;i<result.singular_values.size();++i){const auto v=result.singular_values[i];Require(std::isfinite(v)&&v>=0&&(!i||v<=result.singular_values[i-1]),"local SVD invalid spectrum");}FiniteView(s,result.u);FiniteView(s,result.vh);});
  if(use==LocalSvdUse::kCalibratedComplete)std::fprintf(stderr,"{\"schema\":\"sam.local-core-svd.v1\",\"m\":%d,\"n\":%d,\"keep\":%zu,\"seconds\":%.17g,\"workspace_bytes\":%zu,\"status\":\"PASS\"}\n",m,n,keep,MPI_Wtime()-begin,plan.bytes);
  work.Release();real_work.Release();iwork.Release();
  CompactPrefix<ValidateStructure>(s,result.u,{S(m),keep});
  CompactPrefix<ValidateStructure>(s,result.vh,{keep,S(n)});
  return result;
}
