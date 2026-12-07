#include "native_operator_source.h"
#include "native_mpo.h"
#include "mps/native/mpi_native_tensor_runtime.h"
namespace sam::mpo_measurement {
namespace n=platform::native_runtime;
using S=std::size_t;
void PhysicalSourceRejected::Agree(MPI_Comm comm,std::exception_ptr local_error){
  int rejected=local_error?1:0;
  n::Reduce(comm,MPI_IN_PLACE,&rejected,1,MPI_INT,MPI_MAX);
  if(rejected)throw PhysicalSourceRejected(comm,std::move(local_error));
}
PhysicalColumnFactors::PhysicalColumnFactors(const platform::ScalapackNativeGemm& session,
    const PhysicalOperatorSource& source,S first,S count,S tile,S frame,S workspace,S cache_limit,
    S kernel_resident,S kernel_workspace,Statistics& stats)
    :session_(session),source_(source),first_(first),count_(count),tile_(tile),frame_(frame),
     workspace_(workspace),stats_(stats) {
  const auto comm=session.borrowed_communicator();
  int warm=0;
  n::Phase(comm,[&]{
    const auto& catalog=source.catalog();
    n::Require(catalog.BoundTo(session.ledger())&&first<=catalog.size()&&count&&count<=catalog.size()-first,
        "MPO physical factor source session or column mismatch");
    const auto bytes=PhysicalCacheBytes(count,cache_limit,[&](S i){return catalog[first+i];},
        [&](S r,S c){return session.LocalLayout({r,c},tile).storage_elements;});
    const auto room=session.ledger()->available_headroom();
    warm=PhysicalCacheFits(bytes,kernel_resident,kernel_workspace,room);
  });
  // One column-wide vote before any rank can skip a collective load.
  n::Reduce(comm,MPI_IN_PLACE,&warm,1,MPI_INT,MPI_MIN);
  n::Phase(comm,[&]{
    if(warm){
      cache_.Allocate(session.ledger(),count,session.grid_identity(),tile);
      cached_bytes_=ColumnFactorCache::MetadataBytes(count);
      stats_.operator_cache_peak_metadata_bytes=std::max(stats_.operator_cache_peak_metadata_bytes,cached_bytes_);
    }else streaming_metadata_.emplace(session.ledger()->ReserveResident(ColumnFactorCache::MetadataBytes(1)));
  });
}
const platform::NativeGemmMatrixView& PhysicalColumnFactors::Get(S offset,platform::NativeDistributedTensor& transient){
  n::Require(offset<count_,"MPO physical factor out of column");
  auto& t=cache_.active()?cache_.Slot(offset,session_.grid_identity(),tile_):transient;
  if(cache_.active()&&t.matrix.lease){++stats_.operator_cache_hits;return t.matrix;}
  struct AcquisitionTimer {
    double& total;
    double start=MPI_Wtime();
    ~AcquisitionTimer(){total+=MPI_Wtime()-start;}
  } timer{stats_.operator_input.source_acquisition_seconds};
  if(!cache_.active())transient={};
  const auto i=first_+offset;
  const auto& d=source_.catalog()[i];
  const auto comm=session_.borrowed_communicator();
  platform::NativeTensorLayout layout;
  n::Phase(comm,[&]{
    layout={{2*d.right_dim,2*d.left_dim},{0},{1},tile_};
    // Check rank-local accounting before allocation / source collectives.
    const auto elements=session_.LocalLayout({2*d.right_dim,2*d.left_dim},tile_).storage_elements;
    (void)n::Add(stats_.operator_source_local_bytes,n::Mul(elements,sizeof(platform::ScalapackComplex128)));
  });
  t=platform::AllocateScalapackNativeTensor(session_,layout,comm);
  try{source_.FillWithStatistics(session_,i,t,frame_,workspace_,stats_);}
  catch(...){t={};throw;} // Never publish/reuse a partially filled warm slot.
  ++stats_.operator_source_loads;
  stats_.operator_source_local_bytes+=t.matrix.lease->bytes();
  if(cache_.active()){
    cached_bytes_=n::Add(cached_bytes_,t.matrix.lease->bytes());
    stats_.operator_cache_peak_bytes=std::max(stats_.operator_cache_peak_bytes,cached_bytes_);
  }
  return t.matrix;
}
} // namespace sam::mpo_measurement
