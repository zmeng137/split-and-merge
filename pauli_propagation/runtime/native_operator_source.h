#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_SOURCE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_SOURCE_H_
#include "native_mpo.h"
#include "native_column_admission.h"
#include "contracts/sha256.h"
#include "local/local_errors.h"
#include "platform/scalapack_native_tensor.h"
#include <algorithm>
#include <climits>
#include <exception>
#include <limits>
#include <optional>
#include <utility>

namespace sam::mpo_measurement {
struct PhysicalSpin {
  // Chain position and the zero-based logical site at this position.
  std::size_t index,logical_site,left_dim,right_dim;
  Sha256Digest content;
};
class PhysicalSpinCatalog {
 public:
  static std::size_t Bytes(std::size_t count) {
    return local::CheckedAdd({256,local::CheckedMultiply({count,sizeof(PhysicalSpin)+sizeof(std::size_t)})});
  }
  template<class Descriptor> PhysicalSpinCatalog(const std::shared_ptr<local::MemoryLedger>& ledger,
      std::size_t limit,std::size_t count,Sha256Digest generation,Descriptor descriptor)
      :count_(count),generation_(generation) {
    const auto bytes=Bytes(count);
    if(!count||generation==Sha256Digest{}||!ledger||limit==std::numeric_limits<std::size_t>::max()||bytes>limit)
      throw local::LocalInputError("MPO source metadata identity/count/budget");
    lease_.emplace(ledger->ReserveResident(bytes));
    spins_=std::make_unique<PhysicalSpin[]>(count);
    positions_=std::make_unique<std::size_t[]>(count);
    std::fill_n(positions_.get(),count,count);
    std::size_t previous=1;
    for(std::size_t i=0;i<count;++i) {
      const auto spin=descriptor(i);
      if(spin.index!=i||spin.logical_site>=count||positions_[spin.logical_site]!=count||
         spin.left_dim!=previous||!spin.right_dim||
         spin.left_dim>INT_MAX/2||spin.right_dim>INT_MAX/2||spin.content==Sha256Digest{})
        throw local::LocalInputError("MPO physical spin order/dimensions/content");
      (void)local::CheckedMultiply({2,spin.right_dim,2,spin.left_dim,sizeof(platform::ScalapackComplex128)});
      spins_[i]=spin;positions_[spin.logical_site]=i;previous=spin.right_dim;
      canonical_=canonical_&&spin.logical_site==i;
    }
    if(previous!=1)throw local::LocalInputError("MPO physical right boundary is not singleton");
  }
  const PhysicalSpin& operator[](std::size_t i)const {
    if(i>=count_)throw local::LocalInputError("MPO physical spin out of range");
    return spins_[i];
  }
  std::size_t size()const{return count_;}
  std::size_t PositionOf(std::size_t site)const {
    if(site>=count_)throw local::LocalInputError("MPO logical site out of range");
    return positions_[site];
  }
  // The current state-only Contract knows column order and the low-bit-first
  // layout within each column. It has no independent logical site map.
  void RequireCanonicalOrder()const {
    if(!canonical_)throw local::LocalInputError("MPO noncanonical physical source requires explicit MPS site map");
  }
  // Identity of the shared source-state generation / preparation convention.
  // Factor content and site geometry are checked separately. Giving each
  // artifact a unique generation safely prevents cross-artifact prefix hits.
  const Sha256Digest& generation()const{return generation_;}
  bool BoundTo(const std::shared_ptr<local::MemoryLedger>& ledger)const{return lease_->BelongsTo(ledger);}
 private:
  std::optional<local::MemoryReservation> lease_;
  std::unique_ptr<PhysicalSpin[]> spins_;
  std::unique_ptr<std::size_t[]> positions_;
  std::size_t count_;
  Sha256Digest generation_;
  bool canonical_=true;
};
// This tag can originate only after a successful communicator-wide vote.
class PhysicalSourceRejected final:public std::exception {
 public:
  static void Agree(MPI_Comm comm,std::exception_ptr local_error);
  bool CoordinatedOn(MPI_Comm comm)const noexcept{return team_==comm;}
  const char* what()const noexcept override {
    if(cause_){
      try{std::rethrow_exception(cause_);}
      catch(const std::exception& error){return error.what();}
      catch(...){}
    }
    return "MPO physical source rejected on executing team";
  }
 private:
  PhysicalSourceRejected(MPI_Comm team,std::exception_ptr cause)noexcept:team_(team),cause_(std::move(cause)){}
  MPI_Comm team_;
  std::exception_ptr cause_;
};
// All consumer ranks enter in matching order. The body contains only local
// allocation, I/O, decoding or validation. Collective routing is a separate
// step after this helper returns successfully on every consumer rank.
template<class F> void PhysicalSourceLocalPhase(const platform::ScalapackNativeGemm& consumer,F local_work){
  std::exception_ptr error;
  try{local_work();}catch(...){error=std::current_exception();}
  PhysicalSourceRejected::Agree(consumer.borrowed_communicator(),error);
}
class PhysicalOperatorSource {
 public:
  virtual ~PhysicalOperatorSource()=default;
  const PhysicalSpinCatalog& catalog()const{return catalog_;}
  // Only independently verified immutable content can alias a different handle.
  // A manifest digest alone does not certify bytes that have never been read.
  virtual bool VerifiedContent(std::size_t)const noexcept{return false;}
  // An authenticated fill on the query team is safe before numerical work.
  virtual bool SupportsBatchAuthentication()const noexcept{return false;}
  // Collective exclusively on consumer.borrowed_communicator(). The caller
  // allocated G[2*r+out,2*l+in] on that session, with the requested tile.
  // Fill every owned entry; never retain destination. Use PhysicalSourceLocalPhase
  // for MPI-free file setup, reads, finite/coverage/hash checks (including on
  // zero owners) before routing or returning. Never wrap an MPI call, a collective
  // loader or native_runtime::Phase in that helper. A collective failure remains fatal.
  // Extra loader workspace must fit workspace_bytes with its own ledger lease.
  virtual void Fill(const platform::ScalapackNativeGemm& consumer,std::size_t index,
      const platform::NativeDistributedTensor& destination,std::size_t frame_elements,
      std::size_t workspace_bytes)const=0;
  virtual void FillWithStatistics(const platform::ScalapackNativeGemm& consumer,std::size_t index,
      const platform::NativeDistributedTensor& destination,std::size_t frame,std::size_t workspace,Statistics&)const{
    Fill(consumer,index,destination,frame,workspace);
  }
  // A candidate session has the specified communicator rank/size. Optional
  // plans can decline before distributing a state or reserving a shared cut.
  virtual std::optional<SourceWorkspaceRejection> LoadRejection(std::size_t /*index*/,std::size_t /*rank*/,
      std::size_t /*peers*/,std::size_t /*safety*/,std::size_t /*workspace*/)const{return std::nullopt;}
 protected:
  // Local construction. Callers construct inside a phase on their original
  // team before a collective Contract. Charge any loader-specific metadata
  // separately; catalog and child teams must use the same process ledger.
  template<class Descriptor> PhysicalOperatorSource(const std::shared_ptr<local::MemoryLedger>& ledger,
      std::size_t metadata_limit,std::size_t count,Sha256Digest generation,Descriptor descriptor)
      :catalog_(ledger,metadata_limit,count,generation,descriptor){}
 private:
  const PhysicalSpinCatalog catalog_;
};
inline std::size_t SpinCount(const MpoQuery& q) {
  return q.physical_source?q.physical_source->catalog().size():q.spins.size();
}
// Borrow compact geometry without duplicating legacy coefficients. Kernel,
// subteam admission and prefix forecasts all read the same logical spin.
struct SpinDimensions {std::size_t left_dim,right_dim;};
struct ColumnSpins {
  const MpoQuery& query;
  std::size_t first;
  SpinDimensions operator[](std::size_t offset)const {
    const auto index=first+offset;
    if(query.physical_source){
      const auto& d=query.physical_source->catalog()[index];
      return {d.left_dim,d.right_dim};
    }
    const auto& t=query.spins[index];
    return {t.left_dim,t.right_dim};
  }
};

// A single noncopyable cache instance belongs to ONE live backend, source,
// column and tile. The instance dies at ColumnStep exit (before child teardown).
class ColumnFactorCache {
 public:
  ColumnFactorCache()=default;
  ColumnFactorCache(const ColumnFactorCache&)=delete;
  ColumnFactorCache& operator=(const ColumnFactorCache&)=delete;
  static std::size_t MetadataBytes(std::size_t n) {
    // Fixed slots, per-slot NativeTensorLayout axis vectors and shared allocation/control blocks.
    return local::CheckedAdd({128,local::CheckedMultiply({n,sizeof(platform::NativeDistributedTensor)+256})});
  }
  void Allocate(const std::shared_ptr<local::MemoryLedger>& ledger,std::size_t n,const void* grid,std::size_t tile) {
    if(slots_||!grid||!tile||!n)throw local::LocalInputError("MPO invalid cache scope");
    lease_.emplace(ledger->ReserveResident(MetadataBytes(n)));
    slots_=std::make_unique<platform::NativeDistributedTensor[]>(n);
    count_=n;grid_=grid;tile_=tile;
  }
  platform::NativeDistributedTensor& Slot(std::size_t i,const void* grid,std::size_t tile) {
    if(i>=count_||grid!=grid_||tile!=tile_)throw local::LocalInputError("MPO cache session/tile/index mismatch");
    return slots_[i];
  }
  bool active()const{return slots_!=nullptr;}
 private:
  std::optional<local::MemoryReservation> lease_;
  std::unique_ptr<platform::NativeDistributedTensor[]> slots_;
  std::size_t count_=0,tile_=0;
  const void* grid_=nullptr;
};
struct Statistics;
// Zero means the entire column cannot be cached under the per-rank cap.
template<class Descriptor,class Storage> std::size_t PhysicalCacheBytes(std::size_t count,
    std::size_t limit,Descriptor descriptor,Storage storage) {
  if(!limit)return 0;
  auto total=ColumnFactorCache::MetadataBytes(count);
  if(total>limit)return 0;
  for(std::size_t i=0;i<count;++i) {
    const auto d=descriptor(i);
    const auto elements=storage(2*d.right_dim,2*d.left_dim);
    if(elements>(limit-total)/sizeof(platform::ScalapackComplex128))return 0;
    total+=elements*sizeof(platform::ScalapackComplex128);
  }
  return total;
}
inline bool PhysicalCacheFits(std::size_t bytes,std::size_t kernel_resident,
    std::size_t kernel_workspace,const local::MemoryHeadroom& room){
  return bytes&&admission::Peak{}.WithLive(admission::BoundSum({kernel_resident,bytes}),kernel_workspace)
      .Fits(room.available_resident_bytes,room.available_workspace_bytes,room.available_total_bytes);
}
class PhysicalColumnFactors {
 public:
  PhysicalColumnFactors(const platform::ScalapackNativeGemm&,const PhysicalOperatorSource&,
      std::size_t first,std::size_t count,std::size_t tile,std::size_t frame,std::size_t workspace,
      std::size_t cache_limit,std::size_t kernel_resident,std::size_t kernel_workspace,Statistics&);
  const platform::NativeGemmMatrixView& Get(std::size_t offset,platform::NativeDistributedTensor& transient);
  bool caches_column()const noexcept{return cache_.active();}
 private:
  const platform::ScalapackNativeGemm& session_;
  const PhysicalOperatorSource& source_;
  std::size_t first_,count_,tile_,frame_,workspace_,cached_bytes_=0;
  Statistics& stats_;
  std::optional<local::MemoryReservation> streaming_metadata_;
  ColumnFactorCache cache_;
};
} // namespace sam::mpo_measurement
#endif
