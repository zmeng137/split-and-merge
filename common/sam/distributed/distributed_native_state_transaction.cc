#include "distributed/distributed_native_state_transaction.h"
#include "distributed/collective_transport.h"
#include "distributed/distributed_partition_fingerprint.h"
#include "local/local_errors.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace sam::distributed {
namespace {
void Check(bool ok, const char* message) {
  if (!ok) throw sam::local::LocalInputError(message);
}
void Hash(std::uint64_t& h, std::uint64_t x) noexcept {
  for (unsigned i=0;i<64;i+=8) { h^=(x>>i)&255; h*=UINT64_C(1099511628211); }
}
std::size_t Add(std::size_t a,std::size_t b) {
  Check(b<=std::numeric_limits<std::size_t>::max()-a,"native resident size overflow");
  return a+b;
}
std::size_t LocalCount(std::size_t n,std::size_t tile,std::size_t slot,std::size_t slots) {
  const auto blocks=n/tile;
  return (blocks/slots + (slot<blocks%slots ? 1 : 0))*tile +
      (slot==blocks%slots ? n%tile : 0);
}
std::uint64_t ValidateStorage(const DistributedBlockMps& source,
    const DistributedPartitionIdentityInput& partition,
    const DistributedNativeMpsStorage& storage) {
  Check(storage.fingerprint()!=0,"native storage identity is absent");
  const auto& blocks=storage.blocks();
  Check(!blocks.empty() && blocks.size()==partition.ordered_blocks.size(),"native block coverage mismatch");
  std::size_t local_bytes=0;
  std::uint64_t h=UINT64_C(0x4e41544956454d50);
  Hash(h,storage.fingerprint());
  std::set<std::size_t> ids,sites;
  std::vector<std::size_t> before,after;
  for (const auto& b:source.partition_identity()->ordered_blocks())
    before.insert(before.end(),b.physical_site_ids.begin(),b.physical_site_ids.end());
  for (std::size_t b=0;b<blocks.size();++b) {
    const auto& m=blocks[b]; const auto& p=partition.ordered_blocks[b];
    Check(m.block_id==p.block_id && ids.insert(p.block_id).second &&
        !p.physical_site_ids.empty(),"native block order or identity mismatch");
    for(auto site:p.physical_site_ids) Check(sites.insert(site).second,"native physical site duplicated");
    after.insert(after.end(),p.physical_site_ids.begin(),p.physical_site_ids.end());
    Check(p.physical_site_ids.size()<std::numeric_limits<std::size_t>::digits,
        "native physical dimension overflow");
    const auto physical=std::size_t{1}<<p.physical_site_ids.size();
    Check(m.canonical_shape[0] && m.canonical_shape[1]==physical && m.canonical_shape[2],
        "native canonical block shape mismatch");
    Check(m.tensor_extents.size()==p.physical_site_ids.size()+2 &&
        m.tensor_extents.front()==m.canonical_shape[0] &&
        m.tensor_extents.back()==m.canonical_shape[2],"native tensor extents mismatch");
    for(std::size_t axis=1;axis+1<m.tensor_extents.size();++axis)
      Check(m.tensor_extents[axis]==2,"native site axis is not binary");
    std::vector<bool> seen(m.tensor_extents.size(),false);
    auto dimension=[&](const std::vector<std::size_t>& axes) {
      std::size_t n=1;
      for(auto a:axes) { Check(a<seen.size() && !seen[a],"native matrix axes are not a partition");
        seen[a]=true; n=sam::local::CheckedMultiply({n,m.tensor_extents[a]}); }
      Check(n<=INT_MAX,"native matrix exceeds LP64"); return n;
    };
    const auto rows=dimension(m.row_axes), cols=dimension(m.column_axes);
    Check(std::find(seen.begin(),seen.end(),false)==seen.end(),"native matrix axes incomplete");
    Check(m.tile && m.tile<=INT_MAX && m.process_grid[0] && m.process_grid[1] &&
        m.layout_fingerprint && m.runtime_fingerprint,"native layout identity invalid");
    const auto slots=sam::local::CheckedMultiply({m.process_grid[0],m.process_grid[1]});
    Check(slots<=source.world_size() && slots==m.world_rank_by_grid_slot.size() &&
        slots==m.owner_payload_digests.size(),"native grid ownership count mismatch");
    std::set<std::size_t> owners;
    for(std::size_t slot=0;slot<slots;++slot) {
      const auto owner=m.world_rank_by_grid_slot[slot];
      Check(owner<source.world_size() && owners.insert(owner).second &&
          m.owner_payload_digests[slot],"native owner execution receipt invalid");
      if(owner==source.logical_rank()) {
        const auto nr=LocalCount(rows,m.tile,slot/m.process_grid[1],m.process_grid[0]);
        const auto nc=LocalCount(cols,m.tile,slot%m.process_grid[1],m.process_grid[1]);
        local_bytes=Add(local_bytes,sam::local::CheckedMultiply({nr,nc,sizeof(sam::Complex)}));
      }
    }
    Check((b!=0 || m.canonical_shape[0]==1) &&
        (b+1!=blocks.size() || m.canonical_shape[2]==1) &&
        (b==0 || blocks[b-1].canonical_shape[2]==m.canonical_shape[0]),
        "native bond dimensions do not connect");
    Hash(h,m.block_id);
    for(auto x:m.canonical_shape) Hash(h,x);
    for(auto x:m.tensor_extents) Hash(h,x);
    Hash(h,m.row_axes.size());for(auto x:m.row_axes) Hash(h,x);
    Hash(h,m.column_axes.size());for(auto x:m.column_axes) Hash(h,x);
    for(auto x:m.process_grid) Hash(h,x);
    Hash(h,m.tile);for(auto x:m.world_rank_by_grid_slot) Hash(h,x);
    for(auto x:m.owner_payload_digests) Hash(h,x);
    Hash(h,m.layout_fingerprint);Hash(h,m.runtime_fingerprint);
  }
  Check(before==after,"native successor changed physical site order");
  Check(storage.local_resident_bytes()>=local_bytes,"native resident lease is smaller than local payload");
  return h;
}
void Agree(CollectiveTransport& t,std::uint64_t event,std::uint64_t generation,
    std::uint64_t phase,bool valid) {
  auto local=valid?NoDistributedFailure():BuildDistributedFailure(
      DistributedFailureCode::kProtocolMismatch,t.logical_rank(),event,phase);
  auto agreed=t.Agree(BuildCollectiveOperationKey({t.process_group_fingerprint(),
      UINT64_C(0x4e4154495645434d),event,phase,generation}),local);
  Check(local.ok() && agreed.ok(),"native state commit agreement rejected");
}
void AgreeFingerprint(CollectiveTransport& t,std::uint64_t event,
    std::uint64_t generation,std::uint64_t fingerprint) {
  FixedMetadataWords local_words;
  bool ready=true;
  try { local_words.push_back(fingerprint); } catch (...) { ready=false; }
  Agree(t,event,generation,1,ready);
  const auto words=t.ExchangeFixedWords(BuildCollectiveOperationKey({t.process_group_fingerprint(),
      UINT64_C(0x4e4154495645434d),event,2,generation}),local_words,1);
  bool same=words.size()==t.logical_size();
  for(auto x:words) same=same && x==fingerprint;
  Agree(t,event,generation,3,same);
}
}

DistributedNativeStateTransaction::DistributedNativeStateTransaction(DistributedBlockMps successor,
    std::shared_ptr<detail::DistributedCommitControl> control,std::uint64_t generation,
    std::uint64_t partition,std::uint64_t storage,std::uint64_t fingerprint) noexcept
    :successor_(std::move(successor)),control_(std::move(control)),source_generation_(generation),
     source_partition_(partition),source_storage_(storage),fingerprint_(fingerprint) {}
DistributedNativeStateTransaction::DistributedNativeStateTransaction(DistributedNativeStateTransaction&& o) noexcept
    :successor_(std::move(o.successor_)),control_(std::move(o.control_)),active_(o.active_),
     source_generation_(o.source_generation_),source_partition_(o.source_partition_),
     source_storage_(o.source_storage_),fingerprint_(o.fingerprint_) { o.active_=false; }
DistributedNativeStateTransaction& DistributedNativeStateTransaction::operator=(DistributedNativeStateTransaction&& o) noexcept {
  if(this!=&o) { Release(); successor_=std::move(o.successor_);control_=std::move(o.control_);
    active_=o.active_;source_generation_=o.source_generation_;source_partition_=o.source_partition_;
    source_storage_=o.source_storage_;fingerprint_=o.fingerprint_;o.active_=false; }
  return *this;
}
DistributedNativeStateTransaction::~DistributedNativeStateTransaction() { Release(); }
void DistributedNativeStateTransaction::Release() noexcept {
  if(active_) { detail::ReleaseDistributedCommitControl(control_);active_=false; }
}
bool DistributedNativeStateTransaction::Matches(const DistributedBlockMps& s) const noexcept {
  return active_ && s.commit_control_==control_ && s.formal_bound() &&
      s.state_generation()==source_generation_ && s.partition_identity()->fingerprint()==source_partition_ &&
      s.storage_fingerprint()==source_storage_;
}
DistributedNativeStateTransaction DistributedNativeStateTransaction::Build(
    const DistributedBlockMps& source,NativeStateTransition transition,
    DistributedPartitionIdentityInput partition,std::shared_ptr<const DistributedNativeMpsStorage> native,
    std::optional<std::vector<LeasedDistributedSchmidtBondInput>> replacement,
    std::uint64_t execution,const std::shared_ptr<sam::local::MemoryLedger>& ledger) {
  Check(source.formal_bound() && ledger && ledger==source.ledger_ && native &&
      native->ledger()==ledger && execution,"native transaction source/storage binding invalid");
  Check(partition.source_circuit_fingerprint==source.source_circuit_fingerprint(),"native source circuit changed");
  auto pf=detail::ComputeDistributedPartitionFingerprint(partition);
  auto generation=source.state_generation();
  if(transition==NativeStateTransition::kLayer || transition==NativeStateTransition::kFinalNormalization) {
    Check(pf==source.partition_identity()->fingerprint() && generation!=UINT64_MAX,"native layer generation or partition invalid");++generation;
  } else {
    Check(transition==NativeStateTransition::kRegroup && source.partition_generation()!=UINT64_MAX &&
        partition.partition_generation==source.partition_generation()+1,"native regroup partition generation invalid");
  }
  auto fingerprint=ValidateStorage(source,partition,*native);
  Hash(fingerprint,execution);Hash(fingerprint,pf);Hash(fingerprint,generation);
  Hash(fingerprint,source.storage_fingerprint());
  Hash(fingerprint,source.partition_identity()->fingerprint());
  Hash(fingerprint,source.state_generation());
  Check(detail::TryAcquireDistributedCommitControl(source.commit_control_),"native source is already bound by a transaction or snapshot");
  try {
    std::vector<DistributedSchmidtBond> bonds;
    const auto count=native->blocks().size()-1;
    Check((replacement ? replacement->size():source.bonds_.size())==count,"native bond coverage mismatch");
    std::size_t bytes=native->local_resident_bytes();
    for(std::size_t i=0;i<count;++i) {
      const auto left=native->blocks()[i].block_id,right=native->blocks()[i+1].block_id;
      const auto rank=native->blocks()[i].canonical_shape[2];
      if(replacement) {
        auto& input=(*replacement)[i];auto& values=input.singular_values;
        Check(input.left_block_id==left && input.right_block_id==right && values.size()==rank &&
            values.BelongsTo(ledger) && values.memory_kind()==sam::local::MemoryKind::kResident &&
            values.reserved_bytes()==sam::local::CheckedMultiply({values.size(),sizeof(double)}),"native replacement Schmidt lease invalid");
        std::uint64_t checksum=UINT64_C(1469598103934665603);Hash(checksum,values.size());
        for(double x:values) { Check(std::isfinite(x) && x>=0,"native Schmidt value invalid");
          std::uint64_t word;std::memcpy(&word,&x,sizeof(word));Hash(checksum,word); }
        auto released=std::move(values).ReleaseStorage();
        bonds.push_back(DistributedSchmidtBond(left,right,generation,checksum,
            detail::AdoptDistributedSchmidtBondStorage(std::move(released.values),std::move(released.reservation))));
      } else {
        const auto& old=source.bonds_[i];
        Check(old.left_block_id()==left && old.right_block_id()==right && old.singular_values().size()==rank,
            "unchanged native Schmidt dimensions differ");
        bonds.push_back(DistributedSchmidtBond(left,right,generation,old.checksum(),old.storage_));
      }
      bytes=Add(bytes,sam::local::CheckedMultiply({rank,sizeof(double)}));Hash(fingerprint,bonds.back().checksum());
    }
    Check(fingerprint!=0,"native transaction fingerprint invalid");
    auto identity=std::unique_ptr<DistributedPartitionIdentity>(new DistributedPartitionIdentity(std::move(partition),pf));
    const auto partition_generation=identity->partition_generation();
    auto successor=DistributedBlockMps(source.source_circuit_fingerprint(),partition_generation,generation,
        source.logical_rank(),source.world_size(),source.process_group_id(),{},{},std::move(identity),std::move(bonds),
        ledger,source.commit_control_,bytes,std::move(native));
    return DistributedNativeStateTransaction(std::move(successor),source.commit_control_,source.state_generation(),
        source.partition_identity()->fingerprint(),source.storage_fingerprint(),fingerprint);
  } catch(...) { detail::ReleaseDistributedCommitControl(source.commit_control_);throw; }
}
DistributedNativeStateTransaction BuildDistributedNativeStateTransaction(const DistributedBlockMps& s,
    NativeStateTransition t,DistributedPartitionIdentityInput p,std::shared_ptr<const DistributedNativeMpsStorage> n,
    std::optional<std::vector<LeasedDistributedSchmidtBondInput>> b,std::uint64_t f,
    const std::shared_ptr<sam::local::MemoryLedger>& l) {
  return DistributedNativeStateTransaction::Build(s,t,std::move(p),std::move(n),std::move(b),f,l);
}
void CommitDistributedNativeStateTransaction(DistributedBlockMps* s,DistributedNativeStateTransaction&& tx,
    CollectiveTransport& t,std::uint64_t event) {
  Agree(t,event,tx.source_generation_,0,s && event && tx.Matches(*s) &&
      s->logical_rank()==t.logical_rank() && s->world_size()==t.logical_size());
  AgreeFingerprint(t,event,tx.source_generation_,tx.fingerprint_);
  using std::swap;swap(*s,tx.successor_);tx.Release();
}
void InstallCanonicalNativeMaterialization(DistributedBlockMps* s,DistributedBlockMps canonical,
    CollectiveTransport& t,std::uint64_t event) {
  const auto generation=s?s->state_generation():0;
  bool acquired=false;
  const bool valid=s && event && s->native_storage() && canonical.formal_bound() &&
      canonical.storage_kind()==DistributedMpsStorageKind::kCanonicalShards &&
      canonical.state_generation()==generation &&
      canonical.partition_identity()->fingerprint()==s->partition_identity()->fingerprint() &&
      canonical.logical_rank()==s->logical_rank() && canonical.world_size()==s->world_size() &&
      s->logical_rank()==t.logical_rank() && s->world_size()==t.logical_size() &&
      canonical.memory_ledger()==s->memory_ledger();
  if(valid) acquired=detail::TryAcquireDistributedCommitControl(s->commit_control_);
  auto control=s?s->commit_control_:nullptr;
  try {
    Agree(t,event,generation,0,valid && acquired);
    AgreeFingerprint(t,event,generation,canonical.storage_fingerprint());
    canonical.commit_control_=control;
    using std::swap;swap(*s,canonical);
  } catch(...) { if(acquired) detail::ReleaseDistributedCommitControl(control);throw; }
  detail::ReleaseDistributedCommitControl(control);
}
}  // namespace sam::distributed
