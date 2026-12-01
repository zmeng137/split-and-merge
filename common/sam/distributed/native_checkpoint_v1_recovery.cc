#include "distributed/native_checkpoint_v1_recovery.h"
#include "contracts/sha256_stream.h"
#include "distributed/checkpoint_recovery_sha256.h"
#include "benchmark/performance_profile.h"
#include "local/local_errors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <chrono>
#include <numeric>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

namespace sam::distributed {
namespace {
using S = std::size_t;
using U = std::uint64_t;
constexpr U kRecoveryEvent = UINT64_C(0x4e4350315245434f);
void Need(bool value, const char* message) {
  if (!value) throw local::LocalInputError(message);
}
S Add(S a, S b) { return local::CheckedAdd({a,b}); }
S Mul(S a, S b) { return local::CheckedMultiply({a,b}); }
CollectiveOperationKey Key(const CollectiveTransport& t, U phase) {
  return BuildCollectiveOperationKey({t.process_group_fingerprint(),
      kRecoveryEvent, kRecoveryEvent, phase, 0});
}
template<class F> void Phase(CollectiveTransport& t, U phase, F operation) {
  std::exception_ptr error;
  auto status = NoDistributedFailure();
  try { operation(); } catch (...) {
    error = std::current_exception();
    auto code = DistributedFailureCode::kProtocolMismatch;
    try { std::rethrow_exception(error); }
    catch (const local::ResourceLimit&) { code = DistributedFailureCode::kResource; }
    catch (...) {}
    status = BuildDistributedFailure(code,t.logical_rank(),kRecoveryEvent,phase);
  }
  if (!t.Agree(Key(t,phase),status).ok()) {
    if (error) std::rethrow_exception(error);
    throw local::LocalInputError("native checkpoint recovery failed on a peer");
  }
}
S LocalExtent(S size, S tile, S coordinate, S processes) {
  const S full=size/tile, rest=size%tile;
  return Add(Add(Mul(full/processes,tile), coordinate<full%processes?tile:0),
      coordinate==full%processes?rest:0);
}
struct Mapper {
  const DistributedNativeBlockMetadata* block;
  S rows, process_row, process_column;
  std::vector<S> strides;
  Mapper(const DistributedNativeBlockMetadata* b,S r,S pr,S pc):block(b),rows(r),process_row(pr),process_column(pc){
    strides.resize(b->tensor_extents.size());S stride=1;
    for(S a=strides.size();a-->0;){strides[a]=stride;stride=Mul(stride,b->tensor_extents[a]);}
  }
  S Canonical(S ordinal) const {
    const auto& b=*block;
    const S i=ordinal%rows,j=ordinal/rows;
    S row=Add(Mul(Add(Mul(i/b.tile,b.process_grid[0]),process_row),b.tile),i%b.tile);
    S column=Add(Mul(Add(Mul(j/b.tile,b.process_grid[1]),process_column),b.tile),j%b.tile);
    // The inspected extents and cached strides bound these products. Avoid
    // zeroing a maximum-rank coordinate array for every tensor value.
    S canonical=0;
    for(S a=b.row_axes.size();a-->0;) { const auto axis=b.row_axes[a];canonical+=(row%b.tensor_extents[axis])*strides[axis];row/=b.tensor_extents[axis]; }
    for(S a=b.column_axes.size();a-->0;) { const auto axis=b.column_axes[a];canonical+=(column%b.tensor_extents[axis])*strides[axis];column/=b.tensor_extents[axis]; }
    Need(!row&&!column,"native checkpoint local ordinal exceeds matrix");
    return canonical;
  }
};
// Balanced bounding-box lookup. Physical-axis slices take one search path;
// arbitrary valid rectangular target shards retain the same interface.
class TargetIndex {
  struct Node {std::array<S,3> begin{},end{};S left=0,right=0,shard=0;bool leaf=false;};
  std::vector<Node> nodes_;
  const std::vector<RecoveryShardInput>& shards_;
  S Build(std::vector<S>& ids,S begin,S end){
    const S at=nodes_.size();nodes_.push_back({});Node node;
    node.begin.fill(std::numeric_limits<S>::max());
    for(S i=begin;i<end;++i)for(S a=0;a<3;++a){
      const auto& s=shards_[ids[i]];node.begin[a]=std::min(node.begin[a],s.begin[a]);
      node.end[a]=std::max(node.end[a],Add(s.begin[a],s.extent[a]));
    }
    if(end-begin==1){node.leaf=true;node.shard=ids[begin];}
    else{
      std::array<S,3> low{},high{};low.fill(std::numeric_limits<S>::max());
      for(S i=begin;i<end;++i)for(S a=0;a<3;++a){const auto& shard=shards_[ids[i]];
        const S center=shard.begin[a]+shard.extent[a]/2;low[a]=std::min(low[a],center);high[a]=std::max(high[a],center);}
      S axis=0;for(S a=1;a<3;++a)if(high[a]-low[a]>high[axis]-low[axis])axis=a;
      const S middle=begin+(end-begin)/2;
      std::nth_element(ids.begin()+begin,ids.begin()+middle,ids.begin()+end,[&](S a,S b){
        return shards_[a].begin[axis]+shards_[a].extent[axis]/2<shards_[b].begin[axis]+shards_[b].extent[axis]/2;});
      node.left=Build(ids,begin,middle);node.right=Build(ids,middle,end);
    }
    nodes_[at]=node;return at;
  }
  std::optional<S> Find(S node,const std::array<S,3>& index)const{
    const auto& n=nodes_[node];for(S a=0;a<3;++a)if(index[a]<n.begin[a]||index[a]>=n.end[a])return std::nullopt;
    if(n.leaf)return n.shard;
    if(auto found=Find(n.left,index))return found;
    return Find(n.right,index);
  }
 public:
  TargetIndex(const std::vector<RecoveryShardInput>& shards,std::vector<S> ids):shards_(shards){
    Need(!ids.empty(),"native recovery block has no target shards");nodes_.reserve(Mul(ids.size(),2));Build(ids,0,ids.size());
  }
  std::pair<S,S> Lookup(const LogicalBlockRecord& b,S canonical)const{
    const std::array<S,3> index{canonical/(b.extents[1]*b.extents[2]),canonical/b.extents[2]%b.extents[1],canonical%b.extents[2]};
    const auto found=Find(0,index);Need(bool(found),"native recovery target coverage has a hole");
    const auto& s=shards_[*found];return {*found,((index[0]-s.begin[0])*s.extent[1]+index[1]-s.begin[1])*s.extent[2]+index[2]-s.begin[2]};
  }
};
U ReadWord(const std::uint8_t* bytes){U word=0;for(unsigned i=0;i<8;++i)word|=U(bytes[i])<<(8*i);return word;}
void PutWord(U word,std::uint8_t* bytes){for(unsigned i=0;i<8;++i)bytes[i]=std::uint8_t(word>>(8*i));}
double ReadDouble(const std::uint8_t* bytes) {
  const U word=ReadWord(bytes);
  double result;std::memcpy(&result,&word,8);return result;
}
class SourceFile {
 public:
  SourceFile(const std::filesystem::path& path, U bytes) {
    fd_=::open(path.c_str(),O_RDONLY|O_NOFOLLOW);
    Need(fd_>=0,"native checkpoint payload open failed");
    struct stat info{};
    if(::fstat(fd_,&info)!=0||!S_ISREG(info.st_mode)||info.st_size<0||U(info.st_size)!=bytes) {
      ::close(fd_);fd_=-1;throw local::LocalInputError("native checkpoint payload changed length/type");
    }
  }
  SourceFile(const SourceFile&)=delete;
  SourceFile& operator=(const SourceFile&)=delete;
  ~SourceFile(){if(fd_>=0)::close(fd_);}
  void Read(U offset,std::uint8_t* output,S count) {
    Need(offset<=U(std::numeric_limits<off_t>::max())&&count<=U(std::numeric_limits<off_t>::max())-offset,
        "native checkpoint payload offset exceeds platform");
    while(count){const auto n=::pread(fd_,output,count,off_t(offset));if(n<0&&errno==EINTR)continue;
      Need(n>0,"native checkpoint payload read failed/truncated");output+=n;count-=S(n);offset+=U(n);}
  }
 private:int fd_=-1;
};
Sha256Digest BoundedManifestDigest(const std::filesystem::path& path, S bytes) {
  SourceFile input(path,bytes);
  sam::detail::Sha256State hash;
  std::array<std::uint8_t,65536> tile{};
  for(S offset=0;offset<bytes;){const auto count=std::min(tile.size(),bytes-offset);input.Read(offset,tile.data(),count);hash.Update(tile.data(),count);offset+=count;}
  return hash.Final();
}

void RestorePayloads(const std::filesystem::path& directory,
    const NativeCheckpointV1Manifest& source,const RecoveryPlacementPlan& target,
    CollectiveTransport& transport,const std::shared_ptr<local::MemoryLedger>& ledger,
    std::vector<std::optional<LeasedBuffer<Complex>>>& payloads,std::vector<S>& filled,
    sam::benchmark::PerformanceProfileRecorder* profile,CheckpointRecoveryReadStatistics& stats){
  using Clock=std::chrono::steady_clock;
  const auto nanos=[](Clock::time_point start){return U(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());};
  struct Chunk{S file,offset,bytes,ordinal;};
  struct Address{S shard,offset;};
  std::vector<Chunk> chunks;
  std::vector<TargetIndex> targets;
  std::vector<S> starts,offsets,cursor;
  std::vector<Mapper> maps;
  std::optional<LeasedBuffer<std::uint8_t>> tile,send,receive;
  std::optional<LeasedBuffer<Address>> addresses;
  std::optional<local::MemoryReservation> route_metadata;
  std::unique_ptr<detail::CheckpointRecoverySha256> hash;
  std::unique_ptr<SourceFile> input;
  S open_file=std::numeric_limits<S>::max();
  const S world=transport.logical_size(),rank=transport.logical_rank();
  const S tile_bytes=std::min(target.io_tile_bytes(),source.chunk_bytes);
  Phase(transport,20,[&]{
    route_metadata.emplace(ledger->ReserveWorkspace(Mul(Add(world,1),64)));
    tile.emplace(ledger,tile_bytes,local::MemoryKind::kWorkspace);
    send.emplace(ledger,Mul(tile_bytes,2),local::MemoryKind::kWorkspace);
    receive.emplace(ledger,Mul(tile_bytes,2),local::MemoryKind::kWorkspace);
    addresses.emplace(ledger,tile_bytes/16,local::MemoryKind::kWorkspace);
    offsets.resize(Add(world,1));cursor.resize(world);hash=std::make_unique<detail::CheckpointRecoverySha256>();
    stats.sha256_backend=hash->backend();stats.integrity_strategy="native-chunk-single-reader-routed";
    for(S b=0;b<source.blocks.size();++b){
      std::vector<S> ids;S count=0;
      for(S s=0;s<target.shards().size();++s)if(target.shards()[s].block_id==source.blocks[b].block_id){
        const auto& a=target.shards()[s];count=Add(count,Mul(Mul(a.extent[0],a.extent[1]),a.extent[2]));
        for(auto prior:ids){const auto& other=target.shards()[prior];bool overlaps=true;
          for(S axis=0;axis<3;++axis)overlaps=overlaps&&a.begin[axis]<Add(other.begin[axis],other.extent[axis])&&other.begin[axis]<Add(a.begin[axis],a.extent[axis]);
          Need(!overlaps,"native recovery target shards overlap");
        }ids.push_back(s);
      }
      const auto& shape=source.blocks[b].canonical_shape;
      Need(count==Mul(Mul(shape[0],shape[1]),shape[2]),"native recovery target coverage incomplete");
      targets.emplace_back(target.shards(),std::move(ids));
    }
    for(S f=0;f<source.rank_files.size();++f){
      const S bytes=source.rank_files[f].at("bytes").get<S>();stats.source_payload_bytes+=bytes;
      for(S at=0,ordinal=0;at<bytes;++ordinal){const S n=std::min(source.chunk_bytes,bytes-at);chunks.push_back({f,at,n,ordinal});at+=n;}
    }
  });
  if(profile)profile->LiveMilestone("native_recovery_read_route",0);
  auto last_progress=Clock::now();
  for(S wave=0;wave<chunks.size();){
    const S width=std::min(world,chunks.size()-wave);
    const Chunk* work=rank<width?&chunks[wave+rank]:nullptr;
    S maximum=0;for(S i=0;i<width;++i)maximum=std::max(maximum,chunks[wave+i].bytes);
    Phase(transport,21,[&]{
      starts.clear();maps.clear();starts.push_back(0);hash->Reset();
      if(work){
        if(open_file!=work->file){input=std::make_unique<SourceFile>(directory/source.rank_files[work->file].at("file").get<std::string>(),source.rank_files[work->file].at("bytes").get<U>());open_file=work->file;}
        for(S b=0;b<source.blocks.size();++b){const auto& block=source.blocks[b];
          starts.push_back(Add(starts.back(),source.rank_files[work->file].at("block_counts")[b].get<S>()));
          const auto owner=std::find(block.world_rank_by_grid_slot.begin(),block.world_rank_by_grid_slot.end(),work->file);
          const S slot=owner==block.world_rank_by_grid_slot.end()?0:S(owner-block.world_rank_by_grid_slot.begin());
          S rows=1;for(auto axis:block.row_axes)rows=Mul(rows,block.tensor_extents[axis]);
          maps.push_back({&block,LocalExtent(rows,block.tile,slot/block.process_grid[1],block.process_grid[0]),slot/block.process_grid[1],slot%block.process_grid[1]});
        }
      }
    });
    for(S done=0;done<maximum;){
      const S count=work&&done<work->bytes?std::min(tile_bytes,work->bytes-done):0;
      Phase(transport,22,[&]{
        std::fill(offsets.begin(),offsets.end(),0);
        if(count){
          auto began=Clock::now();input->Read(work->offset+done,tile->data(),count);
          stats.payload_io_nanoseconds+=nanos(began);stats.owned_chunk_read_bytes+=count;++stats.payload_read_calls;
          began=Clock::now();hash->Update(tile->data(),count);stats.checksum_nanoseconds+=nanos(began);
          began=Clock::now();
          S block=S(std::upper_bound(starts.begin(),starts.end(),(work->offset+done)/16)-starts.begin()-1);
          for(S i=0;i<count/16;++i){const S ordinal=(work->offset+done)/16+i;
            while(ordinal>=starts[block+1])++block;
            Need(std::isfinite(ReadDouble(tile->data()+16*i))&&std::isfinite(ReadDouble(tile->data()+16*i+8)),"native checkpoint has nonfinite payload");
            const auto address=targets[block].Lookup(source.header.logical_blocks[block],maps[block].Canonical(ordinal-starts[block]));
            (*addresses)[i]={address.first,address.second};
            offsets[target.shards()[address.first].owner_rank+1]+=32;
          }
          for(S peer=0;peer<world;++peer){offsets[peer+1]+=offsets[peer];cursor[peer]=offsets[peer];}
          for(S i=0;i<count/16;++i){const auto a=(*addresses)[i];auto& at=cursor[target.shards()[a.shard].owner_rank];
            PutWord(a.shard,send->data()+at);PutWord(a.offset,send->data()+at+8);
            std::memcpy(send->data()+at+16,tile->data()+16*i,16);at+=32;
          }
          stats.decode_nanoseconds+=nanos(began);
        }
      });
      const auto started=Clock::now();
      transport.ExchangeRoutedBytes(Key(transport,23),send->data(),offsets.back(),offsets,
        receive->data(),receive->size(),[&](const std::uint8_t* data,S bytes){
          Need(bytes%32==0,"native recovery route record length invalid");
          for(S at=0;at<bytes;at+=32){const U shard=ReadWord(data+at),offset=ReadWord(data+at+8);
            Need(shard<payloads.size()&&payloads[S(shard)]&&offset<payloads[S(shard)]->size(),"native recovery route target invalid");
            (*payloads[S(shard)])[S(offset)]={ReadDouble(data+at+16),ReadDouble(data+at+24)};++filled[S(shard)];
          }
          stats.owned_payload_bytes+=bytes/2;
        });
      stats.collective_nanoseconds+=nanos(started);
      if(Clock::now()-last_progress>=std::chrono::seconds(5)){
        if(profile)profile->LiveMilestone("native_recovery_read_route",S(stats.owned_chunk_read_bytes));
        last_progress=Clock::now();
      }
      done+=std::min(tile_bytes,maximum-done);
    }
    Phase(transport,24,[&]{if(work){const auto started=Clock::now();
      Need(hash->Final()==ParseSha256Hex(source.rank_files[work->file].at("chunks")[work->ordinal].get<std::string>()),"native checkpoint payload chunk digest mismatch");
      stats.checksum_nanoseconds+=nanos(started);
    }});
    wave+=width;
  }
  if(profile)profile->LiveMilestone("native_recovery_payload_verified",S(stats.owned_chunk_read_bytes));
}
}

RecoveredDistributedCheckpointV2 RecoverNativeCheckpointV1(
    const std::filesystem::path& directory, const RecoveryPlacementPlan& target,
    CollectiveTransport& transport, const std::shared_ptr<local::MemoryLedger>& ledger,
    const S maximum_metadata_bytes,
    sam::benchmark::PerformanceProfileRecorder* profile,
    CheckpointRecoveryReadStatistics* statistics) {
  CheckpointRecoveryReadStatistics local_stats;
  auto& stats=statistics?*statistics:local_stats;stats={};
  if(profile)profile->LiveMilestone("native_recovery_metadata",0);
  std::optional<NativeCheckpointV1Manifest> source;
  std::optional<local::MemoryReservation> metadata_lease;
  std::vector<std::optional<LeasedBuffer<Complex>>> payloads;
  std::vector<S> block_ordinals,filled;
  FixedMetadataWords identity, identities, checksums, gathered;
  Sha256Digest manifest_digest{};
  S metadata_file_bytes=0;
  Phase(transport,0,[&]{
    Need(ledger&&maximum_metadata_bytes&&target.io_tile_bytes()>=16&&
        target.target_world_size()==transport.logical_size(),"native recovery requires valid memory/transport authority");
    Need(std::filesystem::is_directory(std::filesystem::symlink_status(directory))&&
         std::filesystem::is_regular_file(std::filesystem::symlink_status(directory/"manifest.json")),
         "native recovery directory/manifest type invalid");
    const auto metadata_bytes=std::filesystem::file_size(directory/"manifest.json");
    if(metadata_bytes>maximum_metadata_bytes)throw local::ResourceLimit("native recovery metadata exceeds caller limit");
    // JSON DOM, typed records, identity and target-manifest temporaries coexist.
    metadata_lease.emplace(ledger->ReserveWorkspace(Add(Add(Mul(S(metadata_bytes),64),Mul(target.shards().size(),512)),69632)));
    metadata_file_bytes=S(metadata_bytes);
    manifest_digest=BoundedManifestDigest(directory/"manifest.json",metadata_file_bytes);
    source.emplace(InspectNativeCheckpointV1(directory,maximum_metadata_bytes));
    Need(BoundedManifestDigest(directory/"manifest.json",metadata_file_bytes)==manifest_digest,"native checkpoint manifest changed during inspection");
    const auto& h=source->header;
    Need(h.generation==target.expected_state_generation()&&h.partition_generation==target.expected_partition_generation()&&
         h.provenance.partition_fingerprint==target.expected_partition_fingerprint()&&h.identity.source_circuit_fingerprint==target.expected_source_circuit_fingerprint(),
         "native checkpoint target identity mismatch");
    Need(h.logical_blocks.size()==target.expected_ordered_blocks().size(),"native checkpoint target block count mismatch");
    for(S b=0;b<h.logical_blocks.size();++b)Need(h.logical_blocks[b].block_id==target.expected_ordered_blocks()[b].block_id&&h.logical_blocks[b].physical_site_ids==target.expected_ordered_blocks()[b].physical_site_ids,"native checkpoint target partition mismatch");
    identity={target.fingerprint(),h.generation,source->storage_fingerprint};
    for(S word=0;word<4;++word){U value=0;for(S i=0;i<8;++i)value|=U(manifest_digest[word*8+i])<<(i*8);identity.push_back(value);}
  });
  Phase(transport,1,[&]{identities=transport.ExchangeFixedWords(Key(transport,11),identity,identity.size());});
  Phase(transport,2,[&]{
    Need(identities.size()==Mul(identity.size(),transport.logical_size()),"native recovery identity exchange malformed");
    for(S r=0;r<transport.logical_size();++r)Need(std::equal(identity.begin(),identity.end(),identities.begin()+r*identity.size()),"native recovery source/target identity differs across ranks");
    const auto& h=source->header;
    payloads.resize(target.shards().size());filled.assign(payloads.size(),0);checksums.assign(payloads.size(),0);block_ordinals.resize(payloads.size());
    S resident=0;
    for(S s=0;s<target.shards().size();++s){const auto& shard=target.shards()[s];
      const auto found=std::find_if(h.logical_blocks.begin(),h.logical_blocks.end(),[&](const auto& b){return b.block_id==shard.block_id;});
      Need(found!=h.logical_blocks.end()&&shard.begin.size()==3&&shard.extent.size()==3,"native target shard block/rank invalid");
      block_ordinals[s]=S(found-h.logical_blocks.begin());
      const auto shape=BuildTensorShape({found->extents[0],found->extents[1],found->extents[2]},DistributedScalarType::kComplex128);
      (void)BuildTensorIndexRange(shape,shard.begin,shard.extent);
      if(shard.owner_rank==transport.logical_rank())resident=Add(resident,Mul(Mul(Mul(shard.extent[0],shard.extent[1]),shard.extent[2]),sizeof(Complex)));
    }
    for(const auto& bond:source->bond_values)resident=Add(resident,Mul(bond.size(),sizeof(double)));
    if(resident>target.per_rank_resident_byte_limits().at(transport.logical_rank()))throw local::ResourceLimit("native recovery target resident limit exceeded");
    for(S s=0;s<payloads.size();++s){const auto& shard=target.shards()[s];if(shard.owner_rank==transport.logical_rank())payloads[s].emplace(ledger,Mul(Mul(shard.extent[0],shard.extent[1]),shard.extent[2]));}
  });
  RestorePayloads(directory,*source,target,transport,ledger,payloads,filled,profile,stats);
  Phase(transport,25,[&]{
    Need(BoundedManifestDigest(directory/"manifest.json",metadata_file_bytes)==manifest_digest,"native checkpoint manifest changed during recovery");
    for(S s=0;s<payloads.size();++s)if(payloads[s]){Need(filled[s]==payloads[s]->size(),"native recovery target shard coverage incomplete");checksums[s]=ComputeComplex128Checksum(payloads[s]->values());}
  });
  Phase(transport,3,[&]{gathered=transport.ExchangeFixedWords(Key(transport,13),checksums,checksums.size());});
  std::optional<DistributedBlockMps> state;
  Phase(transport,4,[&]{
    Need(gathered.size()==Mul(checksums.size(),transport.logical_size()),"native recovery checksum exchange malformed");
    std::vector<LogicalTensorShard> manifest;std::vector<LeasedLocalTensorShardInput> locals;
    const auto& h=source->header;
    for(S s=0;s<target.shards().size();++s){const auto& shard=target.shards()[s];U checksum=0;
      for(S rank=0;rank<transport.logical_size();++rank){auto value=gathered[rank*checksums.size()+s];Need(rank==shard.owner_rank?value!=0:value==0,"native recovery checksum ownership mismatch");if(rank==shard.owner_rank)checksum=value;}
      const auto& b=h.logical_blocks[block_ordinals[s]];const auto shape=BuildTensorShape({b.extents[0],b.extents[1],b.extents[2]},DistributedScalarType::kComplex128);
      const auto logical=BuildLogicalTensorShard({shard.runtime_shard_id,shard.block_id,h.generation,shape,BuildTensorIndexRange(shape,shard.begin,shard.extent),target.target_process_group_id(),shard.owner_rank,checksum});
      manifest.push_back(logical);
      if(payloads[s])locals.push_back({shard.runtime_shard_id,std::move(*payloads[s])});
    }
    std::vector<LeasedDistributedSchmidtBondInput> bonds;
    for(S b=0;b<source->bond_values.size();++b){LeasedBuffer<double> values(ledger,source->bond_values[b].size());std::copy(source->bond_values[b].begin(),source->bond_values[b].end(),values.begin());bonds.push_back({h.logical_blocks[b].block_id,h.logical_blocks[b+1].block_id,std::move(values)});}
    state.emplace(DistributedBlockMps::CreateFormalLeased({h.provenance.partition_fingerprint,h.partition_generation,h.identity.source_circuit_fingerprint,target.expected_ordered_blocks()},h.generation,transport.logical_rank(),transport.logical_size(),std::move(manifest),std::move(locals),std::move(bonds),ledger));
  });
  return {std::move(*state),std::move(source->header)};
}
}
