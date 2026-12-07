#include "native_operator_io.h"
#include "native_operator_source.h"
#include "native_operator_read_geometry.h"
#include "mps/native/mpi_native_tensor_runtime.h"

namespace sam::mpo_measurement::artifact {
namespace {
namespace n=platform::native_runtime;
using Session=platform::ScalapackNativeGemm;
using Tensor=platform::NativeDistributedTensor;
using local::CheckedAdd;
using local::CheckedMultiply;
void Fit(Size need,Size cap,const char* what){
  if(need>cap)throw local::ResourceLimit(std::string(what)+" requires "+std::to_string(need)+", available "+std::to_string(cap));
}
void Agreed(const Session& s,const Sha256Digest& digest){
  auto root=digest;
  n::Mpi(MPI_Bcast(root.data(),32,MPI_BYTE,0,s.borrowed_communicator()));
  PhysicalSourceLocalPhase(s,[&]{n::Require(root==digest,"physical MPO opening command differs");});
}
struct LoadBuffers {
  std::optional<ShardFile> ranks;
  std::optional<ReverseIndex> rank_pages;
  std::optional<ShardReader> reader;
  std::vector<int> counts,displacements;
  std::vector<Sha256Digest> heads;
  std::vector<std::uint8_t> bytes;
};
struct LoadPlan {Size chunk_bytes,fixed;};
LoadPlan Plan(const NumericalManifest& m,Size i,Size rank,Size peers,Size safety){
  n::Require(peers&&rank<peers,"physical MPO invalid consumer rank");
  const Size chunk=CheckedMultiply({16,ReaderEntries(m,i,rank,peers)});
  const Size head=rank?0:CheckedAdd({CheckedMultiply({2,sizeof(int),peers}),
                   CheckedMultiply({sizeof(Sha256Digest),ReaderWave(m.order.size(),peers)})});
  // The donor's Route owns its frame separately. Keep safety reserved through
  // local disk I/O and routing; the caller's padded resident G is already leased.
  return {chunk,CheckedAdd({safety,chunk,head,sizeof(LoadBuffers),2048})};
}
Size MinimumLoadBytes(const LoadPlan& plan,Size peers){
  return CheckedAdd({plan.fixed,platform::NativeTensorRouteWorkspaceBytes(1,peers)});
}
class FileSource final:public PhysicalOperatorSource {
 public:
  FileSource(const Session& s,Size cap,Sha256Digest generation,Sha256Digest root_pin,NumericalManifest manifest,
             PinnedDirectory dir,local::MemoryReservation source,Size workspace)
      :PhysicalOperatorSource(s.ledger(),cap,manifest.spins.size(),generation,[&](Size i){
        const auto& spin=manifest.spins[i];return PhysicalSpin{i,spin.logical_site,spin.left_dim,spin.right_dim,spin.content};
      }),source_(std::move(source)),manifest_(std::move(manifest)),dir_(std::move(dir)),
       verified_(manifest_.spins.size(),0),workspace_(workspace),root_pin_(root_pin){}
  bool VerifiedContent(Size i)const noexcept override{return i<verified_.size()&&verified_[i];}
  bool SupportsBatchAuthentication()const noexcept override{return true;}
  std::optional<SourceWorkspaceRejection> LoadRejection(Size i,Size rank,Size peers,Size safety,
                                                       Size workspace)const override{
    const Size required=MinimumLoadBytes(Plan(manifest_,i,rank,peers,safety),peers);
    const bool wire_exceeded=peers>Size(INT_MAX)/24;
    if(!wire_exceeded&&required<=std::min(workspace,workspace_))return std::nullopt;
    return SourceWorkspaceRejection{i,rank,peers,required,workspace,workspace_,wire_exceeded};
  }
  void Fill(const Session& s,Size i,const Tensor& g,Size frame,Size workspace)const override{
    Statistics unused;FillWithStatistics(s,i,g,frame,workspace,unused);
  }
  void FillWithStatistics(const Session&,Size,const Tensor&,Size,Size,Statistics&)const override;
 private:
  local::MemoryReservation source_;
  NumericalManifest manifest_;
  PinnedDirectory dir_;
  mutable std::vector<std::uint8_t> verified_;
  Size workspace_;
  Sha256Digest root_pin_;
};
void FileSource::FillWithStatistics(const Session& s,Size i,const Tensor& dest,Size requested_frame,
                                    Size workspace,Statistics& stats)const{
  const auto comm=s.borrowed_communicator();
  Agreed(s,root_pin_);
  auto phase=[&](auto body){PhysicalSourceLocalPhase(s,body);};
  const Size rank=s.logical_rank(),peers=s.logical_size(),producers=manifest_.order.size();
  const auto& v=dest.matrix;
  auto& io=stats.operator_input;
  platform::ScalapackLocalMatrixLayout target{};
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<LoadBuffers> b;
  std::uint64_t frame=0;
  phase([&]{
    n::Require(i<verified_.size()&&requested_frame&&workspace,"invalid physical MPO load arguments");
    verified_[i]=0;
    const auto& spin=manifest_.spins[i];
    const Shape shape{2*spin.right_dim,2*spin.left_dim};
    n::Require(catalog().BoundTo(s.ledger())&&v.grid_identity==s.grid_identity()&&
      dest.layout.row_axes.size()==1&&dest.layout.row_axes[0]==0&&dest.layout.column_axes.size()==1&&
      dest.layout.column_axes[0]==1&&dest.layout.extents.size()==2&&dest.layout.extents[0]==shape[0]&&
      dest.layout.extents[1]==shape[1]&&v.tile==dest.layout.tile&&v.tile&&v.tile<=INT_MAX&&
      v.global_shape==shape&&v.origin==Shape{0,0}&&v.shape==shape&&v.lifetime&&v.lease&&
      v.lease->kind()==local::MemoryKind::kResident&&v.lease->BelongsTo(s.ledger()),"physical MPO destination binding differs");
    target=s.LocalLayout(shape,v.tile);
    n::Require(v.leading_dimension>=target.leading_dimension&&v.leading_dimension<=INT_MAX&&
      CheckedMultiply({v.leading_dimension,target.local_columns})<=v.storage_elements&&
      (!v.storage_elements||v.data)&&reinterpret_cast<std::uintptr_t>(v.data)%alignof(n::N)==0&&
      CheckedMultiply({16,v.storage_elements})<=v.lease->bytes(),"physical MPO destination capacity differs");
    const auto plan=Plan(manifest_,i,rank,peers,s.safety_reserve_bytes());
    const auto room=s.ledger()->available_headroom();
    const Size available=std::min({workspace,workspace_,room.available_workspace_bytes,
                                    room.available_total_bytes.value_or(SIZE_MAX)});
    Fit(MinimumLoadBytes(plan,peers),available,"physical MPO minimum file chunk and route");
    const Size per=CheckedAdd({56,CheckedMultiply({24,peers})});
    frame=std::min({requested_frame,(available-plan.fixed-28*peers)/per,Size(INT_MAX)/(24*peers)});
    n::Require(frame,"physical MPO minimum route exceeds MPI wire count");
    lease.emplace(s.ledger()->ReserveWorkspace(plan.fixed));
    b=std::make_unique<LoadBuffers>();
    b->bytes.resize(plan.chunk_bytes);
    if(!rank){
      const Size span=IndexBytes(producers);
      b->counts.resize(peers);b->displacements.resize(peers);
      b->heads.resize(ReaderWave(producers,peers));
      b->ranks.emplace(dir_.fd(),Kind::Ranks,0,Access::Read);
      b->rank_pages.emplace(*b->ranks,CheckedMultiply({i,span}),producers,spin.ranks_head,io.file);
    }
  });
  // Every input tuple and destination geometry must refer to the same load.
  std::array<std::uint64_t,2> selection{i,v.tile},root=selection;
  n::Mpi(MPI_Bcast(root.data(),2,MPI_UINT64_T,0,comm));
  phase([&]{n::Require(root==selection,"physical MPO consumer load disagrees");});
  n::Reduce(comm,MPI_IN_PLACE,&frame,1,MPI_UINT64_T,MPI_MIN);
  const DestinationMap map{v.shape,s.grid(),v.tile,s.rank_order()};
  Size delivered=0;
  for(Size end=producers;end;){
    const Size wave=ReaderWave(end,peers);
    phase([&]{
      if(rank)return;
      for(Size j=0;j<wave;++j){
        b->heads[j]=b->rank_pages->Next();b->counts[j]=32;b->displacements[j]=static_cast<int>(32*j);
      }
      // Only the last consecutive wave may be shorter than its predecessor.
      std::fill(b->counts.begin()+wave,b->counts.end(),0);
    });
    Sha256Digest head{};
    const auto start=MPI_Wtime();
    n::Mpi(MPI_Scatterv(b->heads.data(),b->counts.data(),b->displacements.data(),MPI_BYTE,
                        head.data(),rank<wave?32:0,MPI_BYTE,0,comm));
    io.head_scatter_seconds+=MPI_Wtime()-start;++io.head_scatter_calls;
    if(!rank)io.head_sent_bytes+=32*(wave-1);
    if(rank&&rank<wave)io.head_received_bytes+=32;
    std::uint64_t rounds=0;
    phase([&]{
      if(rank<wave){
        b->reader.emplace(dir_.fd(),manifest_,i,end-1-rank,head,io.file);
        rounds=b->reader->remaining();
      }
    });
    n::Reduce(comm,MPI_IN_PLACE,&rounds,1,MPI_UINT64_T,MPI_MAX);
    for(Size round=0;round<rounds;++round){
      VerifiedChunk chunk;
      phase([&]{
        if(b->reader&&b->reader->remaining())chunk=b->reader->Next(b->bytes);
      });
      // Safe to repeat. The donor performs a locality probe before its mapping
      // pass. Only the preceding agreed phase can move cursors or access files.
      const auto read=[&](Size k){
        const auto rc=chunk.Coordinate(k);
        const auto value=chunk.Value(k);
        return n::Entry{rc[0]+v.shape[0]*rc[1],{value.real(),value.imag()}};
      };
      const auto write=[&](Size compact,n::N value){
        const auto rows=target.local_rows;
        v.data[(compact/rows)*v.leading_dimension+compact%rows]=value;++delivered;
      };
      n::Route(comm,s.ledger(),chunk.count,static_cast<Size>(frame),read,map,write,&io.route);
      ++io.route_calls;
    }
    phase([&]{if(b->reader){b->reader->Finish();b->reader.reset();}});
    end-=wave;
  }
  phase([&]{
    if(!rank)b->ranks->Finish(CheckedMultiply({IndexBytes(producers),manifest_.spins.size()}));
    n::Require(delivered==target.local_elements,"physical MPO route coverage mismatch");
  });
  verified_[i]=1;
}
}
std::shared_ptr<const PhysicalOperatorSource> OpenPhysicalOperator(const Session& s,const std::filesystem::path& base,
    const std::string& path,const Sha256Digest& pin,const LogicalRequest& req,ReaderLimits limits,
    std::optional<local::MemoryReservation> command_lease){
  std::optional<local::MemoryReservation> input;
  std::optional<NumericalManifest> root;
  std::optional<PinnedDirectory> dir;
  Sha256Digest base_digest{},path_digest{},root_pin{};
  Size live=0;
  PhysicalSourceLocalPhase(s,[&]{
    n::Require(limits.workspace_bytes&&limits.workspace_bytes<=INT64_MAX,"physical MPO finite loader workspace required");
    live=CheckedAdd({req.Bytes(),2048,CheckedMultiply({12,base.native().size()}),CheckedMultiply({8,path.size()})});
    Fit(live,limits.metadata.metadata_bytes,"physical MPO opening references");
    if(command_lease){
      n::Require(command_lease->BelongsTo(s.ledger())&&command_lease->kind()==local::MemoryKind::kResident&&
                 command_lease->bytes()>=live,"physical MPO command lease differs");
      live=command_lease->bytes();
      Fit(live,limits.metadata.metadata_bytes,"physical MPO admitted command");
    }else input.emplace(s.ledger()->ReserveResident(live));
    base_digest=HashBytes(base.u8string());path_digest=HashBytes(path);
  });
  Agreed(s,base_digest);Agreed(s,path_digest);Agreed(s,pin);
  const std::array<std::uint64_t,3> caps{limits.metadata.wire_bytes,limits.metadata.metadata_bytes,limits.workspace_bytes};
  auto agreed=caps;
  n::Mpi(MPI_Bcast(agreed.data(),3,MPI_UINT64_T,0,s.borrowed_communicator()));
  PhysicalSourceLocalPhase(s,[&]{
    n::Require(caps==agreed,"physical MPO opening limits differ");
    auto anchor=PinnedDirectory::Anchor(base);
    auto parent=anchor.ParentOf(path);
    const auto binding=ParseBinding(ReadManifestMember(parent,Leaf(path),s.ledger(),limits.metadata,live),pin,req);
    root_pin=binding.root;
    const Size traversal=CheckedMultiply({8,binding.payload_dir.size()});
    const Size live_root=CheckedAdd({live,binding.Bytes(),traversal});
    Fit(live_root,limits.metadata.metadata_bytes,"physical MPO payload traversal");
    auto traversal_lease=s.ledger()->ReserveWorkspace(traversal);
    auto payload_parent=anchor.ParentOf(binding.payload_dir);
    dir.emplace(payload_parent.Child(Leaf(binding.payload_dir)));
    ReadReady(*dir,binding.root);
    root.emplace(ParseRoot(ReadManifestMember(*dir,"root.json",s.ledger(),limits.metadata,live_root),binding.root,req));
  });
  std::shared_ptr<const PhysicalOperatorSource> result;
  PhysicalSourceLocalPhase(s,[&]{
    const auto count=root->spins.size();
    const Size source=CheckedAdd({sizeof(FileSource),256,count});
    Fit(CheckedAdd({live,root->Bytes(),source,PhysicalSpinCatalog::Bytes(count)}),
        limits.metadata.metadata_bytes,"physical MPO complete source catalog");
    auto lease=s.ledger()->ReserveResident(source);
    result=std::make_shared<FileSource>(s,limits.metadata.metadata_bytes,req.identity.generation,root_pin,std::move(*root),
                                        std::move(*dir),std::move(lease),limits.workspace_bytes);
  });
  return result;
}
}
