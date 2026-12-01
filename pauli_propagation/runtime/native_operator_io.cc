#include "native_operator_io.h"
#include "native_operator_root.h"
#include "contracts/sha256_stream.h"
#include "platform/mpi_native_tensor_runtime.h"
#include <algorithm>
#include <cmath>

namespace sam::mpo_measurement::artifact {
namespace {
namespace n=platform::native_runtime;
using local::CheckedAdd;
using local::CheckedMultiply;
using writer_detail::Fit;
using Session=platform::ScalapackNativeGemm;
using Matrix=platform::NativeGemmMatrixView;
using Tensor=platform::NativeDistributedTensor;
Size FileEnd(Size offset,Size extra){
  const auto end=CheckedAdd({offset,extra});
  n::Require(end<=INT64_MAX,"physical MPO signed file end overflow");return end;
}
void Word(detail::Sha256State& hash,Size word){
  std::array<std::uint8_t,8> bytes{};
  for(unsigned i=0;i<8;++i)bytes[i]=std::uint8_t(std::uint64_t(word)>>(8*i));
  hash.Update(bytes.data(),bytes.size());
}
void Text(detail::Sha256State& hash,std::string_view value){
  Word(hash,value.size());hash.Update(reinterpret_cast<const std::uint8_t*>(value.data()),value.size());
}
void AgreeDigest(MPI_Comm comm,const Sha256Digest& local){
  auto expected=local;
  n::Mpi(MPI_Bcast(expected.data(),32,MPI_BYTE,0,comm));
  n::Phase(comm,[&]{n::Require(expected==local,"physical MPO producer command differs across ranks");});
}
Size ChunkWork(Size entries,Size chunk){
  return CheckedAdd({sizeof(PageWriter),sizeof(detail::Sha256State),1024,
                     CheckedMultiply({16,std::min(entries,chunk)})});
}
Size HeadWork(const Session& s){
  if(s.logical_rank())return 256;
  return CheckedAdd({1024,sizeof(PageWriter),sizeof(detail::Sha256State),
                     CheckedMultiply({2,sizeof(int),s.logical_size()}),
                     CheckedMultiply({sizeof(Sha256Digest),std::min(s.logical_size(),kEntriesPerPage)})});
}
Size MetadataBytes(const Session& s,const std::filesystem::path& base,const std::string& path,Size sites){
  // Owner stores geometry for future root; all ranks store a copy of order.
  // Includes simultaneous short-lived path encodings and setup permutations.
  return CheckedAdd({sizeof(OperatorWriter),4096,CheckedMultiply({12,base.native().size()}),
      CheckedMultiply({8,path.size()}),CheckedMultiply({2,sites,sizeof(Size)}),s.logical_size(),
      s.logical_rank()?0:CheckedMultiply({sites,sizeof(StoredSpin)})});
}
void ValidateView(const Session& s,const Matrix& v,Shape shape,Size tile){
  n::Require(v.grid_identity==s.grid_identity()&&v.shape==shape&&v.global_shape==shape&&v.origin==Shape{0,0}&&
             v.tile==tile&&v.lease&&v.lifetime&&v.lease->BelongsTo(s.ledger())&&
             v.lease->kind()==local::MemoryKind::kResident,"physical MPO writer matrix binding differs");
  const auto layout=s.LocalLayout(shape,tile);
  n::Require(v.leading_dimension>=layout.leading_dimension&&v.leading_dimension<=INT_MAX&&
             v.storage_elements>=CheckedMultiply({layout.local_columns,v.leading_dimension})&&
             (!v.storage_elements||v.data)&&reinterpret_cast<std::uintptr_t>(v.data)%alignof(platform::ScalapackComplex128)==0&&
             CheckedMultiply({v.storage_elements,16})<=v.lease->bytes(),"physical MPO writer matrix extent or lease differs");
}
Size RouteFrame(const Session& s,const WriterLimits& limits,Size resident,Size entries,bool alias){
  const auto room=s.ledger()->available_headroom();
  Fit(resident,room.available_resident_bytes,"physical MPO temporary G");
  Size available=std::min(room.available_workspace_bytes,limits.workspace_bytes);
  if(room.available_total_bytes){
    Fit(resident,*room.available_total_bytes,"physical MPO temporary G total");
    available=std::min(available,*room.available_total_bytes-resident);
  }
  Fit(std::max(ChunkWork(entries,limits.chunk_elements),HeadWork(s)),available,"physical MPO codec workspace");
  if(alias)return limits.frame_elements;
  const Size peers=s.logical_size(),fixed=CheckedAdd({s.safety_reserve_bytes(),
      sizeof(platform::NativeTensorRouteGeometry),CheckedMultiply({28,peers})});
  const Size per=CheckedAdd({56,CheckedMultiply({24,peers})});
  Fit(CheckedAdd({fixed,per}),available,"physical MPO minimum redistribution frame");
  const Size frame=std::min({limits.frame_elements,(available-fixed)/per,Size(INT_MAX)/(24*peers)});
  n::Require(frame>0,"physical MPO minimum route exceeds MPI count range");
  Fit(CheckedAdd({platform::NativeTensorRouteWorkspaceBytes(frame,peers),
                  sizeof(platform::NativeTensorRouteGeometry),s.safety_reserve_bytes()}),
      available,"physical MPO route workspace");
  return frame;
}
}
OperatorWriter::OperatorWriter(const Session& session,PayloadIdentity identity,WriterLimits limits,
                               local::MemoryReservation metadata)
    :session_(session),identity_(identity),limits_(limits),metadata_(std::move(metadata)){}
std::unique_ptr<OperatorWriter> OperatorWriter::Begin(const Session& s,const std::filesystem::path& base,
    const std::string& path,const PayloadIdentity& id,const std::vector<Size>& order,WriterLimits limits){
  const auto comm=s.borrowed_communicator();
  int actual_rank=0,actual_size=0;
  n::Mpi(MPI_Comm_rank(comm,&actual_rank));n::Mpi(MPI_Comm_size(comm,&actual_size));
  std::unique_ptr<OperatorWriter> writer;
  Sha256Digest command{};
  n::Phase(comm,[&]{
    n::Require(s.logical_rank()==Size(actual_rank)&&s.logical_size()==Size(actual_size)&&actual_size>0&&
      s.rank_order().size()==s.logical_size()&&s.grid()[0]&&s.grid()[1]&&
      CheckedMultiply({s.grid()[0],s.grid()[1]})==s.logical_size(),"physical MPO producer grid invalid");
    n::Require(order.size()&&order.size()<=INT_MAX&&id.generation!=Sha256Digest{}&&
      limits.metadata.wire_bytes&&limits.metadata.wire_bytes<=INT64_MAX&&limits.metadata.metadata_bytes&&
      limits.metadata.metadata_bytes<=INT64_MAX&&limits.workspace_bytes&&limits.workspace_bytes<=INT64_MAX&&
      limits.chunk_elements&&limits.chunk_elements<=Size(INT64_MAX)/16&&limits.frame_elements,
      "physical MPO writer identity, order or limits invalid");
    const Size bytes=MetadataBytes(s,base,path,order.size());
    Fit(bytes,limits.metadata.metadata_bytes,"physical MPO writer metadata");
    auto lease=s.ledger()->ReserveResident(bytes);
    ValidateRelativePath(path);
    std::vector<bool> seen(std::max(order.size(),s.logical_size()));
    for(const auto* permutation:{&order,&s.rank_order()}){
      std::fill(seen.begin(),seen.end(),false);
      for(auto i:*permutation){
        n::Require(i<permutation->size()&&!seen[i],"physical MPO writer invalid permutation");seen[i]=true;
      }
    }
    // Every legal spin contains at least a 2x2 matrix. Slot zero must own
    // entries, with tile one giving its smallest possible ownership. Other
    // slots can own none. Larger bond and tile demands are admitted at append.
    const Size minimum_entries=s.rank_order().front()==s.logical_rank()
        ?LocalGeometry({2,2},1,s.grid(),0).Elements():0;
    Size workspace=std::max(ChunkWork(minimum_entries,limits.chunk_elements),HeadWork(s));
    Fit(workspace,limits.workspace_bytes,"physical MPO minimum codec or head workspace");
    writer.reset(new OperatorWriter(s,id,limits,std::move(lease)));
    writer->total_index_=FileEnd(0,CheckedMultiply({order.size(),IndexBytes(s.logical_size())}));
    writer->physical_order_=order;
    if(!actual_rank){
      writer->spins_.resize(order.size());
      // Unit bonds and tile minimize the numeric fields. Head values always
      // occupy the same number of bytes. Append replaces each descriptor.
      for(Size i=0;i<order.size();++i)writer->spins_[i]={order[i],1,1,1,{},{}};
      const Size length=writer_detail::RootBytes(id,s.grid(),s.rank_order(),limits.chunk_elements,writer->spins_);
      workspace=std::max(workspace,writer_detail::RootSerializationWork(
          length,limits.metadata,limits.workspace_bytes,bytes));
    }
    // The phases are sequential, with the metadata charge live in all of them.
    // A temporary reservation checks both workspace and combined headroom.
    try{(void)s.ledger()->ReserveWorkspace(workspace);}
    catch(const local::ResourceLimit& e){
      throw local::ResourceLimit("physical MPO minimum writer workspace requires "+std::to_string(workspace)+
                                 " bytes: "+e.what());
    }
    detail::Sha256State hash;
    Text(hash,"sam.mpo.writer.begin.v1");Text(hash,base.u8string());Text(hash,path);
    for(auto pin:{&id.program,&id.prefix,&id.seed,&id.compression,&id.generation})hash.Update(pin->data(),pin->size());
    for(auto word:{limits.metadata.wire_bytes,limits.metadata.metadata_bytes,limits.workspace_bytes,limits.chunk_elements,
                   limits.frame_elements,s.grid()[0],s.grid()[1],order.size()})Word(hash,word);
    for(auto rank:s.rank_order())Word(hash,rank);
    for(auto site:order)Word(hash,site);
    command=hash.Final();
  });
  AgreeDigest(comm,command);
  n::Phase(comm,[&]{writer->parent_.emplace(PinnedDirectory::Parent(base,path));});
  n::Phase(comm,[&]{if(!actual_rank)writer->parent_->Create(Leaf(path));});
  n::Phase(comm,[&]{
    writer->directory_.emplace(writer->parent_->Child(Leaf(path)));
    auto& stats=writer->receipt_.shards;
    const int fd=writer->directory_->fd();
    writer->values_.emplace(fd,Kind::Values,actual_rank,Access::Create,&stats);
    writer->index_.emplace(fd,Kind::Chunks,actual_rank,Access::Create,&stats);
    if(!actual_rank)writer->heads_.emplace(fd,Kind::Ranks,0,Access::Create,&stats);
  });
  return writer;
}
void OperatorWriter::Enter(Size position,Size site,Size left,Size right,Size tile,Size convention){
  const auto comm=session_.borrowed_communicator();
  const bool allowed=std::exchange(active_,false); // Every exception leaves this attempt terminal.
  n::Phase(comm,[&]{
    n::Require(allowed&&position==count_&&count_<physical_order_.size()&&site==physical_order_[count_]&&
      left==previous_&&left&&right&&left<=INT_MAX/2&&right<=INT_MAX/2&&tile&&tile<=INT_MAX&&
      (count_+1<physical_order_.size()||right==1),"physical MPO append sequence or geometry invalid");
    (void)FileEnd(0,CheckedMultiply({64,left,right}));
  });
  detail::Sha256State hash;
  for(auto n:{convention,position,site,left,right,tile})Word(hash,n);
  AgreeDigest(comm,hash.Final());
}
void OperatorWriter::AppendPhysicalSpin(Size pos,Size site,Size left,Size right,const Matrix& g){
  Enter(pos,site,left,right,g.tile,1);
  Append(pos,site,left,right,g,1.);
}
void OperatorWriter::AppendNormalizedSpin(Size pos,Size site,Size left,Size right,const Tensor& input,double scale){
  Enter(pos,site,left,right,input.layout.tile,2);
  const auto comm=session_.borrowed_communicator();
  platform::NativeTensorLayout target;
  unsigned long long frame=0;
  n::Phase(comm,[&]{
    n::Require(scale==std::sqrt(2.)&&input.layout.extents==std::vector<Size>{left,2,2,right},
               "physical MPO normalized tensor convention or factor scale differs");
    ValidateView(session_,input.matrix,platform::NativeTensorMatrixShape(input.layout),input.layout.tile);
    target={{left,2,2,right},{3,1},{0,2},input.layout.tile};
    const auto geometry=session_.LocalLayout({2*right,2*left},target.tile);
    const bool alias=platform::NativeTensorMatrixLayoutEquivalent(input.layout,target);
    frame=RouteFrame(session_,limits_,alias?0:CheckedMultiply({16,geometry.storage_elements}),geometry.local_elements,alias);
  });
  n::Reduce(comm,MPI_IN_PLACE,&frame,1,MPI_UNSIGNED_LONG_LONG,MPI_MIN);
  const auto physical=platform::RedistributeScalapackNativeTensor(session_,input,session_,target,comm,
      static_cast<Size>(frame),&receipt_.layout_route);
  Append(pos,site,left,right,physical.matrix,scale);
}
void OperatorWriter::Append(Size pos,Size site,Size left,Size right,const Matrix& g,double scale){
  const auto head=WriteSpin(left,right,g,scale);
  RecordHeads(pos,site,left,right,g.tile,head);
  ++count_;previous_=right;active_=true;
}
Sha256Digest OperatorWriter::WriteSpin(Size left,Size right,const Matrix& g,double scale){
  const auto comm=session_.borrowed_communicator();
  Sha256Digest head{};
  platform::ScalapackLocalMatrixLayout local{};
  std::optional<local::MemoryReservation> codec;
  std::vector<std::uint8_t> scratch;
  n::Phase(comm,[&]{
    const Shape shape{2*right,2*left};
    ValidateView(session_,g,shape,g.tile);
    local=session_.LocalLayout(shape,g.tile);
    const LocalGeometry geometry(shape,g.tile,session_.grid(),local.process_grid_slot);
    n::Require(geometry.Elements()==local.local_elements&&geometry.Rows()==local.local_rows&&
               session_.rank_order().at(local.process_grid_slot)==session_.logical_rank(),"physical MPO producer ownership differs");
    const Size size=geometry.Elements();
    (void)RouteFrame(session_,limits_,0,size,true);
    codec.emplace(session_.ledger()->ReserveWorkspace(ChunkWork(size,limits_.chunk_elements)));
    scratch.resize(16*std::min(size,limits_.chunk_elements));
    payload_length_=FileEnd(payload_length_,CheckedMultiply({16,size}));
    index_length_=FileEnd(index_length_,IndexBytes(ChunkCount(size,limits_.chunk_elements)));
    if(!session_.logical_rank()){
      total_payload_=CheckedAdd({total_payload_,CheckedMultiply({64,left,right})});
      for(Size slot=0;slot<session_.logical_size();++slot){
        const LocalGeometry shard(shape,g.tile,session_.grid(),slot);
        total_index_=CheckedAdd({total_index_,IndexBytes(ChunkCount(shard.Elements(),limits_.chunk_elements))});
      }
    }
  });
  n::Phase(comm,[&]{
    head=WriteFactor(*values_,*index_,local.local_elements,limits_.chunk_elements,scratch.data(),scratch.size(),[&](Size k){
      const auto& v=g.data[(k/local.local_rows)*g.leading_dimension+k%local.local_rows];
      return std::complex<double>{v.real*scale,v.imag*scale};
    });
  });
  return head;
}
void OperatorWriter::RecordHeads(Size pos,Size site,Size left,Size right,Size tile,const Sha256Digest& head){
  const auto comm=session_.borrowed_communicator();
  const Size peers=session_.logical_size(),rank=session_.logical_rank();
  std::optional<local::MemoryReservation> lease;
  std::unique_ptr<PageWriter> pages;
  std::vector<int> counts,displacements;
  std::vector<Sha256Digest> received;
  n::Phase(comm,[&]{
    lease.emplace(session_.ledger()->ReserveWorkspace(HeadWork(session_)));
    if(rank)return;
    counts.resize(peers);displacements.resize(peers);received.resize(std::min(peers,kEntriesPerPage));
    pages=std::make_unique<PageWriter>(*heads_,peers);
  });
  for(Size start=0;start<peers;start+=kEntriesPerPage){
    const Size end=std::min(peers,start+kEntriesPerPage);
    if(!rank){
      std::fill(counts.begin(),counts.end(),0);std::fill(displacements.begin(),displacements.end(),0);
      for(Size p=start;p<end;++p){counts[p]=32;displacements[p]=static_cast<int>((p-start)*32);}
    }
    const bool sends=rank>=start&&rank<end;
    const auto before=MPI_Wtime();
    n::Mpi(MPI_Gatherv(head.data(),sends?32:0,MPI_BYTE,received.data(),counts.data(),displacements.data(),MPI_BYTE,0,comm));
    receipt_.head_gather_seconds+=MPI_Wtime()-before;
    ++receipt_.head_gather_calls;
    if(sends&&rank)receipt_.head_sent_bytes+=32;
    if(!rank)receipt_.head_received_bytes+=32*(end-start-(start==0));
    n::Phase(comm,[&]{if(!rank)for(Size i=0;i<end-start;++i)pages->Append(received[i]);});
  }
  n::Phase(comm,[&]{if(!rank)spins_[pos]={site,left,right,tile,pages->Finish(),{}};});
}
WriterReceipt OperatorWriter::Finish(){
  const auto comm=session_.borrowed_communicator();
  const bool allowed=std::exchange(active_,false);
  n::Phase(comm,[&]{n::Require(allowed&&count_==physical_order_.size(),"physical MPO incomplete or terminal writer");});
  // Append and Finish agree their distinct command before further collectives.
  AgreeDigest(comm,HashBytes("sam.mpo.writer.finish.v1"));
  n::Phase(comm,[&]{
    values_->Finish(payload_length_);index_->Finish(index_length_);
    if(heads_)heads_->Finish(FileEnd(0,CheckedMultiply({count_,IndexBytes(session_.logical_size())})));
  });
  std::exception_ptr original;
  int status=0;
  if(!session_.logical_rank())try{
    const auto& ranks=session_.rank_order();
    const auto grid=session_.grid();
    const Size length=writer_detail::RootBytes(identity_,grid,ranks,limits_.chunk_elements,spins_);
    const Size workspace=writer_detail::RootSerializationWork(
        length,limits_.metadata,limits_.workspace_bytes,metadata_.bytes());
    auto admitted=session_.ledger()->ReserveWorkspace(workspace);
    std::string bytes;bytes.reserve(length);
    EmitNumericalRoot(identity_,grid,ranks,limits_.chunk_elements,spins_,
        [&](std::string_view text){bytes.append(text);});
    n::Require(bytes.size()==length,"physical MPO root serialization length differs");
    receipt_.root=PublishRoot(*parent_,*directory_,bytes,receipt_.publication);
  }catch(const VisibleMarkerError&){original=std::current_exception();status=2;}
   catch(...){original=std::current_exception();status=1;}
  n::Mpi(MPI_Bcast(&status,1,MPI_INT,0,comm));
  if(original)std::rethrow_exception(original);
  if(status==2)throw VisibleMarkerError("physical MPO READY is visible; publication durability uncertain");
  if(status)throw local::LocalInputError("physical MPO publication failed before READY");
  n::Mpi(MPI_Bcast(receipt_.root.data(),32,MPI_BYTE,0,comm));
  return receipt_;
}
}
