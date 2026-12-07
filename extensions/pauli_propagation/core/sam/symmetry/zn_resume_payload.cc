#include "zn_resume_payload.h"
#include "core/sha256_stream.h"
#include "core/strict_json.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "symmetry/distributed/zn_checkpoint_chunks.h"
#include "symmetry/distributed/zn_split_coordinates.h"
#include <fstream>
#include <iomanip>
#include <sstream>

namespace sam::benchmark::detail {
namespace {
using S=std::size_t;using U=std::uint64_t;
using Shape=std::array<S,2>;using Json=torus::Json;
using platform::ScalapackLocalMatrixLayout;
namespace fs=std::filesystem;namespace route=platform::native_runtime;
using route::Add;using route::Mul;using route::Mpi;using route::Phase;using route::Require;
using Source=ZnResumeSource;
constexpr S kWordBytes=16;
S Count(const Json& value){
  Require(value.is_number_integer(),"Zn resume integer field invalid");
  if(value.is_number_unsigned()){
    const U n=value.get<U>();
    Require(n<=std::numeric_limits<S>::max(),"Zn resume integer exceeds size_t");
    return static_cast<S>(n);
  }
  const auto n=value.get<std::int64_t>();
  Require(n>=0&&static_cast<U>(n)<=std::numeric_limits<S>::max(),"Zn resume integer out of range");
  return static_cast<S>(n);
}
std::vector<S> Counts(const Json& value,S length){
  Require(value.is_array()&&value.size()==length,"Zn resume integer array length differs");
  std::vector<S> result;result.reserve(length);
  for(const auto& item:value)result.push_back(Count(item));
  return result;
}
Shape Pair(const Json& value){
  Require(value.is_array()&&value.size()==2,"Zn resume integer pair invalid");
  return {Count(value[0]),Count(value[1])};
}
std::string RankName(S rank){
  std::ostringstream out;out.imbue(std::locale::classic());
  out<<"rank-"<<std::setw(6)<<std::setfill('0')<<rank;
  return out.str();
}
Sha256Digest Hash(const std::string& text){
  return ComputeSha256(reinterpret_cast<const std::uint8_t*>(text.data()),text.size());
}
Sha256Digest Digest(const Json& value){return ParseSha256Hex(value.get_ref<const std::string&>());}
Json Decode(const std::string& bytes){
  ParseStrictJson(bytes);
  return Json::parse(bytes);
}
S RegularSize(const fs::path& path){
  Require(fs::is_regular_file(fs::symlink_status(path)),"Zn resume input file is missing or not regular");
  const auto size=fs::file_size(path);
  Require(size<=std::numeric_limits<S>::max()&&size<=U(std::numeric_limits<std::streamsize>::max()),
          "Zn resume file length is out of range");
  return static_cast<S>(size);
}
std::string ReadLocalText(const fs::path& path,S expected_size){
  Require(RegularSize(path)==expected_size,"Zn resume shard descriptor length differs");
  std::ifstream file(path,std::ios::binary);
  Require(static_cast<bool>(file),"Zn resume shard descriptor open failed");
  std::string text(expected_size,'\0');
  file.read(text.data(),static_cast<std::streamsize>(text.size()));
  Require(file&&file.peek()==std::char_traits<char>::eof()&&!file.bad(),"Zn resume shard descriptor changed during read");
  return text;
}
class ShardReader {
 public:
  ShardReader(const Source& source,S rank,const fs::path& root,ZnResumeReadStatistics& stats):stats_(stats){
    const auto& receipt=source.shards.at(rank);
    const auto dir=root/RankName(rank);
    Require(fs::is_directory(fs::symlink_status(dir)),"Zn resume shard directory is missing or not regular");
    const auto text=ReadLocalText(dir/"shard.json",receipt.metadata_bytes);
    Require(Hash(text)==receipt.hash,"Zn resume shard descriptor SHA-256 differs");
    const auto doc=Decode(text);
    const auto& payload=doc.at("payload");
    Require(doc.at("schema")== (source.checkpoint?"sam.zn_mps.checkpoint.shard.v2":"sam.zn_mps.final_state.shard.v1")&&
            Count(doc.at("rank"))==rank&&Pair(doc.at("grid"))==source.grid&&
            (source.checkpoint||Counts(doc.at("rank_order"),source.order.size())==source.order)&&
            Digest(doc.at("state_metadata_sha256"))==source.common_hash&&payload.at("path")=="payload.bin"&&
            Count(payload.at("bytes"))==receipt.payload_bytes,"Zn resume shard metadata differs");
    expected_hash_=Digest(payload.at("sha256"));
    payload_bytes_=receipt.payload_bytes;
    if(receipt.chunk_bytes){
      Require(receipt.chunk_bytes==platform::detail::kZnCheckpointChunkBytes&&
              Count(payload.at("chunk_bytes"))==receipt.chunk_bytes,"Zn resume chunk size differs");
      const auto& chunks=payload.at("chunk_sha256");
      Require(chunks.is_array()&&chunks.size()==platform::detail::ZnCheckpointChunkCount(payload_bytes_),
              "Zn resume chunk hash count differs");
      chunk_hashes_.reserve(chunks.size());
      for(const auto& hash:chunks)chunk_hashes_.push_back(Digest(hash));
    }
    const auto& blocks=doc.at("blocks");
    Require(blocks.is_array()&&blocks.size()==source.blocks.size(),"Zn resume shard block list differs");
    layouts.reserve(blocks.size());
    offsets.reserve(Add(blocks.size(),1));
    const S slot=source.slot.at(rank);
    Require(Pair(doc.at("process_coordinates"))==Shape{slot/source.grid[1],slot%source.grid[1]},
            "Zn resume shard process coordinates differ");
    S offset=0;offsets.push_back(0);
    for(S i=0;i<blocks.size();++i){
      const auto& a=blocks[i];const auto& b=source.blocks[i];
      const auto local=platform::BuildScalapackLocalMatrixLayoutAtSlot(b.shape,source.grid,{b.tile,b.tile},slot);
      const S bytes=Mul(local.local_elements,kWordBytes);
      Require(Count(a.at("site"))==b.site&&Count(a.at("block"))==b.block&&Pair(a.at("global_shape"))==b.shape&&
              Count(a.at("tile"))==b.tile&&Count(a.at("local_rows"))==local.local_rows&&
              Count(a.at("local_columns"))==local.local_columns&&Count(a.at("byte_offset"))==offset&&
              Count(a.at("byte_count"))==bytes,
              "Zn resume shard block coordinates or byte range differ");
      layouts.push_back(local);
      offset=Add(offset,bytes);
      offsets.push_back(offset);
    }
    Require(offset==receipt.payload_bytes&&RegularSize(dir/"payload.bin")==offset,"Zn resume shard payload length differs");
    stream_.open(dir/"payload.bin",std::ios::binary);
    Require(static_cast<bool>(stream_),"Zn resume shard payload open failed");
    ++stats_.shards_opened;
  }
  void Read(std::uint8_t* out,S bytes){
    {const route::Measure time(&stats_.read_seconds);
      stream_.read(reinterpret_cast<char*>(out),static_cast<std::streamsize>(bytes));}
    Require(static_cast<bool>(stream_),"Zn resume shard payload short read");
    stats_.payload_read_bytes=Add(stats_.payload_read_bytes,bytes);
    {const route::Measure time(&stats_.hash_seconds);hash_.Update(out,bytes);}
  }
  S ReadChunk(S chunk,std::uint8_t* out,S capacity){
    constexpr S width=platform::detail::kZnCheckpointChunkBytes;
    Require(chunk<chunk_hashes_.size(),"Zn resume chunk index outside authenticated list");
    const S offset=Mul(chunk,width),bytes=std::min(width,payload_bytes_-offset);
    Require(bytes<=capacity,"Zn resume chunk exceeds read buffer");
    {const route::Measure time(&stats_.read_seconds);
      stream_.clear();stream_.seekg(static_cast<std::streamoff>(offset));
      Require(bool(stream_),"Zn resume chunk seek failed");
      stream_.read(reinterpret_cast<char*>(out),static_cast<std::streamsize>(bytes));}
    Require(bool(stream_),"Zn resume chunk short read");
    stats_.payload_read_bytes=Add(stats_.payload_read_bytes,bytes);
    {const route::Measure time(&stats_.hash_seconds);
      Require(ComputeSha256(out,bytes)==chunk_hashes_[chunk],"Zn resume chunk SHA-256 differs");}
    ++stats_.chunks_verified;return bytes;
  }
  void Finish(){
    Require(stream_.peek()==std::char_traits<char>::eof()&&!stream_.bad(),"Zn resume shard payload changed during read");
    Require(hash_.Final()==expected_hash_,"Zn resume shard payload SHA-256 differs");
  }
  std::vector<ScalapackLocalMatrixLayout> layouts;
  std::vector<S> offsets;
 private:
  std::ifstream stream_;
  sam::detail::Sha256State hash_;
  Sha256Digest expected_hash_{};
  std::vector<Sha256Digest> chunk_hashes_;
  S payload_bytes_=0;
  ZnResumeReadStatistics& stats_;
};

double Double(const std::uint8_t* bytes){
  U bits=0;for(S i=0;i<8;++i)bits|=U(bytes[i])<<(8*i);
  double value=0;std::memcpy(&value,&bits,sizeof(value));
  Require(std::isfinite(value),"Zn resume shard contains a nonfinite tensor value");
  return value;
}
S Global(S local,S tile,S grid,S process){return (local/tile*grid+process)*tile+local%tile;}
S Local(S global,S tile,S grid){return (global/tile/grid)*tile+global%tile;}

void StreamShards(const platform::ScalapackNativeGemm& target,const ZnMatchedResumeRequest& request,
    Source& source,platform::NativeZnSwapState& state,ZnResumeReadStatistics& stats){
  const auto comm=target.borrowed_communicator();
  const S ranks=target.logical_size(),rank=target.logical_rank(),frame=request.io_frame_elements;
  std::optional<local::MemoryReservation> frame_lease;
  std::vector<std::uint8_t> bytes;
  Phase(comm,[&]{
    frame_lease.emplace(target.ledger()->ReserveWorkspace(Mul(frame,kWordBytes)));
    bytes.resize(Mul(frame,kWordBytes));
    stats.buffer_bytes=bytes.size();
    Require(bytes.capacity()<=frame_lease->bytes(),"Zn resume read frame exceeds its admission");
  });
  for(S first=0;first<source.shards.size();first=Add(first,ranks)){
    std::optional<ShardReader> reader;
    Phase(comm,[&]{if(rank<source.shards.size()-first)reader.emplace(source,first+rank,request.state_root,stats);});
    for(S i=0;i<source.blocks.size();++i){
      auto& block=source.blocks[i];const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      const auto input=reader?reader->layouts[i]:ScalapackLocalMatrixLayout{};
      U maximum=input.local_elements;
      Mpi(MPI_Allreduce(MPI_IN_PLACE,&maximum,1,MPI_UINT64_T,MPI_MAX,comm));
      if(!maximum)continue;
      std::vector<ScalapackLocalMatrixLayout> targets;
      Phase(comm,[&]{
        targets=platform::BuildScalapackLocalMatrixLayouts(block.shape,target.grid(),{view.tile,view.tile},target.rank_order());
        Require(view.leading_dimension==targets[rank].leading_dimension,"Zn resume target layout leading dimension differs");
      });
      for(S offset=0;offset<maximum;offset+=std::min<U>(frame,maximum-offset)){
        const S count=offset<input.local_elements?std::min(frame,input.local_elements-offset):0;
        Phase(comm,[&]{if(count)reader->Read(bytes.data(),Mul(count,kWordBytes));});
        const auto read=[&](S j){
          const S at=offset+j;
          const S row=Global(at%input.local_rows,block.tile,source.grid[0],input.process_row);
          const S col=Global(at/input.local_rows,block.tile,source.grid[1],input.process_column);
          Require(row<block.shape[0]&&col<block.shape[1],"Zn resume source coordinate invalid");
          return route::Entry{row+block.shape[0]*col,{Double(bytes.data()+kWordBytes*j),Double(bytes.data()+kWordBytes*j+8)}};
        };
        const auto destination=[&](S index){
          const S row=index%block.shape[0],col=index/block.shape[0],tile=view.tile;
          const auto grid=target.grid();
          const S slot=(row/tile%grid[0])*grid[1]+col/tile%grid[1];
          const S owner=target.rank_order()[slot];
          return std::pair<S,S>{owner,Local(row,tile,grid[0])+targets[owner].leading_dimension*Local(col,tile,grid[1])};
        };
        const auto write=[&](S index,platform::ScalapackComplex128 value){
          const auto& layout=targets[rank];
          Require(index<view.storage_elements&&index%layout.leading_dimension<layout.local_rows&&
                  block.received<layout.local_elements,"Zn resume target coordinate or coverage invalid");
          view.data[index]=value;
          ++block.received;
        };
        route::Route(comm,target.ledger(),count,frame,read,destination,write,&stats.route);
      }
    }
    Phase(comm,[&]{if(reader)reader->Finish();});
  }
  Phase(comm,[&]{
    for(const auto& block:source.blocks){
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      Require(block.received==target.LocalLayout(block.shape,view.tile).local_elements,"Zn resume target coverage incomplete");
    }
  });
}
bool SamePlacement(const platform::ScalapackNativeGemm& target,const Source& source,
                   const platform::NativeZnSwapState& state){
  if(source.grid!=target.grid()||source.order!=target.rank_order())return false;
  for(const auto& block:source.blocks)
    if(block.tile!=state.tensors[block.site].blocks[block.block].matrix.tile)return false;
  return true;
}

void DirectShards(const platform::ScalapackNativeGemm& target,const ZnMatchedResumeRequest& request,
    Source& source,platform::NativeZnSwapState& state,ZnResumeReadStatistics& stats){
  // No payload collectives inside this region. A local I/O/hash failure is
  // agreed before any candidate state can escape to the evolution runtime.
  Phase(target.borrowed_communicator(),[&]{
    const S capacity=Mul(request.io_frame_elements,kWordBytes);
    auto lease=target.ledger()->ReserveWorkspace(capacity);
    std::vector<std::uint8_t> bytes(capacity);
    Require(bytes.capacity()<=capacity,"Zn direct read buffer exceeds admission");
    stats.buffer_bytes=capacity;
    ShardReader reader(source,target.logical_rank(),request.state_root,stats);
    for(S b=0;b<source.blocks.size();++b){auto& block=source.blocks[b];
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      const auto& input=reader.layouts[b];
      for(S first=0;first<input.local_elements;){
        const S take=std::min(request.io_frame_elements,input.local_elements-first);
        reader.Read(bytes.data(),Mul(take,kWordBytes));
        {const route::Measure time(&stats.decode_seconds);
          for(S j=0;j<take;++j){const S at=first+j;
            const S index=at%input.local_rows+view.leading_dimension*(at/input.local_rows);
            Require(index<view.storage_elements,"Zn direct read target out of range");
            view.data[index]={Double(bytes.data()+16*j),Double(bytes.data()+16*j+8)};
          }
        }
        first+=take;block.received=Add(block.received,take);
      }
    }
    reader.Finish();
  });
}

S Partition(const std::vector<S>& prefix,S value){
  const auto found=std::upper_bound(prefix.begin(),prefix.end(),value);
  Require(found!=prefix.begin()&&found!=prefix.end(),"Zn chunk coordinate outside partition");
  return static_cast<S>(found-prefix.begin()-1);
}

void ChunkShards(const platform::ScalapackNativeGemm& target,const ZnMatchedResumeRequest& request,
    Source& source,platform::NativeZnSwapState& state,ZnResumeReadStatistics& stats){
  const auto comm=target.borrowed_communicator();const S ranks=target.logical_size(),rank=target.logical_rank();
  constexpr S chunk_bytes=platform::detail::kZnCheckpointChunkBytes;
  std::vector<S> tasks,matrices;
  std::vector<ScalapackLocalMatrixLayout> target_layouts;
  std::optional<local::MemoryReservation> buffer_lease;
  std::vector<std::uint8_t> bytes;
  Phase(comm,[&]{
    // These small arrays are covered by the caller's geometry metadata lease.
    tasks.reserve(Add(source.shards.size(),1));tasks.push_back(0);
    matrices.reserve(Add(source.blocks.size(),1));matrices.push_back(0);
    target_layouts.reserve(source.blocks.size());
    for(const auto& shard:source.shards){
      Require(shard.chunk_bytes==chunk_bytes,"Zn mixed chunk encoding is not independently readable");
      // Empty files still get one descriptor/empty-hash validation task.
      const S count=std::max<S>(1,platform::detail::ZnCheckpointChunkCount(shard.payload_bytes));
      tasks.push_back(Add(tasks.back(),count));
    }
    for(const auto& block:source.blocks){
      matrices.push_back(Add(matrices.back(),Mul(block.shape[0],block.shape[1])));
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      target_layouts.push_back(target.LocalLayout(block.shape,view.tile));
    }
    buffer_lease.emplace(target.ledger()->ReserveWorkspace(chunk_bytes));
    bytes.resize(chunk_bytes);Require(bytes.capacity()<=chunk_bytes,"Zn chunk buffer exceeds admission");
    stats.buffer_bytes=chunk_bytes;
  });
  std::optional<ShardReader> reader;S open_shard=source.shards.size();
  double last_progress=MPI_Wtime();
  for(S wave=0;wave<tasks.back();){
    const S width=std::min(ranks,tasks.back()-wave);S count=0,first_byte=0,source_rank=0;
    Phase(comm,[&]{
      if(rank>=width)return;
      const S task=wave+rank;source_rank=Partition(tasks,task);
      if(source_rank!=open_shard){reader.emplace(source,source_rank,request.state_root,stats);open_shard=source_rank;}
      if(!source.shards[source_rank].payload_bytes){reader->Finish();return;}
      const S chunk=task-tasks[source_rank];first_byte=Mul(chunk,chunk_bytes);
      count=reader->ReadChunk(chunk,bytes.data(),bytes.size())/kWordBytes;
    });
    platform::NativeTensorRoutePlan plan;
    if(request.route_workspace_bytes){
      U budget=0;
      Phase(comm,[&]{const auto room=target.ledger()->available_headroom();
        budget=std::min({request.route_workspace_bytes,room.available_workspace_bytes,
          platform::NativeTensorRouteWorkspaceBytes(request.io_frame_elements,ranks)});
        if(room.available_total_bytes)budget=std::min<U>(budget,*room.available_total_bytes);
      });
      // One common live budget per chunk wave, never one reduction per element.
      Mpi(MPI_Allreduce(MPI_IN_PLACE,&budget,1,MPI_UINT64_T,MPI_MIN,comm));
      plan=platform::PlanNativeTensorBatchRoute(request.io_frame_elements,chunk_bytes/kWordBytes,ranks,
          Mul(ranks,7*sizeof(int)),S(budget));
      stats.batch_workspace_bytes=std::max(stats.batch_workspace_bytes,plan.workspace_bytes);
    }
    const auto read=[&](S j){
      const S byte=Add(first_byte,Mul(j,kWordBytes));const S b=Partition(reader->offsets,byte);
      const auto& local=reader->layouts[b];const auto& block=source.blocks[b];
      const S at=(byte-reader->offsets[b])/kWordBytes;
      Require(local.local_rows&&at<local.local_elements,"Zn source chunk element outside block");
      const S row=Global(at%local.local_rows,block.tile,source.grid[0],local.process_row);
      const S col=Global(at/local.local_rows,block.tile,source.grid[1],local.process_column);
      Require(row<block.shape[0]&&col<block.shape[1],"Zn source chunk global coordinate invalid");
      return route::Entry{Add(matrices[b],Add(row,Mul(block.shape[0],col))),
        {Double(bytes.data()+16*j),Double(bytes.data()+16*j+8)}};
    };
    const auto destination=[&](S key){
      const S b=Partition(matrices,key),offset=key-matrices[b];const auto& block=source.blocks[b];
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;
      const auto address=platform::detail::ZnSplitBlockAddress(block.shape[0],offset%block.shape[0],
          offset/block.shape[0],view.tile,target.grid());
      return std::pair<S,S>{target.rank_order()[address.rank],Add(matrices[b],address.offset)};
    };
    const auto write=[&](S key,platform::ScalapackComplex128 value){
      const S b=Partition(matrices,key),index=key-matrices[b];auto& block=source.blocks[b];
      const auto& view=state.tensors[block.site].blocks[block.block].matrix;const auto& local=target_layouts[b];
      Require(index<view.storage_elements&&index%local.leading_dimension<local.local_rows&&
        block.received<local.local_elements,"Zn chunk target coordinate or coverage invalid");
      view.data[index]=value;++block.received;
    };
    route::Route(comm,target.ledger(),count,request.io_frame_elements,read,destination,write,&stats.route,
      true,0,route::EmptyRoutePreparation{},plan,route::RouteMapping::kIndependent);
    wave+=width;
    if(rank==0&&MPI_Wtime()-last_progress>=30){
      std::fprintf(stderr,"[sam.zn_resume_io] stage=read_route strategy=parallel_chunks tasks=%zu/%zu\n",wave,tasks.back());
      std::fflush(stderr);last_progress=MPI_Wtime();
    }
  }
}
} // namespace
void ReadZnResumePayload(const platform::ScalapackNativeGemm& target,
    const ZnMatchedResumeRequest& request,ZnResumeSource& source,
    platform::NativeZnSwapState& state,ZnResumeReadStatistics& stats){
  stats.source_ranks=source.shards.size();stats.target_ranks=target.logical_size();
  const route::Measure measured(&stats.total_seconds);
  const bool direct=request.optimized_io&&SamePlacement(target,source,state);
  const bool chunks=request.optimized_io&&std::all_of(source.shards.begin(),source.shards.end(),
    [](const auto& shard){return shard.chunk_bytes==platform::detail::kZnCheckpointChunkBytes;});
  stats.strategy=direct?"direct_local":chunks?"parallel_chunks":"legacy_stream";
  if(target.logical_rank()==0){std::fprintf(stderr,"[sam.zn_resume_io] stage=begin strategy=%s source_ranks=%zu target_ranks=%zu\n",
    stats.strategy,stats.source_ranks,stats.target_ranks);std::fflush(stderr);}
  if(direct)DirectShards(target,request,source,state,stats);
  else if(chunks)ChunkShards(target,request,source,state,stats);
  else StreamShards(target,request,source,state,stats);
  Phase(target.borrowed_communicator(),[&]{for(const auto& block:source.blocks){
    const auto& view=state.tensors[block.site].blocks[block.block].matrix;
    Require(block.received==target.LocalLayout(block.shape,view.tile).local_elements,"Zn recovery target coverage incomplete");
  }});
  if(target.logical_rank()==0){std::fprintf(stderr,"[sam.zn_resume_io] stage=complete strategy=%s\n",stats.strategy);std::fflush(stderr);}
}
} // namespace sam::benchmark::detail
