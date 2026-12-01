#include "native_operator_format.h"
#include "native_panel_geometry.h"
#include "contracts/sha256_stream.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>
#include <sys/stat.h>
#include <fcntl.h>
#if defined(SAM_MPO_FORMAT_WINDOWS_CONTROL) && defined(_WIN32)
#include <io.h>
#else
#include "distributed/native_checkpoint_payload.h"
#include <unistd.h>
#endif

namespace sam::mpo_measurement::artifact {
namespace {
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using panel::Add;
using panel::Multiply;
static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
static_assert(sizeof(Sha256Digest)==32);
void Need(bool valid,const char* why){if(!valid)throw local::LocalInputError(why);}
void SystemError(const char* why){throw std::system_error(errno,std::generic_category(),why);}
Size FileBound(Size size){
  Need(size<=std::uint64_t(INT64_MAX),"MPO artifact exceeds signed file offset range");
  return size;
}
Size DescriptorLength(std::uint64_t length){
  Need(length<=std::numeric_limits<Size>::max(),"MPO artifact descriptor exceeds addressable length");
  return FileBound(static_cast<Size>(length));
}
Sha256Digest Hash(const std::uint8_t* bytes,Size size){
  Need(size<=std::numeric_limits<std::uint64_t>::max()/8,"MPO artifact SHA-256 length overflow");
  detail::Sha256State state;
  state.Update(bytes,size);
  return state.Final();
}
double Seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
void ReadMeasured(const ShardFile& file,Size offset,std::uint8_t* bytes,Size size,Size& count,double& time){
  const auto total=Add(count,size);
  const auto start=Clock::now();
  file.ReadAt(offset,bytes,size);
  time+=Seconds(start);count=total;
}
void Verify(const std::uint8_t* bytes,Size size,const Sha256Digest& expected,Size& count,double& time){
  const auto total=Add(count,size);
  const auto start=Clock::now();
  const auto actual=Hash(bytes,size);
  time+=Seconds(start);count=total;
  Need(actual==expected,"MPO artifact digest mismatch");
}
std::string Basename(Kind kind,Size rank){
  switch(kind){
    case Kind::Values:return "rank-"+std::to_string(rank)+".bin";
    case Kind::Chunks:return "rank-"+std::to_string(rank)+".idx";
    case Kind::Ranks:Need(rank==0,"MPO ranks index has no rank suffix");return "ranks.idx";
  }
  throw local::LocalInputError("unknown MPO shard kind");
}

// The Windows branch exists solely to exercise the storage format in host
// controls. The MPI producer/consumer target uses the native POSIX primitives.
#if defined(SAM_MPO_FORMAT_WINDOWS_CONTROL) && defined(_WIN32)
int Open(const fs::path& dir,const std::string& name,Access mode){
  const auto path=dir/name;
  Need(fs::is_directory(fs::symlink_status(dir))&&!fs::is_symlink(fs::symlink_status(path)),
       "MPO artifact non-regular directory/entry");
  return ::_wopen(path.c_str(),_O_BINARY|_O_NOINHERIT|
      (mode==Access::Create?_O_WRONLY|_O_CREAT|_O_EXCL:_O_RDONLY),_S_IREAD|_S_IWRITE);
}
Size FileLength(int fd){
  struct _stati64 info{};
  if(::_fstati64(fd,&info))SystemError("MPO artifact fstat");
  Need((info.st_mode&_S_IFMT)==_S_IFREG&&info.st_size>=0,"MPO artifact descriptor is not a regular file");
  return DescriptorLength(static_cast<std::uint64_t>(info.st_size));
}
void WriteBytes(int fd,const std::uint8_t* bytes,Size size){
  while(size){
    const int n=::_write(fd,bytes,static_cast<unsigned>(std::min<Size>(size,INT_MAX)));
    if(n<=0)SystemError("MPO artifact write");
    bytes+=n;size-=Size(n);
  }
}
void ReadBytes(int fd,Size offset,std::uint8_t* bytes,Size size){
  if(::_lseeki64(fd,static_cast<__int64>(offset),SEEK_SET)<0)SystemError("MPO artifact seek");
  while(size){
    const int n=::_read(fd,bytes,static_cast<unsigned>(std::min<Size>(size,INT_MAX)));
    if(n<0)SystemError("MPO artifact read");
    Need(n!=0,"MPO artifact truncated");
    bytes+=n;size-=Size(n);
  }
}
int Close(int fd){return ::_close(fd);}
int Sync(int fd){return ::_commit(fd);}
void Put(double value,std::uint8_t* out){
  std::uint64_t word;
  std::memcpy(&word,&value,8);
  for(unsigned i=0;i<8;++i)out[i]=std::uint8_t(word>>(8*i));
}
#else
namespace payload=distributed::checkpoint_payload;
static_assert(sizeof(off_t)>=8,"64-bit file offsets required");
int OpenMember(int directory,const std::string& name,Access mode){
  const auto flags=mode==Access::Create?O_WRONLY|O_CREAT|O_EXCL:O_RDONLY|O_NONBLOCK;
  return ::openat(directory,name.c_str(),flags|O_NOFOLLOW|O_CLOEXEC,0600);
}
int Open(const fs::path& dir,const std::string& name,Access mode){
  payload::Fd parent(::open(dir.c_str(),O_DIRECTORY|O_NOFOLLOW|O_RDONLY|O_CLOEXEC));
  return OpenMember(parent.fd,name,mode);
}
Size FileLength(int fd){
  struct stat info{};
  if(::fstat(fd,&info))SystemError("MPO artifact fstat");
  Need(S_ISREG(info.st_mode)&&info.st_size>=0,"MPO artifact descriptor is not a regular file");
  return DescriptorLength(static_cast<std::uint64_t>(info.st_size));
}
void WriteBytes(int fd,const std::uint8_t* bytes,Size size){payload::WriteAll(fd,bytes,size);}
void ReadBytes(int fd,Size offset,std::uint8_t* bytes,Size size){
  while(size){
    const auto n=::pread(fd,bytes,std::min<Size>(size,SSIZE_MAX),static_cast<off_t>(offset));
    if(n<0&&errno==EINTR)continue;
    if(n<0)SystemError("MPO artifact pread");
    Need(n!=0,"MPO artifact truncated");
    bytes+=n;offset+=Size(n);size-=Size(n);
  }
}
int Sync(int fd){return ::fsync(fd);}
int Close(int fd){return ::close(fd);}
void Put(double value,std::uint8_t* out){payload::PutDouble(value,out);}
#endif
double Get(const std::uint8_t* bytes){
  std::uint64_t bits=0;
  for(unsigned i=0;i<8;++i)bits|=std::uint64_t(bytes[i])<<(8*i);
  double value;
  std::memcpy(&value,&bits,8);
  return value;
}
void CheckScratch(Size count,Size chunk,const std::uint8_t* bytes,Size capacity){
  const Size needed=Multiply(std::min(count,chunk),16);
  if(needed>capacity)throw local::ResourceLimit("MPO artifact chunk exceeds admitted buffer");
  Need(!needed||bytes,"MPO artifact missing chunk buffer");
}
} // namespace

Size ChunkCount(Size elements,Size chunk){
  Need(chunk>0,"MPO artifact zero chunk length");
  FileBound(Multiply(elements,16));
  return elements/chunk+(elements%chunk!=0);
}
Size IndexBytes(Size entries){
  const auto pages=entries/kEntriesPerPage+(entries%kEntriesPerPage!=0);
  return FileBound(Multiply(Add(entries,pages),sizeof(Sha256Digest)));
}
LocalGeometry::LocalGeometry(Shape shape,Size tile,Shape grid,Size slot):grid_(grid),tile_(tile){
  Need(shape[0]&&shape[1]&&tile&&grid[0]&&grid[1]&&slot<Multiply(grid[0],grid[1]),
       "MPO artifact invalid matrix or producer slot");
  FileBound(Multiply(Multiply(shape[0],shape[1]),16));
  process_={slot/grid[1],slot%grid[1]};
  rows_=panel::OwnedPrefix(shape[0],tile,grid[0],process_[0]);
  elements_=Multiply(rows_,panel::OwnedPrefix(shape[1],tile,grid[1],process_[1]));
}
Shape LocalGeometry::Global(Size ordinal)const{
  Need(ordinal<elements_,"MPO artifact ordinal outside producer shard");
  return {panel::Global(ordinal%rows_,tile_,grid_[0],process_[0]),
          panel::Global(ordinal/rows_,tile_,grid_[1],process_[1])};
}

ShardFile::ShardFile(const fs::path& dir,Kind kind,Size rank,Access mode,WriteStatistics* writer)
    :kind_(kind),access_(mode),writer_(writer){
  Need((mode==Access::Create)==bool(writer),"MPO artifact writer diagnostics required");
  Adopt(Open(dir,Basename(kind,rank),mode));
}
#if !defined(SAM_MPO_FORMAT_WINDOWS_CONTROL) || !defined(_WIN32)
ShardFile::ShardFile(int directory,Kind kind,Size rank,Access mode,WriteStatistics* writer)
    :kind_(kind),access_(mode),writer_(writer){
  Need(directory>=0&&(mode==Access::Create)==bool(writer),"MPO artifact invalid pinned shard open");
  Adopt(OpenMember(directory,Basename(kind,rank),mode));
}
#endif
void ShardFile::Adopt(int descriptor){
  fd_=descriptor;
  if(fd_<0)SystemError("MPO artifact open");
  try{(void)FileLength(fd_);}catch(...){Close(fd_);throw;}
}
ShardFile::~ShardFile(){if(fd_>=0)Close(fd_);}
WriteStatistics& ShardFile::WriterStatistics()const{
  Need(!failed_,"MPO artifact shard writer failed");
  Need(fd_>=0&&writer_,"MPO artifact writer is not open");return *writer_;
}
Sha256Digest ShardFile::AppendHashed(const std::uint8_t* data,Size size){
  auto& stats=WriterStatistics();
  Need(!size||data,"MPO artifact invalid append");
  const Size end=FileBound(Add(position_,size));
  const bool payload=kind_==Kind::Values;
  auto& hashed=payload?stats.payload_hashed_bytes:stats.index_hashed_bytes;
  auto& written=payload?stats.payload_written_bytes:stats.index_written_bytes;
  const Size hashed_total=Add(hashed,size),written_total=Add(written,size);
  auto start=Clock::now();
  const auto digest=Hash(data,size);
  (payload?stats.payload_hash_seconds:stats.index_hash_seconds)+=Seconds(start);
  hashed=hashed_total;
  start=Clock::now();
  try{WriteBytes(fd_,data,size);}
  catch(...){failed_=true;throw;}
  (payload?stats.payload_write_seconds:stats.index_write_seconds)+=Seconds(start);
  written=written_total;position_=end;
  return digest;
}
void ShardFile::ReadAt(Size offset,void* data,Size size)const{
  Need(fd_>=0&&access_==Access::Read&&(!size||data),"MPO artifact invalid read");
  FileBound(Add(offset,size));
  ReadBytes(fd_,offset,static_cast<std::uint8_t*>(data),size);
}
void ShardFile::Finish(Size length){
  if(writer_){
    (void)WriterStatistics();
    failed_=true; // Only successful length verification, sync and close clear this.
  }
  Need(fd_>=0&&(access_!=Access::Create||position_==length)&&FileLength(fd_)==FileBound(length),
       "MPO artifact final file length differs");
  if(writer_){
    const auto start=Clock::now();
    if(Sync(fd_))SystemError("MPO artifact fsync");
    writer_->fsync_seconds+=Seconds(start);
  }
  const auto start=Clock::now();
  const auto fd=fd_;fd_=-1;
  if(Close(fd))SystemError("MPO artifact close");
  if(writer_){
    writer_->close_seconds+=Seconds(start);
    failed_=false;
  }
}
PageWriter::PageWriter(ShardFile& file,Size expected):file_(file),expected_(expected){
  FileBound(Add(file.Position(),IndexBytes(expected)));
}
void PageWriter::Append(const Sha256Digest& digest){
  Need(!failed_,"MPO artifact index writer failed");
  Need(!finished_&&seen_<expected_,"MPO artifact excess index entries");
  ++seen_;++fill_;
  std::memcpy(page_.data()+fill_*sizeof(digest),digest.data(),sizeof(digest));
  if(fill_==kEntriesPerPage)Flush();
}
void PageWriter::Flush(){
  std::memcpy(page_.data(),head_.data(),sizeof(head_));
  const Size size=(fill_+1)*sizeof(head_);
  failed_=true;
  head_=file_.AppendHashed(page_.data(),size);fill_=0;
  failed_=false;
}
Sha256Digest PageWriter::Finish(){
  Need(!failed_,"MPO artifact index writer failed");
  Need(!finished_&&seen_==expected_,"MPO artifact incomplete index entries");
  if(fill_)Flush();
  finished_=true;return head_;
}
ReverseIndex::ReverseIndex(const ShardFile& file,Size offset,Size entries,Sha256Digest head,ReadStatistics& stats)
    :file_(file),offset_(offset),remaining_(entries),head_(head),stats_(stats){
  FileBound(Add(offset,IndexBytes(entries)));
  Need(entries||head==Sha256Digest{},"MPO artifact empty shard has nonempty index");
}
Sha256Digest ReverseIndex::Next(){
  Need(remaining_!=0,"MPO artifact index exhausted");
  if(!available_){
    const Size last=remaining_-1;
    const Size page=last/kEntriesPerPage;
    const Size count=last%kEntriesPerPage+1;
    const Size length=(count+1)*sizeof(head_);
    ReadMeasured(file_,Add(offset_,Multiply(page,kPageBytes)),page_.data(),length,
                 stats_.index_read_bytes,stats_.index_read_seconds);
    Verify(page_.data(),length,head_,stats_.index_hashed_bytes,stats_.index_hash_seconds);
    Sha256Digest previous;
    std::memcpy(previous.data(),page_.data(),sizeof(previous));
    Need(page||previous==Sha256Digest{},"MPO artifact index chain first link differs");
    head_=previous;available_=count;
  }
  Sha256Digest digest;
  std::memcpy(digest.data(),page_.data()+available_*sizeof(digest),sizeof(digest));
  --available_;--remaining_;return digest;
}
std::complex<double> Decode(const std::uint8_t* bytes){return {Get(bytes),Get(bytes+8)};}
Sha256Digest WriteFactor(ShardFile& payload,ShardFile& index,Size elements,Size chunk,
                         std::uint8_t* bytes,Size capacity,const ReadPhysical& read){
  PageWriter pages(index,ChunkCount(elements,chunk));
  CheckScratch(elements,chunk,bytes,capacity);
  FileBound(Add(payload.Position(),Multiply(elements,16)));
  auto& stats=payload.WriterStatistics();
  for(Size offset=0;offset<elements;){
    const Size take=std::min(elements-offset,chunk);
    const auto start=Clock::now();
    for(Size i=0;i<take;++i){
      const auto value=read(offset+i);
      Need(std::isfinite(value.real())&&std::isfinite(value.imag()),"MPO artifact nonfinite writer value");
      Put(value.real(),bytes+16*i);Put(value.imag(),bytes+16*i+8);
    }
    stats.encode_seconds+=Seconds(start);
    pages.Append(payload.AppendHashed(bytes,take*16));offset+=take;
  }
  return pages.Finish();
}
Size ReadChunk(const ShardFile& file,Size base,Size elements,Size chunk,Size ordinal,const Sha256Digest& expected,
               std::uint8_t* bytes,Size capacity,ReadStatistics& stats){
  Need(ordinal<ChunkCount(elements,chunk),"MPO artifact chunk ordinal outside factor");
  FileBound(Add(base,Multiply(elements,16)));
  const Size start=Multiply(ordinal,chunk),take=std::min(elements-start,chunk);
  CheckScratch(take,chunk,bytes,capacity);
  const Size size=Multiply(take,16);
  ReadMeasured(file,Add(base,Multiply(start,16)),bytes,size,stats.payload_read_bytes,stats.payload_read_seconds);
  Verify(bytes,size,expected,stats.payload_hashed_bytes,stats.payload_hash_seconds);
  for(Size i=0;i<take;++i){
    const auto value=Decode(bytes+16*i);
    Need(std::isfinite(value.real())&&std::isfinite(value.imag()),"MPO artifact nonfinite payload");
  }
  return take;
}
} // namespace sam::mpo_measurement::artifact
