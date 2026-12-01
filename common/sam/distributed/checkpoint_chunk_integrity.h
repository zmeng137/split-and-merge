#ifndef SAM_DISTRIBUTED_CHECKPOINT_CHUNK_INTEGRITY_H_
#define SAM_DISTRIBUTED_CHECKPOINT_CHUNK_INTEGRITY_H_

#include "distributed/checkpoint_recovery_sha256.h"
#include "local/memory_budget.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sam::distributed {
struct ChunkIntegrityBinding {
  std::uint64_t source_bytes=0, tensor_records=0, bond_records=0;
  std::array<std::uint8_t,32> index_sha256{}, payload_sha256{}, document_sha256{};
};
namespace chunk_integrity_detail {
using Digest=std::array<std::uint8_t,32>;
constexpr std::uint64_t kPageRecords=4096, kHeaderBytes=160;
constexpr std::uint64_t kMaxDirectoryBytes=64ULL*1024*1024;
inline void Require(bool ok,const char* message) {
  if(!ok)throw std::runtime_error(message);
}
inline std::uint64_t Add(std::uint64_t a,std::uint64_t b) {
  Require(b<=std::numeric_limits<std::uint64_t>::max()-a,"chunk index count overflow");return a+b;
}
inline std::uint64_t Times32(std::uint64_t n) {
  Require(n<=std::numeric_limits<std::uint64_t>::max()/32,"chunk index size overflow");return n*32;
}
struct Layout {
  std::uint64_t count, pages, directory_bytes, base, bytes;
  explicit Layout(const ChunkIntegrityBinding& b):count(Add(b.tensor_records,b.bond_records)),
    pages(count/kPageRecords+(count%kPageRecords!=0)),directory_bytes(Times32(pages)),
    base(Add(Add(kHeaderBytes,directory_bytes),32)),bytes(Add(base,Times32(count))) {
    Require(directory_bytes<=kMaxDirectoryBytes,"chunk index directory exceeds size limit");
    Require(bytes<=static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()),"chunk index file exceeds offset limit");
    Require(directory_bytes+32*kPageRecords+512+8192<=std::numeric_limits<std::size_t>::max(),"chunk index workspace overflow");
  }
  std::size_t memory_bytes() const {return static_cast<std::size_t>(directory_bytes+32*kPageRecords+512+8192);}
};
inline void Put(std::array<std::uint8_t,kHeaderBytes>& a,std::size_t p,std::uint64_t v) {
  for(unsigned i=0;i<8;++i)a[p+i]=static_cast<std::uint8_t>(v>>(8*i));
}
inline std::array<std::uint8_t,kHeaderBytes> Header(const ChunkIntegrityBinding& b,const Layout& l) {
  std::array<std::uint8_t,kHeaderBytes> h{};
  const std::uint8_t magic[8]={'S','A','M','C','I','D','X','1'};std::copy(magic,magic+8,h.begin());
  Put(h,8,1);Put(h,16,kPageRecords);Put(h,24,b.source_bytes);Put(h,32,b.tensor_records);
  Put(h,40,b.bond_records);Put(h,48,l.count);Put(h,56,l.pages);
  std::copy(b.index_sha256.begin(),b.index_sha256.end(),h.begin()+64);
  std::copy(b.payload_sha256.begin(),b.payload_sha256.end(),h.begin()+96);
  std::copy(b.document_sha256.begin(),b.document_sha256.end(),h.begin()+128);return h;
}
inline Digest Hash(const std::uint8_t* data,std::size_t n) {
  detail::CheckpointRecoverySha256 h;h.Update(data,n);return h.Final();
}
inline Digest MetadataHash(const std::array<std::uint8_t,kHeaderBytes>& h,const std::vector<Digest>& d) {
  detail::CheckpointRecoverySha256 s;s.Update(h.data(),h.size());
  if(!d.empty())s.Update(d.front().data(),d.size()*32);
  return s.Final();
}
inline void Transfer(int fd,std::uint8_t* p,std::size_t n,std::uint64_t off,bool writing) {
  while(n) {
    const auto done=writing?::pwrite(fd,p,n,static_cast<off_t>(off)) : ::pread(fd,p,n,static_cast<off_t>(off));
    if(done<0&&errno==EINTR)continue;
    Require(done>0,writing?"chunk index write failed":"chunk index read truncated or failed");
    const auto step=static_cast<std::size_t>(done);p+=step;n-=step;off+=step;
  }
}
inline void Write(int fd,const std::uint8_t* p,std::size_t n,std::uint64_t off) {Transfer(fd,const_cast<std::uint8_t*>(p),n,off,true);}
inline void Read(int fd,std::uint8_t* p,std::size_t n,std::uint64_t off) {Transfer(fd,p,n,off,false);}
inline bool Same(const struct stat& a,const struct stat& b) {
  return a.st_dev==b.st_dev&&a.st_ino==b.st_ino&&a.st_size==b.st_size&&
    a.st_mtim.tv_sec==b.st_mtim.tv_sec&&a.st_mtim.tv_nsec==b.st_mtim.tv_nsec&&
    a.st_ctim.tv_sec==b.st_ctim.tv_sec&&a.st_ctim.tv_nsec==b.st_ctim.tv_nsec;
}
struct File {
  int fd=-1;std::string temporary;
  File()=default;File(const File&)=delete;File& operator=(const File&)=delete;
  ~File(){
    if(!temporary.empty()&&fd>=0){struct stat a{},b{};if(::fstat(fd,&a)==0&&::lstat(temporary.c_str(),&b)==0&&a.st_dev==b.st_dev&&a.st_ino==b.st_ino)::unlink(temporary.c_str());}
    if(fd>=0)::close(fd);
  }
};
inline sam::local::MemoryReservation Reserve(const std::shared_ptr<sam::local::MemoryLedger>& l,const Layout& x) {
  Require(static_cast<bool>(l),"chunk index requires memory ledger");return l->ReserveWorkspace(x.memory_bytes());
}
} // namespace chunk_integrity_detail

// File format: little-endian fixed header, SHA256 page directory, SHA256 of
// header+directory, then contiguous 32-byte record digests. One page is resident.
class CheckpointChunkIndexWriter final {
 public:
  using Digest=chunk_integrity_detail::Digest;
  CheckpointChunkIndexWriter(const std::filesystem::path& path,ChunkIntegrityBinding binding,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger)
      :path_(path),binding_(binding),layout_(binding),reservation_(chunk_integrity_detail::Reserve(ledger,layout_)),
       directory_(static_cast<std::size_t>(layout_.pages)),page_(4096) {
    file_.temporary=path.string()+".tmp.XXXXXX";
    file_.fd=::mkstemp(file_.temporary.data());
    chunk_integrity_detail::Require(file_.fd>=0,"chunk index temporary create failed");
  }
  CheckpointChunkIndexWriter(const CheckpointChunkIndexWriter&)=delete;
  CheckpointChunkIndexWriter& operator=(const CheckpointChunkIndexWriter&)=delete;
  void Append(const Digest& digest) {
    chunk_integrity_detail::Require(!finished_&&count_<layout_.count,"chunk index unexpected record");
    page_[used_++]=digest;++count_;if(used_==4096)Flush();
  }
  void Finish(const Digest& document_sha256) {
    using namespace chunk_integrity_detail;
    Require(!finished_&&count_==layout_.count,"chunk index record count mismatch");if(used_)Flush();
    binding_.document_sha256=document_sha256;const auto header=Header(binding_,layout_);
    Write(file_.fd,header.data(),header.size(),0);
    if(!directory_.empty())Write(file_.fd,directory_.front().data(),static_cast<std::size_t>(layout_.directory_bytes),kHeaderBytes);
    const auto authentication=MetadataHash(header,directory_);Write(file_.fd,authentication.data(),authentication.size(),kHeaderBytes+layout_.directory_bytes);
    Require(::fsync(file_.fd)==0,"chunk index fsync failed");
    // A hard link publishes atomically and cannot replace a pre-existing name.
    Require(::link(file_.temporary.c_str(),path_.c_str())==0,"chunk index publication failed or destination exists");
    finished_=true;
    Require(::unlink(file_.temporary.c_str())==0,"chunk index temporary unlink failed");
    file_.temporary.clear();
    File parent;const auto parent_path=path_.parent_path().empty()?std::filesystem::path("."):path_.parent_path();
    parent.fd=::open(parent_path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    Require(parent.fd>=0&&::fsync(parent.fd)==0,"chunk index directory fsync failed");
  }
 private:
  void Flush() {
    using namespace chunk_integrity_detail;const auto bytes=used_*32;
    directory_[static_cast<std::size_t>(page_number_)]=Hash(page_.front().data(),bytes);
    Write(file_.fd,page_.front().data(),bytes,layout_.base+page_number_*4096*32);++page_number_;used_=0;
  }
  std::filesystem::path path_;ChunkIntegrityBinding binding_;chunk_integrity_detail::Layout layout_;
  sam::local::MemoryReservation reservation_;std::vector<Digest> directory_,page_;chunk_integrity_detail::File file_;
  std::uint64_t count_=0,page_number_=0;std::size_t used_=0;bool finished_=false;
};

class CheckpointChunkIndexReader final {
 public:
  using DigestType=chunk_integrity_detail::Digest;
  CheckpointChunkIndexReader(const std::filesystem::path& path,const ChunkIntegrityBinding& binding,
      const std::shared_ptr<sam::local::MemoryLedger>& ledger)
      :path_(path),layout_(binding),reservation_(chunk_integrity_detail::Reserve(ledger,layout_)),
       directory_(static_cast<std::size_t>(layout_.pages)),page_(4096) {
    using namespace chunk_integrity_detail;
    file_.fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);Require(file_.fd>=0,"chunk index open failed");
    Require(::fstat(file_.fd,&initial_)==0&&S_ISREG(initial_.st_mode)&&initial_.st_size>=0&&static_cast<std::uint64_t>(initial_.st_size)==layout_.bytes,"chunk index length/type mismatch");
    std::array<std::uint8_t,kHeaderBytes> h{};Read(file_.fd,h.data(),h.size(),0);
    const auto expected=Header(binding,layout_);Require(std::equal(h.begin(),h.begin()+128,expected.begin()),"chunk index format/source binding mismatch");
    std::copy(h.begin()+128,h.end(),document_.begin());
    if(!directory_.empty())Read(file_.fd,directory_.front().data(),static_cast<std::size_t>(layout_.directory_bytes),kHeaderBytes);
    Read(file_.fd,identity_.data(),identity_.size(),kHeaderBytes+layout_.directory_bytes);
    Require(MetadataHash(h,directory_)==identity_,"chunk index header/directory authentication failed");CheckIdentity();
  }
  CheckpointChunkIndexReader(const CheckpointChunkIndexReader&)=delete;
  CheckpointChunkIndexReader& operator=(const CheckpointChunkIndexReader&)=delete;
  DigestType Digest(std::size_t ordinal) {
    using namespace chunk_integrity_detail;Require(ordinal<layout_.count,"chunk index ordinal out of bounds");
    const std::uint64_t page=ordinal/kPageRecords;
    if(page!=loaded_) {
      CheckIdentity();
      const auto records=std::min(kPageRecords,layout_.count-page*kPageRecords);const auto bytes=static_cast<std::size_t>(records*32);
      Read(file_.fd,page_.front().data(),bytes,layout_.base+page*kPageRecords*32);
      Require(Hash(page_.front().data(),bytes)==directory_[static_cast<std::size_t>(page)],"chunk index digest page authentication failed");
      CheckIdentity();loaded_=page;
    }
    return page_[ordinal%kPageRecords];
  }
  const DigestType& identity() const noexcept {return identity_;}
  const DigestType& document_sha256() const noexcept {return document_;}
  void Finish() const {CheckIdentity();}
 private:
  void CheckIdentity() const {
    struct stat descriptor{},path{};
    chunk_integrity_detail::Require(::fstat(file_.fd,&descriptor)==0&&::lstat(path_.c_str(),&path)==0&&
      chunk_integrity_detail::Same(initial_,descriptor)&&chunk_integrity_detail::Same(initial_,path),"chunk index changed while reading");
  }
  std::filesystem::path path_;chunk_integrity_detail::Layout layout_;sam::local::MemoryReservation reservation_;
  std::vector<DigestType> directory_,page_;chunk_integrity_detail::File file_;struct stat initial_{};
  DigestType identity_{},document_{};std::uint64_t loaded_=std::numeric_limits<std::uint64_t>::max();
};
} // namespace sam::distributed
#endif
