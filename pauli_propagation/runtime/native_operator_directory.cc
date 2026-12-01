#include "native_operator_directory.h"
#include "distributed/native_checkpoint_payload.h"
#include <chrono>
#include <climits>
#include <fcntl.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace sam::mpo_measurement::artifact {
namespace {
using Clock=std::chrono::steady_clock;
constexpr int directory_flags=O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC;
void Check(int result,const char* operation){
  if(result<0)throw std::system_error(errno,std::generic_category(),operation);
}
void Component(const std::string& name){
  ValidateRelativePath(name);
  if(name.find('/')!=name.npos)throw local::LocalInputError("MPO expected one directory component");
}
Size RegularLength(int fd){
  struct stat info{};
  Check(::fstat(fd,&info),"MPO metadata fstat");
  if(!S_ISREG(info.st_mode)||info.st_size<0||std::uint64_t(info.st_size)>INT64_MAX)
    throw local::LocalInputError("invalid MPO metadata file");
  return static_cast<Size>(info.st_size);
}
distributed::checkpoint_payload::Fd OpenRead(const PinnedDirectory& dir,const std::string& name){
  Component(name);
  return distributed::checkpoint_payload::Fd(::openat(dir.fd(),name.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC));
}
void ReadExact(int fd,char* dest,Size length){
  for(Size at=0;at<length;){
    const auto n=::pread(fd,dest+at,std::min<Size>(length-at,INT_MAX),static_cast<off_t>(at));
    if(n<0&&errno==EINTR)continue;
    if(n<0)throw std::system_error(errno,std::generic_category(),"MPO metadata read");
    if(!n)throw local::LocalInputError("MPO metadata truncated");
    at+=static_cast<Size>(n);
  }
  if(RegularLength(fd)!=length)throw local::LocalInputError("MPO metadata length changed");
}
void Sync(int fd,PublicationStatistics& stats){
  const auto start=Clock::now();
  Check(::fsync(fd),"MPO publication fsync");
  stats.fsync_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
}
void NewFile(int dir,const char* name,std::string_view bytes,PublicationStatistics& stats){
  distributed::checkpoint_payload::Fd member(::openat(dir,name,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600));
  auto start=Clock::now();
  distributed::checkpoint_payload::WriteAll(member.fd,bytes.data(),bytes.size());
  stats.write_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
  stats.bytes_written=local::CheckedAdd({stats.bytes_written,bytes.size()});
  struct stat info{};
  Check(::fstat(member.fd,&info),"MPO publication file length");
  if(!S_ISREG(info.st_mode)||info.st_size<0||static_cast<std::uint64_t>(info.st_size)!=bytes.size())
    throw local::LocalInputError("MPO publication metadata length differs");
  Sync(member.fd,stats);
  start=Clock::now();
  Check(::close(std::exchange(member.fd,-1)),"MPO publication close");
  stats.close_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
}
}
PinnedDirectory::PinnedDirectory(int fd):fd_(fd){Check(fd,"MPO open pinned directory");}
PinnedDirectory::PinnedDirectory(PinnedDirectory&& rhs)noexcept:fd_(std::exchange(rhs.fd_,-1)){}
PinnedDirectory& PinnedDirectory::operator=(PinnedDirectory&& rhs)noexcept{
  if(this!=&rhs){if(fd_>=0)::close(fd_);fd_=std::exchange(rhs.fd_,-1);}
  return *this;
}
PinnedDirectory::~PinnedDirectory(){if(fd_>=0)::close(fd_);}
std::string Leaf(std::string_view path){
  ValidateRelativePath(path);return std::string(path.substr(path.rfind('/')+1));
}
PinnedDirectory PinnedDirectory::Parent(const std::filesystem::path& base,std::string_view path){
  return WalkParent(Anchor(base),path);
}
PinnedDirectory PinnedDirectory::Anchor(const std::filesystem::path& base){
  return PinnedDirectory(::open(base.c_str(),directory_flags));
}
PinnedDirectory PinnedDirectory::ParentOf(std::string_view path)const{
  return WalkParent(PinnedDirectory(::openat(fd_,".",directory_flags)),path);
}
PinnedDirectory PinnedDirectory::WalkParent(PinnedDirectory result,std::string_view path){
  ValidateRelativePath(path);
  for(auto pos=path.find('/');pos!=path.npos;pos=path.find('/')){
    result=result.Child(std::string(path.substr(0,pos)));
    path.remove_prefix(pos+1);
  }
  return result;
}
PinnedDirectory PinnedDirectory::Child(const std::string& name)const{
  Component(name);
  return PinnedDirectory(::openat(fd_,name.c_str(),directory_flags));
}
void PinnedDirectory::Create(const std::string& name)const{
  Component(name);Check(::mkdirat(fd_,name.c_str(),0700),"MPO exclusive attempt mkdir");
}
AdmittedJson ReadManifestMember(const PinnedDirectory& dir,const std::string& name,
    const std::shared_ptr<local::MemoryLedger>& ledger,MetadataLimits limits,Size live){
  auto fd=OpenRead(dir,name);
  AdmittedJson wire(ledger,limits,live,RegularLength(fd.fd));
  ReadExact(fd.fd,wire.data(),wire.bytes().size());
  return wire;
}
void ReadReady(const PinnedDirectory& dir,const Sha256Digest& expected){
  auto fd=OpenRead(dir,"READY");
  std::array<char,65> marker;
  if(RegularLength(fd.fd)!=marker.size())throw local::LocalInputError("MPO READY length differs");
  ReadExact(fd.fd,marker.data(),marker.size());
  CheckReady({marker.data(),marker.size()},expected);
}
Sha256Digest PublishRoot(const PinnedDirectory& parent,const PinnedDirectory& attempt,
                         std::string_view bytes,PublicationStatistics& stats){
  const auto start=Clock::now();
  const auto root=HashBytes(bytes);
  stats.hash_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
  stats.bytes_hashed=local::CheckedAdd({stats.bytes_hashed,bytes.size()});
  NewFile(attempt.fd(),"root.json",bytes,stats);
  Sync(attempt.fd(),stats);
  NewFile(attempt.fd(),".READY.pending",Sha256Hex(root)+"\n",stats);
  Check(::linkat(attempt.fd(),".READY.pending",attempt.fd(),"READY",0),"MPO no-replace READY link");
  try{
    Check(::unlinkat(attempt.fd(),".READY.pending",0),"MPO staged marker unlink");
    Sync(attempt.fd(),stats);Sync(parent.fd(),stats);
  }catch(...){
    std::throw_with_nested(VisibleMarkerError("physical MPO READY is visible; cleanup or durability uncertain"));
  }
  return root;
}
}
