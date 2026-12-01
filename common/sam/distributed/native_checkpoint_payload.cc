#include "distributed/native_checkpoint_payload.h"
#include <cstring>
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE 1
#endif
namespace sam::distributed::checkpoint_payload {
void WriteAll(int fd,const void* p,S size){
  const auto* at=static_cast<const char*>(p);
  while(size){const auto n=::write(fd,at,size);if(n<0&&errno==EINTR)continue;if(n<=0)throw std::system_error(errno,std::generic_category(),"native checkpoint write");at+=n;size-=S(n);}
}
void WriteNew(const fs::path& p,const std::string& s){Fd fd(::open(p.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600));WriteAll(fd.fd,s.data(),s.size());fd.Sync();}
void SyncDir(const fs::path& p){Fd fd(::open(p.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW));fd.Sync();}
std::string ReadSmall(const fs::path& p,S maximum){
  Need(fs::is_regular_file(fs::symlink_status(p)),"native checkpoint metadata is not a regular file");
  const auto n=fs::file_size(p);if(n>maximum)throw local::ResourceLimit("native checkpoint metadata exceeds admitted budget");
  std::string s(S(n),'\0');std::ifstream in(p,std::ios::binary);in.read(s.data(),std::streamsize(n));
  Need(bool(in)&&in.peek()==std::char_traits<char>::eof(),"native checkpoint metadata read changed");return s;
}
std::string Digest(const std::string& s){return Sha256Hex(ComputeSha256(reinterpret_cast<const std::uint8_t*>(s.data()),s.size()));}
void ValidatePayloadLengths(const fs::path& dir,const J& files){
  for(const auto& f:files){const auto path=dir/f.at("file").get<std::string>();
    Need(fs::is_regular_file(fs::symlink_status(path))&&fs::file_size(path)==f.at("bytes").get<U>(),"native checkpoint payload length mismatch");
  }
}
std::string RankName(S rank,const char* suffix){return "rank-"+std::to_string(rank)+suffix;}
void PutDouble(double x,std::uint8_t* p){U word;std::memcpy(&word,&x,8);for(unsigned b=0;b<8;++b)p[b]=std::uint8_t(word>>(8*b));}
void PublishDirectory(const fs::path& stage,const fs::path& target,S ranks){
  bool fallback=false;
#if defined(__linux__) && defined(SYS_renameat2)
  if(::syscall(SYS_renameat2,AT_FDCWD,stage.c_str(),AT_FDCWD,target.c_str(),RENAME_NOREPLACE)!=0){
    const int reason=errno;fallback=reason==EINVAL||reason==ENOSYS||reason==EOPNOTSUPP;
    if(!fallback)throw std::system_error(reason,std::generic_category(),"native checkpoint no-replace publication");
  }
#else
  fallback=true;
#endif
  if(!fallback){
    try{SyncDir(target.parent_path());}catch(...){throw local::InternalFault("native checkpoint is visible but parent durability is uncertain");}
    return;
  }
  // Some shared filesystems do not implement renameat2 flags. Exclusive mkdir
  // and hard links preserve no-replace semantics. COMPLETE is linked last, so
  // a partial directory is never interpreted as a recoverable checkpoint.
  Need(fs::create_directory(target),"native checkpoint target already exists");
  const auto link=[&](const std::string& name){
    if(::link((stage/name).c_str(),(target/name).c_str())!=0)
      throw std::system_error(errno,std::generic_category(),"native checkpoint exclusive publication link");
  };
  for(S rank=0;rank<ranks;++rank){link(RankName(rank,".bin"));link(RankName(rank,".json"));}
  link("manifest.json");SyncDir(target);link("COMPLETE.json");
  try{SyncDir(target);SyncDir(target.parent_path());}catch(...){throw local::InternalFault("native checkpoint completion is visible but durability is uncertain");}
  // Only remove names this attempt created, after the completed directory is
  // durable. Cleanup failure cannot turn a valid checkpoint into a failure.
  std::error_code ignored;
  for(S rank=0;rank<ranks;++rank){fs::remove(stage/RankName(rank,".bin"),ignored);fs::remove(stage/RankName(rank,".json"),ignored);}
  for(const auto* name:{"manifest.json","COMPLETE.json"})fs::remove(stage/name,ignored);
  fs::remove(stage,ignored);
}

}
