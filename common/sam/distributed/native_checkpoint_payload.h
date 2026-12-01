#ifndef SAM_DISTRIBUTED_NATIVE_CHECKPOINT_PAYLOAD_H_
#define SAM_DISTRIBUTED_NATIVE_CHECKPOINT_PAYLOAD_H_
#include "contracts/sha256.h"
#include "local/memory_budget.h"
#include "local/local_errors.h"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <chrono>
#include <cmath>
#include <functional>
#include <system_error>
#include <fcntl.h>
#include <unistd.h>
namespace sam::distributed::checkpoint_payload {
using J=nlohmann::ordered_json;using S=std::size_t;using U=std::uint64_t;
namespace fs=std::filesystem;
inline void Need(bool b,const char* m){if(!b)throw local::LocalInputError(m);}
inline S Add(S a,S b){return local::CheckedAdd({a,b});}
struct Fd{
  int fd=-1;
  explicit Fd(int v):fd(v){if(fd<0)throw std::system_error(errno,std::generic_category(),"native checkpoint open");}
  ~Fd(){if(fd>=0)::close(fd);}
  void Sync(){if(::fsync(fd)!=0)throw std::system_error(errno,std::generic_category(),"native checkpoint fsync");}
};

void WriteAll(int,const void*,S);
void WriteNew(const fs::path&,const std::string&);
void SyncDir(const fs::path&);
std::string ReadSmall(const fs::path&,S);
std::string Digest(const std::string&);
void ValidatePayloadLengths(const fs::path&,const J&);
std::string RankName(S,const char*);
void PutDouble(double,std::uint8_t*);
void PublishDirectory(const fs::path&,const fs::path&,S);
struct PayloadProgress {S rank,block,completed_bytes,total_bytes;const char* phase;};
// Entry needs only .value (std::complex<double>). Reader is purely local;
// its canonical indices need not be persisted for native local-order encoding.
template<class Entry,class Reader>void WriteRankPayload(const fs::path& stage,S rank,
    const std::vector<S>& block_counts,S chunk_bytes,S maximum_metadata_bytes,
    bool strict_readback,Reader read,
    const std::function<void(const PayloadProgress&)>& observe={}){
      using Clock=std::chrono::steady_clock;
      const auto seconds=[](Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();};
      double encode_hash_seconds=0,write_seconds=0,fsync_seconds=0,strict_readback_seconds=0;
      const S capacity=chunk_bytes/16;
      std::vector<Entry> entries(capacity);
      std::vector<std::uint8_t> bytes(chunk_bytes);
      J chunks=J::array(),counts=J::array();S fill=0,total=0,current_block=0,expected_bytes=0;
      for(auto n:block_counts)expected_bytes=Add(expected_bytes,local::CheckedMultiply({n,16}));
      if(observe)observe({rank,0,0,expected_bytes,"writing"});
      Fd out(::open((stage/RankName(rank,".bin")).c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600));
      auto flush=[&]{if(!fill)return;auto started=Clock::now();chunks.push_back(Sha256Hex(ComputeSha256(bytes.data(),fill)));encode_hash_seconds+=seconds(started);
        started=Clock::now();WriteAll(out.fd,bytes.data(),fill);write_seconds+=seconds(started);total=Add(total,fill);fill=0;
        if(observe)observe({rank,current_block,total,expected_bytes,"writing"});};
      for(S b=0;b<block_counts.size();++b){
        current_block=b;S n=block_counts[b];counts.push_back(n);
        for(S at=0;at<n;){const auto started=Clock::now();const S take=std::min(n-at,(bytes.size()-fill)/16);read(b,at,take,entries.data());
          for(S k=0;k<take;++k){auto z=entries[k].value;Need(std::isfinite(z.real())&&std::isfinite(z.imag()),"native checkpoint nonfinite payload");PutDouble(z.real(),bytes.data()+fill);PutDouble(z.imag(),bytes.data()+fill+8);fill+=16;}
          encode_hash_seconds+=seconds(started);at+=take;if(fill==bytes.size())flush();
        }
      }
      flush();auto sync_started=Clock::now();out.Sync();fsync_seconds+=seconds(sync_started);
      if(strict_readback){
        const auto started=Clock::now();
        std::ifstream in(stage/RankName(rank,".bin"),std::ios::binary);S remaining=total;
        for(const auto& h:chunks){const S take=std::min(remaining,bytes.size());in.read(reinterpret_cast<char*>(bytes.data()),std::streamsize(take));Need(bool(in)&&Sha256Hex(ComputeSha256(bytes.data(),take))==h,"native checkpoint strict readback mismatch");remaining-=take;}
        Need(!remaining&&in.peek()==std::char_traits<char>::eof(),"native checkpoint strict length mismatch");
        strict_readback_seconds=seconds(started);
      }
      const J info={{"rank",rank},{"file",RankName(rank,".bin")},{"bytes",total},{"block_counts",counts},{"chunks",chunks},
        {"runtime",{{"timing_scope","local-payload-only"},{"encode_hash_seconds",encode_hash_seconds},{"write_seconds",write_seconds},{"fsync_seconds",fsync_seconds},{"strict_readback_seconds",strict_readback_seconds},{"strict_readback",strict_readback},{"bytes",total},{"chunk_count",chunks.size()}}}};
      const auto json=info.dump();Need(json.size()<=maximum_metadata_bytes,"native checkpoint rank metadata exceeds budget");
      WriteNew(stage/RankName(rank,".json"),json);
      if(observe)observe({rank,current_block,total,expected_bytes,"shard-durable"});

}
}
#endif
