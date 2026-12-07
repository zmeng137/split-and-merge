#ifndef SAM_MPO_MEASUREMENT_NATIVE_WORKER_IO_H_
#define SAM_MPO_MEASUREMENT_NATIVE_WORKER_IO_H_
#include "native_operator_manifest.h"
#include "mps/native/mpi_native_tensor_runtime.h"
#include "json.hpp"
#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>
namespace sam::mpo_measurement::worker_io {
namespace rt=platform::native_runtime;
namespace a=artifact;
namespace fs=std::filesystem;
using J=nlohmann::json;
using S=std::size_t;
using local::CheckedAdd;
using local::CheckedMultiply;
using rt::Require;
inline S Number(const J& j){Require(j.is_number_unsigned(),"unsigned preparation field required");return j.get<S>();}
inline S Num(const J& j,const char* key){return Number(j.at(key));}
inline std::string Text(const J& j,const char* key){return j.at(key).get<std::string>();}
inline S JsonCost(S bytes){return CheckedAdd({65536,CheckedMultiply({256,bytes})});}
inline std::string Raw(const fs::path& path,S bytes){
  Require(bytes<=INT64_MAX,"preparation file length invalid");
  std::ifstream file(path,std::ios::binary);
  std::string raw(bytes,'\0');
  Require(file&&file.read(raw.data(),static_cast<std::streamsize>(bytes))&&file.peek()==EOF,
          "preparation file missing or length differs");
  return raw;
}
inline J ReadJson(const fs::path& path,S length,const sam::Sha256Digest& pin,S cap){
  Require(JsonCost(length)<=cap,"preparation JSON exceeds admission");
  const auto raw=Raw(path,length);
  Require(a::HashBytes(raw)==pin,"preparation command hash differs");
  return J::parse(raw);
}
struct WriteTiming {double serialization=0,publication=0;S calls=0,bytes=0;};
inline void WriteSerialized(const fs::path& path,const std::string& raw,bool replace=false){
  const auto temp=path.string()+".writing";
  std::ofstream out;out.exceptions(std::ios::badbit|std::ios::failbit);
  out.open(temp,std::ios::binary|std::ios::trunc);out<<raw<<'\n';out.close();
  if(replace)fs::rename(temp,path);
  else{fs::create_hard_link(temp,path);fs::remove(temp);}
}
inline void Write(const fs::path& path,const J& value,bool replace=false,WriteTiming* timing=nullptr){
  const double start=timing?MPI_Wtime():0;const auto raw=value.dump();const double serialized=timing?MPI_Wtime():0;
  WriteSerialized(path,raw,replace);
  if(timing){timing->serialization+=serialized-start;timing->publication+=MPI_Wtime()-serialized;
    ++timing->calls;timing->bytes=CheckedAdd({timing->bytes,raw.size(),1});}
}
inline void AgreeDigest(MPI_Comm comm,const sam::Sha256Digest& pin){
  auto root=pin;rt::Mpi(MPI_Bcast(root.data(),32,MPI_BYTE,0,comm));
  rt::Phase(comm,[&]{Require(root==pin,"preparation rank command differs");});
}
inline std::string Line(const fs::path& path){
  std::ifstream in(path);std::string line;std::getline(in,line);
  return line;
}
inline std::vector<S> CpuMask(const char* status,S limit){
  std::ifstream file(status);std::string row;
  while(std::getline(file,row))if(row.rfind("Cpus_allowed_list:",0)==0){
    std::istringstream parts(row.substr(row.find(':')+1));std::string token;
    std::vector<S> cpus;
    while(std::getline(parts,token,',')){
      const auto dash=token.find('-');const S first=std::stoull(token.substr(0,dash));
      const S last=dash==token.npos?first:std::stoull(token.substr(dash+1));
      Require(first<=last&&last<=INT_MAX&&last-first+1<=limit-cpus.size(),"invalid observed CPU binding");
      for(S cpu=first;cpu<=last;++cpu)cpus.push_back(cpu);
    }
    return cpus;
  }
  throw std::runtime_error("rank CPU mask unavailable");
}
struct Group {J path=nullptr;fs::path peak;};
inline Group Cgroup(){
  std::ifstream file("/proc/self/cgroup");std::string row;Group result;
  while(std::getline(file,row)){
    const auto first=row.find(':'),last=row.find(':',first+1);
    if(first==row.npos||last==row.npos)continue;
    const std::string controllers=","+row.substr(first+1,last-first-1)+",",path=row.substr(last+1);
    Require(!path.empty()&&path.front()=='/'&&fs::path(path).lexically_normal()==fs::path(path),
            "invalid observed cgroup path");
    if(controllers.find(",memory,")!=row.npos)
      return {path,fs::path("/sys/fs/cgroup/memory")/fs::path(path).relative_path()/"memory.max_usage_in_bytes"};
    if(first==1&&row[0]=='0'&&last==first+1)
      result={path,fs::path("/sys/fs/cgroup")/fs::path(path).relative_path()/"memory.peak"};
  }
  return result;
}
inline J MeasuredPeak(const Group& group){
  if(group.peak.empty())return nullptr;
  // Confirm that the mount-relative candidate actually owns this process. A
  // namespace-relative cgroup path can otherwise name an unrelated directory.
  std::ifstream members(group.peak.parent_path()/"cgroup.procs");
  int member=0;
  while(members>>member)if(member==getpid()){
    const auto raw=Line(group.peak);
    if(!raw.empty()&&raw.find_first_not_of("0123456789")==raw.npos)return std::stoull(raw);
    break;
  }
  return nullptr;
}
}
#endif
