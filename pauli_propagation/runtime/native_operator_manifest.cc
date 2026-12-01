#include "native_operator_manifest.h"
#include "contracts/sha256_stream.h"
#include "local/local_errors.h"
#include "json.hpp"
#include <algorithm>
#include <charconv>
#include <climits>
#include <limits>

namespace sam::mpo_measurement::artifact {
namespace {
constexpr Size kFileMax=INT64_MAX;
constexpr Size kAxisMax=INT_MAX;
using local::CheckedAdd;
using local::CheckedMultiply;
void Need(bool ok,const char* message){
  if(!ok)throw local::LocalInputError(message);
}
void Admit(Size bytes,Size limit){
  if(bytes>limit)throw local::ResourceLimit("physical MPO metadata budget exceeded");
}
Size FileSize(Size n){
  Need(n<=kFileMax,"physical MPO signed file offset overflow");
  return n;
}
void HashWord(detail::Sha256State& state,std::uint64_t word){
  std::uint8_t bytes[8];
  for(unsigned i=0;i<8;++i)bytes[i]=static_cast<std::uint8_t>(word>>(8*i));
  state.Update(bytes,sizeof(bytes));
}
template<Size N> void Domain(detail::Sha256State& state,const char (&name)[N]){
  state.Update(reinterpret_cast<const std::uint8_t*>(name),N); // N includes one terminating NUL.
}
Sha256Digest FactorContent(const NumericalManifest& root,const StoredSpin& spin){
  detail::Sha256State hash;
  Domain(hash,"sam.mpo.factor-content.v1");
  for(auto word:{spin.left_dim,spin.right_dim,spin.tile,root.chunk_elements,root.grid[0],root.grid[1]})
    HashWord(hash,word);
  for(auto rank:root.order)HashWord(hash,rank);
  hash.Update(spin.ranks_head.data(),spin.ranks_head.size());
  return hash.Final();
}
local::MemoryReservation ParseWorkspace(const std::shared_ptr<local::MemoryLedger>& ledger,
                                        MetadataLimits limits,Size live,Size length){
  Need(ledger&&limits.wire_bytes&&limits.metadata_bytes&&limits.wire_bytes<=kFileMax&&
       limits.metadata_bytes<=kFileMax,"physical MPO finite metadata limits required");
  Admit(length,limits.wire_bytes);
  // Input string, one decoded string and temporary JSON lexer/UTF-8 buffers.
  // No JSON containers are materialized, even for malformed nested input.
  // Includes overlapping return strings and the validation permutation bitmap.
  const Size bytes=CheckedAdd({16384,CheckedMultiply({32,length})});
  Admit(CheckedAdd({live,bytes}),limits.metadata_bytes);
  return ledger->ReserveWorkspace(bytes);
}

// Each call site defines its grammar. Objects accept arbitrary field order,
// but at most the fixed field set. Arrays are visited incrementally. Only a
// single JSON string token is handed to the standard UTF-8/escape decoder.
class Cursor {
 public:
  explicit Cursor(std::string_view bytes):tail_(bytes){}
  void Finish(){Space();Need(tail_.empty(),"physical MPO trailing JSON bytes");}
  std::string String(Size max_decoded){
    Space();
    Need(!tail_.empty()&&tail_.front()=='"',"physical MPO expected JSON string");
    bool escaped=false;
    Size n=1;
    while(n<tail_.size()){
      const char c=tail_[n++];
      if(escaped)escaped=false;
      else if(c=='\\')escaped=true;
      else if(c=='"'){
        // A Unicode/JSON escape consumes at most six bytes per decoded UTF-8 byte.
        Need((n-2)/6<=max_decoded,"physical MPO JSON string too long");
        auto token=nlohmann::json::parse(tail_.begin(),tail_.begin()+n);
        auto value=std::move(token.get_ref<std::string&>());
        Need(value.size()<=max_decoded,"physical MPO JSON string too long");
        tail_.remove_prefix(n);return value;
      }
    }
    throw local::LocalInputError("physical MPO unterminated JSON string");
  }
  Size Number(Size low=0,Size high=kFileMax){
    Space();
    const auto start=tail_.data();
    Size length=0;
    while(length<tail_.size()&&tail_[length]>='0'&&tail_[length]<='9')++length;
    Need(length&&length<=19&&(length==1||start[0]!='0'),"physical MPO invalid JSON integer");
    std::uint64_t value=0;
    auto parsed=std::from_chars(start,start+length,value);
    Need(parsed.ec==std::errc{}&&value<=kFileMax&&value>=low&&value<=high,"physical MPO integer range");
    tail_.remove_prefix(length);return static_cast<Size>(value);
  }
  template<class Item> Size Array(Size maximum,Item item){
    Require('[');
    Size count=0;
    if(!Take(']')){
      do{
        Need(count<maximum,"physical MPO excess array entries");
        item(count++);
      }while(Take(','));
      Require(']');
    }
    return count;
  }
  template<Size N,class Field>void Object(const char* const (&names)[N],Field field){
    static_assert(N<32);
    Require('{');
    unsigned seen=0;
    do{
      const auto key=String(32);
      const auto it=std::find(std::begin(names),std::end(names),key);
      Need(it!=std::end(names),"physical MPO unknown JSON key");
      const Size index=static_cast<Size>(it-std::begin(names));
      const auto bit=1u<<index;
      Need(!(seen&bit),"physical MPO duplicate JSON key");
      seen|=bit;Require(':');field(index);
    }while(Take(','));
    Require('}');
    Need(seen==((1u<<N)-1),"physical MPO missing JSON field");
  }
 private:
  void Space(){
    const auto p=tail_.find_first_not_of(" \t\r\n");
    tail_.remove_prefix(p==std::string_view::npos?tail_.size():p);
  }
  bool Take(char c){
    Space();
    if(tail_.empty()||tail_.front()!=c)return false;
    tail_.remove_prefix(1);return true;
  }
  void Require(char c){Need(Take(c),"physical MPO malformed JSON delimiter");}
  std::string_view tail_;
};

void CheckIdentity(Cursor& json,Size field,const PayloadIdentity& expected){
  const Sha256Digest* pins[]={&expected.program,&expected.prefix,&expected.seed,&expected.compression,&expected.generation};
  Need(Digest(json.String(64))==*pins[field],"physical MPO payload identity differs from request");
}
void ValidateRequest(const LogicalRequest& req,Size wire_size){
  Need(req.source_step<=kFileMax/4&&req.source_operation>=4*req.source_step&&
       req.source_operation<=kFileMax&&req.target_step>req.source_step&&req.target_step<=kFileMax&&
       !req.query_id.empty()&&req.identity.generation!=Sha256Digest{},"invalid physical MPO logical request");
  const Size n=req.physical_order.size();
  Need(n&&n<=kAxisMax&&n<=wire_size,"invalid physical MPO logical order length");
  std::vector<bool> seen(n);
  for(auto site:req.physical_order){
    Need(site<n&&!seen[site],"invalid physical MPO logical order permutation");
    seen[site]=true;
  }
}
StoredSpin Spin(Cursor& json){
  static constexpr const char* keys[]={"logical_site","left_dim","right_dim","tile","ranks_sha256"};
  StoredSpin spin;
  json.Object(keys,[&](Size key){
    switch(key){
      case 0:spin.logical_site=json.Number(0,kAxisMax-1);break;
      case 1:spin.left_dim=json.Number(1,kAxisMax/2);break;
      case 2:spin.right_dim=json.Number(1,kAxisMax/2);break;
      case 3:spin.tile=json.Number(1,kAxisMax);break;
      case 4:spin.ranks_head=Digest(json.String(64));break;
    }
  });
  FileSize(CheckedMultiply({64,spin.left_dim,spin.right_dim}));
  return spin;
}
struct Counts {Shape grid{};Size ranks=0,chunk=0;};
Counts ReadLayout(std::string_view bytes,const LogicalRequest& req,NumericalManifest* out){
  Cursor json(bytes);
  static constexpr const char* keys[]={"program_sha256","prefix_sha256","seed_sha256","compression_sha256",
    "generation_sha256","schema","scalar","endian","matrix","normalization","grid","rank_order","chunk_elements","spins"};
  static constexpr const char* conventions[]={"sam.mpo.physical.v1","complex128","little","G[2*r+out,2*l+in]","physical_unnormalized"};
  Counts info;
  json.Object(keys,[&](Size key){
    if(key<5){CheckIdentity(json,key,req.identity);return;}
    if(key<10){Need(json.String(32)==conventions[key-5],"physical MPO root convention mismatch");return;}
    switch(key){
      case 10:
        Need(json.Array(2,[&](Size i){info.grid[i]=json.Number(1,kAxisMax);})==2,"physical MPO grid length");
        break;
      case 11:
        info.ranks=json.Array(kAxisMax,[&](Size slot){
          auto rank=json.Number(0,kAxisMax-1);
          if(out){
            Need(slot<out->order.size()&&rank<out->order.size()&&out->inverse[rank]==out->order.size(),
                 "invalid physical MPO rank permutation");
            out->order[slot]=rank;out->inverse[rank]=slot;
          }
        });break;
      case 12:info.chunk=json.Number(1,kFileMax/16);break;
      case 13:{
        Size previous=1;
        const Size count=json.Array(req.physical_order.size(),[&](Size i){
          auto spin=Spin(json);
          Need(spin.left_dim==previous&&spin.logical_site==req.physical_order[i],
               "physical MPO site order or bond continuity mismatch");
          previous=spin.right_dim;
          if(out)out->spins[i]=spin;
        });
        Need(count==req.physical_order.size()&&previous==1,"physical MPO boundary or site count mismatch");
        break;
      }
    }
  });
  json.Finish();
  Need(info.ranks&&CheckedMultiply({info.grid[0],info.grid[1]})==info.ranks,"physical MPO rank grid size mismatch");
  return info;
}
} // namespace

Sha256Digest Digest(std::string_view value){
  Need(value.size()==64&&value.find_first_not_of("0123456789abcdef")==value.npos,"noncanonical physical MPO digest");
  return ParseSha256Hex(value);
}
Sha256Digest HashBytes(std::string_view bytes){
  Need(bytes.size()<=UINT64_MAX/8,"physical MPO SHA length overflow");
  detail::Sha256State hash;
  hash.Update(reinterpret_cast<const std::uint8_t*>(bytes.data()),bytes.size());return hash.Final();
}
Sha256Digest SeedDigest(Size sites,const std::vector<Size>& z){
  Need(sites&&sites<=kAxisMax&&(z.size()==1||z.size()==2),"physical MPO invalid seed geometry");
  detail::Sha256State hash;
  Domain(hash,"sam.mpo.seed.v1");HashWord(hash,sites);HashWord(hash,z.size());
  for(Size i=0;i<z.size();++i){
    Need(z[i]<sites&&(!i||z[i]>z[i-1]),"physical MPO seed sites not sorted and unique");
    HashWord(hash,z[i]);
  }
  return hash.Final();
}
void ValidateRelativePath(std::string_view path){
  for(;;){
    const auto slash=path.find('/');
    const auto part=path.substr(0,slash);
    Need(!part.empty()&&part.back()!='.'&&part.back()!=' '&&
         part.find_first_of("\\:<>\"|?*")==part.npos,"invalid physical MPO relative path");
    for(unsigned char c:part)Need(c>=32,"physical MPO invalid path character");
    const auto stem=part.substr(0,part.find('.'));
    if(stem.size()==3||stem.size()==4){
      std::string upper(stem);
      for(auto& c:upper)if(c>='a'&&c<='z')c=static_cast<char>(c-'a'+'A');
      Need(upper!="CON"&&upper!="AUX"&&upper!="PRN"&&upper!="NUL"&&
           !(upper.size()==4&&(upper.compare(0,3,"COM")==0||upper.compare(0,3,"LPT")==0)&&
             upper[3]>='1'&&upper[3]<='9'),"physical MPO reserved path component");
    }
    if(slash==path.npos)return;
    path.remove_prefix(slash+1);
  }
}
void CheckReady(std::string_view bytes,const Sha256Digest& root){
  Need(bytes.size()==65&&bytes.back()=='\n'&&Digest(bytes.substr(0,64))==root,"physical MPO READY mismatch");
}
Size LogicalRequest::Bytes()const{
  return CheckedAdd({sizeof(*this),256,query_id.capacity(),CheckedMultiply({sizeof(Size),physical_order.capacity()})});
}
AdmittedJson::AdmittedJson(std::shared_ptr<local::MemoryLedger> ledger,MetadataLimits limits,Size live,Size length)
  :ledger_(std::move(ledger)),limits_(limits),live_(live),workspace_(ParseWorkspace(ledger_,limits,live,length)),
   raw_(length,'\0'){}
void AdmittedJson::BeginDecode(){
  Need(ledger_&&!consumed_,"physical MPO JSON admission already consumed");
  consumed_=true;
}
local::MemoryReservation AdmittedJson::Retain(Size bytes)const{
  Admit(CheckedAdd({live_,workspace_.bytes(),bytes}),limits_.metadata_bytes);
  return ledger_->ReserveResident(bytes);
}
CheckedBinding ParseBinding(AdmittedJson&& wire,const Sha256Digest& pin,const LogicalRequest& req){
  wire.BeginDecode();
  Need(HashBytes(wire.bytes())==pin,"physical MPO binding byte pin differs");
  ValidateRequest(req,wire.bytes().size());
  Cursor json(wire.bytes());
  static constexpr const char* keys[]={"program_sha256","prefix_sha256","seed_sha256","compression_sha256",
    "generation_sha256","schema","payload_dir","root_sha256","physical_sha256","source_operation","source_step",
    "target_step","query_id","physical_order"};
  std::string path;
  Sha256Digest root{};
  json.Object(keys,[&](Size key){
    if(key<5){CheckIdentity(json,key,req.identity);return;}
    switch(key){
      case 5:Need(json.String(32)=="sam.mpo.physical_binding.v1","physical MPO binding schema");break;
      case 6:path=json.String(wire.bytes().size());ValidateRelativePath(path);break;
      case 7:root=Digest(json.String(64));break;
      case 8:Need(Digest(json.String(64))==req.physical,"physical MPO chronological window mismatch");break;
      case 9:Need(json.Number()==req.source_operation,"physical MPO source operation differs");break;
      case 10:Need(json.Number()==req.source_step,"physical MPO source step differs");break;
      case 11:Need(json.Number()==req.target_step,"physical MPO target differs");break;
      case 12:Need(json.String(req.query_id.size())==req.query_id,"physical MPO query differs");break;
      case 13:
        Need(json.Array(req.physical_order.size(),[&](Size i){
          Need(json.Number()==req.physical_order[i],"physical MPO binding order differs");
        })==req.physical_order.size(),"physical MPO binding length differs");break;
    }
  });
  json.Finish();
  auto lease=wire.Retain(CheckedAdd({sizeof(CheckedBinding),128,path.capacity()}));
  return {std::move(lease),std::move(path),root};
}
NumericalManifest ParseRoot(AdmittedJson&& wire,const Sha256Digest& pin,const LogicalRequest& req){
  wire.BeginDecode();
  Need(HashBytes(wire.bytes())==pin,"physical MPO root byte pin differs");
  ValidateRequest(req,wire.bytes().size());
  const auto counts=ReadLayout(wire.bytes(),req,nullptr);
  const Size n=req.physical_order.size();
  FileSize(CheckedMultiply({n,IndexBytes(counts.ranks)}));
  auto lease=wire.Retain(CheckedAdd({sizeof(NumericalManifest),256,CheckedMultiply({2,sizeof(Size),counts.ranks}),
                                    CheckedMultiply({sizeof(StoredSpin),n})}));
  NumericalManifest root{std::move(lease),counts.grid,counts.chunk,std::vector<Size>(counts.ranks),
                         std::vector<Size>(counts.ranks,counts.ranks),std::vector<StoredSpin>(n)};
  ReadLayout(wire.bytes(),req,&root);
  // Individual descriptor offsets are signed, aggregate counters are size_t.
  // Preflight all full-file spans before a catalog can be returned. Later
  // loads derive only the assigned rank's span, without an N x P table.
  Size total_payload=0,total_index=CheckedMultiply({n,IndexBytes(counts.ranks)});
  for(Size rank=0;rank<counts.ranks;++rank){
    const auto span=root.Shard(0,rank);
    total_payload=CheckedAdd({total_payload,span.payload_length});
    total_index=CheckedAdd({total_index,span.index_length});
  }
  for(auto& spin:root.spins)spin.content=FactorContent(root,spin);
  return root;
}
ShardExtent NumericalManifest::Shard(Size position,Size rank)const{
  Need(position<spins.size()&&rank<inverse.size(),"physical MPO shard coordinate invalid");
  ShardExtent span;
  for(Size i=0;i<spins.size();++i){
    const auto& s=spins[i];
    LocalGeometry geometry({2*s.right_dim,2*s.left_dim},s.tile,grid,inverse[rank]);
    if(i==position){
      span.payload_offset=span.payload_length;
      span.index_offset=span.index_length;
    }
    span.payload_length=FileSize(CheckedAdd({span.payload_length,CheckedMultiply({16,geometry.Elements()})}));
    span.index_length=FileSize(CheckedAdd({span.index_length,IndexBytes(ChunkCount(geometry.Elements(),chunk_elements))}));
  }
  return span;
}
} // namespace sam::mpo_measurement::artifact
