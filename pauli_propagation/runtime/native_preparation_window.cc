#include "native_preparation_window.h"
#include "native_operator_manifest.h"
#include "contracts/sha256_stream.h"
#include <climits>
#include <cstring>

namespace sam::mpo_measurement::inverse {
namespace {
using Hash=sam::detail::Sha256State;
using View=std::string_view;
using local::CheckedAdd;
using local::CheckedMultiply;
using artifact::HashBytes;
void Need(bool ok,const char* reason){if(!ok)throw std::invalid_argument(reason);}
struct Cursor {
  View left;
  View Take(S size){
    Need(size<=left.size(),"truncated preparation window");
    auto part=left.substr(0,size);left.remove_prefix(size);return part;
  }
  std::uint64_t Word(S size){
    const auto part=Take(size);
    std::uint64_t out=0;
    for(S i=0;i<size;++i)out|=std::uint64_t(static_cast<unsigned char>(part[i]))<<(8*i);
    return out;
  }
  Sha256Digest Digest(){
    Sha256Digest out;std::memcpy(out.data(),Take(out.size()).data(),out.size());return out;
  }
};
using WordBytes=std::array<char,8>;
WordBytes Little(std::uint64_t word){
  WordBytes out{};
  for(S i=0;i<out.size();++i)out[i]=static_cast<char>(word>>(8*i));
  return out;
}
template<class A> View Bytes(const A& a){return {reinterpret_cast<const char*>(a.data()),a.size()};}
void Frame(Hash& h,View value){
  const auto len=Little(value.size());
  h.Update(reinterpret_cast<const std::uint8_t*>(len.data()),len.size());
  h.Update(reinterpret_cast<const std::uint8_t*>(value.data()),value.size());
}
Sha256Digest Identity(std::initializer_list<View> fields){
  Hash h;for(const auto field:fields)Frame(h,field);return h.Final();
}
Sha256Digest Representation(View order){
  return Identity({"sam.mpo.preparation.representation.v1",
    "logical-site-order:u32le;seed:normalized-pauli-per-spin;publication:physical-unnormalized",
    "cut:absolute-s>1e-13;bond-cap:none;provider:native-pzgesvd",
    "center:start-0;pair:move-to-left;qr-lq-canonical;cut-center:right",
    "route:adjacent-swaps-lower-position-to-hi-1-and-restore;preserve-gate-endpoint-bit-order",
    "gates:reverse-rx-last,commuting-zz-frozen-entering-support,rx-first;ascending-logical-ids",
    "forward-matrix:c128le,column-major,first-site-most-significant",order});
}
struct Matrix {S arity;View raw;std::vector<C> forward;};
double Component(Cursor& c){
  static_assert(sizeof(double)==8&&std::numeric_limits<double>::is_iec559);
  const auto word=c.Word(8);double out;std::memcpy(&out,&word,sizeof(out));
  Need(std::isfinite(out),"nonfinite forward gate");return out;
}
std::vector<Matrix> Matrices(Cursor c,S count){
  Need(c.Take(8)=="SMPGATE1"&&c.Word(4)==count,"invalid preparation table");
  std::vector<Matrix> table;table.reserve(count);
  for(S i=0;i<count;++i){
    const S arity=c.Word(1);Need(arity==1||arity==2,"invalid matrix arity");
    const S entries=S(1)<<(2*arity);
    Matrix m{arity,c.Take(16*entries),{}};m.forward.reserve(entries);
    Cursor values{m.raw};
    for(S j=0;j<entries;++j){
      const double real=Component(values),imag=Component(values);
      m.forward.emplace_back(real,imag);
    }
    table.push_back(std::move(m));
  }
  Need(c.left.empty(),"trailing preparation table");return table;
}
void Geometry(Cursor& c,const WindowPins& p,OperatorWindow& w){
  const auto order=c.Take(4*p.sites);
  Need(Representation(order)==p.compression,"preparation representation differs");
  const auto source=Little(p.source_step),ordinal=Little(p.source_operation);
  const auto boundary=std::string(Bytes(ordinal))+std::string(Bytes(source));
  Need(Identity({"sam.mpo.preparation.source-generation.v1",Bytes(p.program),boundary,
                 Bytes(p.compression)})==p.generation,"preparation generation differs");
  Cursor positions{order};std::vector<bool> seen(p.sites,false);
  w.physical_order.reserve(p.sites);
  for(S i=0;i<p.sites;++i){
    const S site=positions.Word(4);
    Need(site<p.sites&&!seen[site],"invalid physical permutation");seen[site]=true;
    w.physical_order.push_back(site);
  }
  std::vector<S> z;w.logical_pauli.reserve(p.sites);
  for(S site=0;site<p.sites;++site){
    const unsigned label=static_cast<unsigned>(c.Word(1));
    Need(label==0||(label==3&&z.size()<2),"invalid preparation seed");
    if(label)z.push_back(site);
    w.logical_pauli.push_back(label);
  }
  Need(!z.empty()&&artifact::SeedDigest(p.sites,z)==p.seed,"preparation seed differs");
  const std::string query=z.size()==1?"z-"+std::to_string(z[0]):
    "zz-"+std::to_string(z[0])+"-"+std::to_string(z[1]);
  Need(query==p.query,"preparation query seed differs");
}
}

S PreparationDecodeBytes(const WindowPins& p){
  Need(p.sites&&p.sites<=INT_MAX&&p.depth&&p.depth<=INT_MAX&&p.target_step>p.source_step&&
       p.target_step-p.source_step==p.depth&&p.target_step<=INT64_MAX&&p.source_operation<=INT64_MAX&&
       p.source_step<=p.source_operation/4&&p.entries&&p.entries<=UINT32_MAX&&p.gates/2>=p.depth&&
       p.query.size()>=3&&p.query.size()<=24,"invalid preparation owner dimensions");
  const auto fixed=CheckedAdd({106,p.query.size(),CheckedMultiply({5,p.sites}),CheckedMultiply({44,p.depth})});
  Need(p.page_bytes>=CheckedAdd({fixed,CheckedMultiply({9,p.gates})})&&
       p.page_bytes<=CheckedAdd({fixed,CheckedMultiply({13,p.gates})})&&
       p.table_bytes>=CheckedAdd({12,CheckedMultiply({65,p.entries})})&&
       p.table_bytes<=CheckedAdd({12,CheckedMultiply({257,p.entries})})&&
       p.table_bytes<=UINT64_MAX/8&&p.page_bytes<=UINT64_MAX/8,"invalid preparation wire bound");
  Need(Identity({"sam.mpo.preparation.owner.v1",Bytes(p.logical),Bytes(p.prefix),Bytes(p.compression),
                 Bytes(p.generation)})==p.owner,"preparation owner hash differs");
  return CheckedAdd({65536,4096,CheckedMultiply({384,p.sites}),CheckedMultiply({1280,p.depth}),
    CheckedMultiply({1536,p.gates}),CheckedMultiply({1536,p.entries}),CheckedMultiply({2,p.page_bytes}),
    CheckedMultiply({2,p.table_bytes})});
}

OperatorWindow DecodePreparationWindow(const WindowPins& p,View page,View table,S admitted){
  Need(PreparationDecodeBytes(p)<=admitted,"preparation metadata budget");
  Need(page.size()==p.page_bytes&&table.size()==p.table_bytes&&HashBytes(page)==p.page_sha&&
       HashBytes(table)==p.table_sha,"preparation wire length or SHA differs");
  Cursor c{page};
  Need(c.Take(8)=="SMPWIND1"&&c.Word(8)==p.source_operation&&c.Word(8)==p.source_step&&
       c.Word(8)==p.target_step&&c.Word(4)==p.sites&&c.Word(4)==p.depth&&c.Digest()==p.program&&
       c.Digest()==p.physical&&c.Word(2)==p.query.size()&&c.Take(p.query.size())==p.query,
       "preparation window identity differs");
  OperatorWindow w{Sha256Hex(p.program),Sha256Hex(p.physical),p.query,p.source_step,p.target_step,{},{},{}};
  Geometry(c,p,w);
  auto matrices=Matrices({table},p.entries);
  Hash state;Frame(state,"sam.mpo.preparation.executed-prefix.v1");
  S remaining=p.gates;w.reverse_layers.reserve(p.depth);
  for(S i=1;i<=p.depth;++i){
    const S step=c.Word(8);auto prefix=c.Digest();const S count=c.Word(4);
    Need(step==p.target_step-i&&count>=2&&count<=remaining,"invalid preparation layer");
    remaining-=count;Frame(state,Bytes(Little(count)));
    ReverseLayer layer{step,Sha256Hex(prefix),{}};layer.gates.reserve(count);
    for(S j=0;j<count;++j){
      const S arity=c.Word(1),id=c.Word(4);
      Need(id<matrices.size()&&arity==matrices[id].arity,"invalid gate matrix reference");
      const auto sites=c.Take(4*arity);Cursor indices{sites};Gate gate;
      gate.sites.reserve(arity);
      for(S k=0;k<arity;++k){
        const S site=indices.Word(4);
        Need(site<p.sites&&(!k||gate.sites.back()<site),"invalid gate endpoint order");
        gate.sites.push_back(site);
      }
      Frame(state,sites);Frame(state,matrices[id].raw);
      gate.forward=matrices[id].forward;layer.gates.push_back(std::move(gate));
    }
    auto snapshot=state;
    Need(snapshot.Final()==prefix&&(i!=p.depth||prefix==p.prefix),"invalid executed preparation prefix");
    w.reverse_layers.push_back(std::move(layer));
  }
  Need(!remaining&&c.left.empty(),"invalid preparation page end");
  return w;
}
}
