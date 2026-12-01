#include "distributed/native_checkpoint_v1.h"
#include "contracts/sha256_stream.h"
#include "distributed/native_checkpoint_payload.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <system_error>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE 1
#endif

namespace sam::distributed {
namespace {
using J=nlohmann::ordered_json;
using S=std::size_t;
using U=std::uint64_t;
namespace fs=std::filesystem;
void Need(bool b,const char* m){if(!b)throw local::LocalInputError(m);}
S Add(S a,S b){return local::CheckedAdd({a,b});}
S Mul(S a,S b){return local::CheckedMultiply({a,b});}
constexpr U event=UINT64_C(0x4e43503157524954);
template<class F>void Phase(CollectiveTransport& t,U generation,U phase,F f){
  std::exception_ptr error; auto status=NoDistributedFailure();
  try{f();}catch(...){error=std::current_exception();status=BuildDistributedFailure(DistributedFailureCode::kBackend,t.logical_rank(),event,phase);}
  auto key=BuildCollectiveOperationKey({t.process_group_fingerprint(),event,event,phase,generation});
  if(!t.Agree(key,status).ok()){if(error)std::rethrow_exception(error);throw local::InternalFault("native checkpoint peer failed");}
}
using checkpoint_payload::ReadSmall;
using checkpoint_payload::Digest;
using checkpoint_payload::WriteNew;
using checkpoint_payload::SyncDir;
J NormalizeJson(const AppliedNormalizationRecord& n){return J::array({n.source_generation,n.normalized_generation,n.measured_pre_normalization_norm2,n.scale,n.anchor_block_id,n.normalization_fingerprint});}
AppliedNormalizationRecord ParseNorm(const J& j){Need(j.is_array()&&j.size()==6,"native normalization shape");return {j[0].get<U>(),j[1].get<U>(),j[2].get<double>(),j[3].get<double>(),j[4].get<S>(),j[5].get<U>()};}
J HeaderJson(const CanonicalDistributedCheckpointV2Header& h){
  const auto& i=h.identity;const auto& p=h.provenance;
  J j={{"identity",J::array({i.circuit_fingerprint,i.source_circuit_fingerprint,i.completed_layer_count,i.final_layer_fingerprint,i.runner_configuration_fingerprint})},{"generation",h.generation},{"partition_generation",h.partition_generation},
    {"provenance",J::array({p.layer_plan_fingerprint,p.capability_snapshot_fingerprint,p.partition_fingerprint,p.runtime_fingerprint,p.writer_world_size})},
    {"normalization",NormalizeJson(std::get<AppliedNormalizationRecord>(h.normalization))},{"blocks",J::array()},{"truncation",J::array()},{"warning",nullptr}};
  for(const auto& b:h.logical_blocks)j["blocks"].push_back(J::array({b.block_id,b.physical_site_ids,b.extents}));
  for(const auto& r:h.truncation_journal)j["truncation"].push_back(J::array({r.layer_ordinal,r.occurrence_ordinal,r.full_rank,r.retained_rank,r.relative_discarded_weight,r.tolerance_satisfied,r.hit_rank_cap,r.evidence_fingerprint}));
  if(const auto* w=std::get_if<ToleranceWarningAnchorRecord>(&h.warning_anchor))j["warning"]=J::array({w->rollback_layer_ordinal,w->first_warning_layer_ordinal,w->first_warning_evidence_fingerprint});
  return j;
}
CanonicalDistributedCheckpointV2Header Header(const J& j){
  CanonicalDistributedCheckpointV2Header h{};h.version=2;
  const auto& i=j.at("identity");const auto& p=j.at("provenance");
  Need(i.is_array()&&i.size()==5&&p.is_array()&&p.size()==5,"native checkpoint identity shape");
  h.identity={i[0].get<U>(),i[1].get<std::string>(),i[2].get<S>(),i[3].get<U>(),i[4].get<U>()};
  h.provenance={p[0].get<U>(),p[1].get<U>(),p[2].get<U>(),p[3].get<U>(),p[4].get<S>()};
  h.generation=j.at("generation").get<U>();h.partition_generation=j.at("partition_generation").get<U>();
  const auto n=ParseNorm(j.at("normalization"));h.normalization=n;
  Need(n.normalized_generation==h.generation&&n.source_generation!=UINT64_MAX&&n.source_generation+1==h.generation&&n.normalization_fingerprint&&std::isfinite(n.scale)&&n.scale>0&&std::isfinite(n.measured_pre_normalization_norm2)&&n.measured_pre_normalization_norm2>0&&std::abs(n.scale*n.scale*n.measured_pre_normalization_norm2-1.0)<=1e-12,"native checkpoint normalization invalid");
  h.norm_evidence=DerivedNormalizedEvidence{n.source_generation,n.normalized_generation,n.measured_pre_normalization_norm2,n.scale,n.anchor_block_id,n.normalization_fingerprint};
  for(const auto& b:j.at("blocks")){Need(b.is_array()&&b.size()==3,"native block record invalid");h.logical_blocks.push_back({b[0].get<S>(),b[1].get<std::vector<S>>(),b[2].get<std::array<S,3>>()});}
  for(const auto& r:j.at("truncation")){Need(r.is_array()&&r.size()==8,"native truncation record invalid");h.truncation_journal.push_back({r[0].get<S>(),r[1].get<S>(),r[2].get<S>(),r[3].get<S>(),r[4].get<double>(),r[5].get<bool>(),r[6].get<bool>(),r[7].get<U>()});}
  const auto& w=j.at("warning");if(w.is_null())h.warning_anchor=NoToleranceWarningAnchor{};else{Need(w.is_array()&&w.size()==3,"native warning record invalid");h.warning_anchor=ToleranceWarningAnchorRecord{w[0].get<S>(),w[1].get<S>(),w[2].get<U>()};}
  Need(h.identity.circuit_fingerprint&&h.identity.runner_configuration_fingerprint&&!h.identity.source_circuit_fingerprint.empty()&&h.identity.completed_layer_count&&h.identity.final_layer_fingerprint==h.provenance.layer_plan_fingerprint&&h.provenance.writer_world_size&&h.provenance.partition_fingerprint&&h.provenance.runtime_fingerprint&&h.provenance.capability_snapshot_fingerprint,"native checkpoint identity invalid");
  return h;
}
J BlockJson(const DistributedNativeBlockMetadata& b){return {{"block_id",b.block_id},{"canonical_shape",b.canonical_shape},{"tensor_extents",b.tensor_extents},{"row_axes",b.row_axes},{"column_axes",b.column_axes},{"grid",b.process_grid},{"tile",b.tile},{"owners",b.world_rank_by_grid_slot},{"layout_fingerprint",b.layout_fingerprint},{"runtime_fingerprint",b.runtime_fingerprint}};}
DistributedNativeBlockMetadata Block(const J& j){return {j.at("block_id").get<S>(),j.at("canonical_shape").get<std::array<S,3>>(),j.at("tensor_extents").get<std::vector<S>>(),j.at("row_axes").get<std::vector<S>>(),j.at("column_axes").get<std::vector<S>>(),j.at("grid").get<std::array<S,2>>(),j.at("tile").get<S>(),j.at("owners").get<std::vector<S>>(),{},j.at("layout_fingerprint").get<U>(),j.at("runtime_fingerprint").get<U>()};}
S LocalExtent(S n,S tile,S coord,S processes){const S full=n/tile,rest=n%tile;return Mul(full/processes,tile)+(coord<full%processes?tile:0)+(coord==full%processes?rest:0);}
S ExpectedCount(const DistributedNativeBlockMetadata& b,S rank){
  const auto it=std::find(b.world_rank_by_grid_slot.begin(),b.world_rank_by_grid_slot.end(),rank);if(it==b.world_rank_by_grid_slot.end())return 0;
  S rows=1,cols=1;for(auto a:b.row_axes)rows=Mul(rows,b.tensor_extents.at(a));for(auto a:b.column_axes)cols=Mul(cols,b.tensor_extents.at(a));
  const S slot=S(it-b.world_rank_by_grid_slot.begin());
  return Mul(LocalExtent(rows,b.tile,slot/b.process_grid[1],b.process_grid[0]),LocalExtent(cols,b.tile,slot%b.process_grid[1],b.process_grid[1]));
}
// Conservative encoded size from admitted geometry, before JSON allocation.
// 32x covers simultaneous DOMs, vectors/capacity, strings and parse/write text.
S MetadataBound(const DistributedBlockMps& state,const DistributedCheckpointV2PublicationInput& in,S chunk){
  const auto& blocks=state.native_storage()->blocks();S bound=Add(4096,Mul(in.identity.source_circuit_fingerprint.size(),6));
  bound=Add(bound,Mul(in.truncation_journal.size(),1024));
  for(S b=0;b<blocks.size();++b){const auto& block=blocks[b];S words=32;
    for(const auto* v:{&block.tensor_extents,&block.row_axes,&block.column_axes,&block.world_rank_by_grid_slot})words=Add(words,v->size());
    words=Add(words,state.partition_identity()->ordered_blocks()[b].physical_site_ids.size());
    bound=Add(bound,Mul(words,32));
  }
  for(const auto& bond:state.bonds())bound=Add(bound,Add(128,Mul(bond.singular_values().size(),32)));
  for(S rank=0;rank<state.world_size();++rank){S values=0;for(const auto& b:blocks)values=Add(values,ExpectedCount(b,rank));
    const S bytes=Mul(values,16),chunks=bytes/chunk+(bytes%chunk!=0);
    bound=Add(bound,Add(Add(1024,Mul(blocks.size(),32)),Mul(chunks,80)));
  }
  return bound;
}
using checkpoint_payload::RankName;
using checkpoint_payload::ValidatePayloadLengths;
using checkpoint_payload::PublishDirectory;
} // namespace

J NativeCheckpointV1ManifestJson(const NativeCheckpointV1Manifest& m){
  J blocks=J::array();for(const auto& b:m.blocks)blocks.push_back(BlockJson(b));
  return {{"schema","sam.native_checkpoint.v1"},{"encoding","complex128-little-endian-native-local-column-major-no-padding"},{"integrity","sha256-per-chunk"},{"gauge","right-canonical-normalized"},{"bond_semantics","identity-connectors-not-schmidt-spectrum"},{"storage_fingerprint",m.storage_fingerprint},{"chunk_bytes",m.chunk_bytes},{"semantic_header",HeaderJson(m.header)},{"native_blocks",std::move(blocks)},{"bond_values",m.bond_values},{"rank_files",m.rank_files}};
}
NativeCheckpointV1Manifest ParseNativeCheckpointV1Manifest(const J& j){
  Need(j.at("schema")=="sam.native_checkpoint.v1"&&j.at("encoding")=="complex128-little-endian-native-local-column-major-no-padding"&&j.at("integrity")=="sha256-per-chunk"&&j.at("gauge")=="right-canonical-normalized"&&j.at("bond_semantics")=="identity-connectors-not-schmidt-spectrum","native checkpoint format invalid");
  NativeCheckpointV1Manifest m;m.header=Header(j.at("semantic_header"));m.chunk_bytes=j.at("chunk_bytes").get<S>();m.storage_fingerprint=j.at("storage_fingerprint").get<U>();
  Need(m.chunk_bytes&&m.chunk_bytes%16==0&&m.storage_fingerprint,"native checkpoint chunk/storage invalid");
  for(const auto& b:j.at("native_blocks"))m.blocks.push_back(Block(b));
  m.bond_values=j.at("bond_values").get<std::vector<std::vector<double>>>();m.rank_files=j.at("rank_files");
  Need(!m.blocks.empty()&&m.blocks.size()==m.header.logical_blocks.size()&&m.bond_values.size()+1==m.blocks.size(),"native checkpoint block count invalid");
  std::set<S> sites,ids;
  for(S k=0;k<m.blocks.size();++k){
    const auto& b=m.blocks[k];const auto& l=m.header.logical_blocks[k];
    Need(b.block_id==l.block_id&&b.canonical_shape==l.extents&&ids.insert(b.block_id).second&&!l.physical_site_ids.empty()&&b.tile&&b.layout_fingerprint&&b.runtime_fingerprint&&b.process_grid[0]&&b.process_grid[1]&&Mul(b.process_grid[0],b.process_grid[1])==b.world_rank_by_grid_slot.size(),"native checkpoint block binding invalid");
    Need(l.physical_site_ids.size()<std::numeric_limits<S>::digits&&l.extents[1]==(S(1)<<l.physical_site_ids.size()),"native checkpoint site dimensions invalid");
    for(auto s:l.physical_site_ids)Need(sites.insert(s).second,"native checkpoint duplicate site");
    Need(b.tensor_extents.size()==l.physical_site_ids.size()+2&&b.tensor_extents.front()==l.extents[0]&&b.tensor_extents.back()==l.extents[2],"native checkpoint tensor dimensions invalid");
    for(S a=1;a+1<b.tensor_extents.size();++a)Need(b.tensor_extents[a]==2,"native checkpoint physical axis invalid");
    std::set<S> axes,owners;for(const auto* aa:{&b.row_axes,&b.column_axes})for(auto a:*aa)Need(a<b.tensor_extents.size()&&axes.insert(a).second,"native checkpoint axis invalid");
    Need(axes.size()==b.tensor_extents.size(),"native checkpoint axis coverage invalid");
    for(auto r:b.world_rank_by_grid_slot)Need(r<m.header.provenance.writer_world_size&&owners.insert(r).second,"native checkpoint owner invalid");
    Need(l.extents[0]&&l.extents[2]&&(!k?l.extents[0]==1:l.extents[0]==m.header.logical_blocks[k-1].extents[2])&&(k+1<m.blocks.size()||l.extents[2]==1),"native checkpoint bond dimensions invalid");
    if(k<m.bond_values.size()){const auto& v=m.bond_values[k];Need(v.size()==l.extents[2],"native checkpoint bond count invalid");for(auto x:v)Need(x==1.0,"right canonical connector must be identity");m.header.schmidt_bonds.push_back({l.block_id,m.header.logical_blocks[k+1].block_id,v.size(),v.size(),0,0});}
  }
  Need(m.rank_files.is_array()&&m.rank_files.size()==m.header.provenance.writer_world_size,"native checkpoint rank records invalid");
  Need(std::get<AppliedNormalizationRecord>(m.header.normalization).anchor_block_id==m.blocks.front().block_id,"native normalization anchor invalid");
  for(S r=0;r<m.rank_files.size();++r){
    const auto& f=m.rank_files[r];Need(f.at("rank").get<S>()==r&&f.at("file")==RankName(r,".bin")&&f.at("block_counts").size()==m.blocks.size(),"native checkpoint rank binding invalid");
    S values=0;for(S b=0;b<m.blocks.size();++b){S n=ExpectedCount(m.blocks[b],r);Need(f["block_counts"][b].get<S>()==n,"native checkpoint local count invalid");values=Add(values,n);}
    const auto bytes=Mul(values,16);Need(f.at("bytes").get<U>()==bytes&&f.at("chunks").size()==bytes/m.chunk_bytes+(bytes%m.chunk_bytes!=0),"native checkpoint chunk coverage invalid");
    for(const auto& hash:f.at("chunks"))(void)ParseSha256Hex(hash.get<std::string>());
  }
  for(const auto& r:m.header.truncation_journal)Need(r.full_rank&&r.retained_rank&&r.retained_rank<=r.full_rank&&std::isfinite(r.relative_discarded_weight)&&r.relative_discarded_weight>=0&&r.relative_discarded_weight<1&&r.evidence_fingerprint&&r.layer_ordinal<m.header.identity.completed_layer_count,"native truncation evidence invalid");
  return m;
}
NativeCheckpointV1Manifest InspectNativeCheckpointV1(const fs::path& dir,S limit){
  Need(fs::is_directory(fs::symlink_status(dir)),"native checkpoint directory invalid");
  const auto marker=J::parse(ReadSmall(dir/"COMPLETE.json",4096));
  Need(marker.at("schema")=="sam.native_checkpoint.complete.v1","native checkpoint completion invalid");
  const auto bytes=ReadSmall(dir/"manifest.json",limit);Need(marker.at("manifest_sha256")==Digest(bytes),"native checkpoint manifest digest mismatch");
  auto m=ParseNativeCheckpointV1Manifest(J::parse(bytes));
  ValidatePayloadLengths(dir,m.rank_files);
  return m;
}
struct NativeCheckpointV1Write::Impl{
  std::shared_ptr<const DistributedNativeMpsStorage> native;NativeCheckpointV1Manifest manifest;
  NativeCheckpointV1Options options;fs::path target,stage;S rank=0;
  std::optional<local::MemoryReservation> workspace;
  std::thread worker;std::exception_ptr error;bool finished=false;
  ~Impl(){if(worker.joinable())worker.join();}
  void Write(){
    try{
      std::vector<S> counts;
      for(S b=0;b<native->blocks().size();++b){const S n=native->local_value_count(b);
        Need(n==ExpectedCount(native->blocks()[b],rank),"native storage local count mismatch");counts.push_back(n);}
      checkpoint_payload::WriteRankPayload<DistributedNativeCanonicalValue>(stage,rank,counts,
          options.chunk_bytes,options.maximum_metadata_bytes,options.strict_readback,
          [&](S b,S at,S count,DistributedNativeCanonicalValue* entries){native->ReadLocalCanonicalValues(b,at,count,entries);});
    }catch(...){error=std::current_exception();}
  }
};
NativeCheckpointV1Write::NativeCheckpointV1Write(std::unique_ptr<Impl> p)noexcept:impl_(std::move(p)){}
NativeCheckpointV1Write::NativeCheckpointV1Write(NativeCheckpointV1Write&&)noexcept=default;
NativeCheckpointV1Write::~NativeCheckpointV1Write()=default;
const CanonicalDistributedCheckpointV2Header& NativeCheckpointV1Write::header()const noexcept{return impl_->manifest.header;}
NativeCheckpointV1Write NativeCheckpointV1Write::Begin(const CommittedGenerationSnapshot& snapshot,const DistributedCheckpointV2PublicationInput& in,const fs::path& target,const NativeCheckpointV1Options& opts,CollectiveTransport& t,const std::shared_ptr<local::MemoryLedger>& ledger){
  std::unique_ptr<Impl> p;const U generation=snapshot.generation();FixedMetadataWords identity;
  Phase(t,generation,0,[&]{
    const auto& s=snapshot.state();const auto* n=s.native_storage().get();Need(n&&n->right_canonical_evidence()&&n->right_canonical_evidence()->generation()==generation&&n->right_canonical_evidence()->storage_fingerprint()==n->fingerprint(),"native checkpoint requires current trusted right gauge");
    Need(ledger&&opts.chunk_bytes&&opts.chunk_bytes%16==0&&opts.chunk_bytes<=S(std::numeric_limits<std::streamsize>::max())&&opts.maximum_metadata_bytes&&target.is_absolute(),"native checkpoint options invalid");
    Need(s.logical_rank()==t.logical_rank()&&s.world_size()==t.logical_size()&&in.provenance.writer_world_size==t.logical_size(),"native checkpoint rank binding invalid");
    const auto* normalized=std::get_if<AppliedNormalizationRecord>(&in.normalization);
    const auto* evidence=std::get_if<DerivedNormalizedEvidence>(&in.norm_evidence);
    Need(normalized&&evidence&&normalized->normalized_generation==generation&&evidence->normalized_generation==generation&&normalized->normalization_fingerprint==n->right_canonical_evidence()->normalization_fingerprint()&&evidence->normalization_fingerprint==normalized->normalization_fingerprint&&normalized->source_generation==evidence->source_generation&&normalized->scale==evidence->scale&&normalized->measured_pre_normalization_norm2==evidence->measured_pre_normalization_norm2&&normalized->anchor_block_id==evidence->anchor_block_id,"native checkpoint normalization detached from proof");
    Need(in.identity.source_circuit_fingerprint==s.source_circuit_fingerprint(),"native checkpoint circuit identity differs");
    const S metadata=MetadataBound(s,in,opts.chunk_bytes);
    // This is a conservative admission refusal, separate from malformed input.
    if(metadata>opts.maximum_metadata_bytes)throw local::ResourceLimit("native checkpoint metadata upper bound exceeds admitted budget");
    p=std::make_unique<Impl>();p->native=s.native_storage();p->options=opts;p->target=target;p->stage=target.string()+".staging";p->rank=t.logical_rank();
    p->workspace.emplace(ledger->ReserveWorkspace(Add(Mul(opts.chunk_bytes,3),Mul(metadata,32))));
    auto& m=p->manifest;m.chunk_bytes=opts.chunk_bytes;m.storage_fingerprint=n->fingerprint();m.blocks=n->blocks();
    auto& h=m.header;h.version=2;h.identity=in.identity;h.generation=generation;h.partition_generation=s.partition_generation();h.provenance=in.provenance;h.truncation_journal=in.truncation_journal;h.norm_evidence=in.norm_evidence;h.normalization=in.normalization;h.warning_anchor=in.warning_anchor;
    for(S b=0;b<m.blocks.size();++b)h.logical_blocks.push_back({m.blocks[b].block_id,s.partition_identity()->ordered_blocks()[b].physical_site_ids,m.blocks[b].canonical_shape});
    for(const auto& b:s.bonds()){m.bond_values.push_back(b.singular_values());h.schmidt_bonds.push_back({b.left_block_id(),b.right_block_id(),b.singular_values().size(),b.singular_values().size(),0,0});}
    // Validate semantic fields and bind every rank to one immutable attempt.
    (void)Header(HeaderJson(h));
    const std::string binding=J::array({target.string(),opts.chunk_bytes,opts.maximum_metadata_bytes,opts.strict_readback,t.logical_size(),snapshot.canonical_identity_fingerprint(),NativeCheckpointV1ManifestJson(m)}).dump();
    const auto digest=ComputeSha256(reinterpret_cast<const std::uint8_t*>(binding.data()),binding.size());
    identity.resize(4);std::memcpy(identity.data(),digest.data(),digest.size());
  });
  const auto identities=t.ExchangeFixedWords(BuildCollectiveOperationKey({t.process_group_fingerprint(),event,event,10,generation}),identity,4);
  Phase(t,generation,11,[&]{Need(identities.size()==Mul(t.logical_size(),4),"native checkpoint identity exchange size differs");for(S r=0;r<t.logical_size();++r)for(S k=0;k<4;++k)Need(identities[r*4+k]==identity[k],"native checkpoint attempt differs between ranks");});
  Phase(t,generation,1,[&]{if(t.logical_rank()==0){Need(!fs::exists(target)&&!fs::exists(p->stage),"native checkpoint target already exists");Need(fs::create_directory(p->stage),"native checkpoint staging creation failed");SyncDir(target.parent_path());}});
  Phase(t,generation,2,[&]{p->worker=std::thread([ptr=p.get()]{ptr->Write();});});
  return NativeCheckpointV1Write(std::move(p));
}
NativeCheckpointV1Receipt NativeCheckpointV1Write::Finish(CollectiveTransport& t){
  Need(impl_&&!impl_->finished,"native checkpoint attempt already finished");auto& p=*impl_;const U g=p.manifest.header.generation;
  p.finished=true;
  if(p.worker.joinable())p.worker.join();
  Phase(t,g,3,[&]{if(p.error)std::rethrow_exception(p.error);});
  NativeCheckpointV1Receipt result;
  Phase(t,g,4,[&]{if(t.logical_rank()!=0)return;
    p.manifest.rank_files=J::array();S metadata_used=0;
    for(S r=0;r<t.logical_size();++r){auto text=ReadSmall(p.stage/RankName(r,".json"),p.options.maximum_metadata_bytes-metadata_used);metadata_used=Add(metadata_used,text.size());p.manifest.rank_files.push_back(J::parse(text));}
    const auto j=NativeCheckpointV1ManifestJson(p.manifest);(void)ParseNativeCheckpointV1Manifest(j);
    const auto text=j.dump();Need(text.size()<=p.options.maximum_metadata_bytes,"native checkpoint manifest exceeds budget");ValidatePayloadLengths(p.stage,p.manifest.rank_files);WriteNew(p.stage/"manifest.json",text);
    WriteNew(p.stage/"COMPLETE.json",J({{"schema","sam.native_checkpoint.complete.v1"},{"manifest_sha256",Digest(text)}}).dump());SyncDir(p.stage);
    PublishDirectory(p.stage,p.target,t.logical_size());
  });
  Phase(t,g,5,[&]{auto m=InspectNativeCheckpointV1(p.target,p.options.maximum_metadata_bytes);const auto text=ReadSmall(p.target/"manifest.json",p.options.maximum_metadata_bytes);result.directory_=p.target;result.sha_=ParseSha256Hex(Digest(text));result.generation_=g;for(const auto& f:m.rank_files)result.bytes_=Add(result.bytes_,f.at("bytes").get<S>());});
  return result;
}
} // namespace sam::distributed
