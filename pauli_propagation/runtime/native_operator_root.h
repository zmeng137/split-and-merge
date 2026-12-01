#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_ROOT_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_ROOT_H_
#include "native_operator_manifest.h"
#include "local/local_errors.h"
#include <charconv>
namespace sam::mpo_measurement::artifact {
// Fixed-schema tokens only. The same traversal counts bytes before allocation
// and emits into an admitted buffer. File pins cover exactly the emitted text.
template<class Emit>void EmitNumericalRoot(const PayloadIdentity& id,Shape grid,
    const std::vector<Size>& order,Size chunk,const std::vector<StoredSpin>& spins,Emit emit){
  const auto number=[&](Size n){
    char text[32];const auto end=std::to_chars(text,text+sizeof(text),n);
    emit(std::string_view(text,static_cast<Size>(end.ptr-text)));
  };
  const auto digest=[&](const Sha256Digest& h){emit("\"");emit(Sha256Hex(h));emit("\"");};
  emit("{\"schema\":\"sam.mpo.physical.v1\",\"scalar\":\"complex128\",\"endian\":\"little\",");
  emit("\"matrix\":\"G[2*r+out,2*l+in]\",\"normalization\":\"physical_unnormalized\",");
  emit("\"program_sha256\":");digest(id.program);emit(",\"prefix_sha256\":");digest(id.prefix);
  emit(",\"seed_sha256\":");digest(id.seed);emit(",\"compression_sha256\":");digest(id.compression);
  emit(",\"generation_sha256\":");digest(id.generation);
  emit(",\"grid\":[");number(grid[0]);emit(",");number(grid[1]);emit("],\"rank_order\":[");
  for(Size i=0;i<order.size();++i){if(i)emit(",");number(order[i]);}
  emit("],\"chunk_elements\":");number(chunk);emit(",\"spins\":[");
  for(Size i=0;i<spins.size();++i){
    const auto& s=spins[i];if(i)emit(",");
    emit("{\"logical_site\":");number(s.logical_site);emit(",\"left_dim\":");number(s.left_dim);
    emit(",\"right_dim\":");number(s.right_dim);emit(",\"tile\":");number(s.tile);
    emit(",\"ranks_sha256\":");digest(s.ranks_head);emit("}");
  }
  emit("]}\n");
}

namespace writer_detail {
inline void Fit(Size required,Size allowed,const char* reason){
  if(required>allowed)throw local::ResourceLimit(std::string(reason)+" requires "+std::to_string(required)+
                                                " bytes, available "+std::to_string(allowed));
}
inline Size RootBytes(const PayloadIdentity& id,Shape grid,const std::vector<Size>& rank_order,
    Size chunk,const std::vector<StoredSpin>& spins){
  Size length=0;
  EmitNumericalRoot(id,grid,rank_order,chunk,spins,
      [&](std::string_view text){length=local::CheckedAdd({length,text.size()});});
  return length;
}
inline Size RootSerializationWork(Size length,MetadataLimits limits,Size workspace_limit,Size metadata){
  Fit(length,limits.wire_bytes,"physical MPO root wire");
  const Size workspace=local::CheckedAdd({length,1024});
  Fit(local::CheckedAdd({metadata,workspace}),limits.metadata_bytes,"physical MPO published metadata");
  Fit(workspace,workspace_limit,"physical MPO root serialization workspace");
  return workspace;
}
}
}
#endif
