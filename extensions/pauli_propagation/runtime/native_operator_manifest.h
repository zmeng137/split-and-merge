#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_MANIFEST_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_MANIFEST_H_
#include "native_operator_format.h"
#include "linalg/memory_budget.h"
#include <string_view>
#include <vector>

namespace sam::mpo_measurement::artifact {
struct MetadataLimits {
  Size wire_bytes,metadata_bytes;
};
struct PayloadIdentity {
  Sha256Digest program{},prefix{},seed{},compression{},generation{};
};
// Trusted command-side fields from the authenticated preparation timeline.
// A source generation identifies the shared source/layout representation domain.
struct LogicalRequest {
  PayloadIdentity identity;
  Sha256Digest physical{};
  Size source_operation=0,source_step=0,target_step=0;
  std::string query_id;
  std::vector<Size> physical_order;
  Size Bytes()const;
};
Sha256Digest Digest(std::string_view lowercase);
Sha256Digest HashBytes(std::string_view);
Sha256Digest SeedDigest(Size sites,const std::vector<Size>& sorted_z_sites);
void ValidateRelativePath(std::string_view);
void CheckReady(std::string_view bytes,const Sha256Digest& root);

struct CheckedBinding;
struct NumericalManifest;

// Construct from the *opened descriptor's* length, before reading bytes.
// live includes the request, path/capabilities and any still-live metadata.
// The workspace lease covers raw bytes, token decoding and transient arrays.
// Each admission allows one decode attempt and requires exclusive access.
class AdmittedJson {
 public:
  AdmittedJson(std::shared_ptr<local::MemoryLedger>,MetadataLimits,Size live,Size wire_length);
  char* data(){return raw_.data();}
  std::string_view bytes()const{return raw_;}
 private:
  friend CheckedBinding ParseBinding(AdmittedJson&&,const Sha256Digest&,const LogicalRequest&);
  friend NumericalManifest ParseRoot(AdmittedJson&&,const Sha256Digest&,const LogicalRequest&);
  void BeginDecode();
  local::MemoryReservation Retain(Size bytes)const;
  std::shared_ptr<local::MemoryLedger> ledger_;
  MetadataLimits limits_;
  Size live_;
  local::MemoryReservation workspace_;
  std::string raw_;
  bool consumed_=false;
};
struct CheckedBinding {
  local::MemoryReservation lease;
  std::string payload_dir;
  Sha256Digest root;
  Size Bytes()const{return lease.bytes();}
};
struct StoredSpin {
  Size logical_site=0,left_dim=0,right_dim=0,tile=0;
  Sha256Digest ranks_head{},content{};
};
struct ShardExtent {
  Size payload_offset=0,index_offset=0,payload_length=0,index_length=0;
};
struct NumericalManifest {
  local::MemoryReservation lease;
  Shape grid;
  Size chunk_elements;
  std::vector<Size> order,inverse;
  std::vector<StoredSpin> spins;
  Size Bytes()const{return lease.bytes();}
  ShardExtent Shard(Size spin,Size producer_rank)const;
};
// Metadata-only objects. No entry point here can establish verified coefficients.
CheckedBinding ParseBinding(AdmittedJson&&,const Sha256Digest& pin,const LogicalRequest&);
NumericalManifest ParseRoot(AdmittedJson&&,const Sha256Digest& pin,const LogicalRequest&);
} // namespace sam::mpo_measurement::artifact
#endif
