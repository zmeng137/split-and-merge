#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_IO_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_IO_H_
#include "native_operator_directory.h"
#include "platform/scalapack_native_tensor.h"
#include "native_mpo.h"

namespace sam::mpo_measurement::artifact {
struct ReaderLimits {MetadataLimits metadata;Size workspace_bytes;};
std::shared_ptr<const PhysicalOperatorSource> OpenPhysicalOperator(const platform::ScalapackNativeGemm&,
    const std::filesystem::path& authorized_base,const std::string& binding,const Sha256Digest& binding_sha,
    const LogicalRequest& expected,ReaderLimits,std::optional<local::MemoryReservation> command_lease=std::nullopt);
struct WriterLimits {
  MetadataLimits metadata;
  Size workspace_bytes,chunk_elements,frame_elements;
};
struct WriterReceipt {
  Sha256Digest root{};
  WriteStatistics shards;
  PublicationStatistics publication;
  platform::NativeTensorStatistics layout_route;
  Size head_sent_bytes=0,head_received_bytes=0,head_gather_calls=0;
  double head_gather_seconds=0;
};
// The session outlives this collective writer. Members enter operations in
// order. Append methods borrow their input only for the duration of the call.
class OperatorWriter {
 public:
  static std::unique_ptr<OperatorWriter> Begin(const platform::ScalapackNativeGemm&,
      const std::filesystem::path& base,const std::string& relative_attempt,
      const PayloadIdentity&,const std::vector<Size>& physical_order,WriterLimits);
  void AppendPhysicalSpin(Size position,Size logical_site,Size left,Size right,
                          const platform::NativeGemmMatrixView&);
  void AppendNormalizedSpin(Size position,Size logical_site,Size left,Size right,
                            const platform::NativeDistributedTensor&,double physical_factor_scale);
  WriterReceipt Finish();
 private:
  OperatorWriter(const platform::ScalapackNativeGemm&,PayloadIdentity,WriterLimits,local::MemoryReservation);
  void Enter(Size position,Size site,Size left,Size right,Size tile,Size convention);
  void Append(Size position,Size site,Size left,Size right,const platform::NativeGemmMatrixView&,double scale);
  Sha256Digest WriteSpin(Size left,Size right,const platform::NativeGemmMatrixView&,double scale);
  void RecordHeads(Size position,Size site,Size left,Size right,Size tile,const Sha256Digest&);
  const platform::ScalapackNativeGemm& session_;
  PayloadIdentity identity_;
  WriterLimits limits_;
  local::MemoryReservation metadata_;
  WriterReceipt receipt_;
  std::optional<PinnedDirectory> parent_,directory_;
  std::optional<ShardFile> values_,index_,heads_;
  std::vector<Size> physical_order_;
  std::vector<StoredSpin> spins_;
  Size count_=0,previous_=1,payload_length_=0,index_length_=0;
  Size total_payload_=0,total_index_=0;
  bool active_=true;
};
}
#endif
