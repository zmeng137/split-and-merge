#ifndef SAM_BENCHMARK_ZN_RESUME_PAYLOAD_H_
#define SAM_BENCHMARK_ZN_RESUME_PAYLOAD_H_
#include "benchmark/zn_matched_resume.h"
#include "contracts/sha256.h"
namespace sam::benchmark::detail {
// Authenticated by ReadZnMatchedState before payload allocations are exposed.
struct ZnResumeBlock {
  std::size_t site=0,block=0,tile=0;
  std::array<std::size_t,2> shape{};
  std::size_t received=0;
};
struct ZnResumeShard {
  std::size_t metadata_bytes=0,payload_bytes=0;
  Sha256Digest hash{};
  std::size_t chunk_bytes=0;
};
struct ZnResumeSource {
  std::array<std::size_t,2> grid{};
  std::vector<std::size_t> order,slot;
  std::vector<ZnResumeShard> shards;
  bool checkpoint=false;
  Sha256Digest common_hash{};
  std::vector<symmetry::ZnTensorLayout> sites;
  std::vector<ZnResumeBlock> blocks;
};
void ReadZnResumePayload(const platform::ScalapackNativeGemm&,
    const ZnMatchedResumeRequest&,ZnResumeSource&,platform::NativeZnSwapState&,
    ZnResumeReadStatistics&);
}
#endif
