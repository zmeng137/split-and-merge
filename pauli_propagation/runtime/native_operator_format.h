#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_FORMAT_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_FORMAT_H_

#include "contracts/sha256.h"
#include <array>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <functional>

namespace sam::mpo_measurement::artifact {
using Size=std::size_t;
using Shape=std::array<Size,2>;
constexpr Size kEntriesPerPage=128;
constexpr Size kPageBytes=(kEntriesPerPage+1)*sizeof(Sha256Digest);

Size ChunkCount(Size elements,Size chunk_elements);
Size IndexBytes(Size entries);

// Slot is the inverse of the authenticated producer rank_order permutation.
// Compact ordinal runs down local rows first. The native view may have a
// larger leading dimension; padding never gets an ordinal in this format.
class LocalGeometry {
 public:
  LocalGeometry(Shape shape,Size tile,Shape grid,Size slot);
  Size Elements()const{return elements_;}
  Size Rows()const{return rows_;}
  Shape Global(Size ordinal)const;
 private:
  Shape grid_,process_;
  Size tile_,rows_,elements_;
};

enum class Kind {Values,Chunks,Ranks};
enum class Access {Create,Read};
struct WriteStatistics {
  // Local disjoint timers. Encode includes invoking the physical-entry reader.
  Size payload_written_bytes=0,index_written_bytes=0,payload_hashed_bytes=0,index_hashed_bytes=0;
  double encode_seconds=0,payload_write_seconds=0,index_write_seconds=0;
  double payload_hash_seconds=0,index_hash_seconds=0,fsync_seconds=0,close_seconds=0;
};
// Only derived basenames beneath the supplied, caller-authorized directory.
// Every successful writer must explicitly Finish before collective publication.
// A write or writer Finish failure makes this handle terminal.
class ShardFile {
 public:
  ShardFile(const std::filesystem::path& directory,Kind,Size producer_rank,Access,WriteStatistics* = nullptr);
  // The Linux caller pins the directory and retains ownership of its descriptor.
  ShardFile(int directory_fd,Kind,Size producer_rank,Access,WriteStatistics* = nullptr);
  ~ShardFile();
  ShardFile(const ShardFile&)=delete;
  ShardFile& operator=(const ShardFile&)=delete;
  Sha256Digest AppendHashed(const std::uint8_t*,Size);
  void ReadAt(Size offset,void*,Size)const;
  void Finish(Size expected_length);
  Size Position()const{return position_;}
  WriteStatistics& WriterStatistics()const;
 private:
  void Adopt(int descriptor);
  Kind kind_;
  Access access_;
  WriteStatistics* writer_;
  int fd_=-1;
  Size position_=0;
  bool failed_=false;
};

struct ReadStatistics {
  // Local successful reads. Index includes both levels; payload excludes
  // headers/pages. Hash and read timers cover disjoint work in this codec.
  Size payload_read_bytes=0,index_read_bytes=0,payload_hashed_bytes=0,index_hashed_bytes=0;
  double payload_read_seconds=0,index_read_seconds=0,payload_hash_seconds=0,index_hash_seconds=0;
};

// A fresh chain for EACH spin and EACH shard (also one chain per spin for
// rank heads). One page = previous SHA + up to 128 consecutive raw digests.
// A failed page flush makes this writer terminal.
class PageWriter {
 public:
  PageWriter(ShardFile&,Size expected_entries);
  void Append(const Sha256Digest&);
  Sha256Digest Finish();
 private:
  void Flush();
  ShardFile& file_;
  Size expected_,seen_=0,fill_=0;
  bool finished_=false,failed_=false;
  std::array<std::uint8_t,kPageBytes> page_{};
  Sha256Digest head_{};
};
class ReverseIndex {
 public:
  ReverseIndex(const ShardFile&,Size offset,Size entries,Sha256Digest head,ReadStatistics&);
  // Ordinals are entries-1 ... 0. Each page is authenticated before use.
  Sha256Digest Next();
 private:
  const ShardFile& file_;
  Size offset_,remaining_,available_=0;
  Sha256Digest head_;
  ReadStatistics& stats_;
  std::array<std::uint8_t,kPageBytes> page_{};
};

// Caller supplies ledger-admitted scratch and actual PHYSICAL entries. Apply
// sqrt(2) per normalized spin in its export adapter, once, before this API.
using ReadPhysical=std::function<std::complex<double>(Size compact_local_ordinal)>;
Sha256Digest WriteFactor(ShardFile& payload,ShardFile& index,Size elements,Size chunk_elements,
                         std::uint8_t* scratch,Size scratch_bytes,const ReadPhysical&);
Size ReadChunk(const ShardFile& payload,Size payload_offset,Size elements,Size chunk_elements,
               Size chunk,const Sha256Digest& expected,std::uint8_t* scratch,Size scratch_bytes,
               ReadStatistics&);
std::complex<double> Decode(const std::uint8_t* bytes);

} // namespace sam::mpo_measurement::artifact
#endif
