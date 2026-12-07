#ifndef SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_DIRECTORY_H_
#define SAM_MPO_MEASUREMENT_NATIVE_OPERATOR_DIRECTORY_H_
#include "native_operator_manifest.h"
#include <stdexcept>

namespace sam::mpo_measurement::artifact {
// All untrusted components are walked below a separately authorized base.
class PinnedDirectory {
 public:
  static PinnedDirectory Parent(const std::filesystem::path& authorized_base,std::string_view relative_member);
  static PinnedDirectory Anchor(const std::filesystem::path& authorized_base);
  PinnedDirectory ParentOf(std::string_view relative_member)const;
  PinnedDirectory Child(const std::string& component)const;
  void Create(const std::string& component)const;
  PinnedDirectory(PinnedDirectory&&)noexcept;
  PinnedDirectory& operator=(PinnedDirectory&&)noexcept;
  ~PinnedDirectory();
  int fd()const{return fd_;}
 private:
  explicit PinnedDirectory(int);
  static PinnedDirectory WalkParent(PinnedDirectory,std::string_view);
  int fd_;
};
std::string Leaf(std::string_view path);
AdmittedJson ReadManifestMember(const PinnedDirectory&,const std::string& name,
    const std::shared_ptr<local::MemoryLedger>&,MetadataLimits,Size live_bytes);
void ReadReady(const PinnedDirectory&,const Sha256Digest& expected);
struct PublicationStatistics {
  Size bytes_written=0,bytes_hashed=0;
  double write_seconds=0,hash_seconds=0,fsync_seconds=0,close_seconds=0;
};
class VisibleMarkerError : public std::runtime_error {using std::runtime_error::runtime_error;};
// Producer-internal final operation after the all-writers-closed vote.
Sha256Digest PublishRoot(const PinnedDirectory& parent,const PinnedDirectory& attempt,
                         std::string_view root_bytes,PublicationStatistics&);
}
#endif
