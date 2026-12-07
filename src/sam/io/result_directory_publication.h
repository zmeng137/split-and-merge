#ifndef SAM_PLATFORM_RESULT_DIRECTORY_PUBLICATION_H_
#define SAM_PLATFORM_RESULT_DIRECTORY_PUBLICATION_H_

#include <filesystem>
#include <functional>
#if defined(__linux__)
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace sam::platform::result_publication {
namespace fs = std::filesystem;
struct Descriptor {
  int value = -1;
  struct stat identity {};
  Descriptor() = default;
  explicit Descriptor(int fd) : value(fd) {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "result publication open");
  }
  ~Descriptor() { if (value >= 0) ::close(value); }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
};
inline void Require(bool ok, const char* what) {
  if (!ok) throw std::system_error(errno ? errno : EIO, std::generic_category(), what);
}
inline bool SameObject(const struct stat& a, const struct stat& b) {
  return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_mode == b.st_mode;
}
inline void CheckDirectory(const fs::path& path, int fd) {
  struct stat opened {}, named {};
  Require(::fstat(fd, &opened) == 0 && ::lstat(path.c_str(), &named) == 0 &&
          S_ISDIR(named.st_mode) && SameObject(opened, named), "result publication directory changed");
}
inline void Sync(int fd) { Require(::fsync(fd) == 0, "result publication fsync"); }
struct Entry { std::string name; struct stat identity {}; };
inline bool IsOwned(int fd, const Entry& entry) {
  struct stat now {};
  return ::fstatat(fd, entry.name.c_str(), &now, AT_SYMLINK_NOFOLLOW) == 0 &&
         SameObject(now, entry.identity);
}

// Flat verified bundles only. Keep the destination reserved throughout fallback:
// link() never replaces another name, and a bundle is eligible only after its
// existing contract's completion file is present. No payload copying is needed.
inline std::shared_ptr<Descriptor> PublishByLinks(const fs::path& source, const fs::path& destination,
                           const std::string& completion,
                           const std::function<void()>& release_source_handles = {}) {
  if (fs::absolute(source).lexically_normal().parent_path() !=
      fs::absolute(destination).lexically_normal().parent_path() || completion.empty() ||
      fs::path(completion).filename() != completion)
    throw std::invalid_argument("result publication requires same-parent flat directories");
  Descriptor input(::open(source.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  CheckDirectory(source, input.value);
  std::vector<Entry> entries;
  Entry last; bool found = false;
  for (const auto& file : fs::directory_iterator(source)) {
    Entry entry{file.path().filename().string(), {}};
    Require(::fstatat(input.value, entry.name.c_str(), &entry.identity, AT_SYMLINK_NOFOLLOW) == 0 &&
            S_ISREG(entry.identity.st_mode), "result publication requires regular payload files");
    if (entry.name == completion) { last = entry; found = true; }
    else entries.push_back(entry);
  }
  if (!found) throw std::invalid_argument("result publication completion file missing");
  entries.push_back(last);
  Descriptor parent(::open(destination.parent_path().empty() ? "." : destination.parent_path().c_str(),
                           O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  auto output = std::make_shared<Descriptor>();
  Require(::mkdir(destination.c_str(), S_IRWXU) == 0, "result destination reservation");
  Require(::lstat(destination.c_str(), &output->identity) == 0 && S_ISDIR(output->identity.st_mode),
          "result destination reservation identity");
  try {
    output->value = ::open(destination.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    Require(output->value >= 0, "result destination open");
    struct stat opened {};
    Require(::fstat(output->value, &opened) == 0 && SameObject(opened, output->identity),
            "result destination reservation changed");
    CheckDirectory(destination, output->value);
    for (const auto& entry : entries) {
      CheckDirectory(source, input.value); CheckDirectory(destination, output->value);
      Require(IsOwned(input.value, entry), "result publication source changed");
      Descriptor payload(::openat(input.value, entry.name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC));
      Sync(payload.value);
      if (entry.name == completion) Sync(output->value);
      Require(::linkat(input.value, entry.name.c_str(), output->value, entry.name.c_str(), 0) == 0,
              "result publication no-replace link");
      Require(IsOwned(output->value, entry), "result publication linked identity changed");
    }
    Sync(output->value); Sync(parent.value);
    CheckDirectory(destination, output->value);
    // DTFS/NFS can retain hidden staging names for unlinked open files. The
    // destination now owns durable links; release the caller's old file pins
    // before unlinking staging names, then let it revalidate the published bytes.
    if (release_source_handles) release_source_handles();
    // Finish link-count changes before the caller refreshes its verified receipts.
    for (const auto& entry : entries) {
      Require(IsOwned(input.value, entry), "result publication staging identity changed");
      Require(::unlinkat(input.value, entry.name.c_str(), 0) == 0, "result publication staging unlink");
    }
    CheckDirectory(source, input.value);
    Require(::rmdir(source.c_str()) == 0, "result publication staging rmdir");
    Sync(parent.value);
    CheckDirectory(destination, output->value);
  } catch (...) {
    // Revoke completion durably before removing payloads. On uncertain I/O,
    // preserve the complete evidence instead of leaving a marker over missing data.
    if (output->value >= 0) {
      struct stat marker {};
      const int found_marker = ::fstatat(output->value, completion.c_str(), &marker, AT_SYMLINK_NOFOLLOW);
      if ((found_marker == 0 && (!SameObject(marker, last.identity) ||
                               ::unlinkat(output->value, completion.c_str(), 0) != 0)) ||
          (found_marker != 0 && errno != ENOENT) || ::fsync(output->value) != 0)
        throw std::runtime_error("cannot revoke result completion; publication_state=indeterminate");
      for (const auto& entry : entries)
        if (entry.name != completion && IsOwned(output->value, entry))
          static_cast<void>(::unlinkat(output->value, entry.name.c_str(), 0));
      static_cast<void>(::fsync(output->value));
    }
    struct stat named {};
    if (::lstat(destination.c_str(), &named) == 0 && SameObject(named, output->identity))
      static_cast<void>(::rmdir(destination.c_str()));
    static_cast<void>(::fsync(parent.value));
    throw;
  }
  return output;
}

// One tiny capability check on the actual job output mount, before evolution.
// It exercises the same fallback as Stage 6 and measurement, not numerical code.
inline void Qualify(const fs::path& parent) {
  std::string pattern = (parent / ".sam-publication-probe-XXXXXX").string();
  std::vector<char> name(pattern.begin(), pattern.end()); name.push_back('\0');
  Require(::mkdtemp(name.data()) != nullptr, "result publication probe directory");
  const fs::path root(name.data()), source = root / "source", target = root / "target";
  try {
    Require(::mkdir(source.c_str(), S_IRWXU) == 0, "result publication probe staging");
    {
      Descriptor file(::open((source / "COMPLETE").c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
      Require(::write(file.value, "1", 1) == 1, "result publication probe write"); Sync(file.value);
    }
    bool fallback = true;
#if defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD, target.c_str(), 1U) == 0)
      fallback = false;
    else if (errno != EINVAL && errno != ENOSYS && errno != EOPNOTSUPP)
      throw std::system_error(errno, std::generic_category(), "result publication probe rename");
#endif
    if (fallback) PublishByLinks(source, target, "COMPLETE");
    Descriptor directory(::open(target.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    Descriptor root_fd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    Sync(directory.value); Sync(root_fd.value);
    Require(fs::file_size(target / "COMPLETE") == 1, "result publication probe payload");
    fs::remove(target / "COMPLETE"); fs::remove(target); fs::remove(root);
  } catch (...) {
    // The probe has an exclusively-created random parent; only known probe names.
    std::error_code ignored;
    for (const auto& dir : {source, target}) { fs::remove(dir / "COMPLETE", ignored); fs::remove(dir, ignored); }
    fs::remove(root, ignored);
    throw;
  }
}
}  // namespace sam::platform::result_publication
#else
namespace sam::platform::result_publication {
inline void Qualify(const std::filesystem::path&) {}
}
#endif
#endif
