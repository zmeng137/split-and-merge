#ifndef SAM_DISTRIBUTED_CHECKPOINT_RECOVERY_SHA256_H_
#define SAM_DISTRIBUTED_CHECKPOINT_RECOVERY_SHA256_H_

#include "contracts/sha256_stream.h"
#include <stdexcept>
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
#include <dlfcn.h>
// Opaque public OpenSSL types: only the documented EVP ABI is used. This lets
// runtime-only cluster installations use libcrypto without development headers.
struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;
#endif

namespace sam::distributed::detail {

#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
class CheckpointCryptoApi final {
 public:
  using Context = ::evp_md_ctx_st;
  Context *(*create)() = nullptr;
  void (*destroy)(Context *) = nullptr;
  const ::evp_md_st *(*sha256)() = nullptr;
  int (*init)(Context *, const ::evp_md_st *, ::engine_st *) = nullptr;
  int (*update)(Context *, const void *, std::size_t) = nullptr;
  int (*final)(Context *, unsigned char *, unsigned int *) = nullptr;
  const char *name = "portable";

  CheckpointCryptoApi() noexcept {
    for (const char *library : {"libcrypto.so.3", "libcrypto.so.1.1", "libcrypto.so"}) {
      void *candidate = dlopen(library, RTLD_NOW | RTLD_LOCAL);
      if (!candidate) continue;
      create = Symbol<decltype(create)>(candidate, "EVP_MD_CTX_new");
      destroy = Symbol<decltype(destroy)>(candidate, "EVP_MD_CTX_free");
      sha256 = Symbol<decltype(sha256)>(candidate, "EVP_sha256");
      init = Symbol<decltype(init)>(candidate, "EVP_DigestInit_ex");
      update = Symbol<decltype(update)>(candidate, "EVP_DigestUpdate");
      final = Symbol<decltype(final)>(candidate, "EVP_DigestFinal_ex");
      if (create && destroy && sha256 && init && update && final) {
        handle_ = candidate;
        name = library;
        return;
      }
      dlclose(candidate);
    }
    create = nullptr;
  }
  ~CheckpointCryptoApi() { if (handle_) dlclose(handle_); }
  CheckpointCryptoApi(const CheckpointCryptoApi &) = delete;
  CheckpointCryptoApi &operator=(const CheckpointCryptoApi &) = delete;
 private:
  template<class T> static T Symbol(void *handle, const char *name) noexcept {
    return reinterpret_cast<T>(dlsym(handle, name));
  }
  void *handle_ = nullptr;
};
inline const CheckpointCryptoApi &RecoveryCryptoApi() {
  static const CheckpointCryptoApi api;
  return api;
}
#endif

// Recovery only. The format and portable publication codec are unchanged.
// A context is reused for every chunk, so millions of chunks do not allocate
// millions of digest contexts. Backend failures abort recovery, never skip SHA.
class CheckpointRecoverySha256 final {
 public:
  CheckpointRecoverySha256() {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (api_.create) {
      context_ = api_.create();
      if (!context_) throw std::bad_alloc();
      if (api_.init(context_, api_.sha256(), nullptr) != 1) {
        api_.destroy(context_);
        context_ = nullptr;
        throw std::runtime_error("checkpoint SHA initialization failed");
      }
    }
#endif
  }
  ~CheckpointRecoverySha256() {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (context_) api_.destroy(context_);
#endif
  }
  CheckpointRecoverySha256(const CheckpointRecoverySha256 &) = delete;
  CheckpointRecoverySha256 &operator=(const CheckpointRecoverySha256 &) = delete;
  const char *backend() const noexcept {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (context_) return api_.name;
#endif
    return "portable";
  }
  void Reset() {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (context_) {
      if (api_.init(context_, nullptr, nullptr) != 1)
        throw std::runtime_error("checkpoint SHA reset failed");
      return;
    }
#endif
    portable_ = {};
  }
  void Update(const std::uint8_t *data, std::size_t size) {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (context_) {
      if (api_.update(context_, data, size) != 1)
        throw std::runtime_error("checkpoint SHA update failed");
      return;
    }
#endif
    portable_.Update(data, size);
  }
  sam::Sha256Digest Final() {
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
    if (context_) {
      sam::Sha256Digest result{};
      unsigned int size = 0;
      if (api_.final(context_, result.data(), &size) != 1 || size != result.size())
        throw std::runtime_error("checkpoint SHA finalization failed");
      return result;
    }
#endif
    return portable_.Final();
  }
 private:
  sam::detail::Sha256State portable_;
#if defined(SAM_CHECKPOINT_OPENSSL) && defined(__linux__)
  const CheckpointCryptoApi &api_ = RecoveryCryptoApi();
  CheckpointCryptoApi::Context *context_ = nullptr;
#endif
};

}  // namespace sam::distributed::detail
#endif
