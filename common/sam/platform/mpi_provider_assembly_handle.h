#ifndef SAM_PLATFORM_MPI_PROVIDER_ASSEMBLY_HANDLE_H_
#define SAM_PLATFORM_MPI_PROVIDER_ASSEMBLY_HANDLE_H_

#include <memory>
#include <type_traits>
#include <utility>

namespace sam::platform {

/// Keeps a collective provider runtime alive while its backend wrapper is
/// moved through a fallible owning-factory assembly.
///
/// The backend may be taken exactly once. The lifetime token intentionally
/// remains in this handle until the caller completes its rank-wide assembly
/// agreement, so unwinding a moved wrapper cannot free an MPI communicator
/// before peer ranks reach the same agreement.
template <typename Backend>
class MpiProviderAssemblyHandle {
 public:
  MpiProviderAssemblyHandle(Backend backend,
                            std::shared_ptr<void> lifetime) noexcept
      : backend_(std::move(backend)), lifetime_(std::move(lifetime)) {
    static_assert(std::is_nothrow_move_constructible_v<Backend>);
  }
  MpiProviderAssemblyHandle(MpiProviderAssemblyHandle &&) noexcept = default;
  MpiProviderAssemblyHandle &operator=(MpiProviderAssemblyHandle &&) noexcept =
      default;
  MpiProviderAssemblyHandle(const MpiProviderAssemblyHandle &) = delete;
  MpiProviderAssemblyHandle &operator=(const MpiProviderAssemblyHandle &) =
      delete;

  Backend TakeBackend() noexcept { return std::move(backend_); }

 private:
  Backend backend_;
  std::shared_ptr<void> lifetime_;
};

}  // namespace sam::platform

#endif  // SAM_PLATFORM_MPI_PROVIDER_ASSEMBLY_HANDLE_H_
