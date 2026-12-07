#include "platforms/lingsheng/thread_policy.h"

#include "core/local_errors.h"

#include <dlfcn.h>
#include <omp.h>

#include <cstring>
#include <limits>

namespace sam::lingsheng {
namespace {
template <typename Function>
Function Symbol(const char* name) {
  void* symbol = dlsym(RTLD_DEFAULT, name);
  if (symbol == nullptr) {
    throw sam::local::LocalInputError("linked BLAS does not expose the requested thread API");
  }
  static_assert(sizeof(Function) == sizeof(symbol), "unsupported POSIX function pointer ABI");
  Function function;
  std::memcpy(&function, &symbol, sizeof(function));
  return function;
}

class ThreadPolicy final : public ScopedThreadPolicy {
 public:
  ThreadPolicy(BlasThreadApi api, int threads)
      : set_(Symbol<void (*)(int)>(api == BlasThreadApi::kKml
                                      ? "BlasSetNumThreads" : "openblas_set_num_threads")),
        get_(Symbol<int (*)()>(api == BlasThreadApi::kKml
                                  ? "BlasGetNumThreads" : "openblas_get_num_threads")),
        original_blas_(get_()), original_omp_(omp_get_max_threads()),
        original_dynamic_(omp_get_dynamic()), threads_(threads) {
    if (original_blas_ <= 0 || original_omp_ <= 0) {
      throw sam::local::LocalInputError("BLAS/OpenMP thread state is invalid");
    }
    omp_set_dynamic(0);
    omp_set_num_threads(threads_);
    set_(threads_);
    if (get_() != threads_ || omp_get_max_threads() != threads_) {
      Restore();
      throw sam::local::ResourceLimit("BLAS/OpenMP did not apply the requested threads");
    }
  }
  ~ThreadPolicy() override { Restore(); }
  std::uint64_t applied_threads() const noexcept override {
    return get_() == threads_ && omp_get_max_threads() == threads_ &&
                   omp_get_dynamic() == 0
               ? static_cast<std::uint64_t>(threads_) : 0;
  }
 private:
  void Restore() noexcept {
    set_(original_blas_);
    omp_set_num_threads(original_omp_);
    omp_set_dynamic(original_dynamic_);
  }
  void (*set_)(int);
  int (*get_)();
  int original_blas_, original_omp_, original_dynamic_, threads_;
};
}  // namespace

std::unique_ptr<ScopedThreadPolicy> ApplyThreadPolicy(
    BlasThreadApi api, std::uint64_t threads) {
  if (threads == 0 || threads > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw sam::local::LocalInputError("thread count exceeds library integer range");
  }
  return std::make_unique<ThreadPolicy>(api, static_cast<int>(threads));
}
}  // namespace sam::lingsheng
