#ifndef SAM_LINGSHENG_ADDITIONAL_GEMM_QUALIFICATION_H_
#define SAM_LINGSHENG_ADDITIONAL_GEMM_QUALIFICATION_H_
#include "distributed/distributed_gemm_backend.h"
#include "distributed/collective_transport.h"
#include "distributed/process_group_placement.h"
#include <optional>

namespace sam::lingsheng {
/// Private current-execution metadata binding; no numerical tests are performed.
/// This is not numerical qualification or evidence for another run.
class AdditionalGemmRuntimeBinding final {
 public:
  bool Matches(const distributed::DistributedGemmBackend&,
      const distributed::ProcessGroupPlacement&, const distributed::CollectiveTransport&,
      std::array<std::size_t,2> grid, std::array<std::size_t,2> tile,
      std::size_t applied_threads, std::uint64_t scope) const noexcept;
  std::uint64_t fingerprint() const noexcept { return binding_; }
 private:
  AdditionalGemmRuntimeBinding(std::uint64_t binding,
      const distributed::DistributedGemmBackend* backend, const distributed::CollectiveTransport* transport)
      : binding_(binding), backend_(backend), transport_(transport) {}
  friend std::optional<AdditionalGemmRuntimeBinding> BindAdditionalGemmRuntimeGrid(
      const distributed::DistributedGemmBackend&, const distributed::ProcessGroupPlacement&,
      distributed::CollectiveTransport&, std::array<std::size_t,2>,
      std::array<std::size_t,2>, std::size_t, std::uint64_t,
      const std::shared_ptr<local::MemoryLedger>&, std::size_t);
  std::uint64_t binding_;
  const distributed::DistributedGemmBackend* backend_;
  const distributed::CollectiveTransport* transport_;
};

/// Requires a current platform-verified backend and matching placement/transport.
/// Checks capabilities, grid/tile/thread identity, ledger headroom and rank agreement.
/// Returns nullopt only for collective metadata-resource inapplicability.
/// Actual GEMM planning, numerical/API failures remain in the calculation path.
std::optional<AdditionalGemmRuntimeBinding> BindAdditionalGemmRuntimeGrid(
    const distributed::DistributedGemmBackend&,
    const distributed::ProcessGroupPlacement&, distributed::CollectiveTransport&,
    std::array<std::size_t,2> grid, std::array<std::size_t,2> tile,
    std::size_t applied_threads, std::uint64_t scope,
    const std::shared_ptr<local::MemoryLedger>& ledger, std::size_t memory_ceiling);
} // namespace sam::lingsheng
#endif