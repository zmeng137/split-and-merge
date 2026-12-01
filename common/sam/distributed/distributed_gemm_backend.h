#ifndef SAM_DISTRIBUTED_DISTRIBUTED_GEMM_BACKEND_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_GEMM_BACKEND_H_

#include "distributed/block_cyclic_matrix_layout.h"
#include "distributed/leased_buffer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <exception>
#include <string>
#include <vector>

namespace sam::distributed {

enum class DistributedGemmReadiness { kUnavailable, kPlatformVerified };
enum class DistributedGemmIntegerAbi { kLp64, kIlp64 };
enum class DistributedGemmInputLifetime { kBorrowed, kConsumed };
enum class DistributedGemmOperation : std::uint8_t {
  kNoTranspose = 0,
  kConjugateTranspose = 1,
};

struct DistributedGemmCapabilities {
  std::string backend_id;
  std::string provider_version;
  std::string build_manifest;
  std::string validation_manifest;
  DistributedGemmReadiness readiness;
  DistributedGemmIntegerAbi integer_abi;
  std::size_t complex128_bytes;
  std::size_t complex128_alignment;
  bool supports_block_cyclic_layout;
  bool supports_exact_workspace_estimate;
  bool collective_failure_safe;
};

struct DistributedGemmResourceEstimate {
  std::size_t temporary_bytes_per_rank;
  std::size_t output_bytes_per_rank;
  std::size_t safety_reserve_bytes_per_rank;
  std::size_t total_peak_bytes_per_rank;
};

struct DistributedGemmEstimateRequest {
  std::array<std::size_t, 2> left_shape;
  std::array<std::size_t, 2> right_shape;
  std::array<std::size_t, 2> output_shape;
  std::array<std::size_t, 2> process_grid;
  std::array<std::size_t, 2> tile_shape;
  std::vector<std::size_t> rank_order;
  std::size_t maximum_left_elements_per_rank;
  std::size_t maximum_right_elements_per_rank;
  std::size_t maximum_output_elements_per_rank;
  std::size_t per_rank_budget_bytes;
  DistributedGemmOperation left_operation =
      DistributedGemmOperation::kNoTranspose;
  DistributedGemmOperation right_operation =
      DistributedGemmOperation::kNoTranspose;
};

class DistributedGemmPlan final {
 public:
  DistributedGemmPlan(const DistributedGemmPlan &) = default;
  DistributedGemmPlan &operator=(const DistributedGemmPlan &) = default;
  DistributedGemmPlan(DistributedGemmPlan &&) noexcept = default;
  DistributedGemmPlan &operator=(DistributedGemmPlan &&) noexcept = default;

  const DistributedGemmCapabilities &capabilities() const noexcept;
  const BlockCyclicMatrixLayoutV1 &left_layout() const noexcept;
  const BlockCyclicMatrixLayoutV1 &right_layout() const noexcept;
  const BlockCyclicMatrixLayoutV1 &output_layout() const noexcept;
  const DistributedGemmResourceEstimate &estimate() const noexcept;
  DistributedGemmInputLifetime input_lifetime() const noexcept;
  DistributedGemmOperation left_operation() const noexcept;
  DistributedGemmOperation right_operation() const noexcept;
  std::size_t per_rank_budget_bytes() const noexcept;
  std::uint64_t fingerprint() const noexcept;

 private:
  DistributedGemmPlan(
      DistributedGemmCapabilities capabilities,
      const BlockCyclicMatrixLayoutV1 &left_layout,
      const BlockCyclicMatrixLayoutV1 &right_layout,
      const BlockCyclicMatrixLayoutV1 &output_layout,
      DistributedGemmResourceEstimate estimate,
      DistributedGemmInputLifetime input_lifetime,
      DistributedGemmOperation left_operation,
      DistributedGemmOperation right_operation,
      std::size_t per_rank_budget_bytes, std::uint64_t fingerprint);
  friend class DistributedGemmBackend;
  friend DistributedGemmPlan PlanDistributedGemm(
      const class DistributedGemmBackend &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, std::size_t);
  friend DistributedGemmPlan PlanDistributedGemmConsuming(
      const class DistributedGemmBackend &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, std::size_t);
  friend DistributedGemmPlan PlanDistributedGemmWithOperations(
      const class DistributedGemmBackend &, DistributedGemmOperation,
      DistributedGemmOperation, const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, const BlockCyclicMatrixLayoutV1 &,
      std::size_t);

  DistributedGemmCapabilities capabilities_;
  BlockCyclicMatrixLayoutV1 left_layout_;
  BlockCyclicMatrixLayoutV1 right_layout_;
  BlockCyclicMatrixLayoutV1 output_layout_;
  DistributedGemmResourceEstimate estimate_;
  DistributedGemmInputLifetime input_lifetime_;
  DistributedGemmOperation left_operation_;
  DistributedGemmOperation right_operation_;
  std::size_t per_rank_budget_bytes_;
  std::uint64_t fingerprint_;
};

/// Mutable execution view used only when the caller transfers ownership of
/// both inputs. A provider may reorder or release them before returning.
class DistributedGemmConsumingExecutionView final {
 public:
  const DistributedGemmPlan &plan() const noexcept;
  std::size_t logical_rank() const noexcept;
  std::vector<sam::Complex> &left_payload() const noexcept;
  std::vector<sam::Complex> &right_payload() const noexcept;
  std::vector<sam::Complex> &output_payload() const noexcept;

 private:
  DistributedGemmConsumingExecutionView(
      const DistributedGemmPlan *plan, std::size_t logical_rank,
      std::vector<sam::Complex> *left_payload,
      std::vector<sam::Complex> *right_payload,
      std::vector<sam::Complex> *output_payload) noexcept;
  friend void ExecuteDistributedGemmConsuming(
      const class DistributedGemmBackend &, const DistributedGemmPlan &,
      std::size_t, LeasedBuffer<sam::Complex>, LeasedBuffer<sam::Complex>,
      LeasedBuffer<sam::Complex> *);

  const DistributedGemmPlan *plan_;
  std::size_t logical_rank_;
  std::vector<sam::Complex> *left_payload_;
  std::vector<sam::Complex> *right_payload_;
  std::vector<sam::Complex> *output_payload_;
};

class DistributedGemmExecutionView final {
 public:
  const DistributedGemmPlan &plan() const noexcept;
  std::size_t logical_rank() const noexcept;
  const std::vector<sam::Complex> &left_payload() const noexcept;
  const std::vector<sam::Complex> &right_payload() const noexcept;
  std::vector<sam::Complex> &output_payload() const noexcept;

 private:
  DistributedGemmExecutionView(
      const DistributedGemmPlan *plan, std::size_t logical_rank,
      const std::vector<sam::Complex> *left_payload,
      const std::vector<sam::Complex> *right_payload,
      std::vector<sam::Complex> *output_payload) noexcept;
  friend void ExecuteDistributedGemm(
      const class DistributedGemmBackend &, const DistributedGemmPlan &,
      std::size_t, const std::vector<sam::Complex> &,
      const std::vector<sam::Complex> &, LeasedBuffer<sam::Complex> *);
  friend void ExecuteDistributedGemmConsuming(
      const class DistributedGemmBackend &, const DistributedGemmPlan &,
      std::size_t, LeasedBuffer<sam::Complex>, LeasedBuffer<sam::Complex>,
      LeasedBuffer<sam::Complex> *);

  const DistributedGemmPlan *plan_;
  std::size_t logical_rank_;
  const std::vector<sam::Complex> *left_payload_;
  const std::vector<sam::Complex> *right_payload_;
  std::vector<sam::Complex> *output_payload_;
};

struct DistributedGemmProviderFunctions {
  std::function<DistributedGemmResourceEstimate(
      const DistributedGemmEstimateRequest &)>
      estimate;
  std::function<void(const DistributedGemmExecutionView &)> multiply;
  std::function<DistributedGemmResourceEstimate(
      const DistributedGemmEstimateRequest &)>
      estimate_consuming{};
  std::function<void(const DistributedGemmConsumingExecutionView &)>
      multiply_consuming{};
};

class DistributedGemmBackend final {
 public:
  DistributedGemmBackend(DistributedGemmBackend &&) noexcept = default;
  DistributedGemmBackend &operator=(DistributedGemmBackend &&) noexcept =
      default;
  DistributedGemmBackend(const DistributedGemmBackend &) = delete;
  DistributedGemmBackend &operator=(const DistributedGemmBackend &) = delete;

  const DistributedGemmCapabilities &capabilities() const noexcept;
  /// Install a subgroup preparation consensus and a frozen provider peak limit.
  /// The callback receives nullptr on local success, otherwise the captured
  /// exception; it must throw on every rank if any member failed. It runs after
  /// all local request allocations, before any provider estimate collective,
  /// then again after estimate validation and result construction. Return moves
  /// the agreed result without allocation.
  /// Configure identically on members before planning; omission keeps legacy
  /// behavior. An installed limit applies to borrowed and consuming estimates.
  void SetPlanningGuard(std::size_t maximum_peak_bytes,
                        std::function<void(std::exception_ptr)> agreement);


 private:
  DistributedGemmBackend(DistributedGemmCapabilities capabilities,
                         DistributedGemmProviderFunctions functions);
  friend DistributedGemmBackend BuildCustomDistributedGemmBackend(
      DistributedGemmCapabilities, DistributedGemmProviderFunctions);
  friend DistributedGemmPlan PlanDistributedGemm(
      const DistributedGemmBackend &, const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, std::size_t);
  friend DistributedGemmPlan PlanDistributedGemmConsuming(
      const DistributedGemmBackend &, const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, std::size_t);
  friend DistributedGemmPlan PlanDistributedGemmWithOperations(
      const DistributedGemmBackend &, DistributedGemmOperation,
      DistributedGemmOperation, const BlockCyclicMatrixLayoutV1 &,
      const BlockCyclicMatrixLayoutV1 &, const BlockCyclicMatrixLayoutV1 &,
      std::size_t);
  friend void ExecuteDistributedGemm(
      const DistributedGemmBackend &, const DistributedGemmPlan &,
      std::size_t, const std::vector<sam::Complex> &,
      const std::vector<sam::Complex> &, LeasedBuffer<sam::Complex> *);
  friend void ExecuteDistributedGemmConsuming(
      const DistributedGemmBackend &, const DistributedGemmPlan &,
      std::size_t, LeasedBuffer<sam::Complex>, LeasedBuffer<sam::Complex>,
      LeasedBuffer<sam::Complex> *);

  DistributedGemmCapabilities capabilities_;
  DistributedGemmProviderFunctions functions_;
  std::size_t maximum_planned_peak_bytes_ = 0;
  std::function<void(std::exception_ptr)> planning_agreement_;
};

DistributedGemmBackend BuildCustomDistributedGemmBackend(
    DistributedGemmCapabilities capabilities,
    DistributedGemmProviderFunctions functions);

DistributedGemmBackend BuildLocalReferenceDistributedGemmBackend();

DistributedGemmPlan PlanDistributedGemm(
    const DistributedGemmBackend &backend,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes);

/// Plans C = op(left) * op(right), where each operation is N or conjugate
/// transpose. Input layouts always describe the stored, untransformed matrix.
DistributedGemmPlan PlanDistributedGemmWithOperations(
    const DistributedGemmBackend &backend,
    DistributedGemmOperation left_operation,
    DistributedGemmOperation right_operation,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes);

/// Plans a GEMM whose input leases are transferred to the provider. Providers
/// without a consuming implementation retain the borrowed compatibility path.
DistributedGemmPlan PlanDistributedGemmConsuming(
    const DistributedGemmBackend &backend,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes);

void ExecuteDistributedGemm(
    const DistributedGemmBackend &backend, const DistributedGemmPlan &plan,
    std::size_t logical_rank,
    const std::vector<sam::Complex> &left_payload,
    const std::vector<sam::Complex> &right_payload,
    LeasedBuffer<sam::Complex> *output_payload);

/// Executes a consuming plan. Both input leases are destroyed on return or
/// exception; the output lease remains owned by the caller.
void ExecuteDistributedGemmConsuming(
    const DistributedGemmBackend &backend, const DistributedGemmPlan &plan,
    std::size_t logical_rank, LeasedBuffer<sam::Complex> left_payload,
    LeasedBuffer<sam::Complex> right_payload,
    LeasedBuffer<sam::Complex> *output_payload);

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_GEMM_BACKEND_H_
