#include "distributed/distributed_gemm_backend.h"

#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <optional>

namespace sam::distributed {
#if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
namespace test_support { void BeforeGemmPlanningAllocation(bool consuming); void BeforeGemmPlanResult(bool consuming); }
#endif
namespace {

constexpr std::uint64_t kOffset = UINT64_C(14695981039346656037);
constexpr std::uint64_t kPrime = UINT64_C(1099511628211);

void HashWord(std::uint64_t value, std::uint64_t *hash) noexcept {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    *hash ^= (value >> shift) & UINT64_C(0xff);
    *hash *= kPrime;
  }
}

void HashText(std::string_view value, std::uint64_t *hash) noexcept {
  HashWord(value.size(), hash);
  for (const unsigned char byte : value) {
    *hash ^= byte;
    *hash *= kPrime;
  }
}

std::uint64_t Nonzero(std::uint64_t value) noexcept {
  return value == 0 ? UINT64_C(1) : value;
}

bool Finite(const std::vector<sam::Complex> &values) noexcept {
  return std::all_of(values.begin(), values.end(), [](const auto value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
  });
}

bool IsSupportedOperation(DistributedGemmOperation operation) noexcept {
  return operation == DistributedGemmOperation::kNoTranspose ||
         operation == DistributedGemmOperation::kConjugateTranspose;
}

std::array<std::size_t, 2> EffectiveShape(
    std::array<std::size_t, 2> shape,
    DistributedGemmOperation operation) noexcept {
  if (operation == DistributedGemmOperation::kConjugateTranspose) {
    std::swap(shape[0], shape[1]);
  }
  return shape;
}

void RequireCompatibleLayouts(
    DistributedGemmOperation left_operation,
    DistributedGemmOperation right_operation,
    const BlockCyclicMatrixLayoutV1 &left,
    const BlockCyclicMatrixLayoutV1 &right,
    const BlockCyclicMatrixLayoutV1 &output) {
  const auto effective_left = EffectiveShape(left.global_shape(), left_operation);
  const auto effective_right =
      EffectiveShape(right.global_shape(), right_operation);
  if (!IsSupportedOperation(left_operation) ||
      !IsSupportedOperation(right_operation) ||
      effective_left[1] != effective_right[0] ||
      output.global_shape() !=
          std::array<std::size_t, 2>{effective_left[0],
                                     effective_right[1]} ||
      left.process_group_id() != right.process_group_id() ||
      left.process_group_id() != output.process_group_id() ||
      left.process_group_size() != right.process_group_size() ||
      left.process_group_size() != output.process_group_size() ||
      left.process_grid() != right.process_grid() ||
      left.process_grid() != output.process_grid() ||
      left.tile_shape() != right.tile_shape() ||
      left.tile_shape() != output.tile_shape() ||
      left.rank_order() != right.rank_order() ||
      left.rank_order() != output.rank_order()) {
    throw sam::local::LocalInputError(
        "distributed GEMM layouts are incompatible");
  }
}

std::size_t MaximumLocalElements(
    const BlockCyclicMatrixLayoutV1 &layout) {
  std::size_t result = 0;
  for (std::size_t rank = 0; rank < layout.process_group_size(); ++rank) {
    result = std::max(result, layout.local_shape(rank).element_count);
  }
  return result;
}

void ValidateCapabilities(const DistributedGemmCapabilities &capabilities) {
  if (capabilities.backend_id.empty() ||
      capabilities.provider_version.empty() ||
      capabilities.build_manifest.empty() ||
      capabilities.validation_manifest.empty() ||
      capabilities.readiness != DistributedGemmReadiness::kPlatformVerified ||
      capabilities.complex128_bytes != sizeof(sam::Complex) ||
      capabilities.complex128_alignment != alignof(sam::Complex) ||
      !capabilities.supports_block_cyclic_layout ||
      !capabilities.supports_exact_workspace_estimate ||
      !capabilities.collective_failure_safe) {
    throw sam::local::LocalInputError(
        "distributed GEMM capabilities are not production-ready");
  }
}

bool SameCapabilities(const DistributedGemmCapabilities &left,
                      const DistributedGemmCapabilities &right) noexcept {
  return left.backend_id == right.backend_id &&
         left.provider_version == right.provider_version &&
         left.build_manifest == right.build_manifest &&
         left.validation_manifest == right.validation_manifest &&
         left.readiness == right.readiness &&
         left.integer_abi == right.integer_abi &&
         left.complex128_bytes == right.complex128_bytes &&
         left.complex128_alignment == right.complex128_alignment &&
         left.supports_block_cyclic_layout ==
             right.supports_block_cyclic_layout &&
         left.supports_exact_workspace_estimate ==
             right.supports_exact_workspace_estimate &&
         left.collective_failure_safe == right.collective_failure_safe;
}

std::uint64_t PlanFingerprint(
    const DistributedGemmCapabilities &capabilities,
    const BlockCyclicMatrixLayoutV1 &left,
    const BlockCyclicMatrixLayoutV1 &right,
    const BlockCyclicMatrixLayoutV1 &output,
    const DistributedGemmResourceEstimate &estimate,
    DistributedGemmInputLifetime input_lifetime,
    DistributedGemmOperation left_operation,
    DistributedGemmOperation right_operation,
    std::size_t budget) noexcept {
  std::uint64_t hash = kOffset;
  HashText("sam.distributed-gemm-plan.v2", &hash);
  HashText(capabilities.backend_id, &hash);
  HashText(capabilities.provider_version, &hash);
  HashText(capabilities.build_manifest, &hash);
  HashText(capabilities.validation_manifest, &hash);
  HashWord(static_cast<std::uint64_t>(capabilities.readiness), &hash);
  HashWord(static_cast<std::uint64_t>(capabilities.integer_abi), &hash);
  HashWord(capabilities.complex128_bytes, &hash);
  HashWord(capabilities.complex128_alignment, &hash);
  HashWord(capabilities.supports_block_cyclic_layout ? 1U : 0U, &hash);
  HashWord(capabilities.supports_exact_workspace_estimate ? 1U : 0U, &hash);
  HashWord(capabilities.collective_failure_safe ? 1U : 0U, &hash);
  HashWord(left.fingerprint(), &hash);
  HashWord(right.fingerprint(), &hash);
  HashWord(output.fingerprint(), &hash);
  HashWord(estimate.temporary_bytes_per_rank, &hash);
  HashWord(estimate.output_bytes_per_rank, &hash);
  HashWord(estimate.safety_reserve_bytes_per_rank, &hash);
  HashWord(estimate.total_peak_bytes_per_rank, &hash);
  HashWord(static_cast<std::uint64_t>(input_lifetime), &hash);
  HashWord(static_cast<std::uint64_t>(left_operation), &hash);
  HashWord(static_cast<std::uint64_t>(right_operation), &hash);
  HashWord(budget, &hash);
  return Nonzero(hash);
}

}  // namespace

DistributedGemmPlan::DistributedGemmPlan(
    DistributedGemmCapabilities capabilities,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    DistributedGemmResourceEstimate estimate,
    DistributedGemmInputLifetime input_lifetime,
    DistributedGemmOperation left_operation,
    DistributedGemmOperation right_operation,
    std::size_t per_rank_budget_bytes, std::uint64_t fingerprint)
    : capabilities_(std::move(capabilities)),
      left_layout_(left_layout),
      right_layout_(right_layout),
      output_layout_(output_layout),
      estimate_(estimate),
      input_lifetime_(input_lifetime),
      left_operation_(left_operation),
      right_operation_(right_operation),
      per_rank_budget_bytes_(per_rank_budget_bytes),
      fingerprint_(fingerprint) {}

const DistributedGemmCapabilities &DistributedGemmPlan::capabilities()
    const noexcept { return capabilities_; }
const BlockCyclicMatrixLayoutV1 &DistributedGemmPlan::left_layout()
    const noexcept { return left_layout_; }
const BlockCyclicMatrixLayoutV1 &DistributedGemmPlan::right_layout()
    const noexcept { return right_layout_; }
const BlockCyclicMatrixLayoutV1 &DistributedGemmPlan::output_layout()
    const noexcept { return output_layout_; }
const DistributedGemmResourceEstimate &DistributedGemmPlan::estimate()
    const noexcept { return estimate_; }
DistributedGemmInputLifetime DistributedGemmPlan::input_lifetime() const
    noexcept { return input_lifetime_; }
DistributedGemmOperation DistributedGemmPlan::left_operation() const noexcept {
  return left_operation_;
}
DistributedGemmOperation DistributedGemmPlan::right_operation() const noexcept {
  return right_operation_;
}
std::size_t DistributedGemmPlan::per_rank_budget_bytes() const noexcept {
  return per_rank_budget_bytes_;
}
std::uint64_t DistributedGemmPlan::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedGemmExecutionView::DistributedGemmExecutionView(
    const DistributedGemmPlan *plan, std::size_t logical_rank,
    const std::vector<sam::Complex> *left_payload,
    const std::vector<sam::Complex> *right_payload,
    std::vector<sam::Complex> *output_payload) noexcept
    : plan_(plan), logical_rank_(logical_rank),
      left_payload_(left_payload), right_payload_(right_payload),
      output_payload_(output_payload) {}
const DistributedGemmPlan &DistributedGemmExecutionView::plan() const
    noexcept { return *plan_; }
std::size_t DistributedGemmExecutionView::logical_rank() const noexcept {
  return logical_rank_;
}
const std::vector<sam::Complex> &
DistributedGemmExecutionView::left_payload() const noexcept {
  return *left_payload_;
}
const std::vector<sam::Complex> &
DistributedGemmExecutionView::right_payload() const noexcept {
  return *right_payload_;
}
std::vector<sam::Complex> &
DistributedGemmExecutionView::output_payload() const noexcept {
  return *output_payload_;
}

DistributedGemmConsumingExecutionView::DistributedGemmConsumingExecutionView(
    const DistributedGemmPlan *plan, std::size_t logical_rank,
    std::vector<sam::Complex> *left_payload,
    std::vector<sam::Complex> *right_payload,
    std::vector<sam::Complex> *output_payload) noexcept
    : plan_(plan), logical_rank_(logical_rank),
      left_payload_(left_payload), right_payload_(right_payload),
      output_payload_(output_payload) {}
const DistributedGemmPlan &DistributedGemmConsumingExecutionView::plan()
    const noexcept { return *plan_; }
std::size_t DistributedGemmConsumingExecutionView::logical_rank() const
    noexcept { return logical_rank_; }
std::vector<sam::Complex> &
DistributedGemmConsumingExecutionView::left_payload() const noexcept {
  return *left_payload_;
}
std::vector<sam::Complex> &
DistributedGemmConsumingExecutionView::right_payload() const noexcept {
  return *right_payload_;
}
std::vector<sam::Complex> &
DistributedGemmConsumingExecutionView::output_payload() const noexcept {
  return *output_payload_;
}

DistributedGemmBackend::DistributedGemmBackend(
    DistributedGemmCapabilities capabilities,
    DistributedGemmProviderFunctions functions)
    : capabilities_(std::move(capabilities)),
      functions_(std::move(functions)) {}
const DistributedGemmCapabilities &DistributedGemmBackend::capabilities()
    const noexcept { return capabilities_; }

DistributedGemmBackend BuildCustomDistributedGemmBackend(
    DistributedGemmCapabilities capabilities,
    DistributedGemmProviderFunctions functions) {
  ValidateCapabilities(capabilities);
  if (!functions.estimate || !functions.multiply ||
      static_cast<bool>(functions.estimate_consuming) !=
          static_cast<bool>(functions.multiply_consuming)) {
    throw sam::local::LocalInputError(
        "distributed GEMM provider functions are incomplete");
  }
  return DistributedGemmBackend(std::move(capabilities),
                                std::move(functions));
}

void DistributedGemmBackend::SetPlanningGuard(
    std::size_t maximum_peak_bytes,
    std::function<void(std::exception_ptr)> agreement) {
  if (maximum_peak_bytes == 0 || !agreement) {
    throw sam::local::LocalInputError("planning guard requires a limit and consensus");
  }
  maximum_planned_peak_bytes_ = maximum_peak_bytes;
  planning_agreement_ = std::move(agreement);
}

DistributedGemmPlan PlanDistributedGemm(
    const DistributedGemmBackend &backend,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes) {
  return PlanDistributedGemmWithOperations(
      backend, DistributedGemmOperation::kNoTranspose,
      DistributedGemmOperation::kNoTranspose, left_layout, right_layout,
      output_layout, per_rank_budget_bytes);
}

DistributedGemmPlan PlanDistributedGemmWithOperations(
    const DistributedGemmBackend &backend,
    DistributedGemmOperation left_operation,
    DistributedGemmOperation right_operation,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes) {
  DistributedGemmEstimateRequest request{};
  std::exception_ptr preparation_failure;
  try {
    RequireCompatibleLayouts(left_operation, right_operation, left_layout,
                             right_layout, output_layout);
    if (per_rank_budget_bytes == 0) {
      throw sam::local::ResourceLimit(
          "distributed GEMM has no per-rank memory budget");
    }
    if (backend.capabilities_.integer_abi == DistributedGemmIntegerAbi::kLp64) {
      const auto limit =
          static_cast<std::size_t>(std::numeric_limits<int>::max());
      const auto effective_left =
          EffectiveShape(left_layout.global_shape(), left_operation);
      const auto effective_right =
          EffectiveShape(right_layout.global_shape(), right_operation);
      for (const auto value : {effective_left[0], effective_left[1],
                               effective_right[1],
                               left_layout.tile_shape()[0],
                               left_layout.tile_shape()[1]}) {
        if (value > limit) {
          throw sam::local::ResourceLimit(
              "distributed GEMM shape exceeds LP64");
        }
      }
    }
#if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
    test_support::BeforeGemmPlanningAllocation(false);
#endif
    request = {
        left_layout.global_shape(), right_layout.global_shape(),
        output_layout.global_shape(), left_layout.process_grid(),
        left_layout.tile_shape(), left_layout.rank_order(),
        MaximumLocalElements(left_layout), MaximumLocalElements(right_layout),
        MaximumLocalElements(output_layout), per_rank_budget_bytes,
        left_operation, right_operation};
  } catch (...) {
    preparation_failure = std::current_exception();
  }
  if (backend.planning_agreement_) backend.planning_agreement_(preparation_failure);
  if (preparation_failure) std::rethrow_exception(preparation_failure);
  std::optional<DistributedGemmPlan> result;
  std::exception_ptr result_failure;
  try {
    const auto estimate = backend.functions_.estimate(request);
  #if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
    test_support::BeforeGemmPlanResult(false);
  #endif
    if (backend.maximum_planned_peak_bytes_ != 0 &&
        estimate.total_peak_bytes_per_rank > backend.maximum_planned_peak_bytes_) {
      throw sam::local::ResourceLimit("GEMM estimate exceeds frozen task allowance");
    }
    const auto required = sam::local::CheckedAdd(
        {estimate.temporary_bytes_per_rank, estimate.output_bytes_per_rank,
         estimate.safety_reserve_bytes_per_rank});
    if (required != estimate.total_peak_bytes_per_rank ||
        estimate.output_bytes_per_rank <
            sam::local::CheckedMultiply(
                {request.maximum_output_elements_per_rank,
                 sizeof(sam::Complex)})) {
      throw sam::local::InternalFault(
          "distributed GEMM resource estimate is inconsistent");
    }
    if (estimate.total_peak_bytes_per_rank > per_rank_budget_bytes) {
      throw sam::local::ResourceLimit(
          "distributed GEMM exceeds its per-rank memory budget");
    }
    result.emplace(DistributedGemmPlan(
        backend.capabilities_, left_layout, right_layout, output_layout,
        estimate, DistributedGemmInputLifetime::kBorrowed,
        left_operation, right_operation,
        per_rank_budget_bytes,
        PlanFingerprint(backend.capabilities_, left_layout, right_layout,
                        output_layout, estimate,
                        DistributedGemmInputLifetime::kBorrowed,
                        left_operation, right_operation,
                        per_rank_budget_bytes)));
  } catch (...) {
    result_failure = std::current_exception();
  }
  if (backend.planning_agreement_) backend.planning_agreement_(result_failure);
  if (result_failure) std::rethrow_exception(result_failure);
  return std::move(*result);
}

DistributedGemmPlan PlanDistributedGemmConsuming(
    const DistributedGemmBackend &backend,
    const BlockCyclicMatrixLayoutV1 &left_layout,
    const BlockCyclicMatrixLayoutV1 &right_layout,
    const BlockCyclicMatrixLayoutV1 &output_layout,
    std::size_t per_rank_budget_bytes) {
  DistributedGemmEstimateRequest request{};
  std::exception_ptr preparation_failure;
  try {
    RequireCompatibleLayouts(DistributedGemmOperation::kNoTranspose,
                             DistributedGemmOperation::kNoTranspose,
                             left_layout, right_layout, output_layout);
    if (per_rank_budget_bytes == 0) {
      throw sam::local::ResourceLimit(
          "distributed consuming GEMM has no per-rank memory budget");
    }
    if (backend.capabilities_.integer_abi == DistributedGemmIntegerAbi::kLp64) {
      const auto limit =
          static_cast<std::size_t>(std::numeric_limits<int>::max());
      for (const auto value : {left_layout.global_shape()[0],
                               left_layout.global_shape()[1],
                               right_layout.global_shape()[1],
                               left_layout.tile_shape()[0],
                               left_layout.tile_shape()[1]}) {
        if (value > limit) {
          throw sam::local::ResourceLimit(
              "distributed consuming GEMM shape exceeds LP64");
        }
      }
    }
#if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
    test_support::BeforeGemmPlanningAllocation(true);
#endif
    request = {
        left_layout.global_shape(), right_layout.global_shape(),
        output_layout.global_shape(), left_layout.process_grid(),
        left_layout.tile_shape(), left_layout.rank_order(),
        MaximumLocalElements(left_layout), MaximumLocalElements(right_layout),
        MaximumLocalElements(output_layout), per_rank_budget_bytes,
        DistributedGemmOperation::kNoTranspose,
        DistributedGemmOperation::kNoTranspose};
  } catch (...) {
    preparation_failure = std::current_exception();
  }
  if (backend.planning_agreement_) backend.planning_agreement_(preparation_failure);
  if (preparation_failure) std::rethrow_exception(preparation_failure);
  const auto &estimate_function = backend.functions_.estimate_consuming
                                      ? backend.functions_.estimate_consuming
                                      : backend.functions_.estimate;
  std::optional<DistributedGemmPlan> result;
  std::exception_ptr result_failure;
  try {
    const auto estimate = estimate_function(request);
  #if defined(SAM_DISTRIBUTED_PLANNING_TEST_HOOKS)
    test_support::BeforeGemmPlanResult(true);
  #endif
    if (backend.maximum_planned_peak_bytes_ != 0 &&
        estimate.total_peak_bytes_per_rank > backend.maximum_planned_peak_bytes_) {
      throw sam::local::ResourceLimit("GEMM estimate exceeds frozen task allowance");
    }
    const auto required = sam::local::CheckedAdd(
        {estimate.temporary_bytes_per_rank, estimate.output_bytes_per_rank,
         estimate.safety_reserve_bytes_per_rank});
    if (required != estimate.total_peak_bytes_per_rank ||
        estimate.output_bytes_per_rank <
            sam::local::CheckedMultiply(
                {request.maximum_output_elements_per_rank,
                 sizeof(sam::Complex)})) {
      throw sam::local::InternalFault(
          "distributed consuming GEMM resource estimate is inconsistent");
    }
    if (estimate.total_peak_bytes_per_rank > per_rank_budget_bytes) {
      throw sam::local::ResourceLimit(
          "distributed consuming GEMM exceeds its per-rank memory budget");
    }
    result.emplace(DistributedGemmPlan(
        backend.capabilities_, left_layout, right_layout, output_layout,
        estimate, DistributedGemmInputLifetime::kConsumed,
        DistributedGemmOperation::kNoTranspose,
        DistributedGemmOperation::kNoTranspose,
        per_rank_budget_bytes,
        PlanFingerprint(backend.capabilities_, left_layout, right_layout,
                        output_layout, estimate,
                        DistributedGemmInputLifetime::kConsumed,
                        DistributedGemmOperation::kNoTranspose,
                        DistributedGemmOperation::kNoTranspose,
                        per_rank_budget_bytes)));
  } catch (...) {
    result_failure = std::current_exception();
  }
  if (backend.planning_agreement_) backend.planning_agreement_(result_failure);
  if (result_failure) std::rethrow_exception(result_failure);
  return std::move(*result);
}

void ExecuteDistributedGemm(
    const DistributedGemmBackend &backend, const DistributedGemmPlan &plan,
    std::size_t logical_rank,
    const std::vector<sam::Complex> &left_payload,
    const std::vector<sam::Complex> &right_payload,
    LeasedBuffer<sam::Complex> *output_payload) {
  if (output_payload == nullptr ||
      !SameCapabilities(plan.capabilities(), backend.capabilities_) ||
      plan.input_lifetime() != DistributedGemmInputLifetime::kBorrowed ||
      logical_rank >= plan.left_layout().process_group_size() ||
      output_payload->memory_kind() != sam::local::MemoryKind::kResident) {
    throw sam::local::LocalInputError(
        "distributed GEMM execution input is invalid");
  }
  const DistributedGemmExecutionView view(
      &plan, logical_rank, &left_payload, &right_payload,
      &output_payload->values());
  backend.functions_.multiply(view);
  if (!Finite(output_payload->values())) {
    throw sam::local::NumericalFailure(
        "distributed GEMM provider returned a nonfinite output");
  }
}

void ExecuteDistributedGemmConsuming(
    const DistributedGemmBackend &backend, const DistributedGemmPlan &plan,
    std::size_t logical_rank, LeasedBuffer<sam::Complex> left_payload,
    LeasedBuffer<sam::Complex> right_payload,
    LeasedBuffer<sam::Complex> *output_payload) {
  if (output_payload == nullptr ||
      !SameCapabilities(plan.capabilities(), backend.capabilities_) ||
      plan.input_lifetime() != DistributedGemmInputLifetime::kConsumed ||
      logical_rank >= plan.left_layout().process_group_size() ||
      left_payload.memory_kind() != sam::local::MemoryKind::kResident ||
      right_payload.memory_kind() != sam::local::MemoryKind::kResident ||
      output_payload->memory_kind() != sam::local::MemoryKind::kResident) {
    throw sam::local::LocalInputError(
        "distributed consuming GEMM execution input is invalid");
  }
  if (backend.functions_.multiply_consuming) {
    const DistributedGemmConsumingExecutionView view(
        &plan, logical_rank, &left_payload.values(), &right_payload.values(),
        &output_payload->values());
    backend.functions_.multiply_consuming(view);
  } else {
    const DistributedGemmExecutionView view(
        &plan, logical_rank, &left_payload.values(), &right_payload.values(),
        &output_payload->values());
    backend.functions_.multiply(view);
  }
  if (!Finite(output_payload->values())) {
    throw sam::local::NumericalFailure(
        "distributed consuming GEMM provider returned a nonfinite output");
  }
}

DistributedGemmBackend BuildLocalReferenceDistributedGemmBackend() {
  DistributedGemmCapabilities capabilities{
      "sam.local-reference-gemm", "1", "builtin", "dense-triple-loop",
      DistributedGemmReadiness::kPlatformVerified,
      DistributedGemmIntegerAbi::kLp64, sizeof(sam::Complex),
      alignof(sam::Complex), true, true, true};
  DistributedGemmProviderFunctions functions;
  functions.estimate = [](const DistributedGemmEstimateRequest &request) {
    const auto output = sam::local::CheckedMultiply(
        {request.maximum_output_elements_per_rank, sizeof(sam::Complex)});
    return DistributedGemmResourceEstimate{0, output, 0, output};
  };
  functions.multiply = [](const DistributedGemmExecutionView &view) {
    const auto &plan = view.plan();
    if (plan.left_layout().rank_order().size() != 1 ||
        view.logical_rank() != plan.left_layout().rank_order().front() ||
        view.left_payload().size() !=
            plan.left_layout().local_shape(view.logical_rank()).element_count ||
        view.right_payload().size() !=
            plan.right_layout().local_shape(view.logical_rank()).element_count ||
        view.output_payload().size() !=
            plan.output_layout().local_shape(view.logical_rank()).element_count ||
        !Finite(view.left_payload()) || !Finite(view.right_payload())) {
      throw sam::local::LocalInputError(
          "local reference GEMM input is invalid");
    }
    const auto left_shape = plan.left_layout().global_shape();
    const auto right_shape = plan.right_layout().global_shape();
    const auto effective_left =
        EffectiveShape(left_shape, plan.left_operation());
    const auto effective_right =
        EffectiveShape(right_shape, plan.right_operation());
    const auto element = [](const std::vector<sam::Complex> &payload,
                            std::array<std::size_t, 2> shape,
                            DistributedGemmOperation operation,
                            std::size_t row, std::size_t column) {
      if (operation == DistributedGemmOperation::kNoTranspose) {
        return payload[row * shape[1] + column];
      }
      return std::conj(payload[column * shape[1] + row]);
    };
    auto &output = view.output_payload();
    std::fill(output.begin(), output.end(), sam::Complex{});
    for (std::size_t row = 0; row < effective_left[0]; ++row) {
      for (std::size_t column = 0; column < effective_right[1]; ++column) {
        sam::Complex value{};
        for (std::size_t inner = 0; inner < effective_left[1]; ++inner) {
          value += element(view.left_payload(), left_shape,
                           plan.left_operation(), row, inner) *
                   element(view.right_payload(), right_shape,
                           plan.right_operation(), inner, column);
        }
        output[row * effective_right[1] + column] = value;
      }
    }
  };
  return BuildCustomDistributedGemmBackend(
      std::move(capabilities), std::move(functions));
}

}  // namespace sam::distributed
