#ifndef SAM_LINGSHENG_TENSOR_LIFETIME_BUDGET_H_
#define SAM_LINGSHENG_TENSOR_LIFETIME_BUDGET_H_

#include "sam_lingsheng/resource_plan.h"
#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include "resource/checked_arithmetic.h"
#include "platform/scalapack_svd_route.h"
#include <algorithm>

namespace sam::lingsheng::detail {
using LifetimeCount = std::uint64_t;

// Production binds the world backend without numerical fixtures. Preserve the
// configured guard here; actual matrices and provider workspace are admitted
// from their real shapes by the task and frozen resident-memory planners.
inline LifetimeCount WorldBackendTemporaryFloor(const PlatformBudget& budget) {
  return budget.workspace_guard_bytes;
}

inline LifetimeCount LifetimeDivideUp(LifetimeCount value, LifetimeCount divisor) {
  if (!value || !divisor) throw local::LocalInputError("zero tensor lifetime dimension");
  return value / divisor + (value % divisor != 0);
}
inline LifetimeCount TensorLifetimeBytes(const MpsBlockBound& tensor, LifetimeCount owners) {
  if (!tensor.left || !tensor.right) throw local::LocalInputError("zero tensor bond bound");
  return resource::CheckedMultiplyU64({tensor.left, tensor.right,
      LifetimeDivideUp(tensor.physical, owners), sizeof(sam::Complex)});
}
inline LifetimeCount MatrixLifetimeBytes(LifetimeCount rows, LifetimeCount cols,
                                         const PlannedTask& task) {
  return resource::CheckedMultiplyU64({LifetimeDivideUp(LifetimeDivideUp(rows, task.tile), task.process_rows),
      task.tile, LifetimeDivideUp(LifetimeDivideUp(cols, task.tile), task.process_cols),
      task.tile, sizeof(sam::Complex)});
}
inline LifetimeCount SvdBalancingAuxiliary(const MatrixShape& shape, const PlannedTask& task) {
  // Smaller admitted axes can select a different balancing route. Bound both
  // reachable cores; the two routes do not coexist.
  const auto wide = std::min(shape.m, platform::SvdOrthogonalShortAxisBound(shape.n));
  const auto tall = std::min(shape.n, platform::SvdOrthogonalShortAxisBound(shape.m));
  const auto reserve = [&](LifetimeCount core, LifetimeCount axis_ranks) -> LifetimeCount {
    if (!core) return 0;
    const auto axis = resource::CheckedMultiplyU64(
        {LifetimeDivideUp(LifetimeDivideUp(core, task.tile), axis_ranks), task.tile});
    return resource::CheckedAddU64({resource::CheckedMultiplyU64({2, MatrixLifetimeBytes(core, core, task)}),
        resource::CheckedMultiplyU64({resource::CheckedAddU64({axis, task.tile}), sizeof(sam::Complex)})});
  };
  return std::max(reserve(wide, task.process_rows), reserve(tall, task.process_cols));
}
inline LifetimeCount SumTensorLifetimeBytes(const std::vector<MpsBlockBound>& tensors,
                                             LifetimeCount owners) {
  LifetimeCount bytes = 0;
  for (const auto& tensor : tensors)
    bytes = resource::CheckedAddU64({bytes, TensorLifetimeBytes(tensor, owners)});
  return bytes;
}
inline LifetimeCount SplitFactorOwners(const TaskTensorBounds& memory, const PlannedTask& task) {
  if (memory.inputs.empty()) throw local::LocalInputError("missing split input lifetime");
  const auto physical = memory.inputs.front().physical;
  return LifetimeDivideUp(physical, LifetimeDivideUp(physical, task.ranks.size()));
}
struct TaskLifetimeBudget {
  LifetimeCount balancing_workspace = 0, resident = 0;
};
inline TaskLifetimeBudget EvaluateTaskTensorLifetime(const MatrixTask& matrix,
    const TaskTensorBounds& memory, const PlannedTask& task) {
  TaskLifetimeBudget result;
  const auto shapes = MatrixTaskShapes(matrix);
  if (matrix.operation == MatrixOperation::kSvd)
    for (const auto& shape : shapes)
      result.balancing_workspace = std::max(result.balancing_workspace,
                                            SvdBalancingAuxiliary(shape, task));
  if (memory.inputs.empty() && memory.steps.empty() && memory.final_fragments.empty()) return result;
  if (task.ranks.empty() || memory.inputs.empty() || shapes.size() != memory.steps.size())
    throw local::LocalInputError("tensor lifetime geometry is incomplete");
  const auto ranks = task.ranks.size();
  const auto output_owners = matrix.operation == MatrixOperation::kSvd
      ? SplitFactorOwners(memory, task) : ranks;
  LifetimeCount bridge = 0, step_peak = 0;
  for (const auto& input : memory.inputs)
    bridge = std::max(bridge, TensorLifetimeBytes(input, ranks));
  for (std::size_t i = 0; i < shapes.size(); ++i) {
    const auto& shape = shapes[i];
    const auto& step = memory.steps[i];
    LifetimeCount retained = 0;
    if (matrix.operation == MatrixOperation::kSvd) {
      const auto keep = std::min({step.retained_rank, shape.m, shape.n});
      if (!keep) throw local::LocalInputError("zero retained factor bound");
      retained = resource::CheckedAddU64({MatrixLifetimeBytes(shape.m, keep, task),
          MatrixLifetimeBytes(keep, shape.n, task), resource::CheckedMultiplyU64({keep, 8})});
    }
    step_peak = std::max(step_peak, resource::CheckedAddU64({
        SumTensorLifetimeBytes(step.earlier, output_owners), retained,
        SumTensorLifetimeBytes(step.outputs, output_owners)}));
  }
  result.resident = resource::CheckedAddU64({SumTensorLifetimeBytes(memory.inputs, ranks), bridge, step_peak});
  return result;
}
}  // namespace sam::lingsheng::detail
#endif
