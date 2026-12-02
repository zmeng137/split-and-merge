#ifndef SAM_MEASUREMENT_FIXED_ENVIRONMENT_PLAN_H_
#define SAM_MEASUREMENT_FIXED_ENVIRONMENT_PLAN_H_

#include "measurement/distributed_transfer.h"
#include "local/local_errors.h"

#include <algorithm>

namespace sam::measurement {

struct FixedEnvironmentPlan final {
  bool build = false;
  bool available = false;
};

// Structural opportunity, not a timing prediction. Borrow existing site metadata
// through site_block; no query/block copies, MPS access, or auxiliary allocation.
template <typename SiteBlock>
FixedEnvironmentPlan PlanFixedEnvironments(
    const std::vector<ContractionQuery>& queries, std::size_t block_count,
    bool ready, bool right_canonical, const SiteBlock& site_block) {
  if (ready || right_canonical) return {false, true};
  if (block_count < 2) return {};
  for (const auto& query : queries) {
    if (query.kind != ContractionQuery::Kind::kExpectation) continue;
    std::size_t last = 0;
    bool nonidentity = false;
    for (const auto& op : query.operators) {
      if (static_cast<unsigned>(op.op) > static_cast<unsigned>(LocalSpinOp::kSz))
        throw local::LocalInputError("fixed environment operator is invalid");
      const auto block = site_block(op.site_id);
      if (block >= block_count)
        throw local::LocalInputError("fixed environment operator site is inactive");
      // Keep explicit identity sites in the conservative support: the legacy
      // batch path does not canonicalize away these sites before selecting last.
      last = std::max(last, block);
      nonidentity = nonidentity || op.op != LocalSpinOp::kIdentity;
    }
    if (nonidentity && last < block_count - 1) return {true, false};
  }
  return {};
}

struct FixedContractionMemory final {
  std::size_t fixed_bytes, key_bytes, slot_bytes;
};

// Shared with legacy batch admission so optional environments leave enough
// headroom for at least one existing fixed contraction slot.
inline FixedContractionMemory FixedContractionMemoryPlan(
    std::size_t query_count, std::size_t block_count,
    std::size_t maximum_operators, std::size_t boundary_elements,
    std::size_t slice_elements, std::size_t world) {
  using local::CheckedAdd;
  using local::CheckedMultiply;
  const auto fixed = CheckedAdd({
      CheckedMultiply({8, slice_elements, sizeof(sam::Complex)}),
      CheckedMultiply({world, std::size_t{128}, sizeof(std::size_t)}),
      CheckedMultiply({query_count, sizeof(sam::Complex) + 4*sizeof(std::size_t)})});
  const auto key = CheckedMultiply({sizeof(std::size_t), CheckedAdd({
      std::size_t{2}, block_count, CheckedMultiply({maximum_operators, std::size_t{2}})})});
  const auto slot = CheckedAdd({key,
      CheckedMultiply({10, boundary_elements, sizeof(sam::Complex)}),
      CheckedMultiply({CheckedAdd({std::size_t{128},
          CheckedMultiply({maximum_operators, std::size_t{8}})}), sizeof(std::size_t)})});
  return {fixed, key, slot};
}

// Comparisons use subtraction only after bounds checks, including SIZE_MAX.
// 'work' conservatively includes the backend floor; backend allocations may
// consume resident space too, following the existing fixed-batch admission.
inline bool FixedEnvironmentMemoryFits(const local::MemoryHeadroom& room,
    std::size_t environments, std::size_t work, bool backend,
    std::size_t caller_workspace) noexcept {
  if (environments > room.available_resident_bytes ||
      work > room.available_workspace_bytes || work > caller_workspace) return false;
  if (backend && work > room.available_resident_bytes - environments) return false;
  if (room.available_total_bytes &&
      (environments > *room.available_total_bytes ||
       work > *room.available_total_bytes - environments)) return false;
  return true;
}

}  // namespace sam::measurement
#endif
