#include "distributed/distributed_layer_plan.h"
#include "contracts/json_no_allocation_teardown.h"

#include <stdexcept>
#include <utility>

namespace sam::distributed {
CompiledOperationReceipt::CompiledOperationReceipt(const CompiledOperationReceipt& other):CompiledOperationReceipt() {
  // Copy fallible non-JSON fields before adopting matrix storage. Delegation
  // ensures this owner also handles a later exception during construction.
  operation_id=other.operation_id;kind=other.kind;source_gate_ids=other.source_gate_ids;
  ordered_sites=other.ordered_sites;matrix_sha256=other.matrix_sha256;
  wave_ordinal=other.wave_ordinal;task_ordinal=other.task_ordinal;
  fusion_order=other.fusion_order;skip_reason=other.skip_reason;matrix=other.matrix;
}
CompiledOperationReceipt::~CompiledOperationReceipt() noexcept {sam::ClearOwnedJsonWithoutAllocation(matrix);}
CompiledOperationReceipt& CompiledOperationReceipt::operator=(const CompiledOperationReceipt& other) {
  if(this!=&other){CompiledOperationReceipt copy(other);*this=std::move(copy);}return *this;
}
CompiledOperationReceipt& CompiledOperationReceipt::operator=(CompiledOperationReceipt&& other) noexcept {
  if(this!=&other){sam::ClearOwnedJsonWithoutAllocation(matrix);operation_id=std::move(other.operation_id);kind=other.kind;
    source_gate_ids=std::move(other.source_gate_ids);ordered_sites=std::move(other.ordered_sites);matrix=std::move(other.matrix);
    matrix_sha256=std::move(other.matrix_sha256);wave_ordinal=other.wave_ordinal;task_ordinal=other.task_ordinal;
    fusion_order=std::move(other.fusion_order);skip_reason=std::move(other.skip_reason);}return *this;
}
namespace {

const char *CompiledKindName(CompiledOperationKind kind) {
  switch (kind) {
    case CompiledOperationKind::kOneSite:
      return "one_site";
    case CompiledOperationKind::kWithinBlockTwoSite:
      return "within_block_two_site";
    case CompiledOperationKind::kCrossBlockTwoSite:
      return "cross_block_two_site";
    case CompiledOperationKind::kSkippedIdentity:
      return "skipped_identity";
  }
  throw std::logic_error("unknown compiled operation kind");
}

}  // namespace

nlohmann::ordered_json CompiledLayerReceiptToJson(
    const CompiledLayerReceipt &receipt) {
  using nlohmann::ordered_json;
  ordered_json operations = ordered_json::array();
  for (const auto &operation : receipt.operations) {
    operations.push_back(
        {{"operation_id", operation.operation_id},
         {"kind", CompiledKindName(operation.kind)},
         {"source_gate_ids", operation.source_gate_ids},
         {"ordered_sites", operation.ordered_sites},
         {"matrix", operation.matrix},
         {"matrix_sha256", operation.matrix_sha256},
         {"wave_ordinal",
          operation.wave_ordinal.has_value()
              ? ordered_json(*operation.wave_ordinal)
              : ordered_json(nullptr)},
         {"task_ordinal",
          operation.task_ordinal.has_value()
              ? ordered_json(*operation.task_ordinal)
              : ordered_json(nullptr)},
         {"fusion_order", operation.fusion_order},
         {"skip_reason",
          operation.skip_reason.has_value()
              ? ordered_json(*operation.skip_reason)
              : ordered_json(nullptr)}});
  }
  return {{"schema", kCompiledLayerReceiptSchema},
          {"layer_ordinal", receipt.layer_ordinal},
          {"circuit_fingerprint", receipt.circuit_fingerprint},
          {"plan_fingerprint", receipt.plan_fingerprint},
          {"operations", std::move(operations)}};
}

DistributedPlannedTask::DistributedPlannedTask(
    DistributedLayerTaskKind kind, std::size_t occurrence_ordinal,
    std::uint64_t source_generation, std::uint64_t gate_checksum,
    std::vector<std::size_t> touched_block_indices,
    sam::local::FixedPartitionTask authenticated_task,
    std::uint64_t fingerprint)
    : kind_(kind),
      occurrence_ordinal_(occurrence_ordinal),
      source_generation_(source_generation),
      gate_checksum_(gate_checksum),
      touched_block_indices_(std::move(touched_block_indices)),
      authenticated_task_(std::move(authenticated_task)),
      fingerprint_(fingerprint) {}

DistributedLayerTaskKind DistributedPlannedTask::kind() const noexcept {
  return kind_;
}

std::size_t DistributedPlannedTask::occurrence_ordinal() const noexcept {
  return occurrence_ordinal_;
}

std::uint64_t DistributedPlannedTask::source_generation() const noexcept {
  return source_generation_;
}

std::uint64_t DistributedPlannedTask::gate_checksum() const noexcept {
  return gate_checksum_;
}

const std::vector<std::size_t> &
DistributedPlannedTask::touched_block_indices() const noexcept {
  return touched_block_indices_;
}

const sam::local::FixedPartitionTask &
DistributedPlannedTask::authenticated_task() const noexcept {
  return authenticated_task_;
}

std::uint64_t DistributedPlannedTask::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedExecutionWave::DistributedExecutionWave(
    std::size_t ordinal, std::vector<std::size_t> task_ordinals,
    std::uint64_t fingerprint)
    : ordinal_(ordinal),
      task_ordinals_(std::move(task_ordinals)),
      fingerprint_(fingerprint) {}

std::size_t DistributedExecutionWave::ordinal() const noexcept {
  return ordinal_;
}

const std::vector<std::size_t> &
DistributedExecutionWave::task_ordinals() const noexcept {
  return task_ordinals_;
}

std::uint64_t DistributedExecutionWave::fingerprint() const noexcept {
  return fingerprint_;
}

DistributedLayerPlan::DistributedLayerPlan(
    std::string circuit_fingerprint, std::size_t layer_ordinal,
    std::uint64_t source_generation, std::uint64_t partition_fingerprint,
    std::vector<DistributedPlannedTask> canonical_tasks,
    std::vector<DistributedExecutionWave> waves,
    runner::RetentionPolicy retention_policy,
    runner::NormSchedule norm_schedule,
    std::size_t max_cross_block_occurrences, std::uint64_t fingerprint,
    CompiledLayerReceipt compiled_receipt)
    : circuit_fingerprint_(std::move(circuit_fingerprint)),
      layer_ordinal_(layer_ordinal),
      source_generation_(source_generation),
      partition_fingerprint_(partition_fingerprint),
      canonical_tasks_(std::move(canonical_tasks)),
      waves_(std::move(waves)),
      retention_policy_(std::move(retention_policy)),
      norm_schedule_(std::move(norm_schedule)),
      max_cross_block_occurrences_(max_cross_block_occurrences),
      fingerprint_(fingerprint),
      compiled_receipt_(std::move(compiled_receipt)) {}

const std::string &DistributedLayerPlan::circuit_fingerprint() const noexcept {
  return circuit_fingerprint_;
}

std::size_t DistributedLayerPlan::layer_ordinal() const noexcept {
  return layer_ordinal_;
}

std::uint64_t DistributedLayerPlan::source_generation() const noexcept {
  return source_generation_;
}

std::uint64_t DistributedLayerPlan::partition_fingerprint() const noexcept {
  return partition_fingerprint_;
}

std::uint64_t DistributedLayerPlan::fingerprint() const noexcept {
  return fingerprint_;
}

const std::vector<DistributedExecutionWave> &DistributedLayerPlan::waves()
    const noexcept {
  return waves_;
}

const runner::RetentionPolicy &DistributedLayerPlan::retention_policy()
    const noexcept {
  return retention_policy_;
}

const runner::NormSchedule &DistributedLayerPlan::norm_schedule()
    const noexcept {
  return norm_schedule_;
}

std::size_t DistributedLayerPlan::max_cross_block_occurrences()
    const noexcept {
  return max_cross_block_occurrences_;
}

const CompiledLayerReceipt &DistributedLayerPlan::compiled_receipt()
    const noexcept {
  return compiled_receipt_;
}

std::size_t DistributedLayerPlan::task_count() const noexcept {
  return canonical_tasks_.size();
}

const DistributedPlannedTask &DistributedLayerPlan::TaskInCanonicalOrder(
    std::size_t occurrence_ordinal) const {
  if (occurrence_ordinal >= canonical_tasks_.size()) {
    throw std::out_of_range("distributed layer task ordinal is out of range");
  }
  return canonical_tasks_[occurrence_ordinal];
}

}  // namespace sam::distributed
