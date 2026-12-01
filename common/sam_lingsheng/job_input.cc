#include "sam_lingsheng/job_input.h"

#include "experiment/circuit_ir_v2_adapter.h"
#include "experiment/circuit_materializer.h"
#include "local/local_errors.h"

namespace sam::lingsheng {
namespace {
void Require(bool valid, const char* message) {
  if (!valid) throw local::LocalInputError(message);
}
bool SameBlock(const distributed::LogicalBlockRecord& a,
               const distributed::LogicalBlockRecord& b) {
  return a.block_id == b.block_id && a.physical_site_ids == b.physical_site_ids &&
         a.extents == b.extents;
}
}

void ValidatePlannedJobInput(
    const PlannedSamJob& plan, const app::SamDistributedCliCommand& command,
    const CircuitIR& circuit,
    const std::vector<distributed::DistributedPartitionBlockInput>& blocks,
    const distributed::DynamicPartitionSchedule* schedule,
    const distributed::CanonicalDistributedCheckpointV2Header* resume) {
  const auto& options = plan.job.stage6;
  Require(command.retention_kind == options.retention.kind &&
              command.maximum_bond_dimension == options.retention.maximum_bond_dimension &&
              command.truncation_tolerance == options.retention.truncation_tolerance &&
              command.memory_bytes_per_rank == options.memory_bytes_per_rank &&
              command.scheduler_allocation_limit_bytes == options.scheduler_allocation_limit_bytes &&
              command.norm_every_layers == options.norm_every_layers.value_or(0),
          "runtime controls differ from frozen job plan");
  Require(circuit.num_sites == plan.job.circuit.num_sites,
          "runtime site count differs from frozen job plan");
  if (circuit.fingerprint != plan.job.circuit.fingerprint) {
    const auto adapted = AdaptResolvedCircuitToV2(MaterializeDirectCircuitIrV2(plan.job.circuit));
    Require(circuit.fingerprint == adapted.circuit_ir.fingerprint,
            "runtime circuit differs from frozen job plan");
  }
  Require((schedule != nullptr) == plan.job.dynamic_partition_schedule.has_value(),
          "runtime partition schedule differs from frozen job plan");
  if (schedule != nullptr) {
    Require(distributed::ToCanonicalJson(*schedule, true) ==
                distributed::ToCanonicalJson(*plan.job.dynamic_partition_schedule, true),
            "runtime partition schedule differs from frozen job plan");
  }

  const bool is_resume = command.kind == app::SamDistributedCliCommandKind::kResume;
  Require(is_resume == (resume != nullptr) && is_resume == !plan.resume_blocks.empty(),
          "runtime source kind differs from frozen job plan");
  Require(is_resume || command.kind == app::SamDistributedCliCommandKind::kRun,
          "job plan supports only run or resume");
  if (is_resume) {
    Require(plan.resume_checkpoint.has_value() &&
                std::filesystem::path(command.checkpoint_path).lexically_normal() ==
                    plan.resume_checkpoint->lexically_normal(),
            "resume checkpoint path differs from frozen job plan");
    Require(resume->logical_blocks.size() == plan.resume_blocks.size() &&
                blocks.size() == plan.resume_blocks.size(),
            "resume block count differs from frozen job plan");
    for (std::size_t i = 0; i < plan.resume_blocks.size(); ++i) {
      Require(SameBlock(resume->logical_blocks[i], plan.resume_blocks[i]) &&
                  blocks[i].block_id == plan.resume_blocks[i].block_id &&
                  blocks[i].physical_site_ids == plan.resume_blocks[i].physical_site_ids,
              "resume block geometry differs from frozen job plan");
    }
    return;
  }
  Require(std::filesystem::path(command.checkpoint_root).lexically_normal() ==
              options.checkpoint_root.lexically_normal(),
          "runtime checkpoint destination differs from frozen job plan");
  const auto& expected = plan.job.partition_document.at("blocks");
  Require(blocks.size() == expected.size(), "initial partition differs from frozen job plan");
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    Require(blocks[i].block_id == expected[i].at("block_id").get<std::size_t>() &&
                blocks[i].physical_site_ids ==
                    expected[i].at("physical_site_ids").get<std::vector<std::size_t>>(),
            "initial partition differs from frozen job plan");
  }
}
}  // namespace sam::lingsheng