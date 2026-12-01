#ifndef SAM_LINGSHENG_PARALLEL_REGROUP_H_
#define SAM_LINGSHENG_PARALLEL_REGROUP_H_
#include "sam_lingsheng/group_execution.h"
#include "distributed/persistent_regroup_operations.h"

namespace sam::lingsheng {
/** Logical chain IDs, independent of completion order. Zero means no kernel. */
struct RegroupTransitionAssignment {
  std::vector<std::size_t> source_partition, target_partition;
  std::uint64_t split_stage_id = 0, merge_stage_id = 0;
  std::vector<std::uint64_t> source_task_ids, target_task_ids;
  std::vector<std::uint64_t> target_storage_ids;
};

/** Owns frozen planning values; borrows MPI world until destruction. */
class ParallelRegroupExecutor final
    : public distributed::PersistentRegroupTaskExecutor {
 public:
  ParallelRegroupExecutor(
      ResourcePlan, std::vector<RegroupTransitionAssignment>, MPI_Comm,
      const resource::ResourceInventory&, const resource::ExclusiveRankQuota&,
      std::shared_ptr<GroupBackendBuilder>);
  std::uint64_t fingerprint() const noexcept override;
  const char* backend_identity() const noexcept override;
  distributed::PersistentRegroupTaskResults Execute(
      const distributed::DistributedBlockMps&,
      const distributed::MaterializedColumnPartition&,
      const local::RegroupingPlan&,
      const distributed::CollectiveReplicatedRegroupOptions&,
      distributed::CollectiveTransport&,
      const std::shared_ptr<local::MemoryLedger>&,
      benchmark::PerformanceProfileRecorder*) override;
 private:
  const ResourcePlan plan_;
  const std::vector<RegroupTransitionAssignment> transitions_;
  MPI_Comm world_;
  const resource::ResourceInventory inventory_;
  const resource::ExclusiveRankQuota quota_;
  const std::shared_ptr<GroupBackendBuilder> builder_;
  std::uint64_t fingerprint_ = 1;
};
}  // namespace sam::lingsheng
#endif
