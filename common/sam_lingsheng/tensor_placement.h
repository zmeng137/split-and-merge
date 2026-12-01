#ifndef SAM_LINGSHENG_TENSOR_PLACEMENT_H_
#define SAM_LINGSHENG_TENSOR_PLACEMENT_H_
#include "sam_lingsheng/group_execution.h"
#include "distributed/persistent_regroup_operations.h"
#include "distributed/persistent_tensor_packing.h"
#include "local/local_errors.h"
#include <array>
#include <limits>
#include "distributed/persistent_tensor_layout.h"
namespace sam::lingsheng {
/** Physical-axis staging over the complete task world-rank window.
 * Ranks without a physical tile keep empty payloads and remain members. This
 * is a compute-input layout; final storage may independently use fewer ranks.
 */
distributed::PersistentTensorLayoutV1 GroupInputLayout(
    const distributed::PersistentTensorLayoutV1&, const PlannedTask&,
    const std::string& world_group_id);
/** Metadata-only subgroup view. The source payload must outlive all readers. */
distributed::PersistentDistributedTensorView RebindTensorViewToGroup(
    const distributed::PersistentDistributedTensorView&, const ExecutionGroup&);
/** Preserve borrowed formal storage or transfer an unpublished owned lease. */
distributed::PersistentRegroupFragment RebindFragmentToGroup(
    distributed::PersistentRegroupFragment, const ExecutionGroup&,
    const std::shared_ptr<local::MemoryLedger>& = nullptr);
/** Rebind only an already redistributed, identically packed owned payload. */
distributed::PersistentDistributedTensor RebindTensorToGroup(
    distributed::PersistentDistributedTensor, const ExecutionGroup&);
/** Export subgroup metadata and local payload to world rank identities.
 * All world ranks participate; nonmembers contribute no tensor payload.
 */
distributed::PersistentDistributedTensor ExportGroupTensor(
    std::optional<distributed::PersistentDistributedTensor>&, const ExecutionGroup&,
    const std::string& world_group_id, MPI_Comm, distributed::CollectiveTransport&,
    const std::shared_ptr<local::MemoryLedger>&, std::uint64_t event);
struct GroupMergeMatrixInput final {
  std::shared_ptr<const distributed::PersistentTensorLayoutV1> layout;
  std::shared_ptr<const distributed::MatrixViewPlanV1> view;
};
GroupMergeMatrixInput BuildGroupMergeMatrixInput(
    const distributed::PersistentTensorLayoutV1&,const PlannedTask&,
    const std::string& world_group_id,bool left_operand);
/** Export only matrix metadata; every payload remains on its physical owner. */
distributed::PersistentRegroupFragment ExportGroupFragment(
    std::optional<distributed::PersistentRegroupFragment>&,const ExecutionGroup&,
    const std::string&,MPI_Comm,distributed::CollectiveTransport&,
    const std::shared_ptr<local::MemoryLedger>&,std::uint64_t);
/** Exact final physical-axis placement with actual bonds bounded by the plan. */
distributed::PersistentTensorLayoutV1 PlannedStorageLayout(
    const distributed::PersistentTensorLayoutV1&, const ResourcePlan&,
    std::uint64_t storage_id, const std::string& world_group_id);
/** Bounded metadata transfer from the actual (possibly nonzero) group root. */
void BroadcastWords(std::vector<std::uint64_t>*, std::size_t root, MPI_Comm,
                    distributed::CollectiveTransport&, std::uint64_t event);
/** Fixed-schema metadata needs no length broadcast or dynamic allocation.
 * Keep both preparation agreements in the same order as dynamic metadata.
 */
template <std::size_t N>
void BroadcastWords(std::array<std::uint64_t,N>* words,std::size_t root,MPI_Comm comm,
                    distributed::CollectiveTransport& world,std::uint64_t event) {
  static_assert(N<=static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "fixed metadata exceeds MPI count range");
  AgreeGroupPhase(world,event,40,[&] {
    if(root>=world.logical_size())
      throw local::LocalInputError("export root is not in MPI world");
  });
  AgreeGroupPhase(world,event,41,[&] {
    if(words==nullptr) throw local::LocalInputError("missing fixed metadata buffer");
  });
  if(MPI_Bcast(words->data(),static_cast<int>(N),MPI_UINT64_T,
               static_cast<int>(root),comm)!=MPI_SUCCESS)
    throw local::InternalFault("export metadata broadcast failed");
}
}  // namespace sam::lingsheng
#endif
