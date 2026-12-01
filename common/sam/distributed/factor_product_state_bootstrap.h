#ifndef SAM_DISTRIBUTED_FACTOR_PRODUCT_STATE_BOOTSTRAP_H_
#define SAM_DISTRIBUTED_FACTOR_PRODUCT_STATE_BOOTSTRAP_H_
#include "distributed/factor_mps_transaction.h"
#include "distributed/distributed_product_state_bootstrap.h"
namespace sam::distributed {
// Explicit initial logical authority and exact ordered physical leaf refinement.
// placement block IDs name leaves. Only 2^leaf-width is ever computed; logical
// products are never allocated. The initial physical bit convention is canonical.
DistributedFactorBlockMps BuildFactorProductState(const CircuitIR&,
    const DistributedPartitionIdentityInput& logical_authority,
    const std::vector<StorageFactorInput>& refinement,
    const DistributedProductStateBootstrapPlan& leaf_placement,std::size_t runtime_rank,
    CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&,
    FactorStateLimits limits={});
// Explicit physical layout, indexed by refinement order then original site position.
// Each map is a bijection onto the leaf's physical bits. Original logical/site
// authority and shard owners are preserved; initial coefficients are generated
// directly in the requested physical layout without tensor redistribution.
DistributedFactorBlockMps BuildFactorProductState(const CircuitIR&,
    const DistributedPartitionIdentityInput& logical_authority,
    const std::vector<StorageFactorInput>& refinement,
    const std::vector<std::vector<std::size_t>>& local_site_to_physical_bit,
    const DistributedProductStateBootstrapPlan& leaf_placement,std::size_t runtime_rank,
    CollectiveTransport&,const std::shared_ptr<sam::local::MemoryLedger>&,
    FactorStateLimits limits={});
}
#endif
