#ifndef SAM_DISTRIBUTED_DISTRIBUTED_LAYER_COMPILER_H_
#define SAM_DISTRIBUTED_DISTRIBUTED_LAYER_COMPILER_H_

#include "contracts/circuit_ir.h"
#include "contracts/circuit_lowering_lineage.h"
#include "distributed/distributed_block_mps.h"
#include "distributed/distributed_layer_plan.h"

#include <cstddef>
#include <cstdint>

namespace sam::distributed {
namespace detail {struct LoweredLogicalLayer;class FactorLayerCompilerAccess;class FactorGateAuthenticationAccess;class FactorRunCompilerAccess;}

/// Qualified immutable policy identities consumed while compiling a layer.
struct DistributedLayerCompilerContext final {
  std::uint64_t capability_snapshot_fingerprint;
  std::uint64_t route_policy_fingerprint;
  std::uint64_t memory_policy_fingerprint;
  std::uint64_t publication_policy_fingerprint;
  std::size_t max_cross_block_occurrences;
};

/// Sole authenticated builder for distributed Stage 5 layer tasks and waves.
class DistributedLayerCompiler final {
 public:
  static DistributedLayerPlan Compile(
      const CircuitIR &circuit, std::size_t layer_ordinal,
      const DistributedBlockMps &state,
      runner::RetentionPolicy retention_policy,
      runner::NormSchedule norm_schedule,
      const DistributedLayerCompilerContext &context,
      const CircuitLoweringLineage *lowering_lineage = nullptr);
 private:
  // These metadata-only seams retain constructor privacy and never fabricate a
  // dense state. LowerMetadata callers already authenticated circuit/lineage.
  static detail::LoweredLogicalLayer LowerMetadata(const CircuitIR&,std::size_t,
      const std::vector<DistributedPartitionBlockInput>&,std::uint64_t,std::uint64_t,
      const TransportLayerLoweringLineage*);
  static DistributedLayerPlan CompileMetadata(const CircuitIR&,std::size_t,const std::string&,
      const std::vector<DistributedPartitionBlockInput>&,std::uint64_t,std::uint64_t,
      runner::RetentionPolicy,runner::NormSchedule,const DistributedLayerCompilerContext&,
      const CircuitLoweringLineage*);
  static std::size_t MetadataStorageBytes(const DistributedLayerPlan&);
  friend class detail::FactorLayerCompilerAccess;
  friend class detail::FactorGateAuthenticationAccess;
  friend class detail::FactorRunCompilerAccess;
};

}  // namespace sam::distributed

#endif  // SAM_DISTRIBUTED_DISTRIBUTED_LAYER_COMPILER_H_
