#ifndef SAM_DISTRIBUTED_FACTOR_COMPLETED_JOURNAL_VERIFICATION_H_
#define SAM_DISTRIBUTED_FACTOR_COMPLETED_JOURNAL_VERIFICATION_H_
#include "distributed/factor_checkpoint_inspection.h"
#include "distributed/distributed_layer_plan.h"
#include "distributed/dynamic_partition_program.h"
#include <optional>
namespace sam::distributed {
// Borrowed, externally authenticated run inputs. The configuration fingerprint
// must come from the original run/manifest, never from the journal being checked.
// These diagnostics do not confer execution, normalization or resume authority.
struct FactorCompletedJournalExpectation final {
  const CircuitIR& circuit;
  const std::vector<CompiledLayerReceipt>& compiled;
  const runner::RetentionPolicy& retention;
  const runner::NormSchedule& norm_schedule;
  std::uint64_t scientific_configuration_fingerprint;
  std::uint64_t run_configuration_fingerprint;
  // Original publication request identities, supplied by its receipt/manifest.
  // They are not identities of the new destination path used by a copied file.
  std::uint64_t checkpoint_request_identity;
  std::uint64_t journal_request_identity;
  bool verify_after_normalization=true;
  bool local_gate_flush=false;
  const DynamicPartitionSchedule* dynamic_schedule=nullptr;
};
struct FactorJournalNormDiagnostic final {
  double squared_norm=0,imaginary_residual=0;
  std::uint64_t source_fingerprint=0,plan_fingerprint=0,generation=0;
};
struct FactorCompletedJournalDiagnostic final {
  Sha256Digest journal_digest{};
  std::size_t completed_layers=0,regroup_count=0,flush_count=0,split_count=0;
  std::size_t committed_waves=0,numerical_executions=0;
  std::size_t tolerance_miss_count=0,rank_cap_hit_count=0;
  FactorJournalNormDiagnostic source_norm;
  double normalization_scale=0;
  std::optional<FactorJournalNormDiagnostic> verified_final_norm;
};
// Accepts SAMFCJ1 internal schema version 2 only. Version 1 lacks the
// authenticated flush-enabled flag and is rejected; the API suffix names the
// container family, not compatibility with every internal schema version.
// Sequential bounded decoding: no JSON/tensor reconstruction, no payload reads,
// no numerical tolerance decision and no SVD. The supplied checkpoint metadata
// must describe the same stable copied file the caller will consume. This
// verifies record binding and consistency, not a cryptographic signature or an
// independent calculation of the quantum state.
FactorCompletedJournalDiagnostic VerifyFactorCompletedJournalV1(
    const std::uint8_t* bytes,std::size_t byte_count,std::size_t maximum_bytes,
    const FactorCompletedJournalExpectation&,const InspectedFactorCheckpointV1&);
}
#endif
