#ifndef SAM_MEASURE_BENCH_CHECKPOINT_NORM_H_
#define SAM_MEASURE_BENCH_CHECKPOINT_NORM_H_

#include "distributed/canonical_distributed_checkpoint_v2.h"
#include <cmath>
#include <optional>
#include <string>

struct CheckpointNormResult {
  std::optional<double> value;
  const char* source="contracted";
};

// Call only after semantic header validation and authenticated payload recovery.
// These constant-size checks bind the durable observation to the recovered
// immutable generation. Storage/gauge labels are never norm authority.
inline CheckpointNormResult CheckpointNorm(
    const sam::distributed::CanonicalDistributedCheckpointV2Header& h,
    std::uint64_t recovered_generation,const std::string& source_circuit) {
  namespace d=sam::distributed;
  if(h.generation!=recovered_generation ||
      h.identity.source_circuit_fingerprint!=source_circuit)return {};
  if(const auto* e=std::get_if<d::VerifiedNormEvidence>(&h.norm_evidence)) {
    if(e->generation!=h.generation || !e->snapshot_fingerprint || !e->arithmetic_fingerprint ||
        !std::isfinite(e->norm2) || e->norm2<=0 || !std::isfinite(e->imaginary_residual) ||
        e->imaginary_residual<0 || e->imaginary_residual>1e-11+1e-10*e->norm2)return {};
    return {e->norm2,"checkpoint-verified"};
  }
  if(const auto* e=std::get_if<d::DerivedNormalizedEvidence>(&h.norm_evidence)) {
    const auto* n=std::get_if<d::AppliedNormalizationRecord>(&h.normalization);
    if(!n || e->source_generation>=e->normalized_generation ||
        e->normalized_generation!=h.generation || !e->normalization_fingerprint ||
        n->source_generation!=e->source_generation || n->normalized_generation!=e->normalized_generation ||
        n->measured_pre_normalization_norm2!=e->measured_pre_normalization_norm2 || n->scale!=e->scale ||
        n->anchor_block_id!=e->anchor_block_id || n->normalization_fingerprint!=e->normalization_fingerprint ||
        !std::isfinite(e->measured_pre_normalization_norm2) || e->measured_pre_normalization_norm2<=0 ||
        !std::isfinite(e->scale) || e->scale<=0)return {};
    const double norm=static_cast<double>(static_cast<long double>(e->measured_pre_normalization_norm2)*
        e->scale*e->scale);
    if(!std::isfinite(norm) || norm<=0)return {};
    return {norm,"checkpoint-derived-normalization"};
  }
  return {};
}
#endif
