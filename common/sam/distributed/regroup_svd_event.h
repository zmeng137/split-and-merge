#ifndef SAM_DISTRIBUTED_REGROUP_SVD_EVENT_H_
#define SAM_DISTRIBUTED_REGROUP_SVD_EVENT_H_
#include "distributed/collective_replicated_regroup.h"
#include <cstdio>
namespace sam::distributed {
struct RegroupSvdEventContext {
  std::uint64_t schedule, source_generation, process_group, source_tensor;
  std::size_t first_site, last_site, site_count, matrix_rows, matrix_columns;
  double tolerance;
  std::size_t chi_max;  // Zero denotes no configured cap.
};
// Immediate attempt evidence, not a successful layer/transaction receipt.
// One fixed-size scalar record from the participating transport root; never
// allocates, throws, transmits a spectrum, or adds a payload collective.
inline void EmitRegroupSvdEvent(const RegroupSvdEvidence& evidence,
                               const RegroupSvdEventContext& context,
                               std::size_t logical_rank,
                               std::FILE* output = stdout) noexcept {
  if(logical_rank != 0 || output == nullptr) return;
  std::fprintf(output,
      "[sam] event=regroup_svd state=uncommitted schedule=%llu "
      "source_generation=%llu process_group=%llu source_tensor=%llu "
      "first_site=%zu last_site=%zu site_count=%zu event_index=%zu "
      "matrix_rows=%zu matrix_columns=%zu full_rank=%zu retained_rank=%zu "
      "relative_discarded_weight=%.17g tolerance=%.17g chi_max=%zu "
      "tolerance_satisfied=%d hit_rank_cap=%d evidence_fingerprint=%llu\n",
      static_cast<unsigned long long>(context.schedule),
      static_cast<unsigned long long>(context.source_generation),
      static_cast<unsigned long long>(context.process_group),
      static_cast<unsigned long long>(context.source_tensor),
      context.first_site,context.last_site,context.site_count,evidence.event_index,
      context.matrix_rows,context.matrix_columns,evidence.full_rank,
      evidence.retained_rank,evidence.relative_discarded_weight,context.tolerance,
      context.chi_max,static_cast<int>(evidence.tolerance_satisfied),
      static_cast<int>(evidence.hit_rank_cap),
      static_cast<unsigned long long>(evidence.fingerprint));
  // Best-effort diagnostics: an I/O error must not alter collective protocol.
  std::fflush(output);
}
}
#endif
