#ifndef SAM_LOCAL_NORM_PANEL_H_
#define SAM_LOCAL_NORM_PANEL_H_
#include "contracts/sam_types.h"
#include <vector>
namespace sam::local {
// Rank-three row-major Gamma panel, column-major bond environments. All
// scratch vectors are caller-admitted; this kernel allocates no tensor buffers.
void ContractNormPanel(const std::vector<Complex>& panel,std::size_t left,std::size_t right,
    std::size_t physical_count,const std::vector<Complex>& environment,bool first_panel,
    std::vector<Complex>* next,std::vector<Complex>* x,std::vector<Complex>* y,
    std::vector<Complex>* x2,std::vector<Complex>* y2);
// Sum_p bra_p^H E ket_p. Separate local panels permit exact operator
// insertions in norm/measurement contractions without forming a merged tensor.
// Both panels use the same physical order; scratch/output are disjoint and
// caller-admitted, with the same four work buffers as ContractNormPanel.
void ContractBilinearNormPanel(const std::vector<Complex>& bra,const std::vector<Complex>& ket,
    std::size_t left,std::size_t right,std::size_t physical_count,
    const std::vector<Complex>& environment,bool first_panel,
    std::vector<Complex>* next,std::vector<Complex>* x,std::vector<Complex>* y,
    std::vector<Complex>* x2,std::vector<Complex>* y2);
void ApplyNormSchmidtWeights(const std::vector<double>* lambda,std::size_t right,std::vector<Complex>* next);
}
#endif
