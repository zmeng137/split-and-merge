#ifndef SAM_LOCAL_ZN_PHYSICAL_FRAME_BLAS_H_
#define SAM_LOCAL_ZN_PHYSICAL_FRAME_BLAS_H_

#include "symmetry/zn_column_basis.h"

// Same ordinary LP64 BLAS ABI used by the native tensor/moment paths.
extern "C" void zgemm_(const char*,const char*,const int*,const int*,const int*,
    const sam::symmetry::ZnComplex*,const sam::symmetry::ZnComplex*,const int*,
    const sam::symmetry::ZnComplex*,const int*,const sam::symmetry::ZnComplex*,
    sam::symmetry::ZnComplex*,const int*);

namespace sam::local {
struct ZnPhysicalFrameBlas {
  void operator()(int dimension,int count,const symmetry::ZnComplex* gate,
                  const symmetry::ZnComplex* input,symmetry::ZnComplex* output)const {
    // Row-major G is column-major G^T. T (not C) restores the requested gate.
    const char transpose='T',normal='N';const symmetry::ZnComplex one{1,0},zero{};
    zgemm_(&transpose,&normal,&dimension,&count,&dimension,&one,gate,&dimension,
           input,&dimension,&zero,output,&dimension);
  }
};
} // namespace sam::local
#endif
