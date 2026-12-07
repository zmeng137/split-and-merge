#ifndef SAM_PLATFORM_SCALAPACK_ZN_GROUPED_GATES_H_
#define SAM_PLATFORM_SCALAPACK_ZN_GROUPED_GATES_H_
#include "symmetry/distributed/scalapack_zn_gates.h"
#include "symmetry/distributed/scalapack_zn_tensor.h"
#include "symmetry/zn_column_product.h"

namespace sam::platform {
NativeZnTensor InitializeScalapackZnGroupedSite(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnColumnProduct&,double theta,std::size_t tile);
std::vector<std::vector<double>> ZnGroupedTotalZWeights(const symmetry::ZnColumnBasis&,
    const symmetry::ZnColumnProduct&);
// Axis numbers follow the site's current column order. Each RX rotates every
// row on one axis. Equal ZZ axes select a vertical ring, distinct axes select
// all horizontal bonds between those columns. Inputs retain their values.
NativeZnGateMatrices ApplyScalapackZnGroupedRX(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnColumnProduct&,const NativeZnTensor&,
    std::size_t axis,double angle,NativeZnGateOptions={});
NativeZnGateMatrices ApplyScalapackZnGroupedZZ(const ScalapackNativeGemm&,
    const symmetry::ZnColumnBasis&,const symmetry::ZnColumnProduct&,const NativeZnTensor&,
    std::size_t first_axis,std::size_t second_axis,double angle,NativeZnGateOptions={});
} // namespace sam::platform
#endif
