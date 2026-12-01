#ifndef SAM_SYMMETRY_ZN_PHYSICAL_FRAME_BATCH_H_
#define SAM_SYMMETRY_ZN_PHYSICAL_FRAME_BATCH_H_

#include "symmetry/zn_column_basis.h"
#include "local/local_errors.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>

namespace sam::symmetry {

// One row-major physical gate acts on contiguous column-major frames. Scratch
// is independent of frame count and external bonds. Construct this workspace
// after ledger admission, before modifying any frames. No MPI or thread-policy
// changes occur here; dispatch runs under the caller's existing BLAS policy.
class ZnPhysicalFrameBatch {
 public:
  static constexpr std::size_t kTargetPanelElements=4096;
  static std::size_t WorkspaceElements(std::size_t maximum_dimension) {
    if(!maximum_dimension)throw local::LocalInputError("Zn frame batch dimension is zero");
    if(maximum_dimension>INT_MAX ||
       maximum_dimension>std::numeric_limits<std::size_t>::max()/(2*sizeof(ZnComplex)))
      throw local::ResourceLimit("Zn frame batch scratch dimension exceeds LP64/storage bound");
    return 2*std::max(kTargetPanelElements,maximum_dimension);
  }
  explicit ZnPhysicalFrameBatch(std::size_t maximum_dimension)
      :maximum_dimension_(maximum_dimension),scratch_(WorkspaceElements(maximum_dimension)) {
    if(scratch_.capacity()!=scratch_.size())
      throw local::ResourceLimit("Zn frame batch allocation exceeds admitted scratch");
  }
  std::size_t workspace_elements()const{return scratch_.size();}
  std::size_t panel_frames(std::size_t dimension)const {
    if(!dimension || dimension>maximum_dimension_)
      throw local::LocalInputError("Zn frame batch dimension exceeds admitted maximum");
    return std::min<std::size_t>(INT_MAX,scratch_.size()/2/dimension);
  }
  // decode/encode copy between native packed complex structs and std::complex
  // without relying on aliasing. dispatch(d,n,G,X,Y) must compute Y=G*X with
  // row-major G and column-major d-by-n X/Y (ordinary BLAS uses T,N).
  // Nonfinite input/output fails before publishing the affected panel. Caller
  // owns private output and must discard it if any later panel fails.
  template<class Packed,class Decode,class Encode,class Dispatch>
  std::size_t Apply(const ZnDenseMatrix& gate,std::size_t count,Packed* packed,
                    Decode decode,Encode encode,Dispatch dispatch) {
    const auto d=gate.rows,capacity=panel_frames(d);
    if(gate.columns!=d || d>std::numeric_limits<std::size_t>::max()/d || gate.values.size()!=d*d)
      throw local::LocalInputError("Zn frame batch gate shape differs");
    if(count>std::numeric_limits<std::size_t>::max()/d)
      throw local::ResourceLimit("Zn frame batch payload size overflows");
    if(count&&!packed)throw local::LocalInputError("Zn frame batch payload is null");
    if(!count)return 0;
    for(const auto z:gate.values)if(!Finite(z))
      throw local::NumericalFailure("Zn frame batch gate is nonfinite");
    auto* const input=scratch_.data();auto* const output=input+scratch_.size()/2;
    std::size_t calls=0;
    for(std::size_t first=0;first<count;){
      const auto n=std::min(count-first,capacity),elements=d*n;
      for(std::size_t j=0;j<elements;++j){const auto z=decode(packed[d*first+j]);
        if(!Finite(z))throw local::NumericalFailure("Zn frame batch input is incomplete/nonfinite");
        input[j]=z;
      }
      dispatch(static_cast<int>(d),static_cast<int>(n),gate.values.data(),input,output);++calls;
      for(std::size_t j=0;j<elements;++j)if(!Finite(output[j]))
        throw local::NumericalFailure("Zn frame batch BLAS result is nonfinite");
      for(std::size_t j=0;j<elements;++j)packed[d*first+j]=encode(output[j]);
      first+=n;
    }
    return calls;
  }
 private:
  static bool Finite(ZnComplex z){return std::isfinite(z.real())&&std::isfinite(z.imag());}
  std::size_t maximum_dimension_;
  ZnVector scratch_;
};
} // namespace sam::symmetry
#endif
