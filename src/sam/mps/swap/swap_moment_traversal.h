#ifndef SAM_PLATFORM_SWAP_MOMENT_TRAVERSAL_H_
#define SAM_PLATFORM_SWAP_MOMENT_TRAVERSAL_H_
#include "mps/native/mpi_native_tensor_runtime.h"
#include <cmath>
namespace sam::platform::native_runtime {
// One block lifetime, no cross-state cache. Fixed physical coordinates leave
// only the two bond axes free. Enumerate their row/column coordinates separately
// and form the owned Cartesian product, without scanning tensor payloads.
class MomentPanelTraversal {
  struct Coordinate {S local,left,right;};
 public:
  MomentPanelTraversal(const Block& source,S panel,const std::shared_ptr<local::MemoryLedger>& ledger)
      :source_(source),local_(source.group->gemm?source.group->gemm->LocalLayout(source.tensor.matrix.global_shape,source.tensor.matrix.tile):ScalapackLocalMatrixLayout{}) {
    const auto& layout=source.tensor.layout;NativeTensorMatrixShape(layout);
    left_=layout.extents.front();right_=layout.extents.back();last_=layout.extents.size()-1;
    for(S d=0;d<2;++d){S stride=1;const auto& axes=d?layout.column_axes:layout.row_axes;
      for(S i=axes.size();i-->0;){strides_[axes[i]][d]=stride;stride=Mul(stride,layout.extents[axes[i]]);}}
    if(!source.group->gemm)return;
    const S rows=Mul(strides_[0][0]?left_:1,strides_[last_][0]?right_:1);
    const S cols=Mul(strides_[0][1]?left_:1,strides_[last_][1]?right_:1);
    const S selected=std::min(local_.local_elements,Mul(Mul(panel,left_),right_));
    memory_.emplace(ledger->ReserveWorkspace(Add(Mul(Add(rows,cols),sizeof(Coordinate)),Mul(selected,sizeof(Entry)))));
    coordinates_[0].reserve(rows);coordinates_[1].reserve(cols);entries_.reserve(selected);
    Require(coordinates_[0].capacity()<=rows&&coordinates_[1].capacity()<=cols&&entries_.capacity()<=selected,"moment traversal capacity exceeds admission");
  }
  const std::vector<Entry>& Select(S first,S p,bool reverse,S& candidates,S& reads) {
    entries_.clear();if(!source_.group->gemm)return entries_;
    const auto tile=source_.tensor.layout.tile;const auto grid=source_.group->grid;
    for(S physical=first;physical<Add(first,p);++physical){std::array<S,2> base{};S bits=physical;
      for(S a=last_;a-->1;){const S bit=bits&1;bits>>=1;for(S d=0;d<2;++d)base[d]+=bit*strides_[a][d];}
      for(S d=0;d<2;++d){auto& selected=coordinates_[d];selected.clear();
        const S nl=strides_[0][d]?left_:1,nr=strides_[last_][d]?right_:1;
        const S process=d?local_.process_column:local_.process_row;
        candidates=Add(candidates,Mul(nl,nr));
        for(S l=0;l<nl;++l)for(S r=0;r<nr;++r){const S global=base[d]+l*strides_[0][d]+r*strides_[last_][d];
          if(global/tile%grid[d]==process)selected.push_back({global/(tile*grid[d])*tile+global%tile,l,r});}
      }
      const S count=Mul(coordinates_[0].size(),coordinates_[1].size()),begin=entries_.size();
      entries_.resize(Add(begin,count));int finite=1;
      [[maybe_unused]] const int threads=Int(std::max<S>(1,source_.group->threads));
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if(count>=16384&&threads>1) reduction(&:finite)
#endif
      for(S at=0;at<count;++at){const auto& row=coordinates_[0][at%coordinates_[0].size()];const auto& col=coordinates_[1][at/coordinates_[0].size()];
        const S l=row.left+col.left,r=row.right+col.right;
        const S in=reverse?right_:left_,out=reverse?left_:right_;
        const S target=((physical-first)*in+(reverse?r:l))*out+(reverse?l:r);
        // Select exactly once; cached entries are reused by the route's local
        // decision and frames. No caller may mutate the immutable source.
        const auto z=ReadNative(source_,local_,col.local*local_.local_rows+row.local).value;
        if(!std::isfinite(z.real)||!std::isfinite(z.imag))finite=0;
        entries_[begin+at]={target,z};
      }
      Require(finite,"swap moment source nonfinite");reads=Add(reads,count);
    }
    return entries_;
  }
 private:
  const Block& source_;ScalapackLocalMatrixLayout local_{};S left_=0,right_=0,last_=0;
  std::array<std::array<S,2>,64> strides_{};
  std::optional<local::MemoryReservation> memory_;
  std::array<std::vector<Coordinate>,2> coordinates_;std::vector<Entry> entries_;
};
}
#endif
