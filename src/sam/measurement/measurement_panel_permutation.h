#ifndef SAM_PLATFORM_MEASUREMENT_PANEL_PERMUTATION_H_
#define SAM_PLATFORM_MEASUREMENT_PANEL_PERMUTATION_H_

#include "core/local_errors.h"
#include "linalg/memory_budget.h"
#include <algorithm>
#include <numeric>
#include <vector>

namespace sam::platform {
// Payload-free ownership plan for a physical XOR on any block-cyclic axis.
// A source may have several peers. Pack in increasing source-axis order;
// the receiver reconstructs that order from global coordinates, not wire offsets.
class MeasurementPanelPermutation {
  using S=std::size_t;
  S stride_,tile_,processes_,coordinate_,flip_,orthogonal_,local_axis_;
  std::vector<S> counts_,offsets_,send_positions_,receive_positions_;
  static S Mul(S a,S b){return local::CheckedMultiply({a,b});}
  static S Add(S a,S b){return local::CheckedAdd({a,b});}
  static void Need(bool ok){if(!ok)throw local::LocalInputError("measurement panel permutation geometry invalid");}
  S Global(S i)const noexcept{return (i/tile_*processes_+coordinate_)*tile_+i%tile_;}
  S Mapped(S i)const noexcept{const S g=Global(i);return ((g/stride_)^flip_)*stride_+g%stride_;}
 public:
  static S Count(S n,S tile,S coordinate,S processes){
    const S blocks=n/tile,tail=n%tile;
    return (blocks/processes+(coordinate<blocks%processes))*tile+(coordinate==blocks%processes?tail:0);
  }
  static S MetadataBytes(S axis,S tile,S processes,S coordinate){
    Need(axis&&tile&&processes&&coordinate<processes);
    return Add(sizeof(MeasurementPanelPermutation),Mul(Add(Mul(processes,2),Mul(Count(axis,tile,coordinate,processes),3)),sizeof(S)));
  }
  MeasurementPanelPermutation(S axis,S stride,S tile,S processes,S coordinate,S orthogonal,S flip)
      :stride_(stride),tile_(tile),processes_(processes),coordinate_(coordinate),
       flip_(flip),orthogonal_(orthogonal),local_axis_(0){
    Need(axis&&stride&&axis%stride==0&&tile&&processes&&coordinate<processes);
    const S physical=axis/stride;
    Need((physical&(physical-1))==0&&flip<physical);
    Mul(tile,processes);Mul(axis,orthogonal);
    local_axis_=Count(axis,tile,coordinate,processes);
    counts_.resize(processes);offsets_.resize(processes);
    send_positions_.resize(local_axis_);receive_positions_.resize(local_axis_);
    for(S i=0;i<local_axis_;++i)send_positions_[i]=counts_[Owner(i)]++;
    S offset=0;
    for(S peer=0;peer<processes;++peer){offsets_[peer]=offset;offset=Add(offset,Mul(counts_[peer],orthogonal));}
    Need(offset==Mul(local_axis_,orthogonal));
    std::vector<S> ordered(local_axis_);std::iota(ordered.begin(),ordered.end(),0);
    std::sort(ordered.begin(),ordered.end(),[&](S a,S b){return Mapped(a)<Mapped(b);});
    // counts_ can act as cursor and is restored below; source/destination counts
    // agree because XOR is an involution, including partial and empty tiles.
    std::fill(counts_.begin(),counts_.end(),0);
    for(S i:ordered)receive_positions_[i]=counts_[Owner(i)]++;
  }
  S Owner(S local_axis)const noexcept{return Mapped(local_axis)/tile_%processes_;}
  S SendIndex(S axis,S orthogonal)const noexcept{const S peer=Owner(axis);return offsets_[peer]+orthogonal*counts_[peer]+send_positions_[axis];}
  S ReceiveIndex(S axis,S orthogonal)const noexcept{const S peer=Owner(axis);return offsets_[peer]+orthogonal*counts_[peer]+receive_positions_[axis];}
  S peer_values(S peer)const noexcept{return counts_[peer]*orthogonal_;}
  S peer_offset(S peer)const noexcept{return offsets_[peer];}
  S values()const noexcept{return local_axis_*orthogonal_;}
  S axis_size()const noexcept{return local_axis_;}
  S orthogonal_size()const noexcept{return orthogonal_;}
  S processes()const noexcept{return processes_;}
  S coordinate()const noexcept{return coordinate_;}
  S flip()const noexcept{return flip_;}
};
}
#endif
