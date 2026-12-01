#ifndef SAM_PLATFORM_NATIVE_MEASUREMENT_PANEL_H_
#define SAM_PLATFORM_NATIVE_MEASUREMENT_PANEL_H_
#include "distributed/distributed_native_storage.h"
#include "local/local_errors.h"
#include <algorithm>
#include <limits>
#include <numeric>

namespace sam::platform {
struct NativeMeasurementPanelEntry {
  std::size_t local_ordinal, canonical_index;
};
// Metadata-only physical window in native compact column-major read order.
// Physical tensor digits are powers of two; the two bond digits are arbitrary.
// No tensor values, global offset array, or per-panel sort is involved.
class NativeMeasurementPanelPlan {
  using S=std::size_t;
  struct Digit {
    S extent,first,end,stride,canonical_stride;
    S minimum_suffix=0,selected_suffix=1;
    bool full_suffix=true;
  };
  struct Dimension {
    std::vector<Digit> digits;
    S extent=1,tile=1,grid=1,coordinate=0,cycle=1;

    S OwnedBefore(S bound) const noexcept {
      const S blocks=bound/tile,tail=blocks%grid;
      return (blocks/grid+(coordinate<tail?1:0))*tile+
          (coordinate==tail?bound%tile:0);
    }
    // Number of constrained digit tuples below a global matrix coordinate.
    S AllowedBefore(S bound) const noexcept {
      if(bound>=extent) {
        if(digits.empty())return 1;
        return (digits[0].end-digits[0].first)*digits[0].selected_suffix;
      }
      S result=0;
      for(const auto& d:digits) {
        const S value=bound/d.stride%d.extent;
        const S less=value<=d.first?0:std::min(value,d.end)-d.first;
        result+=less*d.selected_suffix;
        if(value<d.first||value>=d.end)return result;
      }
      return result;
    }
    S CountSuffix(S at,S prefix) const {
      if(at==digits.size())return OwnedBefore(prefix+1)-OwnedBefore(prefix);
      const auto& d=digits[at];
      if(d.full_suffix)return OwnedBefore(prefix+d.extent*d.stride)-OwnedBefore(prefix);
      // Adjacent unrestricted digits form one interval. Combining them before
      // the period calculation avoids recursively enumerating a long run of
      // physical bits, especially when the process grid has an odd extent.
      S next_at=at+1,first=d.first,end=d.end,stride=d.stride;
      while(next_at<digits.size()&&digits[next_at].first==0&&
            digits[next_at].end==digits[next_at].extent) {
        first*=digits[next_at].extent;end*=digits[next_at].extent;
        stride=digits[next_at].stride;++next_at;
      }
      // Ownership repeats after grid*tile. Equal prefix residues have equal
      // suffix counts, so a huge free bond requires at most one residue cycle.
      const S period=cycle/std::gcd(cycle,stride),count=end-first;
      const S iterations=std::min(count,period),repeats=count/period,tail=count%period;
      S result=0;
      for(S i=0;i<iterations;++i) {
        const S next=(prefix+(first+i)*stride)%cycle;
        result+=CountSuffix(next_at,next)*(repeats+(i<tail?1:0));
      }
      return result;
    }
    S Count() const {
      if(cycle!=0&&cycle<extent)return CountSuffix(0,0);
      // A cycle covering the matrix (including overflowing grid*tile) gives
      // each owner at most one tile, counted by digit-prefix arithmetic.
      if(coordinate>std::numeric_limits<S>::max()/tile)return 0;
      const S first=coordinate*tile;
      if(first>=extent)return 0;
      const S end=first+std::min(tile,extent-first);
      return AllowedBefore(end)-AllowedBefore(first);
    }
    // Round directly to the next constrained digit tuple, carrying across
    // forbidden digit intervals. This skips gaps rather than scanning them.
    bool ConstrainedAtOrAfter(S candidate,S& result) const noexcept {
      if(candidate>=extent)return false;
      for(S a=0;a<digits.size();++a) {
        const auto& d=digits[a];const S value=candidate/d.stride%d.extent;
        if(value<d.first) {
          result=candidate/(d.stride*d.extent)*(d.stride*d.extent)+d.first*d.stride+d.minimum_suffix;
          return true;
        }
        if(value>=d.end) {
          while(a>0) {
            const auto& prior=digits[--a];const S old=candidate/prior.stride%prior.extent;
            if(old+1<prior.end) {
              result=candidate/(prior.stride*prior.extent)*(prior.stride*prior.extent)+
                  (old+1)*prior.stride+prior.minimum_suffix;
              return true;
            }
          }
          return false;
        }
      }
      result=candidate;return true;
    }
    bool Next(S candidate,S& result) const noexcept {
      while(ConstrainedAtOrAfter(candidate,result)) {
        const S block=result/tile,owner=block%grid;
        if(owner==coordinate)return true;
        const S delta=coordinate>owner?coordinate-owner:grid-owner+coordinate;
        const S last_block=(extent-1)/tile;
        if(delta>last_block-block)return false;
        candidate=(block+delta)*tile;
      }
      return false;
    }
    S LocalOrdinal(S global) const noexcept {return global/tile/grid*tile+global%tile;}
    S CanonicalContribution(S global) const noexcept {
      S result=0;
      for(const auto& d:digits)result+=(global/d.stride%d.extent)*d.canonical_stride;
      return result;
    }
  };
  Dimension rows_,columns_;
  S local_rows_=0,values_=0;

  static S Mul(S a,S b){return local::CheckedMultiply({a,b});}
  static void Need(bool value,const char* message){if(!value)throw local::LocalInputError(message);}
  static bool PowerOfTwo(S value) noexcept{return value!=0&&(value&(value-1))==0;}
  static Dimension BuildDimension(const distributed::DistributedNativeBlockMetadata& m,
      const std::vector<S>& axes,S coordinate,S grid,S start,S count) {
    Dimension result;result.tile=m.tile;result.grid=grid;result.coordinate=coordinate;
    result.cycle=grid>std::numeric_limits<S>::max()/m.tile?0:grid*m.tile;
    result.digits.reserve(axes.size());
    for(auto axis:axes)result.extent=Mul(result.extent,m.tensor_extents[axis]);
    S stride=result.extent;
    for(auto axis:axes) {
      const S extent=m.tensor_extents[axis];stride/=extent;
      S canonical_stride=1;
      for(S a=axis+1;a<m.tensor_extents.size();++a)canonical_stride=Mul(canonical_stride,m.tensor_extents[a]);
      S first=0,end=extent;
      if(axis>0&&axis+1<m.tensor_extents.size()) {
        const S physical_stride=canonical_stride/m.canonical_shape[2];
        if(count<Mul(physical_stride,extent)) {
          first=start/physical_stride%extent;
          end=first+(count>=physical_stride?count/physical_stride:1);
        }
      }
      result.digits.push_back({extent,first,end,stride,canonical_stride});
    }
    S minimum=0,selected=1;bool full=true;
    for(S a=result.digits.size();a-->0;) {
      auto& d=result.digits[a];d.minimum_suffix=minimum;d.selected_suffix=selected;
      full=full&&d.first==0&&d.end==d.extent;d.full_suffix=full;
      minimum=local::CheckedAdd({minimum,Mul(d.first,d.stride)});
      selected=Mul(selected,d.end-d.first);
    }
    return result;
  }
 public:
  // Charge before construction. Cursor is allocation-free; this includes its
  // borrowed plan's two axis arrays and the plan object itself.
  static S MetadataBytes(const distributed::DistributedNativeBlockMetadata& m) {
    return local::CheckedAdd({sizeof(NativeMeasurementPanelPlan),
        Mul(local::CheckedAdd({m.row_axes.size(),m.column_axes.size()}),sizeof(Digit))});
  }
  NativeMeasurementPanelPlan(const distributed::DistributedNativeBlockMetadata& m,
                            S world_rank,S physical_start,S physical_count) {
    const S axes=m.tensor_extents.size();
    Need(axes>=2&&m.canonical_shape[0]>0&&m.canonical_shape[1]>0&&m.canonical_shape[2]>0,
         "native measurement panel shape is invalid");
    Need(m.tile>0&&m.process_grid[0]>0&&m.process_grid[1]>0,"native measurement panel grid or tile is zero");
    Need(m.world_rank_by_grid_slot.size()==Mul(m.process_grid[0],m.process_grid[1]),"native measurement panel owner grid differs");
    for(S i=0;i<m.world_rank_by_grid_slot.size();++i)
      Need(std::find(m.world_rank_by_grid_slot.begin(),m.world_rank_by_grid_slot.begin()+i,m.world_rank_by_grid_slot[i])==m.world_rank_by_grid_slot.begin()+i,
           "native measurement panel owner map repeats a rank");
    Need(local::CheckedAdd({m.row_axes.size(),m.column_axes.size()})==axes,"native measurement panel axes omit a digit");
    for(const auto* order:{&m.row_axes,&m.column_axes})for(auto axis:*order)
      Need(axis<axes&&std::count(m.row_axes.begin(),m.row_axes.end(),axis)+std::count(m.column_axes.begin(),m.column_axes.end(),axis)==1,
           "native measurement panel axes are not a permutation");
    S physical=1,total=1;
    for(S a=0;a<axes;++a) {
      Need(m.tensor_extents[a]>0,"native measurement panel tensor extent is zero");
      total=Mul(total,m.tensor_extents[a]);
      if(a>0&&a+1<axes) {
        Need(PowerOfTwo(m.tensor_extents[a]),"native measurement panel physical digits must be powers of two");
        physical=Mul(physical,m.tensor_extents[a]);
      }
    }
    Need(m.tensor_extents.front()==m.canonical_shape[0]&&m.tensor_extents.back()==m.canonical_shape[2]&&physical==m.canonical_shape[1],
         "native measurement panel canonical shape differs from tensor digits");
    Need(total==Mul(Mul(m.canonical_shape[0],physical),m.canonical_shape[2]),"native measurement panel total extent differs");
    Need(PowerOfTwo(physical_count)&&physical_count<=physical&&physical_start<=physical-physical_count&&physical_start%physical_count==0,
         "native measurement physical panel must be aligned and in bounds");
    const auto owner=std::find(m.world_rank_by_grid_slot.begin(),m.world_rank_by_grid_slot.end(),world_rank);
    if(owner==m.world_rank_by_grid_slot.end())return;
    const S slot=owner-m.world_rank_by_grid_slot.begin();
    rows_=BuildDimension(m,m.row_axes,slot/m.process_grid[1],m.process_grid[0],physical_start,physical_count);
    columns_=BuildDimension(m,m.column_axes,slot%m.process_grid[1],m.process_grid[1],physical_start,physical_count);
    local_rows_=rows_.OwnedBefore(rows_.extent);
    values_=Mul(rows_.Count(),columns_.Count());
  }
  NativeMeasurementPanelPlan(const NativeMeasurementPanelPlan&)=delete;
  NativeMeasurementPanelPlan& operator=(const NativeMeasurementPanelPlan&)=delete;
  NativeMeasurementPanelPlan(NativeMeasurementPanelPlan&&) noexcept=default;
  NativeMeasurementPanelPlan& operator=(NativeMeasurementPanelPlan&&) noexcept=default;
  S local_value_count() const noexcept { return values_; }
  S metadata_bytes() const noexcept { return sizeof(*this)+(rows_.digits.capacity()+columns_.digits.capacity())*sizeof(Digit); }
  // Cursor borrows this plan. Moving/destroying the plan invalidates cursors.
  class Cursor {
    friend class NativeMeasurementPanelPlan;
    const NativeMeasurementPanelPlan* plan_;
    S row_=0,column_=0,remaining_=0;
    bool started_=false;
    explicit Cursor(const NativeMeasurementPanelPlan* plan) noexcept:plan_(plan),remaining_(plan->values_){}
   public:
    bool Next(NativeMeasurementPanelEntry& entry) noexcept {
      if(remaining_==0)return false;
      if(!started_) {
        if(!plan_->columns_.Next(0,column_)||!plan_->rows_.Next(0,row_)){remaining_=0;return false;}
        started_=true;
      } else if(!plan_->rows_.Next(row_+1,row_)) {
        if(!plan_->columns_.Next(column_+1,column_)||!plan_->rows_.Next(0,row_)){remaining_=0;return false;}
      }
      entry={plan_->columns_.LocalOrdinal(column_)*plan_->local_rows_+plan_->rows_.LocalOrdinal(row_),
             plan_->rows_.CanonicalContribution(row_)+plan_->columns_.CanonicalContribution(column_)};
      --remaining_;return true;
    }
  };
  Cursor MakeCursor() const noexcept { return Cursor(this); }
};
}
#endif
