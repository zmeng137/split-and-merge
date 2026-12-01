#ifndef SAM_SYMMETRY_ZN_COLUMN_PRODUCT_H_
#define SAM_SYMMETRY_ZN_COLUMN_PRODUCT_H_

#include "symmetry/zn_tensor_layout.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace sam::symmetry {
struct ZnColumnIndex { std::size_t charge{}, index{}; };

// Ordered column Fourier coordinates, grouped by their sum mod n. At each
// fusion the previous charge is the major segment and its index varies fastest.
// The tables grow with order^2, independent of the physical dimension.
class ZnColumnProduct {
  using S = std::size_t;
  static constexpr S max_order = ZnColumnBasis::kMaxRows;
 public:
  using Coordinates = std::array<ZnColumnIndex,3>;
  ZnColumnProduct(const ZnChargeSpace& one,S width):width_(width),space_(one) {
    if (!width || width>3 || one.order()>max_order) throw std::invalid_argument("invalid Zn column product");
    const S n=one.order();
    for(S q=0;q<n;++q) dims_[0][q]=one.multiplicity(q);
    for(S level=1;level<width;++level){
      std::vector<S> dims(n);
      for(S q=0;q<n;++q) {
        auto& prefix=offset_[level-1][q];
        for(S prev=0;prev<n;++prev) {
          const S count=dims_[0][(q+n-prev)%n], left=dims_[level-1][prev];
          if(left && count>(std::numeric_limits<S>::max()-prefix[prev])/left)
            throw std::overflow_error("Zn product multiplicity overflow");
          prefix[prev+1]=prefix[prev]+left*count;
        }
        dims_[level][q]=dims[q]=prefix[n];
      }
      space_=ZnChargeSpace(std::move(dims));
    }
  }
  S width() const {return width_;}
  const ZnChargeSpace& space() const {return space_;}
  S column_multiplicity(S q) const {
    if(q>=space_.order())throw std::out_of_range("Zn physical column charge");
    return dims_[0][q];
  }
  ZnColumnIndex encode(const Coordinates& sites) const {
    const S n=space_.order();
    ZnColumnIndex merged=sites[0];
    for(S i=0;i<width_;++i) {
      const auto next=sites[i];
      if(next.charge>=n || next.index>=dims_[0][next.charge]) throw std::out_of_range("Zn physical column coordinate");
      if(i) {
        const S charge=(merged.charge+next.charge)%n;
        merged={charge,offset_[i-1][charge][merged.charge]+merged.index+dims_[i-1][merged.charge]*next.index};
      }
    }
    return merged;
  }
  Coordinates decode(S charge,S index) const {
    Coordinates sites{};
    const S n=space_.order();
    if(charge>=n || index>=dims_[width_-1][charge]) throw std::out_of_range("Zn grouped physical coordinate");
    for(S i=width_-1;i>0;--i) {
      const auto& prefix=offset_[i-1][charge];
      const S prev=std::upper_bound(prefix.begin(),prefix.begin()+n+1,index)-prefix.begin()-1;
      index-=prefix[prev];
      const S left=dims_[i-1][prev];
      sites[i]={(charge+n-prev)%n,index/left};
      index%=left;charge=prev;
    }
    sites[0]={charge,index};return sites;
  }
 private:
  S width_;
  ZnChargeSpace space_;
  std::array<std::array<S,max_order>,3> dims_{};
  std::array<std::array<std::array<S,max_order+1>,max_order>,2> offset_{};
};

// The native matrix cut can be (1|2) or (2|1) independent of the grouping
// used to enumerate the site's physical axis.
class ZnColumnProductCut {
 public:
  ZnColumnProductCut(const ZnChargeSpace& one,std::size_t left_width,std::size_t right_width)
      :left(one,left_width),right(one,right_width),whole(one,left_width+right_width) {}
  ZnColumnIndex join(ZnColumnIndex a,ZnColumnIndex b) const {
    auto coordinates=left.decode(a.charge,a.index);
    const auto tail=right.decode(b.charge,b.index);
    std::copy_n(tail.begin(),right.width(),coordinates.begin()+left.width());
    return whole.encode(coordinates);
  }
  std::pair<ZnColumnIndex,ZnColumnIndex> split(ZnColumnIndex site) const {
    const auto coordinates=whole.decode(site.charge,site.index);
    ZnColumnProduct::Coordinates tail{};
    std::copy_n(coordinates.begin()+left.width(),right.width(),tail.begin());
    return {left.encode(coordinates),right.encode(tail)};
  }
  // The caller validates this permutation once before routing any amplitudes.
  std::pair<ZnColumnIndex,ZnColumnIndex> split_permuted(
      ZnColumnIndex site,const std::array<std::size_t,3>& target_from_source) const {
    const auto source=whole.decode(site.charge,site.index);
    ZnColumnProduct::Coordinates target{},tail{};
    for(std::size_t i=0;i<whole.width();++i)target[i]=source[target_from_source[i]];
    std::copy_n(target.begin()+left.width(),right.width(),tail.begin());
    return {left.encode(target),right.encode(tail)};
  }
  ZnColumnProduct left,right,whole;
};
} // namespace sam::symmetry
#endif
