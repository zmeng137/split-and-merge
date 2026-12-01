#ifndef SAM_PLATFORM_ZN_COLUMN_RECUT_H_
#define SAM_PLATFORM_ZN_COLUMN_RECUT_H_
#include "local/local_errors.h"
#include "symmetry/zn_column_product.h"

namespace sam::platform::detail {
inline std::array<std::size_t,3> ValidateZnColumnPermutation(
    std::size_t width,const std::vector<std::size_t>* permutation){
  std::array<std::size_t,3> order{0,1,2};
  if(!permutation)return order;
  if(!width||width>order.size()||permutation->size()!=width)
    throw local::LocalInputError("invalid Zn column permutation width");
  std::array<bool,3> seen{};
  for(std::size_t i=0;i<width;++i){
    const auto source=(*permutation)[i];
    if(source>=width||seen[source])throw local::LocalInputError("invalid Zn column permutation");
    order[i]=source;seen[source]=true;
  }
  return order;
}
class ZnColumnRecut {
  using S=std::size_t;
  static std::array<S,3> Check(S width,S source,S target,const std::vector<S>& p){
    if(width<2||width>3||!source||source>=width||!target||target>=width)
      throw local::LocalInputError("invalid Zn recut widths");
    return ValidateZnColumnPermutation(width,&p);
  }
 public:
  ZnColumnRecut(const symmetry::ZnChargeSpace& one,S width,S source,S target,
                const std::vector<S>& permutation)
      :order_(Check(width,source,target,permutation)),
       from_(one,source,width-source),to_(one,target,width-target){}
  const symmetry::ZnColumnProductCut& source()const{return from_;}
  const symmetry::ZnColumnProductCut& target()const{return to_;}
  symmetry::ZnTwoColumnCoordinates Apply(symmetry::ZnTwoColumnCoordinates x)const{
    auto source=from_.left.decode(x.first_charge,x.first_index);
    const auto right=from_.right.decode(x.second_charge,x.second_index);
    std::copy_n(right.begin(),from_.right.width(),source.begin()+from_.left.width());
    symmetry::ZnColumnProduct::Coordinates target{},tail{};
    for(S i=0;i<to_.whole.width();++i)target[i]=source[order_[i]];
    std::copy_n(target.begin()+to_.left.width(),to_.right.width(),tail.begin());
    const auto a=to_.left.encode(target),b=to_.right.encode(tail);
    x.first_charge=a.charge;x.first_index=a.index;
    x.second_charge=b.charge;x.second_index=b.index;
    return x;
  }
 private:
  std::array<S,3> order_;
  symmetry::ZnColumnProductCut from_,to_;
};
} // namespace sam::platform::detail
#endif
