#ifndef SAM_MPO_MEASUREMENT_NATIVE_LANE_ADDRESS_H_
#define SAM_MPO_MEASUREMENT_NATIVE_LANE_ADDRESS_H_
#include "native_panel_geometry.h"
#include <algorithm>
#include <array>
#include <utility>
#include <vector>

namespace sam::mpo_measurement::lane_address {
using S=std::size_t;
struct Shape { S rows,columns,tile; };
// Wire index has the rank in its low bits. The donor strips these bits in
// destination(), leaving a tensor selector and an owner-local column-major offset.
class Layout {
 public:
  static S Bytes(S tensors,S process_rows) {
    return panel::Add(512,panel::Multiply(tensors,panel::Add(sizeof(Shape)+sizeof(S),panel::Multiply(process_rows,sizeof(S)))));
  }
  Layout(std::vector<Shape> shapes,std::array<S,2> grid,S groups)
      :shapes_(std::move(shapes)),grid_(grid),groups_(groups) {
    if(!grid[0]||!grid[1]||!groups||shapes_.empty())throw std::invalid_argument("empty direct lane geometry");
    size_=panel::Multiply(grid[0],grid[1]);
    owner_bits_=Bits(panel::Multiply(size_,groups));tensor_bits_=Bits(shapes_.size());
    const auto bits=std::numeric_limits<S>::digits;
    if(owner_bits_+tensor_bits_>=unsigned(bits))throw std::overflow_error("direct lane index fields overflow");
    owner_mask_=(S{1}<<owner_bits_)-1;tensor_mask_=(S{1}<<tensor_bits_)-1;
    leading_.resize(panel::Multiply(shapes_.size(),grid[0]));
    for(S i=0;i<shapes_.size();++i) {
      const auto a=shapes_[i];
      if(!a.rows||!a.columns||!a.tile)throw std::invalid_argument("empty direct lane tensor");
      const S max_rows=panel::OwnedPrefix(a.rows,a.tile,grid[0],0);
      const S max_cols=panel::OwnedPrefix(a.columns,a.tile,grid[1],0);
      const S last=panel::Multiply(max_rows,max_cols)-1;
      if(last>(std::numeric_limits<S>::max()>>(owner_bits_+tensor_bits_)))
        throw std::overflow_error("direct lane offset field overflow");
      for(S r=0;r<grid[0];++r)leading_[i*grid[0]+r]=std::max(S{1},panel::OwnedPrefix(a.rows,a.tile,grid[0],r));
    }
  }
  S Leading(S tensor,S child_slot)const {
    if(tensor>=shapes_.size()||child_slot>=size_)throw std::out_of_range("direct lane child descriptor");
    return leading_[tensor*grid_[0]+child_slot/grid_[1]];
  }
  S Encode(S i,S group,S row,S column)const {
    const auto a=shapes_.at(i);
    if(group>=groups_||row>=a.rows||column>=a.columns)throw std::out_of_range("direct lane source coordinate");
    const S br=row/a.tile,bc=column/a.tile,r=br%grid_[0],c=bc%grid_[1];
    const S owner=group*size_+r*grid_[1]+c;
    const S lr=br/grid_[0]*a.tile+row%a.tile,lc=bc/grid_[1]*a.tile+column%a.tile;
    // Extents, strides, products and bit widths were admitted in the constructor.
    const S offset=lc*leading_[i*grid_[0]+r]+lr;
    return (((offset<<tensor_bits_)|i)<<owner_bits_)|owner;
  }
  std::pair<S,S> Destination(S index)const {return {index&owner_mask_,index>>owner_bits_};}
  std::pair<S,S> Local(S index)const {return {index&tensor_mask_,index>>tensor_bits_};}
 private:
  static unsigned Bits(S count) {
    unsigned b=0;
    for(S n=count-1;n;n>>=1)++b;
    return b;
  }
  std::vector<Shape> shapes_;
  std::array<S,2> grid_;
  S groups_,size_=0,owner_mask_=0,tensor_mask_=0;
  unsigned owner_bits_=0,tensor_bits_=0;
  std::vector<S> leading_;
};
} // namespace sam::mpo_measurement::lane_address
#endif
