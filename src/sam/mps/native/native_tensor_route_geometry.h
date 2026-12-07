#ifndef SAM_PLATFORM_NATIVE_TENSOR_ROUTE_GEOMETRY_H_
#define SAM_PLATFORM_NATIVE_TENSOR_ROUTE_GEOMETRY_H_
#include "parallel/scalapack_native_tensor.h"
#include "mps/native/native_tensor_route_budget.h"
#include <limits>
namespace sam::platform {
// Geometry only: no payload, allocations, MPI or full-tensor index cache.
// Extent-one axes are removed so advancing a row costs only actual carries.
class NativeTensorRouteGeometry {
  using S=std::size_t;
  struct Axis {S extent=0;std::array<S,2> stride{};};
 public:
  NativeTensorRouteGeometry(const NativeTensorLayout& source,const NativeTensorLayout& target){
    if(source.extents!=target.extents)throw local::LocalInputError("native route extents differ");
    Validate(source);Validate(target);
    std::array<std::array<S,2>,64> strides{};
    for(S dim=0;dim<2;++dim){S factor=1;const auto& axes=dim?target.column_axes:target.row_axes;
      for(S k=axes.size();k-->0;){strides[axes[k]][dim]=factor;factor=local::CheckedMultiply({factor,target.extents[axes[k]]});}}
    for(S a:source.row_axes)if(source.extents[a]>1)rows_[row_count_++]={source.extents[a],strides[a]};
    for(S a:source.column_axes)if(source.extents[a]>1)columns_[column_count_++]={source.extents[a],strides[a]};
    for(S k=0;k<row_count_;++k)row_extent_=local::CheckedMultiply({row_extent_,rows_[k].extent});
    for(S k=0;k<column_count_;++k)column_extent_=local::CheckedMultiply({column_extent_,columns_[k].extent});
  }
  std::array<S,2> Map(S row,S column){
    if(row>=row_extent_||column>=column_extent_)throw local::LocalInputError("native route coordinate out of bounds");
    if(column!=last_column_){column_=Decode(columns_,column_count_,column,nullptr);last_column_=column;++decodes_;}
    if(row!=last_row_){
      if(last_row_!=std::numeric_limits<S>::max()&&row>last_row_&&row-last_row_==1){
        for(S k=row_count_;k-->0;){const auto& axis=rows_[k];
          if(++digits_[k]<axis.extent){for(S d=0;d<2;++d)row_[d]+=axis.stride[d];break;}
          digits_[k]=0;for(S d=0;d<2;++d)row_[d]-=(axis.extent-1)*axis.stride[d];}
      }else{row_=Decode(rows_,row_count_,row,&digits_);++decodes_;}
      last_row_=row;
    }
    return {row_[0]+column_[0],row_[1]+column_[1]};
  }
  S decodes()const noexcept{return decodes_;}
 private:
  static void Validate(const NativeTensorLayout& l){
    if(l.extents.empty()||l.extents.size()>64||!l.tile)throw local::LocalInputError("native route layout invalid");
    std::array<bool,64> seen{};S total=1,count=0;
    for(S e:l.extents){if(!e)throw local::LocalInputError("native route extent is zero");total=local::CheckedMultiply({total,e});}
    for(const auto* axes:{&l.row_axes,&l.column_axes})for(S a:*axes){if(a>=l.extents.size()||seen[a])throw local::LocalInputError("native route axes invalid");seen[a]=true;++count;}
    if(count!=l.extents.size())throw local::LocalInputError("native route axes incomplete");
  }
  static std::array<S,2> Decode(const std::array<Axis,64>& axes,S count,S coordinate,std::array<S,64>* digits){
    std::array<S,2> result{};for(S k=count;k-->0;){const auto& axis=axes[k];const S digit=coordinate%axis.extent;coordinate/=axis.extent;
      if(digits)(*digits)[k]=digit;
      for(S d=0;d<2;++d)result[d]+=digit*axis.stride[d];}return result;
  }
  std::array<Axis,64> rows_{},columns_{};std::array<S,64> digits_{};
  S row_count_=0,column_count_=0,row_extent_=1,column_extent_=1;
  S last_row_=std::numeric_limits<S>::max(),last_column_=std::numeric_limits<S>::max(),decodes_=0;
  std::array<S,2> row_{},column_{};
};
}
#endif
