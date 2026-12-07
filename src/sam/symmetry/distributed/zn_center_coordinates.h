#ifndef SAM_PLATFORM_ZN_CENTER_COORDINATES_H_
#define SAM_PLATFORM_ZN_CENTER_COORDINATES_H_
#include "symmetry/distributed/sector_parallel/sector_group_plan.h"
#include "symmetry/distributed/zn_split_coordinates.h"
namespace sam::platform::detail {
// Pure structure only. Center rank depends on the factorized side, and must
// not be bounded by the neighbor's aggregate width as in a two-site SVD.
inline std::vector<SectorGridWork> ZnCenterWork(const symmetry::ZnTwoColumnLayout& layout,
    const symmetry::ZnChargeSpace& incoming,bool qr,std::size_t tile){
  if(incoming.order()!=layout.order()||!tile)throw std::invalid_argument("invalid center planning input");
  std::vector<SectorGridWork> result;result.reserve(layout.order());
  for(const auto& s:layout.sectors()){
    const auto m=qr?s.rows:incoming.multiplicity(s.charge);
    const auto n=qr?incoming.multiplicity(s.charge):s.columns;
    const auto k=std::min(m,n);result.push_back({m,n,tile,k,k,0,false});
  }
  return result;
}
inline std::vector<std::vector<std::size_t>> ZnCenterWaves(const std::vector<SectorGridWork>& work,
    const std::vector<std::size_t>& assignment,std::size_t groups){
  if(!groups||assignment.size()!=work.size())throw std::invalid_argument("invalid center wave assignment");
  std::vector<std::size_t> next(groups);std::vector<std::vector<std::size_t>> waves;
  for(std::size_t q=0;q<work.size();++q){
    if(assignment[q]>=groups)throw std::invalid_argument("center wave group out of range");
    if(!work[q].rows||!work[q].columns)continue;
    const auto wave=next[assignment[q]]++;
    if(wave==waves.size())waves.emplace_back();
    waves[wave].push_back(q);
  }
  return waves;
}
inline std::array<std::size_t,2> ZnCenterInputCoordinate(const symmetry::ZnTensorBlock& b,
    bool right,std::size_t fusion_offset,std::size_t row,std::size_t column){
  if(!b.left_size||row>=SectorGridProduct(b.left_size,b.physical_size)||column>=b.right_size)
    throw std::invalid_argument("center input coordinate outside block");
  if(!right){
    if(row>std::numeric_limits<std::size_t>::max()-fusion_offset)throw std::overflow_error("center input row overflow");
    return {fusion_offset+row,column};
  }
  const auto c=SectorGridProduct(b.physical_size,column);
  const auto p=row/b.left_size;
  if(c>std::numeric_limits<std::size_t>::max()-p||c+p>std::numeric_limits<std::size_t>::max()-fusion_offset)
    throw std::overflow_error("center input column overflow");
  return {row%b.left_size,fusion_offset+p+c};
}
inline ZnSplitCoordinate ZnCenterOutputCoordinate(const symmetry::ZnTwoColumnLayout& layout,
    std::size_t q,std::size_t kept,bool right,std::size_t row,std::size_t column){
  const auto& s=layout.sector(q);
  if(!kept||row>=(right?kept:s.rows)||column>=(right?s.columns:kept))
    throw std::invalid_argument("center output coordinate outside sector");
  if(!right){
    const auto it=std::upper_bound(s.row_fusions.begin(),s.row_fusions.end(),row,
        [](auto at,const auto& f){return at<f.offset;});
    if(it==s.row_fusions.begin())throw std::invalid_argument("center row fusion absent");
    const auto& f=*std::prev(it);
    if(row-f.offset>=f.size)throw std::invalid_argument("center row fusion incomplete");
    return {f.left_charge,f.physical_charge,row-f.offset,column,column};
  }
  const auto it=std::upper_bound(s.column_fusions.begin(),s.column_fusions.end(),column,
      [](auto at,const auto& f){return at<f.offset;});
  if(it==s.column_fusions.begin())throw std::invalid_argument("center column fusion absent");
  const auto& f=*std::prev(it);const auto c=column-f.offset;
  if(c>=f.size)throw std::invalid_argument("center column fusion incomplete");
  const auto p=SectorGridProduct(kept,c%f.physical_size);
  if(row>std::numeric_limits<std::size_t>::max()-p)throw std::overflow_error("center output row overflow");
  return {q,f.physical_charge,row+p,c/f.physical_size,row};
}
} // namespace sam::platform::detail
#endif
