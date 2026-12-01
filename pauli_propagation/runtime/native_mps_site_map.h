#ifndef SAM_MPO_MEASUREMENT_NATIVE_MPS_SITE_MAP_H_
#define SAM_MPO_MEASUREMENT_NATIVE_MPS_SITE_MAP_H_
#include "contracts/sha256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
namespace sam::mpo_measurement {
struct MpsSite {
  std::size_t first_spin;
  std::array<std::size_t,2> columns; // one-based labels, zero second label denotes a singleton
  std::size_t width() const {return columns[1]?2:1;}
};
struct MpsSiteMap {
  using S=std::size_t;
  Sha256Digest generation,boundary;
  S center;
  double source_norm;
  std::vector<MpsSite> sites;
  void Validate(S rows,const std::vector<S>& flat,S live_center,S count)const{
    if(!rows||sites.empty()||sites.size()!=count||center!=live_center||center>=count||
       !std::isfinite(source_norm)||source_norm<=0||generation==Sha256Digest{}||boundary==Sha256Digest{}||
       flat.size()>std::numeric_limits<S>::max()/rows)throw std::invalid_argument("MPO invalid source map identity/center/norm");
    std::vector<unsigned char> seen(flat.size());
    S cursor=0;
    for(const auto& site:sites){
      if(site.first_spin!=cursor*rows)throw std::invalid_argument("MPO invalid mapped factor range");
      for(S k=0;k<site.width();++k){
        const S label=site.columns[k];
        if(cursor>=flat.size()||flat[cursor++]!=label||!label||label>flat.size()||seen[label-1]++)
          throw std::invalid_argument("MPO source map disagrees with live physical columns");
      }
    }
    if(cursor!=flat.size())throw std::invalid_argument("MPO incomplete site map");
  }
  S CompleteSites(S matched,S rows)const{
    auto it=std::upper_bound(sites.begin(),sites.end(),matched,
        [rows](S i,const MpsSite& site){return i<site.first_spin+site.width()*rows;});
    return static_cast<S>(it-sites.begin());
  }
  S LogicalSpin(S i,S rows)const{
    const auto& site=sites.at(CompleteSites(i,rows));
    return (site.columns[(i-site.first_spin)/rows]-1)*rows+i%rows;
  }
};
inline MpsSite SiteAt(const MpsSiteMap* map,std::size_t i,std::size_t rows){
  return map?map->sites.at(i):MpsSite{i*rows,{i+1,0}};
}
}
#endif
