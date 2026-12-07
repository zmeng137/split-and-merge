#include "symmetry/distributed/zn_center_coordinates.h"
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
using S=std::size_t;
using namespace sam::symmetry;
using namespace sam::platform::detail;
void Check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
S CheckPaddedRouteAddresses(){
  S checked=0;
  constexpr S untouched=std::numeric_limits<S>::max();
  for(const auto shape:std::array<std::array<S,2>,4>{{{11,7},{2,1},{1,5},{37,19}}})
  for(const auto grid:std::array<std::array<S,2>,4>{{{1,1},{2,3},{3,2},{4,4}}})
  for(S tile:{1U,3U,8U})for(S padding:{0U,2U}){
    const S ranks=grid[0]*grid[1];
    std::vector<std::vector<S>> rows(ranks),columns(ranks),storage(ranks);
    std::vector<S> minimal_lld(ranks),actual_lld(ranks);
    // Independent tile enumeration, including owners with no local rows or
    // columns. Cache each minimal stride before any payload is received.
    for(S slot=0;slot<ranks;++slot){
      for(S block=slot/grid[1]*tile;block<shape[0];block+=grid[0]*tile)
        for(S r=block;r<std::min(block+tile,shape[0]);++r)rows[slot].push_back(r);
      for(S block=slot%grid[1]*tile;block<shape[1];block+=grid[1]*tile)
        for(S c=block;c<std::min(block+tile,shape[1]);++c)columns[slot].push_back(c);
      minimal_lld[slot]=std::max<S>(1,rows[slot].size());
      actual_lld[slot]=minimal_lld[slot]+padding;
      storage[ranks-1-slot].assign(actual_lld[slot]*columns[slot].size(),untouched);
    }
    // Arrive in reverse global order. Every payload has a unique label;
    // physical owners are reversed relative to the grid slots.
    for(S c=shape[1];c--;)for(S r=shape[0];r--;){
      const auto address=ZnSplitBlockAddress(shape[0],r,c,tile,grid);
      Check(address.rank<ranks,"padded route owner outside grid");
      const S slot=address.rank;
      const S at=address.offset%minimal_lld[slot]+
          actual_lld[slot]*(address.offset/minimal_lld[slot]);
      auto& values=storage[ranks-1-slot];
      Check(at<values.size()&&values[at]==untouched,"padded route duplicate or invalid destination");
      values[at]=r+shape[0]*c;++checked;
    }
    for(S slot=0;slot<ranks;++slot){
      const auto& values=storage[ranks-1-slot];
      for(S j=0;j<columns[slot].size();++j){
        for(S i=0;i<rows[slot].size();++i)
          Check(values[i+actual_lld[slot]*j]==rows[slot][i]+shape[0]*columns[slot][j],
                "padded route disagrees with independent tile oracle");
        for(S i=rows[slot].size();i<actual_lld[slot];++i)
          Check(values[i+actual_lld[slot]*j]==untouched,"padded route overwrote padding or empty owner");
      }
    }
  }
  return checked;
}
int main(){
  S coordinates=0;
  for(S n:{3U,4U,7U})for(bool qr:{false,true}){
    std::vector<S> l(n),p(n),m(n),t(n),r(n);
    for(S q=0;q<n;++q){l[q]=q%3+1;p[q]=q%2+1;m[q]=q==1?0:q+2;t[q]=q%3+1;r[q]=q%2+1;}
    if(n==4){p[2]=0;t[1]=0;}
    ZnTensorLayout a{ZnChargeSpace(l),ZnChargeSpace(p),ZnChargeSpace(m)};
    ZnTensorLayout b{ZnChargeSpace(m),ZnChargeSpace(t),ZnChargeSpace(r)};
    const auto pair=ZnTwoColumnLayout::Adjacent(a,b);
    const auto work=ZnCenterWork(pair,a.right(),qr,3);
    auto groups=PlanSectorGroups(work,4,{0,false});
    const auto waves=ZnCenterWaves(work,groups.assignment,groups.sizes.size());
    std::vector<S> visits(n);
    for(const auto& wave:waves){std::set<S> occupied;
      for(S q:wave){Check(occupied.insert(groups.assignment[q]).second,"same group twice in wave");++visits[q];}}
    for(S q=0;q<n;++q){
      const auto& sec=pair.sector(q);const S k=std::min(m[q],qr?sec.rows:sec.columns);
      Check(visits[q]==S(k!=0),"active sector wave coverage");
      Check(work[q].rows==(qr?sec.rows:m[q])&&work[q].columns==(qr?m[q]:sec.columns),"factor shape");
      if(!k)continue;
      for(const auto& f:sec.row_fusions){const auto* block=a.block(f.left_charge,f.physical_charge);
        for(S j=0;j<m[q];++j)for(S x=0;x<f.size;++x){
          auto c=ZnCenterInputCoordinate(*block,false,f.offset,x,j);
          Check(c[0]==f.offset+x&&c[1]==j,"left input mapping");++coordinates;}
        for(S j=0;j<k;++j)for(S x=0;x<f.size;++x){
          auto c=ZnCenterOutputCoordinate(pair,q,k,false,f.offset+x,j);
          Check(c.left_charge==f.left_charge&&c.physical_charge==f.physical_charge&&c.row==x&&c.column==j,"left output mapping");++coordinates;}}
      for(const auto& f:sec.column_fusions){const auto* block=b.block(q,f.physical_charge);
        for(S z=0;z<f.right_size;++z)for(S y=0;y<f.physical_size;++y)for(S x=0;x<m[q];++x){
          auto c=ZnCenterInputCoordinate(*block,true,f.offset,x+m[q]*y,z);
          Check(c[0]==x&&c[1]==f.offset+y+f.physical_size*z,"right input physical permutation");++coordinates;}
        for(S z=0;z<f.right_size;++z)for(S y=0;y<f.physical_size;++y)for(S x=0;x<k;++x){
          auto c=ZnCenterOutputCoordinate(pair,q,k,true,x,f.offset+y+f.physical_size*z);
          Check(c.left_charge==q&&c.physical_charge==f.physical_charge&&c.row==x+k*y&&c.column==z,"right output physical permutation");++coordinates;}}
    }
  }
  // Center QR may retain more columns than the neighbor's total width.
  ZnTwoColumnLayout thin{ZnChargeSpace({4,0,0}),ZnChargeSpace({2,0,0}),ZnChargeSpace({1,0,0}),ZnChargeSpace({1,0,0})};
  Check(ZnCenterOutputCoordinate(thin,0,6,false,7,5).column==5,"center rank incorrectly limited by neighbor");
  bool rejected=false;try{(void)ZnCenterOutputCoordinate(thin,0,6,true,6,0);}catch(const std::invalid_argument&){rejected=true;}
  Check(rejected,"invalid center coordinate accepted");
  const std::array<S,6> owners{5,0,3,1,4,2};S addresses=0;
  // Enumerate tiles in owner-local storage order, independently of the
  // address formula, with non-divisible extents and a permuted owner map.
  for(S pr=0;pr<2;++pr)for(S pc=0;pc<3;++pc){S offset=0;
    for(S cb=pc*3;cb<7;cb+=9)for(S c=cb;c<std::min(cb+3,S{7});++c)
      for(S rb=pr*3;rb<11;rb+=6)for(S r=rb;r<std::min(rb+3,S{11});++r){
        const auto d=ZnSplitBlockAddress(11,r,c,3,{2,3});
        Check(owners[d.rank]==owners[pr*3+pc]&&d.offset==offset++,"permuted non-divisible block address");++addresses;}}
  Check(addresses==77,"address enumeration incomplete");
  auto empty=ZnCenterWork(thin,ZnChargeSpace({0,0,0}),true,3);
  auto empty_groups=PlanSectorGroups(empty,4,{0,false});
  Check(empty_groups.sizes.size()==1&&ZnCenterWaves(empty,empty_groups.assignment,1).empty(),"empty center must have zero waves");
  const S padded=CheckPaddedRouteAddresses();
  std::cout<<"PASS center coordinates="<<coordinates<<" owner_addresses="<<addresses<<" padded_route_addresses="<<padded
      <<" Z3/Z4/Z7 both directions, waves, empty sectors, asymmetric rank boundary\n";
}
