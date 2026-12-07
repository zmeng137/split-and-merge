#include "symmetry/distributed/zn_column_recut.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
namespace zn=sam::symmetry;
using S=std::size_t;
using Column=std::pair<S,S>;
using Tuple=std::array<Column,3>;
using Groups=std::vector<std::vector<Tuple>>;
void Check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
Groups Tuples(const std::vector<S>& one,S width){
  const S n=one.size();Groups g(n);g[0].push_back({});
  for(S i=0;i<width;++i){
    Groups next(n);
    for(S prefix=0;prefix<n;++prefix)
      for(S q=0;q<n;++q)for(S z=0;z<one[q];++z)for(auto tuple:g[prefix]){
        tuple[i]={q,z};next[(prefix+q)%n].push_back(tuple);
      }
    g=std::move(next);
  }
  return g;
}
struct Side {S charge,index,physical_charge,physical_index;};
struct Entry {zn::ZnTwoColumnCoordinates coordinates;Tuple tuple;};
using Sector=std::vector<Entry>;
std::vector<Sector> Enumerate(const std::vector<S>& one,S width,S cut,
    const std::vector<S>& left,const std::vector<S>& right){
  const S n=one.size();const auto head=Tuples(one,cut),tail=Tuples(one,width-cut);
  std::vector<Sector> result(n);
  for(S mid=0;mid<n;++mid){
    std::vector<Side> rows,columns;
    for(S q=0;q<n;++q){
      const S k=(mid+n-q)%n;
      for(S p=0;p<head[k].size();++p)for(S i=0;i<left[q];++i)rows.push_back({q,i,k,p});
    }
    for(S k=0;k<n;++k){
      const S q=(mid+k)%n;
      for(S i=0;i<right[q];++i)for(S p=0;p<tail[k].size();++p)columns.push_back({q,i,k,p});
    }
    for(const auto& b:columns)for(const auto& a:rows){
      auto tuple=head[a.physical_charge][a.physical_index];
      std::copy_n(tail[b.physical_charge][b.physical_index].begin(),width-cut,tuple.begin()+cut);
      result[mid].push_back({{a.charge,a.index,a.physical_charge,a.physical_index,
          b.physical_charge,b.physical_index,b.charge,b.index},tuple});
    }
  }
  return result;
}
using Key=std::pair<std::array<S,4>,Tuple>;
Key KeyOf(const Entry& v){
  const auto& x=v.coordinates;
  return {{x.left_charge,x.left_index,x.right_charge,x.right_index},v.tuple};
}
S Run(const std::vector<S>& one,S width,S source,S target,const std::vector<S>& permutation){
  const S n=one.size();
  std::vector<S> left(n),right(n);
  left[0]=2;left[n-1]=1;right[0]=1;right[1]=3;
  const auto inputs=Enumerate(one,width,source,left,right);
  const auto outputs=Enumerate(one,width,target,left,right);
  std::map<Key,std::pair<S,S>> reference;
  S offset=0;
  for(S q=0;q<n;++q)for(const auto& x:outputs[q]){
    Check(reference.emplace(KeyOf(x),std::make_pair(q,offset)).second,"duplicate oracle tuple");
    ++offset;
  }
  const zn::ZnChargeSpace physical(one);
  const zn::ZnColumnProductCut b(physical,target,width-target);
  const zn::ZnTwoColumnLayout output(zn::ZnChargeSpace(left),b.left.space(),b.right.space(),
                                     zn::ZnChargeSpace(right));
  Check(output.elements()==offset,"independent target enumeration missed entries");
  std::vector<bool> written(offset);
  const sam::platform::detail::ZnColumnRecut mapping(physical,width,source,target,permutation);
  S count=0;
  for(const auto& sector:inputs)for(const auto& x:sector){
    auto expected=KeyOf(x);
    for(S i=0;i<width;++i)expected.second[i]=x.tuple[permutation[i]];
    const auto& in=x.coordinates;
    const auto got=mapping.Apply(in);
    Check(got.left_charge==in.left_charge&&got.left_index==in.left_index&&
          got.right_charge==in.right_charge&&got.right_index==in.right_index,
          "recut changed an outer bond index");
    Check((got.first_charge+got.second_charge)%n==(in.first_charge+in.second_charge)%n,
          "recut changed total physical charge");
    const auto loc=output.locate(got);
    const auto ref=reference.at(expected);
    Check(loc.charge==ref.first&&loc.offset==ref.second,
          "direct recut differs from independently enumerated tuple");
    Check(!written.at(loc.offset),"direct recut repeated a destination");
    written[loc.offset]=true;++count;
  }
  Check(count==reference.size(),"direct recut missed a destination");return count;
}
}
int main(){
  try{
    S count=0,cases=0;
    for(const auto& one:std::vector<std::vector<S>>{{3,0,2},{0,2,1,3},{1,0,2,0,3,1,2}})
      for(S width:{2,3}){
        std::vector<S> p{0,1};if(width==3)p.push_back(2);
        do{for(S a=1;a<width;++a)for(S b=1;b<width;++b){count+=Run(one,width,a,b,p);++cases;}}
        while(std::next_permutation(p.begin(),p.end()));
      }
    const auto reject=[](const zn::ZnChargeSpace& one,S width,S a,S b,const std::vector<S>& p){
      bool rejected=false;
      try{(void)sam::platform::detail::ZnColumnRecut(one,width,a,b,p);}
      catch(const std::invalid_argument&){rejected=true;}
      catch(const std::overflow_error&){rejected=true;}
      Check(rejected,"invalid direct recut geometry was accepted");
    };
    const zn::ZnChargeSpace one({1,0,2});
    reject(one,1,1,1,{0});
    reject(one,4,2,2,{0,1,2,3});
    reject(one,3,0,2,{0,1,2});
    reject(one,3,2,3,{0,1,2});
    reject(one,3,2,1,{0,1});
    reject(one,3,2,1,{0,1,3});
    reject(one,3,2,1,{0,2,2});
    reject(zn::ZnChargeSpace({std::numeric_limits<S>::max(),0,0}),3,1,2,{0,1,2});
    std::printf("layout handoff coordinates PASS: %zu cases, %zu independent addresses\n",cases,count);
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
