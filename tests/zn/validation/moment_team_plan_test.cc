#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#if __has_include("symmetry/distributed/scalapack_zn_moment_team.h")
#include "symmetry/distributed/scalapack_zn_moment_team.h"
#define HAS_TEAM_PLAN 1
#endif
int main(){
  try{
#ifndef HAS_TEAM_PLAN
    throw std::runtime_error("missing topology-aware output team planner capability");
#else
    namespace t=sam::platform::zn_moment_team;
    const std::array<std::size_t,11> nodes{0,1,0,2,1,0,2,1,0,2,2};
    std::array<std::size_t,11> sorted{},map{};
    for(std::size_t i=0;i<nodes.size();++i)sorted[i]=i;
    std::sort(sorted.begin(),sorted.end(),[&](auto a,auto b){return nodes[a]!=nodes[b]?nodes[a]<nodes[b]:a<b;});
    for(std::size_t terms=1;terms<=12;++terms)for(std::size_t cap=1;cap<=11;++cap)
      for(std::size_t width=1;width<=5;++width)for(std::size_t right=1;right<=7;++right){
        const auto p=t::Choose(nodes.data(),sorted.data(),nodes.size(),terms,right,cap,width,map.data());
        if(!p.groups||p.groups>terms||p.groups*p.lanes>cap||p.lanes>right||p.lanes>width)
          throw std::runtime_error("shape or total worker cap violated");
        std::array<bool,11> used{};
        for(std::size_t g=0;g<p.groups;++g)for(std::size_t lane=0;lane<p.lanes;++lane){
          const auto rank=map[g*p.lanes+lane];
          if(rank>=nodes.size()||used[rank]||(p.lanes>1&&nodes[rank]!=nodes[map[g*p.lanes]]))
            throw std::runtime_error("duplicate rank or cross-node team");
          used[rank]=true;
        }
        if(terms>=cap&&p.lanes!=1)throw std::runtime_error("teams enabled without spare ranks");
      }
    const auto p=t::Choose(nodes.data(),sorted.data(),nodes.size(),3,7,11,3,map.data());
    if(p.groups!=3||p.lanes!=3)throw std::runtime_error("did not exploit spare ranks on uneven noncontiguous nodes");
    std::cout<<"TEAM_PLAN_PASS exhaustive=4620\n";
#endif
    return 0;
  }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
}
