#include "auto_route.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
namespace sam::distributed {
namespace {
using Size = std::size_t;
struct State {
  AutoRouteBlocks blocks;
  Size center{}, splits{}, moves{};
  std::vector<unsigned char> done;
  std::vector<AutoRouteAction> actions;
};
Size Locate(const State& s, Size column) {
  for (Size i=0;i<s.blocks.size();++i)
    if (std::find(s.blocks[i].begin(),s.blocks[i].end(),column)!=s.blocks[i].end()) return i;
  throw std::logic_error("auto route lost column");
}
std::vector<Size> Ready(State& s,const AutoRouteRequest& q) {
  std::vector<Size> ids;
  for(Size i=0;i<q.pending_edges.size();++i) if(!s.done[i] && Locate(s,q.pending_edges[i].first)==Locate(s,q.pending_edges[i].second)) { s.done[i]=1;ids.push_back(i); }
  return ids;
}
bool Finished(const State& s) {
  return std::all_of(s.done.begin(),s.done.end(),[](unsigned char x){return x!=0;}) &&
    std::all_of(s.blocks.begin(),s.blocks.end(),[](const auto& b){return b.size()<=2;});
}
void Move(State& s,Size c) {
  if(s.center==c) return;
  AutoRouteAction a; a.kind=AutoRouteActionKind::kMoveCenter;a.index=s.center;a.target_center=c;
  s.moves+=s.center>c?s.center-c:c-s.center;s.center=c;s.actions.push_back(std::move(a));
}
void Permute(State& s,Size i,const AutoRouteColumns& cols) {
  if(s.blocks[i]==cols) return;
  Move(s,i); AutoRouteAction a;a.kind=AutoRouteActionKind::kPermute;a.index=i;a.columns=cols;
  s.blocks[i]=cols;s.actions.push_back(std::move(a));
}
void Merge(State& s,Size i,const AutoRouteRequest& q) {
  if(s.center!=i && s.center!=i+1) Move(s,i);
  AutoRouteAction a;a.kind=AutoRouteActionKind::kMerge;a.index=i;
  s.blocks[i].insert(s.blocks[i].end(),s.blocks[i+1].begin(),s.blocks[i+1].end());
  s.blocks.erase(s.blocks.begin()+static_cast<std::ptrdiff_t>(i+1));s.center=i;
  a.columns=s.blocks[i];a.ready_edge_ids=Ready(s,q);s.actions.push_back(std::move(a));
}
void Split(State& s,Size i,const AutoRouteColumns& order,Size left) {
  Permute(s,i,order); Move(s,i);
  AutoRouteAction a;a.kind=AutoRouteActionKind::kSplit;a.index=i;
  a.left_columns.assign(order.begin(),order.begin()+static_cast<std::ptrdiff_t>(left));
  a.right_columns.assign(order.begin()+static_cast<std::ptrdiff_t>(left),order.end());
  s.blocks[i]=a.left_columns;s.blocks.insert(s.blocks.begin()+static_cast<std::ptrdiff_t>(i+1),a.right_columns);
  s.center=i+1;++s.splits;s.actions.push_back(std::move(a));
}
std::string Key(const State& s) {
  std::ostringstream o; for(const auto& b:s.blocks) {o<<'[';for(auto x:b)o<<x<<',';o<<']';}o<<':'<<s.center<<':';for(auto d:s.done)o<<static_cast<unsigned>(d);return o.str();
}
// Weighted best-first beam: optimize split count first in incumbent selection,
// then center travel. The heuristic only orders work; it is not an optimality
// certificate. Each local merge has width<=3, hence at most six axis orders.
double Priority(const State& s,const AutoRouteRequest& q) {
  double pending=0, distance=0;
  for(Size i=0;i<s.done.size();++i) if(!s.done[i]) {++pending;auto a=Locate(s,q.pending_edges[i].first),b=Locate(s,q.pending_edges[i].second);distance+=static_cast<double>(a>b?a-b:b-a);}
  return static_cast<double>(s.splits)+0.8*pending+0.08*distance+0.0001*static_cast<double>(s.moves);
}
State Fallback(State s,const AutoRouteRequest& q) {
  // Freeze one endpoint into a singleton carrier. Each hop crosses one original
  // neighboring block; meeting the target retires at least that pending edge.
  for(Size e=0;e<s.done.size();++e) {
    if(s.done[e]) continue;
    const auto edge=q.pending_edges[e];
    Size a=Locate(s,edge.first),b=Locate(s,edge.second);
    if(s.blocks[a].size()>1) {
      auto rest=s.blocks[a];rest.erase(std::find(rest.begin(),rest.end(),edge.first));
      AutoRouteColumns order;
      if(a<b) { order=rest;order.push_back(edge.first);Split(s,a,order,rest.size()); }
      else {order={edge.first};order.insert(order.end(),rest.begin(),rest.end());Split(s,a,order,1);}
    }
    while(!s.done[e]) {
      a=Locate(s,edge.first);b=Locate(s,edge.second);const bool right=a<b;const Size i=right?a:a-1;
      Merge(s,i,q);
      if(s.done[e]) {
        if(s.blocks[i].size()==3) Split(s,i,s.blocks[i],right?1:2);
        break;
      }
      auto rest=s.blocks[i];rest.erase(std::find(rest.begin(),rest.end(),edge.first));
      AutoRouteColumns order;
      if(right) {order=rest;order.push_back(edge.first);Split(s,i,order,rest.size());}
      else {order={edge.first};order.insert(order.end(),rest.begin(),rest.end());Split(s,i,order,1);}
    }
  }
  return s;
}
Size Mul(Size a,Size b,bool& saturated) {
  if(b!=0 && a>std::numeric_limits<Size>::max()/b) {saturated=true;return std::numeric_limits<Size>::max();}return a*b;
}
Size Dimension(Size columns,Size rows,bool& saturated) {
  if(columns>std::numeric_limits<Size>::max()/rows || columns*rows>=std::numeric_limits<Size>::digits) {saturated=true;return std::numeric_limits<Size>::max();}
  return Size{1}<<(columns*rows);
}
void Validate(const AutoRouteRequest& q) {
  if(q.blocks.empty()||q.center>=q.blocks.size()||q.rows==0||q.chi==0) throw std::invalid_argument("invalid auto route dimensions/center");
  std::set<Size> labels; Size temporary=0;
  for(const auto& b:q.blocks) {if(b.empty()||b.size()>3) throw std::invalid_argument("invalid auto route block width");if(b.size()==3)++temporary;for(auto x:b)if(!labels.insert(x).second)throw std::invalid_argument("duplicate auto route column");}
  if(temporary>1 || *labels.begin()!=1 || *labels.rbegin()!=labels.size())throw std::invalid_argument("auto route requires partition of 1..N and at most one temporary block");
  std::set<std::pair<Size,Size>> edges;
  for(auto e:q.pending_edges) {if(!labels.count(e.first)||!labels.count(e.second)||!edges.insert(std::minmax(e.first,e.second)).second)throw std::invalid_argument("invalid or duplicate auto route edge");}
}
}  // namespace
AutoRoutePlan PlanAutoRoute(const AutoRouteRequest& q) {
  Validate(q);AutoRoutePlan out;State initial;initial.blocks=q.blocks;initial.center=q.center;initial.done.resize(q.pending_edges.size());out.initial_ready_edge_ids=Ready(initial,q);
  // A replan may enter immediately after a SWAP inside a temporary tensor.
  for(Size i=0;i<initial.blocks.size();++i)if(initial.blocks[i].size()==3)Split(initial,i,initial.blocks[i],1);
  State best=Fallback(initial,q); bool found_search=Finished(initial);
  struct Entry {double priority;Size serial;State state;};
  struct Less {bool operator()(const Entry& a,const Entry& b)const {return a.priority<b.priority || (a.priority==b.priority&&a.serial<b.serial);}};
  std::multiset<Entry,Less> frontier;
  std::map<std::string,std::pair<Size,Size>> visited;
  Size serial=0;
  auto add=[&](State next) {
    if(next.splits>best.splits) return;
    auto key=Key(next);const auto cost=std::make_pair(next.splits,next.moves);auto it=visited.find(key);if(it!=visited.end()&&it->second<=cost)return;
    visited[key]=cost;
    if(Finished(next)) {if(next.splits<best.splits || (next.splits==best.splits&&next.moves<=best.moves)) { best=std::move(next);found_search=true; } return;}

    const auto priority=Priority(next,q);frontier.insert({priority,serial++,std::move(next)});
    if(frontier.size()>q.beam_width) {frontier.erase(std::prev(frontier.end()));++out.beam_pruned_states;}
  };
  if(q.beam_width>0 && q.max_search_states>0) add(initial);
  while(!frontier.empty()&&out.search_states<q.max_search_states) {
    auto node=frontier.extract(frontier.begin());State s=std::move(node.value().state);++out.search_states;
    // Standalone cuts unlock adjacent 2|2 pairs without ever forming width4.
    for(Size i=0;i<s.blocks.size();++i) if(s.blocks[i].size()==2) {
      State next=s;Split(next,i,s.blocks[i],1);add(std::move(next));
      auto order=s.blocks[i];std::reverse(order.begin(),order.end());next=s;Split(next,i,order,1);add(std::move(next));
    }
    for(Size i=0;i+1<s.blocks.size();++i) if(s.blocks[i].size()+s.blocks[i+1].size()<=3) {
      State merged=s;Merge(merged,i,q);
      if(merged.blocks[i].size()==2) {add(std::move(merged));continue;}
      auto order=merged.blocks[i];std::sort(order.begin(),order.end());
      do {for(Size cut=1;cut<=2;++cut) {State next=merged;Split(next,i,order,cut);add(std::move(next));}}while(std::next_permutation(order.begin(),order.end()));
    }
  }
  out.search_limit_reached=(!frontier.empty() && out.search_states>=q.max_search_states) || (!Finished(initial) && (q.max_search_states==0 || q.beam_width==0));
  out.used_fallback=!found_search;out.final_blocks=best.blocks;out.final_center=best.center;out.actions=std::move(best.actions);out.split_count=best.splits;out.center_shift_count=best.moves;
  auto blocks=q.blocks;out.max_block_columns=0;
  for(const auto& b:blocks)out.max_block_columns=std::max(out.max_block_columns,b.size());
  for(auto& a:out.actions) {
    if(a.kind==AutoRouteActionKind::kMerge) {++out.merge_count;blocks[a.index].insert(blocks[a.index].end(),blocks[a.index+1].begin(),blocks[a.index+1].end());blocks.erase(blocks.begin()+static_cast<std::ptrdiff_t>(a.index+1));out.max_block_columns=std::max(out.max_block_columns,blocks[a.index].size());}
    if(a.kind==AutoRouteActionKind::kPermute) {++out.permute_count;blocks[a.index]=a.columns;}
    if(a.kind==AutoRouteActionKind::kSplit) {
      a.matrix_rows_bound=Mul(a.index==0?1:q.chi,Dimension(a.left_columns.size(),q.rows,out.estimate_saturated),out.estimate_saturated);
      a.matrix_columns_bound=Mul(a.index+1==blocks.size()?1:q.chi,Dimension(a.right_columns.size(),q.rows,out.estimate_saturated),out.estimate_saturated);
      out.max_matrix_elements_bound=std::max(out.max_matrix_elements_bound,Mul(a.matrix_rows_bound,a.matrix_columns_bound,out.estimate_saturated));
      blocks[a.index]=a.left_columns;blocks.insert(blocks.begin()+static_cast<std::ptrdiff_t>(a.index+1),a.right_columns);
    }
  }
  return out;
}
}  // namespace sam::distributed
