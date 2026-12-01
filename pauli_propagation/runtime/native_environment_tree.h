#ifndef SAM_MPO_MEASUREMENT_NATIVE_ENVIRONMENT_TREE_H_
#define SAM_MPO_MEASUREMENT_NATIVE_ENVIRONMENT_TREE_H_
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sam::mpo_measurement::environment_tree {
using Size=std::size_t;
constexpr Size none=std::numeric_limits<Size>::max();
inline bool FitsRetained(Size live,Size added,Size limit){
  return live<=limit&&added<=limit-live;
}
struct Node {
  Size parent,depth,query,tail;
  Size child=none,sibling=none,leaves=1;
};
enum class EventKind {enter,leaf,leave,done};
struct Event {EventKind kind;Size node,query;};
struct Cursor {Size node=0,query=none;EventKind next=EventKind::enter;};
// Compressed edges end only at genuine branches or complete query leaves.
// Storage is bounded by one root, Q leaves and at most Q-1 internal splits.
class Tree {
 public:
  Tree(Size queries,Size sites):sites_(sites),duplicates_(queries,none){
    if(!sites||queries>(none-1)/2)throw std::length_error("invalid MPO tree dimensions");
    nodes_.reserve(1+2*queries);
    if(nodes_.capacity()!=1+2*queries||duplicates_.capacity()!=queries)
      throw std::length_error("MPO tree capacity exceeds admitted metadata");
    nodes_.push_back({none,0,none,none,none,none,0});
  }
  const Node& operator[](Size i)const{return nodes_.at(i);}
  template<class Match> void Insert(Size query,Match match){
    if(query!=nodes_.front().leaves||query>=duplicates_.size())
      throw std::out_of_range("MPO tree requires one insertion per input index");
    Size parent=0;
    for(;;){
      ++nodes_[parent].leaves;
      Size* link=&nodes_[parent].child;
      while(*link!=none){
        const Size id=*link;
        auto& edge=nodes_[id];
        const Size cut=match(edge.query,query,nodes_[parent].depth,edge.depth);
        if(cut==nodes_[parent].depth){link=&edge.sibling;continue;}
        if(cut==edge.depth){
          if(cut==sites_){
            duplicates_[edge.tail]=query;edge.tail=query;++edge.leaves;
            return;
          }
          parent=id;break;
        }
        const Size fork=nodes_.size();
        nodes_.push_back({parent,cut,edge.query,none,id,edge.sibling,edge.leaves+1});
        *link=fork;edge.parent=fork;edge.sibling=fork+1;
        nodes_.push_back({fork,sites_,query,query});
        return;
      }
      if(*link==none){
        *link=nodes_.size();nodes_.push_back({parent,sites_,query,query});return;
      }
    }
  }
  // Index-only DFS. Backtracking follows parent indices without a C++ recursion stack.
  template<class Visit> void Leaves(Size root,Visit visit)const{
    Size node=root;
    while(true){
      if(nodes_[node].child!=none){node=nodes_[node].child;continue;}
      if(node)for(Size q=nodes_[node].query;q!=none;q=duplicates_[q])visit(q);
      while(node!=root&&nodes_[node].sibling==none)node=nodes_[node].parent;
      if(node==root)return;
      node=nodes_[node].sibling;
    }
  }
  // Return by value before any numerical work or observer call. The tree
  // can be destroyed at an admission boundary without an active tree frame.
  Event Next(Cursor& c)const{
    if(!c.node)c.node=nodes_[0].child;
    while(c.node!=none){
      const Size id=c.node;
      const auto& n=nodes_[id];
      if(c.next==EventKind::enter){
        if(n.child!=none)c.node=n.child;
        else{c.next=EventKind::leaf;c.query=n.query;}
        if(n.leaves>1)return {EventKind::enter,id,n.query};
      }else if(c.next==EventKind::leaf){
        const Size q=c.query;c.query=duplicates_[q];
        if(c.query==none)c.next=EventKind::leave;
        return {EventKind::leaf,id,q};
      }else{
        if(n.sibling!=none){c.node=n.sibling;c.next=EventKind::enter;}
        else c.node=n.parent?n.parent:none;
        return {EventKind::leave,id,n.query};
      }
    }
    return {EventKind::done,none,none};
  }
  template<class Ready> Size Deepest(Size node,Ready ready)const{
    while(node&&!ready(node))node=nodes_[node].parent;
    return node;
  }
  struct Available {bool operator()(Size)const{return true;}};
  template<class Retain,class Finish,class Drop,class Ready=Available>
  void Walk(Retain retain,Finish finish,Drop drop,Ready ready={}){
    // Host controls use the same event cursor with mock numerical storage.
    std::vector<bool> held(nodes_.size());
    auto available=[&](Size id){return held[id]&&ready(id);};
    Cursor cursor;
    for(auto e=Next(cursor);e.kind!=EventKind::done;e=Next(cursor)){
      if(e.kind==EventKind::enter)held[e.node]=retain(e.node,Deepest(nodes_[e.node].parent,available));
      else if(e.kind==EventKind::leaf)finish(e.query,Deepest(e.node,available));
      else if(held[e.node])drop(e.node);
    }
  }
  Size size()const{return nodes_.size();}
 private:
  Size sites_;
  std::vector<Size> duplicates_;
  std::vector<Node> nodes_;
};
template<class Slots,class Topology,class Lease>
void ReleasePlan(Slots& slots,Topology& topology,Lease& charge){
  Slots{}.swap(slots);
  topology.reset();
  charge.reset();
}
} // namespace sam::mpo_measurement::environment_tree
#endif
