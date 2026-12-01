#include "distributed/swap_program.h"
#include "distributed/auto_route.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
namespace sam::distributed {
namespace {
using Size=std::size_t;
constexpr Size kBudget=1000000;
[[noreturn]] void Fail(const char* message) { throw std::invalid_argument(std::string("swap: ")+message); }
Size Product(Size a,Size b) { if(b&&a>std::numeric_limits<Size>::max()/b)Fail("dimension product overflow");return a*b; }
Size Sum(Size a,Size b) { if(a>std::numeric_limits<Size>::max()-b)Fail("dimension sum overflow");return a+b; }
Size Pow2(Size n) { if(n>=std::numeric_limits<Size>::digits)Fail("physical block dimension overflow");return Size{1}<<n; }
Size PhysicalCut(Size n) {return n>=std::numeric_limits<Size>::digits?std::numeric_limits<Size>::max():Size{1}<<n;}
Size Distance(Size a,Size b) {return a>b?a-b:b-a;}
bool Has(const SwapColumns& block,Size column) {return std::find(block.begin(),block.end(),column)!=block.end();}
SwapColumns Join(SwapColumns a,const SwapColumns& b) {a.insert(a.end(),b.begin(),b.end());return a;}
bool SameSet(SwapColumns a,SwapColumns b) {std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());return a==b;}
Size Owner(const SwapBlocks& blocks,Size column) {for(Size i=0;i<blocks.size();++i)if(Has(blocks[i],column))return i;Fail("missing logical column");}
void ValidateBlocks(const SwapBlocks& blocks,Size cols) {
  if(blocks.empty())Fail("empty partition");
  std::vector<bool> seen(cols,false);Size count=0;
  for(const auto& block:blocks) {if(block.empty())Fail("empty block");for(auto c:block) {if(c<1||c>cols||seen[c-1])Fail("invalid duplicate column");seen[c-1]=true;++count;}}
  if(count!=cols)Fail("partition does not cover columns");
}
torus::TorusIsingSpec CheckedSpec(const torus::TorusIsingSpec& input) {
  auto s=input;const auto rows=s.grid.rows,cols=s.grid.columns;
  if(rows<3||cols<3||rows>kBudget/cols)Fail("requires bounded scientific torus rows/columns >= 3");
  if(!s.steps||s.steps>kBudget||rows*cols>kBudget/2/s.steps)Fail("step expansion exceeds budget");
  if(!std::isfinite(s.dt)||s.dt<=0||!std::isfinite(s.model.J)||!std::isfinite(s.model.h)||!std::isfinite(s.initial.theta)||!std::isfinite(s.numerics.trunc_tol)||s.numerics.trunc_tol<0||s.numerics.trunc_tol>=1||!s.numerics.chi_max)Fail("invalid scientific parameters");
  for(double x:{s.dt*s.model.J,s.dt*s.model.h,static_cast<double>(s.steps)*s.dt})if(!std::isfinite(x))Fail("evolution product overflow");
  if(s.initial.kind!="zero"&&s.initial.kind!="uniform_ry")Fail("unsupported initial state");
  if(s.automatic_route) {
    torus::Partition initial;initial.name="auto_initial";
    for(Size c=1;c<=cols;c+=2){initial.columns.push_back({c});if(c<cols)initial.columns.back().push_back(c+1);}
    s.partitions={initial};initial.name="auto_generated";s.partitions.push_back(std::move(initial));
  }
  if(s.partitions.size()!=2)Fail("exactly two stable partitions required");
  if(s.partitions[0].name.empty()||s.partitions[1].name.empty()||s.partitions[0].name==s.partitions[1].name)Fail("partition names must be distinct nonempty strings");
  for(auto& p:s.partitions) {
    if(p.name.size()>128||!std::all_of(p.name.begin(),p.name.end(),[](unsigned char c) {return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-'||c=='.';}))Fail("invalid partition name");
    ValidateBlocks(p.columns,cols);p.sites.clear();p.directed_cuts.clear();p.column_to_block.assign(cols,0);
    for(Size i=0;i<p.columns.size();++i) {SwapColumns sites;for(auto c:p.columns[i]) {p.column_to_block[c-1]=i;for(Size r=0;r<rows;++r)sites.push_back((c-1)*rows+r);}p.sites.push_back(std::move(sites));p.directed_cuts.push_back(p.columns[i].back());}
  }
  return s;
}
struct RouteOperation {
  SwapOperationKind kind{};Size index{};SwapColumns left,right,columns;
  SwapAbsorbSide side{SwapAbsorbSide::kRight};
};
RouteOperation Merge(Size i) {RouteOperation op;op.kind=SwapOperationKind::kMerge;op.index=i;return op;}
RouteOperation Split(Size i,SwapColumns left,SwapColumns right,SwapAbsorbSide side) {RouteOperation op;op.kind=SwapOperationKind::kSplit;op.index=i;op.left=std::move(left);op.right=std::move(right);op.side=side;return op;}
RouteOperation Permute(Size i,SwapColumns columns) {RouteOperation op;op.kind=SwapOperationKind::kPermute;op.index=i;op.columns=std::move(columns);return op;}
struct Route {
  SwapBlocks initial,blocks;Size initial_center{},center{},bound{},splits{},merges{},permutations{},shifts{},data_columns{};
  std::vector<RouteOperation> operations;
  Route(SwapBlocks b,Size c,Size limit):initial(b),blocks(std::move(b)),initial_center(c),center(c),bound(limit) {}
  void Append(RouteOperation op) {
    const auto i=op.index;
    if(i>=blocks.size())Fail("route index outside blocks");
    if(op.kind==SwapOperationKind::kMerge) {
      if(i+1>=blocks.size())Fail("merge lacks adjacent block");
      const auto target=std::min(std::max(center,i),i+1);shifts+=Distance(center,target);
      auto b=Join(blocks[i],blocks[i+1]);if(b.size()>bound)Fail("route exceeds temporary column bound");data_columns+=b.size();blocks[i]=std::move(b);blocks.erase(blocks.begin()+static_cast<std::ptrdiff_t>(i+1));center=i;++merges;
    } else if(op.kind==SwapOperationKind::kSplit) {
      const auto columns=Join(op.left,op.right);if(op.left.empty()||op.right.empty()||!SameSet(columns,blocks[i]))Fail("illegal route split");
      shifts+=Distance(center,i);if(columns!=blocks[i]) {++permutations;data_columns+=columns.size();}
      blocks[i]=op.left;blocks.insert(blocks.begin()+static_cast<std::ptrdiff_t>(i+1),op.right);center=i+(op.side==SwapAbsorbSide::kRight?1:0);++splits;
    } else {
      if(!SameSet(op.columns,blocks[i]))Fail("illegal physical permutation");
      if(blocks[i]==op.columns)return;
      blocks[i]=op.columns;data_columns+=op.columns.size();++permutations;
    }
    operations.push_back(std::move(op));
  }
  std::array<Size,4> Cost() const {return {splits,shifts,data_columns,merges+permutations};}
  Route Oriented() const {
    auto ops=operations;const RouteOperation* following=nullptr;
    for(Size j=ops.size();j-->0;) {
      auto& op=ops[j];
      if(op.kind==SwapOperationKind::kSplit&&following) {
        const auto low=following->index,high=low+(following->kind==SwapOperationKind::kMerge?1:0);
        auto distance=[low,high](Size index) {return index<low?low-index:index>high?index-high:0;};
        const auto l=distance(op.index),r=distance(op.index+1);if(l<r)op.side=SwapAbsorbSide::kLeft;else if(r<l)op.side=SwapAbsorbSide::kRight;
      }
      if(op.kind!=SwapOperationKind::kPermute)following=&op;
    }
    Route result(initial,initial_center,bound);for(auto op:ops)result.Append(std::move(op));return result;
  }
};
Route LeftRoute(const SwapBlocks& blocks,const SwapBlocks& target,Size center,Size bound) {
  Route p(blocks,center,bound);
  for(Size fixed=0;fixed<target.size();++fixed) {
    const auto& desired=target[fixed];if(SameSet(p.blocks[fixed],desired)) {p.Append(Permute(fixed,desired));continue;}
    SwapColumns assembled;
    for(auto column:desired) {
      auto source=Owner(p.blocks,column);const auto insertion=fixed+(!assembled.empty()?1:0);auto block=p.blocks[source];
      if(block.size()>1) {SwapColumns remaining;for(auto c:block)if(c!=column)remaining.push_back(c);p.Append(Split(source,{column},remaining,source>insertion?SwapAbsorbSide::kLeft:SwapAbsorbSide::kRight));}
      while(source>insertion) {
        auto neighbor=p.blocks[source-1];
        if(neighbor.size()+1>bound) {SwapColumns front(neighbor.begin(),neighbor.end()-1);p.Append(Split(source-1,front,{neighbor.back()},SwapAbsorbSide::kRight));++source;neighbor=p.blocks[source-1];}
        p.Append(Merge(source-1));p.Append(Split(source-1,{column},neighbor,SwapAbsorbSide::kLeft));--source;
      }
      if(!assembled.empty())p.Append(Merge(fixed));
      assembled.push_back(column);
    }
    p.Append(Permute(fixed,desired));
  }
  return p.Oriented();
}
SwapBlocks Mirror(SwapBlocks blocks) {std::reverse(blocks.begin(),blocks.end());for(auto& block:blocks)std::reverse(block.begin(),block.end());return blocks;}
Route RightRoute(const SwapBlocks& blocks,const SwapBlocks& target,Size center,Size bound) {
  const auto mirror=LeftRoute(Mirror(blocks),Mirror(target),blocks.size()-1-center,bound);Route p(blocks,center,bound);
  for(auto op:mirror.operations) {
    const auto size=p.blocks.size();
    if(op.kind==SwapOperationKind::kMerge)op.index=size-2-op.index;
    else if(op.kind==SwapOperationKind::kSplit) {
      op.index=size-1-op.index;std::swap(op.left,op.right);std::reverse(op.left.begin(),op.left.end());std::reverse(op.right.begin(),op.right.end());op.side=op.side==SwapAbsorbSide::kRight?SwapAbsorbSide::kLeft:SwapAbsorbSide::kRight;
    } else {op.index=size-1-op.index;std::reverse(op.columns.begin(),op.columns.end());}
    p.Append(std::move(op));
  }
  return p.Oriented();
}
Route Transition(const SwapBlocks& blocks,const SwapBlocks& target,Size center,Size bound) {
  auto left=LeftRoute(blocks,target,center,bound),right=RightRoute(blocks,target,center,bound);return right.Cost()<left.Cost()?right:left;
}
Route Carrier(const SwapBlocks& blocks,Size first,Size second,Size center,Size bound) {
  std::vector<Route> candidates;
  for(auto endpoints:{std::pair<Size,Size>{first,second},{second,first}}) {
    const auto carrier=endpoints.first,destination=endpoints.second;Route p(blocks,center,bound);
    auto source=Owner(p.blocks,carrier);const auto goal=Owner(p.blocks,destination);if(source==goal)return p;
    const bool rightward=source<goal;
    if(p.blocks[source].size()>1) {
      SwapColumns rest;for(auto c:p.blocks[source])if(c!=carrier)rest.push_back(c);
      if(rightward) {p.Append(Split(source,rest,{carrier},SwapAbsorbSide::kRight));++source;}
      else p.Append(Split(source,{carrier},rest,SwapAbsorbSide::kLeft));
    }
    while(true) {
      const auto adjacent=rightward?source+1:source-1;const auto neighbor=p.blocks[adjacent];const auto index=std::min(source,adjacent);p.Append(Merge(index));
      if(Has(neighbor,destination))break;
      if(rightward) {p.Append(Split(index,neighbor,{carrier},SwapAbsorbSide::kRight));source=index+1;}
      else {p.Append(Split(index,{carrier},neighbor,SwapAbsorbSide::kLeft));source=index;}
    }
    candidates.push_back(p.Oriented());
  }
  return candidates[1].Cost()<candidates[0].Cost()?candidates[1]:candidates[0];
}
using Edges=std::vector<SwapEdge>;
std::vector<Edges> Matchings(Size rows,Size cols) {
  Edges hp,hq,hw,vp,vq,vw;
  for(Size c=0;c+1<cols;c+=2)for(Size r=0;r<rows;++r)hp.push_back({c*rows+r,(c+1)*rows+r});
  for(Size c=1;c+1<cols;c+=2)for(Size r=0;r<rows;++r)hq.push_back({c*rows+r,(c+1)*rows+r});
  for(Size r=0;r<rows;++r)hw.push_back({(cols-1)*rows+r,r});
  for(Size c=0;c<cols;++c)for(Size r=0;r+1<rows;r+=2)vp.push_back({c*rows+r,c*rows+r+1});
  for(Size c=0;c<cols;++c)for(Size r=1;r+1<rows;r+=2)vq.push_back({c*rows+r,c*rows+r+1});
  for(Size c=0;c<cols;++c)vw.push_back({c*rows+rows-1,c*rows});
  auto append=[](Edges a,const Edges& b) {a.insert(a.end(),b.begin(),b.end());return a;};
  if(rows%2==0&&cols%2==0)return {hp,vp,append(vq,vw),append(hq,hw)};
  if(rows%2&&cols%2)return {append(hp,{vw.back()}),append(hq,{vw.front()}),vp,vq,append(hw,Edges(vw.begin()+1,vw.end()-1))};
  if(cols%2)return {hp,hq,vp,append(vq,vw),hw};
  return {hp,append(hq,hw),vp,vq,vw};
}
class Compiler {
 public:
  explicit Compiler(torus::TorusIsingSpec spec) {
    p.spec=std::move(spec);for(const auto& partition:p.spec.partitions)for(const auto& block:partition.columns)p.max_block_columns=std::max(p.max_block_columns,block.size());++p.max_block_columns;
    // Every reachable merged block must have an addressable physical dimension.
    Pow2(Product(p.spec.grid.rows,std::min(p.max_block_columns,p.spec.grid.columns)));
    layout.columns=p.spec.partitions[0].columns;layout.center=0;layout.bond_bounds.assign(layout.columns.size()+1,1);Complete(layout);p.initial_layout=layout;
  }
  SwapProgram Run() {
    SwapOperation init;init.kind=SwapOperationKind::kInitialize;init.after=layout;Record(std::move(init));Measure(0);
    const auto layers=Matchings(p.spec.grid.rows,p.spec.grid.columns);
    const auto colors=layers.size();
    for(Size step=0;step<p.spec.steps;++step) {
      current_step=step;RX();
      if(p.spec.automatic_route) {
        Edges all;for(const auto& matching:layers)all.insert(all.end(),matching.begin(),matching.end());
        current_matching=0;AutoLayer(std::move(all));
      } else for(Size index=0;index<colors;++index) {
        current_matching=step%2?colors-1-index:index;const auto next=index+1<colors?(step%2?current_matching-1:current_matching+1):current_matching;
        Layer(layers[current_matching],layers[next]);
      }
      RX();Measure(step+1);
    }
    return std::move(p);
  }
 private:
  SwapProgram p;SwapLayout layout;Size current_step{},current_matching{};
  void Complete(SwapLayout& l) {
    l.physical_dimensions.clear();l.tensor_elements_bounds.clear();l.physical_cut_bounds.clear();l.total_elements_bound=0;
    Size prefix=0,total=Product(p.spec.grid.rows,p.spec.grid.columns);l.physical_cut_bounds.push_back(1);
    for(Size i=0;i<l.columns.size();++i) {
      const auto sites=Product(p.spec.grid.rows,l.columns[i].size()),physical=Pow2(sites);l.physical_dimensions.push_back(physical);
      const auto elements=Product(Product(l.bond_bounds[i],physical),l.bond_bounds[i+1]);l.tensor_elements_bounds.push_back(elements);l.total_elements_bound=Sum(l.total_elements_bound,elements);
      prefix+=sites;l.physical_cut_bounds.push_back(PhysicalCut(std::min(prefix,total-prefix)));
    }
  }
  void Record(SwapOperation op) {
    if(p.operations.size()>=kBudget)Fail("operation expansion exceeds budget");
    for(const auto* l:{&op.before,&op.after}) {p.max_total_elements_bound=std::max(p.max_total_elements_bound,l->total_elements_bound);for(auto n:l->tensor_elements_bounds)p.max_tensor_elements_bound=std::max(p.max_tensor_elements_bound,n);}
    p.operations.push_back(std::move(op));
  }
  SwapOperation Operation(SwapOperationKind kind,Size index=0) {SwapOperation op;op.kind=kind;op.index=index;op.step=current_step;op.matching=current_matching;op.before=layout;return op;}
  void Finish(SwapOperation op) {Complete(layout);op.after=layout;Record(std::move(op));}
  void MoveCenter(Size target) {
    while(layout.center!=target) {
      const auto i=layout.center;auto op=Operation(SwapOperationKind::kMoveCenter,i);const bool right=i<target;op.target_center=right?i+1:i-1;
      op.matrix_rows_bound=right?Product(layout.bond_bounds[i],layout.physical_dimensions[i]):layout.bond_bounds[i];
      op.matrix_columns_bound=right?layout.bond_bounds[i+1]:Product(layout.physical_dimensions[i],layout.bond_bounds[i+1]);op.factor_rank_bound=std::min(op.matrix_rows_bound,op.matrix_columns_bound);
      layout.bond_bounds[right?i+1:i]=op.factor_rank_bound;layout.center=op.target_center;++p.center_shift_count;Finish(std::move(op));
    }
  }
  void PhysicalPermute(Size index,const SwapColumns& columns) {
    if(layout.columns[index]==columns)return;
    auto op=Operation(SwapOperationKind::kPermute,index);op.columns=columns;layout.columns[index]=columns;++p.permute_count;Finish(std::move(op));
  }
  void Execute(const Route& route,const std::function<void()>& ready) {
    if(ready)ready();
    for(const auto& rop:route.operations) {
      const auto i=rop.index;
      if(rop.kind==SwapOperationKind::kMerge) {
        MoveCenter(std::min(std::max(layout.center,i),i+1));auto op=Operation(SwapOperationKind::kMerge,i);
        layout.columns[i]=Join(layout.columns[i],layout.columns[i+1]);layout.columns.erase(layout.columns.begin()+static_cast<std::ptrdiff_t>(i+1));layout.bond_bounds.erase(layout.bond_bounds.begin()+static_cast<std::ptrdiff_t>(i+1));layout.center=i;++p.merge_count;Finish(std::move(op));
      } else if(rop.kind==SwapOperationKind::kSplit) {
        MoveCenter(i);PhysicalPermute(i,Join(rop.left,rop.right));auto op=Operation(SwapOperationKind::kSplit,i);op.left_columns=rop.left;op.right_columns=rop.right;op.absorb=rop.side;
        op.matrix_rows_bound=Product(layout.bond_bounds[i],Pow2(Product(p.spec.grid.rows,rop.left.size())));op.matrix_columns_bound=Product(Pow2(Product(p.spec.grid.rows,rop.right.size())),layout.bond_bounds[i+1]);op.factor_rank_bound=std::min({p.spec.numerics.chi_max,op.matrix_rows_bound,op.matrix_columns_bound});
        layout.columns[i]=rop.left;layout.columns.insert(layout.columns.begin()+static_cast<std::ptrdiff_t>(i+1),rop.right);layout.bond_bounds.insert(layout.bond_bounds.begin()+static_cast<std::ptrdiff_t>(i+1),op.factor_rank_bound);layout.center=i+(rop.side==SwapAbsorbSide::kRight?1:0);++p.split_count;Finish(std::move(op));
      } else PhysicalPermute(i,rop.columns);
      if(ready)ready();
    }
    if(layout.columns!=route.blocks||layout.center!=route.center)Fail("executed route differs from metadata plan");
  }
  Size Internal(const SwapBlocks& blocks,const Edges& edges) const {Size n=0;for(auto e:edges)n+=Owner(blocks,e.first/p.spec.grid.rows+1)==Owner(blocks,e.second/p.spec.grid.rows+1)?1:0;return n;}
  void AutoLayer(Edges pending) {
    AutoRouteRequest request;request.blocks=layout.columns;request.center=layout.center;request.rows=p.spec.grid.rows;request.chi=p.spec.numerics.chi_max;
    std::set<std::pair<Size,Size>> pairs;
    for(const auto& e:pending){auto a=e.first/p.spec.grid.rows+1,b=e.second/p.spec.grid.rows+1;if(a!=b)pairs.insert(std::minmax(a,b));}
    for(const auto& e:pairs)request.pending_edges.push_back({e.first,e.second});
    const auto route=PlanAutoRoute(request);
    const auto ready=[&]() {
      // Keep the existing operation contract: each recorded ZZ batch is a
      // matching, even though all pending Ising ZZ terms commute.
      while(true) {
        std::set<Size> used;Edges selected,remaining;
        for(const auto& e:pending) {
          if(Owner(layout.columns,e.first/p.spec.grid.rows+1)==Owner(layout.columns,e.second/p.spec.grid.rows+1)&&!used.count(e.first)&&!used.count(e.second)) {
            selected.push_back(e);used.insert(e.first);used.insert(e.second);
          } else remaining.push_back(e);
        }
        if(selected.empty())break;
        auto op=Operation(SwapOperationKind::kZZ);op.edges=std::move(selected);op.angle=p.spec.model.J*p.spec.dt;++p.zz_batch_count;Finish(std::move(op));pending=std::move(remaining);
      }
    };
    ready();
    for(const auto& action:route.actions) {
      if(action.kind==AutoRouteActionKind::kMoveCenter){MoveCenter(action.target_center);continue;}
      Route fragment(layout.columns,layout.center,p.max_block_columns);
      if(action.kind==AutoRouteActionKind::kMerge)fragment.Append(Merge(action.index));
      else if(action.kind==AutoRouteActionKind::kSplit)fragment.Append(Split(action.index,action.left_columns,action.right_columns,SwapAbsorbSide::kRight));
      else fragment.Append(Permute(action.index,action.columns));
      Execute(fragment,ready);
    }
    if(!pending.empty()||layout.columns!=route.final_blocks||layout.center!=route.final_center)Fail("automatic route failed completion");
  }
  void Layer(Edges pending,const Edges& next) {
    Size best=0;auto route=Transition(layout.columns,p.spec.partitions[0].columns,layout.center,p.max_block_columns);
    auto score=std::make_tuple(pending.size()-Internal(p.spec.partitions[0].columns,pending),next.size()-Internal(p.spec.partitions[0].columns,next),route.Cost(),Size{0});
    for(Size i=1;i<2;++i) {auto candidate=Transition(layout.columns,p.spec.partitions[i].columns,layout.center,p.max_block_columns);auto candidate_score=std::make_tuple(pending.size()-Internal(p.spec.partitions[i].columns,pending),next.size()-Internal(p.spec.partitions[i].columns,next),candidate.Cost(),i);if(candidate_score<score) {best=i;score=candidate_score;route=std::move(candidate);}}
    const auto target=p.spec.partitions[best].columns;
    const auto ready=[&]() {
      // Group order is first appearance of a block in the original edge list,
      // matching Python insertion-ordered dict (not sorted block indices).
      std::vector<std::pair<Size,Edges>> groups;Edges remaining;
      for(auto edge:pending) {const auto a=Owner(layout.columns,edge.first/p.spec.grid.rows+1),b=Owner(layout.columns,edge.second/p.spec.grid.rows+1);if(a!=b) {remaining.push_back(edge);continue;}auto group=std::find_if(groups.begin(),groups.end(),[a](const auto& item){return item.first==a;});if(group==groups.end())groups.push_back({a,{edge}});else group->second.push_back(edge);}
      if(!groups.empty()) {auto op=Operation(SwapOperationKind::kZZ,groups.front().first);for(auto& group:groups)op.edges.insert(op.edges.end(),group.second.begin(),group.second.end());op.angle=p.spec.model.J*p.spec.dt;++p.zz_batch_count;Finish(std::move(op));}pending=std::move(remaining);
    };
    Execute(route,ready);
    while(!pending.empty()) {
      const auto edge=pending.front();const auto count=pending.size();const auto carrier=Carrier(layout.columns,edge.first/p.spec.grid.rows+1,edge.second/p.spec.grid.rows+1,layout.center,p.max_block_columns);Execute(carrier,ready);if(pending.size()==count)Fail("carrier failed to make gate progress");Execute(Transition(layout.columns,target,layout.center,p.max_block_columns),ready);
    }
  }
  void RX() {auto op=Operation(SwapOperationKind::kRX);op.angle=p.spec.model.h*p.spec.dt;Finish(std::move(op));}
  void Measure(Size completed) {auto op=Operation(SwapOperationKind::kMeasurement);op.step=completed;Finish(std::move(op));}
};
const char* Kind(SwapOperationKind kind) {switch(kind) {case SwapOperationKind::kInitialize:return "initialize";case SwapOperationKind::kMoveCenter:return "center";case SwapOperationKind::kMerge:return "merge";case SwapOperationKind::kPermute:return "permute";case SwapOperationKind::kSplit:return "split";case SwapOperationKind::kRX:return "rx";case SwapOperationKind::kZZ:return "zz";case SwapOperationKind::kMeasurement:return "measurement";}Fail("invalid operation kind");}
torus::Json LayoutJson(const SwapLayout& l) {return {{"columns",l.columns},{"center",l.center},{"bond_bounds",l.bond_bounds},{"physical_cut_bounds",l.physical_cut_bounds},{"physical_dimensions",l.physical_dimensions},{"tensor_elements_bounds",l.tensor_elements_bounds},{"total_elements_bound",l.total_elements_bound}};}
torus::Json SpecJson(const torus::TorusIsingSpec& s) {
  torus::Json partitions=torus::Json::array();for(const auto& p:s.partitions)partitions.push_back({{"name",p.name},{"columns",p.columns}});
  torus::Json initial={{"kind",s.initial.kind}};if(s.initial.kind=="uniform_ry")initial["theta"]=s.initial.theta;
  torus::Json result={{"schema","sam.swap_ising.v1"},{"grid",{{"rows",s.grid.rows},{"columns",s.grid.columns}}},{"hamiltonian",{{"J",s.model.J},{"h",s.model.h}}},{"evolution",{{"dt",s.dt},{"steps",s.steps}}},{"initial_state",initial},{"partitions",partitions},{"numerics",{{"chi_max",s.numerics.chi_max},{"trunc_tol",s.numerics.trunc_tol}}}};
  if(s.automatic_route){result.erase("partitions");result["routing"]={{"mode","auto_pairs"}};}
  return result;
}
torus::Json ProgramJson(const SwapProgram& p,bool fingerprint) {
  torus::Json j={{"schema","sam.swap_program.v1"},{"compiler","two-partition-canonical-carrier.v1"},{"spec",SpecJson(p.spec)},{"initial_layout",LayoutJson(p.initial_layout)},{"operations",torus::Json::array()},{"max_block_columns",p.max_block_columns},{"counts",{{"split",p.split_count},{"merge",p.merge_count},{"permute",p.permute_count},{"center_shifts",p.center_shift_count},{"zz_batches",p.zz_batch_count}}},{"max_tensor_elements_bound",p.max_tensor_elements_bound},{"max_total_elements_bound",p.max_total_elements_bound},{"fingerprint_algorithm","fnv1a64-canonical-json"}};
  if(p.spec.automatic_route)j["compiler"]="automatic-pair-route.v1";
  for(const auto& op:p.operations) {torus::Json edges=torus::Json::array();for(auto e:op.edges)edges.push_back({e.first,e.second});j["operations"].push_back({{"kind",Kind(op.kind)},{"step",op.step},{"matching",op.matching},{"index",op.index},{"target_center",op.target_center},{"columns",op.columns},{"left_columns",op.left_columns},{"right_columns",op.right_columns},{"absorb",op.absorb==SwapAbsorbSide::kLeft?"left":"right"},{"edges",edges},{"angle",op.angle},{"before",LayoutJson(op.before)},{"after",LayoutJson(op.after)},{"matrix_rows_bound",op.matrix_rows_bound},{"matrix_columns_bound",op.matrix_columns_bound},{"factor_rank_bound",op.factor_rank_bound}});}
  if(fingerprint)j["fingerprint"]=p.fingerprint;
  return j;
}
std::string Hash(const std::string& bytes) {std::uint64_t hash=14695981039346656037ULL;for(unsigned char c:bytes)hash=(hash^c)*1099511628211ULL;std::ostringstream out;out<<std::hex<<std::setfill('0')<<std::setw(16)<<hash;return out.str();}
// The ring-spec parser rotates partitions. Decode the same scientific fields
// strictly here while preserving the requested ordered partitions exactly.
torus::TorusIsingSpec ReadSpec(const torus::Json& j) {
  torus::TorusIsingSpec s;
  auto keys=[](const torus::Json& value,std::initializer_list<const char*> names) {if(!value.is_object()||value.size()!=names.size())Fail("missing or extra scientific fields");for(auto name:names)if(!value.contains(name))Fail("missing scientific field");};
  if(j.contains("routing"))keys(j,{"schema","grid","hamiltonian","evolution","initial_state","routing","numerics"});
  else keys(j,{"schema","grid","hamiltonian","evolution","initial_state","partitions","numerics"});
  if(j.at("schema")!="sam.swap_ising.v1")Fail("invalid scientific schema");
  auto integer=[](const torus::Json& value) {if(!value.is_number_integer()||(!value.is_number_unsigned()&&value.get<std::int64_t>()<0))Fail("expected nonnegative integer");const auto n=value.get<std::uint64_t>();if(n>std::numeric_limits<Size>::max())Fail("integer overflow");return static_cast<Size>(n);};
  auto real=[](const torus::Json& value) {if(!value.is_number())Fail("expected real number");return value.get<double>();};
  const auto& grid=j.at("grid");keys(grid,{"rows","columns"});s.grid={integer(grid.at("rows")),integer(grid.at("columns"))};
  const auto& h=j.at("hamiltonian");keys(h,{"J","h"});s.model={real(h.at("J")),real(h.at("h"))};
  const auto& evolution=j.at("evolution");keys(evolution,{"dt","steps"});s.dt=real(evolution.at("dt"));s.steps=integer(evolution.at("steps"));
  const auto& initial=j.at("initial_state");if(!initial.is_object()||!initial.contains("kind")||!initial.at("kind").is_string())Fail("invalid initial state");s.initial.kind=initial.at("kind").get<std::string>();
  if(s.initial.kind=="uniform_ry") {keys(initial,{"kind","theta"});s.initial.theta=real(initial.at("theta"));}else keys(initial,{"kind"});
  const auto& n=j.at("numerics");keys(n,{"chi_max","trunc_tol"});s.numerics={integer(n.at("chi_max")),real(n.at("trunc_tol"))};
  if(j.contains("routing")){
    const auto& route=j.at("routing");keys(route,{"mode"});
    if(route.at("mode")!="auto_pairs")Fail("unknown automatic route mode");
    s.automatic_route=true;
  }else{
    if(!j.at("partitions").is_array())Fail("partitions must be an array");
    for(const auto& q:j.at("partitions")) {keys(q,{"name","columns"});if(!q.at("name").is_string()||!q.at("columns").is_array())Fail("invalid partition fields");torus::Partition p;p.name=q.at("name").get<std::string>();for(const auto& b:q.at("columns")) {if(!b.is_array())Fail("block columns must be an array");SwapColumns block;for(const auto& c:b)block.push_back(integer(c));p.columns.push_back(std::move(block));}s.partitions.push_back(std::move(p));}
  }
  return CheckedSpec(s);
}
}  // namespace
SwapProgram CompileSwapProgram(const torus::TorusIsingSpec& spec) {auto p=Compiler(CheckedSpec(spec)).Run();p.fingerprint=Hash(ProgramJson(p,false).dump());return p;}
torus::TorusIsingSpec ParseSwapIsingSpec(const torus::Json& input) {return ReadSpec(input);}
torus::Json SwapSpecToJson(const torus::TorusIsingSpec& spec) {return SpecJson(CheckedSpec(spec));}
torus::Json ToCanonicalJson(const SwapProgram& program) {ValidateSwapProgram(program);return ProgramJson(program,true);}
void ValidateSwapProgram(const SwapProgram& program) {const auto rebuilt=CompileSwapProgram(program.spec);if(ProgramJson(program,true)!=ProgramJson(rebuilt,true))Fail("program differs from deterministic rebuild");}
SwapProgram ParseAuthenticatedSwapProgram(const torus::Json& saved) {auto p=CompileSwapProgram(ReadSpec(saved.at("spec")));if(saved!=ProgramJson(p,true))Fail("saved program differs from deterministic rebuild");return p;}
torus::Json SwapProgramStructureToJson(const SwapProgram& p) {return ProgramJson(p,true);}
SwapProgram DecodeSwapProgramStructure(const torus::Json& saved) {
  const auto integer=[](const torus::Json& j)->Size {
    if(!j.is_number_integer()||(!j.is_number_unsigned()&&j.get<std::int64_t>()<0)||j.get<std::uint64_t>()>std::numeric_limits<Size>::max())Fail("invalid stored integer");
    return j.get<Size>();
  };
  const auto sizes=[&](const torus::Json& j) {if(!j.is_array())Fail("stored indices must be array");SwapColumns out;for(const auto& v:j)out.push_back(integer(v));return out;};
  const auto blocks=[&](const torus::Json& j) {if(!j.is_array())Fail("stored blocks must be array");SwapBlocks out;for(const auto& v:j)out.push_back(sizes(v));return out;};
  SwapProgram p;p.spec=ReadSpec(saved.at("spec"));
  const auto layout=[&](const torus::Json& j,bool empty) {
    SwapLayout l;l.columns=blocks(j.at("columns"));l.center=integer(j.at("center"));
    l.bond_bounds=sizes(j.at("bond_bounds"));l.physical_cut_bounds=sizes(j.at("physical_cut_bounds"));
    l.physical_dimensions=sizes(j.at("physical_dimensions"));l.tensor_elements_bounds=sizes(j.at("tensor_elements_bounds"));l.total_elements_bound=integer(j.at("total_elements_bound"));
    if(empty){if(LayoutJson(l)!=LayoutJson(SwapLayout{}))Fail("initial before must be empty");}
    else {
      ValidateBlocks(l.columns,p.spec.grid.columns);const auto n=l.columns.size();
      if(l.center>=n||l.bond_bounds.size()!=n+1||l.physical_cut_bounds.size()!=n+1||l.physical_dimensions.size()!=n||l.tensor_elements_bounds.size()!=n||l.bond_bounds.front()!=1||l.bond_bounds.back()!=1)Fail("invalid stored layout dimensions");
      Size total=0,prefix=0;const auto sites=Product(p.spec.grid.rows,p.spec.grid.columns);
      if(l.physical_cut_bounds.front()!=1)Fail("invalid initial physical cut");
      for(Size i=0;i<n;++i){const auto count=Product(l.columns[i].size(),p.spec.grid.rows);const auto d=Pow2(count);
        if(!l.bond_bounds[i]||!l.bond_bounds[i+1]||l.physical_dimensions[i]!=d||l.tensor_elements_bounds[i]!=Product(Product(l.bond_bounds[i],d),l.bond_bounds[i+1]))Fail("invalid stored tensor bounds");
        total=Sum(total,l.tensor_elements_bounds[i]);prefix=Sum(prefix,count);
        if(l.physical_cut_bounds[i+1]!=PhysicalCut(std::min(prefix,sites-prefix)))Fail("invalid stored physical cut");
      }
      if(total!=l.total_elements_bound)Fail("invalid stored total elements");
    }
    if(LayoutJson(l)!=j)Fail("unknown layout fields");
    return l;
  };
  p.initial_layout=layout(saved.at("initial_layout"),false);
  if(p.initial_layout.columns!=p.spec.partitions[0].columns||p.initial_layout.center!=0||!std::all_of(p.initial_layout.bond_bounds.begin(),p.initial_layout.bond_bounds.end(),[](Size n){return n==1;}))Fail("initial layout differs from product state");
  p.max_block_columns=integer(saved.at("max_block_columns"));
  const auto& counts=saved.at("counts");p.split_count=integer(counts.at("split"));p.merge_count=integer(counts.at("merge"));p.permute_count=integer(counts.at("permute"));p.center_shift_count=integer(counts.at("center_shifts"));p.zz_batch_count=integer(counts.at("zz_batches"));
  p.max_tensor_elements_bound=integer(saved.at("max_tensor_elements_bound"));p.max_total_elements_bound=integer(saved.at("max_total_elements_bound"));p.fingerprint=saved.at("fingerprint").get<std::string>();
  const auto& ops=saved.at("operations");if(!ops.is_array()||ops.empty()||ops.size()>kBudget)Fail("invalid stored operation array");
  Size measurements=0,split=0,merge=0,permute=0,center=0,zz=0,max_tensor=0,max_total=0;
  for(const auto& j:ops) {
    SwapOperation op;bool found=false;
    for(auto kind:{SwapOperationKind::kInitialize,SwapOperationKind::kMoveCenter,SwapOperationKind::kMerge,SwapOperationKind::kPermute,SwapOperationKind::kSplit,SwapOperationKind::kRX,SwapOperationKind::kZZ,SwapOperationKind::kMeasurement})if(j.at("kind")==Kind(kind)){op.kind=kind;found=true;break;}
    if(!found)Fail("invalid stored operation kind");
    op.step=integer(j.at("step"));op.matching=integer(j.at("matching"));op.index=integer(j.at("index"));op.target_center=integer(j.at("target_center"));
    op.columns=sizes(j.at("columns"));op.left_columns=sizes(j.at("left_columns"));op.right_columns=sizes(j.at("right_columns"));
    if(j.at("absorb")!="left"&&j.at("absorb")!="right")Fail("invalid stored absorb side");
    op.absorb=j.at("absorb")=="left"?SwapAbsorbSide::kLeft:SwapAbsorbSide::kRight;
    if(!j.at("angle").is_number())Fail("invalid stored angle");
    op.angle=j.at("angle").get<double>();if(!std::isfinite(op.angle))Fail("nonfinite stored angle");
    op.matrix_rows_bound=integer(j.at("matrix_rows_bound"));op.matrix_columns_bound=integer(j.at("matrix_columns_bound"));op.factor_rank_bound=integer(j.at("factor_rank_bound"));
    const bool first=p.operations.empty();op.before=layout(j.at("before"),first);op.after=layout(j.at("after"),false);
    if(first){if(op.kind!=SwapOperationKind::kInitialize||op.step||LayoutJson(op.after)!=LayoutJson(p.initial_layout))Fail("invalid initialization");}
    else {
      if(op.kind==SwapOperationKind::kInitialize||LayoutJson(op.before)!=LayoutJson(p.operations.back().after)||op.index>=op.before.columns.size())Fail("broken operation continuity/index");
      auto expected=op.before.columns;auto bonds=op.before.bond_bounds;auto target=op.before.center;const auto i=op.index;
      switch(op.kind) {
        case SwapOperationKind::kMoveCenter:
          if(i!=target||op.target_center>=expected.size()||Distance(i,op.target_center)!=1||!op.matrix_rows_bound||!op.matrix_columns_bound||!op.factor_rank_bound)Fail("invalid center transition");
          {const bool right=op.target_center>i;const auto rows=right?Product(bonds[i],op.before.physical_dimensions[i]):bonds[i];const auto cols=right?bonds[i+1]:Product(op.before.physical_dimensions[i],bonds[i+1]);if(op.matrix_rows_bound!=rows||op.matrix_columns_bound!=cols||op.factor_rank_bound!=std::min(rows,cols))Fail("center matrix dimensions differ");}
          bonds[std::max(i,op.target_center)]=op.factor_rank_bound;target=op.target_center;++center;break;
        case SwapOperationKind::kMerge:
          if(i+1>=expected.size()||(target!=i&&target!=i+1))Fail("invalid merge transition");
          expected[i]=Join(expected[i],expected[i+1]);expected.erase(expected.begin()+static_cast<std::ptrdiff_t>(i+1));bonds.erase(bonds.begin()+static_cast<std::ptrdiff_t>(i+1));target=i;++merge;break;
        case SwapOperationKind::kSplit:
          if(target!=i||op.left_columns.empty()||op.right_columns.empty()||Join(op.left_columns,op.right_columns)!=expected[i]||!op.matrix_rows_bound||!op.matrix_columns_bound||!op.factor_rank_bound||op.factor_rank_bound>p.spec.numerics.chi_max)Fail("invalid split transition");
          {const auto rows=Product(bonds[i],Pow2(Product(p.spec.grid.rows,op.left_columns.size()))),cols=Product(bonds[i+1],Pow2(Product(p.spec.grid.rows,op.right_columns.size())));if(op.matrix_rows_bound!=rows||op.matrix_columns_bound!=cols||op.factor_rank_bound!=std::min({rows,cols,p.spec.numerics.chi_max}))Fail("split matrix dimensions differ");}
          expected[i]=op.left_columns;expected.insert(expected.begin()+static_cast<std::ptrdiff_t>(i+1),op.right_columns);bonds.insert(bonds.begin()+static_cast<std::ptrdiff_t>(i+1),op.factor_rank_bound);target=i+(op.absorb==SwapAbsorbSide::kRight?1:0);++split;break;
        case SwapOperationKind::kPermute:
          if(!SameSet(op.columns,expected[i]))Fail("invalid permutation transition");
          expected[i]=op.columns;++permute;break;
        case SwapOperationKind::kZZ:++zz;break;
        default:break;
      }
      if(expected!=op.after.columns||bonds!=op.after.bond_bounds||target!=op.after.center)Fail("stored transition does not match operation");
    }
    if(!j.at("edges").is_array())Fail("invalid edge array");
    std::set<Size> used;
    for(const auto& e:j.at("edges")){if(!e.is_array()||e.size()!=2)Fail("invalid edge");const auto a=integer(e[0]),b=integer(e[1]);if(a>=Product(p.spec.grid.rows,p.spec.grid.columns)||b>=Product(p.spec.grid.rows,p.spec.grid.columns)||a==b||!used.insert(a).second||!used.insert(b).second)Fail("invalid edge sites");if(Owner(op.after.columns,a/p.spec.grid.rows+1)!=Owner(op.after.columns,b/p.spec.grid.rows+1))Fail("edge crosses block");op.edges.push_back({a,b});}
    if(op.kind!=SwapOperationKind::kZZ&&!op.edges.empty())Fail("edges on non-ZZ operation");
    if(op.kind==SwapOperationKind::kZZ&&(op.edges.empty()||op.angle!=p.spec.model.J*p.spec.dt))Fail("ZZ angle/edges differ");
    if(op.kind==SwapOperationKind::kRX&&op.angle!=p.spec.model.h*p.spec.dt)Fail("RX angle differs");
    if(op.kind!=SwapOperationKind::kRX&&op.kind!=SwapOperationKind::kZZ&&op.angle!=0)Fail("angle on nongate operation");
    if(op.kind!=SwapOperationKind::kMoveCenter&&op.kind!=SwapOperationKind::kSplit&&(op.matrix_rows_bound||op.matrix_columns_bound||op.factor_rank_bound))Fail("factor bounds on nonfactor operation");
    if(op.kind==SwapOperationKind::kMeasurement){if(op.step!=measurements||op.step>p.spec.steps)Fail("measurement cadence differs");++measurements;}
    else if(!first&&(measurements==0||op.step!=measurements-1||op.step>=p.spec.steps))Fail("operation step cadence differs");
    for(const auto& b:op.after.columns)if(b.size()>p.max_block_columns)Fail("block exceeds stored maximum");
    max_total=std::max(max_total,op.after.total_elements_bound);for(auto n:op.after.tensor_elements_bounds)max_tensor=std::max(max_tensor,n);
    p.operations.push_back(std::move(op));
  }
  if(measurements!=p.spec.steps+1||p.operations.back().kind!=SwapOperationKind::kMeasurement||split!=p.split_count||merge!=p.merge_count||permute!=p.permute_count||center!=p.center_shift_count||zz!=p.zz_batch_count||max_tensor!=p.max_tensor_elements_bound||max_total!=p.max_total_elements_bound)Fail("stored program totals differ");
  if(ProgramJson(p,true)!=saved||p.fingerprint!=Hash(ProgramJson(p,false).dump()))Fail("stored program fields or content identity differ");
  return p;
}
}
