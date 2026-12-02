#ifndef SAM_MEASUREMENT_CONTRACTION_QUERY_GRAPH_H_
#define SAM_MEASUREMENT_CONTRACTION_QUERY_GRAPH_H_

#include "measurement/distributed_transfer.h"
#include "local/local_errors.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace sam::measurement {

struct ContractionGraphOutput final {
  std::size_t query_id;
  sam::Complex coefficient;
};
struct ContractionGraphNode final {
  std::size_t block;
  ContractionQuery query;
  std::vector<std::size_t> children;
  std::vector<ContractionGraphOutput> outputs;
};
struct ContractionQueryGraph final {
  std::vector<ContractionGraphNode> nodes;
  std::vector<std::size_t> roots;
  std::size_t original_query_count = 0;
};

namespace query_graph_detail {
inline void Require(bool valid, const char* message) {
  if (!valid) throw local::LocalInputError(message);
}
inline unsigned SpinCode(LocalSpinOp op) {
  switch(op) {
    case LocalSpinOp::kIdentity: return 0;
    case LocalSpinOp::kSx: return 1;
    case LocalSpinOp::kSy: return 2;
    case LocalSpinOp::kSz: return 3;
  }
  throw local::LocalInputError("query graph invalid spin operator");
}
using SiteMap = std::map<std::size_t,std::size_t>;
inline SiteMap ValidateSites(const std::vector<std::vector<std::size_t>>& blocks) {
  SiteMap sites;
  for(std::size_t b=0;b<blocks.size();++b) {
    Require(!blocks[b].empty(),"query graph empty physical block");
    (void)local::CheckedPowerOfTwo(blocks[b].size());
    for(auto site:blocks[b])
      Require(sites.emplace(site,b).second,"query graph duplicate physical site");
  }
  return sites;
}
struct Canonical final {
  ContractionQuery query;
  sam::Complex coefficient = 1.;
  std::size_t last = 0;
};
inline Canonical Canonicalize(const ContractionQuery& input,
    const std::vector<std::vector<std::size_t>>& blocks, const SiteMap& sites) {
  Require(!blocks.empty(),"query graph requires a physical block");
  Canonical out{{input.kind,{},{}},1.,0};
  if(input.kind==ContractionQuery::Kind::kAmplitude) {
    Require(input.operators.empty(),"amplitude query cannot contain operators");
    Require(input.physical_indices.size()==blocks.size(),"amplitude block count mismatch");
    for(std::size_t b=0;b<blocks.size();++b)
      Require(input.physical_indices[b]<local::CheckedPowerOfTwo(blocks[b].size()),
              "amplitude physical index out of range");
    out.query.physical_indices=input.physical_indices;
    out.last=blocks.size()-1;
    return out;
  }
  Require(input.kind==ContractionQuery::Kind::kExpectation,"query graph invalid query kind");
  Require(input.physical_indices.empty(),"expectation query cannot contain physical indices");
  std::map<std::size_t,unsigned> words;
  for(const auto& op:input.operators) {
    Require(sites.find(op.site_id)!=sites.end(),"query graph unknown operator site");
    const auto a=SpinCode(op.op);
    if(a==0) continue;
    auto& b=words[op.site_id];
    // Requests list the first-applied (rightmost) operator first: multiply a*b.
    // Store S, not Pauli: equal products give I/4, unequal give +/-i*S/2.
    if(b==0) b=a;
    else if(a==b) {b=0;out.coefficient*=.25;}
    else {
      const bool positive=(a==1 && b==2)||(a==2 && b==3)||(a==3 && b==1);
      out.coefficient*=sam::Complex(0.,positive?.5:-.5);
      b=6-a-b;
    }
    if(!std::isfinite(out.coefficient.real()) || !std::isfinite(out.coefficient.imag()))
      throw local::NumericalFailure("query graph nonfinite scalar coefficient");
  }
  out.query.operators.reserve(words.size());
  for(const auto& word:words) if(word.second!=0) {
    const LocalSpinOp op=word.second==1?LocalSpinOp::kSx:
                         word.second==2?LocalSpinOp::kSy:LocalSpinOp::kSz;
    out.query.operators.push_back({word.first,op});
    out.last=std::max(out.last,sites.at(word.first));
  }
  return out;
}
struct Key final {
  std::size_t parent;
  ContractionQuery::Kind kind;
  std::vector<std::size_t> words;
  bool operator<(const Key& other) const {
    return std::tie(parent,kind,words)<std::tie(other.parent,other.kind,other.words);
  }
};
}  // namespace query_graph_detail

// Conservative admission bound BEFORE construction. No query or state copies here.
// At most Q*B nodes/keys; each unique node owns the API's full representative query.
// Include vector growth (4x), transient canonical/site maps, key words, map links,
// and 256 bytes per allocation for supported standard-library allocator metadata.
// This is application workspace admission, not an OS/cgroup memory measurement.
inline std::size_t ContractionQueryGraphBytes(const std::vector<ContractionQuery>& queries,
    const std::vector<std::vector<std::size_t>>& block_sites) {
  using local::CheckedAdd;
  using local::CheckedMultiply;
  const auto node_count=CheckedMultiply({queries.size(),block_sites.size()});
  std::size_t sites=0,query_payload=0,max_ops=0;
  for(const auto& block:block_sites) {
    (void)local::CheckedPowerOfTwo(block.size());
    sites=CheckedAdd({sites,block.size()});
  }
  for(const auto& query:queries) {
    max_ops=std::max(max_ops,query.operators.size());
    query_payload=CheckedAdd({query_payload,
      CheckedMultiply({query.operators.size(),sizeof(SiteOperator)}),
      CheckedMultiply({query.physical_indices.size(),sizeof(std::size_t)})});
  }
  return CheckedAdd({sizeof(ContractionQueryGraph),
    CheckedMultiply({node_count,CheckedAdd({sizeof(ContractionGraphNode),
      sizeof(query_graph_detail::Key),sizeof(std::size_t),1024})}),
    CheckedMultiply({4,block_sites.size(),query_payload}),
    CheckedMultiply({queries.size(),4,CheckedAdd({sizeof(ContractionGraphOutput),sizeof(std::size_t),256})}),
    CheckedMultiply({sites,CheckedAdd({sizeof(std::pair<const std::size_t,std::size_t>),256})}),
    CheckedMultiply({max_ops,CheckedAdd({sizeof(SiteOperator),sizeof(std::pair<const std::size_t,unsigned>),512})}),
    CheckedMultiply({block_sites.size(),sizeof(std::size_t)}),1024});
}

inline ContractionQueryGraph BuildContractionQueryGraph(
    const std::vector<ContractionQuery>& queries,
    const std::vector<std::vector<std::size_t>>& block_sites) {
  using namespace query_graph_detail;
  (void)ContractionQueryGraphBytes(queries,block_sites);
  const auto sites=ValidateSites(block_sites);
  ContractionQueryGraph graph;
  graph.original_query_count=queries.size();
  graph.nodes.reserve(local::CheckedMultiply({queries.size(),block_sites.size()}));
  graph.roots.reserve(queries.size());
  std::map<Key,std::size_t> index;
  constexpr auto root=std::numeric_limits<std::size_t>::max();
  for(std::size_t id=0;id<queries.size();++id) {
    const auto canonical=Canonicalize(queries[id],block_sites,sites);
    auto parent=root;
    for(std::size_t b=0;b<=canonical.last;++b) {
      Key key{parent,canonical.query.kind,{}};
      if(canonical.query.kind==ContractionQuery::Kind::kAmplitude)
        key.words.push_back(canonical.query.physical_indices[b]);
      else for(const auto& op:canonical.query.operators) if(sites.at(op.site_id)==b) {
        key.words.push_back(op.site_id); key.words.push_back(SpinCode(op.op));
      }
      const auto found=index.find(key);
      std::size_t node;
      if(found!=index.end()) node=found->second;
      else {
        node=graph.nodes.size();
        graph.nodes.push_back({b,canonical.query,{},{}});
        index.emplace(std::move(key),node);
        if(parent==root) graph.roots.push_back(node);
        else graph.nodes[parent].children.push_back(node);
      }
      parent=node;
    }
    auto& terminal=graph.nodes[parent];
    // A shared prefix may first have been introduced by a longer query. Use a
    // closing representative here; all terminal aliases have the same full word.
    if(terminal.outputs.empty()) terminal.query=canonical.query;
    terminal.outputs.push_back({id,canonical.coefficient});
  }
  return graph;
}

}  // namespace sam::measurement
#endif  // SAM_MEASUREMENT_CONTRACTION_QUERY_GRAPH_H_
