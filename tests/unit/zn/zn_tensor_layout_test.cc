#include "symmetry/zn_tensor_layout.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using namespace sam::symmetry;
namespace {
std::size_t checks=0;
double max_error=0;
void Check(bool ok,const std::string& text) {
  ++checks;
  if(!ok)throw std::runtime_error(text);
}
void Near(ZnComplex a,ZnComplex b,const char* text) {
  const auto error=std::abs(a-b);max_error=std::max(max_error,error);
  Check(std::isfinite(error)&&error<1e-10,text);
}
template<class F>void Reject(F f,const char* text) {
  bool rejected=false;
  try{f();}catch(const std::invalid_argument&){rejected=true;}
  Check(rejected,text);
}
template<class F>void Overflow(F f,const char* text) {
  bool rejected=false;
  try{f();}catch(const std::overflow_error&){rejected=true;}
  Check(rejected,text);
}
ZnComplex Value(std::size_t i) {
  return {std::sin(0.37*(i+1)),std::cos(0.19*(i+3))};
}
bool Equal(const ZnTwoColumnCoordinates& a,const ZnTwoColumnCoordinates& b) {
  return a.left_charge==b.left_charge&&a.left_index==b.left_index&&
    a.first_charge==b.first_charge&&a.first_index==b.first_index&&
    a.second_charge==b.second_charge&&a.second_index==b.second_index&&
    a.right_charge==b.right_charge&&a.right_index==b.right_index;
}
void TensorCoverage(const ZnTensorLayout& tensor) {
  const auto n=tensor.order();std::vector<bool> seen(tensor.elements());
  std::size_t expected=0;
  for(std::size_t ql=0;ql<n;++ql)for(std::size_t k=0;k<n;++k)for(std::size_t qr=0;qr<n;++qr) {
    if(qr!=(ql+k)%n)continue;
    for(std::size_t l=0;l<tensor.left().multiplicity(ql);++l)
      for(std::size_t p=0;p<tensor.physical().multiplicity(k);++p)
        for(std::size_t r=0;r<tensor.right().multiplicity(qr);++r) {
          const auto at=tensor.element_offset(ql,l,k,p,r);
          Check(at<seen.size()&&!seen[at],"one-site tensor injectivity");
          seen[at]=true;++expected;
        }
  }
  Check(expected==tensor.elements(),"one-site count");
  Check(std::all_of(seen.begin(),seen.end(),[](bool x){return x;}),"one-site surjectivity");
}
std::vector<ZnComplex> ContractTiles(const ZnTensorLayout& a,const ZnTensorLayout& b,
    const ZnTwoColumnLayout& merged,const ZnVector& av,const ZnVector& bv) {
  ZnVector output(merged.elements());
  for(const auto& t:ZnMergeTiles(a,b,merged)) {
    for(std::size_t j=0;j<t.columns;++j)for(std::size_t i=0;i<t.rows;++i)
      for(std::size_t k=0;k<t.inner;++k)
        output[t.destination_offset+i+t.destination_ld*j]+=
          av[t.left_offset+i+t.left_ld*k]*bv[t.right_offset+k+t.right_ld*j];
  }
  return output;
}
void Case(const ZnChargeSpace& left,const ZnChargeSpace& p1,const ZnChargeSpace& mid,
          const ZnChargeSpace& p2,const ZnChargeSpace& right) {
  const ZnTensorLayout a(left,p1,mid),b(mid,p2,right);
  TensorCoverage(a);TensorCoverage(b);
  const auto merged=ZnTwoColumnLayout::Adjacent(a,b);const auto n=merged.order();
  std::vector<bool> seen(merged.elements());std::size_t expected=0;
  ZnVector av(a.elements()),bv(b.elements());
  for(std::size_t i=0;i<av.size();++i)av[i]=Value(i);
  for(std::size_t i=0;i<bv.size();++i)bv[i]=Value(i+13);
  const auto contracted=ContractTiles(a,b,merged,av,bv);
  for(std::size_t ql=0;ql<n;++ql)for(std::size_t k1=0;k1<n;++k1)
    for(std::size_t k2=0;k2<n;++k2)for(std::size_t qr=0;qr<n;++qr) {
      if(qr!=(ql+k1+k2)%n)continue;
      for(std::size_t l=0;l<left.multiplicity(ql);++l)
        for(std::size_t x=0;x<p1.multiplicity(k1);++x)
          for(std::size_t y=0;y<p2.multiplicity(k2);++y)
            for(std::size_t r=0;r<right.multiplicity(qr);++r) {
              const ZnTwoColumnCoordinates c{ql,l,k1,x,k2,y,qr,r};
              const auto at=merged.locate(c);
              Check(at.offset<seen.size()&&!seen[at.offset],"fusion injectivity");
              seen[at.offset]=true;++expected;
              Check(Equal(c,merged.expand(at.charge,at.row,at.column)),"fusion inverse");
              const auto& sector=merged.sector(at.charge);
              Check(at.offset==sector.offset+at.row+sector.rows*at.column,"fusion matrix layout");
              ZnComplex reference{};
              const auto qm=(ql+k1)%n;
              for(std::size_t m=0;m<mid.multiplicity(qm);++m)
                reference+=av[a.element_offset(ql,l,k1,x,m)]*bv[b.element_offset(qm,m,k2,y,r)];
              Near(reference,contracted[at.offset],"merge GEMM stride reference");
            }
    }
  Check(expected==merged.elements(),"fused total count");
  Check(std::all_of(seen.begin(),seen.end(),[](bool x){return x;}),"fusion surjectivity");
  std::vector<std::size_t> kept;
  for(const auto& s:merged.sectors())kept.push_back(std::min({s.rows,s.columns,std::size_t{2}}));
  // Explicitly preserve an empty middle sector even if its matrix is nonempty.
  if(n>1)kept[1]=0;
  const auto split=ZnSplitLayouts(merged,ZnChargeSpace(kept));
  TensorCoverage(split.left);TensorCoverage(split.right);
  std::vector<ZnVector> u(n),vh(n);
  for(const auto& s:merged.sectors()) {
    u[s.charge].resize(s.rows*kept[s.charge]);
    vh[s.charge].resize(kept[s.charge]*s.columns);
    for(std::size_t i=0;i<u[s.charge].size();++i)u[s.charge][i]=Value(i+37*s.charge);
    for(std::size_t i=0;i<vh[s.charge].size();++i)vh[s.charge][i]=Value(i+59*s.charge);
  }
  ZnVector la(split.left.elements()),rb(split.right.elements());
  std::vector<unsigned> lc(la.size()),rc(rb.size());
  for(const auto& t:split.left_transfers)for(std::size_t j=0;j<t.columns;++j)
    for(std::size_t i=0;i<t.rows;++i) {
      const auto dest=t.destination_offset+i+t.destination_ld*j;
      Check(dest<la.size(),"split U destination bounds");++lc[dest];
      la[dest]=u[t.charge][t.source_row+i+t.source_ld*(t.source_column+j)];
    }
  for(const auto& t:split.right_transfers)for(std::size_t j=0;j<t.columns;++j)
    for(std::size_t i=0;i<t.rows;++i) {
      const auto dest=t.destination_offset+i+t.destination_ld*j;
      Check(dest<rb.size(),"split Vh destination bounds");++rc[dest];
      rb[dest]=vh[t.charge][t.source_row+i+t.source_ld*(t.source_column+j)];
    }
  Check(std::all_of(lc.begin(),lc.end(),[](unsigned x){return x==1;}),"split U exact coverage");
  Check(std::all_of(rc.begin(),rc.end(),[](unsigned x){return x==1;}),"split Vh exact coverage");
  const auto recombined=ContractTiles(split.left,split.right,merged,la,rb);
  for(const auto& s:merged.sectors())for(std::size_t j=0;j<s.columns;++j)
    for(std::size_t i=0;i<s.rows;++i) {
      ZnComplex reference{};
      for(std::size_t k=0;k<kept[s.charge];++k)
        reference+=u[s.charge][i+s.rows*k]*vh[s.charge][k+kept[s.charge]*j];
      Near(reference,recombined[s.offset+i+s.rows*j],"split-scatter merge equivalence");
    }
  Check(a.bytes(16)==16*a.elements(),"tensor byte count");
  Check(merged.bytes(16)==16*merged.elements(),"merged byte count");
  std::cout<<"{\"order\":"<<n<<",\"left_elements\":"<<a.elements()
    <<",\"right_elements\":"<<b.elements()<<",\"merged_elements\":"<<merged.elements()
    <<",\"merge_tiles\":"<<ZnMergeTiles(a,b,merged).size()<<"}\n";
}
void Observable(std::size_t rows) {
  const ZnColumnBasis b(rows);const auto z=ZnColumnTotalZWeights(b),z2=ZnColumnTotalZSquaredWeights(b);
  ZnVector state(b.dimension());for(std::size_t i=0;i<state.size();++i)state[i]=Value(i);
  auto expected=b.to_computational(state),expected2=expected;
  for(std::size_t x=0;x<expected.size();++x) {
    double m=0;for(std::size_t r=0;r<rows;++r)m+=((x>>r)&1)?-1:1;
    expected[x]*=m;expected2[x]*=m*m;
  }
  auto actual=state,actual2=state;
  for(std::size_t i=0;i<state.size();++i) {actual[i]*=z[i];actual2[i]*=z2[i];}
  actual=b.to_computational(actual);actual2=b.to_computational(actual2);
  for(std::size_t i=0;i<state.size();++i) {
    Near(expected[i],actual[i],"total Z diagonal representation");
    Near(expected2[i],actual2[i],"total Z squared includes cross terms");
  }
}
}
int main() {
  try {
    Case(ZnChargeSpace({2,0,1}),ZnChargeSpace({2,1,0}),ZnChargeSpace({2,0,3}),
         ZnChargeSpace({1,2,1}),ZnChargeSpace({0,1,2}));
    Case(ZnChargeSpace({0,1,2,0}),ZnChargeSpace({1,0,2,1}),ZnChargeSpace({0,0,0,0}),
         ZnChargeSpace({0,2,0,1}),ZnChargeSpace({1,0,0,2}));
    Case(ZnChargeSpace({0,0,0}),ZnChargeSpace({1,1,1}),ZnChargeSpace({1,0,0}),
         ZnChargeSpace({1,2,3}),ZnChargeSpace({1,1,1}));
    Case(ZnChargeSpace({1}),ZnChargeSpace({2}),ZnChargeSpace({2}),
         ZnChargeSpace({3}),ZnChargeSpace({2}));
    const ZnColumnBasis b7(7);
    Case(ZnChargeSpace({2,0,1,0,0,0,0}),ZnChargeSpace::Physical(b7),
         ZnChargeSpace({1,0,2,0,1,0,0}),ZnChargeSpace::Physical(b7),
         ZnChargeSpace({1,0,0,0,1,0,0}));
    Observable(3);Observable(4);Observable(7);
    const auto max=std::numeric_limits<std::size_t>::max();
    Reject([]{ZnChargeSpace s({});},"zero cyclic order");
    Overflow([&]{ZnChargeSpace s({max,1,0});},"space prefix overflow");
    Overflow([&]{ZnTensorLayout t(ZnChargeSpace({max,0,0}),ZnChargeSpace({2,0,0}),ZnChargeSpace({1,0,0}));},"tensor product overflow");
    Overflow([&]{ZnTensorLayout t(ZnChargeSpace({max/2+1,max/2,0}),ZnChargeSpace({1,1,0}),ZnChargeSpace({1,1,1}));},"tensor sum overflow");
    const ZnTensorLayout large(ZnChargeSpace({max,0,0}),ZnChargeSpace({1,0,0}),ZnChargeSpace({1,0,0}));
    Check(large.elements()==max,"metadata-only maximum tensor");
    Overflow([&]{large.bytes(2);},"tensor byte overflow");
    const ZnTwoColumnLayout huge(ZnChargeSpace({max,0,0}),ZnChargeSpace({1,0,0}),ZnChargeSpace({1,0,0}),ZnChargeSpace({1,0,0}));
    Check(huge.elements()==max,"metadata-only maximum fused tensor");
    Overflow([&]{huge.bytes(2);},"fused byte overflow");
    Overflow([&]{ZnTwoColumnLayout t(ZnChargeSpace({max,0,0}),ZnChargeSpace({2,0,0}),ZnChargeSpace({1,0,0}),ZnChargeSpace({1,0,0}));},"fusion row overflow");
    Reject([]{ZnTensorLayout t(ZnChargeSpace({1}),ZnChargeSpace({1,0}),ZnChargeSpace({1}));},"incompatible group orders");
    const ZnChargeSpace s({1,0,0});
    const ZnTensorLayout t(s,s,s);
    Reject([&]{t.element_offset(0,1,0,0,0);},"multiplicity bound");
    Reject([&]{t.element_offset(0,0,1,0,0);},"empty tensor block");
    Reject([&]{t.block(3,0);},"invalid charge");
    const auto pair=ZnTwoColumnLayout::Adjacent(t,t);
    Reject([&]{pair.locate({0,0,0,0,0,0,1,0});},"forbidden fused charge");
    Reject([&]{pair.expand(0,1,0);},"fused matrix bounds");
    Reject([&]{ZnSplitLayouts(pair,ZnChargeSpace({2,0,0}));},"rank exceeds matrix");
    Reject([&]{ZnSplitLayouts(pair,ZnChargeSpace({0,1,0}));},"rank in empty sector");
    const ZnTensorLayout other(s,s,ZnChargeSpace({2,0,0}));
    Reject([&]{ZnTwoColumnLayout::Adjacent(other,t);},"shared bond mismatch");
    std::cout<<"{\"status\":\"passed\",\"checks\":"<<checks<<",\"max_error\":"<<max_error
      <<",\"scope\":\"block_layout_fusion_merge_split_and_column_observables\"}\n";
    return 0;
  }catch(const std::exception& e) { std::cerr<<"FAILED: "<<e.what()<<"\n";return 1; }
}