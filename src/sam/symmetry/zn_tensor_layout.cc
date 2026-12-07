#include "symmetry/zn_tensor_layout.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sam::symmetry {
namespace {
void Require(bool valid,const char* message) {
  if(!valid)throw std::invalid_argument(message);
}
std::size_t Add(std::size_t a,std::size_t b) {
  if(b>std::numeric_limits<std::size_t>::max()-a)
    throw std::overflow_error("Zn layout addition overflow");
  return a+b;
}
std::size_t Mul(std::size_t a,std::size_t b) {
  if(a&&b>std::numeric_limits<std::size_t>::max()/a)
    throw std::overflow_error("Zn layout multiplication overflow");
  return a*b;
}
std::size_t ChargeAdd(std::size_t a,std::size_t b,std::size_t n) {
  // Both inputs are already validated. Avoid a+b overflow.
  return a>=n-b?a-(n-b):a+b;
}
std::size_t ChargeSubtract(std::size_t a,std::size_t b,std::size_t n) {
  return a>=b?a-b:n-(b-a);
}
void SameOrder(const ZnChargeSpace& a,const ZnChargeSpace& b) {
  Require(a.order()==b.order(),"Zn charge spaces have different cyclic orders");
}
const ZnRowFusion& RowFusion(const ZnTwoColumnSector& sector,std::size_t q) {
  const auto it=std::find_if(sector.row_fusions.begin(),sector.row_fusions.end(),
      [q](const ZnRowFusion& x){return x.left_charge==q;});
  Require(it!=sector.row_fusions.end(),"Zn row fusion absent");
  return *it;
}
const ZnColumnFusion& ColumnFusion(const ZnTwoColumnSector& sector,std::size_t k) {
  const auto it=std::find_if(sector.column_fusions.begin(),sector.column_fusions.end(),
      [k](const ZnColumnFusion& x){return x.physical_charge==k;});
  Require(it!=sector.column_fusions.end(),"Zn column fusion absent");
  return *it;
}
std::size_t MatrixOffset(const ZnTwoColumnSector& sector,std::size_t row,std::size_t column) {
  Require(row<sector.rows&&column<sector.columns,"Zn sector matrix index out of range");
  return Add(sector.offset,Add(row,Mul(sector.rows,column)));
}
}
ZnChargeSpace::ZnChargeSpace(std::vector<std::size_t> multiplicities)
    :multiplicities_(std::move(multiplicities)),offsets_{0} {
  Require(!multiplicities_.empty(),"Zn charge space has zero cyclic order");
  for(const auto count:multiplicities_)offsets_.push_back(Add(offsets_.back(),count));
}
ZnChargeSpace ZnChargeSpace::Physical(const ZnColumnBasis& basis) {
  std::vector<std::size_t> counts;
  for(std::size_t q=0;q<basis.rows();++q)counts.push_back(basis.charge_size(q));
  return ZnChargeSpace(std::move(counts));
}
std::size_t ZnChargeSpace::multiplicity(std::size_t q)const {
  Require(q<order(),"Zn charge out of range");return multiplicities_[q];
}
std::size_t ZnChargeSpace::offset(std::size_t q)const {
  Require(q<order(),"Zn charge out of range");return offsets_[q];
}
std::size_t ZnChargeSpace::index(std::size_t q,std::size_t local)const {
  Require(local<multiplicity(q),"Zn multiplicity index out of range");return Add(offset(q),local);
}
bool ZnChargeSpace::operator==(const ZnChargeSpace& other)const {
  return multiplicities_==other.multiplicities_;
}

ZnTensorLayout::ZnTensorLayout(ZnChargeSpace left,ZnChargeSpace physical,ZnChargeSpace right)
    :left_(std::move(left)),physical_(std::move(physical)),right_(std::move(right)) {
  SameOrder(left_,physical_);SameOrder(left_,right_);
  for(std::size_t q=0;q<order();++q)for(std::size_t k=0;k<order();++k) {
    const auto qr=ChargeAdd(q,k,order());
    const auto dl=left_.multiplicity(q),dp=physical_.multiplicity(k),dr=right_.multiplicity(qr);
    if(!dl||!dp||!dr)continue;
    const auto count=Mul(Mul(dl,dp),dr);
    blocks_.push_back({q,k,qr,dl,dp,dr,elements_,count});
    elements_=Add(elements_,count);
  }
}
ZnTensorLayout::ZnTensorLayout(const ZnColumnBasis& b,ZnChargeSpace left,ZnChargeSpace right)
    :ZnTensorLayout(std::move(left),ZnChargeSpace::Physical(b),std::move(right)) {}
std::size_t ZnTensorLayout::bytes(std::size_t element_bytes)const {
  Require(element_bytes>0,"Zn element byte size must be positive");return Mul(elements_,element_bytes);
}
const ZnTensorBlock* ZnTensorLayout::block(std::size_t q,std::size_t k)const {
  left_.multiplicity(q);physical_.multiplicity(k);
  const auto it=std::find_if(blocks_.begin(),blocks_.end(),[q,k](const ZnTensorBlock& b) {
    return b.left_charge==q&&b.physical_charge==k;
  });
  return it==blocks_.end()?nullptr:&*it;
}
std::size_t ZnTensorLayout::element_offset(std::size_t q,std::size_t l,
    std::size_t k,std::size_t p,std::size_t r)const {
  const auto* b=block(q,k);Require(b,"Zn tensor block is empty");
  Require(l<b->left_size&&p<b->physical_size&&r<b->right_size,"Zn tensor block index out of range");
  return Add(b->offset,Add(l,Mul(b->left_size,Add(p,Mul(b->physical_size,r)))));
}

ZnTwoColumnLayout::ZnTwoColumnLayout(ZnChargeSpace left,ZnChargeSpace first,
    ZnChargeSpace second,ZnChargeSpace right)
    :left_(std::move(left)),first_(std::move(first)),second_(std::move(second)),right_(std::move(right)) {
  SameOrder(left_,first_);SameOrder(left_,second_);SameOrder(left_,right_);
  for(std::size_t qm=0;qm<order();++qm) {
    ZnTwoColumnSector s;s.charge=qm;s.offset=elements_;
    for(std::size_t ql=0;ql<order();++ql) {
      const auto k=ChargeSubtract(qm,ql,order());
      const auto dl=left_.multiplicity(ql),dp=first_.multiplicity(k);
      if(!dl||!dp)continue;
      const auto count=Mul(dl,dp);
      s.row_fusions.push_back({ql,k,dl,dp,s.rows,count});s.rows=Add(s.rows,count);
    }
    for(std::size_t k=0;k<order();++k) {
      const auto qr=ChargeAdd(qm,k,order());
      const auto dp=second_.multiplicity(k),dr=right_.multiplicity(qr);
      if(!dp||!dr)continue;
      const auto count=Mul(dp,dr);
      s.column_fusions.push_back({k,qr,dp,dr,s.columns,count});s.columns=Add(s.columns,count);
    }
    s.elements=Mul(s.rows,s.columns);elements_=Add(elements_,s.elements);
    sectors_.push_back(std::move(s));
  }
}
ZnTwoColumnLayout ZnTwoColumnLayout::Adjacent(const ZnTensorLayout& a,const ZnTensorLayout& b) {
  Require(a.right()==b.left(),"Zn adjacent tensors disagree on shared bond");
  return ZnTwoColumnLayout(a.left(),a.physical(),b.physical(),b.right());
}
const ZnTwoColumnSector& ZnTwoColumnLayout::sector(std::size_t q)const {
  Require(q<order(),"Zn middle charge out of range");return sectors_[q];
}
std::size_t ZnTwoColumnLayout::bytes(std::size_t element_bytes)const {
  Require(element_bytes>0,"Zn element byte size must be positive");return Mul(elements_,element_bytes);
}
ZnTwoColumnLocation ZnTwoColumnLayout::locate(const ZnTwoColumnCoordinates& c)const {
  Require(c.left_index<left_.multiplicity(c.left_charge)&&
      c.first_index<first_.multiplicity(c.first_charge)&&
      c.second_index<second_.multiplicity(c.second_charge)&&
      c.right_index<right_.multiplicity(c.right_charge),"Zn fused coordinate out of range");
  const auto qm=ChargeAdd(c.left_charge,c.first_charge,order());
  Require(c.right_charge==ChargeAdd(qm,c.second_charge,order()),"Zn fused coordinate violates charge");
  const auto& s=sector(qm);const auto& r=RowFusion(s,c.left_charge);
  const auto& col=ColumnFusion(s,c.second_charge);
  const auto row=Add(r.offset,Add(c.left_index,Mul(r.left_size,c.first_index)));
  const auto column=Add(col.offset,Add(c.second_index,Mul(col.physical_size,c.right_index)));
  return {qm,row,column,MatrixOffset(s,row,column)};
}
ZnTwoColumnCoordinates ZnTwoColumnLayout::expand(std::size_t q,std::size_t row,std::size_t col)const {
  const auto& s=sector(q);
  Require(row<s.rows&&col<s.columns,"Zn expanded coordinate out of range");
  const auto r=std::find_if(s.row_fusions.begin(),s.row_fusions.end(),[row](const ZnRowFusion& x) {
    return row>=x.offset&&row-x.offset<x.size;
  });
  const auto c=std::find_if(s.column_fusions.begin(),s.column_fusions.end(),[col](const ZnColumnFusion& x) {
    return col>=x.offset&&col-x.offset<x.size;
  });
  Require(r!=s.row_fusions.end()&&c!=s.column_fusions.end(),"Zn fusion descriptor incomplete");
  const auto ri=row-r->offset,ci=col-c->offset;
  return {r->left_charge,ri%r->left_size,r->physical_charge,ri/r->left_size,
          c->physical_charge,ci%c->physical_size,c->right_charge,ci/c->physical_size};
}

std::vector<ZnMergeTile> ZnMergeTiles(const ZnTensorLayout& a,const ZnTensorLayout& b,
                                    const ZnTwoColumnLayout& merged) {
  Require(a.right()==b.left(),"Zn merge shared bond mismatch");
  Require(a.left()==merged.left()&&a.physical()==merged.first_physical()&&
      b.physical()==merged.second_physical()&&b.right()==merged.right(),"Zn merge layout mismatch");
  std::vector<ZnMergeTile> result;
  for(const auto& s:merged.sectors()) {
    const auto inner=a.right().multiplicity(s.charge);
    if(!inner)continue;
    for(const auto& row:s.row_fusions)for(const auto& col:s.column_fusions) {
      const auto* ab=a.block(row.left_charge,row.physical_charge);
      const auto* bb=b.block(s.charge,col.physical_charge);
      Require(ab&&bb,"Zn merge input block absent");
      result.push_back({s.charge,row.size,col.size,inner,ab->offset,bb->offset,
          MatrixOffset(s,row.offset,col.offset),row.size,inner,s.rows,row.offset,col.offset});
    }
  }
  return result;
}
ZnSplitPlan ZnSplitLayouts(const ZnTwoColumnLayout& merged,ZnChargeSpace kept) {
  SameOrder(merged.left(),kept);
  for(const auto& s:merged.sectors())
    Require(kept.multiplicity(s.charge)<=std::min(s.rows,s.columns),"Zn kept rank exceeds sector factor rank");
  ZnSplitPlan result{ZnTensorLayout(merged.left(),merged.first_physical(),kept),
                     ZnTensorLayout(kept,merged.second_physical(),merged.right()),{},{}};
  for(const auto& s:merged.sectors()) {
    const auto rank=kept.multiplicity(s.charge);if(!rank)continue;
    for(const auto& row:s.row_fusions) {
      const auto* block=result.left.block(row.left_charge,row.physical_charge);
      Require(block,"Zn split left destination absent");
      result.left_transfers.push_back({s.charge,row.offset,0,row.size,rank,s.rows,block->offset,row.size});
    }
    for(const auto& col:s.column_fusions) {
      const auto* block=result.right.block(s.charge,col.physical_charge);
      Require(block,"Zn split right destination absent");
      result.right_transfers.push_back({s.charge,0,col.offset,rank,col.size,rank,block->offset,rank});
    }
  }
  return result;
}
std::vector<double> ZnColumnTotalZWeights(const ZnColumnBasis& b) {
  std::vector<double> result;result.reserve(b.dimension());
  for(const auto& entry:b.entries()) {
    auto x=b.orbits()[entry.orbit].representative;std::size_t ones=0;
    while(x){x&=x-1;++ones;}
    result.push_back(static_cast<double>(b.rows())-2.0*static_cast<double>(ones));
  }
  return result;
}
std::vector<double> ZnColumnTotalZSquaredWeights(const ZnColumnBasis& b) {
  auto result=ZnColumnTotalZWeights(b);for(auto& value:result)value*=value;return result;
}
}  // namespace sam::symmetry