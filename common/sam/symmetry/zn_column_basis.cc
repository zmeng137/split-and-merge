#include "symmetry/zn_column_basis.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace sam::symmetry {
namespace {
constexpr double kPi=3.141592653589793238462643383279502884;
constexpr std::size_t kAbsent=std::numeric_limits<std::size_t>::max();
void Require(bool valid,const char* message) {
  if(!valid) throw std::invalid_argument(message);
}
void Finite(double value) { Require(std::isfinite(value),"Zn angle must be finite"); }
void VectorSize(const ZnVector& v,std::size_t n) { Require(v.size()==n,"Zn vector size mismatch"); }
unsigned Popcount(std::uint64_t x) { unsigned n=0; while(x){x&=x-1;++n;}return n; }
ZnComplex Phase(double a) {
  Require(std::isfinite(a),"Zn phase overflow");
  return {std::cos(a),std::sin(a)};
}
double VerticalEnergy(const ZnColumnBasis& b,std::uint64_t x) {
  return static_cast<double>(b.rows())-2.0*Popcount(x^b.translate(x));
}
ZnVector Embed(const ZnColumnBasis& b,std::size_t q,const ZnVector& v) {
  VectorSize(v,b.charge_size(q));ZnVector r(b.dimension());
  std::copy(v.begin(),v.end(),r.begin()+b.charge_offset(q));return r;
}
ZnVector Extract(const ZnColumnBasis& b,std::size_t q,const ZnVector& v) {
  const auto first=v.begin()+b.charge_offset(q);return ZnVector(first,first+b.charge_size(q));
}
ZnDenseMatrix Square(std::size_t n) {
  Require(!n||n<=std::numeric_limits<std::size_t>::max()/n,"Zn matrix size overflow");
  return {n,n,ZnVector(n*n)};
}
}
ZnColumnBasis::ZnColumnBasis(std::size_t rows):rows_(rows) {
  Require(rows>=3&&rows<=kMaxRows,"Zn column rows must be between 3 and 12");
  dimension_=std::size_t{1}<<rows;
  word_orbit_.assign(dimension_,kAbsent);word_position_.resize(dimension_);
  for(std::uint64_t word=0;word<dimension_;++word) {
    if(word_orbit_[word]!=kAbsent)continue;
    Orbit orbit;orbit.representative=word;auto x=word;
    do {
      word_orbit_[x]=orbits_.size();word_position_[x]=orbit.words.size();
      orbit.words.push_back(x);x=translate(x);
    } while(x!=word);
    orbits_.push_back(std::move(orbit));
  }
  orbit_charge_index_.assign(orbits_.size(),std::vector<std::size_t>(rows_,kAbsent));
  for(std::size_t q=0;q<rows_;++q) {
    offsets_.push_back(entries_.size());
    for(std::size_t o=0;o<orbits_.size();++o) {
      if((q*orbits_[o].words.size())%rows_)continue;
      orbit_charge_index_[o][q]=entries_.size();
      entries_.push_back({o,q,entries_.size()-offsets_.back()});
    }
  }
  offsets_.push_back(entries_.size());
  Require(entries_.size()==dimension_,"Zn basis does not span column");
}
std::size_t ZnColumnBasis::charge_size(std::size_t q)const {
  Require(q<rows_,"Zn charge out of range");return offsets_[q+1]-offsets_[q];
}
std::size_t ZnColumnBasis::charge_offset(std::size_t q)const {
  Require(q<rows_,"Zn charge out of range");return offsets_[q];
}
std::uint64_t ZnColumnBasis::translate(std::uint64_t x)const {
  Require(x<dimension_,"Zn computational word out of range");
  return ((x<<1)&(dimension_-1))|(x>>(rows_-1));
}
std::uint64_t ZnColumnBasis::reflect(std::uint64_t x)const {
  Require(x<dimension_,"Zn computational word out of range");
  auto y=x&1;
  for(std::size_t r=1;r<rows_;++r)y|=((x>>r)&1)<<(rows_-r);
  return y;
}
ZnComplex ZnColumnBasis::amplitude(std::size_t i,std::uint64_t x)const {
  Require(i<dimension_&&x<dimension_,"Zn basis index out of range");
  const auto& e=entries_[i];if(e.orbit!=word_orbit_[x])return {};
  return Phase(-2.0*kPi*static_cast<double>(e.charge*word_position_[x])/rows_)/
      std::sqrt(static_cast<double>(orbits_[e.orbit].words.size()));
}
ZnColumnBasis::ReflectionImage ZnColumnBasis::reflection_image(std::size_t i)const {
  Require(i<dimension_,"Zn reflection index out of range");const auto& e=entries_[i];
  const auto reflected=reflect(orbits_[e.orbit].representative);
  const auto image=orbit_charge_index_[word_orbit_[reflected]][(rows_-e.charge)%rows_];
  Require(image!=kAbsent,"Zn reflection partner absent");
  return {image,Phase(-2.0*kPi*static_cast<double>(e.charge*word_position_[reflected])/rows_)};
}
ZnVector ZnColumnBasis::to_computational(const ZnVector& v)const {
  VectorSize(v,dimension_);ZnVector r(dimension_);
  for(std::size_t i=0;i<dimension_;++i)
    for(const auto x:orbits_[entries_[i].orbit].words)r[x]+=amplitude(i,x)*v[i];
  return r;
}
ZnVector ZnColumnBasis::to_momentum(const ZnVector& v)const {
  VectorSize(v,dimension_);ZnVector r(dimension_);
  for(std::size_t i=0;i<dimension_;++i)
    for(const auto x:orbits_[entries_[i].orbit].words)r[i]+=std::conj(amplitude(i,x))*v[x];
  return r;
}
ZnVector ZnColumnBasis::uniform_ry(double theta)const {
  Finite(theta);ZnVector v(dimension_);const auto c=std::cos(theta/2),s=std::sin(theta/2);
  for(std::size_t i=0;i<charge_size(0);++i) {
    const auto& orbit=orbits_[entries_[i].orbit];const auto ones=Popcount(orbit.representative);
    v[i]=std::sqrt(static_cast<double>(orbit.words.size()))*
        std::pow(c,static_cast<int>(rows_-ones))*std::pow(s,static_cast<int>(ones));
  }
  return v;
}
ZnComplex& ZnDenseMatrix::operator()(std::size_t r,std::size_t c) {
  Require(r<rows&&c<columns,"Zn matrix index out of range");return values.at(r*columns+c);
}
const ZnComplex& ZnDenseMatrix::operator()(std::size_t r,std::size_t c)const {
  Require(r<rows&&c<columns,"Zn matrix index out of range");return values.at(r*columns+c);
}
ZnVector ApplyZnColumnRX(const ZnColumnBasis& b,double angle,const ZnVector& v) {
  Finite(angle);auto r=b.to_computational(v);
  const ZnComplex c{std::cos(angle/2),0},s{0,-std::sin(angle/2)};
  for(std::size_t row=0;row<b.rows();++row) {
    const auto mask=std::size_t{1}<<row;
    for(std::size_t x=0;x<b.dimension();++x)if(!(x&mask)) {
      const auto a=r[x],z=r[x|mask];r[x]=c*a+s*z;r[x|mask]=s*a+c*z;
    }
  }
  return b.to_momentum(r);
}
ZnVector ApplyZnColumnRXBlock(const ZnColumnBasis& b,std::size_t q,double a,const ZnVector& v) {
  return Extract(b,q,ApplyZnColumnRX(b,a,Embed(b,q,v)));
}
ZnDenseMatrix ZnColumnRXMatrix(const ZnColumnBasis& b,std::size_t q,double a) {
  Finite(a);
  auto result=Square(b.charge_size(q));
  const auto rows=b.rows(), offset=b.charge_offset(q);
  const double cosine=std::cos(a/2);
  const ZnComplex flip{0,-std::sin(a/2)};
  // <x|RX(a)^⊗rows|y> depends only on the Hamming distance d(x,y).
  ZnComplex distance_weight[ZnColumnBasis::kMaxRows+1];
  for(std::size_t distance=0;distance<=rows;++distance) {
    ZnComplex weight=1;
    for(std::size_t bit=0;bit<rows;++bit) weight*=bit<distance?flip:ZnComplex{cosine,0};
    distance_weight[distance]=weight;
  }
  for(std::size_t i=0;i<result.rows;++i) {
    const auto& target=b.orbits()[b.entries()[offset+i].orbit];
    ZnComplex bra[ZnColumnBasis::kMaxRows];
    for(std::size_t t=0;t<target.words.size();++t)
      bra[t]=std::conj(b.amplitude(offset+i,target.words[t]));
    for(std::size_t j=0;j<result.columns;++j) {
      const auto& source=b.orbits()[b.entries()[offset+j].orbit];
      // In the same charge sector, translating the source representative
      // translates RX|source> with the cancelling bra/ket phases.
      ZnComplex sum{};
      for(std::size_t t=0;t<target.words.size();++t)
        sum+=bra[t]*distance_weight[Popcount(target.words[t]^source.representative)];
      result(i,j)=std::sqrt(static_cast<double>(source.words.size()))*sum;
    }
  }
  return result;
}
ZnVector ApplyZnColumnZZ(const ZnColumnBasis& b,double a,const ZnVector& v) {
  Finite(a);VectorSize(v,b.dimension());auto r=v;
  for(std::size_t i=0;i<r.size();++i)r[i]*=Phase(-a*VerticalEnergy(b,b.orbits()[b.entries()[i].orbit].representative));
  return r;
}
ZnVector ApplyZnColumnZZBlock(const ZnColumnBasis& b,std::size_t q,double a,const ZnVector& v) {
  Finite(a);VectorSize(v,b.charge_size(q));auto r=v;
  for(std::size_t i=0;i<r.size();++i) {
    const auto& e=b.entries()[b.charge_offset(q)+i];
    r[i]*=Phase(-a*VerticalEnergy(b,b.orbits()[e.orbit].representative));
  }
  return r;
}
ZnDenseMatrix ZnColumnZZMatrix(const ZnColumnBasis& b,std::size_t q,double a) {
  auto r=Square(b.charge_size(q));
  const auto v=ApplyZnColumnZZBlock(b,q,a,ZnVector(r.rows,1));
  for(std::size_t i=0;i<r.rows;++i)r(i,i)=v[i];
  return r;
}
std::vector<std::size_t> ZnPairChargeIndices(const ZnColumnBasis& b,std::size_t q) {
  b.charge_size(q);std::vector<std::size_t> result;const auto d=b.dimension();
  for(std::size_t right=0;right<d;++right)
    for(std::size_t left=0;left<d;++left)
      if((b.entries()[left].charge+b.entries()[right].charge)%b.rows()==q)
        result.push_back(left+d*right);
  return result;
}
ZnPairWorkspace::ZnPairWorkspace(const ZnColumnBasis& b,std::size_t limit):dimension(b.dimension()) {
  Require(dimension<=limit/dimension,"Zn pair exceeds explicit workspace allowance");
  first.resize(dimension*dimension);second.resize(dimension*dimension);
}
ZnHorizontalZZKernel::ZnHorizontalZZKernel(const ZnColumnBasis& b,double angle,ZnPairWorkspace& w)
    :basis_(b),workspace_(w) {
  Finite(angle);
  const auto d=b.dimension(), rows=b.rows();
  Require(w.dimension==d&&w.first.size()==d*d&&w.second.size()==d*d,"Zn pair workspace size mismatch");
  Require(d*rows+d+rows+1<=w.second.size(),"Zn pair workspace too small for phase tables");
  for(std::size_t i=0;i<d;++i) {
    const auto& words=b.orbits()[b.entries()[i].orbit].words;
    for(std::size_t t=0;t<words.size();++t)w.second[i*rows+t]=b.amplitude(i,words[t]);
  }
  auto* xor_phase=w.second.data()+d*rows;
  auto* distance_phase=xor_phase+d;
  for(std::size_t h=0;h<=rows;++h)distance_phase[h]=Phase(-angle*(static_cast<double>(rows)-2.0*h));
  for(std::size_t x=0;x<d;++x)xor_phase[x]=distance_phase[Popcount(x)];
}
void ZnHorizontalZZKernel::Apply(ZnVector& v) const {
  const auto& b=basis_;
  auto& w=workspace_;
  const auto d=b.dimension(), rows=b.rows();
  VectorSize(v,d*d);
  Require(&v!=&w.first && &v!=&w.second,"Zn pair input aliases workspace");
  auto& first=w.first;
  const auto* coefficients=w.second.data();
  const auto* xor_phase=coefficients+d*rows;
  // Transform the left column within each contiguous right-column slice.
  std::fill(first.begin(),first.end(),ZnComplex{});
  for(std::size_t right=0;right<d;++right) {
    auto* column=first.data()+d*right;
    for(std::size_t i=0;i<d;++i) {
      const auto value=v[i+d*right];
      if(value==ZnComplex{})continue;
      const auto& words=b.orbits()[b.entries()[i].orbit].words;
      for(std::size_t t=0;t<words.size();++t)column[words[t]]+=coefficients[i*rows+t]*value;
    }
  }
  std::fill(v.begin(),v.end(),ZnComplex{});
  for(std::size_t i=0;i<d;++i) {
    const auto& words=b.orbits()[b.entries()[i].orbit].words;
    for(std::size_t t=0;t<words.size();++t) {
      auto* column=v.data()+d*words[t];
      const auto z=coefficients[i*rows+t];
      for(std::size_t left=0;left<d;++left)column[left]+=z*first[left+d*i];
    }
  }
  for(std::size_t right=0;right<d;++right) {
    for(std::size_t left=0;left<d;++left)v[left+d*right]*=xor_phase[left^right];
  }
  std::fill(first.begin(),first.end(),ZnComplex{});
  for(std::size_t i=0;i<d;++i) {
    const auto& words=b.orbits()[b.entries()[i].orbit].words;
    auto* column=first.data()+d*i;
    for(std::size_t t=0;t<words.size();++t) {
      const auto z=std::conj(coefficients[i*rows+t]);
      for(std::size_t left=0;left<d;++left)column[left]+=z*v[left+d*words[t]];
    }
  }
  for(std::size_t right=0;right<d;++right) {
    const auto* column=first.data()+d*right;
    for(std::size_t i=0;i<d;++i) {
      const auto& words=b.orbits()[b.entries()[i].orbit].words;
      ZnComplex sum{};
      for(std::size_t t=0;t<words.size();++t)sum+=std::conj(coefficients[i*rows+t])*column[words[t]];
      v[i+d*right]=sum;
    }
  }
}
void ApplyZnHorizontalZZ(const ZnColumnBasis& b,double a,ZnVector& v,ZnPairWorkspace& w) {
  Require(&v!=&w.first && &v!=&w.second,"Zn pair input aliases workspace");
  ZnHorizontalZZKernel(b,a,w).Apply(v);
}
std::size_t ZnHorizontalOrbitGate::TableBytesBound(const ZnColumnBasis& b) {
  Require(b.rows()<=kMaxRows,"Zn horizontal orbit gate supports at most seven rows");
  const auto pairs=b.orbits().size()*b.orbits().size();
  return sizeof(ZnHorizontalOrbitGate)+b.rows()*pairs*(sizeof(Block)+2*sizeof(ZnComplex));
}
ZnHorizontalOrbitGate::ZnHorizontalOrbitGate(const ZnColumnBasis& b,double angle):rows_(b.rows()) {
  Finite(angle);
  TableBytesBound(b);
  const auto& orbits=b.orbits();
  const auto count=orbits.size();
  const auto slots=count*count*rows_;
  blocks_.reserve(slots);
  coefficients_.resize(2*slots);
  Require(blocks_.capacity()==slots && coefficients_.capacity()==2*slots,"Zn orbit tables exceed admission");
  std::array<ZnComplex,kMaxRows> roots{};
  std::array<ZnComplex,kMaxRows+1> phases{};
  for(std::size_t i=0;i<rows_;++i)roots[i]=Phase(2*kPi*static_cast<double>(i)/rows_);
  for(std::size_t h=0;h<=rows_;++h)phases[h]=Phase(-angle*(static_cast<double>(rows_)-2.0*h));
  for(std::size_t lo=0;lo<count;++lo) {
    for(std::size_t ro=0;ro<count;++ro) {
      const auto& left=orbits[lo].words;
      const auto& right=orbits[ro].words;
      const auto g=std::gcd(left.size(),right.size());
      std::array<ZnComplex,kMaxRows> relative{};
      for(std::size_t d=0;d<g;++d)relative[d]=phases[Popcount(left[0]^right[d])];
      // Simultaneous translation preserves u-t modulo g. Test actual physical
      // phases on every member of every orbit, independently of their momenta.
      for(std::size_t t=0;t<left.size();++t) {
        for(std::size_t u=0;u<right.size();++u) {
          if(phases[Popcount(left[t]^right[u])]!=relative[(u+rows_-t)%g])invariant_phases_=false;
        }
      }
      auto* coeff=coefficients_.data()+2*rows_*(lo*count+ro);
      for(std::size_t h=0;h<g;++h) {
        ZnComplex sum{};
        for(std::size_t d=0;d<g;++d)sum+=roots[(h*d%g)*(rows_/g)]*relative[d];
        coeff[h]=sum/static_cast<double>(g);
        coeff[g+h]=coeff[h];  // Two periods allow a contiguous convolution row.
      }
    }
  }
  for(std::size_t total=0;total<rows_;++total) {
    starts_[total]=blocks_.size();
    std::array<std::size_t,kMaxRows> offsets{};
    for(std::size_t kr=0;kr<rows_;++kr) {
      const auto kl=(total+rows_-kr)%rows_;
      offsets[kr]=sizes_[total];
      sizes_[total]+=b.charge_size(kl)*b.charge_size(kr);
    }
    std::size_t covered=0;
    for(std::size_t lo=0;lo<count;++lo) {
      for(std::size_t ro=0;ro<count;++ro) {
        Block block{};
        block.coefficients=static_cast<std::uint16_t>(2*rows_*(lo*count+ro));
        // For a compatible total, the allowed right charges form a coset in
        // Z_rows with spacing rows/g. Within the block j enumerates that coset.
        for(std::size_t kr=0;kr<rows_;++kr) {
          const auto kl=(total+rows_-kr)%rows_;
          const auto i=b.orbit_charge_index_[lo][kl],j=b.orbit_charge_index_[ro][kr];
          if(i==kAbsent || j==kAbsent)continue;
          const auto packed=offsets[kr]+b.entries()[j].multiplicity*b.charge_size(kl)+b.entries()[i].multiplicity;
          block.packed[block.size++]=static_cast<std::uint16_t>(packed);
        }
        if(block.size) {
          Require(block.size==std::gcd(orbits[lo].words.size(),orbits[ro].words.size()),"Zn incompatible orbit block");
          covered+=block.size;
          blocks_.push_back(block);
        }
      }
    }
    Require(covered==sizes_[total],"Zn orbit blocks do not cover the complete charge frame");
  }
  starts_[rows_]=blocks_.size();
}
std::size_t ZnHorizontalOrbitGate::frame_size(std::size_t q)const {
  Require(q<rows_,"Zn total pair charge out of range");
  return sizes_[q];
}
void ZnHorizontalOrbitGate::Apply(std::size_t q,ZnComplex* frame,std::size_t size)const {
  Require(size==frame_size(q)&&frame!=nullptr,"Zn orbit gate packed frame size mismatch");
  Require(invariant_phases_,"Zn diagonal phases break simultaneous translation");
  for(std::size_t i=starts_[q];i<starts_[q+1];++i) {
    const auto& block=blocks_[i];
    const auto g=block.size;
    const auto* coeff=coefficients_.data()+block.coefficients;
    std::array<ZnComplex,kMaxRows> reversed{};
    for(std::size_t j=0;j<g;++j)reversed[g-1-j]=frame[block.packed[j]];
    for(std::size_t h=0;h<g;++h) {
      ZnComplex value{};
      for(std::size_t j=0;j<g;++j)value+=coeff[h+1+j]*reversed[j];
      frame[block.packed[h]]=value;
    }
  }
}
ZnVector ApplyZnHorizontalZZBlock(const ZnColumnBasis& b,std::size_t q,double a,
                                 const ZnVector& v,ZnPairWorkspace& w) {
  const auto indices=ZnPairChargeIndices(b,q);VectorSize(v,indices.size());
  ZnVector full(b.dimension()*b.dimension());
  for(std::size_t i=0;i<indices.size();++i)full[indices[i]]=v[i];
  ApplyZnHorizontalZZ(b,a,full,w);ZnVector result(indices.size());
  for(std::size_t i=0;i<indices.size();++i)result[i]=full[indices[i]];
  return result;
}
}  // namespace sam::symmetry
