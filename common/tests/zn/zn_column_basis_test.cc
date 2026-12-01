#include "symmetry/zn_column_basis.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using namespace sam::symmetry;
namespace {
constexpr double pi=3.141592653589793238462643383279502884;
std::mt19937_64 rng(8451875);
double maximum_error=0;
std::size_t checks=0;
void Check(bool ok,const std::string& name) {
  ++checks;if(!ok)throw std::runtime_error(name);
}
void Error(double value,const std::string& name,double tolerance=1e-11) {
  maximum_error=std::max(maximum_error,value);
  Check(std::isfinite(value)&&value<tolerance,name+": "+std::to_string(value));
}
double Norm(const ZnVector& a) { double n=0;for(const auto z:a)n+=std::norm(z);return std::sqrt(n); }
double Difference(const ZnVector& a,const ZnVector& b) {
  Check(a.size()==b.size(),"difference dimensions");double sum=0;
  for(std::size_t i=0;i<a.size();++i)sum+=std::norm(a[i]-b[i]);
  return std::sqrt(sum);
}
ZnVector Random(std::size_t n) {
  std::normal_distribution<double> normal;
  ZnVector a(n);for(auto& z:a)z={normal(rng),normal(rng)};
  const auto norm=Norm(a);for(auto& z:a)z/=norm;return a;
}
unsigned Ones(std::size_t x) { unsigned n=0;for(;x;x>>=1)n+=x&1;return n; }
ZnComplex Phase(double x) {return {std::cos(x),std::sin(x)};}
std::vector<ZnComplex> DenseU(const ZnColumnBasis& b) {
  const auto d=b.dimension();std::vector<ZnComplex> u(d*d);
  for(std::size_t x=0;x<d;++x)for(std::size_t i=0;i<d;++i)u[x*d+i]=b.amplitude(i,x);
  return u;
}
// Independent dense matrix multiplication, not the library orbit transforms.
ZnVector DenseTransform(const ZnVector& u,const ZnVector& v,bool inverse=false) {
  const auto d=v.size();ZnVector r(d);
  for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)
    r[i]+=(inverse?std::conj(u[j*d+i]):u[i*d+j])*v[j];
  return r;
}
ZnVector DensePairTransform(const ZnVector& u,const ZnVector& v,std::size_t d,bool inverse=false) {
  ZnVector temp(d*d),result(d*d);
  for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x)for(std::size_t i=0;i<d;++i)
    temp[x+d*y]+=(inverse?std::conj(u[i*d+x]):u[x*d+i])*v[i+d*y];
  for(std::size_t x=0;x<d;++x)for(std::size_t y=0;y<d;++y)for(std::size_t j=0;j<d;++j)
    result[x+d*y]+=(inverse?std::conj(u[j*d+y]):u[y*d+j])*temp[x+d*j];
  return result;
}
ZnVector DirectRX(const ZnVector& v,std::size_t rows,double angle) {
  const auto d=v.size();ZnVector r(d);
  const ZnComplex c{std::cos(angle/2),0},s{0,-std::sin(angle/2)};
  for(std::size_t x=0;x<d;++x)for(std::size_t y=0;y<d;++y) {
    const auto distance=Ones(x^y);
    r[x]+=std::pow(c,static_cast<int>(rows-distance))*std::pow(s,static_cast<int>(distance))*v[y];
  }
  return r;
}
double Vertical(std::size_t x,std::size_t rows) {
  double e=0;for(std::size_t r=0;r<rows;++r)
    e+=(((x>>r)&1)==((x>>((r+1)%rows))&1))?1:-1;
  return e;
}
double Horizontal(std::size_t x,std::size_t y,std::size_t rows) {
  double e=0;for(std::size_t r=0;r<rows;++r)e+=(((x>>r)&1)==((y>>r)&1))?1:-1;
  return e;
}
template<class F>void Throws(F f,const char* name) {
  bool threw=false;try{f();}catch(const std::invalid_argument&){threw=true;}Check(threw,name);
}
void QuickBasis(std::size_t rows) {
  const ZnColumnBasis b(rows);
  std::size_t total=0;
  for(std::size_t q=0;q<rows;++q)total+=b.charge_size(q);
  Check(total==b.dimension(),"generic charge dimension sum");
  const auto v=Random(b.dimension());
  Error(Difference(v,b.to_momentum(b.to_computational(v))),"generic short-orbit roundtrip");
  const auto product=b.to_computational(b.uniform_ry(pi/18));
  Error(std::abs(Norm(product)-1),"generic uniform state norm");
}
void Run(std::size_t rows) {
  const ZnColumnBasis b(rows);const auto d=b.dimension();const auto u=DenseU(b);
  if(rows==7)for(std::size_t q=0;q<7;++q)Check(b.charge_size(q)==(q==0?20:18),"Z7 multiplicities");
  double gram_error=0,translation_error=0,reflection_error=0;
  for(std::size_t i=0;i<d;++i) {
    for(std::size_t j=0;j<d;++j) {
      ZnComplex z=0;for(std::size_t x=0;x<d;++x)z+=std::conj(u[x*d+i])*u[x*d+j];
      gram_error=std::max(gram_error,std::abs(z-(i==j?1.0:0.0)));
    }
    const auto eigenvalue=Phase(2*pi*b.entries()[i].charge/rows);
    const auto image=b.reflection_image(i),twice=b.reflection_image(image.index);
    Check(twice.index==i,"reflection involution index");
    Error(std::abs(image.coefficient*twice.coefficient-ZnComplex{1,0}),"reflection involution phase");
    Check(b.entries()[image.index].charge==(rows-b.entries()[i].charge)%rows,"reflection charge");
    for(std::size_t x=0;x<d;++x) {
      translation_error=std::max(translation_error,
          std::abs(u[x*d+i]-eigenvalue*u[b.translate(x)*d+i]));
      reflection_error=std::max(reflection_error,
          std::abs(u[x*d+i]-image.coefficient*u[b.reflect(x)*d+image.index]));
    }
  }
  Error(gram_error,"unitary orbit basis");
  Error(translation_error,"translation eigenphase");
  Error(reflection_error,"reflection mapping");
  const auto v=Random(d),comp=DenseTransform(u,v);
  Error(Difference(comp,b.to_computational(v)),"forward transform");
  Error(Difference(v,b.to_momentum(comp)),"inverse transform");
  for(const double theta:{-pi/6,pi/18,0.0,pi,2*pi}) {
    auto expected=ZnVector(d);const auto c=std::cos(theta/2),s=std::sin(theta/2);
    for(std::size_t x=0;x<d;++x)expected[x]=std::pow(c,static_cast<int>(rows-Ones(x)))*std::pow(s,static_cast<int>(Ones(x)));
    Error(Difference(expected,b.to_computational(b.uniform_ry(theta))),"uniform ry");
  }
  for(const double angle:{0.0,0.5,-0.71}) {
    const auto expected=DenseTransform(u,DirectRX(comp,rows,angle),true);
    const auto actual=ApplyZnColumnRX(b,angle,v);
    Error(Difference(expected,actual),"complete column RX");
    Error(std::abs(Norm(actual)-1),"RX norm");
    Error(Difference(v,ApplyZnColumnRX(b,-angle,actual)),"RX inverse");
  }
  for(std::size_t q=0;q<rows;++q) {
    const auto vq=Random(b.charge_size(q));ZnVector full(d);
    std::copy(vq.begin(),vq.end(),full.begin()+b.charge_offset(q));
    const auto result=ApplyZnColumnRX(b,0.5,full);
    double leakage=0;for(std::size_t i=0;i<d;++i)if(b.entries()[i].charge!=q)leakage+=std::norm(result[i]);
    Error(std::sqrt(leakage),"RX charge leakage");
    const auto block=ApplyZnColumnRXBlock(b,q,0.5,vq);
    Error(std::abs(Norm(block)-1),"RX block norm");
    const auto matrix=ZnColumnRXMatrix(b,q,0.5);
    ZnVector mv(vq.size());for(std::size_t i=0;i<vq.size();++i)for(std::size_t j=0;j<vq.size();++j)mv[i]+=matrix(i,j)*vq[j];
    Error(Difference(mv,block),"RX matrix application");
  }
  auto expected_vertical=comp;
  for(std::size_t x=0;x<d;++x)expected_vertical[x]*=Phase(0.25*Vertical(x,rows));
  Error(Difference(DenseTransform(u,expected_vertical,true),ApplyZnColumnZZ(b,-0.25,v)),"vertical ZZ circle");
  for(std::size_t q=0;q<rows;++q) {
    const auto vq=Random(b.charge_size(q));
    const auto matrix=ZnColumnZZMatrix(b,q,-0.25);
    const auto actual=ApplyZnColumnZZBlock(b,q,-0.25,vq);
    ZnVector mv(vq.size());for(std::size_t i=0;i<vq.size();++i)for(std::size_t j=0;j<vq.size();++j)mv[i]+=matrix(i,j)*vq[j];
    Error(Difference(mv,actual),"vertical matrix application");
    Error(std::abs(Norm(actual)-1),"vertical unitary");
  }
  ZnPairWorkspace workspace(b);
  std::size_t count=0;for(std::size_t q=0;q<rows;++q)count+=ZnPairChargeIndices(b,q).size();
  Check(count==d*d,"pair charge completeness");
  const auto charges=rows==7?std::vector<std::size_t>{0,3,6}:std::vector<std::size_t>{0,1,rows-1};
  double max_pair_error=0,max_leakage=0;
  for(const auto q:charges) {
    const auto indices=ZnPairChargeIndices(b,q);const auto vq=Random(indices.size());
    ZnVector original(d*d);for(std::size_t i=0;i<indices.size();++i)original[indices[i]]=vq[i];
    auto expected=DensePairTransform(u,original,d);
    for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x)expected[x+d*y]*=Phase(0.25*Horizontal(x,y,rows));
    expected=DensePairTransform(u,expected,d,true);
    auto actual=original;ApplyZnHorizontalZZ(b,-0.25,actual,workspace);
    max_pair_error=std::max(max_pair_error,Difference(expected,actual));
    Error(std::abs(Norm(actual)-1),"horizontal group norm");
    double leakage=0;
    for(std::size_t y=0;y<d;++y)for(std::size_t x=0;x<d;++x)
      if((b.entries()[x].charge+b.entries()[y].charge)%rows!=q)leakage+=std::norm(actual[x+d*y]);
    max_leakage=std::max(max_leakage,std::sqrt(leakage));
    const auto block=ApplyZnHorizontalZZBlock(b,q,-0.25,vq,workspace);
    ZnVector expected_block(indices.size());for(std::size_t i=0;i<indices.size();++i)expected_block[i]=expected[indices[i]];
    Error(Difference(block,expected_block),"horizontal charge block");
    ApplyZnHorizontalZZ(b,0.25,actual,workspace);
    Error(Difference(actual,original),"horizontal inverse");
  }
  Error(max_pair_error,"horizontal complete group vs independent dense reference");
  Error(max_leakage,"horizontal total-charge leakage");
  std::cout<<"{\"rows\":"<<rows<<",\"dimension\":"<<d<<",\"charge_sizes\":[";
  for(std::size_t q=0;q<rows;++q)std::cout<<(q?",":"")<<b.charge_size(q);
  std::cout<<"],\"basis_gram_max\":"<<gram_error<<",\"translation_max\":"<<translation_error
    <<",\"reflection_max\":"<<reflection_error<<",\"horizontal_l2_max\":"<<max_pair_error
    <<",\"horizontal_leakage_l2_max\":"<<max_leakage<<"}\n";
}
}
int main() {
  std::cout<<std::setprecision(17);
  try {
    Run(3);Run(4);Run(7);
    for(const auto rows:{5,6,8,9,10,11,12})QuickBasis(rows);
    Throws([]{ZnColumnBasis b(2);},"reject too few rows");
    Throws([]{ZnColumnBasis b(13);},"reject too many rows");
    const ZnColumnBasis b(3);
    Throws([&]{b.charge_size(3);},"invalid charge");
    Throws([&]{b.amplitude(0,8);},"invalid word");
    Throws([&]{b.to_momentum(ZnVector(1));},"invalid vector");
    Throws([&]{ApplyZnColumnRX(b,std::numeric_limits<double>::quiet_NaN(),ZnVector(8));},"nonfinite angle");
    Throws([&]{ZnPairWorkspace w(b,63);},"workspace allowance");
    Throws([&]{ApplyZnColumnZZ(b,std::numeric_limits<double>::max(),ZnVector(8));},"phase overflow");
    ZnPairWorkspace w(b);
    Throws([&]{ApplyZnHorizontalZZ(b,0.1,w.first,w);},"workspace alias");
    std::cout<<"{\"status\":\"passed\",\"checks\":"<<checks<<",\"max_error\":"<<maximum_error
      <<",\"scope\":\"column_basis_and_complete_physical_gate_groups_only\"}\n";
    return 0;
  }catch(const std::exception& e) {
    std::cerr<<"FAILED: "<<e.what()<<"\n";return 1;
  }
}