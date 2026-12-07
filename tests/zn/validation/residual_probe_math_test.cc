#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#if __has_include("symmetry/zn_residual_probe.h")
#include "symmetry/zn_residual_probe.h"
#define SAM_HAS_RESIDUAL_PROBE 1
#endif

#ifndef SAM_HAS_RESIDUAL_PROBE
int main(){std::cerr<<"FAIL independent residual-probe mathematics is absent\n";return 1;}
#else
namespace {
void Require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
template<class F> void Reject(F&& f){bool rejected=false;try{f();}catch(const std::invalid_argument&){rejected=true;}
  Require(rejected,"invalid probe input accepted");}
using C=std::complex<long double>;
void StatisticalControl(std::size_t rank,std::size_t samples,long double delta){
  // Diagonal E with known singular values. rank=1 is the worst lower tail;
  // the dense unitarily transformed case below has exactly the same law.
  std::mt19937_64 random(719031+rank);std::normal_distribution<long double> normal;
  const auto t=sam::local::ZnResidualProbeLowerFactor(samples,delta);
  const std::size_t trials=3000;std::size_t failures=0;long double mean=0;
  for(std::size_t trial=0;trial<trials;++trial){long double z=0;
    for(std::size_t j=0;j<samples;++j)for(std::size_t i=0;i<rank;++i){
      const auto re=normal(random),im=normal(random);z+=(re*re+im*im)/(2*rank*samples);}
    mean+=z;failures+=z<t;
  }
  Require(std::abs(mean/trials-1)<.025L,"complex probe normalization is biased");
  // A deliberately loose deterministic regression bound, not a claim that a
  // finite Monte Carlo experiment proves the requested tiny failure budget.
  Require(failures<static_cast<std::size_t>(trials*delta+8*std::sqrt(trials*delta)),"lower-tail control failed");
}
void DenseControl(){
  using namespace sam::local;
  constexpr std::size_t m=7,n=5,k=2,p=1024;
  std::vector<C> a(m*n),u(m*k),v(k*n);const long double sigma[k]{.7L,.4L};
  for(std::size_t i=0;i<m;++i)for(std::size_t q=0;q<k;++q)
    u[i*k+q]=std::polar(1/std::sqrt(static_cast<long double>(m)),2*std::acos(-1.L)*i*q/m);
  for(std::size_t q=0;q<k;++q)for(std::size_t j=0;j<n;++j)
    v[q*n+j]=std::polar(1/std::sqrt(static_cast<long double>(n)),2*std::acos(-1.L)*(q+1)*j/n);
  long double exact=0;std::vector<C> residual(m*n);
  for(std::size_t i=0;i<m;++i)for(std::size_t j=0;j<n;++j){
    residual[i*n+j]=C((int(i)-int(j))*.0001L,(int(i)+int(j)-5)*.00007L);
    exact+=std::norm(residual[i*n+j]);a[i*n+j]=residual[i*n+j];
    for(std::size_t q=0;q<k;++q)a[i*n+j]+=u[i*k+q]*sigma[q]*v[q*n+j];
  }
  std::mt19937_64 random(99381);long double observed=0,reference=0,omega_norm2=0;
  for(std::size_t column=0;column<p;++column){C omega[n],h[k]{},y[m]{};
    for(auto& z:omega){const auto gaussian=ZnResidualProbeGaussian(random(),random());z=C(gaussian[0],gaussian[1]);omega_norm2+=std::norm(z);}
    for(std::size_t q=0;q<k;++q){for(std::size_t j=0;j<n;++j)h[q]+=v[q*n+j]*omega[j];h[q]*=sigma[q];}
    for(std::size_t i=0;i<m;++i){C ref{};for(std::size_t j=0;j<n;++j){y[i]+=a[i*n+j]*omega[j];ref+=residual[i*n+j]*omega[j];}
      for(std::size_t q=0;q<k;++q){y[i]-=u[i*k+q]*h[q];}
      observed+=std::norm(y[i]);reference+=std::norm(ref);}
  }
  Require(std::abs(observed-reference)<1e-15L,"factorized residual differs from independent dense E Omega");
  Require(std::abs(observed/p-exact)<.12L*exact,"dense Frobenius estimator inaccurate");
  Require(ZnResidualProbeFrobeniusUpper(std::sqrt(observed/p),0,p,1e-12L)>=std::sqrt(exact),"dense true residual outside confidence envelope");
  long double an=0;for(auto z:a)an+=std::norm(z);
  const auto roundoff=ZnResidualProbeRoundoff(n,k,std::sqrt(an),std::sqrt(static_cast<long double>(k)),
      std::hypot(sigma[0],sigma[1]),std::sqrt(omega_norm2));
  Require(roundoff>0&&std::isfinite(roundoff),"roundoff contribution absent");
}
}
int main(){try{
  using namespace sam::local;
  for(auto samples:{std::size_t{1},std::size_t{256},std::size_t{1024}})for(auto delta:{.1L,1e-12L,1e-100L}){
    const auto t=ZnResidualProbeLowerFactor(samples,delta);
    Require(t>0&&t<1,"Chernoff lower factor out of range");
    Require(samples*(std::log(t)+1-t)<=std::log(delta)+1e-15L,"Chernoff factor not conservative");
    Require(ZnResidualProbeFrobeniusUpper(1,.01L,samples,delta)>=1.01L/std::sqrt(t),"roundoff not included before confidence correction");
  }
  Require(ZnResidualProbeLowerFactor(1024,1e-12L)>ZnResidualProbeLowerFactor(256,1e-12L),"more samples do not improve bound");
  Require(ZnResidualProbeFrobeniusUpper(0,0,1024,1e-12L)==0,"zero residual rejected");
  // Two tangent approximants to a unit vector realize the worst chord:
  // angles alpha and -beta, residual radii sin(alpha), sin(beta).
  for(const auto radii:{std::array<long double,2>{.0003L,.0003L},std::array<long double,2>{.0003L,.0008L}}){
    const auto alpha=std::asin(radii[0]),beta=std::asin(radii[1]);
    const C left(std::cos(alpha),std::sin(alpha)),right(std::cos(beta),-std::sin(beta));
    const auto bound=ZnResidualProbeStateDistance(radii[0],radii[1]*radii[1]);
    Require(bound+1e-18L>=std::abs(left-right)&&bound-std::abs(left-right)<1e-15L,
        "state chord does not saturate tangent geometry");
  }
  Require(ZnResidualProbeStateDistance(0,0)==0,"zero state chord is nonzero");
  Require(ZnResidualProbeStateDistance(1,0)==2&&ZnResidualProbeStateDistance(.1L,1)==2,"unresolved chord not saturated");
  Reject([]{ZnResidualProbeStateDistance(-1,0);});Reject([]{ZnResidualProbeStateDistance(0,-1);});
  Reject([]{ZnResidualProbeStateDistance(std::numeric_limits<long double>::quiet_NaN(),0);});
  Reject([]{ZnResidualProbeLowerFactor(0,.1L);});Reject([]{ZnResidualProbeLowerFactor(8,0);});
  Reject([]{ZnResidualProbeLowerFactor(8,1);});Reject([]{ZnResidualProbeFrobeniusUpper(-1,0,8,.1L);});
  Reject([]{ZnResidualProbeFrobeniusUpper(1,-1,8,.1L);});
  Reject([]{ZnResidualProbeFrobeniusUpper(std::numeric_limits<long double>::quiet_NaN(),0,8,.1L);});
  Reject([]{ZnResidualProbeRoundoff(4,2,1,1,std::numeric_limits<long double>::infinity(),1);});
  ZnResidualProbeScaledNorm stable;stable.Add(1e300L);stable.Add(1e-300L);stable.Add(-1e300L);
  Require(std::abs(stable.Norm()/1e300L-std::sqrt(2.L))<1e-15L,"scaled norm lost large/small entries");
  Reject([&]{stable.Add(std::numeric_limits<long double>::quiet_NaN());});
  for(auto bits:{std::uint64_t{0},std::numeric_limits<std::uint64_t>::max()}){
    const auto z=ZnResidualProbeGaussian(bits,bits);Require(std::isfinite(z[0])&&std::isfinite(z[1]),"Gaussian endpoint is nonfinite");}
  StatisticalControl(1,16,.02L);StatisticalControl(5,16,.02L);DenseControl();
  std::cout<<"PASS residual probe: Chernoff, invalid inputs, scaled norm, Gaussian endpoints, low-rank/dense independent controls\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
#endif
