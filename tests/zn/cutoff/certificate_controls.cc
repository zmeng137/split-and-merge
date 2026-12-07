#include "symmetry/zn_boundary_certificate.h"
#ifdef SAM_TEST_CLUSTER_CERTIFICATE
#include "symmetry/zn_boundary_cluster_certificate.h"
#endif
#include <cassert>
#include <complex>
#include <iomanip>
#include <iostream>
#include <string>

using Evidence=sam::local::ZnBoundarySectorEvidence;
using Certificate=sam::local::ZnBoundaryCertificate;
Certificate Evaluate(const std::vector<Evidence>& evidence,
    const std::vector<std::vector<double>>& spectra,const std::vector<std::size_t>& kept,
    long double weight,double limit) {
#ifdef SAM_TEST_CLUSTER_CERTIFICATE
  return sam::local::CheckZnBoundaryClusterCertificate(evidence,spectra,kept,weight,limit);
#else
  double a=std::numeric_limits<double>::infinity(),b=0;
  for(std::size_t q=0;q<spectra.size();++q){
    if(kept[q])a=std::min(a,spectra[q][kept[q]-1]);
    if(kept[q]<spectra[q].size())b=std::max(b,spectra[q][kept[q]]);
  }
  return sam::local::CheckZnBoundaryCertificate(evidence,a,b,weight,limit);
#endif
}
int main(int argc,char** argv) {
  if(argc==2&&std::string(argv[1])=="stream"){
    std::size_t cases=0;std::cin>>cases;
    std::cout<<std::setprecision(21);
    for(std::size_t c=0;c<cases;++c){
      std::size_t n=0;long double weight=0;double limit=0;
      std::cin>>n>>weight>>limit;
      std::vector<Evidence> evidence(n);std::vector<std::vector<double>> spectra(n);
      std::vector<std::size_t> kept(n);
      for(std::size_t q=0;q<n;++q){
        std::size_t k=0;std::cin>>k>>kept[q];spectra[q].resize(k);
        for(auto& v:spectra[q])std::cin>>v;
        auto& e=evidence[q];
        std::cin>>e.left_residual>>e.right_residual>>e.left_gram>>e.right_gram
                >>e.left_weighted_gram>>e.right_weighted_gram>>e.tail_upper;
      }
      if(!std::cin)return 3;
      const auto r=Evaluate(evidence,spectra,kept,weight,limit);
      std::cout<<int(r.accepted)<<' '<<r.distance_bound<<' '<<r.reason<<'\n';
    }
    return 0;
  }
  // A=diag(1,a,a), rank two. Two orthogonal choices in the weak exact
  // doublet have a known normalized distance sqrt(2)*a/sqrt(1+a*a).
  const double a=4.461082e-5;
  const long double weight=1+static_cast<long double>(a)*a;
  const long double actual=std::sqrt(2.L)*a/std::sqrt(weight);
  Evidence exact;
  auto certified=Evaluate({exact},{{1,a,a}},{2},weight,1e-3);
  if(!certified.accepted){
    std::cerr<<"FAIL: negligible exact doublet unnecessarily requests full SVD; "<<certified.reason<<'\n';
    return 1;
  }
  assert(actual<=certified.distance_bound&&certified.distance_bound<=1e-3L);
  assert(!Evaluate({exact},{{1,a,a}},{2},weight,1e-5).accepted);
  // A genuine 0.1 boundary ambiguity is not negligible at the same limit.
  assert(!Evaluate({exact},{{1,.1,.1}},{2},1.01L,1e-3).accepted);
  auto hidden=exact;hidden.tail_upper=2;
  assert(!Evaluate({hidden},{{1,a,a}},{2},weight,1e-3).accepted);
  auto bad=exact;bad.left_gram=1;
  assert(!Evaluate({bad},{{1,a,a}},{2},weight,1e-3).accepted);
  bad=exact;bad.right_residual=.01;
  assert(!Evaluate({bad},{{1,a,a}},{2},weight,1e-3).accepted);
  bad=exact;bad.left_residual=std::numeric_limits<long double>::quiet_NaN();
  assert(!Evaluate({bad},{{1,a,a}},{2},weight,1e-3).accepted);
  assert(!Evaluate({exact},{{1,a,a}},{2},2,1e-3).accepted);
  // Several independent charge sectors can straddle the same weak doublet.
  certified=Evaluate({exact,exact},{{1,a},{a,a/2}},{2,0},weight,1e-3);
  assert(certified.accepted&&actual<=certified.distance_bound);
  // Analytic nonzero perturbation in a weak 2x2 Hermitian block. The true
  // top eigenvector is (cos(theta),sin(theta)); no program SVD is the oracle.
  for(long double scale:{1e-20L,1.L,1e20L}){
    const long double b=a-2.1e-13L,e=2e-13L;
    const long double theta=.5L*std::atan2(2*e,a-b),c=std::cos(theta),s=std::sin(theta);
    const long double lambda=(a+b+std::hypot(a-b,2*e))/2;
    const long double nf=std::sqrt(1+lambda*lambda),nc=std::sqrt(weight);
    const long double distance=std::sqrt(std::pow(1/nc-1/nf,2)+
        std::pow(a/nc-lambda*c*c/nf,2)+2*std::pow(lambda*c*s/nf,2)+std::pow(lambda*s*s/nf,2));
    Evidence perturbed;perturbed.left_residual=perturbed.right_residual=std::sqrt(2.L)*e*scale;
    const auto r=Evaluate({perturbed},{{double(scale),double(a*scale),double(b*scale)}},{2},weight*scale*scale,1e-3);
    assert(r.accepted&&distance<=r.distance_bound);
  }
  std::cout<<"PASS analytic doublet, perturbed block, scale, charge, hidden-tail and rejection controls\n";
}
