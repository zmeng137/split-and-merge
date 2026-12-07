#include "symmetry/zn_certificate_schedule.h"
#include "symmetry/zn_prefix_truncation.h"
#include "symmetry/zn_residual_probe.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void Require(bool condition,const char* reason){
  if(!condition)throw std::runtime_error(reason);
}
void GeometricControl(std::size_t dimension,std::size_t chi,std::size_t prefix,
                      long double decay,double tolerance){
  using namespace sam::local;
  const long double rate=-2/decay;
  const long double total=-std::expm1(rate*dimension)/-std::expm1(rate);
  std::vector<double> values(prefix);
  for(std::size_t i=0;i<prefix;++i)values[i]=static_cast<double>(std::exp(-static_cast<long double>(i)/decay));
  ZnTruncationConfig config;config.dmax=chi;config.trunc_tol=tolerance;
  const auto choice=SelectZnPrefixTruncation({values},{dimension},{total},
      {static_cast<double>(std::exp(-static_cast<long double>(prefix)/decay))},config);
  const auto k=choice.decision.retained_rank;
  const long double exact_tail=std::exp(rate*k)*
      -std::expm1(rate*(dimension-k))/-std::expm1(rate*dimension);
  Require(k>0&&k<chi&&choice.all_sufficient&&choice.decision.tolerance_satisfied,
          "analytic tolerance-limited candidate was not resolved");
  Require(exact_tail<=tolerance,"analytic discarded energy exceeds physical tolerance");
  // Identity singular vectors and these exact singular values give an exact
  // truncated diagonal matrix. Its residual is the physical truncation tail,
  // not a random-solver error that further power iterations can remove.
  const auto probe=ZnResidualProbeFrobeniusUpper(std::sqrt(exact_tail),0,1024,2.5e-13L);
  Require(probe*probe>tolerance,"control does not exercise conservative probe rejection");
  Require(!ZnSameChiCertificateEligible(choice.decision,config),
          "control unexpectedly reaches the rank-cap certificate");
  const auto distance=ZnResidualProbeStateDistance(probe,tolerance);
  Require(distance<=.001L,"independent state-distance control failed");
  Require(!ZnRetryAfterIndependentCertificate(choice.decision,config,distance,.001),
          "resolved physical-tolerance candidate bypasses strict certificate and repeats solve");

  auto unresolved=choice.decision;unresolved.tolerance_uncertain=true;
  unresolved.tolerance_satisfied=false;
  Require(ZnRetryAfterIndependentCertificate(unresolved,config,distance,.001),
          "unresolved physical tolerance bypasses retry");
  Require(ZnRetryAfterIndependentCertificate(choice.decision,config,.002L,.001)&&
          ZnRetryAfterIndependentCertificate(choice.decision,config,
              std::numeric_limits<long double>::quiet_NaN(),.001),
          "failed independent state-distance proof bypasses retry");
  config.dmax=k;
  Require(ZnRetryAfterIndependentCertificate(choice.decision,config,distance,.001),
          "rank-capped candidate lost the existing independent certificate route");
  config.dmax=chi;config.trunc_tol=0;
  Require(ZnRetryAfterIndependentCertificate(choice.decision,config,distance,.001),
          "fixed-rank mode changed its existing certificate route");
  std::cout<<"PASS dimension="<<dimension<<" retained="<<k
           <<" exact_tail="<<exact_tail<<" conservative_probe="<<probe*probe<<'\n';
}
}
int main(){try{
  GeometricControl(299638,16384,4096,206.68074393775754L,1e-10);
  GeometricControl(8192,1024,768,40.L,1e-10);
  std::cout<<"PASS physical tolerance route; rank cap and thresholds unchanged\n";
}catch(const std::exception& error){std::cerr<<"FAIL "<<error.what()<<'\n';return 1;}}
