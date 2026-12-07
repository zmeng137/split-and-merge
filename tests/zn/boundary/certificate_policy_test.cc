#include "symmetry/zn_boundary_certificate.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

int main() {
  using sam::local::CheckZnBoundaryCertificate;
  using sam::local::ZnBoundarySectorEvidence;
  // Exact independent reference: diag(1, [[a,e],[e,b]]), keep the two
  // largest eigenvalues. Candidate is diag(1,a,0). All factors are identity.
  const long double a=1e-5L,b=a-1e-10L,e=1e-14L;
  ZnBoundarySectorEvidence x;
  x.left_residual=x.right_residual=std::sqrt(2.L)*e;
  const auto good=CheckZnBoundaryCertificate({x},a,b,1+a*a);
  assert(good.accepted && "accurate close-boundary candidate must be certified");
  const long double theta=.5L*std::atan2(2*e,a-b),c=std::cos(theta),s=std::sin(theta);
  const long double lambda=(a+b+std::hypot(a-b,2*e))/2;
  const long double nc=std::sqrt(1+a*a),nf=std::sqrt(1+lambda*lambda);
  const long double d0=1/nc-1/nf,d1=a/nc-lambda*c*c/nf;
  const long double d2=lambda*c*s/nf,d3=lambda*s*s/nf;
  const long double actual=std::sqrt(d0*d0+d1*d1+2*d2*d2+d3*d3);
  assert(actual<=good.distance_bound && good.distance_bound<=1e-5L);
  assert(!CheckZnBoundaryCertificate({x},a,a,1+a*a).accepted);
  auto bad=x;bad.left_residual=0;bad.right_residual=1e-4L;
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  bad=x;bad.left_gram=1;
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  bad=x;bad.tail_upper=2*a;
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  bad=x;bad.left_weighted_gram=1e-3L;bad.left_gram=.1L;
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  bad=x;bad.left_residual=std::numeric_limits<long double>::quiet_NaN();
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  bad=x;bad.right_residual=-1;
  assert(!CheckZnBoundaryCertificate({bad},a,b,1+a*a).accepted);
  assert(!CheckZnBoundaryCertificate({x},a,b,0).accepted);
  const long double scale=1000;
  auto scaled=x;scaled.left_residual*=scale;scaled.right_residual*=scale;
  const auto same=CheckZnBoundaryCertificate({scaled},a*scale,b*scale,(1+a*a)*scale*scale);
  assert(same.accepted && std::abs(same.distance_bound/good.distance_bound-1)<1e-12L);
  // Orthogonality defects remain part of the bound, including weighted polar
  // corrections. A small measured residual alone is not sufficient.
  auto gram=x;gram.left_gram=gram.right_gram=1e-8L;
  gram.left_weighted_gram=gram.right_weighted_gram=1e-14L;
  const auto corrected=CheckZnBoundaryCertificate({gram},a,b,1+a*a);
  assert(corrected.accepted && corrected.output_correction>0);
  assert(corrected.distance_bound>good.distance_bound);
  // Actual nonorthogonal factors: scale the boundary columns of both U and V
  // by z. They still have zero two-sided residual for diagonal A, but the
  // represented truncated matrix has boundary entry a*z*z instead of a.
  const long double z=1+1e-9L,defect=z*z-1;
  ZnBoundarySectorEvidence nonorth;
  nonorth.left_gram=nonorth.right_gram=defect;
  nonorth.left_weighted_gram=nonorth.right_weighted_gram=a*defect;
  const auto polar=CheckZnBoundaryCertificate({nonorth},a,b,1+a*a);
  const long double raw=a*z*z,rawnorm=std::sqrt(1+raw*raw);
  const long double polar_actual=std::hypot(1/rawnorm-1/nc,raw/rawnorm-a/nc);
  assert(polar.accepted&&polar_actual>0&&polar_actual<=polar.distance_bound);
  const auto combined=CheckZnBoundaryCertificate({x,x},a,b,2*(1+a*a));
  assert(combined.accepted && combined.eta>good.eta && combined.epsilon==good.epsilon);
  // Explicit distance budget rejection even with a separated gap.
  assert(!CheckZnBoundaryCertificate({x},a,b,a*a).accepted);

  // A=diag(1,.999), both full-prefix factor bases rotated by theta, keep1.
  // The input, factors and conditional distance stay identical across limits.
  constexpr double milli=1e-3,strict=1e-5;
  constexpr long double angle=2e-5L,top=1,bottom=.999L;
  ZnBoundarySectorEvidence rotated;
  rotated.left_residual=rotated.right_residual=std::sqrt(2.L)*(top-bottom)*std::sin(angle);
  const auto legacy=CheckZnBoundaryCertificate({rotated},top,bottom,1);
  const auto tight=CheckZnBoundaryCertificate({rotated},top,bottom,1,strict);
  const auto loose=CheckZnBoundaryCertificate({rotated},top,bottom,1,milli);
  assert(legacy.distance_bound>3e-5L&&legacy.distance_bound<5e-5L);
  assert(!legacy.accepted&&!tight.accepted&&tight.distance_bound==legacy.distance_bound);
  assert(loose.accepted && "same separated rotated prefix must be accepted at 1e-3");
  assert(loose.distance_bound==legacy.distance_bound);
  assert(std::sqrt(2.L)*std::sin(angle)<loose.distance_bound);
  assert(!CheckZnBoundaryCertificate({rotated},top,top,1,milli).accepted);
  auto defective=rotated;defective.left_gram=1;
  assert(!CheckZnBoundaryCertificate({defective},top,bottom,1,milli).accepted);
  defective=rotated;defective.right_residual=std::numeric_limits<long double>::quiet_NaN();
  assert(!CheckZnBoundaryCertificate({defective},top,bottom,1,milli).accepted);
  defective=rotated;defective.tail_upper=top;
  assert(!CheckZnBoundaryCertificate({defective},top,bottom,1,milli).accepted);
  for(const double invalid:{0.,-1.,std::nextafter(2.,3.),
      std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
    assert(!CheckZnBoundaryCertificate({x},a,b,1+a*a,invalid).accepted);
  std::cout << "PASS same rotated prefix strict reject / milli accept, distance=" << loose.distance_bound << '\n';
  std::cout << "PASS exact close-boundary and nonorthogonal tensor references plus rejection/scale/aggregation controls\n";
}
