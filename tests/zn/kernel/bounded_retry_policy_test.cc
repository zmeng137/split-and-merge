#include "symmetry/zn_partial_effort.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using sam::local::ZnBoundedRetryStage;
using sam::local::ZnPlanBoundedRetry;

void Check(bool ok,const char* message) {
  if(!ok)throw std::runtime_error(message);
}

int main() {
  const auto power=ZnPlanBoundedRetry(0,18000,256,256,8);
  Check(power.stage==ZnBoundedRetryStage::kPower&&power.extra==256&&power.powers==16,
        "first retry must continue from q8 to q16 at width512 with cap256");
  const auto width=ZnPlanBoundedRetry(1,18000,256,power.extra,power.powers);
  Check(width.stage==ZnBoundedRetryStage::kWidth&&256+width.extra==615&&width.powers==16,
        "second retry must search width615 at q16 with cap256");
  Check(ZnPlanBoundedRetry(2,18000,256,width.extra,width.powers).stage==ZnBoundedRetryStage::kNone,
        "third retry must fall back");
  const auto fresh=ZnPlanBoundedRetry(0,18000,256,256,8);
  Check(fresh.stage==power.stage&&fresh.extra==power.extra&&fresh.powers==power.powers,
        "new cut must get fresh retry state");
  Check(ZnPlanBoundedRetry(0,18000,256,257,7).powers==14,"odd powers must double");
  Check(ZnPlanBoundedRetry(1,18000,256,257,11).extra==360,"odd width must round up");
  Check(ZnPlanBoundedRetry(1,2048,500,400,12).stage==ZnBoundedRetryStage::kNone,
        "widening must respect partial/full rank crossover");
  Check(ZnPlanBoundedRetry(1,20000,4096,4000,12).stage==ZnBoundedRetryStage::kNone,
        "widening must respect the projected-core size limit");
  sam::local::ZnBoundedRetryState state;
  state.last=state.Next(true,true);
  Check(state.last==ZnBoundedRetryStage::kPower,"first failed certificate must increase power");
  state.last=state.Next(true,false);
  const auto prefix=ZnPlanBoundedRetry(state.last,300000,4096,4096,16,true);
  Check(prefix.stage==ZnBoundedRetryStage::kPrefix&&prefix.cap==5735&&prefix.extra==2457,
        "unresolved complement must increase the materialized prefix at fixed width");
  state.last=state.Next(true,false);
  const auto wider=ZnPlanBoundedRetry(state.last,300000,prefix.cap,prefix.extra,prefix.powers,true);
  Check(wider.stage==ZnBoundedRetryStage::kWidth&&wider.cap==5735&&wider.cap+wider.extra==9831&&wider.powers==16,
        "failed fixed-width prefix certificate must retain the expanded prefix and widen the range");
  Check(state.Next(true,true)==ZnBoundedRetryStage::kNone,"retry ladder must terminate");
  sam::local::ZnBoundedRetryState residual_failure;
  residual_failure.last=residual_failure.Next(true,false);
  Check(residual_failure.last==ZnBoundedRetryStage::kPower,"Z2 residual must try power first");
  residual_failure.last=residual_failure.Next(true,false);
  const auto z2_prefix=ZnPlanBoundedRetry(residual_failure.last,9363,92,46,4,true);
  Check(z2_prefix.stage==ZnBoundedRetryStage::kPrefix&&z2_prefix.cap==115&&z2_prefix.extra==23,
        "a residual failure must materialize prefix 115 before widening the 138-dimensional range");
  residual_failure.last=residual_failure.Next(true,false);
  const auto z2_width=ZnPlanBoundedRetry(residual_failure.last,9363,z2_prefix.cap,z2_prefix.extra,4,true);
  Check(z2_width.stage==ZnBoundedRetryStage::kWidth&&z2_width.cap==115&&z2_width.cap+z2_width.extra==166,
        "widening must retain the expanded Z2 prefix");
  Check(residual_failure.Next(true,false)==ZnBoundedRetryStage::kNone,"Z2 retries must terminate");
  residual_failure.last=residual_failure.Next(true,false,true);
  const auto eight=ZnPlanBoundedRetry(residual_failure.last,9363,115,51,4,true);
  Check(eight.stage==ZnBoundedRetryStage::kFinalPower&&eight.powers==8&&eight.cap==115&&eight.extra==51,
        "lightweight failure must reuse the widened range at eight powers");
  residual_failure.last=residual_failure.Next(true,false,true);
  const auto sixteen=ZnPlanBoundedRetry(residual_failure.last,9363,115,51,8,true);
  Check(sixteen.powers==16,"lightweight failure must try sixteen powers");
  Check(ZnPlanBoundedRetry(residual_failure.Next(true,false,true),9363,115,51,16,true).stage==
        ZnBoundedRetryStage::kNone,"lightweight retry must stop at sixteen powers");
  Check(sam::local::ZnPrefixEffortAdmitted(300000,4096,5735,4096,1e-10,true)&&
        !sam::local::ZnPrefixEffortAdmitted(300000,4096,5735,4096,1e-10),
        "execution must consume the preflight's widened request only in adaptive mode");
  const auto clipped=ZnPlanBoundedRetry(ZnBoundedRetryStage::kWidth,18000,5735,2457,16,true);
  Check(clipped.cap+clipped.extra==8999&&clipped.cap==5735,
        "partial/full crossover must clip the proposed growth while preserving the expanded prefix");
  const auto legal=sam::local::ZnAdmittedRetryGrowth(1639,[](std::size_t growth){return growth<=7;});
  Check(legal==7,"try a smaller admitted width when the nominal request exceeds the ledger");
  Check(sam::local::ZnAdmittedRetryGrowth(1639,[](std::size_t){return false;})==0,
        "reject growth when every positive increment exceeds the ledger");
  Check(sam::local::ZnAdmittedRetryGrowth(100,[](std::size_t g){return g>=76&&g<=82;},
        [](std::size_t high){return high>=76?76u:1u;})==82,
        "an affordable group solver at an intermediate width must survive rejection on the owner route");
  const auto max=std::numeric_limits<std::size_t>::max();
  Check(ZnPlanBoundedRetry(0,18000,256,256,max).stage==ZnBoundedRetryStage::kNone,
        "power overflow must fall back");
  Check(ZnPlanBoundedRetry(1,max,256,max,12).stage==ZnBoundedRetryStage::kNone,
        "width overflow must fall back");
  double sum=0;
  for(std::size_t attempt=1;attempt<=128;++attempt){
    const auto delta=sam::local::ZnBoundedRetryProbeFailure(7,attempt);
    Check(delta>0&&delta<1e-12,"each probe needs a positive, stricter delta");
    sum+=2*7*delta;
  }
  Check(sum<1e-12&&sum>0.99e-12,"both probe families across sectors must share one cut budget");
  std::cout<<"PASS bounded retry policy and probability budget\n";
}
