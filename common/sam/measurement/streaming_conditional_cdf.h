#ifndef SAM_MEASUREMENT_STREAMING_CONDITIONAL_CDF_H_
#define SAM_MEASUREMENT_STREAMING_CONDITIONAL_CDF_H_
#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <utility>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace sam::measurement {
struct ConditionalCdfPolicy {
  double mass=1,negative_absolute=0,imaginary_absolute=0,imaginary_relative=0;
};
struct ConditionalChoices {
  // Zero means this rank does not own the shot. Valid indices are encoded +1.
  std::vector<std::uint64_t> indices_plus_one;
  std::vector<double> masses;
};

// Each independent row preserves ascending physical order and compensated sums.
// Several shots can share a row without sharing their random thresholds.
// Caller owns the memory reservation and coordinates exceptions outside threads.
class StreamingConditionalCdf {
 public:
  using S=std::size_t;
  StreamingConditionalCdf(S dimension,S rows,const std::vector<S>& local_rows,
      const std::vector<S>& shot_rows,const std::vector<double>& uniforms,
      ConditionalCdfPolicy policy):dimension_(dimension),policy_(policy) {
    if(!dimension||!rows||shot_rows.empty()||uniforms.size()!=shot_rows.size()||
        !std::isfinite(policy.mass)||policy.mass<=0||
        !std::isfinite(policy.negative_absolute)||policy.negative_absolute<0||
        !std::isfinite(policy.imaginary_absolute)||policy.imaginary_absolute<0||
        !std::isfinite(policy.imaginary_relative)||policy.imaginary_relative<0)
      throw local::LocalInputError("conditional CDF policy/shape invalid");
    result_.indices_plus_one.assign(shot_rows.size(),0);result_.masses.resize(shot_rows.size());
    std::vector<S> lookup(rows,rows);
    states_.resize(local_rows.size());
    for(S i=0;i<local_rows.size();++i){
      if(local_rows[i]>=rows||lookup[local_rows[i]]!=rows)
        throw local::LocalInputError("conditional CDF row ownership invalid");
      lookup[local_rows[i]]=i;
    }
    for(S i=0;i<shot_rows.size();++i){
      if(shot_rows[i]>=rows||!std::isfinite(uniforms[i])||uniforms[i]<0||uniforms[i]>=1)
        throw local::LocalInputError("conditional CDF shot mapping/threshold invalid");
      if(lookup[shot_rows[i]]!=rows)order_.push_back({lookup[shot_rows[i]],i,uniforms[i]*policy.mass});
    }
    std::sort(order_.begin(),order_.end(),[](const Threshold& a,const Threshold& b){
      if(a.row!=b.row)return a.row<b.row;
      return a.value<b.value||(a.value==b.value&&a.shot<b.shot);
    });
    S at=0;for(S row=0;row<states_.size();++row){
      states_[row].next=at;
      while(at<order_.size()&&order_[at].row==row)++at;
      states_[row].end=at;
    }
  }
  void Consume(S row,S physical,sam::Complex z){
    if(!std::isfinite(z.real())||!std::isfinite(z.imag())||
        std::abs(z.imag())>policy_.imaginary_absolute+policy_.imaginary_relative*std::abs(z.real()))
      throw local::NumericalFailure("conditional weight is nonfinite/nonhermitian");
    ConsumeReal(row,physical,z.real());
  }
  void ConsumeReal(S row,S physical,double weight){
    if(!std::isfinite(weight)||weight < -policy_.negative_absolute*std::max(1.0,policy_.mass))
      throw local::NumericalFailure("conditional weight is nonfinite/materially negative");
    weight=std::max(0.0,weight);auto& s=states_[row];
    if(weight>0){s.last=physical+1;s.last_mass=weight;}
    const double y=weight-s.correction,next=s.sum+y;
    s.correction=(next-s.sum)-y;s.sum=next;
    while(s.next<s.end&&order_[s.next].value<next&&weight>0){
      const S shot=order_[s.next++].shot;result_.indices_plus_one[shot]=physical+1;result_.masses[shot]=weight;
    }
  }
  void Finish(S row){
    auto& s=states_[row];
    const double tolerance=policy_.imaginary_absolute+
        policy_.imaginary_relative*std::max(policy_.mass,std::abs(s.sum));
    if(!std::isfinite(s.sum)||s.sum<=0||std::abs(s.sum-policy_.mass)>tolerance||s.last>dimension_)
      throw local::NumericalFailure("conditional stream mass inconsistent with cached environment");
    while(s.next<s.end){const S shot=order_[s.next++].shot;
      result_.indices_plus_one[shot]=s.last;result_.masses[shot]=s.last_mass;}
  }
  ConditionalChoices Take(){return std::move(result_);}
 private:
  struct Threshold {S row,shot;double value;};
  struct State {double sum=0,correction=0,last_mass=0;S last=0,next=0,end=0;};
  S dimension_;ConditionalCdfPolicy policy_;
  std::vector<State> states_;std::vector<Threshold> order_;ConditionalChoices result_;
};

template<class F> std::size_t ParallelCdfRows(std::size_t rows,std::size_t threads,F body){
  if(!threads||threads>static_cast<std::size_t>(INT_MAX))
    throw local::LocalInputError("conditional CDF thread count invalid");
  std::exception_ptr error;int actual=1;
#if defined(_OPENMP)
  const int desired=static_cast<int>(std::max<std::size_t>(1,std::min(rows,threads)));
#pragma omp parallel num_threads(desired) reduction(max:actual)
  {
    actual=omp_get_num_threads();
#pragma omp for schedule(static)
#else
  static_cast<void>(threads);
#endif
    for(std::size_t row=0;row<rows;++row){
      try{body(row);}catch(...){
#if defined(_OPENMP)
#pragma omp critical(sam_conditional_cdf_error)
#endif
        {if(!error)error=std::current_exception();}
      }
    }
#if defined(_OPENMP)
  }
#endif
  if(error)std::rethrow_exception(error);
  return static_cast<std::size_t>(actual);
}
}  // namespace sam::measurement
#endif
