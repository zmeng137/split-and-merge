#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <omp.h>
#ifdef __linux__
#include <sched.h>
#endif

#ifndef SAM_BOUNDARY_SERIAL_REFERENCE
#include "symmetry/distributed/zn_boundary_accumulation.h"
#endif

struct Complex { double real,imag; };
using Size=std::size_t;
void Check(bool value,const char* reason){if(!value)throw std::runtime_error(reason);}
void Serial(const Complex* data,Size rows,Size columns,Size ld,
            std::vector<long double>& re,std::vector<long double>& im){
  for(Size j=0;j<columns;++j)for(Size i=0;i<rows;++i){
    const auto z=data[j*ld+i];const auto at=j*rows+i;
    re[at]+=z.real;im[at]+=z.imag;
  }
}
void Accumulate(const Complex* data,Size rows,Size columns,Size ld,
                std::vector<long double>& re,std::vector<long double>& im){
#ifdef SAM_BOUNDARY_SERIAL_REFERENCE
  Serial(data,rows,columns,ld,re,im);
#else
  sam::platform::detail::AccumulateBoundaryPanel(data,rows,columns,ld,re,im);
#endif
}
void Verify(Size rows,Size columns,Size padding,int threads){
  omp_set_num_threads(threads);
  const Size ld=rows+padding,count=rows*columns;
  const double nan=std::numeric_limits<double>::quiet_NaN();
  std::vector<Complex> data(ld*columns,{nan,nan});
  std::vector<long double> re(count),im(count),expected_re(count),expected_im(count);
  // Severe cancellation distinguishes the original ordered panel sum from
  // regrouping panels. Padding deliberately contains NaNs and must be ignored.
  for(int panel=0;panel<13;++panel){
    for(Size j=0;j<columns;++j)for(Size i=0;i<rows;++i){
      const double small=double(int((i+3*j)%37)-18)/64;
      const double value=panel%3==0?1e17:panel%3==1?small:-1e17;
      data[j*ld+i]={value,-value*.5};
    }
    const auto original=data;
    Serial(data.data(),rows,columns,ld,expected_re,expected_im);
    Accumulate(data.data(),rows,columns,ld,re,im);
    Check(re==expected_re&&im==expected_im,"ordered extended accumulation differs");
    Check(data.empty()||std::memcmp(data.data(),original.data(),data.size()*sizeof(Complex))==0,
          "input or padding changed");
  }
}
int main(){
  omp_set_dynamic(0);
  for(int threads:{1,2,4}){
    Verify(0,13,3,threads);Verify(17,0,5,threads);Verify(37,19,3,threads);
    Verify(1049,513,7,threads);
  }
#ifndef SAM_BOUNDARY_SERIAL_REFERENCE
  {
    std::vector<long double> re(4),im(4);Complex data[4]{};
    bool rejected=false;try{Accumulate(data,2,2,1,re,im);}catch(const std::invalid_argument&){rejected=true;}
    Check(rejected,"invalid leading dimension accepted");
    rejected=false;try{Accumulate(data,2,2,2,re,re);}catch(const std::invalid_argument&){rejected=true;}
    Check(rejected,"aliased accumulators accepted");
    im.pop_back();rejected=false;try{Accumulate(data,2,2,2,re,im);}catch(const std::invalid_argument&){rejected=true;}
    Check(rejected,"short accumulator accepted");
  }
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    Verify(1049,513,7,4);
  }
#endif
  constexpr Size rows=4093,columns=513,ld=4096,panels=128;
  std::vector<Complex> data(ld*columns,{.125,-.0625});
  for(int threads:{1,4}){
    omp_set_num_threads(threads);std::vector<long double> re(rows*columns),im(rows*columns);
    int actual_team=0;std::vector<int> cpus(threads,-1);
#pragma omp parallel num_threads(threads) reduction(max:actual_team)
    {
      actual_team=omp_get_num_threads();
#ifdef __linux__
      cpus[omp_get_thread_num()]=sched_getcpu();
#endif
    }
    Check(actual_team==threads,"requested OpenMP team is not active");
#ifndef SAM_BOUNDARY_SERIAL_REFERENCE
    std::atomic<unsigned> participants{0};
    sam::platform::detail::ForLocalRanges(rows*columns,sam::platform::detail::kLocalScanGrain,
        [&](Size,Size,Size) noexcept {participants.fetch_or(1u<<omp_get_thread_num(),std::memory_order_relaxed);});
    Check(participants.load()==(1u<<threads)-1,"local range helper did not use requested team");
#endif
    std::cout<<"OPENMP_PROBE requested="<<threads<<" actual="<<actual_team<<" max="<<omp_get_max_threads()
             <<" limit="<<omp_get_thread_limit()<<" level="<<omp_get_level()<<" cpus=";
    for(auto cpu:cpus){std::cout<<cpu<<",";}
    std::cout<<"\n";
    const auto begin=std::chrono::steady_clock::now();
    for(Size panel=0;panel<panels;++panel)Accumulate(data.data(),rows,columns,ld,re,im);
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    Check(std::all_of(re.begin(),re.end(),[](long double v){return v==16;}),"benchmark sum differs");
    Check(std::all_of(im.begin(),im.end(),[](long double v){return v==-8;}),"benchmark imaginary sum differs");
    std::cout<<"ACCUMULATION_PASS threads="<<threads<<" rows="<<rows<<" columns="<<columns
             <<" panels="<<panels<<" seconds="<<seconds<<"\n";
  }
}
