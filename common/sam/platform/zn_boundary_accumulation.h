#pragma once
#include "platform/local_threaded_scan.h"
#include <vector>

namespace sam::platform::detail {

// Panels arrive in their original order. Only independent output elements are
// distributed over threads, so every long-double addition keeps that order.
template<class Complex>
void AccumulateBoundaryPanel(const Complex* data,std::size_t rows,
    std::size_t columns,std::size_t leading_dimension,
    std::vector<long double>& real,std::vector<long double>& imag) {
  const auto count=local_scan::ActiveCount(data,rows,columns,leading_dimension);
  if(real.size()!=count||imag.size()!=count||&real==&imag)
    throw std::invalid_argument("boundary accumulator extent or ownership differs");
  ForLocalRanges(count,kLocalScanGrain,[&](auto begin,auto end,auto) noexcept {
    auto at=begin;
    local_scan::VisitSpans(data,rows,leading_dimension,begin,end,
        [&](const Complex* span,std::size_t length) noexcept {
          for(std::size_t i=0;i<length;++i){
            real[at+i]+=span[i].real;imag[at+i]+=span[i].imag;
          }
          at+=length;return true;
        });
  });
}

}  // namespace sam::platform::detail
