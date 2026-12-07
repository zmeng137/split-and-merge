#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sam::platform::detail {

inline constexpr std::size_t kMaximumLocalRanges = 128;
inline constexpr std::size_t kLocalScanGrain = 32768;

inline std::size_t LocalRangeCount(std::size_t count, std::size_t minimum_chunk) {
  if (minimum_chunk == 0) throw std::invalid_argument("zero local range grain");
  if (count == 0) return 0;
  return std::min(kMaximumLocalRanges, std::max(std::size_t{1}, count / minimum_chunk));
}

namespace local_scan {

template <class Callback>
void RunRanges(std::size_t count, std::size_t chunks, const Callback& callback) {
  if (chunks == 0) return;
  const auto width = count / chunks;
  const auto extra = count % chunks;
  const auto run = [&](std::size_t chunk) noexcept {
    const auto begin = chunk * width + std::min(chunk, extra);
    const auto end = begin + width + (chunk < extra);
    callback(begin, end, chunk);
  };
#ifdef _OPENMP
  if (chunks > 1 && omp_get_level() == 0) {
    const auto threads = std::min(omp_get_max_threads(), static_cast<int>(chunks));
    if (threads > 1) {
#pragma omp parallel for schedule(static) num_threads(threads)
      for (int chunk = 0; chunk < static_cast<int>(chunks); ++chunk) run(chunk);
      return;
    }
  }
#endif
  for (std::size_t chunk = 0; chunk < chunks; ++chunk) run(chunk);
}

template <class Complex>
std::size_t ActiveCount(const Complex* data, std::size_t rows, std::size_t columns,
                        std::size_t leading_dimension) {
  if (rows == 0 || columns == 0) return 0;
  if (!data || leading_dimension < rows) throw std::invalid_argument("invalid local matrix layout");
  // The last active element bounds both the logical count and every offset.
  constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(Complex);
  if (rows > max_elements || columns - 1 > (max_elements - rows) / leading_dimension) {
    throw std::overflow_error("local matrix extent overflow");
  }
  return rows * columns;
}

// Only active spans are visited. A chunk can start or end within a column.
template <class Complex, class Callback>
bool VisitSpans(const Complex* data, std::size_t rows, std::size_t leading_dimension,
                std::size_t begin, std::size_t end, const Callback& callback) noexcept {
  if (rows == leading_dimension) return callback(data + begin, end - begin);
  auto column = begin / rows;
  auto row = begin % rows;
  while (begin < end) {
    const auto length = std::min(rows - row, end - begin);
    if (!callback(data + column * leading_dimension + row, length)) return false;
    begin += length;
    ++column;
    row = 0;
  }
  return true;
}

}  // namespace local_scan

// The callback must be safe to invoke concurrently for disjoint ranges. Every
// range finishes before any callback exception is rethrown on the caller.
template <class Callback>
void ForLocalRanges(std::size_t count, std::size_t minimum_chunk, Callback&& callback) {
  const auto chunks = LocalRangeCount(count, minimum_chunk);
  if constexpr (std::is_nothrow_invocable_v<Callback&, const std::size_t&, const std::size_t&,
                                            const std::size_t&>) {
    local_scan::RunRanges(count, chunks, [&](const auto begin, const auto end, const auto chunk) noexcept {
      callback(begin, end, chunk);
    });
  } else {
    std::array<std::exception_ptr, kMaximumLocalRanges> errors;
    local_scan::RunRanges(count, chunks, [&](const auto begin, const auto end, const auto chunk) noexcept {
      try {
        callback(begin, end, chunk);
      } catch (...) {
        errors[chunk] = std::current_exception();
      }
    });
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
      if (errors[chunk]) std::rethrow_exception(errors[chunk]);
    }
  }
}

// Column-major, with storage for at least (columns - 1) * leading_dimension +
// rows elements when both dimensions are positive. Padding is never read.
template <class Complex>
long double LocalComplexNormSquared(const Complex* data, std::size_t rows, std::size_t columns,
                                   std::size_t leading_dimension) {
  const auto count = local_scan::ActiveCount(data, rows, columns, leading_dimension);
  std::array<long double, kMaximumLocalRanges> partials;
  ForLocalRanges(count, kLocalScanGrain, [&](auto begin, auto end, auto chunk) noexcept {
    long double sum = 0;
    local_scan::VisitSpans(data, rows, leading_dimension, begin, end,
                          [&](const Complex* span, std::size_t length) noexcept {
      for (std::size_t i = 0; i < length; ++i) {
        const auto real = static_cast<long double>(span[i].real);
        const auto imag = static_cast<long double>(span[i].imag);
        sum += real * real + imag * imag;
      }
      return true;
    });
    partials[chunk] = sum;
  });
  // Merge the same partial sums in chunk order for every OpenMP team size.
  const auto chunks = LocalRangeCount(count, kLocalScanGrain);
  long double total = 0;
  for (std::size_t chunk = 0; chunk < chunks; ++chunk) total += partials[chunk];
  return total;
}

template <class Complex>
bool LocalComplexAllFinite(const Complex* data, std::size_t rows, std::size_t columns,
                           std::size_t leading_dimension) {
  const auto count = local_scan::ActiveCount(data, rows, columns, leading_dimension);
  std::array<bool, kMaximumLocalRanges> finite;
  ForLocalRanges(count, kLocalScanGrain, [&](auto begin, auto end, auto chunk) noexcept {
    finite[chunk] = local_scan::VisitSpans(data, rows, leading_dimension, begin, end,
                                         [](const Complex* span, std::size_t length) noexcept {
      for (std::size_t i = 0; i < length; ++i) {
        if (!std::isfinite(span[i].real) || !std::isfinite(span[i].imag)) return false;
      }
      return true;
    });
  });
  const auto chunks = LocalRangeCount(count, kLocalScanGrain);
  return std::all_of(finite.begin(), finite.begin() + chunks, [](bool chunk) { return chunk; });
}

}  // namespace sam::platform::detail
