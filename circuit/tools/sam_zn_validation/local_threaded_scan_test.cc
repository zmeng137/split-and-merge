#include "platform/local_threaded_scan.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using sam::platform::detail::ForLocalRanges;
using sam::platform::detail::LocalComplexAllFinite;
using sam::platform::detail::LocalComplexNormSquared;
using sam::platform::detail::LocalRangeCount;

struct Complex {
  double real;
  double imag;
};

constexpr std::size_t kCount = 131101;
constexpr std::size_t kGrain = 4096;

void Check(bool condition, const char* failure) {
  if (!condition) throw std::runtime_error(failure);
}

void SetThreads([[maybe_unused]] int threads) {
#ifdef _OPENMP
  omp_set_dynamic(0);
  omp_set_num_threads(threads);
#endif
}

std::size_t CheckCoverage(int requested_threads) {
  SetThreads(requested_threads);
  const auto chunks = LocalRangeCount(kCount, kGrain);
  std::vector<unsigned> visits(kCount, 0);
  std::vector<std::size_t> starts(chunks), ends(chunks);
  std::vector<int> workers(chunks, -1);
  ForLocalRanges(kCount, kGrain, [&](auto begin, auto end, auto chunk) {
    Check(chunk < chunks && begin < end && end <= kCount, "invalid chunk bounds");
    starts[chunk] = begin;
    ends[chunk] = end;
    for (auto i = begin; i < end; ++i) ++visits[i];
#ifdef _OPENMP
    workers[chunk] = omp_get_thread_num();
#else
    workers[chunk] = 0;
#endif
  });
  Check(std::all_of(visits.begin(), visits.end(), [](auto n) { return n == 1; }),
        "ranges did not visit each active element exactly once");
  Check(starts.front() == 0 && ends.back() == kCount, "ranges omit an endpoint");
  Check(std::equal(ends.begin(), ends.end() - 1, starts.begin() + 1),
        "ranges are not ordered and contiguous");
  const std::set<int> distinct(workers.begin(), workers.end());
  Check(!distinct.count(-1), "a chunk never ran");
  static std::vector<std::size_t> serial_starts, serial_ends;
  if (requested_threads == 1) {
    serial_starts = starts;
    serial_ends = ends;
  } else {
    Check(starts == serial_starts && ends == serial_ends, "ranges depend on thread count");
  }
#ifdef _OPENMP
  Check(distinct.size() == static_cast<std::size_t>(requested_threads),
        "configured OpenMP workers did not participate");
#else
  Check(distinct.size() == 1, "serial ranges used multiple workers");
#endif
  return distinct.size();
}

void CheckExceptions() {
  const auto chunks = LocalRangeCount(kCount, kGrain);
  std::vector<unsigned> calls(chunks, 0);
  for (const int threads : {1, 2, 4}) {
    SetThreads(threads);
    std::fill(calls.begin(), calls.end(), 0);
    bool observed = false;
    try {
      ForLocalRanges(kCount, kGrain, [&](auto, auto, auto chunk) {
        ++calls[chunk];
        if (chunk == 1 || chunk == chunks - 1) throw chunk;
      });
    } catch (std::size_t chunk) {
      Check(chunk == 1, "exception did not come from the lowest failing chunk");
      observed = true;
    }
    Check(observed, "worker exception disappeared");
    Check(std::all_of(calls.begin(), calls.end(), [](auto n) { return n == 1; }),
          "a worker exception reached the caller before all chunks finished");
  }
}

struct OverloadedCallback {
  void operator()(std::size_t&&, std::size_t&&, std::size_t&&) const noexcept {}
  void operator()(const std::size_t&, const std::size_t&, const std::size_t& chunk) const {
    if (chunk == 1) throw chunk;
  }
};

void CheckOverloadedException() {
  SetThreads(4);
  try {
    ForLocalRanges(kCount, kGrain, OverloadedCallback{});
  } catch (std::size_t chunk) {
    Check(chunk == 1, "overloaded callback rethrew the wrong exception");
    return;
  }
  Check(false, "overloaded callback exception disappeared");
}

void CheckNested() {
#ifdef _OPENMP
  SetThreads(4);
  const auto previous_levels = omp_get_max_active_levels();
  omp_set_max_active_levels(2);
  // Measure the inner execution context while allowing nested teams globally.
  int outer_size = 0;
  bool stayed_on_caller = true;
#pragma omp parallel num_threads(2)
  {
#pragma omp single
    {
      outer_size = omp_get_num_threads();
      const auto caller = omp_get_thread_num();
      const auto level = omp_get_level();
      std::vector<unsigned> on_caller(LocalRangeCount(kCount, kGrain));
      ForLocalRanges(kCount, kGrain, [&](auto, auto, auto chunk) {
        on_caller[chunk] = omp_get_level() == level && omp_get_thread_num() == caller;
      });
      stayed_on_caller = std::all_of(on_caller.begin(), on_caller.end(),
                                     [](auto n) { return n == 1; });
    }
  }
  omp_set_max_active_levels(previous_levels);
  Check(outer_size == 2 && stayed_on_caller, "nested scan did not stay on its caller");
#endif
}

long double CheckDyadicMatrix(std::size_t rows, std::size_t columns, std::size_t padding) {
  const auto leading_dimension = rows + padding;
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<Complex> values(leading_dimension * columns, {nan, nan});
  constexpr Complex pattern[] = {{64, -0.125}, {0.5, -0.0625}, {0, 1}, {0.0078125, 0}};
  constexpr unsigned exact_units[] = {67109120, 4160, 16384, 1};
  const auto count = rows * columns;
  long double expected = 0;
  for (std::size_t p = 0; p < 4; ++p) {
    expected += static_cast<long double>(count / 4 + (p < count % 4)) * exact_units[p];
  }
  expected = std::ldexp(expected, -14);
  long double legacy = 0;
  for (std::size_t col = 0; col < columns; ++col) {
    for (std::size_t row = 0; row < rows; ++row) {
      const auto value = pattern[(col * rows + row) % 4];
      values[col * leading_dimension + row] = value;
      legacy += static_cast<long double>(value.real) * value.real +
                static_cast<long double>(value.imag) * value.imag;
    }
  }
  Check(legacy == expected, "legacy accumulation differs from the exact dyadic reference");
  long double first = 0;
  for (const int threads : {1, 2, 4}) {
    SetThreads(threads);
    const auto norm = LocalComplexNormSquared(values.data(), rows, columns, leading_dimension);
    if (threads == 1) first = norm;
    Check(norm == expected && norm == first, "dyadic norm differs from reference or across T");
    Check(LocalComplexAllFinite(values.data(), rows, columns, leading_dimension),
          "finite scan inspected NaN padding");
    auto& last = values[(columns - 1) * leading_dimension + rows - 1];
    const auto original = last;
    last.imag = std::numeric_limits<double>::infinity();
    Check(!LocalComplexAllFinite(values.data(), rows, columns, leading_dimension),
          "finite scan missed active imaginary infinity");
    Check(std::isinf(LocalComplexNormSquared(values.data(), rows, columns, leading_dimension)),
          "norm lost active infinity");
    last.imag = nan;
    Check(std::isnan(LocalComplexNormSquared(values.data(), rows, columns, leading_dimension)),
          "norm lost active NaN");
    last = original;
    const auto initial = values.front();
    values.front().real = nan;
    Check(!LocalComplexAllFinite(values.data(), rows, columns, leading_dimension),
          "finite scan missed active real NaN");
    values.front() = initial;
  }
  return first;
}

void CheckRoundedMatrix() {
  std::vector<Complex> values(kCount, {std::ldexp(1.0, -11), 0});
  values.front().real = std::ldexp(1.0, 24);
  const auto exact = std::ldexp(1.0L, 48) + std::ldexp(static_cast<long double>(kCount - 1), -22);
  long double legacy = 0;
  for (const auto value : values) legacy += static_cast<long double>(value.real) * value.real;
  long double first = 0;
  for (const int threads : {1, 2, 4}) {
    SetThreads(threads);
    const auto norm = LocalComplexNormSquared(values.data(), kCount, 1, kCount);
    if (threads == 1) first = norm;
    Check(norm == first, "rounded norm differs across T");
    Check(std::fabs(norm - exact) <= std::fabs(legacy - exact),
          "rounded norm was less accurate than legacy for this matrix");
  }
  std::cout << "rounded_abs_error=" << std::fabs(first - exact)
            << " legacy_abs_error=" << std::fabs(legacy - exact) << '\n';
}

template <class Error, class Callback>
void CheckThrows(Callback callback, const char* failure) {
  bool threw = false;
  try {
    callback();
  } catch (const Error&) {
    threw = true;
  }
  Check(threw, failure);
}

void CheckValidation() {
  Check(LocalRangeCount(0, kGrain) == 0 && LocalRangeCount(1, kGrain) == 1,
        "empty or tiny range used the wrong chunk count");
  Check(LocalRangeCount(std::numeric_limits<std::size_t>::max(), 1) <= 256,
        "range storage is unbounded");
  const auto unexpected = [](auto, auto, auto) { Check(false, "unexpected empty range callback"); };
  ForLocalRanges(0, kGrain, unexpected);
  CheckThrows<std::invalid_argument>([&] { ForLocalRanges(1, 0, unexpected); },
                                     "zero grain was accepted");
  for (const int threads : {1, 2, 4}) {
    SetThreads(threads);
    Check(LocalComplexNormSquared<Complex>(nullptr, 0, 6, 0) == 0 &&
          LocalComplexNormSquared<Complex>(nullptr, 7, 0, 0) == 0,
          "empty norm did not return zero");
    Check(LocalComplexAllFinite<Complex>(nullptr, 0, 6, 0) &&
          LocalComplexAllFinite<Complex>(nullptr, 7, 0, 0), "empty matrix was not finite");
  }
  const Complex value{0, 0};
  constexpr auto limit = std::numeric_limits<std::size_t>::max();
  CheckThrows<std::invalid_argument>(
      [] { (void)LocalComplexNormSquared<Complex>(nullptr, 1, 1, 1); }, "null data accepted");
  CheckThrows<std::invalid_argument>(
      [&] { (void)LocalComplexAllFinite(&value, 2, 1, 1); }, "short leading dimension accepted");
  CheckThrows<std::overflow_error>(
      [&] { (void)LocalComplexNormSquared(&value, 2, limit, 2); }, "element count overflow accepted");
  CheckThrows<std::overflow_error>(
      [&] { (void)LocalComplexAllFinite(&value, 1, 2, limit); }, "padded offset overflow accepted");
  CheckThrows<std::overflow_error>(
      [&] { (void)LocalComplexAllFinite(&value, 1, limit / sizeof(Complex) + 1, 1); },
      "byte extent overflow accepted");
}
}  // namespace

int main() {
  try {
    std::cout << std::setprecision(std::numeric_limits<long double>::max_digits10);
    for (const int threads : {1, 2, 4}) {
      const auto workers = CheckCoverage(threads);
      std::cout << "requested_threads=" << threads << " participating_workers=" << workers << '\n';
    }
    CheckExceptions();
    CheckOverloadedException();
    CheckNested();
    CheckValidation();
    const auto tall = CheckDyadicMatrix(131101, 1, 13);
    const auto wide = CheckDyadicMatrix(1, 100003, 2);
    const auto padded = CheckDyadicMatrix(213, 877, 6);
    const auto contiguous = CheckDyadicMatrix(213, 877, 0);
    const auto small = CheckDyadicMatrix(2, 3, 4);
    CheckRoundedMatrix();
    std::cout << "PASS local_threaded_scan long_double_bytes=" << sizeof(long double)
              << " long_double_digits=" << std::numeric_limits<long double>::digits
              << " dyadic_norms=" << tall << ',' << wide << ',' << padded << ',' << contiguous
              << ',' << small << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL local_threaded_scan " << error.what() << '\n';
    return 1;
  }
}
