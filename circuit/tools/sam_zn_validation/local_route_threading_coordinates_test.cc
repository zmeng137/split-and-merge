#include "platform/local_threaded_scan.h"
#include "symmetry/zn_column_product.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
namespace zn = sam::symmetry;
namespace detail = sam::platform::detail;
using S = std::size_t;
using Column = std::pair<S,S>;
using Tuple = std::array<Column,3>;
using Groups = std::array<std::vector<Tuple>,4>;
constexpr std::array<S,4> one{3,0,2,1}, left{3,0,2,4}, right{0,4,1,3};
constexpr S order = one.size();

void Check(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}

Groups PhysicalTuples(S width) {
  Groups g;
  g[0].push_back({});
  for (S i = 0; i < width; ++i) {
    Groups next;
    // Expand explicit physical tuples in sector order. No production charge
    // space, prefix sums, or encode/decode is used to construct the oracle.
    for (S prefix_charge = 0; prefix_charge < order; ++prefix_charge) {
      for (S q = 0; q < order; ++q) for (S z = 0; z < one[q]; ++z) {
        for (auto tuple : g[prefix_charge]) {
          tuple[i] = {q,z};
          next[(prefix_charge + q) % order].push_back(tuple);
        }
      }
    }
    g = std::move(next);
  }
  return g;
}

struct BondSide { S charge, index, physical_charge, physical_index; };
struct Transfer {
  BondSide row, col;
  Column source;
  Tuple target;
  S value;
};

S Run(S width, S cut_width, const std::array<S,3>& permutation, int threads) {
  const auto left_tuples = PhysicalTuples(cut_width);
  const auto right_tuples = PhysicalTuples(width-cut_width);
  const auto whole_tuples = PhysicalTuples(width);
  std::map<Tuple,Column> coordinate;
  for (S q = 0; q < order; ++q) for (S i = 0; i < whole_tuples[q].size(); ++i) {
    Check(coordinate.emplace(whole_tuples[q][i],Column{q,i}).second,
          "physical enumeration repeated a tuple");
  }
  const auto input = [&] {
    std::vector<Transfer> values;
    for (S qm = 0; qm < order; ++qm) {
      std::vector<BondSide> rows, cols;
      for (S q = 0; q < order; ++q) {
        const S k = (qm + order - q) % order;
        for (S p = 0; p < left_tuples[k].size(); ++p) for (S i = 0; i < left[q]; ++i) {
          rows.push_back({q,i,k,p});
        }
      }
      for (S k = 0; k < order; ++k) {
        const S q = (qm + k) % order;
        for (S i = 0; i < right[q]; ++i) for (S p = 0; p < right_tuples[k].size(); ++p) {
          cols.push_back({q,i,k,p});
        }
      }
      for (const auto& col : cols) for (const auto& row : rows) {
        auto target = left_tuples[row.physical_charge][row.physical_index];
        const auto& tail = right_tuples[col.physical_charge][col.physical_index];
        std::copy_n(tail.begin(),width-cut_width,target.begin()+cut_width);
        Tuple source{};
        for (S i = 0; i < width; ++i) source[permutation[i]] = target[i];
        values.push_back({row,col,coordinate.at(source),target,values.size()+1});
      }
    }
    return values;
  }();
  const zn::ZnColumnProductCut product(zn::ZnChargeSpace({one.begin(),one.end()}),
                                       cut_width,width-cut_width);
  const zn::ZnTwoColumnLayout layout(zn::ZnChargeSpace({left.begin(),left.end()}),
      product.left.space(),product.right.space(),zn::ZnChargeSpace({right.begin(),right.end()}));
  Check(input.size() == layout.elements(), "physical enumeration missed a tensor amplitude");
  std::atomic<unsigned> team{0};
  std::vector<S> addresses(input.size()), output(input.size());
  detail::ForLocalRanges(input.size(),128,[&](S begin,S end,S) {
#ifdef _OPENMP
    team.fetch_or(1u << omp_get_thread_num(), std::memory_order_relaxed);
#else
    team.store(1, std::memory_order_relaxed);
#endif
    for (S i = begin; i < end; ++i) {
      // Reverse source visitation so identity offset cannot pass by accident.
      const auto& v = input[input.size()-1-i];
      const auto [a,b] = product.split_permuted({v.source.first,v.source.second},permutation);
      const auto loc = layout.locate({v.row.charge,v.row.index,a.charge,a.index,
                                      b.charge,b.index,v.col.charge,v.col.index});
      const auto expanded = layout.expand(loc.charge,loc.row,loc.column);
      const auto joined = product.join({expanded.first_charge,expanded.first_index},
                                        {expanded.second_charge,expanded.second_index});
      const auto expected = coordinate.at(v.target);
      Check(joined.charge == expected.first && joined.index == expected.second,
            "joined grouped coordinate disagrees with explicit physical tuple");
      addresses[i] = loc.offset;
    }
  });
  for (S i = 0; i < input.size(); ++i) {
    auto& slot = output.at(addresses[i]);
    Check(!slot,"grouped coordinate write repeated a destination");
    slot = input[input.size()-1-i].value;
  }
  for (S i = 0; i < output.size(); ++i) {
    Check(output[i] == i+1,"grouped coordinate mapped amplitude to the wrong offset");
  }
  Check((team.load() & ~1u) != 0 ? threads > 1 : threads == 1,
        "unexpected grouped coordinate worker participation");
  std::printf("width=%zu cut=%zu amplitudes=%zu worker_mask=%u\n",
              width,cut_width,input.size(),team.load());
  return input.size();
}
}  // namespace

int main() {
  int threads = 1;
#ifdef _OPENMP
  omp_set_dynamic(0);
  threads = omp_get_max_threads();
  Check(threads >= 1 && threads < 8,"use between one and seven OpenMP threads");
#endif
  const S first = Run(2,1,{1,0,2},threads);
  const S second = Run(3,1,{2,0,1},threads);
  const S third = Run(3,2,{1,2,0},threads);
  std::printf("local_route_threading_coordinates_test PASS amplitudes=%zu threads=%d\n",
              first+second+third,threads);
}
