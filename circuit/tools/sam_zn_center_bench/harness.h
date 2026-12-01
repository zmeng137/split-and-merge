#pragma once

#include "oracle.h"
#include "platform/scalapack_zn_tensor.h"
#include "third_party/json.hpp"

namespace center_bench {
namespace native = sam::platform;
using Json = nlohmann::json;
using Session = native::ScalapackNativeGemm;
using Pair = native::NativeZnTensorPair;

constexpr long double kTolerance = 1e-10L;
constexpr Size kWorkspaceBytes = Size{384} << 20;
constexpr Size kMaximumTensorElements = 2'000'000;

struct Arguments {
  std::string mode;
  Size threads = 0;
  Size bond = 47;
  Size outer_left = 17;
  Size outer_right = 9;
  Size tile = 16;
};

void Mpi(int status);
[[noreturn]] void Abort(const char* scope, const char* message) noexcept;
Pair MakeInput(const Session&, const Dimensions&, Size tile, Size seed);

class InputBytes {
 public:
  explicit InputBytes(const Pair&);
  void CheckUnchanged(const Pair&) const;
 private:
  struct Block {
    const native::ScalapackComplex128* data;
    std::vector<unsigned char> bytes;
  };
  std::vector<Block> blocks_;
};

struct Errors {
  double merged_relative_frobenius;
  double maximum_sector_relative_frobenius;
  double canonical_error;
  Size checked_coefficients;
  Size checked_gram_entries;
};

// Full mode covers every allowed merged coefficient and all Gram entries.
// Sampled mode evaluates a deterministic subset outside the timed interval.
Errors Verify(const Session&, const Dimensions&, Size seed,
              const Pair& input, const Pair& result, const Sizes& expected_middle,
              bool move_right, bool full, std::vector<Wide>& coefficients);

Json Correctness(int world_rank, int world_size);
Json Performance(const Arguments&, int world_size);
}  // namespace center_bench
