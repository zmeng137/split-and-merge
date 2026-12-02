// SHA-256 against FIPS 180-4 vectors, plus streaming == one-shot for every
// split point around the 64-byte block and 56-byte padding boundaries.
#include "contracts/sha256.h"
#include "contracts/sha256_stream.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
void Check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
std::string Hex(const std::string& text) {
  return sam::Sha256Hex(sam::ComputeSha256(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}
}  // namespace

int main() {
  Check(Hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty");
  Check(Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
  Check(Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "two blocks");
  Check(Hex(std::string(1000000, 'a')) ==
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "million a");
  std::vector<std::uint8_t> data(200);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i * 131 + 7);
  for (std::size_t size = 0; size <= data.size(); ++size) {
    const auto whole = sam::ComputeSha256(data.data(), size);
    for (std::size_t split = 0; split <= size; ++split) {
      sam::detail::Sha256State state;
      state.Update(data.data(), split);
      state.Update(data.data() + split, size - split);
      Check(state.Final() == whole, "streaming differs from one-shot");
    }
  }
  Check(sam::ParseSha256Hex("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD") ==
            sam::ComputeSha256(reinterpret_cast<const std::uint8_t*>("abc"), 3), "hex parse");
  std::puts("sha256 PASS");
  return 0;
}
