#ifndef SAM_CONTRACTS_SHA256_FD_H_
#define SAM_CONTRACTS_SHA256_FD_H_
#include "contracts/sha256.h"
namespace sam {
// Reads exactly expected_size bytes with pread; never closes or changes the
// caller's offset. Rejects early EOF, extra bytes, and read errors. The caller
// binds the descriptor to a regular immutable object and checks pre/post fstat.
Sha256Digest ComputeFileDescriptorSha256(int fd, std::uint64_t expected_size);
}
#endif
