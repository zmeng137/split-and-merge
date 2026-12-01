#ifndef SAM_LOCAL_FACTORIZATION_MEMORY_H_
#define SAM_LOCAL_FACTORIZATION_MEMORY_H_

#include "contracts/sam_types.h"
#include "local/local_errors.h"
#include "local/memory_budget.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace sam::local {

struct SvdPayloadFootprint {
  std::size_t raw_resident_bytes;
  std::size_t retained_factor_bytes;
  std::size_t spectrum_snapshot_bytes;
  std::size_t final_resident_bytes;
  std::size_t retention_peak_resident_bytes;
};

inline SvdPayloadFootprint ComputeSvdPayloadFootprint(
    std::size_t rows, std::size_t columns, std::size_t full_rank,
    std::size_t retained_rank) {
  if (rows == 0 || columns == 0 ||
      full_rank != std::min(rows, columns) || retained_rank == 0 ||
      retained_rank > full_rank) {
    throw LocalInputError("SVD payload footprint shape or rank is invalid");
  }

  const std::size_t raw_resident_bytes = CheckedAdd(
      {CheckedMultiply({rows, full_rank, sizeof(Complex)}),
       CheckedMultiply({full_rank, sizeof(double)}),
       CheckedMultiply({full_rank, columns, sizeof(Complex)})});
  const std::size_t retained_factor_bytes = CheckedAdd(
      {CheckedMultiply({rows, retained_rank, sizeof(Complex)}),
       CheckedMultiply({retained_rank, sizeof(double)}),
       CheckedMultiply({retained_rank, columns, sizeof(Complex)})});
  const std::size_t spectrum_snapshot_bytes =
      CheckedMultiply({full_rank, sizeof(std::uint64_t)});
  const std::size_t final_resident_bytes =
      CheckedAdd({retained_factor_bytes, spectrum_snapshot_bytes});
  return {raw_resident_bytes, retained_factor_bytes,
          spectrum_snapshot_bytes, final_resident_bytes,
          CheckedAdd({raw_resident_bytes, final_resident_bytes})};
}

}  // namespace sam::local

#endif  // SAM_LOCAL_FACTORIZATION_MEMORY_H_
