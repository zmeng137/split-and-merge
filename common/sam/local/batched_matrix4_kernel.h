#ifndef SAM_LOCAL_BATCHED_MATRIX4_KERNEL_H_
#define SAM_LOCAL_BATCHED_MATRIX4_KERNEL_H_

#include "contracts/sam_types.h"

#include <array>
#include <cstddef>
#include <vector>

namespace sam::local {

using FourAmplitudes = std::array<Complex, 4>;

/** Apply an input-major 4x4 gate to contiguous `[group][basis]` buffers. */
void ApplyInputMajorMatrix4Contiguous(const Matrix4 &gate,
                                      const Complex *group_inputs,
                                      std::size_t group_count,
                                      Complex *group_outputs);

/** Same checked arithmetic using one calling thread and no BLAS/OpenMP team. */
void ApplyInputMajorMatrix4ContiguousSerial(const Matrix4 &gate,
                                           const Complex *group_inputs,
                                           std::size_t group_count,
                                           Complex *group_outputs);

/** Apply the input-major 4x4 gate to independent scratch batches. */
void ApplyInputMajorMatrix4Batches(std::vector<FourAmplitudes> *batches,
                                   const Matrix4 &gate,
                                   std::size_t threads);

}  // namespace sam::local

#endif  // SAM_LOCAL_BATCHED_MATRIX4_KERNEL_H_
