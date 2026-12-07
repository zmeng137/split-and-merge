#ifndef SAM_CONTRACTS_GATE_MATRIX_H_
#define SAM_CONTRACTS_GATE_MATRIX_H_

#include "core/sam_types.h"

#include <array>
#include <string_view>

namespace sam {

Matrix2 MakeIdentity2();
Matrix2 MakeX();
Matrix2 MakeY();
Matrix2 MakeZ();
Matrix2 MakeH();
Matrix2 MakeS();
Matrix2 MakeT();
Matrix2 MakeSqrtX();
Matrix2 MakeSqrtY();
Matrix2 MakeSqrtW();
/// Normalizes a finite nonzero axis and returns Rn(axis, theta).
Matrix2 MakeRotation(std::array<double, 3> axis, double theta);

Matrix4 MakeIdentity4();
Matrix4 MakeCZ();
/// The first ordered endpoint is the CNOT control.
Matrix4 MakeCNOT();
Matrix4 MakeSWAP();
Matrix4 MakeISwap();
Matrix4 MakeFSim(double theta, double phi);

// Fuses local gates applied before a two-site gate in input-major order.
Matrix4 FuseSingleSiteThenTwoSite(const Matrix2 &left, const Matrix2 &right,
                                  const Matrix4 &two_site);

/// Returns the largest element-wise absolute difference between two matrices.
double MaxAbsDifference(const Matrix4 &left, const Matrix4 &right);

void ValidateFinite(const Matrix2 &matrix, std::string_view context);
void ValidateFinite(const Matrix4 &matrix, std::string_view context);
void ValidateUnitary(const Matrix2 &matrix, double tolerance);
void ValidateUnitary(const Matrix4 &matrix, double tolerance);

}  // namespace sam

#endif  // SAM_CONTRACTS_GATE_MATRIX_H_
