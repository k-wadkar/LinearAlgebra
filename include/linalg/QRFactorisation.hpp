#pragma once

#include <linalg/Matrix.hpp>

namespace linalg {

	struct QRFactorisation {
		Matrix Q;
		Matrix R;

		// Returns the least-squares solution x (n x 1) minimising ||b - Ax||_2, by solving Rx = Q^T b. For square A
		// this is the exact solution of Ax = b. b must be a single column with m rows; otherwise throws std::invalid_argument.
		// The normal equations A^T A x = A^T b are never formed, since that would square the condition number of A.
		Matrix solve(const Matrix& b) const;
	};
}