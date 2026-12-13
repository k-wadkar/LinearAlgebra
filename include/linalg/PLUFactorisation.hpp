#pragma once

#include <linalg/Matrix.hpp>
#include <linalg/PermutationMatrix.hpp>

namespace linalg {

	struct PLUFactorisation {
		PermutationMatrix P;
		Matrix L;
		Matrix U;

		// Solves Ax = b for square A and an n x 1 column b, and returns x (n x 1). 0 x 0 returns 0 x 1.
		// Throws std::invalid_argument if A is not square, b has the wrong shape, or U has an exactly zero pivot.
		// No tolerance is applied, so a nearly singular A may return an inaccurate x without any error.
		Matrix solve(const Matrix& b) const;
	};
}