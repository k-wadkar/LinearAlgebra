#pragma once

#include <linalg/Matrix.hpp>

namespace linalg {
	// Solves Ly = b by forward substitution and returns y (n x 1).
	// Reads only the strictly lower triangle of L: the diagonal is taken to be 1 and entries above it are ignored.
	// Throws std::invalid_argument if L is not square, or b is not a column vector with L.rows() rows.
	Matrix solveUnitLowerTriangular(
		const Matrix& L,
		const Matrix& b
	);

	// Solves Ly = b by forward substitution and returns y (n x 1).
	// Reads only the lower triangle of L, including the diagonal; entries above it are ignored.
	// Throws std::invalid_argument if L is not square, b is not a column vector with L.rows() rows,
	// or a diagonal entry of L is exactly zero.
	Matrix solveLowerTriangular(
		const Matrix& L,
		const Matrix& b
	);

	// Solves Ux = y by backward substitution and returns x (n x 1).
	// Reads only the upper triangle of U, including the diagonal; entries below it are ignored.
	// Throws std::invalid_argument if U is not square, y is not a column vector with U.rows() rows,
	// or a diagonal entry of U is exactly zero.
	Matrix solveUpperTriangular(
		const Matrix& U,
		const Matrix& y
	);
}