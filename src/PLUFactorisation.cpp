#include <linalg/PLUFactorisation.hpp>
#include <linalg/TriangularSolve.hpp>
#include <stdexcept>

namespace linalg {
	Matrix PLUFactorisation::solve(const Matrix& b) const {
		if ((*this).U.rows() != (*this).U.cols()) {
			throw std::invalid_argument("A is not square. Rectangular systems require a different solver.");
		}
		
		if (b.rows() != (*this).P.size() || b.cols() != 1) {
			throw std::invalid_argument("b has the wrong dimension.");
		}
		
		Matrix y = solveUnitLowerTriangular((*this).L, (*this).P * b);

		return solveUpperTriangular((*this).U, y);
	}
}