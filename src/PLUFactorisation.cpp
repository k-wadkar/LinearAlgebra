#include <linalg/PLUFactorisation.hpp>
#include <linalg/TriangularSolve.hpp>
#include <stdexcept>

namespace linalg {
	PLUFactorisation Matrix::pluFactorisation() const {
		PermutationMatrix P((*this).rows());

		Matrix L((*this).rows(), (*this).rows());

		for (std::size_t i = 0; i < (*this).rows(); i++) {
			L(i, i) = 1.0;
		}

		Matrix U = (*this);

		U.gaussianElimination(0.0, &L, &P);

		return { P, L, U };
	};
	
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