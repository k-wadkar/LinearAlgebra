#include <linalg/TriangularSolve.hpp>
#include <stdexcept>
#include <cmath>


namespace linalg {
	
	namespace {
		void validateTriangularSystem(const Matrix& T, const Matrix& b) {
			if (T.rows() != T.cols()) {
				throw std::invalid_argument("Triangular matrix is not a square matrix.");
			}
			else if (T.rows() != b.rows()) {
				throw std::invalid_argument("Triangular matrix and b have incompatible dimensions.");
			}
			else if (b.cols() != 1) {
				throw std::invalid_argument("b is not a column vector.");
			}
		}
	}
	
	Matrix solveUnitLowerTriangular(
		const Matrix& L,
		const Matrix& b
	) {
		validateTriangularSystem(L, b);

		linalg::Matrix y(L.rows(), 1);

		for (std::size_t i = 0; i < y.rows(); i++) {
			double acc = 0;

			for (std::size_t j = 0; j < i; j++) {
				acc = std::fma(L(i, j), y(j, 0), acc);
			}
			y(i, 0) = b(i, 0) - acc;
		}

		return y;
	}

	Matrix solveLowerTriangular(
		const Matrix& L,
		const Matrix& b
	) {
		validateTriangularSystem(L, b);

		linalg::Matrix y(L.rows(), 1);

		for (std::size_t i = 0; i < y.rows(); i++) {
			double acc = 0;

			for (std::size_t j = 0; j < i; j++) {
				acc = std::fma(L(i, j), y(j, 0), acc);
			}
			if (L(i, i) == 0.0) {
				throw std::invalid_argument("Zero or infinite solutions.");
			}

			y(i, 0) = (b(i, 0) - acc) / L(i, i);
		}

		return y;
	}

	Matrix solveUpperTriangular(
		const Matrix& U,
		const Matrix& y
	) {
		validateTriangularSystem(U, y);

		linalg::Matrix x(U.rows(), 1);

		for (std::size_t i = x.rows(); i > 0; i--) {
			double acc = 0;

			for (std::size_t j = x.rows(); j > i; j--) {
				acc = std::fma(U(i - 1, j - 1), x(j - 1, 0), acc);
			}
			if (U(i - 1, i - 1) == 0.0) {
				throw std::invalid_argument("Zero or infinite solutions.");
			}

			x(i - 1, 0) = (y(i - 1, 0) - acc) / U(i - 1, i - 1);
		}

		return x;
	}
}