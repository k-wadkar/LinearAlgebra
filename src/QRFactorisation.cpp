#include <linalg/QRFactorisation.hpp>
#include <linalg/TriangularSolve.hpp>
#include <stdexcept>
#include <cmath>

namespace linalg {
	
	// Column helpers used only by modified Gram-Schmidt. They work on columns of a matrix in place, by index,
	// so no column is ever copied out. Storage is row-major, so walking down a column is strided; this is
	// acceptable until a benchmark shows otherwise.
	namespace {
		// Dot product of columns i and j of X, accumulated with fma (one rounding per term).
		double columnDot(const Matrix& X, std::size_t i, std::size_t j) {
			double acc = 0;
			
			for (std::size_t k = 0; k < X.rows(); k++) {
				acc = std::fma(X(k, i), X(k, j), acc);
			}

			return acc;
		}
		
		// Euclidean norm of column i. Computes sqrt(sum of squares) directly, so it overflows to Inf for entries
		// above about 1e154 even when the true norm fits in a double (LAPACK's dnrm2 rescales to avoid this).
		double columnNorm(const Matrix& X, std::size_t i) {
			return std::sqrt(columnDot(X, i, i));
		}

		// Divides every entry of column col_number by divisor, in place. Rejects zero and non-finite divisors.
		Matrix& divideColumn(Matrix& X, const std::size_t col_number, const double divisor) {
			if (col_number >= X.cols()) {
				throw std::out_of_range("Attempting to access out-of-bounds matrix column.");
			}

			if (divisor == 0 || !std::isfinite(divisor)) {
				throw std::invalid_argument("Attempted to divide a column by zero or a non-finite value.");
			}

			// Apply the same scale to each element in the selected column.
			for (std::size_t i = 0; i < X.rows(); i++) {
				X(i, col_number) /= divisor;
			}

			return X;
		}

	}
	
	QRFactorisation Matrix::qrFactorisation() const {
		if ((*this).rows() < (*this).cols()) {
			throw std::invalid_argument("Reduced QR factorisation requires at least as many rows as columns.");
		}

		// MGS works in place on Q: column i holds the partly orthogonalised v_i until step i, then the finished q_i.
		// Columns to the left of i are finished q's; columns to the right still hold v's being cleaned.
		Matrix Q = (*this);
		Matrix R((*this).cols(), (*this).cols());


		for (std::size_t i = 0; i < (*this).cols(); i++) {
			// r_ii is the length of what remains of column i after removing q_0 ... q_(i-1).
			// Exactly zero means column i depended exactly on the earlier columns. A non-finite r_ii comes from
			// an Inf/NaN entry, or from squares overflowing for entries above about 1e154. Both are rejected here,
			// before divideColumn, so the caller gets a contract-level message.
			R(i, i) = columnNorm(Q, i);
			
			if (R(i, i) == 0 || !std::isfinite(R(i, i))) {
				throw std::invalid_argument("Reduced QR factorisation requires linearly independent columns with finite entries and norms.");
			}
			
			divideColumn(Q, i, R(i, i));

			// Remove the q_i component from every later column straight away. Using the updated v_j here,
			// rather than the original a_j, is what makes this modified (not classical) Gram-Schmidt.
			for (std::size_t j = i + 1; j < (*this).cols(); j++) {
				R(i, j) = columnDot(Q, i, j);

				for (std::size_t k = 0; k < (*this).rows(); k++) {
					Q(k, j) = std::fma(-R(i, j), Q(k, i), Q(k, j));
				}
			}
		}

		return { Q, R };
	}

	Matrix QRFactorisation::solve(const Matrix& b) const {
		if (b.rows() != (*this).Q.rows() || b.cols() != 1) {
			throw std::invalid_argument("b must be a column vector with as many rows as A.");
		}
		
		// Q^T b holds the coordinates of b's projection onto A's column space, in the orthonormal basis q_1 ... q_n.
		// The part of b outside the column space is dropped here: that is the least-squares residual.
		linalg::Matrix x = linalg::transpose((*this).Q) * b;

		return linalg::solveUpperTriangular((*this).R, x);
	}
}