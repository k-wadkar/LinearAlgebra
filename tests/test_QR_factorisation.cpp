// For testing, use the x64 Developer Command Prompt with working directory LinearAlgebra

// For debug testing, run:
// cmake --build out/build/x64-debug --target test_QR_factorisation
// ctest --test-dir out/build/x64-debug -R QRFactorisationTests -V

// For release testing run:
// cmake --build out/build/x64-release --target test_QR_factorisation
// ctest --test-dir out/build/x64-release -R QRFactorisationTests -V


#include <linalg/Matrix.hpp>
#include <linalg/QRFactorisation.hpp>
#include <iostream>
#include <stdexcept>

// Build an m x n matrix (m >= n) whose top n x n block is 2I and whose remaining rows hold other nonzero values.
// The 2I block guarantees the columns are independent whatever lies below it.
// The shape tests use these inputs so they stay valid once Gram-Schmidt is implemented: a zero or
// rank-deficient input would (correctly) throw on an exactly zero r_jj instead of returning factors.
static linalg::Matrix makeFullColumnRankMatrix(std::size_t rows, std::size_t cols) {
	linalg::Matrix A(rows, cols);

	for (std::size_t i = 0; i < rows; i++) {
		for (std::size_t j = 0; j < cols; j++) {
			if (i < cols) {
				A(i, j) = (i == j) ? 2.0 : 0.0;
			}
			else {
				A(i, j) = 1.0 / static_cast<double>(i + j + 2);
			}
		}
	}

	return A;
}

// Checks that an m x n input gives reduced factors Q (m x n) and R (n x n), and leaves the input unchanged.
static bool checkReducedShapes(const char* testName, std::size_t rows, std::size_t cols) {
	const linalg::Matrix A = makeFullColumnRankMatrix(rows, cols);
	const linalg::Matrix originalA = A;

	try {
		const linalg::QRFactorisation qr = A.qrFactorisation();

		const bool qShapeOk = qr.Q.rows() == rows && qr.Q.cols() == cols;
		const bool rShapeOk = qr.R.rows() == cols && qr.R.cols() == cols;
		const bool inputUnchanged = A.isApprox(originalA);

		if (!qShapeOk || !rShapeOk || !inputUnchanged) {
			std::cerr << "FAILED: " << testName << ". Expected Q " << rows << "x" << cols
				<< " and R " << cols << "x" << cols << ", got Q " << qr.Q.rows() << "x" << qr.Q.cols()
				<< " and R " << qr.R.rows() << "x" << qr.R.cols()
				<< (inputUnchanged ? "" : "; the input was modified") << ".\n";
			return false;
		}
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: " << testName << " threw: " << error.what() << '\n';
		return false;
	}

	std::cout << "PASSED: " << testName << ".\n";
	return true;
}

static bool testSquareShapes() {
	return checkReducedShapes("3x3 QR returns a 3x3 Q and a 3x3 R", 3, 3);
}

static bool testTallShapes() {
	// The case reduced QR exists for: Q keeps A's shape, R is only n x n (full QR would give an m x m Q).
	return checkReducedShapes("5x2 QR returns a 5x2 Q and a 2x2 R", 5, 2);
}

static bool testSingleColumnShapes() {
	// One column: Q is the column normalised, R is the 1x1 matrix holding its length.
	return checkReducedShapes("4x1 QR returns a 4x1 Q and a 1x1 R", 4, 1);
}

// Verifies the agreed contract: reduced QR via Gram-Schmidt needs m >= n, because more columns than rows
// forces the columns to be linearly dependent. (QR itself exists for wide matrices; this function does not compute it.)
static bool testWideMatrixThrows() {
	linalg::Matrix A(2, 3);
	A(0, 0) = 1.0;
	A(1, 1) = 1.0;
	A(0, 2) = 1.0;

	bool threw = false;
	try {
		(void)A.qrFactorisation();
	}
	catch (const std::invalid_argument&) {
		threw = true;
	}

	if (!threw) {
		std::cerr << "FAILED: QR factorisation accepted a wide (2x3) matrix.\n";
		return false;
	}

	std::cout << "PASSED: QR factorisation rejects a wide matrix.\n";
	return true;
}


int main() {
	bool allPassed = true;

	// Keep running every test even if an earlier test fails.
	allPassed = testSquareShapes() && allPassed;
	allPassed = testTallShapes() && allPassed;
	allPassed = testSingleColumnShapes() && allPassed;
	allPassed = testWideMatrixThrows() && allPassed;

	// Return the conventional process status: zero means success, nonzero means failure.
	return allPassed ? 0 : 1;
}
