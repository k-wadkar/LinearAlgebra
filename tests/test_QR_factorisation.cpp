// For testing, use the x64 Developer Command Prompt with working directory LinearAlgebra

// For debug testing, run:
// cmake --build out/build/x64-debug --target test_QR_factorisation
// ctest --test-dir out/build/x64-debug -R QRFactorisationTests -V

// For release testing run:
// cmake --build out/build/x64-release --target test_QR_factorisation
// ctest --test-dir out/build/x64-release -R QRFactorisationTests -V


#include <linalg/Matrix.hpp>
#include <linalg/QRFactorisation.hpp>
#include <linalg/PLUFactorisation.hpp>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>

// Build a matrix from its entries listed in row-major order, matching the library's storage.
static linalg::Matrix makeMatrix(std::size_t rows, std::size_t cols, std::initializer_list<double> entries) {
	linalg::Matrix M(rows, cols);
	std::size_t k = 0;

	for (double value : entries) {
		M(k / cols, k % cols) = value;
		k++;
	}

	return M;
}

// Build the n x n identity matrix.
static linalg::Matrix identity(std::size_t n) {
	linalg::Matrix I(n, n);
	for (std::size_t i = 0; i < n; i++) {
		I(i, i) = 1.0;
	}
	return I;
}

// Checks the properties every reduced QR of a full-column-rank A must have, without needing the expected factors:
//   1. QR ~= A        (reconstruction; MGS keeps this accurate by construction)
//   2. Q^T Q ~= I     (orthonormal columns; the property floating-point Gram-Schmidt slowly loses)
//   3. Q^T A ~= R     (R recomputed independently by the "multiply by Q^T" method)
//   4. R is upper triangular with a positive diagonal (entries below the diagonal exactly zero)
//   5. the input is unchanged
static bool checkQRProperties(const char* testName, const linalg::Matrix& A, const linalg::QRFactorisation& qr,
	const linalg::Matrix& originalA) {
	const linalg::Matrix Qt = linalg::transpose(qr.Q);

	const bool reconstructs = (qr.Q * qr.R).isApprox(A);
	const bool orthonormal = (Qt * qr.Q).isApprox(identity(A.cols()));
	const bool rMatchesQtA = (Qt * A).isApprox(qr.R);
	const bool inputUnchanged = A.isApprox(originalA);

	bool upperTriangularPositive = true;
	for (std::size_t i = 0; i < qr.R.rows(); i++) {
		if (!(qr.R(i, i) > 0.0)) {
			upperTriangularPositive = false;
		}
		for (std::size_t j = 0; j < i; j++) {
			if (qr.R(i, j) != 0.0) {
				upperTriangularPositive = false;
			}
		}
	}

	if (!reconstructs || !orthonormal || !rMatchesQtA || !upperTriangularPositive || !inputUnchanged) {
		std::cerr << "FAILED: " << testName << ". QR~=A: " << reconstructs << ", QtQ~=I: " << orthonormal
			<< ", QtA~=R: " << rMatchesQtA << ", R upper triangular with positive diagonal: " << upperTriangularPositive
			<< ", input unchanged: " << inputUnchanged << '\n'
			<< "Q:\n" << qr.Q << "\nR:\n" << qr.R << '\n';
		return false;
	}
	return true;
}

// Compares Q and R with hand-computed factors, then checks the general QR properties.
static bool checkExpectedFactors(const char* testName, const linalg::Matrix& A,
	const linalg::Matrix& expectedQ, const linalg::Matrix& expectedR) {
	const linalg::Matrix originalA = A;

	try {
		const linalg::QRFactorisation qr = A.qrFactorisation();

		if (!qr.Q.isApprox(expectedQ) || !qr.R.isApprox(expectedR)) {
			std::cerr << "FAILED: " << testName << " produced unexpected factors.\n"
				<< "Expected Q:\n" << expectedQ << "\nActual Q:\n" << qr.Q
				<< "\nExpected R:\n" << expectedR << "\nActual R:\n" << qr.R << '\n';
			return false;
		}
		if (!checkQRProperties(testName, A, qr, originalA)) {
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


// ==========================================
// Hand-computed factors
// ==========================================

// Each example was built from chosen orthonormal columns and a chosen R, so the factors are known exactly.

static bool testSingleColumn() {
	// a = (3, 0, 4): r11 = ||a|| = 5 and q1 = a / 5.
	const linalg::Matrix A = makeMatrix(3, 1, { 3.0, 0.0, 4.0 });
	const linalg::Matrix expectedQ = makeMatrix(3, 1, { 0.6, 0.0, 0.8 });
	const linalg::Matrix expectedR = makeMatrix(1, 1, { 5.0 });

	return checkExpectedFactors("Single-column QR", A, expectedQ, expectedR);
}

static bool testTwoByTwo() {
	// Columns (3,4) and (1,2): r11 = 5, q1 = (0.6, 0.8), r12 = q1.a2 = 2.2,
	// v2 = a2 - 2.2 q1 = (-0.32, 0.24), r22 = 0.4, q2 = (-0.8, 0.6).
	const linalg::Matrix A = makeMatrix(2, 2, {
		3.0, 1.0,
		4.0, 2.0
	});
	const linalg::Matrix expectedQ = makeMatrix(2, 2, {
		0.6, -0.8,
		0.8,  0.6
	});
	const linalg::Matrix expectedR = makeMatrix(2, 2, {
		5.0, 2.2,
		0.0, 0.4
	});

	return checkExpectedFactors("2x2 QR", A, expectedQ, expectedR);
}

static bool testTallThreeByTwo() {
	// q1 = (1,2,2)/3 and q2 = (2,1,-2)/3 are orthonormal. With R = [[3,3],[0,3]]:
	// a1 = 3 q1 = (1,2,2) and a2 = 3 q1 + 3 q2 = (3,3,0).
	const linalg::Matrix A = makeMatrix(3, 2, {
		1.0, 3.0,
		2.0, 3.0,
		2.0, 0.0
	});
	const linalg::Matrix expectedQ = makeMatrix(3, 2, {
		1.0 / 3.0,  2.0 / 3.0,
		2.0 / 3.0,  1.0 / 3.0,
		2.0 / 3.0, -2.0 / 3.0
	});
	const linalg::Matrix expectedR = makeMatrix(2, 2, {
		3.0, 3.0,
		0.0, 3.0
	});

	return checkExpectedFactors("Tall 3x2 QR", A, expectedQ, expectedR);
}

static bool testThreeByThree() {
	// Extends the 3x2 example with q3 = (-2,2,-1)/3 (orthogonal to q1 and q2).
	// R = [[3,3,3],[0,3,-3],[0,0,3]] gives a3 = 3 q1 - 3 q2 + 3 q3 = (-3,3,3).
	// The third column needs components removed along both q1 and q2, so this exercises the full inner loop.
	const linalg::Matrix A = makeMatrix(3, 3, {
		1.0, 3.0, -3.0,
		2.0, 3.0,  3.0,
		2.0, 0.0,  3.0
	});
	const linalg::Matrix expectedQ = makeMatrix(3, 3, {
		1.0 / 3.0,  2.0 / 3.0, -2.0 / 3.0,
		2.0 / 3.0,  1.0 / 3.0,  2.0 / 3.0,
		2.0 / 3.0, -2.0 / 3.0, -1.0 / 3.0
	});
	const linalg::Matrix expectedR = makeMatrix(3, 3, {
		3.0, 3.0,  3.0,
		0.0, 3.0, -3.0,
		0.0, 0.0,  3.0
	});

	return checkExpectedFactors("3x3 QR", A, expectedQ, expectedR);
}


// ==========================================
// Properties on a larger matrix
// ==========================================

static bool testLargerTallMatrixProperties() {
	// No hand-computed answer: check the defining properties on a 7x4 matrix with a dominant top block,
	// so its columns are comfortably independent and the property checks are meaningful.
	const std::size_t rows = 7;
	const std::size_t cols = 4;
	linalg::Matrix A(rows, cols);
	for (std::size_t i = 0; i < rows; i++) {
		for (std::size_t j = 0; j < cols; j++) {
			A(i, j) = (i == j) ? 5.0 + static_cast<double>(i) : std::sin(static_cast<double>(3 * i + j + 1));
		}
	}
	const linalg::Matrix originalA = A;

	try {
		const linalg::QRFactorisation qr = A.qrFactorisation();
		if (!checkQRProperties("7x4 QR properties", A, qr, originalA)) {
			return false;
		}
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: 7x4 QR properties threw: " << error.what() << '\n';
		return false;
	}

	std::cout << "PASSED: 7x4 QR satisfies QR~=A, QtQ~=I, QtA~=R and R is upper triangular.\n";
	return true;
}


// ==========================================
// Dependent columns (exactly zero r_jj)
// ==========================================

// Returns true if A.qrFactorisation() throws std::invalid_argument.
static bool qrThrowsInvalidArgument(const linalg::Matrix& A) {
	try {
		(void)A.qrFactorisation();
	}
	catch (const std::invalid_argument&) {
		return true;
	}
	return false;
}

static bool testZeroColumnThrows() {
	// The second column is zero, so r22 = 0 immediately.
	const linalg::Matrix A = makeMatrix(3, 2, {
		1.0, 0.0,
		2.0, 0.0,
		2.0, 0.0
	});

	if (!qrThrowsInvalidArgument(A)) {
		std::cerr << "FAILED: QR factorisation accepted a matrix with a zero column.\n";
		return false;
	}

	std::cout << "PASSED: QR factorisation rejects a zero column.\n";
	return true;
}

static bool testDependentColumnsThrow() {
	// a2 = 2 a1, and every number involved is exact in binary (q1 = (1,0), r12 = 2),
	// so removing the q1 component leaves an exactly zero v2 and r22 = 0.
	// (Dependent columns whose arithmetic rounds usually leave a tiny nonzero r_jj instead; per the
	// agreed contract those are not rejected, so they are deliberately not tested.)
	const linalg::Matrix A = makeMatrix(2, 2, {
		1.0, 2.0,
		0.0, 0.0
	});

	if (!qrThrowsInvalidArgument(A)) {
		std::cerr << "FAILED: QR factorisation accepted exactly dependent columns.\n";
		return false;
	}

	std::cout << "PASSED: QR factorisation rejects exactly dependent columns.\n";
	return true;
}


// Verifies the agreed 0x0 contract (consistent with PLU): an empty input is valid and gives empty factors.
static bool testEmptyMatrix() {
	const linalg::Matrix A(0, 0);

	try {
		const linalg::QRFactorisation qr = A.qrFactorisation();
		const bool shapesOk = qr.Q.rows() == 0 && qr.Q.cols() == 0 && qr.R.rows() == 0 && qr.R.cols() == 0;
		if (!shapesOk) {
			std::cerr << "FAILED: 0x0 QR returned Q " << qr.Q.rows() << "x" << qr.Q.cols()
				<< " and R " << qr.R.rows() << "x" << qr.R.cols() << " instead of empty factors.\n";
			return false;
		}
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: 0x0 QR threw: " << error.what() << '\n';
		return false;
	}

	std::cout << "PASSED: 0x0 QR returns empty factors.\n";
	return true;
}

// Verifies the agreed contract that non-finite input is rejected rather than silently producing Inf/NaN factors.
// The overflow case has finite entries, but their squares exceed the double range, so the column norm is Inf.
static bool testNonFiniteInputThrows() {
	const double inf = std::numeric_limits<double>::infinity();
	const double nan = std::numeric_limits<double>::quiet_NaN();

	const bool infRejected = qrThrowsInvalidArgument(makeMatrix(2, 1, { 1.0, inf }));
	const bool nanRejected = qrThrowsInvalidArgument(makeMatrix(2, 1, { nan, 1.0 }));
	const bool overflowRejected = qrThrowsInvalidArgument(makeMatrix(2, 1, { 1e200, 1e200 }));

	if (!infRejected || !nanRejected || !overflowRejected) {
		std::cerr << "FAILED: QR factorisation accepted non-finite input. Inf rejected=" << infRejected
			<< " NaN rejected=" << nanRejected << " overflow rejected=" << overflowRejected << '\n';
		return false;
	}

	std::cout << "PASSED: QR factorisation rejects Inf, NaN and an overflowing column norm.\n";
	return true;
}


// ==========================================
// Least squares: QRFactorisation::solve
// ==========================================

// Solves with a fresh factorisation of A and compares x with the expected solution.
static bool checkSolve(const char* testName, const linalg::Matrix& A, const linalg::Matrix& b,
	const linalg::Matrix& expected) {
	try {
		const linalg::Matrix x = A.qrFactorisation().solve(b);
		if (!x.isApprox(expected)) {
			std::cerr << "FAILED: " << testName << " returned an incorrect solution.\n"
				<< "Expected:\n" << expected << "\nActual:\n" << x << '\n';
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

static bool testSolveSquareSystem() {
	// For square A, least squares is an ordinary solve. A x = b with x = (1, -1).
	const linalg::Matrix A = makeMatrix(2, 2, {
		3.0, 1.0,
		4.0, 2.0
	});
	const linalg::Matrix b = makeMatrix(2, 1, { 2.0, 2.0 });
	const linalg::Matrix expected = makeMatrix(2, 1, { 1.0, -1.0 });

	return checkSolve("QR solve of a square system", A, b, expected);
}

static bool testSolveConsistentTallSystem() {
	// b = A (2, -1) lies in A's column space, so the least-squares residual is zero and x is exact.
	const linalg::Matrix A = makeMatrix(3, 2, {
		1.0, 3.0,
		2.0, 3.0,
		2.0, 0.0
	});
	const linalg::Matrix b = makeMatrix(3, 1, { -1.0, 1.0, 4.0 });
	const linalg::Matrix expected = makeMatrix(2, 1, { 2.0, -1.0 });

	return checkSolve("QR solve of a consistent tall system", A, b, expected);
}

static bool testSolveLineFit() {
	// Fit y = c + m t through (0,1), (1,2), (2,2), (3,4). The points are not collinear, so there is no exact solution.
	// By hand from the normal equations: A^T A = [[4,6],[6,14]], A^T b = (9, 18), so c = m = 0.9.
	// The residual b - Ax = (0.1, 0.2, -0.7, 0.4) is nonzero but must be orthogonal to both columns of A.
	const linalg::Matrix A = makeMatrix(4, 2, {
		1.0, 0.0,
		1.0, 1.0,
		1.0, 2.0,
		1.0, 3.0
	});
	const linalg::Matrix b = makeMatrix(4, 1, { 1.0, 2.0, 2.0, 4.0 });
	const linalg::Matrix expected = makeMatrix(2, 1, { 0.9, 0.9 });

	if (!checkSolve("QR least-squares line fit", A, b, expected)) {
		return false;
	}

	// The defining property of a least-squares solution: A^T (b - Ax) = 0.
	const linalg::Matrix x = A.qrFactorisation().solve(b);
	const linalg::Matrix normalResidual = linalg::transpose(A) * (b - A * x);
	if (!normalResidual.isApprox(linalg::Matrix(2, 1))) {
		std::cerr << "FAILED: line-fit residual is not orthogonal to A's columns. A^T(b - Ax):\n" << normalResidual << '\n';
		return false;
	}

	std::cout << "PASSED: line-fit residual is orthogonal to A's columns.\n";
	return true;
}

static bool testSolveMatchesNormalEquations() {
	// Independent check on a larger, well-conditioned 8x3 problem: for such A, solving the normal equations
	// A^T A x = A^T b with PLU gives the same x to many digits. (For ill-conditioned A it would not, which is
	// exactly why solve() avoids them; this test deliberately uses a well-conditioned A.)
	const std::size_t rows = 8;
	const std::size_t cols = 3;
	linalg::Matrix A(rows, cols);
	linalg::Matrix b(rows, 1);
	for (std::size_t i = 0; i < rows; i++) {
		for (std::size_t j = 0; j < cols; j++) {
			A(i, j) = std::cos(static_cast<double>(2 * i + 3 * j + 1)) + ((i == j) ? 3.0 : 0.0);
		}
		b(i, 0) = std::sin(static_cast<double>(i + 1));
	}

	const linalg::Matrix At = linalg::transpose(A);
	const linalg::Matrix normalEquationsX = (At * A).pluFactorisation().solve(At * b);

	try {
		const linalg::Matrix x = A.qrFactorisation().solve(b);
		const bool matches = x.isApprox(normalEquationsX);
		const bool orthogonalResidual = (At * (b - A * x)).isApprox(linalg::Matrix(cols, 1));
		if (!matches || !orthogonalResidual) {
			std::cerr << "FAILED: 8x3 QR least squares. matches normal equations=" << matches
				<< " residual orthogonal=" << orthogonalResidual << '\n'
				<< "QR x:\n" << x << "\nNormal-equations x:\n" << normalEquationsX << '\n';
			return false;
		}
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: 8x3 QR least squares threw: " << error.what() << '\n';
		return false;
	}

	std::cout << "PASSED: 8x3 QR least squares matches the normal equations and has an orthogonal residual.\n";
	return true;
}

static bool testSolveReusesFactorisation() {
	// One factorisation, two right-hand sides; the second solve must not be affected by the first.
	const linalg::Matrix A = makeMatrix(3, 2, {
		1.0, 3.0,
		2.0, 3.0,
		2.0, 0.0
	});
	const linalg::QRFactorisation qr = A.qrFactorisation();

	const linalg::Matrix b1 = makeMatrix(3, 1, { -1.0, 1.0, 4.0 });  // A (2, -1)
	const linalg::Matrix b2 = makeMatrix(3, 1, { 3.0, 3.0, 0.0 });   // A (0, 1)
	const linalg::Matrix x1 = qr.solve(b1);
	const linalg::Matrix x2 = qr.solve(b2);

	if (!x1.isApprox(makeMatrix(2, 1, { 2.0, -1.0 })) || !x2.isApprox(makeMatrix(2, 1, { 0.0, 1.0 }))) {
		std::cerr << "FAILED: reused QR factorisation returned an incorrect solution.\n"
			<< "x1:\n" << x1 << "\nx2:\n" << x2 << '\n';
		return false;
	}

	std::cout << "PASSED: one QR factorisation solves several right-hand sides.\n";
	return true;
}

static bool testSolveEmptySystem() {
	// Consistent with the 0x0 decisions for PLU solve and QR: an empty system returns the empty 0x1 solution.
	try {
		const linalg::Matrix x = linalg::Matrix(0, 0).qrFactorisation().solve(linalg::Matrix(0, 1));
		if (x.rows() != 0 || x.cols() != 1) {
			std::cerr << "FAILED: 0x0 QR solve returned " << x.rows() << "x" << x.cols() << " instead of 0x1.\n";
			return false;
		}
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: 0x0 QR solve threw: " << error.what() << '\n';
		return false;
	}

	std::cout << "PASSED: 0x0 QR solve returns a 0x1 result.\n";
	return true;
}

static bool testSolveRejectsBadRightHandSide() {
	const linalg::QRFactorisation qr = makeMatrix(3, 2, {
		1.0, 3.0,
		2.0, 3.0,
		2.0, 0.0
	}).qrFactorisation();

	// b must have m = 3 rows (not n = 2) and exactly one column.
	bool wrongRowsRejected = false;
	try {
		(void)qr.solve(linalg::Matrix(2, 1));
	}
	catch (const std::invalid_argument&) {
		wrongRowsRejected = true;
	}

	bool twoColumnsRejected = false;
	try {
		(void)qr.solve(linalg::Matrix(3, 2));
	}
	catch (const std::invalid_argument&) {
		twoColumnsRejected = true;
	}

	if (!wrongRowsRejected || !twoColumnsRejected) {
		std::cerr << "FAILED: QR solve accepted a bad right-hand side. wrong rows rejected=" << wrongRowsRejected
			<< " two columns rejected=" << twoColumnsRejected << '\n';
		return false;
	}

	std::cout << "PASSED: QR solve rejects a right-hand side with the wrong shape.\n";
	return true;
}


int main() {
	bool allPassed = true;

	// Keep running every test even if an earlier test fails.
	allPassed = testSquareShapes() && allPassed;
	allPassed = testTallShapes() && allPassed;
	allPassed = testSingleColumnShapes() && allPassed;
	allPassed = testWideMatrixThrows() && allPassed;
	allPassed = testSingleColumn() && allPassed;
	allPassed = testTwoByTwo() && allPassed;
	allPassed = testTallThreeByTwo() && allPassed;
	allPassed = testThreeByThree() && allPassed;
	allPassed = testLargerTallMatrixProperties() && allPassed;
	allPassed = testZeroColumnThrows() && allPassed;
	allPassed = testDependentColumnsThrow() && allPassed;
	allPassed = testNonFiniteInputThrows() && allPassed;
	allPassed = testEmptyMatrix() && allPassed;
	allPassed = testSolveSquareSystem() && allPassed;
	allPassed = testSolveConsistentTallSystem() && allPassed;
	allPassed = testSolveLineFit() && allPassed;
	allPassed = testSolveMatchesNormalEquations() && allPassed;
	allPassed = testSolveReusesFactorisation() && allPassed;
	allPassed = testSolveEmptySystem() && allPassed;
	allPassed = testSolveRejectsBadRightHandSide() && allPassed;

	// Return the conventional process status: zero means success, nonzero means failure.
	return allPassed ? 0 : 1;
}
