// For testing, use the x64 Developer Command Prompt with working directory LinearAlgebra

// For debug testing, run:
// cmake --build out/build/x64-debug --target test_triangular_solve
// ctest --test-dir out/build/x64-debug -R TriangularSolveTests -V

// For release testing run:
// cmake --build out/build/x64-release --target test_triangular_solve
// ctest --test-dir out/build/x64-release -R TriangularSolveTests -V


#include <linalg/Matrix.hpp>
#include <linalg/TriangularSolve.hpp>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>

// All three solvers share this signature, so a pointer to any of them has this type.
// Passing the solver as a function pointer lets the dimension-check tests run once per solver
// instead of being copied three times. (Comparable to passing a function value in Scala.)
using TriangularSolver = linalg::Matrix (*)(const linalg::Matrix&, const linalg::Matrix&);

// NaN propagates through every arithmetic operation (NaN * x = NaN, NaN + x = NaN).
// Placing it in entries a solver promises not to read is a strong test of that promise:
// if the solver ever touches one of them, the solution becomes NaN and the comparison fails.
static const double notRead = std::numeric_limits<double>::quiet_NaN();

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

// Compare a computed solution with the expected one, and confirm the solver did not modify its inputs.
static bool checkSolution(
	const char* testName,
	const linalg::Matrix& actual,
	const linalg::Matrix& expected,
	const linalg::Matrix& T,
	const linalg::Matrix& originalT,
	const linalg::Matrix& b,
	const linalg::Matrix& originalB
) {
	// Exact == is deliberately avoided: substitution involves division, so results are only
	// expected to agree with the hand-computed answer to within rounding.
	const bool solutionMatches = actual.isApprox(expected);

	// The inputs contain NaN, and NaN != NaN, so isApprox/== would report them as changed even
	// when untouched. Compare entry by entry, treating two NaNs in the same place as equal.
	auto sameEntries = [](const linalg::Matrix& X, const linalg::Matrix& Y) {
		if (X.rows() != Y.rows() || X.cols() != Y.cols()) {
			return false;
		}
		for (std::size_t i = 0; i < X.rows(); i++) {
			for (std::size_t j = 0; j < X.cols(); j++) {
				const bool bothNaN = (X(i, j) != X(i, j)) && (Y(i, j) != Y(i, j));
				if (!bothNaN && X(i, j) != Y(i, j)) {
					return false;
				}
			}
		}
		return true;
	};
	const bool inputsUnchanged = sameEntries(T, originalT) && sameEntries(b, originalB);

	if (!solutionMatches) {
		std::cerr << "FAILED: " << testName << " returned an incorrect solution.\n"
			<< "Expected:\n" << expected << "\nActual:\n" << actual << '\n';
	}
	if (!inputsUnchanged) {
		std::cerr << "FAILED: " << testName << " modified an input.\n";
	}
	if (!solutionMatches || !inputsUnchanged) {
		return false;
	}

	std::cout << "PASSED: " << testName << ".\n";
	return true;
}

// Returns true if calling solver(T, b) throws std::invalid_argument.
static bool throwsInvalidArgument(TriangularSolver solver, const linalg::Matrix& T, const linalg::Matrix& b) {
	try {
		(void)solver(T, b);
	}
	catch (const std::invalid_argument&) {
		return true;
	}
	return false;
}


// ==========================================
// Correct solutions
// ==========================================

// Each system below was built by choosing the solution first and multiplying it out by hand,
// so the expected answer is known exactly.

static bool testUnitLowerTriangularSolve() {
	// L = [[1,0,0],[2,1,0],[-1,3,1]], y = (1,-2,3)  =>  b = (1, 0, -4)
	// The diagonal and upper triangle hold NaN: the unit solver must read neither.
	const linalg::Matrix L = makeMatrix(3, 3, {
		notRead, notRead, notRead,
		2.0,     notRead, notRead,
		-1.0,    3.0,     notRead
	});
	const linalg::Matrix b = makeMatrix(3, 1, { 1.0, 0.0, -4.0 });
	const linalg::Matrix expected = makeMatrix(3, 1, { 1.0, -2.0, 3.0 });

	const linalg::Matrix originalL = L;
	const linalg::Matrix originalB = b;

	const linalg::Matrix y = linalg::solveUnitLowerTriangular(L, b);
	return checkSolution("solveUnitLowerTriangular ignores the diagonal and upper triangle",
		y, expected, L, originalL, b, originalB);
}

static bool testUnitLowerTriangularIgnoresZeroDiagonal() {
	// The unit solver assumes 1s on the diagonal, so a stored 0 there must not cause a throw.
	// L as read = [[1,0],[4,1]], y = (2,-1)  =>  b = (2, 7)
	const linalg::Matrix L = makeMatrix(2, 2, {
		0.0, 0.0,
		4.0, 0.0
	});
	const linalg::Matrix b = makeMatrix(2, 1, { 2.0, 7.0 });
	const linalg::Matrix expected = makeMatrix(2, 1, { 2.0, -1.0 });

	const linalg::Matrix originalL = L;
	const linalg::Matrix originalB = b;

	try {
		const linalg::Matrix y = linalg::solveUnitLowerTriangular(L, b);
		return checkSolution("solveUnitLowerTriangular does not reject a stored zero diagonal",
			y, expected, L, originalL, b, originalB);
	}
	catch (const std::exception& error) {
		std::cerr << "FAILED: solveUnitLowerTriangular threw on a stored zero diagonal: " << error.what() << '\n';
		return false;
	}
}

static bool testLowerTriangularSolve() {
	// L = [[2,0,0],[3,-1,0],[1,4,5]], y = (1,2,-1)  =>  b = (2, 1, 4)
	// The strict upper triangle holds NaN and must be ignored.
	const linalg::Matrix L = makeMatrix(3, 3, {
		2.0, notRead, notRead,
		3.0, -1.0,    notRead,
		1.0, 4.0,     5.0
	});
	const linalg::Matrix b = makeMatrix(3, 1, { 2.0, 1.0, 4.0 });
	const linalg::Matrix expected = makeMatrix(3, 1, { 1.0, 2.0, -1.0 });

	const linalg::Matrix originalL = L;
	const linalg::Matrix originalB = b;

	const linalg::Matrix y = linalg::solveLowerTriangular(L, b);
	return checkSolution("solveLowerTriangular ignores the upper triangle",
		y, expected, L, originalL, b, originalB);
}

static bool testUpperTriangularSolve() {
	// U = [[2,-1,3],[0,4,1],[0,0,-2]], x = (1,2,-1)  =>  y = (-3, 7, 2)
	// The strict lower triangle holds NaN and must be ignored.
	const linalg::Matrix U = makeMatrix(3, 3, {
		2.0,     -1.0,    3.0,
		notRead, 4.0,     1.0,
		notRead, notRead, -2.0
	});
	const linalg::Matrix y = makeMatrix(3, 1, { -3.0, 7.0, 2.0 });
	const linalg::Matrix expected = makeMatrix(3, 1, { 1.0, 2.0, -1.0 });

	const linalg::Matrix originalU = U;
	const linalg::Matrix originalY = y;

	const linalg::Matrix x = linalg::solveUpperTriangular(U, y);
	return checkSolution("solveUpperTriangular ignores the lower triangle",
		x, expected, U, originalU, y, originalY);
}

static bool testOneByOneSystems() {
	// For n = 1 there is nothing to substitute, so each solver reduces to a single division (or none).
	const linalg::Matrix T = makeMatrix(1, 1, { -4.0 });
	const linalg::Matrix b = makeMatrix(1, 1, { 10.0 });

	const linalg::Matrix unitExpected = makeMatrix(1, 1, { 10.0 });  // diagonal treated as 1
	const linalg::Matrix divExpected = makeMatrix(1, 1, { -2.5 });   // 10 / -4

	const bool unitOk = linalg::solveUnitLowerTriangular(T, b).isApprox(unitExpected);
	const bool lowerOk = linalg::solveLowerTriangular(T, b).isApprox(divExpected);
	const bool upperOk = linalg::solveUpperTriangular(T, b).isApprox(divExpected);

	if (!unitOk || !lowerOk || !upperOk) {
		std::cerr << "FAILED: 1x1 triangular solves. unit=" << unitOk
			<< " lower=" << lowerOk << " upper=" << upperOk << '\n';
		return false;
	}

	std::cout << "PASSED: 1x1 triangular solves.\n";
	return true;
}

static bool testLargerSystemsResidual() {
	// A larger check that does not rely on a hand-computed answer: build well-conditioned
	// triangular matrices, solve, and verify the residual T*x - b is tiny.
	// This complements the exact-answer tests above by exercising longer substitution loops.
	const std::size_t n = 8;
	linalg::Matrix L(n, n);
	linalg::Matrix U(n, n);
	linalg::Matrix b(n, 1);

	for (std::size_t i = 0; i < n; i++) {
		for (std::size_t j = 0; j <= i; j++) {
			// Strong diagonal keeps the systems well-conditioned, so the residual test is meaningful.
			L(i, j) = (i == j) ? static_cast<double>(n + i) : 1.0 / static_cast<double>(i + j + 1);
			U(j, i) = (i == j) ? -static_cast<double>(n + i) : 0.5 * static_cast<double>(i) - static_cast<double>(j);
		}
		b(i, 0) = static_cast<double>(i) - 3.5;
	}

	// For the unit solver, the matrix it effectively solves with has 1s on the diagonal.
	linalg::Matrix unitL = L;
	for (std::size_t i = 0; i < n; i++) {
		unitL(i, i) = 1.0;
	}

	const bool lowerOk = (L * linalg::solveLowerTriangular(L, b)).isApprox(b);
	const bool upperOk = (U * linalg::solveUpperTriangular(U, b)).isApprox(b);
	const bool unitOk = (unitL * linalg::solveUnitLowerTriangular(L, b)).isApprox(b);

	if (!lowerOk || !upperOk || !unitOk) {
		std::cerr << "FAILED: 8x8 triangular residual checks. unit=" << unitOk
			<< " lower=" << lowerOk << " upper=" << upperOk << '\n';
		return false;
	}

	std::cout << "PASSED: 8x8 triangular residual checks.\n";
	return true;
}


// ==========================================
// Zero diagonal (singular triangular matrix)
// ==========================================

static bool testLowerTriangularZeroDiagonalThrows() {
	// A triangular matrix is singular exactly when a diagonal entry is zero. Put the zero
	// in the middle so the solver has to have done some work before it reaches it.
	const linalg::Matrix L = makeMatrix(3, 3, {
		1.0, 0.0, 0.0,
		2.0, 0.0, 0.0,
		3.0, 4.0, 5.0
	});
	const linalg::Matrix b = makeMatrix(3, 1, { 1.0, 2.0, 3.0 });

	if (!throwsInvalidArgument(linalg::solveLowerTriangular, L, b)) {
		std::cerr << "FAILED: solveLowerTriangular did not reject a zero diagonal entry.\n";
		return false;
	}

	std::cout << "PASSED: solveLowerTriangular rejects a zero diagonal entry.\n";
	return true;
}

static bool testUpperTriangularZeroDiagonalThrows() {
	const linalg::Matrix U = makeMatrix(3, 3, {
		1.0, 2.0, 3.0,
		0.0, 0.0, 4.0,
		0.0, 0.0, 5.0
	});
	const linalg::Matrix y = makeMatrix(3, 1, { 1.0, 2.0, 3.0 });

	if (!throwsInvalidArgument(linalg::solveUpperTriangular, U, y)) {
		std::cerr << "FAILED: solveUpperTriangular did not reject a zero diagonal entry.\n";
		return false;
	}

	std::cout << "PASSED: solveUpperTriangular rejects a zero diagonal entry.\n";
	return true;
}


// ==========================================
// Dimension validation (shared by all three solvers)
// ==========================================

// Each solver is checked against the same three bad inputs.
static bool checkDimensionValidation(const char* solverName, TriangularSolver solver) {
	const linalg::Matrix square = makeMatrix(2, 2, { 1.0, 0.0, 0.0, 1.0 });
	const linalg::Matrix nonSquare = makeMatrix(2, 3, { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 });
	const linalg::Matrix goodB = makeMatrix(2, 1, { 1.0, 2.0 });
	const linalg::Matrix wrongRowsB = makeMatrix(3, 1, { 1.0, 2.0, 3.0 });
	const linalg::Matrix twoColumnB = makeMatrix(2, 2, { 1.0, 2.0, 3.0, 4.0 });

	bool passed = true;

	if (!throwsInvalidArgument(solver, nonSquare, goodB)) {
		std::cerr << "FAILED: " << solverName << " accepted a non-square matrix.\n";
		passed = false;
	}
	if (!throwsInvalidArgument(solver, square, wrongRowsB)) {
		std::cerr << "FAILED: " << solverName << " accepted a right-hand side with the wrong number of rows.\n";
		passed = false;
	}
	if (!throwsInvalidArgument(solver, square, twoColumnB)) {
		std::cerr << "FAILED: " << solverName << " accepted a multi-column right-hand side.\n";
		passed = false;
	}

	if (passed) {
		std::cout << "PASSED: " << solverName << " rejects incompatible dimensions.\n";
	}
	return passed;
}

static bool testDimensionValidation() {
	bool allPassed = true;
	allPassed = checkDimensionValidation("solveUnitLowerTriangular", linalg::solveUnitLowerTriangular) && allPassed;
	allPassed = checkDimensionValidation("solveLowerTriangular", linalg::solveLowerTriangular) && allPassed;
	allPassed = checkDimensionValidation("solveUpperTriangular", linalg::solveUpperTriangular) && allPassed;
	return allPassed;
}


int main() {
	bool allPassed = true;

	// Keep running every test even if an earlier test fails.
	allPassed = testUnitLowerTriangularSolve() && allPassed;
	allPassed = testUnitLowerTriangularIgnoresZeroDiagonal() && allPassed;
	allPassed = testLowerTriangularSolve() && allPassed;
	allPassed = testUpperTriangularSolve() && allPassed;
	allPassed = testOneByOneSystems() && allPassed;
	allPassed = testLargerSystemsResidual() && allPassed;
	allPassed = testLowerTriangularZeroDiagonalThrows() && allPassed;
	allPassed = testUpperTriangularZeroDiagonalThrows() && allPassed;
	allPassed = testDimensionValidation() && allPassed;

	// Return the conventional process status: zero means success, nonzero means failure.
	return allPassed ? 0 : 1;
}
