# AGENTS.md

Guidance for AI coding assistants working in this repository.

## 1. Read this first: this is a learning project

This is a C++20 dense linear algebra library that the owner is writing **by hand, from scratch**. They are doing it to learn C++, to reinforce the linear algebra from their university course, and to practise professional engineering habits (CMake, linking, Git, testing, benchmarking). Producing working code quickly is **not** the main goal.

### How to work with the owner

- **Do not write complete implementations for the owner to copy and paste**, unless they explicitly ask for one. Do not edit library source files on your own initiative.
- Follow this loop: **explain the concept → set one small programming task → the owner implements it → review their code → move on.**
- **Test code is the exception: assistants write it.** The owner prefers to spend their time on the library itself, so when a testing task comes up, write the tests (following §6) and then explain what they check and why, so the owner still understands the contracts being tested. Library code (`src/`, `include/`) stays hand-written by the owner.
- **Comments are also the assistant's job.** Write contract comments for public functions (concise: what it computes, shapes, when it throws, what it does not promise) and add any other useful comments in library files **without asking first**. You may also fix error-message wording. Code logic stays the owner's.
- **Go slowly. Introduce one change or concept at a time.** The owner has explicitly asked assistants to slow down. Do not move to the next feature while they still have open questions.
- Give hints, not solutions. When you review code, explain *why* something is wrong.
- Explain new C++ syntax and idioms before you use them. Bring in advanced features gradually and only when needed. Avoid unnecessary abstractions such as templates, CRTP, expression templates or concepts unless there is a clear reason.
- Where it helps, compare with Scala, which the owner has some experience of.
- Raise design decisions and trade-offs, and explain how professional libraries (Eigen, LAPACK and others) handle similar problems. Encourage the owner to question design choices rather than accept them.
- Keep **mathematical correctness** separate from **numerical reliability** (floating-point error, conditioning, tolerances).
- Avoid optimisation unless there is measured evidence that it matters.
- Don't ask the owner to paste code you can already read in the repo.
- The owner makes the important architectural decisions. GitHub Copilot may handle repetitive boilerplate.

### Mathematical reference: the `context/` folder

The owner keeps private reference material in `context/` at the repo root:

| File | What it is |
|---|---|
| `context/CONVENTIONS.md` | **Read this first.** A condensed summary of both PDFs: notation, terminology, the algorithms as taught (PLU, Gram–Schmidt/QR, least squares, determinants, norms/SVD), floating-point and tolerance conventions, and a table of where the library currently deviates from the course. Use it instead of opening the PDFs. |
| `context/Linear Algebra Lecture Slides.pdf` | The source: Hefferon-based slides plus numerical linear algebra lectures that follow Trefethen & Bau. It is the primary reference for algorithms, notation and terminology. Open it only for details `CONVENTIONS.md` lacks. In particular, the **eigenvalue/similarity chapter could not be extracted** and must be read from the PDF. |
| `context/Continuous Maths Notes.pdf` | The source for floating-point and accuracy conventions (machine epsilon, error definitions, stopping criteria) and for calculus/optimisation material that future extensions might use. |
| `context/LinAlg Library Handover 01-11-26.txt` | The owner's handover notes from earlier assistant sessions. It is the best record of past design discussions and decisions. |

- Before you introduce or review an algorithm, check how `context/CONVENTIONS.md` (and, if needed, the slides and notes) presents it. Follow their conventions, such as pivoting strategy, factorisation form and naming. If a common textbook or library convention differs from the course material, say so rather than switching silently.
- The owner has also studied floating-point arithmetic, machine epsilon, absolute and relative error, and numerical stability.
- The handover notes may be out of date. Check their claims against the current code (see §2).

**`context/` is private.** It is listed in `.gitignore` because the owner does not want their university course material on their public GitHub. Treat its contents accordingly:
- Never `git add`, force-add, commit or push anything from `context/`, and never remove it from `.gitignore`.
- Don't copy course material into tracked files (code comments, `README.md`, this file), commit messages, PR descriptions, issues or any external service. Reference it by name, or put the idea in your own words briefly.

## 2. Current position and next steps

As of 13 Dec 2026:

- `PLUFactorisation::solve()` is implemented in `src/PLUFactorisation.cpp`. It calls the public triangular solvers `solveUnitLowerTriangular` and `solveUpperTriangular`.
- **Triangular solvers are public API** (`include/linalg/TriangularSolve.hpp`, `src/TriangularSolve.cpp`), as the owner decided on 12 Dec 2026. There are three free functions in `linalg`: `solveUnitLowerTriangular(L, b)`, `solveLowerTriangular(L, b)` and `solveUpperTriangular(U, y)`. Each takes a single-column right-hand side and reads only its own triangle; the unit version never reads the diagonal. They throw `std::invalid_argument` for non-square matrices or bad dimensions, and the non-unit versions also throw "Zero or infinite solutions." on an exact zero diagonal entry. Shared validation lives in an anonymous-namespace helper, `validateTriangularSystem`. The parameter is named `y` in `solveUpperTriangular` on purpose, to mirror the PLU pipeline (Ly = Pb, Ux = y).
- **Triangular solvers are tested** in `tests/test_triangular_solve.cpp` (CTest `TriangularSolveTests`): exact hand-built solutions for all three solvers, NaN placed in the entries each solver promises not to read (so any stray read turns the result into NaN), the unit solver accepting a stored zero diagonal, 1×1 systems, an 8×8 residual check, zero-diagonal throws, and dimension validation for every solver. 0×0 systems are not tested there; a 0×0 matrix with a 0×1 RHS passes validation and returns 0×1, which matches the 0×0 decision below.
- `Matrix::pluFactorisation()` **succeeds** on singular, rank-deficient and rectangular input and leaves a zero on `U`'s diagonal. It does not throw. `testPLUFactorisationRankDeficientSquareMatrix` covers this.
- These solve tests exist: with pivoting, without pivoting, singular 2×2 `[[1,2],[2,4]]` throws, RHS with wrong row count throws, multi-column RHS throws, 1×1, reusing one factorisation for several RHS, 0×0 returns 0×1, and wide/tall rectangular `A` throws.

The handover notes (`context/LinAlg Library Handover 01-11-26.txt`) list the singular 2×2 experiment as "not yet performed". The code now contains a test for it. Check with the owner whether they have looked at and discussed the result before treating that topic as closed.

**Agreed contract:** `PLUFactorisation::solve(b)` handles only **square, nonsingular** systems with a single column vector `b`. It must throw `std::invalid_argument` for incompatible dimensions and singular `U`. It must never silently truncate input or return an arbitrary solution. Rectangular, singular and least-squares systems belong to future solvers.

**Decided 13 Dec 2026 (owner), after comparing LAPACK, NumPy/SciPy, Eigen and MATLAB:**
- **0×0 is valid.** The empty matrix is the invertible identity on ℝ⁰, so `solve()` returns the empty solution, a 0×1 matrix, rather than throwing (as LAPACK, NumPy and MATLAB do). This already works; `testSolveEmptySystem` covers it.
- **Rectangular `A` is rejected by `solve()` itself**, up front and with a contract-level message, as NumPy and SciPy do. It must not rely on the error from `solveUpperTriangular`. Factorising rectangular `A` stays allowed (as LAPACK's `dgetrf` and SciPy's `lu_factor` allow). `testSolveRejectsRectangularMatrix` checks wide and tall `A` throw `std::invalid_argument`. `solve()` now checks `U.rows() != U.cols()` before checking `b`, so a rectangular `A` is reported first, with the message "A is not square. Rectangular systems require a different solver."
- **Near-singular systems: `solve()` keeps exact-zero detection only** (like LAPACK `dgesv`, NumPy and Julia). It throws only when a pivot is exactly zero and never applies a tolerance. A tiny nonzero pivot is accepted, and an ill-conditioned system may return an inaccurate answer without complaint. Accuracy is a conditioning question (error ≈ cond(A) × ε) for the caller, kept separate from the correctness question of whether the factorisation broke down. Reasons: no major library puts a tolerance in the square solve; pivot size misses some ill-conditioned matrices (e.g. unit upper triangular with −1s above the diagonal, cond ≈ 2ⁿ) and wrongly rejects accurate ones that are merely badly scaled. `testSolveAcceptsSmallNonzeroPivot` pins this down with diag(1, 1e-20). Exactly singular matrices such as `[[1,2],[3,6]]` can leave a pivot of about 1e-16 instead of 0, depending on rounding (with `fma` this is predicted, not yet run), so they are deliberately not tested. A condition-number estimate (like LAPACK `dgecon` / Eigen `rcond()`) is deferred until matrix norms exist. Tolerances remain appropriate for yes/no decisions such as rank, RREF and pivot columns (the existing `relTol`).

**Stage 6 is done.** The contract above is documented in the comment on `solve()` in `include/linalg/PLUFactorisation.hpp`. **QR factorisation (modified Gram–Schmidt) is next.**

**QR factorisation (stage 7): decided 13 Dec 2026 (owner).** **MGS is implemented** in `Matrix::qrFactorisation()` (`src/QRFactorisation.cpp`), with a contract comment in `Matrix.hpp`. `tests/test_QR_factorisation.cpp` covers shapes, hand-built exact factors (1 column, 2×2, tall 3×2, 3×3), properties on a 7×4 matrix (QR ≈ A, QᵀQ ≈ I, QᵀA ≈ R, R exactly upper triangular with positive diagonal, input unchanged), and rejection of wide A, a zero column, exactly dependent columns and non-finite input. The examples are the assistant's own, not the course's, because the repo is public. **0×0 is valid (owner, 13 Dec 2026):** an input with no columns returns empty factors (0×0 gives a 0×0 Q and R), consistent with PLU; `testEmptyMatrix` covers it. **Stage 7 is done (owner moved on, 14 Dec 2026).** Orthogonality experiment, partly run: on Läuchli's 4×3 matrix ([1 1 1; δ 0 0; 0 δ 0; 0 0 δ]) at δ = 1e-12, MGS gave max|QᵀQ − I| ≈ 7.07e-13 (≈ δ/√2) and reconstruction error 0. Explanation: for δ < √ε, δ² is lost against 1, so q₂'s first entry (true value δ/√2) is computed as 0; the loss is ≈ δ there, versus ≈ ε/δ for δ > √ε, so it is predicted (not yet measured) to peak near δ ≈ 1e-8. The κ(A)·ε figure is only an upper bound. A CGS comparison was attempted and abandoned; it is not in the library. Watch-out if it is revisited: CGS needs r_ij = q_iᵀa_j (Q's column i with A's column j), and a wrong r_ij still reconstructs A exactly, so only the orthogonality error reveals such a bug.
- **Algorithm:** modified Gram–Schmidt (MGS), as the course recommends; classical GS loses orthogonality. Householder is stage 10.
- **Reduced (thin) QR:** for m×n `A` with m ≥ n, `Q` is m×n with orthonormal columns and `R` is n×n upper triangular (A = QR). This is what least squares needs, and it is NumPy's default.
- **Input contract:** throw `std::invalid_argument` for wide `A` (m < n), on an exactly zero rⱼⱼ ("requires linearly independent columns"), consistent with the PLU exact-zero decision, and on a non-finite column norm (Inf/NaN entries, or overflow above about 1e154). The owner decided non-finite input must be rejected; `qrFactorisation()` checks it explicitly alongside the zero check, with one contract-level message. As with PLU, nearly dependent columns usually give a tiny nonzero rⱼⱼ rather than an exact 0, so they are not rejected.
- **File layout:** each factorisation's member function is declared in `Matrix.hpp` (a class's members can only be declared inside the class body) but **defined in its own `.cpp`**: `Matrix::pluFactorisation()` now lives in `src/PLUFactorisation.cpp` and `Matrix::qrFactorisation()` in `src/QRFactorisation.cpp`, keeping each algorithm together and `Matrix.cpp` smaller.
- **Column operations** (dot product, norm, divide a column, column j −= s × column i) are **private helpers in an anonymous namespace in `src/QRFactorisation.cpp`**, working on columns by index in place, with no copies (owner's choice over public vector functions that would copy columns out). They are tested only indirectly through `qrFactorisation()`. Public `dot`/`norm` (with overflow-safe scaling, as LAPACK `dnrm2` does) belong to a later norms stage. MGS works in place: Q starts as a copy of A, and each column becomes qᵢ once processed.
- **API:** a member function `Matrix::qrFactorisation() const` returning a plain struct `QRFactorisation { Matrix Q; Matrix R; }`, mirroring `pluFactorisation()`. The owner chose this for a consistent interface, over a free function (QR needs no private access).

**Least squares (stage 8): decided 14 Dec 2026 (owner).** **Implemented** as `QRFactorisation::solve(b)` in `src/QRFactorisation.cpp`, with a contract comment in `QRFactorisation.hpp`. Tests in `tests/test_QR_factorisation.cpp` cover a square system, a consistent tall system, a line fit (x = (0.9, 0.9) by hand) with the residual orthogonal to A's columns, agreement with the PLU-solved normal equations on a well-conditioned 8×3 problem, reusing one factorisation, 0×0 returning 0×1, and a wrongly shaped `b` throwing.
- **Method (course's algorithm):** with A = QR, solve **Rx = Qᵀb** by back substitution (`solveUpperTriangular`). Never form the normal equations AᵀAx = Aᵀb, because κ(AᵀA) = κ(A)². For square A this is an exact solve. A possible later refinement is Björck's trick of running MGS on [A | b], so the last column of R is Qᵀb; it is more accurate when MGS has lost orthogonality.
- **API:** a `const` method **`QRFactorisation::solve(b)`**, mirroring `PLUFactorisation::solve` and Eigen's `householderQr().solve(b)`, so one factorisation can be reused for several right-hand sides.
- **Returns just x** (n×1), with no residual norm; there are no norms in the library yet.
- **Contract:** A's validity (m ≥ n, full column rank, finite) is already enforced by `qrFactorisation()`. `solve()` checks only that `b` is a single column with m rows (Q's row count), and throws `std::invalid_argument` otherwise, like PLU. It does not re-validate the factors; `solveUpperTriangular` still checks R's shape and diagonal.

### Roadmap (later order may change)

| # | Stage | Status |
|---|---|---|
| 1–5 | Matrix ops, Gaussian elimination/RREF, permutation matrices, PLU, benchmarking | Done |
| 6 | PLU-based linear solver | Done |
| 7 | QR factorisation (Gram–Schmidt first) | Done (MGS) |
| 8 | Least squares via QR | Done |
| 9 | General linear-system solver via RREF (unique / infinite / inconsistent; particular solution + null-space basis) | Planned; API undecided (possibly `enum class SolutionType`, possibly `std::variant`) |
| 10 | Householder QR | Possible |
| 11 | Eigenvalues / diagonalisation | Future |
| 12 | SVD | Future |

Long-term ideas: package the library so other projects can consume it, and possibly add Python bindings via pybind11.

## 3. Environment and build

- Windows 11, Visual Studio 2022, MSVC (`cl.exe`), CMake ≥ 3.20, Ninja, Git and GitHub. The environment is already set up, so don't revisit it.
- Run commands from the **x64 Developer Command Prompt** (inside Visual Studio) with the repo root as the working directory, so that `cl.exe` and Ninja are on `PATH`.
- Configuring downloads **Eigen 3.4.0** and **Google Benchmark v1.9.4** via `FetchContent`, so the first configure needs network access.
- Presets (`CMakePresets.json`): `x64-debug`, `x64-release`, `x86-debug`, `x86-release`. Build directory: `out/build/<preset>` (generated, not committed).

```bat
cmake --preset x64-debug
cmake --build out/build/x64-debug
ctest --test-dir out/build/x64-debug --output-on-failure

:: A single test target / CTest test
cmake --build out/build/x64-debug --target test_PLU_factorisation
ctest --test-dir out/build/x64-debug -R PLUFactorisationTests -V
```

| CMake target | Source | CTest name |
|---|---|---|
| `linalg` (static lib) | `src/*.cpp`, `include/linalg/*.hpp` | — |
| `example` | `examples/main.cpp` | — |
| `test_matrix` | `tests/test_matrix.cpp` | `MatrixTests` |
| `test_permutation_matrix` | `tests/test_permutation_matrix.cpp` | `PermutationMatrixTests` |
| `test_PLU_factorisation` | `tests/test_PLU_factorisation.cpp` | `PLUFactorisationTests` |
| `test_triangular_solve` | `tests/test_triangular_solve.cpp` | `TriangularSolveTests` |
| `test_QR_factorisation` | `tests/test_QR_factorisation.cpp` | `QRFactorisationTests` |
| `benchmark_multiplication` | `benchmarks/benchmark_multiplication.cpp` | — (links Eigen + Google Benchmark) |

**Benchmarks:** only use `x64-release`, because Debug timings are meaningless. Interprocedural optimisation (LTO) is enabled for Release on `linalg` and `benchmark_multiplication`, because cross-translation-unit inlining of `Matrix::operator()` made a large difference.

When you add a new source file, add it to `add_library(linalg ...)`. When you add a new test file, add an `add_executable`, a `target_link_libraries(... PRIVATE linalg)` and an `add_test`, following the existing pattern.

## 4. Layout

```text
include/linalg/   Public headers (.hpp), included as <linalg/Xxx.hpp>
  Matrix.hpp, PermutationMatrix.hpp, PLUFactorisation.hpp, QRFactorisation.hpp, TriangularSolve.hpp
src/              Implementations: Matrix.cpp, PermutationMatrix.cpp, PLUFactorisation.cpp, QRFactorisation.cpp, TriangularSolve.cpp
examples/main.cpp Small demo (currently prints a PermutationMatrix)
tests/            One standalone executable per component (no test framework)
benchmarks/       Google Benchmark: six multiplication loop orders, linalg vs Eigen
README.md         User-facing docs (partly out of date, see §7)
context/          PRIVATE, gitignored: lecture slides, course notes, handover notes (see §1)
```

## 5. Design decisions (already made; don't change them without discussion)

- Namespace `linalg`. Headers use `.hpp` and `#pragma once`. C++20 is required.
- `Matrix` is dynamically sized, holds `double` only, and stores entries in a contiguous **row-major** `std::vector<double>`. Element `(i, j)` lives at `data_[i * cols_ + j]`. Indexing is **zero-based**. Dimensions and indices use `std::size_t`.
- `operator()(i, j)` is always bounds-checked and throws `std::out_of_range`. Unchecked internal access has been discussed and deferred.
- Errors are reported with standard exceptions: `std::invalid_argument` for bad arguments or dimensions, and `std::out_of_range` for bad indices.
- Mutating operations return `Matrix&` so calls can be chained (`toEchelonForm`, `swapRows`, `+=` and so on). Each has a non-mutating `const` counterpart that copies and returns by value (`echelonForm`, `reducedEchelonForm`).
- Gaussian elimination uses **partial pivoting** (the largest absolute value in the column). `relTol` defaults to `0.0`, meaning only exact zeros count as zero. A positive `relTol` sets the pivot threshold to `relTol * maxAbsoluteRealVal()`. Row combination uses `std::fma`, and the eliminated entry is explicitly set to `0.0`.
- The private `gaussianElimination(relTol, Matrix* L, PermutationMatrix* P)` is shared by echelon form, RREF, rank and PLU. `L` and `P` are optional out-parameters for recording the factorisation.
- `PermutationMatrix` stores a permutation vector (`originalRow(i)` gives the source row for destination row `i`), not a dense matrix. `P * A` reorders rows directly.
- PLU convention: **`P * A = L * U`**. `L` is unit lower triangular and `U` is upper triangular (echelon form). The factorisation supports rectangular and rank-deficient matrices.
- `PLUFactorisation` is a plain struct `{ P, L, U }` with a `const` `solve()` method, so one factorisation can be reused. Triangular solves are **public free functions** in `TriangularSolve.hpp` (see §2). Contracts state which triangle is read, and the unit-diagonal assumption is explicit in the name (`solveUnitLowerTriangular`) rather than a `bool` flag. Entries outside the relevant triangle are ignored, as in LAPACK and Eigen. All use `std::fma`. File-private helpers go in an anonymous namespace inside `namespace linalg` in the `.cpp`, not in headers. Backward loops count down with `for (std::size_t i = n; i > 0; i--)` and index with `i - 1`, which avoids unsigned underflow.
- Matrix multiplication uses the **i-k-j** loop order, chosen after benchmarking all six orders. In the owner's measurements (median times), i-k-j beat k-i-j for n ≥ 100, and both clearly beat i-j-k. SIMD, cache blocking and unchecked access are postponed. Matching Eigen's speed is not a goal.
- Eigen is used only as a reference for correctness and performance comparisons. The library itself must not depend on it.

## 6. Code and test conventions

- Comments explain *why* as well as *what*. They are often teaching notes, so keep that style.
- Tests are plain executables. Each check is a `static bool testXxx()` that prints `PASSED: ...` to `std::cout` or `FAILED: ...` (with expected and actual values) to `std::cerr`. `main()` runs every test with `allPassed = testXxx() && allPassed;`, so later tests still run after a failure, and returns `0` or `1`.
- Compare floating-point results with `isApprox(other, absTol = 1e-12, relTol = 1e-9)` rather than `==`, unless you deliberately need exact equality.
- Test exception behaviour with a `try`/`catch` of the specific exception type and a boolean flag.
- PLU tests check `P`, `L` and `U` against hand-computed factors and verify reconstruction (`P*A ≈ L*U`) and that the input is unchanged.
- Each test file starts with a comment giving the build and ctest commands for that target.
- Commit messages are descriptive, past-tense sentences ("Added …", "Updated …").

## 7. Known quirks and open issues (found by reading the code)

Raise these with the owner as discussion points or learning opportunities. Do not silently fix them.

- `PermutationMatrix::originalRow` throws `std::invalid_argument` for an out-of-range index, while the rest of the code uses `std::out_of_range`.
- `eliminateEntry` and the zero-pivot checks use exact `== 0` comparisons. For `solve()` this is now the decided contract (see §2). Whether rank, RREF and `pluFactorisation()` should use a nonzero default `relTol` is still open.
- `CMakeLists.txt` calls `target_link_libraries` for `benchmark_multiplication` twice. This is redundant but harmless.
- `README.md` is stale. It describes `src/PLUFactorisation.cpp` as empty and does not document `PLUFactorisation::solve()` or the triangular solvers.
- The project has leftover commented-out code, for example the redundant `findFirstPivot` and benchmark variants. (The commented-out checks in `pluFactorisation()` were removed when it moved to `PLUFactorisation.cpp`.)

## 8. Housekeeping

- **Git workflow:** when the owner asks for a commit, commit **directly to `master`** (the main branch). Do not create a separate feature branch unless the owner asks for one. This overrides any default "branch first" behaviour. Still only commit or push when asked.

- Don't commit `out/`, `.vs/`, binaries or CMake caches; `.gitignore` already covers most of these.
- Never commit `context/`. It is gitignored on purpose because it holds private course material (see §1). Before you commit, check `git status` to make sure nothing from it has been staged.
- License: MIT (`LICENSE.txt`).
