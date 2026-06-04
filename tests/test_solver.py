import numpy as np
import pytest

from cbma import (
    DimensionError,
    InfeasibleError,
    ShapeError,
    assert_results,
    generate_random_input,
    has_cpp_backend,
    solve,
)

requires_cpp = pytest.mark.skipif(
    not has_cpp_backend(), reason="C++ backend not built"
)


def _check(mat, ar_max, ar_min, results, output_sum):
    """Full feasibility + correctness check for a solution."""
    assigned = []
    for col, rows in results.items():
        assert ar_min[col] <= len(rows) <= ar_max[col]
        assigned.extend(rows.tolist())
    assert sorted(assigned) == list(range(mat.shape[0]))
    assert_results(mat, ar_max, ar_min, results, output_sum)


def _random_feasible_score(mat, ar_max, ar_min, rng):
    """Build a random feasible assignment and return its score (baseline)."""
    n_rows, n_cols = mat.shape
    remaining = ar_max.astype(np.int64).copy()
    assign = np.empty(n_rows, dtype=np.int64)
    for r in rng.permutation(n_rows):
        avail = np.where(remaining > 0)[0]
        c = int(rng.choice(avail))
        assign[r] = c
        remaining[c] -= 1
    counts = np.bincount(assign, minlength=n_cols).astype(np.int64)
    while (counts < ar_min).any():
        c = int(np.argmax(counts < ar_min))
        cand = np.where((counts > ar_min)[assign])[0]
        r = int(rng.choice(cand))
        counts[assign[r]] -= 1
        assign[r] = c
        counts[c] += 1
    return sum(float(mat[np.where(assign == j)[0], j].sum()) for j in range(n_cols))


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(15))
def test_feasibility_and_assignment(seed):
    mat, ar_max, ar_min = generate_random_input(8, 6, seed=seed)
    results, _, output_sum = solve(mat, ar_max, ar_min)
    _check(mat, ar_max, ar_min, results, output_sum)


@pytest.mark.parametrize("order", ["C", "F"])
def test_array_contiguity(order):
    mat, ar_max, ar_min = generate_random_input(5, 4, seed=1, order=order)
    results, _, output_sum = solve(mat, ar_max, ar_min)
    _check(mat, ar_max, ar_min, results, output_sum)


def test_refinement_never_hurts():
    """A full run must score at least as well as the greedy init alone."""
    mat, ar_max, ar_min = generate_random_input(12, 8, seed=3)
    _, _, init_sum = solve(mat, ar_max, ar_min, max_iterations=0)
    _, _, ref_sum = solve(mat, ar_max, ar_min, max_iterations=100)
    assert ref_sum >= init_sum - 1e-6


def test_beats_random():
    mat, ar_max, ar_min = generate_random_input(10, 7, seed=4)
    _, _, output_sum = solve(mat, ar_max, ar_min)
    rng = np.random.default_rng(0)
    baseline = np.mean([_random_feasible_score(mat, ar_max, ar_min, rng) for _ in range(30)])
    assert output_sum > baseline


def test_determinism():
    mat, ar_max, ar_min = generate_random_input(20, 10, seed=5)
    r1, _, s1 = solve(mat, ar_max, ar_min)
    r2, _, s2 = solve(mat, ar_max, ar_min)
    assert s1 == s2
    assert {k: v.tolist() for k, v in r1.items()} == {k: v.tolist() for k, v in r2.items()}


# --------------------------------------------------------------------------- #
# C++ backend
# --------------------------------------------------------------------------- #
@requires_cpp
@pytest.mark.parametrize("seed", range(15))
def test_cpp_matches_python_score(seed):
    """The C++ core must produce the same total score as the reference."""
    mat, ar_max, ar_min = generate_random_input(12, 9, seed=seed)
    _, _, sc = solve(mat, ar_max, ar_min, backend="cpp")
    _, _, sp = solve(mat, ar_max, ar_min, backend="python")
    assert abs(sc - sp) <= 1e-4 * (abs(sp) + 1e-9)


@requires_cpp
def test_cpp_feasible_and_deterministic():
    mat, ar_max, ar_min = generate_random_input(20, 10, seed=7)
    r1, _, s1 = solve(mat, ar_max, ar_min, backend="cpp")
    r2, _, s2 = solve(mat, ar_max, ar_min, backend="cpp")
    _check(mat, ar_max, ar_min, r1, s1)
    assert s1 == s2
    assert {k: v.tolist() for k, v in r1.items()} == {k: v.tolist() for k, v in r2.items()}


def test_backend_validation():
    mat, ar_max, ar_min = generate_random_input(4, 4, seed=0)
    with pytest.raises(ValueError):
        solve(mat, ar_max, ar_min, backend="nonsense")


def test_exact_counts_when_min_equals_max():
    """min == max degenerates to the exact-count (SBMA) problem."""
    counts = np.array([2, 3, 1, 4], dtype=np.int64)
    n_rows = int(counts.sum())
    mat = np.random.RandomState(7).random((n_rows, counts.shape[0])).astype(np.float32)
    results, _, output_sum = solve(mat, counts, counts)
    for col, rows in results.items():
        assert len(rows) == counts[col]
    _check(mat, counts, counts, results, output_sum)


def test_configurable_min():
    """A higher floor forces every column to at least ar_min items."""
    mat, ar_max, _ = generate_random_input(6, 10, seed=8)
    ar_min = np.minimum(3, ar_max).astype(np.int64)
    # keep it feasible
    if mat.shape[0] < int(ar_min.sum()):
        pytest.skip("instance too small for this floor")
    results, _, output_sum = solve(mat, ar_max, ar_min)
    for col, rows in results.items():
        assert len(rows) >= ar_min[col]
    _check(mat, ar_max, ar_min, results, output_sum)


# --------------------------------------------------------------------------- #
# Invalid / infeasible input
# --------------------------------------------------------------------------- #
class TestInvalidInput:
    @staticmethod
    def test_matrix_dimensions():
        with pytest.raises(DimensionError):
            solve(np.random.random(9).astype(np.float32), np.array([9], dtype=np.int64))

    @staticmethod
    def test_matrix_dtype():
        mat = np.random.random((10, 3)).astype(np.float64)
        with pytest.raises(TypeError):
            solve(mat, np.array([4, 3, 3], dtype=np.int64))

    @staticmethod
    def test_length_mismatch():
        mat = np.random.random((4, 3)).astype(np.float32)
        with pytest.raises(ShapeError):
            solve(mat, np.array([2, 2], dtype=np.int64))

    @staticmethod
    def test_min_exceeds_max():
        mat = np.random.random((4, 2)).astype(np.float32)
        with pytest.raises(ValueError):
            solve(mat, np.array([3, 3], dtype=np.int64), np.array([4, 0], dtype=np.int64))

    @staticmethod
    def test_infeasible_too_many_rows():
        mat = np.random.random((10, 2)).astype(np.float32)
        with pytest.raises(InfeasibleError):
            solve(mat, np.array([3, 3], dtype=np.int64))  # max sum 6 < 10 rows

    @staticmethod
    def test_infeasible_too_few_rows():
        mat = np.random.random((3, 2)).astype(np.float32)
        with pytest.raises(InfeasibleError):
            solve(mat, np.array([5, 5], dtype=np.int64), np.array([2, 2], dtype=np.int64))

    @staticmethod
    def test_nan():
        mat = np.random.random((4, 2)).astype(np.float32)
        mat[0, 0] = np.nan
        with pytest.raises(ValueError):
            solve(mat, np.array([2, 2], dtype=np.int64))
