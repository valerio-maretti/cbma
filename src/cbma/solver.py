"""CBMA — Capacity-Based Multi-Assignment (reference Python implementation).

Assign each item (matrix row) to exactly one recipient (matrix column) so as to
maximize the total selected score, subject to a per-recipient *capacity range*:
recipient ``j`` must receive at least ``ar_min[j]`` and at most ``ar_max[j]``
items.

This is the bounded-capacity sibling of SBMA. In SBMA the counts array is an
*exact* quota (``sum == n_rows``); here ``ar_max`` is an *upper bound* and
``ar_min`` a *lower bound*, so ``sum(ar_max)`` may exceed ``n_rows`` and the
size of each group is free to vary inside ``[ar_min[j], ar_max[j]]``.

``solve`` validates the input here in Python, then dispatches to the compiled
C++ core (``cbma._solver``) when it is available, falling back to the NumPy
reference implementation in this module otherwise. The two backends implement
the same algorithm and produce equivalent scores; the C++ one is much faster.

Algorithm
---------
1. Feasibility-aware greedy initial assignment (respects both bounds).
2. Coordinate-ascent refinement over column pairs. For each pair (a, b) the
   union of their rows is re-partitioned *optimally*: rows are ordered by
   ``score_a - score_b`` and the best feasible split point is chosen. This step
   is provably non-decreasing in total score and preserves feasibility.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

try:
    from cbma._solver import solve as _cpp_solve

    _HAS_CPP = True
except ImportError:  # pragma: no cover - extension not built yet
    _cpp_solve = None
    _HAS_CPP = False

__all__ = [
    "DimensionError",
    "ShapeError",
    "InfeasibleError",
    "assert_results",
    "generate_random_input",
    "has_cpp_backend",
    "solve",
]


def has_cpp_backend() -> bool:
    """Return True if the compiled C++ core is available."""
    return _HAS_CPP

# Per-pair gain below this (float64) is treated as "no improvement". Guards
# against churn from float rounding and guarantees termination.
_EPS = 1e-9


class DimensionError(Exception):
    """Raised when an input array has the wrong number of dimensions."""


class ShapeError(Exception):
    """Raised when input arrays have incompatible shapes."""


class InfeasibleError(Exception):
    """Raised when no assignment can satisfy the capacity bounds.

    Feasibility requires, elementwise, ``0 <= ar_min[j] <= ar_max[j]`` and
    globally ``sum(ar_min) <= n_rows <= sum(ar_max)``.
    """


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _validate(mat, ar_max, ar_min, max_iterations, tol, check_nan):
    if mat.ndim != 2:
        raise DimensionError("'mat' must be a 2D float32 array")
    if mat.dtype != np.float32:
        raise TypeError("'mat' must be a 2D float32 array")

    n_rows, n_cols = mat.shape
    if n_cols < 2:
        raise ShapeError("'mat' must have at least 2 columns")

    if ar_min is None:
        ar_min = np.ones(n_cols, dtype=np.int64)

    for name, arr in (("ar_max", ar_max), ("ar_min", ar_min)):
        if arr.ndim != 1:
            raise DimensionError(f"'{name}' must be a 1D array")
        if arr.dtype.kind not in {"i", "u"}:
            raise TypeError(f"'{name}' must be an integer array")
        if arr.shape[0] != n_cols:
            raise ShapeError(f"'{name}' length must equal mat.shape[1]")

    ar_max = ar_max.astype(np.int64)
    ar_min = ar_min.astype(np.int64)

    if (ar_max < 1).any():
        raise ValueError("'ar_max' must contain positive integers")
    if (ar_min < 0).any():
        raise ValueError("'ar_min' must be non-negative")
    if (ar_min > ar_max).any():
        raise ValueError("'ar_min' must not exceed 'ar_max' elementwise")

    lo, hi = int(ar_min.sum()), int(ar_max.sum())
    if not (lo <= n_rows <= hi):
        raise InfeasibleError(
            f"Infeasible bounds: need sum(ar_min)={lo} <= n_rows={n_rows} "
            f"<= sum(ar_max)={hi}"
        )

    if max_iterations < 0:
        raise ValueError("'max_iterations' must be non-negative")
    if tol < 0:
        raise ValueError("'tol' must be non-negative")

    if check_nan and np.isnan(mat).any():
        raise ValueError("Found NaN in the input matrix")

    return ar_max, ar_min


# --------------------------------------------------------------------------- #
# Initial assignment (feasibility-aware greedy)
# --------------------------------------------------------------------------- #
def _initial_assignment(mat, ar_min, ar_max):
    """Return an assignment (one column per row) feasible w.r.t. both bounds.

    Greedy fill respecting the upper bounds, then a minimal-loss repair pass to
    satisfy any unmet lower bounds. Both phases are guaranteed to make progress
    because ``sum(ar_min) <= n_rows <= sum(ar_max)``.
    """
    n_rows, n_cols = mat.shape

    # Order rows by how "decisive" their best choice is (same heuristic as the
    # SBMA starting point): max + (max - second_max). Decisive rows go first.
    srt = np.sort(mat, axis=1)
    row_max = srt[:, -1]
    second_max = srt[:, -2]
    decisiveness = 2.0 * row_max.astype(np.float64) - second_max.astype(np.float64)
    order = np.argsort(-decisiveness, kind="stable")

    assign = np.empty(n_rows, dtype=np.int64)
    remaining = ar_max.astype(np.int64).copy()  # capacity left per column

    neg_inf = np.float32(-np.inf)
    for r in order:
        row = mat[r]
        # best column among those with remaining capacity (always exists:
        # total remaining capacity stays > 0 until every row is placed)
        candidates = np.where(remaining > 0, row, neg_inf)
        c = int(candidates.argmax())
        assign[r] = c
        remaining[c] -= 1

    # Repair lower bounds: pull the cheapest-to-move rows into deficient columns
    # from columns that are strictly above their own minimum.
    counts = np.bincount(assign, minlength=n_cols).astype(np.int64)
    while (counts < ar_min).any():
        c = int(np.argmax(counts < ar_min))  # first deficient column
        donor_cols = counts > ar_min          # columns that can spare a row
        cand_rows = np.where(donor_cols[assign])[0]
        donors = assign[cand_rows]
        loss = mat[cand_rows, donors].astype(np.float64) - mat[cand_rows, c].astype(np.float64)
        best = cand_rows[int(loss.argmin())]
        counts[assign[best]] -= 1
        assign[best] = c
        counts[c] += 1

    return assign


# --------------------------------------------------------------------------- #
# Pairwise reallocation (the optimal split)
# --------------------------------------------------------------------------- #
def _reallocate_pair(mat, members, a, b, ar_min, ar_max):
    """Optimally re-partition the rows of columns ``a`` and ``b``.

    Returns the (non-negative) score gain, mutating ``members`` in place when it
    is strictly positive.
    """
    rows = np.concatenate((members[a], members[b]))
    n_tot = rows.shape[0]
    if n_tot == 0:
        return 0.0

    score_a = mat[rows, a].astype(np.float64)
    score_b = mat[rows, b].astype(np.float64)
    diff = score_a - score_b  # > 0  => row prefers column a

    # Feasible range for k = number of rows kept in column a:
    #   k in [ar_min[a], ar_max[a]]  and  (n_tot - k) in [ar_min[b], ar_max[b]]
    k_lo = max(int(ar_min[a]), n_tot - int(ar_max[b]))
    k_hi = min(int(ar_max[a]), n_tot - int(ar_min[b]))
    # k_lo <= current_count_a <= k_hi is guaranteed when the input is feasible.

    order = np.argsort(-diff, kind="stable")  # rows by diff, descending
    # Unconstrained optimum: send exactly the rows with a positive diff to a.
    k_star = int(np.count_nonzero(diff > 0))
    # Objective (sum of the top-k diffs) is concave in k, so clamp to the range.
    k = min(max(k_star, k_lo), k_hi)

    new_a = rows[order[:k]]
    new_b = rows[order[k:]]

    old_score = (
        mat[members[a], a].astype(np.float64).sum()
        + mat[members[b], b].astype(np.float64).sum()
    )
    new_score = score_a[order[:k]].sum() + score_b[order[k:]].sum()
    gain = float(new_score - old_score)

    if gain > _EPS:
        members[a] = new_a
        members[b] = new_b
        return gain
    return 0.0


# --------------------------------------------------------------------------- #
# Public helpers
# --------------------------------------------------------------------------- #
def _total_score(mat, members):
    total = 0.0
    for j, idx in enumerate(members):
        if idx.shape[0]:
            total += float(mat[idx, j].astype(np.float64).sum())
    return total


def assert_results(mat, ar_max, ar_min, results, sum_exp) -> None:
    """Validate a solution: bounds respected, every row used once, sum matches."""
    n_rows = mat.shape[0]
    assigned = []
    sum_chk = 0.0
    for col, rows in results.items():
        n = len(rows)
        if not (ar_min[col] <= n <= ar_max[col]):
            raise AssertionError(
                f"Column {col} got {n} items, outside [{ar_min[col]}, {ar_max[col]}]"
            )
        assigned.extend(int(r) for r in rows)
        sum_chk += float(mat[rows, col].astype(np.float64).sum())

    if sorted(assigned) != list(range(n_rows)):
        raise AssertionError("Each row must be assigned exactly once")

    err = abs(sum_exp - sum_chk) / (abs(sum_exp) + 1e-12)
    if err > 1e-4:
        raise AssertionError(f"Expected sum {sum_exp}, found {sum_chk}")
    print("Results checked!")


def generate_random_input(n_cols, max_count, seed=None, order="C", min_count=1):
    """Generate a random *feasible* CBMA instance.

    Returns ``(mat, ar_max, ar_min)`` where ``ar_max`` are random upper bounds in
    ``[1, max_count]``, ``ar_min`` is ``min(min_count, ar_max)`` per column, and
    ``n_rows`` is drawn so the instance is feasible.
    """
    if seed is not None:
        np.random.seed(seed)
    ar_max = np.random.randint(1, max_count + 1, n_cols).astype(np.int64)
    ar_min = np.minimum(min_count, ar_max).astype(np.int64)
    lo, hi = int(ar_min.sum()), int(ar_max.sum())
    n_rows = int(np.random.randint(lo, hi + 1))
    mat = np.random.random((n_rows, n_cols)).astype(np.float32, order=order)
    return mat, ar_max, ar_min


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
def _solve_python(mat, ar_max, ar_min, max_iterations, tol, verbose):
    """Pure-NumPy reference backend. Inputs are already validated."""
    n_rows, n_cols = mat.shape
    t0 = time.perf_counter()

    assign = _initial_assignment(mat, ar_min, ar_max)
    members = [np.where(assign == j)[0].astype(np.int64) for j in range(n_cols)]

    n_sweeps = 0
    stopped = "no_refine" if max_iterations == 0 else "converged"
    for n_sweeps in range(1, max_iterations + 1):
        sweep_gain = 0.0
        for a in range(n_cols - 1):
            for b in range(a + 1, n_cols):
                sweep_gain += _reallocate_pair(mat, members, a, b, ar_min, ar_max)

        if verbose:
            print(f"Sweep {n_sweeps}: gain={sweep_gain:.6f}")

        if sweep_gain <= tol:
            stopped = "converged"
            break
    else:
        stopped = "max_iter" if max_iterations > 0 else "no_refine"

    elapsed = time.perf_counter() - t0
    output_sum = _total_score(mat, members)

    if stopped == "no_refine":
        status = f"No refinement requested. Runtime: {elapsed:.3f}s"
    elif stopped == "max_iter":
        status = (
            f"Reached iteration limit ({max_iterations}) in {elapsed:.3f}s. "
            f"Try increasing max_iterations."
        )
    else:
        status = f"Converged in {elapsed:.3f}s after {n_sweeps} sweep(s)"

    if verbose:
        print(status)

    results = {j: np.sort(members[j]) for j in range(n_cols)}
    return results, status, output_sum


def solve(
    mat: np.ndarray,
    ar_max: np.ndarray,
    ar_min: "np.ndarray | None" = None,
    *,
    max_iterations: int = 100,
    tol: float = 0.0,
    verbose: bool = False,
    check_nan: bool = True,
    backend: str = "auto",
) -> "tuple[dict[int, np.ndarray], str, float]":
    """Maximize total assignment score under per-recipient capacity bounds.

    Args:
        mat: 2D float32 score matrix of shape ``(n_items, n_recipients)``.
        ar_max: 1D integer array of upper bounds per recipient (each >= 1).
        ar_min: 1D integer array of lower bounds per recipient. Defaults to all
            ones (every recipient must receive at least one item). Must satisfy
            ``0 <= ar_min[j] <= ar_max[j]``.
        max_iterations: Maximum number of refinement sweeps. ``0`` returns the
            greedy initial assignment. Default: 100.
        tol: Stop once a full sweep improves the score by ``<= tol``.
            Default: 0.0 (stop only when no improvement remains).
        verbose: Print per-sweep progress. Default: False.
        check_nan: Reject matrices containing NaN. Default: True.
        backend: ``"auto"`` (compiled C++ if available, else Python),
            ``"cpp"`` (force C++; error if unavailable), or ``"python"`` (force
            the NumPy reference). Default: ``"auto"``.

    Returns:
        Tuple of:
            - dict mapping recipient index -> sorted array of assigned item indices
            - status message
            - final total score

    Raises:
        DimensionError, ShapeError, TypeError, ValueError, InfeasibleError
    """
    ar_max, ar_min = _validate(mat, ar_max, ar_min, max_iterations, tol, check_nan)

    if backend == "auto":
        backend = "cpp" if _HAS_CPP else "python"
    if backend not in {"cpp", "python"}:
        raise ValueError("backend must be 'auto', 'cpp' or 'python'")
    if backend == "cpp" and not _HAS_CPP:
        raise RuntimeError(
            "C++ backend not built. Run `pip install .` or "
            "`python setup.py build_ext --inplace`, or use backend='python'."
        )

    if backend == "python":
        return _solve_python(mat, ar_max, ar_min, max_iterations, tol, verbose)

    # C++ backend: it indexes the matrix row-major, so ensure C-contiguity.
    if not mat.flags["C_CONTIGUOUS"]:
        warnings.warn(
            "Input matrix is not C-contiguous; copying to row-major. For best "
            "performance pass a C-contiguous float32 array (.copy(order='C'))."
        )
        mat = np.ascontiguousarray(mat)

    return _cpp_solve(
        mat,
        ar_max.astype(np.int32),
        ar_min.astype(np.int32),
        int(max_iterations),
        float(tol),
        bool(verbose),
    )


if __name__ == "__main__":
    _mat, _ar_max, _ar_min = generate_random_input(100, 8, seed=0)
    print(f"Input: shape={_mat.shape}, ar_min={_ar_min}, ar_max={_ar_max}")
    _results, _status, _sum = solve(_mat, _ar_max, _ar_min, verbose=True)
    print(_status)
    print(f"Total score: {_sum:.4f}")
    print({k: v.tolist() for k, v in _results.items()})
    assert_results(_mat, _ar_max, _ar_min, _results, _sum)
