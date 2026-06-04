# CBMA — Capacity-Based Multi-Assignment

A fast algorithm for **bounded** multi-assignment problems: assign each item to
exactly one recipient to maximize the total score, where every recipient has a
**capacity range** rather than an exact quota.

CBMA is the bounded-capacity sibling of
[SBMA](https://gitlab.com/valerio.maretti/sbma) (*Score-Based Multi-Assignment*).
The objective is the same — maximize the sum of selected scores — but the
allocation constraint is relaxed:

| | SBMA | **CBMA** |
|---|---|---|
| Counts array | **exact** quota per recipient | **upper bound** per recipient |
| Lower bound | implied (= quota) | configurable `ar_min` (default 1) |
| Group sizes | fixed | free within `[ar_min, ar_max]` |
| `sum(counts)` | must equal `n_rows` | `sum(ar_max) >= n_rows >= sum(ar_min)` |

> **Status:** reference Python implementation (NumPy only). A compiled C++ core
> mirroring SBMA will follow once the algorithm is finalized.

## The problem

Given an *n × m* score matrix `S` (rows = items, columns = recipients), an
upper-bound array `ar_max` and a lower-bound array `ar_min` (both of length
*m*), assign **each item to exactly one recipient** so that recipient *j*
receives between `ar_min[j]` and `ar_max[j]` items, maximizing the total score.

```math
\text{maximize} \sum_{i=0}^{n-1} \sum_{j=0}^{m-1} S_{i,j}\, x_{i,j}
\quad\text{s.t.}\quad
\sum_{j} x_{i,j} = 1 \;\;\forall i,
\qquad
\text{ar\_min}_j \le \sum_{i} x_{i,j} \le \text{ar\_max}_j \;\;\forall j,
\qquad
x_{i,j} \in \{0, 1\}.
```

Because the counts are bounds rather than equalities, the total capacity
`sum(ar_max)` may exceed the number of items, and the algorithm decides how many
items each recipient actually receives.

### Feasibility

An instance is feasible iff, **elementwise**

```
0 <= ar_min[j] <= ar_max[j]
```

and, **globally**

```
sum(ar_min) <= n_rows <= sum(ar_max)
```

(`solve` raises `InfeasibleError` otherwise.)

### Example

Score matrix (6 × 3), with `ar_max = [3, 4, 2]` and `ar_min = [1, 1, 1]`:

```
        Recipient 0   Recipient 1   Recipient 2
Item 0     0.549         0.715         0.603
Item 1     0.545         0.424         0.646
Item 2     0.438         0.892         0.964
Item 3     0.383         0.792         0.529
Item 4     0.568         0.926         0.071
Item 5     0.087         0.020         0.833
```

```python
import numpy as np
from cbma import solve

np.random.seed(0)
ar_max = np.array([3, 4, 2], dtype=np.int64)   # upper bound per recipient
ar_min = np.array([1, 1, 1], dtype=np.int64)   # lower bound per recipient
mat = np.random.random((6, 3)).astype(np.float32)

results, status, total = solve(mat, ar_max, ar_min)

print(results)   # {0: array([1]), 1: array([0, 3, 4]), 2: array([2, 5])}
print(total)     # 4.774
```

Recipient 0 had room for up to 3 items but received only **1** — taking a second
item would cost more elsewhere than it gains. That flexibility is the whole
point of CBMA; the exact-count SBMA could not produce this allocation.

## Algorithm

1. **Feasibility-aware initial assignment.** Items are ordered by how decisive
   their best choice is (`max + (max − second_max)`) and placed greedily into
   their best recipient with remaining capacity. A minimal-loss repair pass then
   tops up any recipient still below its lower bound by pulling the
   cheapest-to-move items from recipients that are above theirs. The result
   respects every bound.

2. **Pairwise optimal reallocation (refinement).** Sweep over all recipient
   pairs `(a, b)`. For each pair, take the union of their items, order them by
   `score_a − score_b`, and choose the **single best feasible split point** —
   the top-`k` items go to `a`, the rest to `b`, with `k` clamped to the range
   allowed by both recipients' bounds. This re-partition is provably optimal for
   the pair, so it **never decreases the total score and never breaks
   feasibility**. Sweeps repeat until a full pass yields no improvement (or
   `max_iterations` / `tol` stops it).

This is a block-coordinate ascent: a monotonically improving, deterministic,
repeatable procedure — the same properties SBMA targets.

### Backends

The algorithm ships in two equivalent implementations selected via `backend`:

- a **compiled C++ core** (`cbma._solver`, built from `src/cbma/*.cpp`), used by
  default when available;
- a **pure-NumPy reference** in `solver.py`, used as a fallback.

They produce identical scores; the C++ core is roughly **50–230×** faster on
mid-sized instances. `cbma.has_cpp_backend()` reports which is active. The C++
core keeps the SBMA design — C-style buffers, no STL on the hot path, an
`previously_unchanged` skip so converged column pairs are not revisited.

### Relation to SBMA

Setting `ar_min == ar_max` reduces CBMA to the exact-count problem SBMA solves:
the feasible split range collapses to a single point and the reallocation
becomes an equal-size swap. CBMA generalizes it by letting that range widen.

## API

```python
solve(
    mat,                 # (n_items, n_recipients) float32 score matrix
    ar_max,              # 1D int array, upper bound per recipient (>= 1)
    ar_min=None,         # 1D int array, lower bound per recipient (default all 1)
    *,
    max_iterations=100,  # refinement sweeps; 0 returns the greedy init
    tol=0.0,             # stop once a sweep improves the score by <= tol
    verbose=False,
    check_nan=True,
    backend="auto",      # "auto" | "cpp" | "python"
)
# -> (results: dict[int, np.ndarray], status: str, total_score: float)
```

Helpers: `assert_results(...)` validates a solution; `generate_random_input(...)`
builds a random feasible instance.

## Install & run

```bash
pip install .               # compiles the C++ core and installs the package
python -m cbma.solver       # demo
pytest                      # test suite
```

Building needs a C++ compiler (MSVC, gcc or clang) and NumPy headers; set
`CBMA_NATIVE=1` to compile with `-march=native` / `/arch:AVX2`.

For development without installing, build the extension in place and rely on
`pythonpath = ["src"]` (set in `pyproject.toml`):

```bash
python setup.py build_ext --inplace   # drops _solver.*.pyd into src/cbma/
pytest                                # uses the in-place build
```

If the extension is not built, `solve` transparently falls back to the NumPy
backend. Runtime needs only NumPy.

## Roadmap

- [x] Python reference implementation + tests
- [x] Packaging (`pyproject.toml`, `src/` layout)
- [x] C++ core with Python bindings (mirroring the SBMA design)
- [x] Continuous integration (GitHub Actions: build + test matrix)
- [ ] Benchmarks vs. OR-Tools / Gurobi on the bounded formulation

## License

MIT — see [LICENSE](LICENSE).
