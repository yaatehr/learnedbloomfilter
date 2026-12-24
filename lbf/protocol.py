"""The learned-filter protocol: threshold selection, backup construction,
the public query path, held-out evaluation, ratios and verdicts.

Covers the setting and guard band, the budget identity, total bits and the
per-cell condition, the choice of tau, the count and cluster rules, and
measurement, comparison, verdict and break-even. Intervals are in
``lbf.stats``; filters in ``lbf.bloom``.

Setting: a query x is answered "present" iff ``score(x) > tau`` or the backup
filter contains x. The backup filter holds the keys whose build score is at
most ``tau + delta`` (the guard band), so a key outside it clears tau by more
than delta.

Arithmetic conventions (fixed, so that tau and the backup set do not depend on
the implementation):

* ``tau`` and ``delta`` are float32 values (they are stored as float32 in the
  filter header); a config's delta is rounded to float32 once.
* The model part of a query is the float32 comparison ``score > tau``.
* The guard-band comparison is done in float64:
  ``float64(score) <= float64(tau) + float64(delta)`` (the float64 sum of two
  float32 values of these magnitudes is exact).
* A target FPR is an exact rational ``fractions.Fraction``; candidate counts
  and feasibility are computed in integer arithmetic, and the backup budget B
  is the exact rational ``(a*N - b*c) / (b*(N - c))`` converted to float64
  once (``N`` validation non-keys, ``c`` of them above tau, target ``a/b``).

The selection functions take key scores and validation non-key scores only.
No function that chooses tau has a parameter through which test non-keys could
be passed.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

import lbf
from lbf import bloom, data, stats
from lbf.bloom import BloomFilter

if TYPE_CHECKING:  # pragma: no cover
    from lbf.models import Scorer

#: Threshold candidates per target: j = 1..N_CANDIDATES, q = j / CANDIDATE_DENOM.
N_CANDIDATES = 49
CANDIDATE_DENOM = 50

#: Constant of the per-cell condition.
ALPHA = 0.6185

#: Count rule: minimum expected false positives.
COUNT_TEST_REPORTABLE = 100
COUNT_VAL_REPORTABLE = 50
COUNT_MINIMUM = 30
#: Cluster rule.
CLUSTER_MAX_TOP_SHARE = 0.25
CLUSTER_MIN_GROUPS = 30

#: Baseline self-check: binomial standard deviations and relative
#: allowances by key count. The allowances are meant for filters of about a
#: thousand keys or more at rates of about 1e-4 or more. The double-hashing
#: probe scheme of ``lbf.bloom`` realises more than the analytic rate in small
#: filters, and the excess grows as the rate falls (a filter for a few
#: thousand keys sized far below 1e-4 can exceed the small-n allowance, and
#: so can any filter for a handful of keys). A self-check failure at a small
#: key count with a measured rate far below the grid's targets should be
#: examined with that in mind before anything else, and the smallest key
#: count of a grid should not go below about 1,000 without re-deriving the
#: allowance.
SELFCHECK_SD = 4.0
SELFCHECK_ALLOWANCE_LARGE = 0.06     # n >= SELFCHECK_LARGE_N
SELFCHECK_ALLOWANCE_SMALL = 0.20     # n <  SELFCHECK_LARGE_N
SELFCHECK_LARGE_N = 20_000

#: Number of random strings queried against each built baseline.
N_RANDOM_QUERIES = 1_000_000
#: Size of the sample of un-inserted key-source strings (all if fewer exist).
N_UNINSERTED = 50_000
#: Keys queried one at a time by the zero-false-negative check.
N_SINGLE_QUERIES = 200

STATUS_OK = "ok"
STATUS_INFEASIBLE = "infeasible"   # no candidate tau has Fp_val < target
STATUS_NOT_RUN = "not run"         # count rule: below the minimum

COUNT_REPORTABLE = "reportable"
COUNT_LOW = "low precision"
COUNT_NOT_RUN = "not run"

CLUSTER_OK = "ok"
CLUSTER_LIMITED = "cluster-limited"

VERDICT_WINS = "wins"
VERDICT_LOSES = "loses"
VERDICT_LOSES_BUDGET = "loses (budget-limited)"
VERDICT_INCONCLUSIVE = "inconclusive"
VERDICT_NOT_ASSESSED = "not assessed"

#: Keys of ``CellResult.metrics`` in the order they appear in the metrics
#: table. Meanings, types and units are in ``lbf/interfaces.py``.
CELL_METRICS = (
    "status", "count_status", "cluster_status",
    "tau", "delta", "fp_val", "backup_fpr", "n_b", "fn", "backup_k", "backup_m",
    "filter_bits", "filter_sha256", "total_bits",
    "val_fp_model", "val_fp_backup", "test_fp_model", "test_fp_backup",
    "eps_hat", "eps_boot_lo", "eps_boot_hi", "eps_cp_lo", "eps_cp_hi",
    "eps_lo", "eps_hi", "target_attained",
    "fp_top1_share", "fp_top5_share", "fp_groups",
    "rho", "rho_plus", "rho_minus", "rho_target",
    "total_bits_fuse", "rho_fuse", "rho_fuse_plus", "rho_fuse_minus",
    "total_bits_info", "rho_info", "rho_info_plus", "rho_info_minus",
    "backup_only", "backup_only_plus", "backup_only_minus",
    "backup_bits_per_key", "bloom_bits_per_key", "n_star",
    "cond_lhs", "cond_rhs", "cond_holds",
    "seed_win", "seed_lose",
    "base_target_k", "base_target_m", "base_target_bits", "base_target_fpr_analytic",
    "base_target_fp_test", "base_target_fpr_test", "base_target_test_cp_lo", "base_target_test_cp_hi",
    "base_target_fp_random", "base_target_fpr_random",
    "base_target_random_cp_lo", "base_target_random_cp_hi", "base_target_sha256",
    "base_hat_k", "base_hat_m", "base_hat_bits", "base_hat_fpr_analytic",
    "base_hat_fp_test", "base_hat_fpr_test", "base_hat_test_cp_lo", "base_hat_test_cp_hi",
    "base_hat_fp_random", "base_hat_fpr_random",
    "base_hat_random_cp_lo", "base_hat_random_cp_hi", "base_hat_sha256",
    "n_random", "selfcheck",
    "uninserted_n", "uninserted_present",
    "w_n", "w_present",
)


class NoFeasibleThreshold(lbf.LBFError):
    """No candidate threshold has a validation false-positive rate below the
    target."""


# ---------------------------------------------------------------------------
# Argument checks (private)
# ---------------------------------------------------------------------------

_TARGET_RE = re.compile(r"\A([0-9]+)/([0-9]+)\Z")


def _check_target(target: object) -> Fraction:
    if not isinstance(target, Fraction):
        raise TypeError(f"a target FPR is a fractions.Fraction, got {type(target).__name__}")
    if not 0 < target < 1:
        raise ValueError(f"a target FPR lies strictly between 0 and 1, got {target}")
    return target


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _check_scores(scores: object, name: str, allow_empty: bool = False) -> np.ndarray:
    """A 1-D float32 score array without NaN."""
    if not isinstance(scores, np.ndarray) or scores.dtype != np.float32 or scores.ndim != 1:
        raise ValueError(f"{name} must be a 1-D float32 array")
    if scores.size == 0 and not allow_empty:
        raise ValueError(f"{name} is empty")
    if np.isnan(scores).any():
        raise ValueError(f"{name} holds a NaN score")
    return scores


def _check_digests(digests: object, name: str, n: int) -> np.ndarray:
    if (
        not isinstance(digests, np.ndarray)
        or digests.dtype != np.uint64
        or digests.ndim != 2
        or digests.shape[1] != 2
    ):
        raise ValueError(f"{name} must be a uint64 array of shape (N, 2)")
    if digests.shape[0] != n:
        raise ValueError(f"{name} has {digests.shape[0]} rows for {n} scores")
    return digests


def _f32(value: object, name: str) -> float:
    """The float32 nearest to a real number, as a Python float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    with np.errstate(over="ignore"):
        return float(np.float32(value))


def _check_tau(tau: object) -> float:
    tau = _f32(tau, "tau")
    if math.isnan(tau):
        raise ValueError("tau is NaN")
    return tau


def _check_delta(delta: object) -> float:
    delta = _f32(delta, "delta")
    if not (math.isfinite(delta) and delta >= 0.0):
        raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
    return delta


def _check_eps(eps: object, name: str = "eps") -> float:
    eps = float(eps)
    if math.isnan(eps) or eps < 0.0:
        raise ValueError(f"{name} must be a rate >= 0, got {eps!r}")
    return eps


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def parse_target(text: str | Fraction) -> Fraction:
    """Parse a target FPR written ``"a/b"`` (for example ``"1/100"``).

    ``a`` and ``b`` are decimal digit strings with nothing around them. A
    ``Fraction`` is accepted and checked for its range.

    Raises:
        ValueError: not of that form, or not strictly between 0 and 1.
    """
    if isinstance(text, Fraction):
        value = text
    elif isinstance(text, str):
        match = _TARGET_RE.match(text)
        if match is None:
            raise ValueError(f"a target FPR is written 'a/b', got {text!r}")
        a, b = int(match.group(1)), int(match.group(2))
        if b == 0:
            raise ValueError(f"zero denominator in target {text!r}")
        value = Fraction(a, b)
    else:
        raise ValueError(f"a target FPR is written 'a/b', got {text!r}")
    if not 0 < value < 1:
        raise ValueError(f"a target FPR lies strictly between 0 and 1, got {text!r}")
    return value


def format_target(target: Fraction) -> str:
    """``f"{numerator}/{denominator}"`` of the reduced fraction."""
    if not isinstance(target, Fraction):
        raise TypeError(f"a target FPR is a fractions.Fraction, got {type(target).__name__}")
    return f"{target.numerator}/{target.denominator}"


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def guard_threshold(tau: float, delta: float) -> float:
    """``float64(float32(tau)) + float64(float32(delta))``."""
    return float(np.float64(_f32(tau, "tau")) + np.float64(_f32(delta, "delta")))


def backup_mask(key_scores: np.ndarray, tau: float, delta: float) -> np.ndarray:
    """Which keys go into the backup filter: ``bool[n]``, True iff
    ``float64(score) <= guard_threshold(tau, delta)``.

    Raises:
        ValueError: ``key_scores`` is not a 1-D float32 array or holds a NaN;
            ``tau`` is NaN; ``delta`` is negative or not finite.
    """
    key_scores = _check_scores(key_scores, "key_scores", allow_empty=True)
    guard = guard_threshold(_check_tau(tau), _check_delta(delta))
    return key_scores.astype(np.float64) <= guard


def candidate_count(target: Fraction, n_val: int, j: int) -> int:
    """``c = floor(j * a * n_val / (CANDIDATE_DENOM * b))`` for target ``a/b``,
    in integer arithmetic.

    Raises:
        ValueError: ``j`` outside ``1..N_CANDIDATES`` or ``n_val < 1``.
    """
    target = _check_target(target)
    n_val = _check_int(n_val, "n_val", 1)
    j = _check_int(j, "j", 1)
    if j > N_CANDIDATES:
        raise ValueError(f"j must lie in 1..{N_CANDIDATES}, got {j}")
    return (j * target.numerator * n_val) // (CANDIDATE_DENOM * target.denominator)


def candidate_tau(val_scores: np.ndarray, target: Fraction, j: int) -> float:
    """Candidate threshold ``tau_q`` for ``q = j / CANDIDATE_DENOM``: the
    ``(c + 1)``-th largest validation non-key score with
    ``c = candidate_count(target, len(val_scores), j)``, so at most ``c``
    validation non-keys score strictly above it.

    Returns:
        The float32 score value as a Python float.

    Raises:
        ValueError: not a 1-D float32 array, a NaN score, or an empty array.
    """
    val_scores = _check_scores(val_scores, "val_scores")
    n_val = val_scores.shape[0]
    c = candidate_count(target, n_val, j)
    # c <= floor(49 a n_val / (50 b)) < n_val, so the (c + 1)-th largest exists.
    kth = n_val - 1 - c
    return float(np.partition(val_scores, kth)[kth])


@dataclass(frozen=True)
class Candidate:
    """One candidate threshold of one target.

    Attributes:
        j: candidate number, 1..N_CANDIDATES.
        tau: threshold (a float32 value).
        fp_count: validation non-keys scoring strictly above ``tau`` (ties
            counted, not assumed).
        fp_val: ``fp_count / n_val``.
        feasible: ``fp_val < target`` (exact comparison).
        backup_fpr: B(tau) = (target - fp_val) / (1 - fp_val); NaN if not
            feasible.
        n_b: keys in the guard-banded backup set.
        fn: ``n_b / n``.
        m, k: ``lbf.bloom.size_filter(n_b, backup_fpr)``; 0 if not feasible.
        total_bits: T = model bits + ``lbf.bloom.charged_bits(n_b,
            backup_fpr)``; -1 if not feasible.
    """

    j: int
    tau: float
    fp_count: int
    fp_val: float
    feasible: bool
    backup_fpr: float
    n_b: int
    fn: float
    m: int
    k: int
    total_bits: int


#: Optional replacement of Fp_val in the budget (sensitivity variant):
#: called with the boolean mask of validation non-keys above tau, returns
#: the rate to use in B.
FpBudgetFn = Callable[[np.ndarray], float]


class _SortedScores:
    """Key and validation scores sorted once, for counting at many
    thresholds."""

    def __init__(self, key_scores: np.ndarray, val_scores: np.ndarray, delta: float) -> None:
        self.key_scores = _check_scores(key_scores, "key_scores")
        self.val_scores = _check_scores(val_scores, "val_scores")
        self.delta = _check_delta(delta)
        self.n = int(self.key_scores.shape[0])
        self.n_val = int(self.val_scores.shape[0])
        self._val_sorted = np.sort(self.val_scores)                      # ascending, float32
        self._keys_sorted = np.sort(self.key_scores.astype(np.float64))  # ascending, float64

    def kth_largest_val(self, c: int) -> np.float32:
        """The (c + 1)-th largest validation score."""
        return self._val_sorted[self.n_val - 1 - c]

    def fp_count(self, tau32: np.float32) -> int:
        """Validation non-keys with float32 ``score > tau``."""
        return self.n_val - int(np.searchsorted(self._val_sorted, tau32, side="right"))

    def n_b(self, tau: float) -> int:
        """Keys with float64 ``score <= tau + delta``."""
        guard = guard_threshold(tau, self.delta)
        return int(np.searchsorted(self._keys_sorted, guard, side="right"))


def candidate_table(
    key_scores: np.ndarray,
    val_scores: np.ndarray,
    target: Fraction,
    model_bits: int,
    delta: float,
    fp_budget: FpBudgetFn | None = None,
) -> list[Candidate]:
    """All candidates of one target, ``j = 1..N_CANDIDATES`` in order
    (duplicates of tau included; nothing is discarded here).

    With ``fp_budget`` the feasibility test and B use the returned rate (in
    float64) instead of ``fp_count / n_val``; ``fp_val`` still records the
    counted rate. The returned float64 rate ``p`` is taken as the exact
    rational it represents: feasible iff ``p < target``, and
    ``B = (target - p) / (1 - p)`` is converted to float64 once.

    Args:
        key_scores: ``float32[n]`` build scores of the cell's keys.
        val_scores: ``float32[N_val]`` scores of the validation non-keys.
        target: target FPR.
        model_bits: M.
        delta: guard band.
        fp_budget: see :data:`FpBudgetFn`.

    Raises:
        ValueError: empty or non-float32 arrays, NaN scores, negative
            ``model_bits`` or ``delta``; a budget rate that is NaN or outside
            [0, 1].
    """
    target = _check_target(target)
    model_bits = _check_int(model_bits, "model_bits", 0)
    table = _SortedScores(key_scores, val_scores, delta)
    a, b = target.numerator, target.denominator
    n, n_val = table.n, table.n_val
    out: list[Candidate] = []
    for j in range(1, N_CANDIDATES + 1):
        c = candidate_count(target, n_val, j)
        tau32 = table.kth_largest_val(c)
        tau = float(tau32)
        fp_count = table.fp_count(tau32)
        n_b = table.n_b(tau)
        if fp_budget is None:
            feasible = fp_count * b < a * n_val
            budget = (
                Fraction(a * n_val - b * fp_count, b * (n_val - fp_count)) if feasible else None
            )
        else:
            rate = float(fp_budget(table.val_scores > tau32))
            if math.isnan(rate) or not 0.0 <= rate <= 1.0:
                raise ValueError(f"the budget rate must lie in [0, 1], got {rate!r}")
            p = Fraction(rate)
            feasible = p < target
            budget = (target - p) / (1 - p) if feasible else None
        if feasible:
            backup_fpr = float(budget)
            m, k = bloom.size_filter(n_b, backup_fpr)
            total_bits = model_bits + bloom.charged_bits(n_b, backup_fpr)
        else:
            backup_fpr, m, k, total_bits = float("nan"), 0, 0, -1
        out.append(Candidate(
            j=j, tau=tau, fp_count=fp_count, fp_val=fp_count / n_val, feasible=feasible,
            backup_fpr=backup_fpr, n_b=n_b, fn=n_b / n, m=int(m), k=int(k),
            total_bits=int(total_bits),
        ))
    return out


@dataclass(frozen=True)
class Selection:
    """The chosen threshold of one cell (everything derives from keys and
    validation non-keys).

    Attributes:
        target: target FPR.
        tau, delta: float32 values.
        n: number of keys; ``n_val``: number of validation non-keys.
        fp_count, fp_val: validation false positives of the model at ``tau``.
        backup_fpr: B(tau*).
        n_b, fn: guard-banded backup set size and ``n_b / n``.
        m, k: backup filter size.
        model_bits: M.
        total_bits: T = M + F(n_b, B).
        candidates: the full candidate table.
    """

    target: Fraction
    tau: float
    delta: float
    n: int
    n_val: int
    fp_count: int
    fp_val: float
    backup_fpr: float
    n_b: int
    fn: float
    m: int
    k: int
    model_bits: int
    total_bits: int
    candidates: tuple[Candidate, ...]


def select_threshold(
    key_scores: np.ndarray,
    val_scores: np.ndarray,
    target: Fraction,
    model_bits: int,
    delta: float,
    fp_budget: FpBudgetFn | None = None,
) -> Selection:
    """Choose tau* for a target.

    Among the feasible candidates of :func:`candidate_table`, after discarding
    duplicate thresholds, tau* minimises T; ties go to the larger tau.

    The realised rate of the selected threshold exceeds the target on
    average, even when validation and test non-keys are drawn from one
    distribution: the minimum of T over strongly correlated candidates
    favours thresholds whose counted validation rate understates the model's
    true rate. The excess is a few percent of the target at the smallest
    reportable validation counts and shrinks as the expected number of
    validation false positives grows. This is a property of the rule, which
    is implemented as specified. Verdicts are unaffected, because the ratios
    ``rho``, ``rho_plus`` and ``rho_minus`` are formed at the measured rate;
    ``rho_target`` (T over the baseline sized at the target) is for the same
    reason optimistic for the learned filter and is never used for a verdict.

    Raises:
        NoFeasibleThreshold: no candidate is feasible.
        ValueError: as :func:`candidate_table`.
    """
    candidates = candidate_table(key_scores, val_scores, target, model_bits, delta, fp_budget)
    distinct: dict[float, Candidate] = {}
    for cand in candidates:
        if cand.feasible and cand.tau not in distinct:
            distinct[cand.tau] = cand
    if not distinct:
        raise NoFeasibleThreshold(
            f"no candidate threshold has a validation false-positive rate below {target}"
        )
    best = min(distinct.values(), key=lambda cand: (cand.total_bits, -cand.tau))
    return Selection(
        target=target,
        tau=best.tau,
        delta=_check_delta(delta),
        n=int(key_scores.shape[0]),
        n_val=int(val_scores.shape[0]),
        fp_count=best.fp_count,
        fp_val=best.fp_val,
        backup_fpr=best.backup_fpr,
        n_b=best.n_b,
        fn=best.fn,
        m=best.m,
        k=best.k,
        model_bits=int(model_bits),
        total_bits=best.total_bits,
        candidates=tuple(candidates),
    )


_TAU_TABLE_DTYPE = np.dtype([
    ("tau", np.float32), ("fp_count", np.int64), ("fp_val", np.float64),
    ("n_b", np.int64), ("fn", np.float64),
])


def tau_table(
    key_scores: np.ndarray,
    val_scores: np.ndarray,
    delta: float,
    taus: Sequence[float],
) -> np.ndarray:
    """The per-model log: for each threshold, the model's
    validation false-positive rate and the false-negative rate on keys.

    Returns:
        Structured array, one record per element of ``taus`` in order, with
        fields ``tau`` (float32), ``fp_count`` (int64), ``fp_val`` (float64),
        ``n_b`` (int64, with the guard band) and ``fn`` (float64).

    Raises:
        ValueError: empty or non-float32 score arrays, NaN scores, a NaN
            threshold, a negative ``delta``.
    """
    table = _SortedScores(key_scores, val_scores, delta)
    taus = list(taus)
    out = np.zeros(len(taus), dtype=_TAU_TABLE_DTYPE)
    for i, value in enumerate(taus):
        tau = _check_tau(value)
        fp_count = table.fp_count(np.float32(tau))
        n_b = table.n_b(tau)
        out[i] = (tau, fp_count, fp_count / table.n_val, n_b, n_b / table.n)
    return out


def roc_taus(key_scores: np.ndarray, val_scores: np.ndarray, n_points: int = 200) -> np.ndarray:
    """Threshold grid for the ROC log: the sorted distinct values of the
    ``i / n_points`` quantiles (``i = 0..n_points``, ``numpy.quantile`` with
    ``method="lower"``) of the validation scores and of the key scores.

    Returns:
        ``float32`` array, ascending.

    Raises:
        ValueError: empty or non-float32 score arrays, NaN scores,
            ``n_points < 1``.
    """
    key_scores = _check_scores(key_scores, "key_scores")
    val_scores = _check_scores(val_scores, "val_scores")
    n_points = _check_int(n_points, "n_points", 1)
    q = np.arange(n_points + 1) / n_points
    values = np.concatenate([
        np.quantile(val_scores, q, method="lower"),
        np.quantile(key_scores, q, method="lower"),
    ])
    return np.unique(values.astype(np.float32))


# ---------------------------------------------------------------------------
# Construction and queries
# ---------------------------------------------------------------------------


def build_backup(
    key_digests: np.ndarray,
    key_scores: np.ndarray,
    selection: Selection,
    seed: int,
) -> BloomFilter:
    """Build the backup filter of a selection from the model's actual false
    negatives: the keys with ``backup_mask(key_scores, tau, delta)``, sized
    ``size_filter(n_b, B)``, with tau and delta in the header.

    Args:
        key_digests: ``uint64[n, 2]`` = ``hash_digests(keys, seed)``.
        key_scores: ``float32[n]`` build scores, same order.
        selection: from :func:`select_threshold` on the same scores.
        seed: hash seed (the run seed).

    Returns:
        The filter; with ``n_b == 0`` a header-only filter that still carries
        tau.

    Raises:
        lbf.SizeAssertionError: the masked key count differs from
            ``selection.n_b``, or the built filter's size differs from the
            selection's ``(m, k)``.
        ValueError: mismatched shapes or dtypes.
    """
    key_scores = _check_scores(key_scores, "key_scores", allow_empty=True)
    key_digests = _check_digests(key_digests, "key_digests", key_scores.shape[0])
    if key_scores.shape[0] != selection.n:
        raise ValueError(
            f"the selection was made for {selection.n} keys, got {key_scores.shape[0]} scores"
        )
    mask = backup_mask(key_scores, selection.tau, selection.delta)
    n_masked = int(np.count_nonzero(mask))
    if n_masked != selection.n_b:
        raise lbf.SizeAssertionError(
            f"{n_masked} keys score at or below tau + delta, "
            f"but the selection counted n_b = {selection.n_b}"
        )
    backup = bloom.build_filter(
        key_digests[mask], selection.n_b, selection.backup_fpr, seed,
        tau=selection.tau, delta=selection.delta,
    )
    if (backup.m, backup.k) != (selection.m, selection.k):
        raise lbf.SizeAssertionError(
            f"backup filter built with (m, k) = ({backup.m}, {backup.k}), "
            f"selection has ({selection.m}, {selection.k})"
        )
    return backup


def query_arrays(
    scores: np.ndarray,
    digests: np.ndarray,
    backup: BloomFilter,
) -> tuple[np.ndarray, np.ndarray]:
    """End-to-end answers for pre-scored, pre-hashed canonical strings.

    Returns:
        ``(present, by_model)``, both ``bool[N]``: ``by_model`` is the float32
        comparison ``scores > backup.tau``; ``present`` is ``by_model`` or
        ``backup.contains(digests)``.

    Raises:
        ValueError: ``backup.tau`` is NaN (a plain filter), or mismatched
            shapes; scores that are not 1-D float32 or hold a NaN (a NaN
            score cannot be compared with tau, so it is an error and never an
            answer).
    """
    if math.isnan(backup.tau):
        raise ValueError("the filter carries no threshold (a plain filter)")
    scores = _check_scores(scores, "scores", allow_empty=True)
    digests = _check_digests(digests, "digests", scores.shape[0])
    by_model = scores > np.float32(backup.tau)
    present = by_model | backup.contains(digests)
    return present, by_model


@dataclass(frozen=True)
class QueryDetail:
    """Answers of the public query path.

    Attributes:
        present: ``bool[N]`` final answers.
        by_model: ``bool[N]`` True where the model alone answered "present".
        scores: ``float32[N]`` scores of the canonical strings.
    """

    present: np.ndarray
    by_model: np.ndarray
    scores: np.ndarray


class LearnedFilter:
    """The public query path: a scorer read from a model file plus a backup
    filter read from a filter file.

    Attributes:
        scorer: the model.
        backup: the backup filter (its header carries tau and delta).
        total_bits: ``scorer.model_bits + backup.file_bits``.
    """

    scorer: "Scorer"
    backup: BloomFilter
    total_bits: int

    def __init__(self, scorer: "Scorer", backup: BloomFilter) -> None:
        """
        Raises:
            ValueError: ``backup.tau`` is NaN (not a backup filter).
        """
        if math.isnan(backup.tau):
            raise ValueError("the filter carries no threshold (a plain filter)")
        self.scorer = scorer
        self.backup = backup
        self.total_bits = int(scorer.model_bits) + int(backup.file_bits)

    @classmethod
    def load(cls, model_path: Path, filter_path: Path) -> "LearnedFilter":
        """Read both files (``lbf.models.load_scorer``,
        ``lbf.bloom.read_filter``).

        Raises:
            FileNotFoundError, lbf.FormatError.
        """
        from lbf import models

        scorer = models.load_scorer(Path(model_path))
        backup = bloom.read_filter(Path(filter_path))
        return cls(scorer, backup)

    def query(self, raw: Sequence[str | bytes]) -> np.ndarray:
        """Membership answers for raw strings: ``bool[N]``.

        Each input is canonicalised exactly once with
        ``lbf.data.canonicalize(x, scorer.kind_name)``, scored by the scorer
        (which windows and chunks it), compared with tau, and the full
        canonical string is looked up in the backup filter with the filter's
        own hash seed.
        """
        return self.query_detail(raw).present

    def query_detail(self, raw: Sequence[str | bytes]) -> QueryDetail:
        """As :meth:`query`, also returning the model part and the scores.

        Raises:
            TypeError: ``raw`` is a single string instead of a sequence of
                strings.
            ValueError: the scorer returned something other than one float32
                score per string, or a NaN score.
        """
        if isinstance(raw, (str, bytes, bytearray)):
            raise TypeError("query takes a sequence of strings, not one string")
        kind = self.scorer.kind_name
        canonical = [data.canonicalize(x, kind) for x in raw]
        if not canonical:
            empty = np.zeros(0, dtype=bool)
            return QueryDetail(empty, empty.copy(), np.zeros(0, dtype=np.float32))
        scores = self.scorer.score(canonical)
        if not isinstance(scores, np.ndarray) or scores.shape != (len(canonical),):
            raise ValueError("the scorer did not return one score per string")
        digests = bloom.hash_digests(canonical, self.backup.seed)
        present, by_model = query_arrays(scores, digests, self.backup)
        return QueryDetail(present, by_model, scores)


@dataclass(frozen=True)
class ZeroFNReport:
    """Outcome of the zero-false-negative check.

    Attributes:
        n_keys: keys queried in permuted order (all of them).
        n_single: keys also queried one at a time.
        bit_identical: True/False when the comparison with the build scores
            was required (chunk invariance reported), else ``None``.
        max_abs_diff: largest ``|re-query score - build score|`` over all
            queries of the check.
    """

    n_keys: int
    n_single: int
    bit_identical: bool | None
    max_abs_diff: float


def _score_differences(requery: np.ndarray, build: np.ndarray) -> tuple[int, float]:
    """Number of scores whose bits differ, and the largest absolute
    difference (0 where the bits are equal)."""
    same = requery.view(np.uint32) == build.view(np.uint32)
    if bool(same.all()):
        return 0, 0.0
    with np.errstate(invalid="ignore"):
        diff = np.abs(requery.astype(np.float64) - build.astype(np.float64))
    diff = np.where(same, 0.0, diff)
    # Two infinities of opposite sign, or a difference that is not a number.
    diff = np.where(np.isnan(diff), np.inf, diff)
    return int(np.count_nonzero(~same)), float(diff.max())


def check_zero_false_negatives(
    flt: LearnedFilter,
    keys: Sequence[bytes],
    build_scores: np.ndarray,
    seed: int,
    *,
    chunk_invariant: bool,
    n_single: int = N_SINGLE_QUERIES,
) -> ZeroFNReport:
    """Query every key through the public path and require "present".

    With ``rng = numpy.random.Generator(numpy.random.PCG64(seed))``: all keys
    are queried in the order ``rng.permutation(n)`` (a different order from
    the build) in one :meth:`LearnedFilter.query_detail` call; then
    ``rng.choice(n, size=min(n_single, n), replace=False)`` keys are queried
    one at a time (one call each, so each is a padded chunk of its own).

    A false negative is reported before a score difference: within each of
    the two passes the answers are examined first.

    Args:
        flt: a filter loaded from its files.
        keys: the cell's keys, in build order.
        build_scores: ``float32[n]`` scores the backup set was built from.
        seed: the caller passes ``derive_seed(run_seed, "zero-fn")``.
        chunk_invariant: result of probe 2 of ``lbf.envcheck`` in this
            process. If True, every re-query score must equal its build score
            bit for bit.
        n_single: number of single-key queries.

    Raises:
        lbf.FalseNegativeError: a key is answered "absent".
        lbf.EnvironmentMismatch: ``chunk_invariant`` and a re-query score
            differs from its build score.
        ValueError: ``build_scores`` is not one float32 score per key, or
            ``n_single`` is negative.
    """
    build_scores = _check_scores(build_scores, "build_scores", allow_empty=True)
    n = len(keys)
    if build_scores.shape[0] != n:
        raise ValueError(f"{n} keys but {build_scores.shape[0]} build scores")
    n_single = _check_int(n_single, "n_single", 0)
    chunk_invariant = bool(chunk_invariant)
    rng = np.random.Generator(np.random.PCG64(seed))
    max_abs_diff = 0.0

    perm = rng.permutation(n)
    detail = flt.query_detail([keys[int(i)] for i in perm])
    absent = np.flatnonzero(~detail.present)
    if absent.size:
        first = int(perm[absent[0]])
        raise lbf.FalseNegativeError(
            f"{absent.size} of {n} keys answered 'absent' through the public query path "
            f"(first: key index {first}, build score {float(build_scores[first])!r}, "
            f"tau {flt.backup.tau!r})"
        )
    n_diff, worst = _score_differences(detail.scores, build_scores[perm])
    max_abs_diff = max(max_abs_diff, worst)
    if chunk_invariant and n_diff:
        raise lbf.EnvironmentMismatch(
            f"{n_diff} of {n} re-query scores differ from the build scores "
            f"(largest difference {worst!r}) although chunk invariance was reported"
        )

    singles = rng.choice(n, size=min(n_single, n), replace=False) if n else np.zeros(0, np.int64)
    for i in singles:
        i = int(i)
        one = flt.query_detail([keys[i]])
        if not bool(one.present[0]):
            raise lbf.FalseNegativeError(
                f"key index {i} answered 'absent' when queried alone "
                f"(build score {float(build_scores[i])!r}, re-query score "
                f"{float(one.scores[0])!r}, tau {flt.backup.tau!r})"
            )
        n_diff, worst = _score_differences(one.scores, build_scores[i:i + 1])
        max_abs_diff = max(max_abs_diff, worst)
        if chunk_invariant and n_diff:
            raise lbf.EnvironmentMismatch(
                f"key index {i} queried alone scores {float(one.scores[0])!r}, "
                f"build score {float(build_scores[i])!r}, although chunk invariance was reported"
            )
    return ZeroFNReport(
        n_keys=n,
        n_single=int(len(singles)),
        bit_identical=True if chunk_invariant else None,
        max_abs_diff=max_abs_diff,
    )


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def selfcheck_allowance(n_keys: int) -> float:
    """Relative allowance of the baseline self-check for a key count."""
    n_keys = _check_int(n_keys, "n_keys", 0)
    return SELFCHECK_ALLOWANCE_LARGE if n_keys >= SELFCHECK_LARGE_N else SELFCHECK_ALLOWANCE_SMALL


def baseline_selfcheck(fp_count: int, n_queries: int, analytic: float, n_keys: int) -> bool:
    """True iff a built baseline realises the FPR it was sized for:
    ``|fp_count / n_queries - analytic| <= SELFCHECK_SD * sqrt(analytic *
    (1 - analytic) / n_queries) + selfcheck_allowance(n_keys) * analytic``.

    Raises:
        ValueError: ``n_queries < 1`` or ``analytic`` outside (0, 1); a
            ``fp_count`` outside ``[0, n_queries]``.
    """
    n_queries = _check_int(n_queries, "n_queries", 1)
    fp_count = _check_int(fp_count, "fp_count", 0)
    if fp_count > n_queries:
        raise ValueError(f"{fp_count} false positives among {n_queries} queries")
    analytic = float(analytic)
    if not 0.0 < analytic < 1.0:
        raise ValueError(f"the analytic FPR must lie strictly between 0 and 1, got {analytic!r}")
    tolerance = (
        SELFCHECK_SD * stats.binomial_sd(analytic, n_queries)
        + selfcheck_allowance(n_keys) * analytic
    )
    return abs(fp_count / n_queries - analytic) <= tolerance


# ---------------------------------------------------------------------------
# Rules and ratios
# ---------------------------------------------------------------------------


def count_status(n_test: int, n_val: int, target: Fraction) -> str:
    """Count rule for one seed, in exact arithmetic:
    :data:`COUNT_NOT_RUN` if ``n_test * target < 30`` or
    ``n_val * target < 30``; else :data:`COUNT_REPORTABLE` if
    ``n_test * target >= 100`` and ``n_val * target >= 50``; else
    :data:`COUNT_LOW`."""
    target = _check_target(target)
    n_test = _check_int(n_test, "n_test", 0)
    n_val = _check_int(n_val, "n_val", 0)
    expected_test = n_test * target
    expected_val = n_val * target
    if expected_test < COUNT_MINIMUM or expected_val < COUNT_MINIMUM:
        return COUNT_NOT_RUN
    if expected_test >= COUNT_TEST_REPORTABLE and expected_val >= COUNT_VAL_REPORTABLE:
        return COUNT_REPORTABLE
    return COUNT_LOW


def cluster_status(top1_share: float, n_fp_groups: int) -> str:
    """Cluster rule for one seed: :data:`CLUSTER_LIMITED` if one
    group holds more than 25% of the test false positives or fewer than 30
    groups contribute (a cell with no false positive is therefore
    cluster-limited); else :data:`CLUSTER_OK`."""
    n_fp_groups = _check_int(n_fp_groups, "n_fp_groups", 0)
    if n_fp_groups < CLUSTER_MIN_GROUPS:
        return CLUSTER_LIMITED
    top1_share = float(top1_share)
    if math.isnan(top1_share) or not 0.0 <= top1_share <= 1.0:
        raise ValueError(f"top1_share must lie in [0, 1], got {top1_share!r}")
    if top1_share > CLUSTER_MAX_TOP_SHARE:
        return CLUSTER_LIMITED
    return CLUSTER_OK


_COUNT_ORDER = (COUNT_REPORTABLE, COUNT_LOW, COUNT_NOT_RUN)      # best to worst
_CLUSTER_ORDER = (CLUSTER_OK, CLUSTER_LIMITED)                   # best to worst


def _worst(statuses: Sequence[str], order: tuple[str, ...], what: str) -> str:
    statuses = list(statuses)
    if not statuses:
        raise ValueError(f"no {what} status")
    for status in statuses:
        if status not in order:
            raise ValueError(f"unknown {what} status {status!r}")
    return max(statuses, key=order.index)


def worst_count_status(statuses: Sequence[str]) -> str:
    """A cell's count status is the worst over its seeds (not run, then low
    precision, then reportable)."""
    return _worst(statuses, _COUNT_ORDER, "count")


def worst_cluster_status(statuses: Sequence[str]) -> str:
    """A cell's cluster status is the worst over its seeds."""
    return _worst(statuses, _CLUSTER_ORDER, "cluster")


def ratio_to_bloom(total_bits: float, n: int, eps: float) -> float:
    """``total_bits / F(n, eps)`` with these conventions: 0.0 when
    ``eps == 0`` (the optimistic ratio of a cell that cannot be classed
    "loses"); ``inf`` when ``eps >= 1``; otherwise the ratio to
    ``lbf.bloom.charged_bits(n, eps)``.

    Raises:
        ValueError: ``eps`` negative or NaN.
    """
    eps = _check_eps(eps)
    if eps == 0.0:
        return 0.0
    if eps >= 1.0:
        return float("inf")
    return float(total_bits) / bloom.charged_bits(n, eps)


def reference_total_bits(model_bits: int, n_b: int, backup_fpr: float, c: float) -> float:
    """T_c: ``model_bits + c * n_b * log2(1 / backup_fpr)`` (the
    backup costed with the constant ``c`` at the built filter's tau and B; no
    header). Equals ``model_bits`` when ``n_b == 0``."""
    n_b = _check_int(n_b, "n_b", 0)
    if n_b == 0:
        return float(model_bits)
    return float(model_bits) + bloom.reference_bits(n_b, backup_fpr, c)


def ratio_to_reference(total_bits_c: float, n: int, eps: float, c: float) -> float:
    """``total_bits_c / (c * n * log2(1 / eps))`` with the same conventions at
    ``eps == 0`` (0.0) and ``eps >= 1`` (``inf``).

    Raises:
        ValueError: ``eps`` negative or NaN, or ``n < 1``.
    """
    eps = _check_eps(eps)
    n = _check_int(n, "n", 1)
    if eps == 0.0:
        return 0.0
    if eps >= 1.0:
        return float("inf")
    return float(total_bits_c) / bloom.reference_bits(n, eps, c)


def structural_break_even(model_bits: int, total_bits: int, baseline_bits: int, n: int) -> float:
    """Structural break-even n*: with ``g = (total_bits - model_bits) / n`` and
    ``b = baseline_bits / n``, ``model_bits / (b - g)`` if ``b > g``, else
    ``inf`` (meaning "none")."""
    n = _check_int(n, "n", 1)
    g = (total_bits - model_bits) / n
    b = baseline_bits / n
    if b > g:
        return model_bits / (b - g)
    return float("inf")


def size_condition(
    model_bits: int,
    n: int,
    fn: float,
    fp_model: float,
    backup_bits_per_key: float,
) -> tuple[float, float, bool]:
    """The per-cell size condition.

    With ``alpha = ALPHA`` and a backup filter of ``b_B`` bits per stored key,
    the learned filter is smaller than a Bloom filter of equal FPR iff
    ``M/n + Fn*b_B < log_alpha(Fp + (1 - Fp) * alpha**b_B)``.

    Returns:
        ``(lhs, rhs, lhs < rhs)``; ``(nan, nan, False)`` when
        ``backup_bits_per_key`` is NaN (no key in the backup filter).
    """
    n = _check_int(n, "n", 1)
    b_b = float(backup_bits_per_key)
    if math.isnan(b_b):
        return float("nan"), float("nan"), False
    fn = float(fn)
    fp_model = float(fp_model)
    if not 0.0 <= fn <= 1.0 or not 0.0 <= fp_model <= 1.0 or b_b < 0.0:
        raise ValueError("fn and fp_model are rates in [0, 1]; bits per key are >= 0")
    lhs = model_bits / n + fn * b_b
    inner = fp_model + (1.0 - fp_model) * ALPHA ** b_b
    # log_alpha(0) is +inf (alpha < 1): an FPR of zero needs unbounded bits.
    rhs = float("inf") if inner <= 0.0 else math.log(inner) / math.log(ALPHA)
    return lhs, rhs, lhs < rhs


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolScores:
    """Scores and hash digests of a set of canonical strings, same order.

    Attributes:
        scores: ``float32[N]`` from the evaluation stage.
        digests: ``uint64[N, 2]`` = ``hash_digests(strings, run seed)``.
    """

    scores: np.ndarray
    digests: np.ndarray


@dataclass(frozen=True)
class TestPool:
    """The held-out test non-keys of one (dataset, seed) with what the cluster
    interval needs.

    Attributes:
        scores, digests: as :class:`PoolScores`.
        group_local: ``int32[N]`` local group index of each item
            (``lbf.stats.index_pool_groups``).
        group_sizes: ``int64[G]``.
        boot_counts: ``uint8[R, G]`` (``lbf.stats.bootstrap_counts``).
        boot_denominators: ``int64[R]``.
    """

    __test__ = False  # not a pytest test class

    scores: np.ndarray
    digests: np.ndarray
    group_local: np.ndarray
    group_sizes: np.ndarray
    boot_counts: np.ndarray
    boot_denominators: np.ndarray


@dataclass(frozen=True)
class CellInputs:
    """Everything one cell (dataset, n, seed, model, precision, target) is
    evaluated from. Arrays only: no file, model or string is read.

    Attributes:
        n: number of keys.
        seed: the run seed (Bloom hash seed).
        target: target FPR.
        delta: guard band.
        model_bits: M of the model file the scores came from.
        keys: build scores and digests of the n keys.
        val: validation non-keys.
        test: test non-keys.
        random_digests: ``uint64[Q, 2]`` digests of random strings for the
            baseline self-check (``lbf.bloom.random_query_digests``).
        uninserted: the sample of key-source strings outside K_n
            (``lbf.data.uninserted_indices`` with :data:`N_UNINSERTED`), or
            ``None`` when it is empty or not applicable.
        w: in-window non-keys of the timestamp toy, or ``None``.
        fp_budget: sensitivity variant of the selection, or ``None``.
    """

    n: int
    seed: int
    target: Fraction
    delta: float
    model_bits: int
    keys: PoolScores
    val: PoolScores
    test: TestPool
    random_digests: np.ndarray
    uninserted: PoolScores | None = None
    w: PoolScores | None = None
    fp_budget: FpBudgetFn | None = None


@dataclass(frozen=True)
class CellResult:
    """Outcome of :func:`evaluate_cell`.

    Attributes:
        status: :data:`STATUS_OK`, :data:`STATUS_INFEASIBLE` or
            :data:`STATUS_NOT_RUN`.
        selection: the chosen threshold; ``None`` unless status is ok.
        backup: the built backup filter; ``None`` unless status is ok.
        baseline_target: plain filter built at ``S(n, target)``; ``None`` when
            status is not run.
        baseline_hat: plain filter built at ``S(n, eps_hat)``; ``None`` when
            status is not ok or ``eps_hat`` is 0 or 1 (no filter can be sized;
            ``rho`` is then undefined, respectively ``inf``).
        metrics: one value per key of :data:`CELL_METRICS`; ``None`` where a
            quantity is undefined for the cell.
    """

    status: str
    selection: Selection | None
    backup: BloomFilter | None
    baseline_target: BloomFilter | None
    baseline_hat: BloomFilter | None
    metrics: Mapping[str, Any] = field(default_factory=dict)


def _check_pool(pool: object, name: str, allow_empty: bool = False) -> int:
    """Validate the scores and digests of a pool; returns its size."""
    scores = _check_scores(getattr(pool, "scores"), f"{name}.scores", allow_empty=allow_empty)
    _check_digests(getattr(pool, "digests"), f"{name}.digests", scores.shape[0])
    return int(scores.shape[0])


def _check_test_pool(test: TestPool) -> int:
    """Validate the group arrays of the test pool against its items."""
    n_test = _check_pool(test, "test")
    local, sizes = test.group_local, test.group_sizes
    if not isinstance(local, np.ndarray) or local.dtype != np.int32 or local.shape != (n_test,):
        raise ValueError("test.group_local must be an int32 array with one entry per item")
    if not isinstance(sizes, np.ndarray) or sizes.dtype != np.int64 or sizes.ndim != 1:
        raise ValueError("test.group_sizes must be a 1-D int64 array")
    n_groups = int(sizes.shape[0])
    if int(local.min()) < 0 or int(local.max()) >= n_groups:
        raise ValueError("test.group_local holds an index outside the pool's groups")
    if not np.array_equal(np.bincount(local, minlength=n_groups), sizes):
        raise ValueError("test.group_sizes disagrees with test.group_local")
    counts, denominators = test.boot_counts, test.boot_denominators
    if (
        not isinstance(counts, np.ndarray)
        or counts.dtype != np.uint8
        or counts.ndim != 2
        or counts.shape[1] != n_groups
    ):
        raise ValueError("test.boot_counts must be a uint8 array of shape (R, G)")
    if (
        not isinstance(denominators, np.ndarray)
        or denominators.dtype != np.int64
        or denominators.shape != (counts.shape[0],)
    ):
        raise ValueError("test.boot_denominators must be an int64 array of length R")
    return n_test


def _measure_baseline(
    prefix: str,
    n: int,
    fpr: float,
    seed: int,
    key_digests: np.ndarray,
    test_digests: np.ndarray,
    random_digests: np.ndarray,
    metrics: dict[str, Any],
) -> BloomFilter:
    """Build a plain filter at ``S(n, fpr)`` with the same code and seed,
    query it with the test non-keys and the random strings, self-check it on
    both query sets and record its ``<prefix>_*`` metrics: the size, the
    analytic rate, and for each query set the false-positive count, the
    measured rate and its Clopper-Pearson interval."""
    flt = bloom.build_filter(key_digests, n, fpr, seed)
    analytic = bloom.analytic_fpr(n, flt.m, flt.k)
    fp_test = int(np.count_nonzero(flt.contains(test_digests)))
    fp_random = int(np.count_nonzero(flt.contains(random_digests)))
    measured = (
        ("test", "the test non-keys", fp_test, int(test_digests.shape[0])),
        ("random", "the random strings", fp_random, int(random_digests.shape[0])),
    )
    for _tag, what, fp, n_queries in measured:
        if not baseline_selfcheck(fp, n_queries, analytic, n):
            raise lbf.BaselineCheckError(
                f"baseline sized S({n}, {fpr!r}) = (m={flt.m}, k={flt.k}) has "
                f"{fp} false positives among {n_queries} of {what}; "
                f"its analytic FPR is {analytic!r}"
            )
    file_bytes = flt.to_bytes()
    if 8 * len(file_bytes) != flt.file_bits:
        raise lbf.SizeAssertionError(
            f"baseline file has {len(file_bytes)} bytes but {flt.file_bits} charged bits"
        )
    metrics[f"{prefix}_k"] = int(flt.k)
    metrics[f"{prefix}_m"] = int(flt.m)
    metrics[f"{prefix}_bits"] = int(flt.file_bits)
    metrics[f"{prefix}_fpr_analytic"] = float(analytic)
    for tag, _what, fp, n_queries in measured:
        cp_lo, cp_hi = stats.clopper_pearson(fp, n_queries)
        metrics[f"{prefix}_fp_{tag}"] = fp
        metrics[f"{prefix}_fpr_{tag}"] = fp / n_queries
        metrics[f"{prefix}_{tag}_cp_lo"] = cp_lo
        metrics[f"{prefix}_{tag}_cp_hi"] = cp_hi
    metrics[f"{prefix}_sha256"] = hashlib.sha256(file_bytes).hexdigest()
    return flt


def evaluate_cell(inputs: CellInputs) -> CellResult:
    """Select, build and measure one cell.

    Order of work:

    1. Count rule on ``(len(test), len(val), target)``. If "not run", return
       status not run with only the status metrics filled.
    2. Baseline at ``S(n, target)``: built with the same code and seed from the
       key digests, queried with the test non-keys and the random strings,
       self-checked on both query sets.
    3. :func:`select_threshold` on keys and validation non-keys. If no
       candidate is feasible, return status infeasible (baseline metrics
       filled).
    4. :func:`build_backup`; every key must be answered "present" by
       :func:`query_arrays` on the build arrays.
    5. Validation and test non-keys queried end to end; model part and backup
       part counted separately; ``eps_hat = false positives / N_test``.
    6. Cluster-bootstrap interval, Clopper-Pearson interval, reported interval,
       target-attained flag, group shares, cluster status.
    7. If ``0 < eps_hat < 1``: baseline at ``S(n, eps_hat)``, queried and
       self-checked like the first.
    8. Ratios (``rho`` against the built matched baseline's file bits; plus and
       minus versions against ``F(n, eps_hi)`` and ``F(n, eps_lo)``; the
       fuse-class and information-bound versions; the backup-only ratio),
       structural break-even, the size condition, the per-seed verdict inputs
       ``seed_win = rho_plus < 1`` and ``seed_lose = rho_minus > 1``.
    9. Optional query sets: the un-inserted sample and W are queried end to
       end and counted.

    Point ratios at ``eps_hat == 0`` (``rho``, ``rho_fuse``, ``rho_info``,
    ``backup_only``) are undefined (``None``); their minus versions are 0 and
    their plus versions exist because ``eps_hi > 0``. At ``eps_hat == 1`` the
    point ratios are ``inf``. ``bloom_bits_per_key`` and ``n_star`` need the
    built matched baseline and are ``None`` without it. The size-condition
    metrics are ``None`` when no key is in the backup filter.

    Raises:
        lbf.BaselineCheckError: a built baseline fails the self-check (halt
            condition; raised before any result is returned).
        lbf.FalseNegativeError: a key is answered "absent" in step 4.
        lbf.SizeAssertionError: ``total_bits`` differs from
            ``model_bits + backup.file_bits``, or a filter's charged bits
            differ from 8 x its serialised bytes.
        ValueError: inconsistent array shapes.
    """
    n = _check_int(inputs.n, "n", 1)
    seed = inputs.seed
    target = _check_target(inputs.target)
    delta = _check_delta(inputs.delta)
    model_bits = _check_int(inputs.model_bits, "model_bits", 0)
    if _check_pool(inputs.keys, "keys") != n:
        raise ValueError(f"the cell has n = {n} keys but {inputs.keys.scores.shape[0]} key scores")
    n_val = _check_pool(inputs.val, "val")
    n_test = _check_test_pool(inputs.test)
    random_digests = inputs.random_digests
    if not isinstance(random_digests, np.ndarray):
        raise ValueError("random_digests must be a uint64 array of shape (Q, 2)")
    n_random = int(random_digests.shape[0]) if random_digests.ndim else 0
    _check_digests(random_digests, "random_digests", n_random)
    if n_random < 1:
        raise ValueError("the baseline self-check needs at least one random query")
    extra_sizes = {}
    for name in ("uninserted", "w"):
        pool = getattr(inputs, name)
        if pool is not None:
            extra_sizes[name] = _check_pool(pool, name, allow_empty=True)

    keys, val, test = inputs.keys, inputs.val, inputs.test
    metrics: dict[str, Any] = dict.fromkeys(CELL_METRICS)

    # 1. Count rule.
    counts = count_status(n_test, n_val, target)
    metrics["count_status"] = counts
    if counts == COUNT_NOT_RUN:
        metrics["status"] = STATUS_NOT_RUN
        return CellResult(STATUS_NOT_RUN, None, None, None, None, metrics)

    # 2. Baseline at S(n, target).
    base_target = _measure_baseline(
        "base_target", n, float(target), seed, keys.digests, test.digests, random_digests, metrics
    )
    metrics["n_random"] = n_random
    metrics["selfcheck"] = "pass"

    # 3. Threshold from keys and validation non-keys only.
    try:
        selection = select_threshold(
            keys.scores, val.scores, target, model_bits, delta, inputs.fp_budget
        )
    except NoFeasibleThreshold:
        metrics["status"] = STATUS_INFEASIBLE
        return CellResult(STATUS_INFEASIBLE, None, None, base_target, None, metrics)

    # 4. Backup filter from the model's actual false negatives.
    backup = build_backup(keys.digests, keys.scores, selection, seed)
    key_present, _ = query_arrays(keys.scores, keys.digests, backup)
    n_absent = int(np.count_nonzero(~key_present))
    if n_absent:
        raise lbf.FalseNegativeError(
            f"{n_absent} of {n} keys are answered 'absent' by the built filter "
            f"(tau {backup.tau!r}, delta {backup.delta!r}, n_b {selection.n_b})"
        )
    backup_bytes = backup.to_bytes()
    total_bits = selection.total_bits
    if total_bits != model_bits + backup.file_bits or backup.file_bits != 8 * len(backup_bytes):
        raise lbf.SizeAssertionError(
            f"charged T = {total_bits} bits; model {model_bits} bits, filter file "
            f"{len(backup_bytes)} bytes ({backup.file_bits} charged bits)"
        )
    filter_bits = 8 * len(backup_bytes)

    # 5. Non-keys end to end.
    val_present, val_by_model = query_arrays(val.scores, val.digests, backup)
    test_present, test_by_model = query_arrays(test.scores, test.digests, backup)
    val_fp_model = int(np.count_nonzero(val_by_model))
    val_fp_backup = int(np.count_nonzero(val_present)) - val_fp_model
    test_fp_model = int(np.count_nonzero(test_by_model))
    test_fp = int(np.count_nonzero(test_present))
    test_fp_backup = test_fp - test_fp_model
    if val_fp_model != selection.fp_count:
        raise lbf.LBFError(
            f"the selection counted {selection.fp_count} validation non-keys above tau, "
            f"the query path {val_fp_model}"
        )
    eps_hat = test_fp / n_test

    # 6. Intervals and concentration over groups.
    fp_groups, fp_counts = np.unique(test.group_local[test_present], return_counts=True)
    fp_counts = fp_counts.astype(np.int64)
    boot_lo, boot_hi = stats.cluster_interval(
        fp_groups, fp_counts, test.boot_counts, test.boot_denominators
    )
    cp_lo, cp_hi = stats.clopper_pearson(test_fp, n_test)
    eps_lo, eps_hi = stats.reported_interval((boot_lo, boot_hi), (cp_lo, cp_hi))
    top1, top5, n_fp_groups = stats.group_shares(fp_counts)
    clusters = cluster_status(top1, n_fp_groups)

    # 7. Matched baseline at S(n, eps_hat).
    base_hat = None
    if 0.0 < eps_hat < 1.0:
        base_hat = _measure_baseline(
            "base_hat", n, eps_hat, seed, keys.digests, test.digests, random_digests, metrics
        )

    # 8. Ratios.
    def point_ratio(ratio_if_built: Callable[[], float]) -> float | None:
        if eps_hat == 0.0:
            return None
        if base_hat is None:      # eps_hat == 1: no filter can be sized
            return float("inf")
        return ratio_if_built()

    backup_part = total_bits - model_bits
    rho_plus = ratio_to_bloom(total_bits, n, eps_hi)
    rho_minus = ratio_to_bloom(total_bits, n, eps_lo)
    reference: dict[str, tuple[float, float | None, float, float]] = {}
    for label, c in (("fuse", bloom.C_FUSE), ("info", bloom.C_INFO)):
        total_c = reference_total_bits(model_bits, selection.n_b, selection.backup_fpr, c)
        reference[label] = (
            total_c,
            None if eps_hat == 0.0 else ratio_to_reference(total_c, n, eps_hat, c),
            ratio_to_reference(total_c, n, eps_hi, c),
            ratio_to_reference(total_c, n, eps_lo, c),
        )
    if selection.n_b > 0:
        cond_lhs, cond_rhs, cond_holds = size_condition(
            model_bits, n, selection.fn, test_fp_model / n_test, backup.m / selection.n_b
        )
    else:
        cond_lhs = cond_rhs = cond_holds = None

    metrics.update({
        "status": STATUS_OK,
        "cluster_status": clusters,
        "tau": float(backup.tau),
        "delta": float(backup.delta),
        "fp_val": float(selection.fp_val),
        "backup_fpr": float(selection.backup_fpr),
        "n_b": int(selection.n_b),
        "fn": float(selection.fn),
        "backup_k": int(backup.k),
        "backup_m": int(backup.m),
        "filter_bits": int(filter_bits),
        "filter_sha256": hashlib.sha256(backup_bytes).hexdigest(),
        "total_bits": int(total_bits),
        "val_fp_model": val_fp_model,
        "val_fp_backup": val_fp_backup,
        "test_fp_model": test_fp_model,
        "test_fp_backup": test_fp_backup,
        "eps_hat": eps_hat,
        "eps_boot_lo": boot_lo,
        "eps_boot_hi": boot_hi,
        "eps_cp_lo": cp_lo,
        "eps_cp_hi": cp_hi,
        "eps_lo": eps_lo,
        "eps_hi": eps_hi,
        "target_attained": bool(Fraction(eps_lo) <= target <= Fraction(eps_hi)),
        "fp_top1_share": None if n_fp_groups == 0 else top1,
        "fp_top5_share": None if n_fp_groups == 0 else top5,
        "fp_groups": n_fp_groups,
        "rho": point_ratio(lambda: total_bits / base_hat.file_bits),
        "rho_plus": rho_plus,
        "rho_minus": rho_minus,
        "rho_target": total_bits / base_target.file_bits,
        "total_bits_fuse": reference["fuse"][0],
        "rho_fuse": reference["fuse"][1],
        "rho_fuse_plus": reference["fuse"][2],
        "rho_fuse_minus": reference["fuse"][3],
        "total_bits_info": reference["info"][0],
        "rho_info": reference["info"][1],
        "rho_info_plus": reference["info"][2],
        "rho_info_minus": reference["info"][3],
        "backup_only": point_ratio(lambda: backup_part / base_hat.file_bits),
        "backup_only_plus": ratio_to_bloom(backup_part, n, eps_hi),
        "backup_only_minus": ratio_to_bloom(backup_part, n, eps_lo),
        "backup_bits_per_key": backup_part / n,
        "bloom_bits_per_key": None if base_hat is None else base_hat.file_bits / n,
        "n_star": (
            None if base_hat is None
            else structural_break_even(model_bits, total_bits, base_hat.file_bits, n)
        ),
        "cond_lhs": cond_lhs,
        "cond_rhs": cond_rhs,
        "cond_holds": cond_holds,
        "seed_win": bool(rho_plus < 1.0),
        "seed_lose": bool(rho_minus > 1.0),
    })

    # 9. Optional query sets.
    for name in ("uninserted", "w"):
        pool = getattr(inputs, name)
        if pool is None:
            continue
        present, _ = query_arrays(pool.scores, pool.digests, backup)
        metrics[f"{name}_n"] = extra_sizes[name]
        metrics[f"{name}_present"] = int(np.count_nonzero(present))

    return CellResult(STATUS_OK, selection, backup, base_target, base_hat, metrics)


# ---------------------------------------------------------------------------
# Verdicts, families, break-even
# ---------------------------------------------------------------------------


def verdict(
    rho_plus: Sequence[float],
    rho_minus: Sequence[float],
    assessable: Sequence[bool],
    budget_limited: bool = False,
) -> str:
    """Verdict of a cell from its per-seed ratios against one named baseline.

    :data:`VERDICT_NOT_ASSESSED` unless every seed is assessable (status ok,
    reportable, not cluster-limited). Otherwise :data:`VERDICT_WINS` iff
    ``rho_plus < 1`` in every seed; :data:`VERDICT_LOSES` iff
    ``rho_minus > 1`` in every seed (:data:`VERDICT_LOSES_BUDGET` if
    ``budget_limited``); otherwise :data:`VERDICT_INCONCLUSIVE`.

    The ratios of a seed that is not assessable are not read (they may be
    ``None``).

    Raises:
        ValueError: empty or unequal-length inputs; a missing or NaN ratio in
            a cell whose seeds are all assessable; ``rho_plus < rho_minus`` in
            a seed (the conservative ratio cannot be the smaller one).
    """
    rho_plus = list(rho_plus)
    rho_minus = list(rho_minus)
    assessable = list(assessable)
    if not rho_plus or not (len(rho_plus) == len(rho_minus) == len(assessable)):
        raise ValueError("verdict needs one (rho_plus, rho_minus, assessable) triple per seed")
    if not all(bool(flag) for flag in assessable):
        return VERDICT_NOT_ASSESSED
    plus: list[float] = []
    minus: list[float] = []
    for p, m in zip(rho_plus, rho_minus):
        if p is None or m is None:
            raise ValueError("an assessable seed has no ratio")
        p, m = float(p), float(m)
        if math.isnan(p) or math.isnan(m):
            raise ValueError("an assessable seed has a NaN ratio")
        if p < m * (1.0 - 1e-9):
            raise ValueError(f"rho_plus {p!r} is below rho_minus {m!r}")
        plus.append(p)
        minus.append(m)
    if all(p < 1.0 for p in plus):
        return VERDICT_WINS
    if all(m > 1.0 for m in minus):
        return VERDICT_LOSES_BUDGET if budget_limited else VERDICT_LOSES
    return VERDICT_INCONCLUSIVE


def select_family_config(candidates: Mapping[str, tuple[int, int]]) -> str:
    """Family selection for one (dataset, n, target, seed): among the family's
    configurations run at the cell, the one with the smallest validation-side
    T; ties go to the smaller M, then to the configuration name in byte order.

    Args:
        candidates: configuration name -> ``(total_bits, model_bits)``; only
            configurations whose status is ok.

    Raises:
        ValueError: empty mapping.
    """
    if not candidates:
        raise ValueError("no configuration to select from")
    return min(
        candidates,
        key=lambda name: (candidates[name][0], candidates[name][1], name.encode("utf-8")),
    )


@dataclass(frozen=True)
class BreakEven:
    """Break-even key count of one (dataset, family, target, baseline).

    Attributes:
        monotone: False for a non-monotone verdict pattern (then no bracket).
        lower: lower end as text: the largest n classed "loses"; ``"< <n_min>"``
            when no cell loses and n_min wins; ``"unresolved below <first
            win>"`` when no cell loses and n_min does not win; ``"unresolved"``
            when no cell loses and none wins; empty if not monotone.
        upper: upper end as text: the smallest n classed "wins";
            ``"> <n_max>"`` when no cell wins and n_max loses; ``"unresolved
            above <last loss>"`` when no cell wins and n_max does not lose;
            ``"unresolved"`` when none wins and none loses; empty if not
            monotone.
        lower_n, upper_n: the bracketing grid points when they exist.
        unresolved: key counts between the ends that are inconclusive or not
            assessed, and every "loses (budget-limited)" cell, ascending.
        pattern: the verdicts in increasing n, joined by ``" | "``.
    """

    monotone: bool
    lower: str
    upper: str
    lower_n: int | None
    upper_n: int | None
    unresolved: tuple[int, ...]
    pattern: str


_VERDICTS = (
    VERDICT_WINS, VERDICT_LOSES, VERDICT_LOSES_BUDGET, VERDICT_INCONCLUSIVE, VERDICT_NOT_ASSESSED,
)


def break_even(ns: Sequence[int], verdicts: Sequence[str]) -> BreakEven:
    """Break-even bracket from the verdicts of a key-count sweep.

    "loses (budget-limited)" cells are set aside before the pattern is read:
    they set no bracket end and cannot make a pattern non-monotone. The
    remaining pattern is monotone iff, in increasing n, it is a run of
    "loses", then a run of "inconclusive" or "not assessed", then a run of
    "wins" (any run may be empty). A cell that is merely not a win is never
    used as evidence that the learned filter is larger there.

    ``n_min`` and ``n_max`` are the first and last key counts of the sweep as
    given; a budget-limited cell there neither wins nor loses. A non-monotone
    pattern lists only its budget-limited cells as unresolved.

    Raises:
        ValueError: fewer than three key counts, unsorted or duplicate key
            counts, unequal lengths or an unknown verdict.
    """
    ns = [_check_int(n, "key count", 1) for n in ns]
    verdicts = list(verdicts)
    if len(ns) != len(verdicts):
        raise ValueError(f"{len(ns)} key counts but {len(verdicts)} verdicts")
    if len(ns) < 3:
        raise ValueError("a break-even needs at least three key counts")
    if any(later <= earlier for earlier, later in zip(ns, ns[1:])):
        raise ValueError("key counts must be strictly increasing")
    for v in verdicts:
        if v not in _VERDICTS:
            raise ValueError(f"unknown verdict {v!r}")
    pattern = " | ".join(verdicts)

    set_aside = [n for n, v in zip(ns, verdicts) if v == VERDICT_LOSES_BUDGET]
    read = [(n, v) for n, v in zip(ns, verdicts) if v != VERDICT_LOSES_BUDGET]
    # Monotone: "loses"*, then ("inconclusive" | "not assessed")*, then "wins"*.
    phase_of = {
        VERDICT_LOSES: 0, VERDICT_INCONCLUSIVE: 1, VERDICT_NOT_ASSESSED: 1, VERDICT_WINS: 2,
    }
    phases = [phase_of[v] for _, v in read]
    if any(later < earlier for earlier, later in zip(phases, phases[1:])):
        return BreakEven(
            monotone=False, lower="", upper="", lower_n=None, upper_n=None,
            unresolved=tuple(set_aside), pattern=pattern,
        )

    losses = [n for n, v in read if v == VERDICT_LOSES]
    wins = [n for n, v in read if v == VERDICT_WINS]
    middle = [n for n, v in read if phase_of[v] == 1]
    n_min, n_max = ns[0], ns[-1]
    lower_n = max(losses) if losses else None
    upper_n = min(wins) if wins else None

    if lower_n is not None:
        lower = str(lower_n)
    elif upper_n is None:
        lower = "unresolved"
    elif verdicts[0] == VERDICT_WINS:
        lower = f"< {n_min}"
    else:
        lower = f"unresolved below {upper_n}"

    if upper_n is not None:
        upper = str(upper_n)
    elif lower_n is None:
        upper = "unresolved"
    elif verdicts[-1] == VERDICT_LOSES:
        upper = f"> {n_max}"
    else:
        upper = f"unresolved above {lower_n}"

    return BreakEven(
        monotone=True, lower=lower, upper=upper, lower_n=lower_n, upper_n=upper_n,
        unresolved=tuple(sorted(middle + set_aside)), pattern=pattern,
    )
