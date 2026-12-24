"""Intervals and resampling for measured false-positive rates.

Cluster bootstrap over groups, Clopper-Pearson, the reported interval and
seed summaries. Pure numpy/scipy; no model, filter or file is touched here.

Group indices in this module are *local* to a pool: dense integers
``0..G-1`` produced by :func:`index_pool_groups`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

#: Number of bootstrap resamples of a pool's groups.
N_RESAMPLES = 2000
#: Two-sided confidence level of every interval.
LEVEL = 0.95

# Upper bound on the int64 temporary a blocked product may allocate, in
# elements (64 MB). The resampling counts are held as uint8 because the int64
# form of a large pool would not fit in memory; products are therefore formed
# block by block.
_BLOCK_ELEMENTS = 1 << 23


def _check_level(level: float) -> float:
    level = float(level)
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be strictly between 0 and 1, got {level!r}")
    return level


def _as_index(value: object, name: str) -> int:
    """An integer argument as a Python int; rejects bool, float and others."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def clopper_pearson(k: int, n: int, level: float = LEVEL) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided binomial interval for ``k`` successes
    in ``n`` trials.

    With ``a = 1 - level``: ``lo = Beta.ppf(a/2, k, n-k+1)`` (0.0 when
    ``k == 0``), ``hi = Beta.ppf(1-a/2, k+1, n-k)`` (1.0 when ``k == n``).

    Raises:
        ValueError: ``n < 1``, ``k`` outside ``[0, n]`` or ``level`` outside
            (0, 1).
    """
    from scipy.stats import beta

    level = _check_level(level)
    k = _as_index(k, "k")
    n = _as_index(n, "n")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0 <= k <= n:
        raise ValueError(f"k must lie in [0, {n}], got {k}")
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a / 2.0, k + 1, n - k))
    return lo, hi


def binomial_sd(p: float, n: int) -> float:
    """Standard deviation of a binomial proportion: ``sqrt(p * (1 - p) / n)``.

    Raises:
        ValueError: ``n < 1`` or ``p`` outside [0, 1].
    """
    p = float(p)
    n = _as_index(n, "n")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p!r}")
    return math.sqrt(p * (1.0 - p) / n)


def index_pool_groups(group_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local group indices of the items of one pool.

    Args:
        group_ids: integer array ``[N]``, the dataset-wide group id of each
            item of the pool.

    Returns:
        ``(local, sizes, ids)``: ``local`` is ``int32[N]``, the index of each
        item's group among the pool's distinct group ids in ascending order;
        ``sizes`` is ``int64[G]``, the number of items per local group;
        ``ids`` is ``int64[G]``, the dataset-wide id of each local group.

    Raises:
        ValueError: not a 1-D integer array.
    """
    group_ids = np.asarray(group_ids)
    if group_ids.ndim != 1 or group_ids.dtype.kind not in "iu":
        raise ValueError("group_ids must be a 1-D integer array")
    ids, local, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
    if ids.size > np.iinfo(np.int32).max:
        raise ValueError("too many groups for int32 local indices")
    return (
        local.reshape(-1).astype(np.int32),
        sizes.astype(np.int64),
        ids.astype(np.int64),
    )


def _counts_to_uint8(row_counts: np.ndarray) -> np.ndarray:
    """One resample's counts as uint8; a count above 255 is an error, never a
    wrap-around."""
    if row_counts.size and int(row_counts.max()) > 255:
        raise OverflowError(
            f"a group was drawn {int(row_counts.max())} times in one resample; "
            "counts are stored as uint8"
        )
    return row_counts.astype(np.uint8)


def bootstrap_counts(n_groups: int, seed: int, n_resamples: int = N_RESAMPLES) -> np.ndarray:
    """Group resampling counts, drawn once per (dataset, seed, pool) and reused
    for every cell.

    Definition (fixed): with
    ``rng = numpy.random.Generator(numpy.random.PCG64(seed))``, for each
    resample ``r`` in order, ``draw = rng.integers(0, n_groups, size=n_groups)``
    and ``counts[r] = bincount(draw, minlength=n_groups)``.

    Args:
        n_groups: number of groups G of the pool, ``>= 1``.
        seed: the caller passes ``derive_seed(run_seed, "boot-test")`` (or
            ``"boot-val"``).
        n_resamples: number of resamples R.

    Returns:
        ``uint8[R, G]``; every row sums to G.

    Raises:
        OverflowError: a count exceeds 255.
        ValueError: ``n_groups < 1`` or ``n_resamples < 1``.
    """
    n_groups = _as_index(n_groups, "n_groups")
    n_resamples = _as_index(n_resamples, "n_resamples")
    if n_groups < 1:
        raise ValueError(f"n_groups must be at least 1, got {n_groups}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = np.empty((n_resamples, n_groups), dtype=np.uint8)
    for r in range(n_resamples):
        draw = rng.integers(0, n_groups, size=n_groups)
        counts[r] = _counts_to_uint8(np.bincount(draw, minlength=n_groups))
    return counts


def _check_counts(counts: np.ndarray) -> np.ndarray:
    if not isinstance(counts, np.ndarray) or counts.ndim != 2 or counts.dtype != np.uint8:
        raise ValueError("counts must be a uint8 array of shape (R, G)")
    return counts


def bootstrap_denominators(counts: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
    """Number of items in each resample: ``counts @ group_sizes``.

    Args:
        counts: ``uint8[R, G]`` from :func:`bootstrap_counts`.
        group_sizes: ``int64[G]``.

    Returns:
        ``int64[R]``.

    Raises:
        ValueError: wrong dtypes or shapes, or a negative group size.
    """
    counts = _check_counts(counts)
    if (
        not isinstance(group_sizes, np.ndarray)
        or group_sizes.ndim != 1
        or group_sizes.dtype != np.int64
    ):
        raise ValueError("group_sizes must be a 1-D int64 array")
    n_resamples, n_groups = counts.shape
    if group_sizes.shape[0] != n_groups:
        raise ValueError(
            f"group_sizes has {group_sizes.shape[0]} entries for {n_groups} groups"
        )
    if n_groups and int(group_sizes.min()) < 0:
        raise ValueError("negative group size")
    out = np.zeros(n_resamples, dtype=np.int64)
    rows_per_block = max(1, _BLOCK_ELEMENTS // max(1, n_groups))
    for start in range(0, n_resamples, rows_per_block):
        block = counts[start:start + rows_per_block].astype(np.int64)
        out[start:start + rows_per_block] = block @ group_sizes
    return out


def bootstrap_rates(
    fp_groups: np.ndarray,
    fp_counts: np.ndarray,
    counts: np.ndarray,
    denominators: np.ndarray,
) -> np.ndarray:
    """False-positive rate of each resample; only the groups that hold a false
    positive are touched.

    Args:
        fp_groups: ``int[F]`` distinct local indices of the groups with at
            least one false positive.
        fp_counts: ``int64[F]`` false positives in each of those groups.
        counts: ``uint8[R, G]`` resampling counts.
        denominators: ``int64[R]`` from :func:`bootstrap_denominators`.

    Returns:
        ``float64[R]``: ``(counts[:, fp_groups] @ fp_counts) / denominators``.
        All zeros when ``F == 0``.

    Raises:
        ValueError: duplicate or out-of-range group indices, or mismatched
            shapes; also wrong dtypes, a negative count or a denominator that
            is not positive.
    """
    counts = _check_counts(counts)
    n_resamples, n_groups = counts.shape
    if (
        not isinstance(denominators, np.ndarray)
        or denominators.ndim != 1
        or denominators.dtype != np.int64
    ):
        raise ValueError("denominators must be a 1-D int64 array")
    if denominators.shape[0] != n_resamples:
        raise ValueError(
            f"denominators has {denominators.shape[0]} entries for {n_resamples} resamples"
        )
    if n_resamples and int(denominators.min()) <= 0:
        raise ValueError("a resample has no items (denominator not positive)")
    fp_groups = np.asarray(fp_groups)
    fp_counts = np.asarray(fp_counts)
    if fp_groups.ndim != 1 or (fp_groups.size and fp_groups.dtype.kind not in "iu"):
        raise ValueError("fp_groups must be a 1-D integer array")
    if fp_counts.ndim != 1 or (fp_counts.size and fp_counts.dtype != np.int64):
        raise ValueError("fp_counts must be a 1-D int64 array")
    if fp_groups.shape[0] != fp_counts.shape[0]:
        raise ValueError(
            f"fp_groups has {fp_groups.shape[0]} entries, fp_counts {fp_counts.shape[0]}"
        )
    n_fp = fp_groups.shape[0]
    if n_fp == 0:
        return np.zeros(n_resamples, dtype=np.float64)
    fp_groups = fp_groups.astype(np.int64)
    fp_counts = fp_counts.astype(np.int64)
    if int(fp_groups.min()) < 0 or int(fp_groups.max()) >= n_groups:
        raise ValueError("a group index is outside the pool's groups")
    if np.unique(fp_groups).size != n_fp:
        raise ValueError("duplicate group indices")
    if int(fp_counts.min()) < 0:
        raise ValueError("negative false-positive count")
    # Integer sums are exact, so the order of the groups does not matter;
    # ascending index order keeps reads of a memory-mapped array sequential.
    order = np.argsort(fp_groups, kind="stable")
    fp_groups = fp_groups[order]
    fp_counts = fp_counts[order]
    numerators = np.zeros(n_resamples, dtype=np.int64)
    cols_per_block = max(1, _BLOCK_ELEMENTS // max(1, n_resamples))
    for start in range(0, n_fp, cols_per_block):
        cols = fp_groups[start:start + cols_per_block]
        block = np.asarray(counts[:, cols]).astype(np.int64)
        numerators += block @ fp_counts[start:start + cols_per_block]
    return numerators / denominators


def cluster_interval(
    fp_groups: np.ndarray,
    fp_counts: np.ndarray,
    counts: np.ndarray,
    denominators: np.ndarray,
    level: float = LEVEL,
) -> tuple[float, float]:
    """Percentile cluster-bootstrap interval of a false-positive rate: the
    ``(1-level)/2`` and ``1-(1-level)/2`` quantiles of :func:`bootstrap_rates`
    (``numpy.quantile`` with its default linear interpolation)."""
    level = _check_level(level)
    rates = bootstrap_rates(fp_groups, fp_counts, counts, denominators)
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(rates, [a, 1.0 - a])
    return float(lo), float(hi)


def cluster_quantile(
    fp_groups: np.ndarray,
    fp_counts: np.ndarray,
    counts: np.ndarray,
    denominators: np.ndarray,
    q: float,
) -> float:
    """The ``q`` quantile of :func:`bootstrap_rates` (linear interpolation).
    Used by the upper-bound threshold variant with ``q = 0.9``.

    Raises:
        ValueError: ``q`` outside [0, 1].
    """
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must lie in [0, 1], got {q!r}")
    rates = bootstrap_rates(fp_groups, fp_counts, counts, denominators)
    return float(np.quantile(rates, q))


def reported_interval(
    cluster: tuple[float, float],
    exact: tuple[float, float],
) -> tuple[float, float]:
    """The reported interval ``[eps_lo, eps_hi]``: at each end the wider of the
    cluster-bootstrap interval and the Clopper-Pearson interval, i.e.
    ``(min(los), max(his))``. It is therefore never narrower than binomial and
    is defined at zero counts.

    Raises:
        ValueError: an end is NaN, or an interval has its ends reversed.
    """
    c_lo, c_hi = float(cluster[0]), float(cluster[1])
    e_lo, e_hi = float(exact[0]), float(exact[1])
    for value in (c_lo, c_hi, e_lo, e_hi):
        if math.isnan(value):
            raise ValueError("an interval end is NaN")
    if c_lo > c_hi or e_lo > e_hi:
        raise ValueError("an interval has its lower end above its upper end")
    return min(c_lo, e_lo), max(c_hi, e_hi)


def group_shares(fp_counts: np.ndarray) -> tuple[float, float, int]:
    """Concentration of false positives over groups.

    Args:
        fp_counts: ``int64[F]`` false positives per group that has any.

    Returns:
        ``(top1, top5, n_groups)``: the share of all false positives held by
        the largest group, by the five largest groups, and the number of
        groups contributing. ``(nan, nan, 0)`` when there is no false
        positive.

    Raises:
        ValueError: not a 1-D integer array, or an entry below 1 (a group
            without a false positive does not contribute and must not be
            listed).
    """
    fp_counts = np.asarray(fp_counts)
    if fp_counts.ndim != 1 or (fp_counts.size and fp_counts.dtype.kind not in "iu"):
        raise ValueError("fp_counts must be a 1-D integer array")
    if fp_counts.size == 0:
        return float("nan"), float("nan"), 0
    values = fp_counts.astype(np.int64)
    if int(values.min()) < 1:
        raise ValueError("fp_counts lists a group without a false positive")
    total = int(values.sum())
    ordered = np.sort(values)[::-1]
    top1 = int(ordered[0]) / total
    top5 = int(ordered[:5].sum()) / total
    return top1, top5, int(values.size)


def top_group_share(group_sizes: np.ndarray) -> float:
    """Largest group's share of a pool's items: ``max(sizes) / sum(sizes)``.

    Raises:
        ValueError: not a 1-D integer array, an empty pool or a negative size.
    """
    group_sizes = np.asarray(group_sizes)
    if group_sizes.ndim != 1 or group_sizes.dtype.kind not in "iu":
        raise ValueError("group_sizes must be a 1-D integer array")
    if group_sizes.size == 0:
        raise ValueError("no groups")
    values = group_sizes.astype(np.int64)
    if int(values.min()) < 0:
        raise ValueError("negative group size")
    total = int(values.sum())
    if total == 0:
        raise ValueError("the pool has no items")
    return int(values.max()) / total


def mean_log_interval(values: Sequence[float], level: float = LEVEL) -> tuple[float, float, float]:
    """Student-t interval on the mean of ``log(values)`` across seeds
    (descriptive).

    Returns:
        ``(exp(mean), exp(lo), exp(hi))``. With one value the interval is
        ``(nan, nan)``. If a value is infinite the result is
        ``(inf, nan, nan)``.

    Raises:
        ValueError: an empty input or a non-positive value (NaN included).
    """
    from scipy.stats import t as student_t

    level = _check_level(level)
    values = [float(v) for v in values]
    if not values:
        raise ValueError("no values")
    for v in values:
        if not v > 0.0:
            raise ValueError(f"values must be positive, got {v!r}")
    if any(math.isinf(v) for v in values):
        return float("inf"), float("nan"), float("nan")
    logs = np.log(np.asarray(values, dtype=np.float64))
    n = logs.size
    mean = float(logs.mean())
    if n == 1:
        return math.exp(mean), float("nan"), float("nan")
    sd = float(logs.std(ddof=1))
    half = float(student_t.ppf(1.0 - (1.0 - level) / 2.0, n - 1)) * sd / math.sqrt(n)
    return math.exp(mean), math.exp(mean - half), math.exp(mean + half)
