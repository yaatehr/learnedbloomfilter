"""Intervals and resampling (``lbf.stats``).

Every input is generated in the test from a seeded generator; expected values
are closed forms, brute-force recomputations or scipy's own distributions.
"""

import math

import numpy as np
import pytest
from scipy import stats as sps

from lbf import stats


def rng_for(seed):
    return np.random.Generator(np.random.PCG64(seed))


# ---------------------------------------------------------------------------
# Clopper-Pearson and the binomial standard deviation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 7, 100, 12_345])
def test_clopper_pearson_closed_forms_at_the_ends(n):
    lo, hi = stats.clopper_pearson(0, n)
    assert lo == 0.0
    assert hi == pytest.approx(1.0 - 0.025 ** (1.0 / n), rel=1e-10)
    lo, hi = stats.clopper_pearson(n, n)
    assert hi == 1.0
    assert lo == pytest.approx(0.025 ** (1.0 / n), rel=1e-10)


@pytest.mark.parametrize("k, n", [(1, 10), (3, 50), (17, 400), (250, 40_000), (39_990, 40_000)])
@pytest.mark.parametrize("level", [0.95, 0.9])
def test_clopper_pearson_inverts_the_binomial_tails(k, n, level):
    lo, hi = stats.clopper_pearson(k, n, level)
    half = (1.0 - level) / 2.0
    assert 0.0 < lo < k / n < hi < 1.0
    # lo is the p at which P(X >= k) = half; hi the p at which P(X <= k) = half.
    assert sps.binom.sf(k - 1, n, lo) == pytest.approx(half, rel=1e-8)
    assert sps.binom.cdf(k, n, hi) == pytest.approx(half, rel=1e-8)


def test_clopper_pearson_is_defined_at_zero_counts_and_never_degenerate():
    lo, hi = stats.clopper_pearson(0, 1_000_000)
    assert lo == 0.0 and 0.0 < hi < 1e-5


@pytest.mark.parametrize("k, n, level", [
    (0, 0, 0.95), (-1, 10, 0.95), (11, 10, 0.95), (1, 10, 0.0), (1, 10, 1.0), (1.5, 10, 0.95),
])
def test_clopper_pearson_rejects_bad_arguments(k, n, level):
    with pytest.raises(ValueError):
        stats.clopper_pearson(k, n, level)


def test_binomial_sd():
    assert stats.binomial_sd(0.5, 100) == pytest.approx(0.05)
    assert stats.binomial_sd(0.01, 10_000) == pytest.approx(math.sqrt(0.01 * 0.99 / 10_000))
    assert stats.binomial_sd(0.0, 5) == 0.0 and stats.binomial_sd(1.0, 5) == 0.0
    for p, n in [(-0.1, 10), (1.1, 10), (0.5, 0)]:
        with pytest.raises(ValueError):
            stats.binomial_sd(p, n)


# ---------------------------------------------------------------------------
# Group indexing and resampling counts
# ---------------------------------------------------------------------------


def test_index_pool_groups():
    ids = np.array([70, 3, 70, 70, 12, 3, 999], dtype=np.int64)
    local, sizes, group_ids = stats.index_pool_groups(ids)
    assert local.dtype == np.int32 and sizes.dtype == np.int64 and group_ids.dtype == np.int64
    assert group_ids.tolist() == [3, 12, 70, 999]
    assert sizes.tolist() == [2, 1, 3, 1]
    assert local.tolist() == [2, 0, 2, 2, 1, 0, 3]
    assert np.array_equal(group_ids[local], ids)
    assert int(sizes.sum()) == ids.size

    local, sizes, group_ids = stats.index_pool_groups(np.zeros(0, dtype=np.int64))
    assert local.size == 0 and sizes.size == 0 and group_ids.size == 0
    with pytest.raises(ValueError):
        stats.index_pool_groups(np.array([0.5, 1.0]))
    with pytest.raises(ValueError):
        stats.index_pool_groups(np.zeros((2, 2), dtype=np.int64))


def test_bootstrap_counts_follow_the_fixed_definition():
    n_groups, seed, n_resamples = 37, 4242, 25
    counts = stats.bootstrap_counts(n_groups, seed, n_resamples)
    assert counts.dtype == np.uint8 and counts.shape == (n_resamples, n_groups)

    rng = rng_for(seed)
    for r in range(n_resamples):
        draw = rng.integers(0, n_groups, size=n_groups)
        assert np.array_equal(counts[r], np.bincount(draw, minlength=n_groups))
    assert np.all(counts.sum(axis=1, dtype=np.int64) == n_groups)

    assert np.array_equal(counts, stats.bootstrap_counts(n_groups, seed, n_resamples))
    assert not np.array_equal(counts, stats.bootstrap_counts(n_groups, seed + 1, n_resamples))


def test_bootstrap_counts_default_number_of_resamples():
    assert stats.N_RESAMPLES == 2000
    counts = stats.bootstrap_counts(5, 1)
    assert counts.shape == (2000, 5)
    # One group: every resample draws it once.
    assert np.all(stats.bootstrap_counts(1, 9, 10) == 1)


def test_bootstrap_counts_reject_bad_arguments_and_never_wrap():
    for n_groups, n_resamples in [(0, 10), (-3, 10), (5, 0)]:
        with pytest.raises(ValueError):
            stats.bootstrap_counts(n_groups, 0, n_resamples)
    # A count above 255 cannot be stored as uint8; it must raise, not wrap.
    assert stats._counts_to_uint8(np.array([0, 255, 3])).tolist() == [0, 255, 3]
    with pytest.raises(OverflowError):
        stats._counts_to_uint8(np.array([0, 256, 3]))


def make_pool(seed, n_groups=300, n_resamples=120, fp_share=0.3):
    """A synthetic pool: group sizes, false positives per group, counts."""
    rng = rng_for(seed)
    sizes = rng.integers(1, 40, size=n_groups).astype(np.int64)
    fp = rng.binomial(sizes, 0.2) * (rng.random(n_groups) < fp_share)
    counts = stats.bootstrap_counts(n_groups, seed + 1000, n_resamples)
    return sizes, fp.astype(np.int64), counts


def test_bootstrap_denominators_equal_the_int64_product(monkeypatch):
    sizes, _, counts = make_pool(1)
    expected = counts.astype(np.int64) @ sizes
    den = stats.bootstrap_denominators(counts, sizes)
    assert den.dtype == np.int64 and np.array_equal(den, expected)
    # Same result when the product is formed in small blocks.
    monkeypatch.setattr(stats, "_BLOCK_ELEMENTS", 700)
    assert np.array_equal(stats.bootstrap_denominators(counts, sizes), expected)
    # Sizes too large for uint8 arithmetic must not wrap.
    big = sizes * 1_000_003
    assert np.array_equal(stats.bootstrap_denominators(counts, big), counts.astype(np.int64) @ big)


def test_bootstrap_denominators_reject_wrong_arrays():
    sizes, _, counts = make_pool(2)
    with pytest.raises(ValueError):
        stats.bootstrap_denominators(counts.astype(np.int64), sizes)
    with pytest.raises(ValueError):
        stats.bootstrap_denominators(counts, sizes[:-1])
    with pytest.raises(ValueError):
        stats.bootstrap_denominators(counts, sizes.astype(np.int32))


def test_bootstrap_rates_equal_the_dense_computation(monkeypatch):
    sizes, fp, counts = make_pool(3)
    den = stats.bootstrap_denominators(counts, sizes)
    groups = np.flatnonzero(fp)
    assert 0 < groups.size < sizes.size
    dense = (counts.astype(np.int64) @ fp) / (counts.astype(np.int64) @ sizes)

    rates = stats.bootstrap_rates(groups, fp[groups], counts, den)
    assert rates.dtype == np.float64 and np.array_equal(rates, dense)

    # The order in which the groups are listed does not matter.
    order = rng_for(11).permutation(groups.size)
    assert np.array_equal(
        stats.bootstrap_rates(groups[order], fp[groups][order], counts, den), dense
    )
    # Nor does the block size.
    monkeypatch.setattr(stats, "_BLOCK_ELEMENTS", 500)
    assert np.array_equal(stats.bootstrap_rates(groups, fp[groups], counts, den), dense)
    # int32 group indices are accepted (they come from int32 local indices).
    assert np.array_equal(
        stats.bootstrap_rates(groups.astype(np.int32), fp[groups], counts, den), dense
    )


def test_bootstrap_rates_without_false_positives_are_zero():
    sizes, _, counts = make_pool(4)
    den = stats.bootstrap_denominators(counts, sizes)
    rates = stats.bootstrap_rates(
        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), counts, den
    )
    assert rates.shape == (counts.shape[0],) and not rates.any()
    assert stats.cluster_interval(
        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), counts, den
    ) == (0.0, 0.0)


def test_bootstrap_rates_reject_inconsistent_inputs():
    sizes, fp, counts = make_pool(5)
    den = stats.bootstrap_denominators(counts, sizes)
    groups = np.flatnonzero(fp)
    values = fp[groups]
    bad = [
        (np.append(groups, groups[0]), np.append(values, 1), counts, den),      # duplicate
        (np.append(groups, sizes.size), np.append(values, 1), counts, den),     # out of range
        (np.append(groups[:-1], -1), values, counts, den),                      # negative index
        (groups, values[:-1], counts, den),                                     # lengths
        (groups, values.astype(np.float64), counts, den),                       # dtype
        (groups, -values, counts, den),                                         # negative count
        (groups, values, counts, den[:-1]),                                     # resamples
        (groups, values, counts.astype(np.int64), den),                         # counts dtype
        (groups, values, counts, np.zeros_like(den)),                           # empty resample
    ]
    for args in bad:
        with pytest.raises(ValueError):
            stats.bootstrap_rates(*args)


def test_cluster_interval_and_quantile_are_percentiles_of_the_rates():
    sizes, fp, counts = make_pool(6, n_resamples=400)
    den = stats.bootstrap_denominators(counts, sizes)
    groups = np.flatnonzero(fp)
    rates = stats.bootstrap_rates(groups, fp[groups], counts, den)

    lo, hi = stats.cluster_interval(groups, fp[groups], counts, den)
    assert (lo, hi) == (float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975)))
    lo80, hi80 = stats.cluster_interval(groups, fp[groups], counts, den, level=0.8)
    assert lo < lo80 < hi80 < hi
    assert lo80 == pytest.approx(float(np.quantile(rates, 0.1)), rel=1e-12)

    q90 = stats.cluster_quantile(groups, fp[groups], counts, den, 0.9)
    assert q90 == float(np.quantile(rates, 0.9))
    assert stats.cluster_quantile(groups, fp[groups], counts, den, 0.0) == rates.min()
    assert stats.cluster_quantile(groups, fp[groups], counts, den, 1.0) == rates.max()
    with pytest.raises(ValueError):
        stats.cluster_quantile(groups, fp[groups], counts, den, 1.5)


def test_reported_interval_takes_the_wider_end_on_each_side():
    assert stats.reported_interval((0.010, 0.030), (0.015, 0.025)) == (0.010, 0.030)
    assert stats.reported_interval((0.016, 0.024), (0.015, 0.025)) == (0.015, 0.025)
    assert stats.reported_interval((0.012, 0.024), (0.015, 0.025)) == (0.012, 0.025)
    # Zero counts: the bootstrap interval collapses, the exact one does not.
    exact = stats.clopper_pearson(0, 5_000)
    lo, hi = stats.reported_interval((0.0, 0.0), exact)
    assert lo == 0.0 and hi == exact[1] > 0.0
    with pytest.raises(ValueError):
        stats.reported_interval((float("nan"), 0.1), (0.0, 0.2))
    with pytest.raises(ValueError):
        stats.reported_interval((0.2, 0.1), (0.0, 0.2))


def test_group_shares():
    top1, top5, n = stats.group_shares(np.array([1, 1, 10, 2, 3, 1, 1, 1], dtype=np.int64))
    assert n == 8
    assert top1 == 10 / 20
    assert top5 == (10 + 3 + 2 + 1 + 1) / 20
    assert stats.group_shares(np.array([4], dtype=np.int64)) == (1.0, 1.0, 1)
    top1, top5, n = stats.group_shares(np.zeros(0, dtype=np.int64))
    assert math.isnan(top1) and math.isnan(top5) and n == 0
    with pytest.raises(ValueError):
        stats.group_shares(np.array([3, 0, 1], dtype=np.int64))
    with pytest.raises(ValueError):
        stats.group_shares(np.array([0.5, 0.5]))


def test_top_group_share():
    assert stats.top_group_share(np.array([1, 1, 2], dtype=np.int64)) == 0.5
    assert stats.top_group_share(np.array([7], dtype=np.int64)) == 1.0
    for bad in (np.zeros(0, dtype=np.int64), np.array([0, 0]), np.array([1.0, 2.0])):
        with pytest.raises(ValueError):
            stats.top_group_share(bad)


def test_mean_log_interval():
    values = [0.8, 0.9, 1.1, 0.95, 1.02]
    mean, lo, hi = stats.mean_log_interval(values)
    logs = np.log(values)
    half = sps.t.ppf(0.975, len(values) - 1) * logs.std(ddof=1) / math.sqrt(len(values))
    assert mean == pytest.approx(math.exp(logs.mean()), rel=1e-12)
    assert lo == pytest.approx(math.exp(logs.mean() - half), rel=1e-12)
    assert hi == pytest.approx(math.exp(logs.mean() + half), rel=1e-12)
    assert lo < mean < hi
    # Geometric, not arithmetic: invariant under inverting every ratio.
    inv_mean, inv_lo, inv_hi = stats.mean_log_interval([1.0 / v for v in values])
    assert inv_mean == pytest.approx(1.0 / mean) and inv_lo == pytest.approx(1.0 / hi)

    mean, lo, hi = stats.mean_log_interval([1.25])
    assert mean == pytest.approx(1.25) and math.isnan(lo) and math.isnan(hi)
    mean, lo, hi = stats.mean_log_interval([1.0, float("inf")])
    assert mean == float("inf") and math.isnan(lo) and math.isnan(hi)
    for bad in ([], [1.0, 0.0], [1.0, -2.0], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            stats.mean_log_interval(bad)


# ---------------------------------------------------------------------------
# Behaviour of the cluster interval
# ---------------------------------------------------------------------------


def test_cluster_interval_agrees_with_the_binomial_one_when_every_item_is_a_group():
    """With groups of one item the cluster bootstrap resamples items, so it
    must give about the Clopper-Pearson interval."""
    n_items, rate = 20_000, 0.02
    rng = rng_for(77)
    fp = (rng.random(n_items) < rate).astype(np.int64)
    sizes = np.ones(n_items, dtype=np.int64)
    counts = stats.bootstrap_counts(n_items, 78)
    den = stats.bootstrap_denominators(counts, sizes)
    assert np.all(den == n_items)
    groups = np.flatnonzero(fp)
    lo, hi = stats.cluster_interval(groups, fp[groups], counts, den)
    cp_lo, cp_hi = stats.clopper_pearson(int(fp.sum()), n_items)
    width = cp_hi - cp_lo
    assert abs(lo - cp_lo) < 0.1 * width
    assert abs(hi - cp_hi) < 0.1 * width
    assert (hi - lo) == pytest.approx(width, rel=0.1)


def test_cluster_interval_is_wider_than_clopper_pearson_and_covers_the_truth():
    """Clustered false positives: every group has its own false-positive
    probability (a Beta draw with mean ``truth``), so false positives within
    a group are correlated. 200 simulated pools, each with new groups."""
    n_sims, n_groups, truth = 200, 2000, 0.02
    a = 0.2
    b = a * (1.0 - truth) / truth
    counts = stats.bootstrap_counts(n_groups, 5)
    rng = rng_for(3)
    covered = covered_exact = wider = 0
    for _ in range(n_sims):
        sizes = np.maximum(1, np.rint(rng.lognormal(1.5, 1.0, n_groups))).astype(np.int64)
        fp = rng.binomial(sizes, rng.beta(a, b, n_groups)).astype(np.int64)
        den = stats.bootstrap_denominators(counts, sizes)
        groups = np.flatnonzero(fp)
        lo, hi = stats.cluster_interval(groups, fp[groups], counts, den)
        cp_lo, cp_hi = stats.clopper_pearson(int(fp.sum()), int(sizes.sum()))
        covered += lo <= truth <= hi
        covered_exact += cp_lo <= truth <= cp_hi
        wider += (hi - lo) > (cp_hi - cp_lo)
        # The reported interval contains both.
        r_lo, r_hi = stats.reported_interval((lo, hi), (cp_lo, cp_hi))
        assert r_lo <= min(lo, cp_lo) and r_hi >= max(hi, cp_hi)
    print(
        f"coverage over {n_sims} simulations: cluster {covered / n_sims:.3f}, "
        f"Clopper-Pearson {covered_exact / n_sims:.3f}; cluster wider in {wider}"
    )
    assert wider == n_sims
    assert covered >= 0.90 * n_sims
    # The binomial interval ignores the clustering and covers less often.
    assert covered_exact < covered
