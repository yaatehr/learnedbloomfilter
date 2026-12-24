"""The learned-filter protocol (``lbf.protocol``).

All inputs are synthetic: scores are drawn from seeded normal distributions,
strings are generated names, and the model of the public query path is a fake
scorer (any object with the ``Scorer`` attributes). Expected values are
analytic or recomputed by brute force in the test.

Tests that need a built filter use ``lbf.bloom``; tests of the public query
path also use ``lbf.data.canonicalize``. If either is not implemented yet the
test is skipped and says so.
"""

import functools
import inspect
import math
import zlib
from fractions import Fraction

import numpy as np
import scipy.stats
import pytest

import lbf
from lbf import bloom, data, models, protocol, stats

HASH_SEED = 101
DELTA = 1e-3
DELTA32 = float(np.float32(DELTA))
INF32 = np.float32(np.inf)


def rng_for(seed):
    return np.random.Generator(np.random.PCG64(seed))


# ---------------------------------------------------------------------------
# Neighbour modules: skip, do not fail, while one is still a stub
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_bloom():
    bloom.size_filter(10, 0.5)
    digests = bloom.hash_digests([b"probe"], HASH_SEED)
    assert bloom.build_filter(digests, 1, 0.5, HASH_SEED).contains(digests).all()


@pytest.fixture(scope="module")
def canonicalize(real_bloom):
    data.canonicalize("probe", lbf.KIND_HOST)
    return data.canonicalize


# ---------------------------------------------------------------------------
# Synthetic cells
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def name_digests(prefix, count):
    """Digests of ``count`` distinct generated names."""
    return bloom.hash_digests([b"%s-%d" % (prefix, i) for i in range(count)], HASH_SEED)


@functools.lru_cache(maxsize=None)
def pool_groups(n_items, mean_group_size=3):
    """A fixed random assignment of a pool's items to groups, with the
    resampling arrays of the cluster interval."""
    ids = rng_for(900).integers(0, n_items // mean_group_size, size=n_items)
    local, sizes, _ = stats.index_pool_groups(ids)
    counts = stats.bootstrap_counts(sizes.shape[0], 901)
    return local, sizes, counts, stats.bootstrap_denominators(counts, sizes)


def make_inputs(
    seed,
    *,
    n=20_000,
    n_val=20_000,
    n_test=40_000,
    key_loc=2.0,
    target=Fraction(1, 100),
    model_bits=6_400,
    delta=DELTA,
    n_random=50_000,
    test_scores=None,
    extras=False,
    fp_budget=None,
):
    """A cell with normal scores: keys N(key_loc, 1), non-keys N(0, 1)."""
    rng = rng_for(seed)
    key_scores = rng.normal(key_loc, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, n_val).astype(np.float32)
    drawn_test = rng.normal(0.0, 1.0, n_test).astype(np.float32)
    local, sizes, counts, denominators = pool_groups(n_test)
    uninserted = w = None
    if extras:
        uninserted = protocol.PoolScores(
            rng.normal(key_loc, 1.0, 10_000).astype(np.float32), name_digests(b"unins", 10_000)
        )
        w = protocol.PoolScores(
            rng.normal(key_loc, 1.0, 5_000).astype(np.float32), name_digests(b"w", 5_000)
        )
    return protocol.CellInputs(
        n=n,
        seed=HASH_SEED,
        target=target,
        delta=delta,
        model_bits=model_bits,
        keys=protocol.PoolScores(key_scores, name_digests(b"key", n)),
        val=protocol.PoolScores(val_scores, name_digests(b"val", n_val)),
        test=protocol.TestPool(
            drawn_test if test_scores is None else test_scores,
            name_digests(b"test", n_test), local, sizes, counts, denominators,
        ),
        random_digests=bloom.random_query_digests(n_random, 902, HASH_SEED),
        uninserted=uninserted,
        w=w,
        fp_budget=fp_budget,
    )


def replace_inputs(inputs, **changes):
    fields = {name: getattr(inputs, name) for name in inputs.__dataclass_fields__}
    fields.update(changes)
    return protocol.CellInputs(**fields)


@functools.lru_cache(maxsize=None)
def evaluated(seed, target_text):
    inputs = make_inputs(seed, target=protocol.parse_target(target_text), extras=True)
    return inputs, protocol.evaluate_cell(inputs)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def test_targets_parse_and_format_as_exact_rationals():
    assert protocol.parse_target("1/100") == Fraction(1, 100)
    assert protocol.parse_target("1/4000") == Fraction(1, 4000)
    assert protocol.parse_target("5/100") == Fraction(1, 20)
    assert protocol.parse_target(Fraction(1, 50)) == Fraction(1, 50)
    assert protocol.format_target(Fraction(5, 100)) == "1/20"
    for text in ("1/100", "1/4000", "3/1000"):
        assert protocol.format_target(protocol.parse_target(text)) == text


@pytest.mark.parametrize("text", [
    "0.01", "1%", "1/0", "0/5", "5/5", "7/5", "-1/100", "1 / 100", " 1/100", "1/100\n", "", "a/b",
    0.01, None, Fraction(0), Fraction(1), Fraction(3, 2),
])
def test_targets_outside_the_form_or_the_open_unit_interval_are_rejected(text):
    with pytest.raises(ValueError):
        protocol.parse_target(text)


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def test_candidate_counts_use_integer_arithmetic():
    # Exact floor of j * a * n_val / (50 * b) on a grid.
    for text in ("1/20", "1/50", "1/100", "3/1000", "1/4000"):
        target = protocol.parse_target(text)
        for n_val in (1, 7, 999, 1000, 1250, 6011, 20_000, 200_003):
            for j in range(1, protocol.N_CANDIDATES + 1):
                expected = math.floor(Fraction(j, 50) * target * n_val)
                assert protocol.candidate_count(target, n_val, j) == expected
    # Triples where the product is an integer and the floating-point form
    # falls one short.
    for text, n_val, j, exact in (("1/20", 1000, 29, 29), ("1/50", 1000, 35, 14),
                                  ("1/50", 1250, 6, 3)):
        target = protocol.parse_target(text)
        assert math.floor(j / 50 * float(target) * n_val) == exact - 1
        assert protocol.candidate_count(target, n_val, j) == exact


@pytest.mark.parametrize("n_val, j", [(0, 1), (-5, 1), (100, 0), (100, 50), (100, 1.0)])
def test_candidate_count_rejects_bad_arguments(n_val, j):
    with pytest.raises(ValueError):
        protocol.candidate_count(Fraction(1, 100), n_val, j)


def test_candidate_tau_is_the_c_plus_first_largest_validation_score():
    val = rng_for(1).normal(size=5_000).astype(np.float32)
    target = Fraction(1, 20)
    descending = np.sort(val)[::-1]
    for j in (1, 2, 25, 49):
        c = protocol.candidate_count(target, val.shape[0], j)
        tau = protocol.candidate_tau(val, target, j)
        assert tau == float(descending[c])
        assert np.float32(tau) == descending[c]
        assert int(np.count_nonzero(val > np.float32(tau))) == c   # no ties here
    for bad in (val.astype(np.float64), val.reshape(50, 100), np.zeros(0, dtype=np.float32),
                np.array([0.0, np.nan], dtype=np.float32)):
        with pytest.raises(ValueError):
            protocol.candidate_tau(bad, target, 1)


def test_candidates_and_selection_match_a_naive_reference_on_tied_scores(real_bloom):
    """The selection rule written out with Python integers and rationals, on
    scores that lie on a coarse grid so that ties occur among validation
    scores, among keys, and exactly at the guard band."""
    for seed, delta, target in ((12, 0.05, Fraction(1, 10)), (13, DELTA, Fraction(1, 10)),
                                (14, 0.05, Fraction(3, 100)), (15, 0.0, Fraction(1, 20))):
        rng = rng_for(seed)
        keys = (np.rint(rng.normal(1.5, 1.0, 400) * 20) / 20).astype(np.float32)
        val = (np.rint(rng.normal(0.0, 1.0, 600) * 20) / 20).astype(np.float32)
        model_bits = 2_000
        a, b = target.numerator, target.denominator
        descending = sorted((float(v) for v in val), reverse=True)
        delta32 = Fraction(float(np.float32(delta)))
        reference = []
        for j in range(1, 50):
            c = (j * a * len(descending)) // (50 * b)
            tau = descending[c]
            fp = sum(1 for v in descending if v > tau)
            assert fp <= c
            n_b = sum(1 for k in keys if Fraction(float(k)) <= Fraction(tau) + delta32)
            budget = (target - Fraction(fp, len(descending))) / (1 - Fraction(fp, len(descending)))
            total = model_bits + bloom.charged_bits(n_b, float(budget))
            reference.append((j, tau, fp, n_b, float(budget), total))

        table = protocol.candidate_table(keys, val, target, model_bits, delta)
        assert [(cand.j, cand.tau, cand.fp_count, cand.n_b, cand.backup_fpr, cand.total_bits)
                for cand in table] == reference
        assert len({row[1] for row in reference}) < 49          # duplicates are present

        best_total = min(row[5] for row in reference)
        best_tau = max(row[1] for row in reference if row[5] == best_total)
        selection = protocol.select_threshold(keys, val, target, model_bits, delta)
        assert (selection.tau, selection.total_bits) == (best_tau, best_total)
        if delta == 0.05:
            # The grid step equals delta: some key sits within one float32
            # rounding of tau + delta, where float32 arithmetic would decide
            # differently from the exact comparison.
            sums32 = (np.float32(selection.tau) + np.float32(delta)).astype(np.float32)
            assert np.any(np.abs(keys - sums32) < 1e-6)


def test_ties_are_counted_not_assumed(real_bloom):
    # 1,000 validation scores, 30 of them equal at the top end of the non-keys.
    val = np.concatenate([
        np.full(30, 2.0), np.linspace(-3.0, 1.0, 960), np.array([3.0] * 10),
    ]).astype(np.float32)
    keys = rng_for(2).normal(4.0, 1.0, 500).astype(np.float32)
    target = Fraction(1, 20)   # c = j: candidates 10..39 fall inside the tie
    table = protocol.candidate_table(keys, val, target, 0, DELTA)
    assert [cand.j for cand in table] == list(range(1, 50))
    for cand in table:
        c = protocol.candidate_count(target, 1000, cand.j)
        assert cand.fp_count == int(np.count_nonzero(val > np.float32(cand.tau))) <= c
        assert cand.fp_val == cand.fp_count / 1000
    inside = [cand for cand in table if 10 <= cand.j <= 39]
    assert {cand.tau for cand in inside} == {2.0}
    assert {cand.fp_count for cand in inside} == {10}     # not c = j
    # A duplicate threshold is one candidate for the selection.
    selection = protocol.select_threshold(keys, val, target, 0, DELTA)
    assert selection.candidates == tuple(table)


def test_candidate_table_fields_follow_the_budget_identity(real_bloom):
    rng = rng_for(3)
    keys = rng.normal(2.0, 1.0, 6_000).astype(np.float32)
    val = rng.normal(0.0, 1.0, 9_973).astype(np.float32)
    target = Fraction(3, 1000)
    model_bits = 12_345
    table = protocol.candidate_table(keys, val, target, model_bits, DELTA)
    assert len(table) == protocol.N_CANDIDATES
    for cand in table:
        # With the counted rate every candidate is feasible: fp <= c < a N / b.
        assert cand.feasible and cand.fp_count * 1000 < 3 * val.shape[0]
        exact_b = (target - Fraction(cand.fp_count, val.shape[0])) / (
            1 - Fraction(cand.fp_count, val.shape[0]))
        assert cand.backup_fpr == float(exact_b)
        # eps = Fp + (1 - Fp) B holds exactly for the rational B.
        assert Fraction(cand.fp_count, val.shape[0]) + (
            1 - Fraction(cand.fp_count, val.shape[0])) * exact_b == target
        mask = protocol.backup_mask(keys, cand.tau, DELTA)
        assert cand.n_b == int(mask.sum()) and cand.fn == cand.n_b / keys.shape[0]
        assert (cand.m, cand.k) == bloom.size_filter(cand.n_b, cand.backup_fpr)
        assert cand.total_bits == model_bits + bloom.charged_bits(cand.n_b, cand.backup_fpr)
        assert cand.total_bits == model_bits + 256 + 8 * math.ceil(cand.m / 8)


def test_fn_is_non_decreasing_and_fp_non_increasing_in_tau(real_bloom):
    rng = rng_for(4)
    keys = rng.normal(1.0, 1.5, 4_000).astype(np.float32)
    val = rng.normal(0.0, 1.0, 7_000).astype(np.float32)

    table = sorted(protocol.candidate_table(keys, val, Fraction(1, 20), 0, DELTA),
                   key=lambda cand: cand.tau)
    assert len({cand.tau for cand in table}) > 40
    for low, high in zip(table, table[1:]):
        assert high.fn >= low.fn and high.n_b >= low.n_b
        assert high.fp_val <= low.fp_val and high.fp_count <= low.fp_count

    taus = protocol.roc_taus(keys, val)
    log = protocol.tau_table(keys, val, DELTA, taus)
    assert np.all(np.diff(log["tau"]) > 0)
    assert np.all(np.diff(log["n_b"]) >= 0) and np.all(np.diff(log["fn"]) >= 0)
    assert np.all(np.diff(log["fp_count"]) <= 0) and np.all(np.diff(log["fp_val"]) <= 0)
    # The grid spans both score ranges: from "everything passes" to
    # "every key is in the backup filter".
    assert log["fp_count"][-1] == 0 and log["fn"][-1] == 1.0
    assert log["fp_val"][0] > 0.99 and log["n_b"][0] <= 1


def test_tau_table_and_roc_grid_definitions():
    rng = rng_for(5)
    keys = rng.normal(2.0, 1.0, 1_500).astype(np.float32)
    val = rng.normal(0.0, 1.0, 2_500).astype(np.float32)
    taus = protocol.roc_taus(keys, val, n_points=50)
    assert taus.dtype == np.float32 and np.all(np.diff(taus) > 0)
    q = np.arange(51) / 50
    expected = np.unique(np.concatenate([
        np.quantile(val, q, method="lower"), np.quantile(keys, q, method="lower"),
    ]).astype(np.float32))
    assert np.array_equal(taus, expected)
    assert np.isin(taus, np.concatenate([keys, val])).all()
    assert taus[0] == min(keys.min(), val.min()) and taus[-1] == max(keys.max(), val.max())

    log = protocol.tau_table(keys, val, DELTA, [0.5, -1.0, 0.5])
    assert log.dtype.names == ("tau", "fp_count", "fp_val", "n_b", "fn")
    assert [log.dtype[name] for name in log.dtype.names] == [
        np.float32, np.int64, np.float64, np.int64, np.float64]
    assert log["tau"].tolist() == [0.5, -1.0, 0.5]
    for row in log:
        tau = float(row["tau"])
        assert row["fp_count"] == np.count_nonzero(val > np.float32(tau))
        assert row["n_b"] == np.count_nonzero(keys.astype(np.float64) <= tau + DELTA32)
        assert row["fp_val"] == row["fp_count"] / val.shape[0]
        assert row["fn"] == row["n_b"] / keys.shape[0]
    with pytest.raises(ValueError):
        protocol.tau_table(keys, val, DELTA, [float("nan")])
    with pytest.raises(ValueError):
        protocol.roc_taus(keys, val, n_points=0)


def test_candidate_table_rejects_bad_inputs(real_bloom):
    keys = np.array([1.0, 2.0], dtype=np.float32)
    val = np.linspace(-1, 1, 200).astype(np.float32)
    target = Fraction(1, 10)
    bad_calls = [
        (keys.astype(np.float64), val, target, 0, DELTA),
        (keys, val.astype(np.float64), target, 0, DELTA),
        (keys[:0], val, target, 0, DELTA),
        (keys, val[:0], target, 0, DELTA),
        (np.array([1.0, np.nan], dtype=np.float32), val, target, 0, DELTA),
        (keys, val, target, -1, DELTA),
        (keys, val, target, 0, -1e-3),
        (keys, val, target, 0, float("nan")),
        (keys, val, Fraction(3, 2), 0, DELTA),
    ]
    for args in bad_calls:
        with pytest.raises(ValueError):
            protocol.candidate_table(*args)
    with pytest.raises(TypeError):
        protocol.candidate_table(keys, val, 0.1, 0, DELTA)


# ---------------------------------------------------------------------------
# Guard band
# ---------------------------------------------------------------------------


def test_guard_band_is_evaluated_in_float64_on_float32_values():
    tau = float(np.float32(1.3))
    guard = protocol.guard_threshold(tau, DELTA)
    assert guard == float(np.float64(np.float32(tau)) + np.float64(np.float32(DELTA)))
    # The float64 sum of the two float32 values is exact.
    assert Fraction(guard) == Fraction(tau) + Fraction(DELTA32)
    # A threshold given in float64 is rounded to float32 first.
    assert protocol.guard_threshold(1.3, DELTA) == guard

    # The largest float32 at or below the guard is in the backup set, the
    # next float32 is not.
    below = np.float32(guard)
    if float(below) > guard:
        below = np.nextafter(below, -INF32)
    above = np.nextafter(below, INF32)
    assert float(below) <= guard < float(above)
    mask = protocol.backup_mask(np.array([below, above, tau, -INF32, INF32], np.float32),
                                tau, DELTA)
    assert mask.tolist() == [True, False, True, True, False]


def test_a_key_outside_the_backup_set_clears_tau_by_more_than_delta():
    rng = rng_for(6)
    scores = rng.normal(0.0, 3.0, 50_000).astype(np.float32)
    for tau in (-2.5, 0.0, 0.37, 4.0):
        tau = float(np.float32(tau))
        mask = protocol.backup_mask(scores, tau, DELTA)
        assert mask.dtype == bool and mask.shape == scores.shape
        assert np.array_equal(mask, scores.astype(np.float64) <= tau + DELTA32)
        outside = scores[~mask]
        assert outside.size and mask.any()
        # Exactly, in rationals, for the closest key outside.
        assert Fraction(float(outside.min())) - Fraction(tau) > Fraction(DELTA32)
        # So a score lowered by 1e-5 still passes the float32 model test.
        lowered = (outside.astype(np.float64) - 1e-5).astype(np.float32)
        assert np.all(lowered > np.float32(tau))


def test_backup_mask_rejects_bad_inputs():
    scores = np.array([0.0, 1.0], dtype=np.float32)
    bad_calls = [
        (scores.astype(np.float64), 0.0, DELTA),
        (scores.reshape(1, 2), 0.0, DELTA),
        (np.array([0.0, np.nan], dtype=np.float32), 0.0, DELTA),
        (scores, float("nan"), DELTA),
        (scores, 0.0, -DELTA),
        (scores, 0.0, float("inf")),
    ]
    for args in bad_calls:
        with pytest.raises(ValueError):
            protocol.backup_mask(*args)
    assert protocol.backup_mask(scores[:0], 0.0, DELTA).shape == (0,)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_selection_functions_cannot_be_given_test_non_keys():
    expected = ["key_scores", "val_scores", "target", "model_bits", "delta", "fp_budget"]
    assert list(inspect.signature(protocol.select_threshold).parameters) == expected
    assert list(inspect.signature(protocol.candidate_table).parameters) == expected
    assert list(inspect.signature(protocol.candidate_tau).parameters) == [
        "val_scores", "target", "j"]


def test_selection_minimises_total_bits_over_distinct_feasible_candidates(real_bloom):
    for seed, target in ((7, Fraction(1, 100)), (8, Fraction(1, 20)), (9, Fraction(1, 500))):
        rng = rng_for(seed)
        keys = rng.normal(2.0, 1.0, 8_000).astype(np.float32)
        val = rng.normal(0.0, 1.0, 12_000).astype(np.float32)
        selection = protocol.select_threshold(keys, val, target, 30_000, DELTA)
        table = protocol.candidate_table(keys, val, target, 30_000, DELTA)
        assert selection.candidates == tuple(table)
        best = min(cand.total_bits for cand in table if cand.feasible)
        assert selection.total_bits == best
        # Ties go to the larger tau.
        assert selection.tau == max(cand.tau for cand in table if cand.total_bits == best)
        chosen = next(cand for cand in table if cand.tau == selection.tau)
        assert (selection.fp_count, selection.fp_val, selection.backup_fpr, selection.n_b,
                selection.fn, selection.m, selection.k) == (
            chosen.fp_count, chosen.fp_val, chosen.backup_fpr, chosen.n_b,
            chosen.fn, chosen.m, chosen.k)
        assert (selection.target, selection.n, selection.n_val, selection.model_bits) == (
            target, 8_000, 12_000, 30_000)
        assert selection.delta == DELTA32
        assert selection.tau == float(np.float32(selection.tau))
        # The interior of the candidate range is used, not an end by accident.
        assert 1 < chosen.j < protocol.N_CANDIDATES


def test_ties_in_total_bits_go_to_the_larger_tau(real_bloom):
    # Every key clears every candidate threshold, so n_b = 0 and T = M + 256
    # at all 49 candidates.
    keys = np.full(300, 50.0, dtype=np.float32)
    val = rng_for(10).normal(0.0, 1.0, 5_000).astype(np.float32)
    selection = protocol.select_threshold(keys, val, Fraction(1, 20), 1_000, DELTA)
    assert {cand.total_bits for cand in selection.candidates} == {1_000 + 256}
    assert selection.tau == max(cand.tau for cand in selection.candidates)
    assert selection.tau == protocol.candidate_tau(val, Fraction(1, 20), 1)
    assert (selection.n_b, selection.fn, selection.m, selection.k) == (0, 0.0, 0, 0)


def test_budget_variant_replaces_the_rate_in_b_and_can_be_infeasible(real_bloom):
    rng = rng_for(11)
    keys = rng.normal(2.0, 1.0, 3_000).astype(np.float32)
    val = rng.normal(0.0, 1.0, 10_000).astype(np.float32)
    target = Fraction(1, 100)
    seen = []

    def doubled(mask):
        assert mask.dtype == bool and mask.shape == val.shape
        seen.append(int(mask.sum()))
        return 2.0 * mask.mean()

    table = protocol.candidate_table(keys, val, target, 0, DELTA, fp_budget=doubled)
    plain = protocol.candidate_table(keys, val, target, 0, DELTA)
    assert seen == [cand.fp_count for cand in plain]
    for cand, ref in zip(table, plain):
        assert (cand.tau, cand.fp_count, cand.fp_val, cand.n_b) == (
            ref.tau, ref.fp_count, ref.fp_val, ref.n_b)        # counted rate still recorded
        rate = Fraction(2.0 * ref.fp_count / val.shape[0])
        assert cand.feasible == (rate < target)
        if cand.feasible:
            assert cand.backup_fpr == float((target - rate) / (1 - rate))
            assert cand.backup_fpr <= ref.backup_fpr
        else:
            assert math.isnan(cand.backup_fpr)
            assert (cand.m, cand.k, cand.total_bits) == (0, 0, -1)
    assert any(cand.feasible for cand in table) and not all(cand.feasible for cand in table)
    selection = protocol.select_threshold(keys, val, target, 0, DELTA, fp_budget=doubled)
    assert selection.total_bits == min(c.total_bits for c in table if c.feasible)

    with pytest.raises(protocol.NoFeasibleThreshold):
        protocol.select_threshold(keys, val, target, 0, DELTA, fp_budget=lambda mask: 1.0)
    assert issubclass(protocol.NoFeasibleThreshold, lbf.LBFError)
    for bad in (float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError):
            protocol.candidate_table(keys, val, target, 0, DELTA, fp_budget=lambda mask: bad)


def test_upper_bound_variant_composes_with_the_cluster_quantile(real_bloom):
    """The sensitivity variant: Fp_val replaced by the 90th
    percentile of its cluster bootstrap over validation groups."""
    rng = rng_for(16)
    keys = rng.normal(2.0, 1.0, 3_000).astype(np.float32)
    val = rng.normal(0.0, 1.0, 12_000).astype(np.float32)
    target = Fraction(1, 50)
    local, sizes, _ = stats.index_pool_groups(rng.integers(0, 3_000, size=val.shape[0]))
    counts = stats.bootstrap_counts(sizes.shape[0], 17)
    denominators = stats.bootstrap_denominators(counts, sizes)

    def upper_bound(mask):
        groups, per_group = np.unique(local[mask], return_counts=True)
        return stats.cluster_quantile(groups, per_group.astype(np.int64), counts,
                                      denominators, 0.9)

    plain = protocol.candidate_table(keys, val, target, 0, DELTA)
    bounded = protocol.candidate_table(keys, val, target, 0, DELTA, fp_budget=upper_bound)
    for cand, ref in zip(bounded, plain):
        rate = upper_bound(val > np.float32(ref.tau))
        assert rate >= ref.fp_val                      # an upper quantile of the same count
        assert cand.feasible == (Fraction(rate) < target)
        if cand.feasible:
            assert cand.backup_fpr == float((target - Fraction(rate)) / (1 - Fraction(rate)))
            assert cand.backup_fpr <= ref.backup_fpr and cand.total_bits >= ref.total_bits
    assert sum(cand.feasible for cand in bounded) < sum(cand.feasible for cand in plain)
    assert (protocol.select_threshold(keys, val, target, 0, DELTA, upper_bound).total_bits
            >= protocol.select_threshold(keys, val, target, 0, DELTA).total_bits)


def test_random_score_model_cannot_beat_the_bloom_filter(real_bloom):
    """Keys and non-keys score alike: at every candidate threshold of every
    target the learned filter, even with a free model (M = 0), is at least
    0.99 of a Bloom filter sized for the target."""
    n = 20_000
    for seed in (21, 22, 23):
        rng = rng_for(seed)
        keys = rng.normal(0.0, 1.0, n).astype(np.float32)
        val = rng.normal(0.0, 1.0, 20_000).astype(np.float32)
        for target in (Fraction(1, 20), Fraction(1, 100), Fraction(1, 1000)):
            baseline = bloom.charged_bits(n, float(target))
            table = protocol.candidate_table(keys, val, target, 0, DELTA)
            ratios = [cand.total_bits / baseline for cand in table]
            assert all(cand.feasible for cand in table)
            assert min(ratios) >= 0.99, (seed, target, min(ratios))
            selection = protocol.select_threshold(keys, val, target, 0, DELTA)
            assert selection.total_bits / baseline >= 0.99


# ---------------------------------------------------------------------------
# Backup construction and array queries
# ---------------------------------------------------------------------------


def small_cell(seed, n=3_000, n_val=5_000, key_loc=2.0, target=Fraction(1, 20), delta=DELTA):
    rng = rng_for(seed)
    keys = rng.normal(key_loc, 1.0, n).astype(np.float32)
    val = rng.normal(0.0, 1.0, n_val).astype(np.float32)
    selection = protocol.select_threshold(keys, val, target, 4_096, delta)
    return keys, val, selection


def test_backup_holds_exactly_the_keys_at_or_below_tau_plus_delta(real_bloom):
    keys, val, selection = small_cell(31)
    digests = name_digests(b"key", keys.shape[0])
    backup = protocol.build_backup(digests, keys, selection, HASH_SEED)
    mask = protocol.backup_mask(keys, selection.tau, selection.delta)
    assert 0 < selection.n_b == int(mask.sum()) < keys.shape[0]
    assert (backup.m, backup.k, backup.seed) == (selection.m, selection.k, HASH_SEED)
    assert backup.tau == selection.tau and backup.delta == DELTA32
    # The same filter as one built directly from the masked keys.
    direct = bloom.build_filter(digests[mask], selection.n_b, selection.backup_fpr, HASH_SEED,
                                tau=selection.tau, delta=selection.delta)
    assert backup.to_bytes() == direct.to_bytes()
    assert selection.total_bits == selection.model_bits + backup.file_bits
    assert backup.file_bits == 8 * len(backup.to_bytes())

    present, by_model = protocol.query_arrays(keys, digests, backup)
    assert present.all()                                  # zero false negatives
    assert np.array_equal(by_model, keys > np.float32(selection.tau))
    assert np.array_equal(by_model, ~mask | (keys > np.float32(selection.tau)))
    assert backup.contains(digests[mask]).all()
    # Far fewer keys are stored than a plain filter would hold.
    assert int((~by_model).sum()) <= selection.n_b


def test_build_backup_refuses_scores_that_disagree_with_the_selection(real_bloom):
    keys, val, selection = small_cell(32)
    digests = name_digests(b"key", keys.shape[0])
    moved = keys.copy()
    outside = np.flatnonzero(~protocol.backup_mask(keys, selection.tau, selection.delta))
    moved[outside[0]] = np.float32(selection.tau)          # one more key at or below tau
    with pytest.raises(lbf.SizeAssertionError):
        protocol.build_backup(digests, moved, selection, HASH_SEED)
    with pytest.raises(ValueError):
        protocol.build_backup(digests[:-1], keys, selection, HASH_SEED)
    with pytest.raises(ValueError):
        protocol.build_backup(digests[:-1], keys[:-1], selection, HASH_SEED)
    with pytest.raises(ValueError):
        protocol.build_backup(digests, keys.astype(np.float64), selection, HASH_SEED)


def test_query_arrays_rejects_plain_filters_and_bad_arrays(real_bloom):
    keys, val, selection = small_cell(33)
    digests = name_digests(b"key", keys.shape[0])
    backup = protocol.build_backup(digests, keys, selection, HASH_SEED)
    plain = bloom.build_filter(digests, keys.shape[0], 0.01, HASH_SEED)
    with pytest.raises(ValueError):
        protocol.query_arrays(keys, digests, plain)
    with pytest.raises(ValueError):
        protocol.query_arrays(keys[:-1], digests, backup)
    with pytest.raises(ValueError):
        protocol.query_arrays(keys.astype(np.float64), digests, backup)
    with_nan = keys.copy()
    with_nan[5] = np.nan
    with pytest.raises(ValueError):
        protocol.query_arrays(with_nan, digests, backup)
    present, by_model = protocol.query_arrays(keys[:0], digests[:0], backup)
    assert present.shape == by_model.shape == (0,)


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------

CELLS = [(41, "1/100"), (42, "1/100"), (43, "1/20"), (44, "1/20"), (45, "1/200"), (46, "1/200")]


@pytest.mark.parametrize("seed, target_text", CELLS)
def test_measured_fpr_equals_fp_plus_one_minus_fp_times_b_within_the_interval(
        real_bloom, seed, target_text):
    inputs, result = evaluated(seed, target_text)
    m = result.metrics
    assert result.status == protocol.STATUS_OK and m["count_status"] == protocol.COUNT_REPORTABLE
    n_test = inputs.test.scores.shape[0]
    fp_model = m["test_fp_model"] / n_test
    predicted = fp_model + (1.0 - fp_model) * m["backup_fpr"]
    assert m["eps_lo"] <= predicted <= m["eps_hi"]
    assert m["eps_hat"] == (m["test_fp_model"] + m["test_fp_backup"]) / n_test
    assert m["eps_lo"] <= m["eps_hat"] <= m["eps_hi"]
    # The backup part alone: non-keys rejected by the model pass the backup
    # filter at about its analytic rate.
    rejected = n_test - m["test_fp_model"]
    analytic = bloom.analytic_fpr(m["n_b"], m["backup_m"], m["backup_k"])
    assert analytic <= m["backup_fpr"]
    assert abs(m["test_fp_backup"] / rejected - analytic) <= (
        4.0 * stats.binomial_sd(analytic, rejected) + 0.06 * analytic)
    # On the validation side the budget identity is exact by construction.
    selection = result.selection
    fp_val = Fraction(selection.fp_count, selection.n_val)
    exact_b = (selection.target - fp_val) / (1 - fp_val)
    assert selection.backup_fpr == float(exact_b)
    assert m["val_fp_model"] == selection.fp_count
    assert m["fp_val"] == selection.fp_count / selection.n_val


@pytest.mark.parametrize("seed, target_text", CELLS[:3])
def test_cell_metrics_are_complete_and_consistent(real_bloom, seed, target_text):
    inputs, result = evaluated(seed, target_text)
    m = result.metrics
    n, model_bits = inputs.n, inputs.model_bits
    n_test = inputs.test.scores.shape[0]
    assert tuple(m) == protocol.CELL_METRICS
    for name, value in m.items():
        assert value is not None, name
        assert type(value) in (int, float, bool, str), (name, type(value))

    selection, backup = result.selection, result.backup
    assert (m["tau"], m["delta"]) == (selection.tau, DELTA32) == (backup.tau, backup.delta)
    assert (m["n_b"], m["fn"], m["backup_fpr"]) == (
        selection.n_b, selection.n_b / n, selection.backup_fpr)
    assert (m["backup_m"], m["backup_k"]) == (backup.m, backup.k) == bloom.size_filter(
        selection.n_b, selection.backup_fpr)

    # Sizes are the bytes of the files.
    assert m["filter_bits"] == 8 * len(backup.to_bytes())
    assert m["total_bits"] == model_bits + m["filter_bits"] == selection.total_bits
    assert m["filter_sha256"] == backup.sha256()

    # Zero false negatives on the built structure.
    present, _ = protocol.query_arrays(inputs.keys.scores, inputs.keys.digests, backup)
    assert present.all()

    # Counts recomputed from the arrays.
    for pool, prefix in ((inputs.val, "val"), (inputs.test, "test")):
        present, by_model = protocol.query_arrays(pool.scores, pool.digests, backup)
        assert m[f"{prefix}_fp_model"] == int(by_model.sum())
        assert m[f"{prefix}_fp_backup"] == int((present & ~by_model).sum())
    test_present, _ = protocol.query_arrays(inputs.test.scores, inputs.test.digests, backup)
    fp_total = int(test_present.sum())

    # Intervals.
    per_group = np.bincount(inputs.test.group_local[test_present],
                            minlength=inputs.test.group_sizes.shape[0])
    groups = np.flatnonzero(per_group)
    boot = stats.cluster_interval(groups, per_group[groups].astype(np.int64),
                                  inputs.test.boot_counts, inputs.test.boot_denominators)
    exact = stats.clopper_pearson(fp_total, n_test)
    assert (m["eps_boot_lo"], m["eps_boot_hi"]) == boot
    assert (m["eps_cp_lo"], m["eps_cp_hi"]) == exact
    assert (m["eps_lo"], m["eps_hi"]) == (min(boot[0], exact[0]), max(boot[1], exact[1]))
    assert m["target_attained"] == (m["eps_lo"] <= float(inputs.target) <= m["eps_hi"])
    shares = stats.group_shares(per_group[groups].astype(np.int64))
    assert (m["fp_top1_share"], m["fp_top5_share"], m["fp_groups"]) == shares
    assert m["cluster_status"] == protocol.CLUSTER_OK

    # Baselines: built with the same code and seed, sized at the target and
    # at the measured FPR.
    for prefix, flt, fpr in (("base_target", result.baseline_target, float(inputs.target)),
                             ("base_hat", result.baseline_hat, m["eps_hat"])):
        assert math.isnan(flt.tau) and flt.seed == HASH_SEED
        assert (flt.m, flt.k) == bloom.size_filter(n, fpr) == (m[f"{prefix}_m"], m[f"{prefix}_k"])
        assert flt.to_bytes() == bloom.build_filter(inputs.keys.digests, n, fpr,
                                                    HASH_SEED).to_bytes()
        assert m[f"{prefix}_bits"] == 8 * len(flt.to_bytes()) == bloom.charged_bits(n, fpr)
        assert m[f"{prefix}_sha256"] == flt.sha256()
        assert m[f"{prefix}_fpr_analytic"] == bloom.analytic_fpr(n, flt.m, flt.k) <= fpr
        assert m[f"{prefix}_fp_test"] == int(flt.contains(inputs.test.digests).sum())
        assert m[f"{prefix}_fp_random"] == int(flt.contains(inputs.random_digests).sum())
        # Measured rate and exact binomial interval on both query sets, the
        # interval recomputed by scipy's own exact method.
        for tag, queries in (("test", n_test), ("random", inputs.random_digests.shape[0])):
            fp = m[f"{prefix}_fp_{tag}"]
            assert m[f"{prefix}_fpr_{tag}"] == fp / queries
            exact_ci = scipy.stats.binomtest(fp, queries).proportion_ci(0.95, method="exact")
            assert m[f"{prefix}_{tag}_cp_lo"] == pytest.approx(exact_ci.low, rel=1e-9, abs=1e-15)
            assert m[f"{prefix}_{tag}_cp_hi"] == pytest.approx(exact_ci.high, rel=1e-9, abs=1e-15)
            assert m[f"{prefix}_{tag}_cp_lo"] <= m[f"{prefix}_fpr_{tag}"] <= m[f"{prefix}_{tag}_cp_hi"]
        assert flt.contains(inputs.keys.digests).all()
    assert m["n_random"] == inputs.random_digests.shape[0] and m["selfcheck"] == "pass"

    # Ratios.
    total = m["total_bits"]
    assert m["rho"] == total / m["base_hat_bits"]
    assert m["rho_target"] == total / m["base_target_bits"]
    assert m["rho_plus"] == total / bloom.charged_bits(n, m["eps_hi"])
    assert m["rho_minus"] == total / bloom.charged_bits(n, m["eps_lo"])
    assert m["rho_minus"] <= m["rho"] <= m["rho_plus"]
    assert m["seed_win"] == (m["rho_plus"] < 1.0) and m["seed_lose"] == (m["rho_minus"] > 1.0)
    for label, c in (("fuse", 1.125), ("info", 1.0)):
        total_c = model_bits + c * m["n_b"] * math.log2(1.0 / m["backup_fpr"])
        assert m[f"total_bits_{label}"] == pytest.approx(total_c, rel=1e-12)
        for suffix, eps in (("", m["eps_hat"]), ("_plus", m["eps_hi"]), ("_minus", m["eps_lo"])):
            assert m[f"rho_{label}{suffix}"] == pytest.approx(
                total_c / (c * n * math.log2(1.0 / eps)), rel=1e-12)
        assert m[f"rho_{label}_minus"] <= m[f"rho_{label}"] <= m[f"rho_{label}_plus"]
    backup_part = total - model_bits
    assert m["backup_only"] == backup_part / m["base_hat_bits"]
    assert m["backup_only_plus"] == backup_part / bloom.charged_bits(n, m["eps_hi"])
    assert m["backup_only_minus"] == backup_part / bloom.charged_bits(n, m["eps_lo"])
    assert m["backup_only"] < m["rho"]

    # Structural break-even and the size condition.
    g, b = backup_part / n, m["base_hat_bits"] / n
    assert (m["backup_bits_per_key"], m["bloom_bits_per_key"]) == (g, b)
    assert b > g and m["n_star"] == pytest.approx(model_bits / (b - g), rel=1e-12)
    lhs, rhs, holds = protocol.size_condition(
        model_bits, n, m["fn"], m["test_fp_model"] / n_test, m["backup_m"] / m["n_b"])
    assert (m["cond_lhs"], m["cond_rhs"], m["cond_holds"]) == (lhs, rhs, holds)

    # Optional query sets, end to end.
    for name, pool in (("uninserted", inputs.uninserted), ("w", inputs.w)):
        present, _ = protocol.query_arrays(pool.scores, pool.digests, backup)
        assert m[f"{name}_n"] == pool.scores.shape[0]
        assert m[f"{name}_present"] == int(present.sum())
    # Strings from the key source that are not in the filter pass at about
    # 1 - Fn (plus the backup filter's false positives among the rest).
    rate = m["uninserted_present"] / m["uninserted_n"]
    expected = (1.0 - m["fn"]) + m["fn"] * m["backup_fpr"]
    assert abs(rate - expected) < 5.0 * stats.binomial_sd(expected, m["uninserted_n"]) + 0.01


def test_evaluation_is_deterministic_and_selection_ignores_test_scores(real_bloom):
    inputs, result = evaluated(41, "1/100")
    again = protocol.evaluate_cell(inputs)
    assert again.metrics == result.metrics
    assert again.backup.to_bytes() == result.backup.to_bytes()

    # Other test scores: same threshold, same filter file, other measurement.
    other_scores = rng_for(999).normal(0.5, 1.0, inputs.test.scores.shape[0]).astype(np.float32)
    test = inputs.test
    shifted = replace_inputs(inputs, test=protocol.TestPool(
        other_scores, test.digests, test.group_local, test.group_sizes,
        test.boot_counts, test.boot_denominators))
    moved = protocol.evaluate_cell(shifted)
    assert moved.selection == result.selection
    assert moved.metrics["filter_sha256"] == result.metrics["filter_sha256"]
    assert moved.metrics["total_bits"] == result.metrics["total_bits"]
    assert moved.metrics["eps_hat"] > result.metrics["eps_hat"]
    assert moved.metrics["rho"] > result.metrics["rho"]


def test_cell_with_empty_backup_set(real_bloom):
    # Keys far above every non-key: no key at or below tau + delta.
    inputs = make_inputs(51, key_loc=30.0, target=Fraction(1, 20))
    result = protocol.evaluate_cell(inputs)
    m = result.metrics
    assert result.status == protocol.STATUS_OK
    assert (m["n_b"], m["fn"], m["backup_m"], m["backup_k"]) == (0, 0.0, 0, 0)
    assert result.backup.bits.size == 0 and result.backup.tau == m["tau"]
    assert m["filter_bits"] == 256 == 8 * len(result.backup.to_bytes())
    assert m["total_bits"] == inputs.model_bits + 256
    present, by_model = protocol.query_arrays(inputs.keys.scores, inputs.keys.digests,
                                              result.backup)
    assert present.all() and by_model.all()
    # Only the model produces false positives.
    assert m["val_fp_backup"] == 0 and m["test_fp_backup"] == 0
    assert m["eps_hat"] == m["test_fp_model"] / inputs.test.scores.shape[0] > 0
    assert m["total_bits_fuse"] == m["total_bits_info"] == float(inputs.model_bits)
    assert m["backup_bits_per_key"] == 256 / inputs.n
    assert (m["cond_lhs"], m["cond_rhs"], m["cond_holds"]) == (None, None, None)
    assert m["rho"] == m["total_bits"] / m["base_hat_bits"] < 1.0


def test_cell_without_any_test_false_positive(real_bloom):
    n_test = 40_000
    inputs = make_inputs(52, key_loc=30.0, target=Fraction(1, 20),
                         test_scores=np.full(n_test, -9.0, dtype=np.float32))
    result = protocol.evaluate_cell(inputs)
    m = result.metrics
    assert result.status == protocol.STATUS_OK and result.baseline_hat is None
    assert m["eps_hat"] == 0.0 and (m["eps_boot_lo"], m["eps_boot_hi"]) == (0.0, 0.0)
    assert m["eps_lo"] == 0.0 and m["eps_hi"] == stats.clopper_pearson(0, n_test)[1] > 0.0
    # Undefined point ratios, defined bounds: the cell cannot be classed "loses".
    for name in ("rho", "rho_fuse", "rho_info", "backup_only", "bloom_bits_per_key", "n_star"):
        assert m[name] is None, name
    for name in ("rho_minus", "rho_fuse_minus", "rho_info_minus", "backup_only_minus"):
        assert m[name] == 0.0, name
    assert m["rho_plus"] == m["total_bits"] / bloom.charged_bits(inputs.n, m["eps_hi"])
    assert 0.0 < m["rho_plus"] < math.inf and m["seed_lose"] is False
    assert m["rho_fuse_plus"] > 0.0 and m["rho_info_plus"] > 0.0
    for name in protocol.CELL_METRICS:
        if name.startswith("base_hat_"):
            assert m[name] is None, name
    assert m["base_target_bits"] == bloom.charged_bits(inputs.n, 0.05)
    assert (m["fp_groups"], m["fp_top1_share"], m["fp_top5_share"]) == (0, None, None)
    assert m["cluster_status"] == protocol.CLUSTER_LIMITED
    assert m["target_attained"] is False
    assert m["uninserted_n"] is None and m["w_present"] is None


def test_cell_below_the_count_minimum_is_not_run(real_bloom):
    # 2,000 test non-keys at 1%: 20 expected false positives.
    inputs = make_inputs(53, n=2_000, n_val=6_000, n_test=2_000, n_random=5_000)
    result = protocol.evaluate_cell(inputs)
    assert result.status == protocol.STATUS_NOT_RUN
    assert (result.selection, result.backup, result.baseline_target, result.baseline_hat) == (
        None, None, None, None)
    assert tuple(result.metrics) == protocol.CELL_METRICS
    filled = {name: value for name, value in result.metrics.items() if value is not None}
    assert filled == {"status": protocol.STATUS_NOT_RUN, "count_status": protocol.COUNT_NOT_RUN}


def test_low_precision_cell_is_still_evaluated(real_bloom):
    # 5,000 test non-keys at 1%: 50 expected false positives.
    inputs = make_inputs(54, n=2_000, n_val=6_000, n_test=5_000, n_random=20_000)
    result = protocol.evaluate_cell(inputs)
    assert result.status == protocol.STATUS_OK
    assert result.metrics["count_status"] == protocol.COUNT_LOW
    assert result.metrics["eps_hat"] > 0


def test_cell_without_feasible_threshold_reports_its_baseline(real_bloom):
    inputs = make_inputs(55, n=2_000, n_val=6_000, n_test=12_000, n_random=20_000,
                         fp_budget=lambda mask: 1.0)
    result = protocol.evaluate_cell(inputs)
    assert result.status == protocol.STATUS_INFEASIBLE
    assert result.selection is None and result.backup is None and result.baseline_hat is None
    assert result.baseline_target is not None
    filled = {name for name, value in result.metrics.items() if value is not None}
    assert filled == {"status", "count_status", "n_random", "selfcheck"} | {
        name for name in protocol.CELL_METRICS if name.startswith("base_target_")}
    assert result.metrics["status"] == protocol.STATUS_INFEASIBLE
    assert result.metrics["base_target_bits"] == result.baseline_target.file_bits


def test_a_baseline_that_misses_its_fpr_halts_the_cell(real_bloom):
    inputs = make_inputs(56, n=2_000, n_val=6_000, n_test=12_000, n_random=20_000)
    assert protocol.evaluate_cell(inputs).status == protocol.STATUS_OK
    # "Random" queries that are in fact keys: the baseline answers present.
    planted = replace_inputs(inputs, random_digests=inputs.keys.digests)
    with pytest.raises(lbf.BaselineCheckError):
        protocol.evaluate_cell(planted)
    # Test non-keys that are in fact keys fail the check on the other query set.
    test = inputs.test
    digests = test.digests.copy()
    digests[:2_000] = inputs.keys.digests
    planted = replace_inputs(inputs, test=protocol.TestPool(
        test.scores, digests, test.group_local, test.group_sizes,
        test.boot_counts, test.boot_denominators))
    with pytest.raises(lbf.BaselineCheckError):
        protocol.evaluate_cell(planted)
    assert issubclass(lbf.BaselineCheckError, lbf.LBFError)


def test_evaluate_cell_rejects_inconsistent_arrays(real_bloom):
    inputs = make_inputs(57, n=2_000, n_val=6_000, n_test=12_000, n_random=20_000)
    test = inputs.test
    keys = inputs.keys

    def with_test(**changes):
        fields = {name: getattr(test, name) for name in test.__dataclass_fields__}
        fields.update(changes)
        return replace_inputs(inputs, test=protocol.TestPool(**fields))

    bad = [
        replace_inputs(inputs, n=1_999),
        replace_inputs(inputs, n=0),
        replace_inputs(inputs, target=0.01),
        replace_inputs(inputs, delta=-1.0),
        replace_inputs(inputs, model_bits=-8),
        replace_inputs(inputs, keys=protocol.PoolScores(keys.scores, keys.digests[:-1])),
        replace_inputs(inputs, keys=protocol.PoolScores(keys.scores.astype(np.float64),
                                                        keys.digests)),
        replace_inputs(inputs, random_digests=inputs.random_digests[:0]),
        replace_inputs(inputs, random_digests=inputs.random_digests.astype(np.int64)),
        with_test(group_local=test.group_local.astype(np.int64)),
        with_test(group_sizes=test.group_sizes + 1),
        with_test(group_sizes=test.group_sizes[:-1]),
        with_test(boot_counts=test.boot_counts[:, :-1]),
        with_test(boot_counts=test.boot_counts.astype(np.int64)),
        with_test(boot_denominators=test.boot_denominators[:-1]),
        with_test(scores=test.scores[:-1]),
    ]
    for case in bad:
        with pytest.raises((ValueError, TypeError)):
            protocol.evaluate_cell(case)


# ---------------------------------------------------------------------------
# Baseline self-check
# ---------------------------------------------------------------------------


def test_baseline_selfcheck_rule():
    assert protocol.selfcheck_allowance(20_000) == 0.06
    assert protocol.selfcheck_allowance(1_000_000) == 0.06
    assert protocol.selfcheck_allowance(19_999) == 0.20
    assert protocol.selfcheck_allowance(1_000) == 0.20

    analytic, n_queries = 0.01, 1_000_000
    sd = math.sqrt(analytic * (1 - analytic) / n_queries)
    for n_keys, allowance in ((100_000, 0.06), (5_000, 0.20)):
        tolerance = 4.0 * sd + allowance * analytic
        inside = int((analytic + tolerance) * n_queries) - 1
        outside = int((analytic + tolerance) * n_queries) + 2
        assert protocol.baseline_selfcheck(inside, n_queries, analytic, n_keys)
        assert not protocol.baseline_selfcheck(outside, n_queries, analytic, n_keys)
        # Two-sided: a filter that is too good also fails (it was not built as sized).
        low_inside = int((analytic - tolerance) * n_queries) + 2
        low_outside = int((analytic - tolerance) * n_queries) - 1
        assert protocol.baseline_selfcheck(low_inside, n_queries, analytic, n_keys)
        assert not protocol.baseline_selfcheck(low_outside, n_queries, analytic, n_keys)
    # An overloaded filter (twice the sized FPR) is caught at either allowance.
    assert not protocol.baseline_selfcheck(20_000, n_queries, analytic, 100_000)
    assert not protocol.baseline_selfcheck(20_000, n_queries, analytic, 5_000)
    assert protocol.baseline_selfcheck(10_000, n_queries, analytic, 100_000)

    for args in ((1, 0, 0.01, 10), (1, 10, 0.0, 10), (1, 10, 1.0, 10), (11, 10, 0.5, 10),
                 (-1, 10, 0.5, 10)):
        with pytest.raises(ValueError):
            protocol.baseline_selfcheck(*args)


# ---------------------------------------------------------------------------
# Public query path and the zero-false-negative check
# ---------------------------------------------------------------------------


class FakeScorer:
    """Stands in for a model read from a model file: the score of a canonical
    string is looked up in a table; any other string scores far below every
    threshold. ``perturb`` adds a per-call offset to the logits, as a change
    of batch shape, CPU or language could."""

    header = None
    feature_id = "fake-table"

    def __init__(self, kind_name, table, model_bits=4_096, perturb=None):
        self.kind_name = kind_name
        self.table = table
        self.model_bits = model_bits
        self.perturb = perturb
        self.seen = []

    def featurize(self, strings):
        base = [self.table.get(s, -40.0 - (zlib.crc32(s) % 1000) / 1000.0) for s in strings]
        return (np.array(base, dtype=np.float32),)

    def score_features(self, base):
        if self.perturb is None:
            return base.copy()
        return (base.astype(np.float64) + self.perturb(base.shape[0])).astype(np.float32)

    def score(self, strings):
        strings = list(strings)
        assert all(type(s) is bytes for s in strings)
        self.seen.append(strings)
        return self.score_features(*self.featurize(strings))


def public_filter(kind, key_strings, key_scores, val_scores, tmp_path, *, delta=DELTA,
                  target=Fraction(1, 20), perturb=None):
    """Select, build, write the filter file, read it back and wrap it."""
    selection = protocol.select_threshold(key_scores, val_scores, target, 4_096, delta)
    digests = bloom.hash_digests(key_strings, HASH_SEED)
    backup = protocol.build_backup(digests, key_scores, selection, HASH_SEED)
    path = tmp_path / "backup.lbff"
    n_bytes = bloom.write_filter(backup, path)
    assert 8 * n_bytes == backup.file_bits == selection.total_bits - 4_096
    scorer = FakeScorer(kind, dict(zip(key_strings, key_scores.tolist())), perturb=perturb)
    return protocol.LearnedFilter(scorer, bloom.read_filter(path)), selection


def url_keys(n):
    return [b"site%d.example/page/%d?id=%d" % (i % 97, i, 7 * i) for i in range(n)]


def host_keys(n):
    return [b"h%d.zone%d.example" % (i, i % 13) for i in range(n)]


def test_public_path_answers_present_for_every_key_and_its_raw_variants(canonicalize, tmp_path):
    n = 3_000
    rng = rng_for(61)
    key_scores = rng.normal(2.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)

    keys = url_keys(n)
    assert [canonicalize(k, lbf.KIND_URL) for k in keys] == keys and len(set(keys)) == n
    flt, selection = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path)
    assert 0 < selection.n_b < n
    assert flt.total_bits == 4_096 + flt.backup.file_bits == selection.total_bits
    variants = {
        "as stored": keys,
        "scheme": [b"http://" + k for k in keys],
        "https scheme": [b"https://" + k for k in keys],
        "www": [b"www." + k for k in keys],
        "scheme and www as str": ["https://www." + k.decode() for k in keys],
        "one trailing slash": [k + b"/" for k in keys],
        "trailing slashes": [k + b"///" for k in keys],
        "upper case and whitespace": [b"  HTTP://WWW." + k.upper() + b"//\n" for k in keys],
    }
    for label, raw in variants.items():
        answers = flt.query(raw)
        assert answers.dtype == bool and answers.shape == (n,)
        assert answers.all(), label
        # The scorer was given the canonical strings, nothing else.
        assert flt.scorer.seen[-1] == keys, label
    detail = flt.query_detail(variants["scheme"])
    assert np.array_equal(detail.scores, key_scores)
    assert np.array_equal(detail.by_model, key_scores > np.float32(selection.tau))
    assert not detail.by_model.all() and detail.present.all()

    hosts = host_keys(n)
    assert [canonicalize(k, lbf.KIND_HOST) for k in hosts] == hosts
    flt, _ = public_filter(lbf.KIND_HOST, hosts, key_scores, val_scores, tmp_path)
    for raw in ([b"www." + k for k in hosts], [k + b"." for k in hosts],
                [k.upper().decode() for k in hosts], [b" " + k + b"..\n" for k in hosts]):
        assert flt.query(raw).all()
        assert flt.scorer.seen[-1] == hosts

    # Strings that are not keys: answered by the backup filter alone, at
    # about its rate.
    others = [b"other%d.example/x" % i for i in range(4_000)]
    flt, selection = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path)
    detail = flt.query_detail(others)
    assert not detail.by_model.any()
    assert detail.present.mean() < 3 * selection.backup_fpr + 0.01
    assert flt.query([]).shape == (0,)
    with pytest.raises(TypeError):
        flt.query(b"site1.example")


def test_public_path_canonicalises_each_query_exactly_once(canonicalize, tmp_path, monkeypatch):
    n = 500
    rng = rng_for(62)
    keys = url_keys(n)
    flt, _ = public_filter(lbf.KIND_URL, keys, rng.normal(2.0, 1.0, n).astype(np.float32),
                           rng.normal(0.0, 1.0, 2_000).astype(np.float32), tmp_path)
    calls = []

    def counting(s, kind):
        calls.append((s, kind))
        return canonicalize(s, kind)

    monkeypatch.setattr(protocol.data, "canonicalize", counting)
    raw = [b"http://www." + k + b"/" for k in keys]
    assert flt.query(raw).all()
    assert calls == [(r, lbf.KIND_URL) for r in raw]


def test_zero_false_negative_check_through_the_public_path(canonicalize, tmp_path):
    n = 3_000
    rng = rng_for(63)
    keys = url_keys(n)
    key_scores = rng.normal(2.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)
    flt, selection = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path)

    report = protocol.check_zero_false_negatives(flt, keys, key_scores, 7, chunk_invariant=True)
    assert report == protocol.ZeroFNReport(n_keys=n, n_single=200, bit_identical=True,
                                           max_abs_diff=0.0)
    # One call with every key in a seeded order that differs from the build
    # order, then 200 distinct keys one at a time.
    seen = flt.scorer.seen
    order = rng_for(7)
    perm = order.permutation(n)
    singles = order.choice(n, size=200, replace=False)
    assert len(seen) == 201
    assert seen[0] == [keys[i] for i in perm] and seen[0] != keys
    assert seen[1:] == [[keys[i]] for i in singles]
    assert len({s[0] for s in seen[1:]}) == 200

    # Fewer keys than single queries: each key once, none repeated.
    few = keys[:50]
    flt_few, _ = public_filter(lbf.KIND_URL, few, key_scores[:50], val_scores, tmp_path)
    report = protocol.check_zero_false_negatives(flt_few, few, key_scores[:50], 8,
                                                 chunk_invariant=True)
    assert (report.n_keys, report.n_single) == (50, 50)
    assert sorted(s[0] for s in flt_few.scorer.seen[1:]) == sorted(few)
    report = protocol.check_zero_false_negatives(flt_few, few, key_scores[:50], 8,
                                                 chunk_invariant=True, n_single=0)
    assert report.n_single == 0

    with pytest.raises(ValueError):
        protocol.check_zero_false_negatives(flt, keys, key_scores[:-1], 7, chunk_invariant=True)
    with pytest.raises(ValueError):
        protocol.check_zero_false_negatives(flt, keys, key_scores.astype(np.float64), 7,
                                            chunk_invariant=True)


def test_zero_false_negatives_with_an_empty_backup_set(canonicalize, tmp_path):
    n = 400
    rng = rng_for(64)
    keys = host_keys(n)
    key_scores = rng.normal(30.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)
    flt, selection = public_filter(lbf.KIND_HOST, keys, key_scores, val_scores, tmp_path)
    assert selection.n_b == 0 and (flt.backup.m, flt.backup.k) == (0, 0)
    assert (tmp_path / "backup.lbff").stat().st_size == 32
    assert flt.backup.tau == selection.tau          # a header-only file still carries tau
    assert flt.total_bits == 4_096 + 256
    report = protocol.check_zero_false_negatives(flt, keys, key_scores, 3, chunk_invariant=True)
    assert (report.n_keys, report.n_single, report.bit_identical) == (n, 200, True)
    assert not flt.query([b"absent%d.example" % i for i in range(1_000)]).any()


@pytest.mark.parametrize("perturbation", ["uniform", "always down", "always up"])
def test_zero_false_negatives_when_query_logits_are_perturbed(canonicalize, tmp_path,
                                                              perturbation):
    n = 3_000
    rng = rng_for(65)
    noise = rng_for(66)
    perturb = {
        "uniform": lambda count: noise.uniform(-1e-5, 1e-5, count),
        "always down": lambda count: np.full(count, -1e-5),
        "always up": lambda count: np.full(count, 1e-5),
    }[perturbation]
    keys = url_keys(n)
    key_scores = rng.normal(2.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)
    flt, selection = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path,
                                   perturb=perturb)
    # Put keys as close above the guard band as float32 allows: the cases a
    # perturbation could turn into false negatives.
    guard = protocol.guard_threshold(selection.tau, selection.delta)
    edge = np.float32(guard)
    while float(edge) <= guard:
        edge = np.nextafter(edge, INF32)
    outside = np.flatnonzero(~protocol.backup_mask(key_scores, selection.tau, selection.delta))
    key_scores = key_scores.copy()
    key_scores[outside[:20]] = edge
    flt, moved = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path,
                               perturb=perturb)
    assert (moved.tau, moved.n_b) == (selection.tau, selection.n_b)

    raw = [b"https://www." + k + b"/" for k in keys]
    detail = flt.query_detail(raw)
    assert detail.present.all()
    assert not np.array_equal(detail.scores, key_scores)

    # Without chunk invariance only the answers are required.
    report = protocol.check_zero_false_negatives(flt, keys, key_scores, 9, chunk_invariant=False)
    assert report.bit_identical is None and (report.n_keys, report.n_single) == (n, 200)
    assert 0.0 < report.max_abs_diff <= 1.1e-5
    # With chunk invariance reported, a differing re-query score is an
    # environment error.
    with pytest.raises(lbf.EnvironmentMismatch):
        protocol.check_zero_false_negatives(flt, keys, key_scores, 9, chunk_invariant=True)


def test_without_the_guard_band_a_perturbed_logit_gives_a_false_negative(canonicalize,
                                                                         tmp_path):
    """The counter-case that shows the check has teeth: delta = 0 and keys
    scoring just above tau."""
    n = 3_000
    rng = rng_for(67)
    keys = url_keys(n)
    key_scores = rng.normal(2.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)
    selection = protocol.select_threshold(key_scores, val_scores, Fraction(1, 20), 4_096, 0.0)
    outside = np.flatnonzero(~protocol.backup_mask(key_scores, selection.tau, 0.0))
    key_scores[outside[:20]] = np.nextafter(np.float32(selection.tau), INF32)

    def down(count):
        return np.full(count, -1e-5)

    flt, moved = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path, delta=0.0,
                               perturb=down)
    assert (moved.tau, moved.n_b, moved.delta) == (selection.tau, selection.n_b, 0.0)
    with pytest.raises(lbf.FalseNegativeError):
        protocol.check_zero_false_negatives(flt, keys, key_scores, 9, chunk_invariant=False)
    # Unperturbed, the same structure has no false negative ...
    flt.scorer.perturb = None
    protocol.check_zero_false_negatives(flt, keys, key_scores, 9, chunk_invariant=True)
    # ... and with the guard band the perturbed one has none either.
    guarded, _ = public_filter(lbf.KIND_URL, keys, key_scores, val_scores, tmp_path, perturb=down)
    protocol.check_zero_false_negatives(guarded, keys, key_scores, 9, chunk_invariant=False)


def test_a_key_missing_from_the_backup_filter_is_detected(canonicalize, tmp_path):
    n = 2_000
    rng = rng_for(68)
    keys = host_keys(n)
    key_scores = rng.normal(1.0, 1.0, n).astype(np.float32)
    val_scores = rng.normal(0.0, 1.0, 5_000).astype(np.float32)
    selection = protocol.select_threshold(key_scores, val_scores, Fraction(1, 20), 4_096, DELTA)
    digests = bloom.hash_digests(keys, HASH_SEED)
    stored = np.flatnonzero(protocol.backup_mask(key_scores, selection.tau, selection.delta))
    assert stored.size > 100
    scorer = FakeScorer(lbf.KIND_HOST, dict(zip(keys, key_scores.tolist())))

    complete = protocol.LearnedFilter(
        scorer, protocol.build_backup(digests, key_scores, selection, HASH_SEED))
    protocol.check_zero_false_negatives(complete, keys, key_scores, 4, chunk_invariant=True)

    # The same filter with 40 of its keys left out (a single omission could
    # hide behind a Bloom false positive).
    kept = stored[40:]
    broken = bloom.build_filter_with_params(digests[kept], selection.m, selection.k, HASH_SEED,
                                            tau=selection.tau, delta=selection.delta)
    with pytest.raises(lbf.FalseNegativeError):
        protocol.check_zero_false_negatives(protocol.LearnedFilter(scorer, broken), keys,
                                            key_scores, 4, chunk_invariant=True)
    assert issubclass(lbf.FalseNegativeError, lbf.LBFError)


def test_learned_filter_requires_a_backup_filter_and_loads_from_files(real_bloom, tmp_path,
                                                                      monkeypatch):
    keys, val, selection = small_cell(69)
    digests = name_digests(b"key", keys.shape[0])
    scorer = FakeScorer(lbf.KIND_HOST, {}, model_bits=9_000)
    plain = bloom.build_filter(digests, keys.shape[0], 0.01, HASH_SEED)
    with pytest.raises(ValueError):
        protocol.LearnedFilter(scorer, plain)

    backup = protocol.build_backup(digests, keys, selection, HASH_SEED)
    filter_path = tmp_path / "f.lbff"
    n_bytes = bloom.write_filter(backup, filter_path)
    model_path = tmp_path / "model.f32.lbfm"
    asked = []

    def fake_load(path):
        asked.append(path)
        return scorer

    monkeypatch.setattr(models, "load_scorer", fake_load)
    flt = protocol.LearnedFilter.load(model_path, filter_path)
    assert asked == [model_path] and flt.scorer is scorer
    assert flt.backup.to_bytes() == backup.to_bytes()
    assert flt.total_bits == 9_000 + 8 * n_bytes == 9_000 + 8 * filter_path.stat().st_size
    with pytest.raises(FileNotFoundError):
        protocol.LearnedFilter.load(model_path, tmp_path / "missing.lbff")


def test_sampling_more_items_than_a_pool_holds_raises():
    sample = data.sample_indices(10, 10, 0)
    assert sorted(sample.tolist()) == list(range(10))
    with pytest.raises(lbf.DataAssertionError):
        data.sample_indices(10, 11, 0)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def test_count_rule_boundaries_are_exact():
    target = Fraction(1, 100)
    rep, low, none = protocol.COUNT_REPORTABLE, protocol.COUNT_LOW, protocol.COUNT_NOT_RUN
    assert protocol.count_status(10_000, 5_000, target) == rep
    assert protocol.count_status(9_999, 5_000, target) == low
    assert protocol.count_status(10_000, 4_999, target) == low
    assert protocol.count_status(3_000, 3_000, target) == low
    assert protocol.count_status(2_999, 5_000, target) == none
    assert protocol.count_status(10_000, 2_999, target) == none
    assert protocol.count_status(0, 0, target) == none
    # A target that is not a decimal fraction: 3/7000 of 233,334 is 100.0003.
    assert protocol.count_status(233_334, 116_667, Fraction(3, 7000)) == rep
    assert protocol.count_status(233_333, 116_667, Fraction(3, 7000)) == low
    with pytest.raises(TypeError):
        protocol.count_status(10_000, 5_000, 0.01)
    with pytest.raises(ValueError):
        protocol.count_status(-1, 5_000, target)


def test_cluster_rule():
    ok, limited = protocol.CLUSTER_OK, protocol.CLUSTER_LIMITED
    assert protocol.cluster_status(0.25, 30) == ok
    assert protocol.cluster_status(0.01, 500) == ok
    assert protocol.cluster_status(0.2500001, 30) == limited
    assert protocol.cluster_status(0.10, 29) == limited
    assert protocol.cluster_status(float("nan"), 0) == limited      # no false positive at all
    assert protocol.cluster_status(1.0, 1) == limited
    with pytest.raises(ValueError):
        protocol.cluster_status(float("nan"), 40)
    with pytest.raises(ValueError):
        protocol.cluster_status(0.1, -1)


def test_a_cell_takes_the_worst_status_over_its_seeds():
    rep, low, none = protocol.COUNT_REPORTABLE, protocol.COUNT_LOW, protocol.COUNT_NOT_RUN
    assert protocol.worst_count_status([rep, rep, rep]) == rep
    assert protocol.worst_count_status([rep, low, rep]) == low
    assert protocol.worst_count_status([low, none, rep]) == none
    ok, limited = protocol.CLUSTER_OK, protocol.CLUSTER_LIMITED
    assert protocol.worst_cluster_status([ok, ok]) == ok
    assert protocol.worst_cluster_status([ok, limited, ok]) == limited
    for call, bad in ((protocol.worst_count_status, []), (protocol.worst_count_status, ["fine"]),
                      (protocol.worst_cluster_status, []), (protocol.worst_cluster_status, [rep])):
        with pytest.raises(ValueError):
            call(bad)


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------


def test_ratio_conventions(real_bloom):
    n, total = 100_000, 800_000
    assert protocol.ratio_to_bloom(total, n, 0.01) == total / bloom.charged_bits(n, 0.01)
    assert protocol.ratio_to_bloom(total, n, 0.01) == total / (256 + 8 * math.ceil(959_296 / 8))
    assert protocol.ratio_to_bloom(total, n, 0.0) == 0.0
    assert protocol.ratio_to_bloom(total, n, 1.0) == math.inf
    # A larger FPR in the denominator is the conservative direction.
    assert protocol.ratio_to_bloom(total, n, 0.012) > protocol.ratio_to_bloom(total, n, 0.008)

    assert protocol.reference_total_bits(5_000, 0, 0.01, 1.125) == 5_000.0
    assert protocol.reference_total_bits(5_000, 1_000, 0.25, 1.125) == pytest.approx(
        5_000 + 1.125 * 1_000 * 2)
    assert protocol.reference_total_bits(5_000, 1_000, 0.25, 1.0) == pytest.approx(7_000)
    assert protocol.ratio_to_reference(7_000.0, 1_000, 1 / 1024, 1.0) == pytest.approx(0.7)
    assert protocol.ratio_to_reference(7_000.0, 1_000, 1 / 1024, 1.125) == pytest.approx(
        7_000 / 11_250)
    assert protocol.ratio_to_reference(7_000.0, 1_000, 0.0, 1.0) == 0.0
    assert protocol.ratio_to_reference(7_000.0, 1_000, 1.0, 1.0) == math.inf
    for call in (lambda: protocol.ratio_to_bloom(total, n, -0.1),
                 lambda: protocol.ratio_to_bloom(total, n, float("nan")),
                 lambda: protocol.ratio_to_reference(1.0, 10, float("nan"), 1.0),
                 lambda: protocol.ratio_to_reference(1.0, 0, 0.5, 1.0)):
        with pytest.raises(ValueError):
            call()


def test_structural_break_even():
    # g = 6 bits per key, b = 10 bits per key, M = 20,000: n* = 5,000.
    assert protocol.structural_break_even(20_000, 80_000, 100_000, 10_000) == pytest.approx(5_000)
    # At n = n* the two structures have the same size.
    n_star = protocol.structural_break_even(20_000, 80_000, 100_000, 10_000)
    assert 20_000 + 6 * n_star == pytest.approx(10 * n_star)
    assert protocol.structural_break_even(20_000, 120_000, 100_000, 10_000) == math.inf   # b == g
    assert protocol.structural_break_even(20_000, 130_000, 100_000, 10_000) == math.inf   # b < g
    assert protocol.structural_break_even(0, 60_000, 100_000, 10_000) == 0.0
    with pytest.raises(ValueError):
        protocol.structural_break_even(1, 2, 3, 0)


def test_size_condition():
    alpha = protocol.ALPHA
    assert alpha == 0.6185
    model_bits, n, fn, fp, bits = 6_400, 20_000, 0.7, 0.004, 9.6
    lhs, rhs, holds = protocol.size_condition(model_bits, n, fn, fp, bits)
    assert lhs == pytest.approx(model_bits / n + fn * bits)
    assert rhs == pytest.approx(math.log(fp + (1 - fp) * alpha ** bits) / math.log(alpha))
    assert holds == (lhs < rhs) and holds is True
    # The right-hand side is the bits per key of a Bloom filter whose FPR
    # alpha**b equals the learned filter's overall FPR.
    assert alpha ** rhs == pytest.approx(fp + (1 - fp) * alpha ** bits)
    # A model that removes nothing (Fn = 1, Fp = 0) cannot be smaller: both
    # sides are the backup filter's bits per key, plus M / n on the left.
    lhs, rhs, _ = protocol.size_condition(0, n, 1.0, 0.0, bits)
    assert lhs == bits and rhs == pytest.approx(bits, rel=1e-12)
    assert protocol.size_condition(1, n, 1.0, 0.0, bits)[2] is False
    # A large model loses whatever it filters.
    assert protocol.size_condition(10_000_000, n, 0.1, 0.001, bits)[2] is False
    # No key in the backup filter: undefined.
    lhs, rhs, holds = protocol.size_condition(model_bits, n, 0.0, fp, float("nan"))
    assert math.isnan(lhs) and math.isnan(rhs) and holds is False
    for args in ((1, 0, 0.5, 0.1, 9.0), (1, 10, 1.5, 0.1, 9.0), (1, 10, 0.5, -0.1, 9.0),
                 (1, 10, 0.5, 0.1, -1.0)):
        with pytest.raises(ValueError):
            protocol.size_condition(*args)


# ---------------------------------------------------------------------------
# Verdicts, family selection, break-even
# ---------------------------------------------------------------------------

WINS, LOSES = protocol.VERDICT_WINS, protocol.VERDICT_LOSES
LOSES_BUDGET = protocol.VERDICT_LOSES_BUDGET
INCONCLUSIVE, NOT_ASSESSED = protocol.VERDICT_INCONCLUSIVE, protocol.VERDICT_NOT_ASSESSED


def test_verdict_rule():
    yes = [True] * 5
    assert protocol.verdict([0.9, 0.95, 0.8, 0.99, 0.7], [0.6] * 5, yes) == WINS
    # One seed whose conservative ratio reaches 1 is enough to lose the win.
    assert protocol.verdict([0.9, 0.95, 1.0, 0.99, 0.7], [0.6] * 5, yes) == INCONCLUSIVE
    assert protocol.verdict([1.3] * 5, [1.1, 1.2, 1.01, 1.05, 1.3], yes) == LOSES
    assert protocol.verdict([1.3] * 5, [1.1, 1.2, 1.0, 1.05, 1.3], yes) == INCONCLUSIVE
    assert protocol.verdict([1.1, 0.9, 1.2], [0.9, 0.8, 1.1], [True] * 3) == INCONCLUSIVE
    # A cell with no false positive (rho_minus = 0) cannot lose.
    assert protocol.verdict([1.5] * 3, [1.2, 0.0, 1.2], [True] * 3) == INCONCLUSIVE
    assert protocol.verdict([math.inf] * 3, [1.2] * 3, [True] * 3) == LOSES
    # Budget-limited cells: only a "loses" verdict is relabelled.
    assert protocol.verdict([1.3] * 3, [1.1] * 3, [True] * 3, budget_limited=True) == LOSES_BUDGET
    assert protocol.verdict([0.9] * 3, [0.8] * 3, [True] * 3, budget_limited=True) == WINS
    assert protocol.verdict([1.1] * 3, [0.9] * 3, [True] * 3, budget_limited=True) == INCONCLUSIVE
    # Not assessed unless every seed is assessable; its ratios are not read.
    assert protocol.verdict([0.5] * 5, [0.4] * 5, [True, True, False, True, True]) == NOT_ASSESSED
    assert protocol.verdict([0.5, None], [0.4, None], [True, False]) == NOT_ASSESSED
    assert protocol.verdict([0.5], [0.4], [True]) == WINS

    for args in (([], [], []), ([0.5, 0.5], [0.4], [True, True]), ([0.5], [0.4], [True, True]),
                 ([0.5, None], [0.4, 0.3], [True, True]),
                 ([0.5, float("nan")], [0.4, 0.3], [True, True]),
                 ([0.4, 0.5], [0.5, 0.3], [True, True])):          # plus below minus: swapped
        with pytest.raises(ValueError):
            protocol.verdict(*args)


def test_family_selection_ties():
    assert protocol.select_family_config({"gru_8_8": (500, 100), "gru_32_16": (400, 300)}) == (
        "gru_32_16")
    assert protocol.select_family_config({"b": (400, 300), "a": (400, 200), "c": (401, 1)}) == "a"
    assert protocol.select_family_config({"gru_8_8": (400, 200), "gru_8_16": (400, 200)}) == (
        "gru_8_16")                                            # byte order: "1" < "8"
    assert protocol.select_family_config({"only": (1, 1)}) == "only"
    with pytest.raises(ValueError):
        protocol.select_family_config({})


def test_break_even_bracket_of_a_monotone_sweep():
    ns = [1_000, 2_000, 5_000, 10_000, 20_000]
    result = protocol.break_even(ns, [LOSES, LOSES, INCONCLUSIVE, WINS, WINS])
    assert result == protocol.BreakEven(
        monotone=True, lower="2000", upper="10000", lower_n=2_000, upper_n=10_000,
        unresolved=(5_000,),
        pattern="loses | loses | inconclusive | wins | wins")

    result = protocol.break_even(ns, [LOSES, NOT_ASSESSED, INCONCLUSIVE, NOT_ASSESSED, WINS])
    assert (result.lower_n, result.upper_n) == (1_000, 20_000)
    assert result.unresolved == (2_000, 5_000, 10_000) and result.monotone

    result = protocol.break_even(ns, [LOSES, LOSES, WINS, WINS, WINS])
    assert (result.lower, result.upper, result.unresolved) == ("2000", "5000", ())


def test_break_even_open_ends():
    ns = [1_000, 2_000, 5_000, 10_000]
    # No cell loses and the smallest key count already wins.
    result = protocol.break_even(ns, [WINS, WINS, WINS, WINS])
    assert (result.lower, result.upper) == ("< 1000", "1000")
    assert (result.lower_n, result.upper_n, result.unresolved) == (None, 1_000, ())
    # No cell loses; the smallest key count is merely not a win.
    result = protocol.break_even(ns, [INCONCLUSIVE, NOT_ASSESSED, WINS, WINS])
    assert (result.lower, result.upper) == ("unresolved below 5000", "5000")
    assert (result.lower_n, result.upper_n) == (None, 5_000)
    assert result.unresolved == (1_000, 2_000)
    # No cell wins and the largest key count loses.
    result = protocol.break_even(ns, [LOSES, LOSES, LOSES, LOSES])
    assert (result.lower, result.upper) == ("10000", "> 10000")
    assert (result.lower_n, result.upper_n, result.unresolved) == (10_000, None, ())
    # No cell wins; the largest key count is merely not a loss.
    result = protocol.break_even(ns, [LOSES, LOSES, INCONCLUSIVE, NOT_ASSESSED])
    assert (result.lower, result.upper) == ("2000", "unresolved above 2000")
    assert result.unresolved == (5_000, 10_000)
    # Neither.
    result = protocol.break_even(ns, [INCONCLUSIVE, NOT_ASSESSED, INCONCLUSIVE, INCONCLUSIVE])
    assert (result.lower, result.upper) == ("unresolved", "unresolved")
    assert (result.lower_n, result.upper_n) == (None, None) and result.monotone
    assert result.unresolved == tuple(ns)


def test_budget_limited_losses_are_set_aside():
    ns = [1_000, 2_000, 5_000, 10_000, 20_000]
    # They set no bracket end ...
    result = protocol.break_even(ns, [LOSES, LOSES_BUDGET, INCONCLUSIVE, WINS, WINS])
    assert (result.lower_n, result.upper_n) == (1_000, 10_000)
    assert result.unresolved == (2_000, 5_000)
    assert result.pattern == "loses | loses (budget-limited) | inconclusive | wins | wins"
    # ... cannot make a pattern non-monotone ...
    result = protocol.break_even(ns, [LOSES, WINS, LOSES_BUDGET, WINS, LOSES_BUDGET])
    assert result.monotone and (result.lower, result.upper) == ("1000", "2000")
    assert result.unresolved == (5_000, 20_000)
    # ... and are not a loss at either end of the sweep.
    result = protocol.break_even(ns, [LOSES, LOSES, LOSES, LOSES, LOSES_BUDGET])
    assert (result.lower, result.upper) == ("10000", "unresolved above 10000")
    assert result.unresolved == (20_000,)
    result = protocol.break_even(ns, [LOSES_BUDGET, WINS, WINS, WINS, WINS])
    assert (result.lower, result.upper) == ("unresolved below 2000", "2000")
    assert result.unresolved == (1_000,)
    result = protocol.break_even(ns, [LOSES_BUDGET] * 5)
    assert (result.lower, result.upper, result.lower_n, result.upper_n) == (
        "unresolved", "unresolved", None, None)
    assert result.unresolved == tuple(ns)


@pytest.mark.parametrize("verdicts", [
    [WINS, LOSES, WINS, WINS],
    [LOSES, WINS, LOSES, WINS],
    [WINS, WINS, WINS, LOSES],
    [INCONCLUSIVE, LOSES, WINS, WINS],          # not a win is not evidence of a loss
    [LOSES, WINS, INCONCLUSIVE, WINS],
    [NOT_ASSESSED, LOSES, LOSES, LOSES],
])
def test_non_monotone_patterns_get_no_bracket(verdicts):
    result = protocol.break_even([1_000, 2_000, 5_000, 10_000], verdicts)
    assert not result.monotone
    assert (result.lower, result.upper, result.lower_n, result.upper_n) == ("", "", None, None)
    assert result.unresolved == ()
    assert result.pattern == " | ".join(verdicts)


def test_break_even_rejects_bad_sweeps():
    for ns, verdicts in (
        ([1_000, 2_000], [LOSES, WINS]),                              # two key counts
        ([1_000, 2_000, 5_000], [LOSES, WINS]),                       # lengths
        ([1_000, 5_000, 2_000], [LOSES, WINS, WINS]),                 # unsorted
        ([1_000, 2_000, 2_000], [LOSES, WINS, WINS]),                 # duplicate
        ([1_000, 2_000, 5_000], [LOSES, "draw", WINS]),               # unknown verdict
    ):
        with pytest.raises(ValueError):
            protocol.break_even(ns, verdicts)


def test_the_selected_threshold_overshoots_the_target_on_average(real_bloom):
    # The selection takes the smallest total size among 49 candidates whose
    # validation counts are correlated. A candidate looks small when its
    # counted validation rate happens to fall below its true rate, so the
    # winner's true rate lies above the target on average although every
    # candidate is sized to the target with its own count. This is why
    # rho_target (size at the target, as if the target were met exactly) is
    # documented as optimistic and no verdict is formed from it: verdicts use
    # the rate measured on the test pool. Scores are normal, so the true
    # rate of a candidate is known in closed form.
    rng = np.random.Generator(np.random.PCG64(11))
    target = Fraction(1, 100)

    def true_rate(candidate):
        model_part = float(scipy.stats.norm.sf(candidate.tau))
        backup = bloom.analytic_fpr(candidate.n_b, candidate.m, candidate.k) if candidate.n_b else 0.0
        return model_part + (1.0 - model_part) * backup

    selected, all_candidates = [], []
    for _ in range(120):
        key_scores = rng.normal(2.0, 1.0, 2000).astype(np.float32)
        val_scores = rng.normal(0.0, 1.0, 5000).astype(np.float32)
        selection = protocol.select_threshold(key_scores, val_scores, target, 6400, 1e-3)
        (chosen,) = [c for c in selection.candidates if c.tau == selection.tau and c.total_bits == selection.total_bits][:1]
        selected.append(true_rate(chosen) / float(target))
        all_candidates.append(np.mean([true_rate(c) for c in selection.candidates]) / float(target))
    mean = float(np.mean(selected))
    se = float(np.std(selected) / math.sqrt(len(selected)))
    # Above the target by clearly more than the simulation noise, and by more
    # than an average candidate; but a bias of a few percent, not a failure
    # of the budget rule.
    assert mean - 3 * se > 1.0, (mean, se)
    assert mean > float(np.mean(all_candidates)) + 0.01
    assert mean < 1.15
