"""Bloom filter: sizing, hashing, construction, queries and the file format.

All inputs are synthetic (formatted counters and seeded random bytes). The
expected values are analytic: the sizing definition evaluated independently in
high-precision decimal arithmetic, the published empty-input value of the hash
function, and pure-Python integer arithmetic for probe positions.
"""

import hashlib
import math
import struct
from decimal import ROUND_CEILING, Decimal, getcontext
from fractions import Fraction

import numpy as np
import pytest
import xxhash

import lbf
from lbf import bloom

SEED = 12345
MASK64 = (1 << 64) - 1

N_GRID = (1, 2, 7, 50, 500, 1_000, 5_000, 20_000, 100_000, 1_000_000)
B_GRID = (0.999, 0.5, 0.3, 0.2, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
          0.0005, 0.00025, 1e-5, 1e-9)


def make_keys(n, tag=b"key"):
    return [b"%s-%09d.example" % (tag, i) for i in range(n)]


def py_h1_h2(string, seed):
    """The two hash words, straight from the definition, as Python ints."""
    d = xxhash.xxh3_128_intdigest(string, seed)
    return d & MASK64, (d >> 64) | 1


def py_probes(string, seed, m, k):
    h1, h2 = py_h1_h2(string, seed)
    return [((h1 + i * h2) & MASK64) % m for i in range(k)]


def exact_m_k(n, fpr, k):
    """ceil(-k n / ln(1 - fpr^(1/k))) for the float ``fpr``, in 60-digit
    decimal arithmetic."""
    getcontext().prec = 60
    root = (Decimal(fpr).ln() / k).exp()
    value = -(Decimal(k) * n) / (1 - root).ln()
    return int(value.to_integral_value(rounding=ROUND_CEILING))


# --------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------

def test_sizing_examples():
    assert bloom.size_filter(100_000, 0.01) == (959_296, 7)
    assert bloom.size_filter(20_000, 0.001) == (287_553, 10)


def test_sizing_result_types_are_python_ints():
    m, k = bloom.size_filter(np.int64(1_000), np.float64(0.01))
    assert type(m) is int and type(k) is int
    assert bloom.size_filter(1_000, Fraction(1, 100)) == bloom.size_filter(1_000, 0.01)


@pytest.mark.parametrize("fpr", [0.5, 0.01, 1e-9, 0.999])
def test_sizing_zero_keys_is_an_empty_filter(fpr):
    assert bloom.size_filter(0, fpr) == (0, 0)
    assert bloom.charged_bits(0, fpr) == 256


@pytest.mark.parametrize("fpr", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("n", [0, 1, 1_000])
def test_sizing_raises_outside_the_open_unit_interval(n, fpr):
    with pytest.raises(ValueError):
        bloom.size_filter(n, fpr)
    with pytest.raises(ValueError):
        bloom.charged_bits(n, fpr)


def test_sizing_raises_for_a_negative_key_count():
    with pytest.raises(ValueError):
        bloom.size_filter(-1, 0.01)


def test_sizing_equals_the_definition_in_high_precision():
    """S is the smallest m_k over k = 1..32, ties to the smaller k, with m_k
    evaluated independently of the float64 code."""
    for n in N_GRID:
        for fpr in B_GRID:
            best = None
            for k in range(1, bloom.K_MAX + 1):
                m_k = exact_m_k(n, fpr, k)
                if best is None or m_k < best[0]:
                    best = (m_k, k)
            assert bloom.size_filter(n, fpr) == best, (n, fpr)


def test_sizing_is_minimal_by_the_analytic_fpr():
    """The sized filter meets the target, and one bit less does not, for any
    number of probes."""
    slack = 1e-9
    for n in N_GRID:
        for fpr in B_GRID:
            m, k = bloom.size_filter(n, fpr)
            assert 1 <= k <= bloom.K_MAX
            assert bloom.analytic_fpr(n, m, k) <= fpr * (1 + slack), (n, fpr)
            if m > 1:
                for other in range(1, bloom.K_MAX + 1):
                    assert bloom.analytic_fpr(n, m - 1, other) > fpr * (1 - slack), (n, fpr, other)
            # A tie would have gone to the smaller k: no smaller k meets the
            # target with the same m.
            for other in range(1, k):
                assert bloom.analytic_fpr(n, m, other) > fpr * (1 - slack), (n, fpr, other)


def test_sizing_probe_count_is_floor_or_ceil_of_log2():
    for n in N_GRID:
        if n < 500:
            # With a few dozen keys or fewer, several k give the same integer
            # m and the tie goes to the smaller k, which can lie below the
            # floor. The definition, not this property, is what S implements.
            continue
        for fpr in B_GRID:
            _m, k = bloom.size_filter(n, fpr)
            ideal = math.log2(1.0 / fpr)
            assert k in (max(1, math.floor(ideal)), max(1, math.ceil(ideal))), (n, fpr, k)


def test_sizing_is_monotone_on_a_grid():
    ns = sorted(set(N_GRID) | {3, 10, 99, 100, 101, 999, 1_001, 19_999, 20_001, 300_000})
    fprs = sorted(set(B_GRID) | {0.9, 0.1, 0.0999, 0.011, 0.0101, 0.0099, 1e-3 + 1e-9})
    table = {(n, b): bloom.size_filter(n, b)[0] for n in ns for b in fprs}
    for b in fprs:
        for lo, hi in zip(ns, ns[1:]):
            assert table[(lo, b)] <= table[(hi, b)], ("non-decreasing in n", lo, hi, b)
            assert bloom.charged_bits(lo, b) <= bloom.charged_bits(hi, b)
    for n in ns:
        for lo, hi in zip(fprs, fprs[1:]):
            assert table[(n, lo)] >= table[(n, hi)], ("non-increasing in B", n, lo, hi)
            assert bloom.charged_bits(n, lo) >= bloom.charged_bits(n, hi)
    # Zero keys is below everything.
    assert all(m >= 1 for m in table.values())


def test_sizing_at_extreme_rates():
    # fpr ** (1 / k) rounds to 1.0 for large k: those k are skipped, k = 1 is left.
    near_one = math.nextafter(1.0, 0.0)
    m, k = bloom.size_filter(1_000, near_one)
    assert k == 1 and m >= 1
    assert bloom.analytic_fpr(1_000, m, k) <= near_one
    # -k n / log1p(...) overflows for small k: those k are skipped.
    m, k = bloom.size_filter(1_000, 1e-320)
    assert k == bloom.K_MAX and m > 1_000


def test_charged_bits_and_file_bits():
    assert bloom.filter_file_bits(0) == 256
    assert bloom.filter_file_bits(1) == 264
    assert bloom.filter_file_bits(8) == 264
    assert bloom.filter_file_bits(9) == 272
    for m in (7, 64, 959_296, 287_553):
        assert bloom.filter_file_bits(m) == 256 + 8 * math.ceil(m / 8)
    assert bloom.charged_bits(100_000, 0.01) == 256 + 959_296
    assert bloom.charged_bits(20_000, 0.001) == 256 + 8 * math.ceil(287_553 / 8)
    with pytest.raises(ValueError):
        bloom.filter_file_bits(-1)


def test_analytic_fpr():
    assert bloom.analytic_fpr(0, 0, 0) == 0.0
    assert bloom.analytic_fpr(0, 100, 3) == 0.0
    assert bloom.analytic_fpr(10, 100, 3) == pytest.approx((1 - math.exp(-0.3)) ** 3, rel=1e-14)
    # The classical optimum: m / n = k / ln 2 gives 2 ** -k.
    assert bloom.analytic_fpr(1_000_000, round(7e6 / math.log(2)), 7) == pytest.approx(2.0 ** -7, rel=1e-6)
    for bad in [(1, 0, 3), (1, 100, 0), (1, 0, 0), (-1, 10, 1), (1, -10, 1), (1, 10, -1)]:
        with pytest.raises(ValueError):
            bloom.analytic_fpr(*bad)


def test_reference_lines():
    assert (bloom.C_BLOOM, bloom.C_FUSE, bloom.C_INFO) == (1.4427, 1.125, 1.0)
    assert bloom.reference_bits(1_000, 0.25, bloom.C_INFO) == 2_000.0
    assert bloom.reference_bits(1_000, 1 / 1024, bloom.C_FUSE) == pytest.approx(11_250.0, rel=1e-12)
    assert bloom.reference_bits(1_000, 0.5, bloom.C_BLOOM) == pytest.approx(1_442.7, rel=1e-12)
    assert bloom.reference_bits(0, 0.01, bloom.C_BLOOM) == 0.0
    assert bloom.reference_bits(1_000, 1.0, bloom.C_BLOOM) == 0.0
    for eps in (0.0, -0.5, 1.0001, float("nan")):
        with pytest.raises(ValueError):
            bloom.reference_bits(10, eps, bloom.C_INFO)
    with pytest.raises(ValueError):
        bloom.reference_bits(-1, 0.5, bloom.C_INFO)
    # The built filter is never below the classical line by more than rounding
    # of k, and never below the information bound.
    for n in (1_000, 100_000):
        for fpr in (0.05, 0.01, 0.001):
            m, _k = bloom.size_filter(n, fpr)
            assert m >= bloom.reference_bits(n, fpr, bloom.C_INFO)
            assert m >= 0.999 * bloom.reference_bits(n, fpr, bloom.C_BLOOM)
            assert m <= 1.05 * bloom.reference_bits(n, fpr, bloom.C_BLOOM) + 1


# --------------------------------------------------------------------------
# Hashing and probes
# --------------------------------------------------------------------------

def test_hash_of_the_empty_string_is_the_published_xxh3_128_value():
    # XXH3_128bits("") with seed 0 is 0x99aa06d3014798d8_6001c324468d497f.
    digests = bloom.hash_digests([b""], 0)
    assert digests.dtype == np.uint64 and digests.shape == (1, 2)
    assert int(digests[0, 0]) == 0x6001C324468D497F                # low 64 bits
    assert int(digests[0, 1]) == 0x99AA06D3014798D8 | 1            # high 64 bits, made odd


@pytest.mark.parametrize("seed", [0, 1, SEED, 2**32 - 1, 2**32, 2**63 + 5, 2**64 - 1])
def test_hash_digests_follow_the_definition(seed):
    rng = np.random.Generator(np.random.PCG64(7))
    strings = [b"", b"a", b"abc", "ünï.example".encode()] + [
        rng.bytes(int(length)) for length in rng.integers(0, 300, size=300)
    ]
    digests = bloom.hash_digests(strings, seed)
    assert digests.dtype == np.uint64 and digests.shape == (len(strings), 2)
    for row, string in zip(digests, strings):
        assert (int(row[0]), int(row[1])) == py_h1_h2(string, seed)
    assert (digests[:, 1] & np.uint64(1)).all(), "h2 must be odd"


def test_hash_uses_all_64_bits_of_the_seed():
    a = bloom.hash_digests([b"abc"], 5)
    b = bloom.hash_digests([b"abc"], 2**63 + 5)
    c = bloom.hash_digests([b"abc"], 2**32 + 5)
    assert not np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(b, c)


def test_hash_digests_edge_cases():
    empty = bloom.hash_digests([], SEED)
    assert empty.dtype == np.uint64 and empty.shape == (0, 2)
    for bad_seed in (-1, 2**64):
        with pytest.raises(ValueError):
            bloom.hash_digests([b"a"], bad_seed)
    with pytest.raises(TypeError):
        bloom.hash_digests(["a-str-is-not-bytes"], SEED)
    # Any sequence of bytes works, and the result is a fresh writable array.
    as_tuple = bloom.hash_digests((b"a", b"b"), SEED)
    as_array = bloom.hash_digests(np.array([b"a", b"b"], dtype=object), SEED)
    assert np.array_equal(as_tuple, as_array)


@pytest.mark.parametrize("m,k", [(1, 1), (2, 3), (64, 5), (1_000_003, 7), (2**40 + 1, 4), (2**64 - 1, 3)])
def test_probe_positions_follow_the_definition(m, k):
    strings = make_keys(200)
    digests = bloom.hash_digests(strings, SEED)
    positions = bloom.probe_positions(digests, m, k)
    assert positions.dtype == np.uint64 and positions.shape == (200, k)
    for row, string in zip(positions, strings):
        assert [int(p) for p in row] == py_probes(string, SEED, m, k)


def test_probe_positions_wrap_modulo_two_to_the_64():
    digests = np.array([[MASK64 - 2, MASK64]], dtype=np.uint64)
    expect = [((MASK64 - 2 + i * MASK64) & MASK64) % 1_000 for i in range(6)]
    assert [int(p) for p in bloom.probe_positions(digests, 1_000, 6)[0]] == expect


def test_probe_positions_reject_bad_arguments():
    good = bloom.hash_digests(make_keys(4), SEED)
    for m, k in [(0, 1), (1, 0), (-5, 2), (2**64, 2)]:
        with pytest.raises(ValueError):
            bloom.probe_positions(good, m, k)
    for bad in (good.astype(np.int64), good[:, :1], good.reshape(-1), good.tolist()):
        with pytest.raises(ValueError):
            bloom.probe_positions(bad, 100, 2)
    assert bloom.probe_positions(good[:0], 100, 2).shape == (0, 2)


# --------------------------------------------------------------------------
# Construction and queries
# --------------------------------------------------------------------------

def test_bit_layout_is_lsb_first_within_each_byte():
    strings = make_keys(40)
    m, k = 1_003, 5
    flt = bloom.build_filter_with_params(bloom.hash_digests(strings, SEED), m, k, SEED)
    expect = bytearray(math.ceil(m / 8))
    for string in strings:
        for j in py_probes(string, SEED, m, k):
            expect[j >> 3] |= 1 << (j & 7)
    assert flt.bits.dtype == np.uint8
    assert flt.bits.tobytes() == bytes(expect)
    assert (flt.m, flt.k, flt.seed) == (m, k, SEED)


def test_contains_agrees_with_a_bit_by_bit_reference():
    # A crowded filter, so that queries end at every probe index.
    keys = make_keys(300)
    m, k = 2_000, 6
    flt = bloom.build_filter_with_params(bloom.hash_digests(keys, SEED), m, k, SEED)
    queries = make_keys(150) + make_keys(5_000, tag=b"other")
    raw = flt.bits.tobytes()
    expect = [
        all(raw[j >> 3] >> (j & 7) & 1 for j in py_probes(q, SEED, m, k)) for q in queries
    ]
    got = flt.contains_strings(queries)
    assert got.dtype == np.bool_ and got.shape == (len(queries),)
    assert got.tolist() == expect
    assert 0 < sum(expect[150:]) < 5_000, "the reference must see both answers"
    assert np.array_equal(got, flt.contains(bloom.hash_digests(queries, SEED)))
    assert flt.contains(bloom.hash_digests([], SEED)).shape == (0,)


@pytest.fixture(scope="module")
def pool():
    keys = make_keys(100_000)
    return {
        "keys": keys,
        "key_digests": bloom.hash_digests(keys, SEED),
        "random_digests": bloom.random_query_digests(1_000_000, 2024, SEED),
    }


@pytest.mark.parametrize("n", [20_000, 100_000])
@pytest.mark.parametrize("fpr", [0.05, 0.01, 0.001])
def test_empirical_fpr_no_false_negatives_and_round_trip(pool, n, fpr, tmp_path):
    digests = pool["key_digests"][:n]
    flt = bloom.build_filter(digests, n, fpr, SEED)
    assert (flt.m, flt.k) == bloom.size_filter(n, fpr)
    assert math.isnan(flt.tau) and flt.delta == 0.0

    # Zero false negatives, also in another order and one key at a time.
    assert flt.contains(digests).all()
    order = np.random.Generator(np.random.PCG64(3)).permutation(n)
    assert flt.contains(digests[order]).all()
    assert flt.contains_strings(pool["keys"][:50]).all()
    assert all(flt.contains(digests[i:i + 1])[0] for i in range(50))

    # Empirical FPR on 10^6 random strings: within 4 binomial standard
    # deviations plus 6% of the analytic value.
    queries = pool["random_digests"]
    n_q = queries.shape[0]
    assert n_q == 1_000_000
    analytic = bloom.analytic_fpr(n, flt.m, flt.k)
    assert fpr * 0.999 < analytic <= fpr * (1 + 1e-9)
    measured = int(flt.contains(queries).sum()) / n_q
    allowance = 4 * math.sqrt(analytic * (1 - analytic) / n_q) + 0.06 * analytic
    assert abs(measured - analytic) <= allowance, (measured, analytic, allowance)

    # File round trip, bit-exact.
    path = tmp_path / "f.lbff"
    written = bloom.write_filter(flt, path)
    data = path.read_bytes()
    assert written == len(data) == 32 + math.ceil(flt.m / 8)
    assert 8 * len(data) == flt.file_bits == bloom.charged_bits(n, fpr)
    assert data == flt.to_bytes()
    back = bloom.read_filter(path)
    assert back.to_bytes() == data
    assert back == flt
    assert back.sha256() == flt.sha256() == hashlib.sha256(data).hexdigest()
    assert np.array_equal(back.contains(queries[:20_000]), flt.contains(queries[:20_000]))
    assert back.contains(digests).all()


def test_a_backup_filter_carries_tau_and_delta_as_float32(tmp_path):
    keys = make_keys(1_000)
    digests = bloom.hash_digests(keys, SEED)
    flt = bloom.build_filter(digests, 1_000, 0.02, SEED, tau=0.1, delta=1e-3)
    assert flt.tau == float(np.float32(0.1)) and flt.delta == float(np.float32(1e-3))
    path = tmp_path / "backup.lbff"
    bloom.write_filter(flt, path)
    data = path.read_bytes()
    magic, version, k, m, seed, tau, delta = struct.unpack_from("<IHHQQff", data, 0)
    assert data[:4] == b"LBFF"
    assert (magic, version) == (bloom.FILTER_MAGIC, 1)
    assert (m, k) == bloom.size_filter(1_000, 0.02) == (flt.m, flt.k)
    assert seed == SEED
    assert struct.pack("<f", tau) == np.float32(0.1).tobytes()
    assert struct.pack("<f", delta) == np.float32(1e-3).tobytes()
    assert len(data) == 32 + math.ceil(m / 8)
    back = bloom.read_filter(path)
    assert (back.m, back.k, back.seed, back.tau, back.delta) == (flt.m, flt.k, SEED, flt.tau, flt.delta)
    assert back == flt and back.contains(digests).all()
    # The same keys with another tau give another file but the same bit array.
    other = bloom.build_filter(digests, 1_000, 0.02, SEED, tau=0.2, delta=1e-3)
    assert other != flt and other.sha256() != flt.sha256()
    assert np.array_equal(other.bits, flt.bits)


def test_a_plain_filter_stores_nan_tau_and_zero_delta():
    flt = bloom.build_filter(bloom.hash_digests(make_keys(10), SEED), 10, 0.1, SEED)
    data = flt.to_bytes()
    tau, delta = struct.unpack_from("<ff", data, 24)
    assert math.isnan(tau) and delta == 0.0
    again = bloom.build_filter(bloom.hash_digests(make_keys(10), SEED), 10, 0.1, SEED)
    assert again == flt, "two plain filters with the same content compare equal"


def test_the_seed_is_stored_as_64_bits():
    seed = 2**64 - 3
    digests = bloom.hash_digests(make_keys(10), seed)
    flt = bloom.build_filter(digests, 10, 0.1, seed)
    back = bloom.filter_from_bytes(flt.to_bytes())
    assert back.seed == seed
    assert back.contains_strings(make_keys(10)).all()


@pytest.mark.parametrize("given", [0, 1, 999, 1_001, 2_000])
def test_inserting_a_different_number_of_keys_than_sized_raises(given):
    digests = bloom.hash_digests(make_keys(given), SEED)
    with pytest.raises(lbf.SizeAssertionError):
        bloom.build_filter(digests, 1_000, 0.01, SEED)


def test_a_non_empty_set_cannot_go_into_a_filter_sized_for_zero_keys():
    digests = bloom.hash_digests(make_keys(3), SEED)
    with pytest.raises(lbf.SizeAssertionError):
        bloom.build_filter(digests, 0, 0.01, SEED)


def test_build_filter_checks_its_arguments():
    digests = bloom.hash_digests(make_keys(10), SEED)
    for fpr in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError):
            bloom.build_filter(digests, 10, fpr, SEED)
    for bad in (digests.astype(np.int64), digests[:, 0], digests.tolist()):
        with pytest.raises(ValueError):
            bloom.build_filter(bad, 10, 0.01, SEED)
    for seed in (-1, 2**64):
        with pytest.raises(ValueError):
            bloom.build_filter(digests, 10, 0.01, seed)
    for delta in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            bloom.build_filter(digests, 10, 0.01, SEED, tau=0.0, delta=delta)


def test_build_filter_with_params_checks_its_arguments():
    digests = bloom.hash_digests(make_keys(10), SEED)
    for m, k in [(0, 3), (100, 0), (100, 65_536), (2**64, 3), (-8, 3)]:
        with pytest.raises(ValueError):
            bloom.build_filter_with_params(digests, m, k, SEED)
    with pytest.raises(ValueError):
        bloom.build_filter_with_params(digests, 0, 0, SEED)   # keys but no bits
    for bad in (digests.astype(np.int64), digests[:, :1]):
        with pytest.raises(ValueError):
            bloom.build_filter_with_params(bad, 100, 3, SEED)
    # Rebuilding from recorded header fields reproduces the file.
    flt = bloom.build_filter(digests, 10, 0.01, SEED, tau=-1.5, delta=1e-3)
    again = bloom.build_filter_with_params(digests, flt.m, flt.k, flt.seed, tau=flt.tau, delta=flt.delta)
    assert again.to_bytes() == flt.to_bytes()
    # Insertion order does not matter.
    shuffled = bloom.build_filter(digests[::-1].copy(), 10, 0.01, SEED, tau=-1.5, delta=1e-3)
    assert shuffled.to_bytes() == flt.to_bytes()


def test_a_filter_with_zero_keys_builds_round_trips_and_answers_absent(tmp_path, pool):
    empty = bloom.hash_digests([], SEED)
    for kwargs in ({}, {"tau": 3.25, "delta": 1e-3}):
        flt = bloom.build_filter(empty, 0, 0.01, SEED, **kwargs)
        assert (flt.m, flt.k) == (0, 0)
        assert flt.bits.shape == (0,)
        assert flt.file_bits == 256
        path = tmp_path / "empty.lbff"
        assert bloom.write_filter(flt, path) == 32
        assert path.stat().st_size == 32
        back = bloom.read_filter(path)
        assert back == flt and back.to_bytes() == path.read_bytes()
        assert (back.m, back.k) == (0, 0)
        for f in (flt, back):
            answers = f.contains(pool["random_digests"][:100_000])
            assert answers.dtype == np.bool_ and answers.shape == (100_000,)
            assert not answers.any()
            assert not f.contains(pool["key_digests"][:1_000]).any()
            assert not f.contains_strings([b"", b"anything"]).any()
            assert f.contains(empty).shape == (0,)
    rebuilt = bloom.build_filter_with_params(empty, 0, 0, SEED)
    assert rebuilt == bloom.build_filter(empty, 0, 0.5, SEED)


def test_the_bit_array_is_read_only():
    flt = bloom.build_filter(bloom.hash_digests(make_keys(10), SEED), 10, 0.1, SEED)
    for f in (flt, bloom.filter_from_bytes(flt.to_bytes())):
        with pytest.raises(ValueError):
            f.bits[0] = 255
        with pytest.raises(Exception):
            f.m = 1


def test_contains_rejects_malformed_digests():
    flt = bloom.build_filter(bloom.hash_digests(make_keys(10), SEED), 10, 0.1, SEED)
    good = bloom.hash_digests(make_keys(3), SEED)
    for bad in (good.astype(np.int64), good[:, 0], good.tolist()):
        with pytest.raises(ValueError):
            flt.contains(bad)


# --------------------------------------------------------------------------
# File format
# --------------------------------------------------------------------------

def _valid_file(n=100, fpr=0.03, **kwargs):
    digests = bloom.hash_digests(make_keys(n), SEED)
    return bloom.build_filter(digests, n, fpr, SEED, **kwargs).to_bytes()


def test_malformed_filter_files_are_rejected(tmp_path):
    data = _valid_file()
    m = struct.unpack_from("<Q", data, 8)[0]
    assert m % 8 != 0, "the example needs spare bits in its last byte"
    assert bloom.filter_from_bytes(data).to_bytes() == data

    bad = {
        "magic": b"XBFF" + data[4:],
        "version": data[:4] + struct.pack("<H", 2) + data[6:],
        "one byte more": data + b"\x00",
        "one byte less": data[:-1],
        "header only": data[:32],
        "truncated header": data[:31],
        "empty": b"",
        "m larger than the array": data[:8] + struct.pack("<Q", m + 8) + data[16:],
        "m smaller than the array": data[:8] + struct.pack("<Q", m - 8) + data[16:],
        "k zero with bits": data[:6] + struct.pack("<H", 0) + data[8:],
        "bit above m": data[:-1] + bytes([data[-1] | 0x80]),
        "negative delta": data[:28] + struct.pack("<f", -1.0) + data[32:],
        "nan delta": data[:28] + struct.pack("<f", float("nan")) + data[32:],
    }
    for name, blob in bad.items():
        with pytest.raises(lbf.FormatError):
            bloom.filter_from_bytes(blob)
        path = tmp_path / "bad.lbff"
        path.write_bytes(blob)
        with pytest.raises(lbf.FormatError):
            bloom.read_filter(path)

    empty = _valid_file(n=0)
    assert len(empty) == 32
    with pytest.raises(lbf.FormatError):   # probes but no bits
        bloom.filter_from_bytes(empty[:6] + struct.pack("<H", 3) + empty[8:])
    with pytest.raises(lbf.FormatError):
        bloom.filter_from_bytes(empty + b"\x00")


def test_reading_accepts_exactly_what_it_can_write_back():
    # A NaN tau with another bit pattern either survives bit for bit or is refused.
    data = _valid_file()
    odd_nan = data[:24] + bytes.fromhex("010080ff") + data[28:]
    try:
        back = bloom.filter_from_bytes(odd_nan)
    except lbf.FormatError:
        pass
    else:
        assert back.to_bytes() == odd_nan
    # Infinite thresholds are representable and round-trip.
    for tau in (float("inf"), -float("inf"), 1e-45, -0.0):
        blob = _valid_file(tau=tau, delta=1e-3)
        assert bloom.filter_from_bytes(blob).to_bytes() == blob


def test_read_filter_of_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        bloom.read_filter(tmp_path / "absent.lbff")


def test_write_filter_replaces_atomically_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "f.lbff"
    first = bloom.build_filter(bloom.hash_digests(make_keys(10), SEED), 10, 0.1, SEED)
    second = bloom.build_filter(bloom.hash_digests(make_keys(500), SEED), 500, 0.01, SEED)
    bloom.write_filter(first, path)
    bloom.write_filter(second, path)
    assert path.read_bytes() == second.to_bytes()
    assert [p.name for p in tmp_path.iterdir()] == ["f.lbff"]
    with pytest.raises(FileNotFoundError):
        bloom.write_filter(first, tmp_path / "no-such-dir" / "f.lbff")
    assert [p.name for p in tmp_path.iterdir()] == ["f.lbff"]


# --------------------------------------------------------------------------
# Random query strings
# --------------------------------------------------------------------------

def test_random_query_digests_follow_the_definition():
    n = 1_000
    stream = np.random.Generator(np.random.PCG64(99)).bytes(16 * n)
    strings = [stream[16 * i:16 * i + 16] for i in range(n)]
    got = bloom.random_query_digests(n, 99, SEED)
    assert got.dtype == np.uint64 and got.shape == (n, 2)
    assert np.array_equal(got, bloom.hash_digests(strings, SEED))
    assert np.array_equal(got, bloom.random_query_digests(n, 99, SEED))
    assert not np.array_equal(got, bloom.random_query_digests(n, 100, SEED))
    assert not np.array_equal(got, bloom.random_query_digests(n, 99, SEED + 1))
    # A shorter request is a prefix of a longer one.
    assert np.array_equal(got[:10], bloom.random_query_digests(10, 99, SEED))
    assert bloom.random_query_digests(0, 99, SEED).shape == (0, 2)
    with pytest.raises(ValueError):
        bloom.random_query_digests(-1, 99, SEED)


def test_small_filters_at_low_rates_pass_more_than_the_analytic_rate():
    # Double hashing gives each key an arithmetic progression of probe
    # positions. Two strings whose progressions coincide always collide, which
    # the analytic rate (independent positions) does not count; the excess
    # matters when the filter is small and the rate is low. This is what the
    # wider self-check allowance for small key counts is for, and why the
    # smallest key count of a sweep is not lowered without re-deriving that
    # allowance. The numbers below are of the hash scheme, measured on random
    # strings; no data is involved.
    queries = bloom.random_query_digests(1_000_000, 77, SEED)

    def pooled_ratio(n, eps, seeds):
        passed, analytic = 0, None
        for seed in seeds:
            digests = bloom.hash_digests(make_keys(n, b"small-%d" % seed), SEED)
            flt = bloom.build_filter(digests, n, eps, SEED)
            analytic = bloom.analytic_fpr(n, flt.m, flt.k)
            passed += int(flt.contains(queries).sum())
        expected = analytic * len(seeds) * queries.shape[0]
        return passed / expected, 1.0 / math.sqrt(expected)

    # 1,000 keys at 0.05%: the realised rate is several percent above the
    # analytic one (about 40 filters x 10^6 queries: binomial sd about 0.7%).
    ratio, sd = pooled_ratio(1_000, 0.0005, range(40))
    assert sd < 0.008
    assert 1.0 + 3 * sd < ratio < 1.09, ratio
    # 20,000 keys at 1%: no excess beyond noise.
    ratio, sd = pooled_ratio(20_000, 0.01, range(4))
    assert sd < 0.006 and abs(ratio - 1.0) < 4 * sd, ratio
    # A filter of a few bits is far from its analytic rate.
    m, k = bloom.size_filter(1, 0.01)
    assert (m, k) == (10, 5)
    passed = 0
    for seed in range(20):
        flt = bloom.build_filter(bloom.hash_digests(make_keys(1, b"one-%d" % seed), SEED), 1, 0.01, SEED)
        passed += int(flt.contains(queries).sum())
    assert passed / (20 * queries.shape[0]) > 2 * bloom.analytic_fpr(1, m, k)
