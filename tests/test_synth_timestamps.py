"""Tests of the timestamp toy generator and its oracle.

The data is generated in the test; expected values are the rule itself,
written out independently with ``datetime``, and analytic tolerances.
"""

import datetime
import math

import numpy as np
import pytest

import lbf
from lbf import synth_timestamps as st

START = datetime.datetime(2010, 1, 1)
END = datetime.datetime(2020, 4, 1)

#: Two-sided 99.9% point of the standard normal distribution.
Z_999 = 3.2905


def rule(moment: datetime.datetime) -> bool:
    """The rule of the toy, read off the window table with ``datetime``."""
    second_of_day = moment.hour * 3600 + moment.minute * 60 + moment.second
    return any(start <= second_of_day < end for start, end in st.WINDOWS[moment.weekday()])


def moments(seconds):
    return [START + datetime.timedelta(seconds=int(s)) for s in seconds]


@pytest.fixture(scope="module")
def drawn():
    """One dataset at the default class sizes."""
    return st.generate(20_240_101)


def test_range_and_class_sizes():
    total = int((END - START).total_seconds())
    assert st.range_seconds() == total
    inside, outside = st.class_sizes()
    assert inside + outside == total
    # count the in-window seconds day by day, independently of the generator
    per_weekday = st.window_seconds_per_weekday()
    assert per_weekday.dtype == np.int64 and per_weekday.shape == (7,)
    assert per_weekday.tolist() == [sum(e - s for s, e in st.WINDOWS[d]) for d in range(7)]
    days = total // 86_400
    assert total % 86_400 == 0
    expected = sum(int(per_weekday[(START + datetime.timedelta(days=d)).weekday()]) for d in range(days))
    assert inside == expected
    assert 0.15 < inside / total < 0.17      # "about 16% of all seconds are in-window"


def test_rule_matches_datetime_on_a_whole_week_and_at_the_range_ends():
    week = np.arange(7 * 86_400, dtype=np.int64)
    got = st.in_window(week)
    assert got.dtype == np.bool_ and got.shape == week.shape
    expected = np.zeros(week.shape[0], dtype=bool)
    for day in range(7):
        weekday = (START + datetime.timedelta(days=day)).weekday()
        for start, end in st.WINDOWS[weekday]:
            expected[day * 86_400 + start:day * 86_400 + end] = True
    assert np.array_equal(got, expected)
    assert st.weekday(week[::86_400]).tolist() == [(START + datetime.timedelta(days=d)).weekday() for d in range(7)]
    # a later stretch, checked second by second against datetime
    offset = 2_345 * 86_400 + 40_000
    stretch = np.arange(offset, offset + 30_000, dtype=np.int64)
    assert st.in_window(stretch).tolist() == [rule(m) for m in moments(stretch)]
    assert st.weekday(stretch[::5000]).tolist() == [m.weekday() for m in moments(stretch[::5000])]
    last = st.range_seconds() - 1
    assert bool(st.in_window(np.array([last]))[0]) == rule(START + datetime.timedelta(seconds=last))
    for outside in (-1, st.range_seconds()):
        with pytest.raises(ValueError):
            st.in_window(np.array([outside], dtype=np.int64))


def test_windows_are_half_open():
    monday = next(d for d in range(7) if (START + datetime.timedelta(days=d)).weekday() == 0)
    for start, end in st.WINDOWS[0]:
        base = monday * 86_400
        probe = np.array([base + start - 1, base + start, base + end - 1, base + end], dtype=np.int64)
        assert st.in_window(probe).tolist() == [False, True, True, False]


def test_text_form_round_trip_and_agreement_with_datetime():
    generator = np.random.Generator(np.random.PCG64(1))
    seconds = np.concatenate([
        generator.integers(0, st.range_seconds(), 20_000),
        np.array([0, 1, 59, 60, 86_399, 86_400, st.range_seconds() - 1]),
    ]).astype(np.int64)
    text = st.format_timestamps(seconds)
    assert all(isinstance(t, bytes) and len(t) == st.TIMESTAMP_BYTES for t in text)
    assert text == [m.strftime(st.TIMESTAMP_FORMAT).encode("ascii") for m in moments(seconds)]
    assert text[-7] == b"2010-01-01 00:00:00" and text[-1] == b"2020-03-31 23:59:59"
    parsed = st.parse_timestamps(text)
    assert parsed.dtype == np.int64 and np.array_equal(parsed, seconds)
    assert st.format_timestamps(np.zeros(0, dtype=np.int64)) == []
    assert st.parse_timestamps([]).shape == (0,)
    # leap days are in the calendar
    assert st.format_timestamps(st.parse_timestamps([b"2012-02-29 12:00:00", b"2016-02-29 00:00:00"])) == [
        b"2012-02-29 12:00:00", b"2016-02-29 00:00:00",
    ]
    # text order is time order, so sorted timestamps are sorted strings
    ordered = st.format_timestamps(np.sort(seconds))
    assert ordered == sorted(ordered)


@pytest.mark.parametrize("bad", [
    b"2015-06-01T11:00:00",      # ISO separator
    b"2015-06-01 11:00",         # too short
    b"2015-06-01 11:00:00 ",     # too long
    b"2015-6-01 11:00:00x",      # 19 bytes, wrong shape
    b"2015/06/01 11:00:00",
    b"2015-06-01 11.00.00",
    b"2015-06-0a 11:00:00",
    b"2015-13-01 11:00:00",      # month
    b"2015-00-10 11:00:00",
    b"2015-02-29 11:00:00",      # not a leap year
    b"2015-04-31 11:00:00",
    b"2015-06-00 11:00:00",
    b"2015-06-01 24:00:00",      # time of day
    b"2015-06-01 11:60:00",
    b"2015-06-01 11:00:60",
    b"2009-12-31 23:59:59",      # before the range
    b"2020-04-01 00:00:00",      # the end of the range is excluded
    b"2031-01-01 00:00:00",
])
def test_parse_rejects_what_is_not_a_timestamp_of_the_range(bad):
    with pytest.raises(ValueError):
        st.parse_timestamps([b"2015-06-01 11:00:00", bad])
    with pytest.raises(ValueError):
        st.oracle([bad])


def test_parse_rejects_non_bytes():
    with pytest.raises(ValueError):
        st.parse_timestamps(["2015-06-01 11:00:00"])


def test_class_sizes_are_fixed_and_classes_disjoint(drawn):
    assert drawn.keys.shape == (st.N_KEYS,) and drawn.nonkeys.shape == (st.N_NONKEYS,) and drawn.w.shape == (st.N_W,)
    for array in (drawn.keys, drawn.nonkeys, drawn.w):
        assert array.dtype == np.int64
        assert np.all(np.diff(array) > 0)                    # sorted, no duplicates
        assert array[0] >= 0 and array[-1] < st.range_seconds()
    assert np.intersect1d(drawn.keys, drawn.w).size == 0
    assert np.intersect1d(drawn.keys, drawn.nonkeys).size == 0
    assert np.intersect1d(drawn.w, drawn.nonkeys).size == 0


def test_every_key_in_window_every_nonkey_out_every_w_in_and_not_a_key(drawn):
    assert bool(np.all(st.in_window(drawn.keys)))
    assert not bool(np.any(st.in_window(drawn.nonkeys)))
    assert bool(np.all(st.in_window(drawn.w)))
    assert not set(drawn.w.tolist()) & set(drawn.keys.tolist())
    # the same statements through the text form and datetime, on a sample of each class
    generator = np.random.Generator(np.random.PCG64(2))
    for array, expected in ((drawn.keys, True), (drawn.nonkeys, False), (drawn.w, True)):
        sample = array[generator.choice(array.shape[0], 5000, replace=False)]
        text = st.format_timestamps(sample)
        parsed = [datetime.datetime.strptime(t.decode("ascii"), st.TIMESTAMP_FORMAT) for t in text]
        assert all(START <= moment < END for moment in parsed)
        assert all(rule(moment) is expected for moment in parsed)


def test_oracle_has_no_false_negative_no_false_positive_and_accepts_w(drawn):
    keys = st.oracle(st.format_timestamps(drawn.keys))
    nonkeys = st.oracle(st.format_timestamps(drawn.nonkeys))
    w = st.oracle(st.format_timestamps(drawn.w))
    assert keys.dtype == np.bool_
    assert int(np.count_nonzero(~keys)) == 0                    # Fn = 0 on keys
    assert int(np.count_nonzero(nonkeys)) == 0                  # Fp = 0 on non-keys
    assert int(np.count_nonzero(w)) == drawn.w.shape[0]         # Fp = 1 on W


def binomial_tolerance(n, p):
    return Z_999 * math.sqrt(n * p * (1 - p))


def test_weekday_key_counts_are_proportional_to_window_length(drawn):
    lengths = st.window_seconds_per_weekday().astype(np.float64)
    shares = lengths / lengths.sum()
    for label, array in (("keys", drawn.keys), ("w", drawn.w)):
        counts = np.bincount(st.weekday(array), minlength=7)
        n = array.shape[0]
        for day in range(7):
            assert abs(counts[day] - n * shares[day]) <= binomial_tolerance(n, shares[day]), (label, day)
    # the non-keys are uniform over the out-of-window seconds
    out_shares = (86_400 - lengths) / (7 * 86_400 - lengths.sum())
    counts = np.bincount(st.weekday(drawn.nonkeys), minlength=7)
    for day in range(7):
        assert abs(counts[day] - st.N_NONKEYS * out_shares[day]) <= binomial_tolerance(st.N_NONKEYS, out_shares[day]), day


def test_every_window_of_every_weekday_receives_its_share_of_keys(drawn):
    # a generator that kept only the first window of a weekday would fail here
    total = float(st.window_seconds_per_weekday().sum())
    days = st.weekday(drawn.keys)
    second_of_day = drawn.keys % 86_400
    n = drawn.keys.shape[0]
    seen = 0
    for day, spans in st.WINDOWS.items():
        for start, end in spans:
            count = int(np.count_nonzero((days == day) & (second_of_day >= start) & (second_of_day < end)))
            share = (end - start) / total
            assert count > 0
            assert abs(count - n * share) <= binomial_tolerance(n, share), (day, start, end)
            seen += count
    assert seen == n


def test_keys_are_spread_over_the_whole_range(drawn):
    # uniform over the in-window seconds: each tenth of the range holds a tenth of the keys
    edges = np.linspace(0, st.range_seconds(), 11)
    counts, _ = np.histogram(drawn.keys, bins=edges)
    for count in counts:
        # windows are periodic, so a tenth of the range holds a tenth of the in-window seconds up to one week
        assert abs(count - st.N_KEYS / 10) <= binomial_tolerance(st.N_KEYS, 0.1) + 0.003 * st.N_KEYS


def test_same_seed_same_digest():
    first = st.generate(7, 2000, 9000, 1500)
    again = st.generate(7, 2000, 9000, 1500)
    other = st.generate(8, 2000, 9000, 1500)
    assert st.digest(first) == st.digest(again)
    assert len(st.digest(first)) == 64
    for name in ("keys", "nonkeys", "w"):
        assert np.array_equal(getattr(first, name), getattr(again, name))
    assert st.digest(first) != st.digest(other)
    assert first.seed == 7
    # the digest covers every class and their sizes
    moved = st.TimestampSet(seed=7, keys=first.keys[:-1], nonkeys=first.nonkeys, w=np.append(first.keys[-1:], first.w))
    assert st.digest(moved) != st.digest(first)
    # the keys are a random part of the in-window draw, not its earliest part
    assert first.keys.max() > first.w.min() and first.w.max() > first.keys.min()


def test_small_and_empty_classes():
    empty = st.generate(3, 0, 0, 0)
    assert empty.keys.shape == empty.nonkeys.shape == empty.w.shape == (0,)
    only_keys = st.generate(3, 50, 0, 0)
    assert only_keys.keys.shape == (50,) and bool(np.all(st.in_window(only_keys.keys)))
    no_w = st.generate(3, 50, 70, 0)
    assert no_w.w.shape == (0,) and no_w.nonkeys.shape == (70,)


def test_oversampling_raises():
    inside, outside = st.class_sizes()
    with pytest.raises(ValueError):
        st.generate(1, inside + 1, 0, 0)
    with pytest.raises(ValueError):
        st.generate(1, 0, 0, inside + 1)
    with pytest.raises(ValueError):
        st.generate(1, inside - 10, 0, 11)          # keys and W share the in-window seconds
    with pytest.raises(ValueError):
        st.generate(1, 10, outside + 1, 10)
    for sizes in ((-1, 10, 10), (10, -1, 10), (10, 10, -1)):
        with pytest.raises(ValueError):
            st.generate(1, *sizes)
    with pytest.raises(ValueError):
        st.generate(-1, 10, 10, 10)


def test_class_assertions_reject_a_planted_violation():
    good = st.generate(5, 200, 300, 100)
    st._assert_classes(good, 200, 300, 100)
    out_of_window = good.nonkeys[:1]
    in_window = good.w[:1]
    planted = [
        st.TimestampSet(5, np.sort(np.append(good.keys[:-1], out_of_window)), good.nonkeys, good.w),   # key outside
        st.TimestampSet(5, good.keys, np.sort(np.append(good.nonkeys[1:], good.keys[:1])), good.w),    # non-key inside
        st.TimestampSet(5, good.keys, good.nonkeys, np.sort(np.append(good.w[1:], out_of_window))),    # W outside
        st.TimestampSet(5, good.keys, good.nonkeys, np.sort(np.append(good.w[1:], good.keys[:1]))),    # W holds a key
        st.TimestampSet(5, np.sort(np.append(good.keys[1:], in_window)), good.nonkeys, good.w),        # key in W
        st.TimestampSet(5, np.append(good.keys[:-1], good.keys[:1]), good.nonkeys, good.w),            # repeated key
    ]
    for case in planted:
        with pytest.raises(lbf.DataAssertionError):
            st._assert_classes(case, 200, 300, 100)
