"""Synthetic timestamp toy dataset with its oracle rule.

The dataset is a toy: a timestamp is a key candidate iff its time of
day falls inside one of the windows of its weekday, and the rule itself ships
as the oracle.

Time is naive (no time zone, no daylight saving, no leap seconds): a timestamp
is an integer number of seconds since :data:`RANGE_START`, and the calendar is
the proleptic Gregorian one. ``numpy.datetime64[s]`` arithmetic satisfies this.

Three classes are drawn class-conditionally, uniformly without replacement
inside each class, and are disjoint by construction (also asserted):

* keys: in-window seconds;
* non-keys: out-of-window seconds;
* W: in-window seconds that are not keys. W is queried only at test time: a
  real filter is also asked about in-window timestamps it does not hold, the
  oracle accepts all of them, and a model that learns the rule will too.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import lbf

#: First second of the range (inclusive), ISO format.
RANGE_START = "2010-01-01 00:00:00"
#: End of the range (exclusive), ISO format.
RANGE_END = "2020-04-01 00:00:00"

#: Text format of a timestamp: ``YYYY-MM-DD HH:MM:SS`` (19 ASCII bytes).
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
TIMESTAMP_BYTES = 19


def _hm(h: int, m: int = 0) -> int:
    return h * 3600 + m * 60


#: Windows per weekday (Monday = 0 ... Sunday = 6) as half-open intervals
#: ``[start, end)`` in seconds of the day.
WINDOWS: dict[int, tuple[tuple[int, int], ...]] = {
    0: ((_hm(11), _hm(12, 30)), (_hm(14), _hm(16, 30)), (_hm(18, 15), _hm(18, 45))),
    1: ((_hm(12), _hm(13, 30)), (_hm(14), _hm(15, 30)), (_hm(16), _hm(17)), (_hm(17, 15), _hm(19, 15))),
    2: ((_hm(11), _hm(12, 30)), (_hm(15), _hm(16, 30)), (_hm(18, 15), _hm(18, 45))),
    3: ((_hm(14), _hm(15, 30)), (_hm(16), _hm(17)), (_hm(17, 15), _hm(19, 15))),
    4: ((_hm(11), _hm(12)), (_hm(18, 15), _hm(18, 45))),
    5: ((_hm(16), _hm(19)), (_hm(22), _hm(23))),
    6: ((_hm(5, 15), _hm(6)), (_hm(11), _hm(11, 30)), (_hm(18, 15), _hm(18, 45)), (_hm(19), _hm(20, 30))),
}

#: Default class sizes.
N_KEYS = 100_000
N_NONKEYS = 1_000_000
N_W = 100_000


@dataclass(frozen=True)
class TimestampSet:
    """The three classes of one generated dataset.

    Attributes:
        seed: generator seed.
        keys, nonkeys, w: ``int64`` arrays of seconds since
            :data:`RANGE_START`, each sorted ascending and free of duplicates;
            the three arrays are pairwise disjoint.
    """

    seed: int
    keys: np.ndarray
    nonkeys: np.ndarray
    w: np.ndarray


_DAY = 86_400
_WEEK = 7 * _DAY


def _range_bounds() -> tuple[np.datetime64, np.datetime64]:
    return (
        np.datetime64(RANGE_START.replace(" ", "T"), "s"),
        np.datetime64(RANGE_END.replace(" ", "T"), "s"),
    )


def range_seconds() -> int:
    """Number of seconds in ``[RANGE_START, RANGE_END)``."""
    start, end = _range_bounds()
    return int((end - start) // np.timedelta64(1, "s"))


def _start_day_number() -> int:
    """Days from 1970-01-01 to the first day of the range (which starts at
    midnight)."""
    start, _ = _range_bounds()
    seconds = int(start.astype(np.int64))
    if seconds % _DAY:
        raise RuntimeError("RANGE_START must be a midnight")
    return seconds // _DAY


def _start_weekday() -> int:
    """Weekday (Monday = 0) of the first day of the range. 1970-01-01 was a
    Thursday (3)."""
    return (_start_day_number() + 3) % 7


def _seconds_array(seconds: np.ndarray) -> np.ndarray:
    array = np.asarray(seconds)
    if array.dtype != np.int64:
        if array.size and not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"seconds must be an int64 array, found {array.dtype}")
        array = array.astype(np.int64)
    return array


def weekday(seconds: np.ndarray) -> np.ndarray:
    """Weekday (Monday = 0 ... Sunday = 6) of each timestamp.

    Args:
        seconds: ``int64`` array of seconds since :data:`RANGE_START`.

    Returns:
        ``int64`` array of the same shape.
    """
    array = _seconds_array(seconds)
    return (array // _DAY + _start_weekday()) % 7


_PERIOD_TABLE: np.ndarray | None = None


def _period_table() -> np.ndarray:
    """``bool[604800]``: entry j is the rule for the second j of a week that
    begins at the range start (the rule has a period of one week)."""
    global _PERIOD_TABLE
    if _PERIOD_TABLE is None:
        table = np.zeros(_WEEK, dtype=bool)
        first = _start_weekday()
        for day in range(7):
            base = ((day - first) % 7) * _DAY
            for start, end in WINDOWS[day]:
                table[base + start:base + end] = True
        table.setflags(write=False)
        _PERIOD_TABLE = table
    return _PERIOD_TABLE


def in_window(seconds: np.ndarray) -> np.ndarray:
    """The rule: True iff the timestamp's second of day lies in one of the
    windows of its weekday (half-open intervals of :data:`WINDOWS`).

    Args:
        seconds: ``int64`` array of seconds since :data:`RANGE_START`; values
            outside ``[0, range_seconds())`` raise ``ValueError``.

    Returns:
        ``bool`` array of the same shape.
    """
    array = _seconds_array(seconds)
    if array.size and (int(array.min()) < 0 or int(array.max()) >= range_seconds()):
        raise ValueError("a timestamp lies outside the range")
    return _period_table()[array % _WEEK]


def window_seconds_per_weekday() -> np.ndarray:
    """Total window length of each weekday in seconds: ``int64[7]``."""
    return np.array(
        [sum(end - start for start, end in WINDOWS[day]) for day in range(7)], dtype=np.int64
    )


def format_timestamps(seconds: np.ndarray) -> list[bytes]:
    """Text form (``YYYY-MM-DD HH:MM:SS``, 19 ASCII bytes) of each timestamp,
    in input order."""
    array = _seconds_array(seconds).reshape(-1)
    if array.size and (int(array.min()) < 0 or int(array.max()) >= range_seconds()):
        raise ValueError("a timestamp lies outside the range")
    if array.size == 0:
        return []
    start, _ = _range_bounds()
    stamps = start + array.astype("timedelta64[s]")
    text = np.datetime_as_string(stamps, unit="s").astype(f"S{TIMESTAMP_BYTES}")
    raw = np.ascontiguousarray(text).view(np.uint8).reshape(array.shape[0], TIMESTAMP_BYTES).copy()
    raw[:, 10] = 0x20  # ISO "T" -> space
    return raw.view(f"S{TIMESTAMP_BYTES}").reshape(-1).tolist()


#: Byte positions of the digits and of the separators in the text form.
_DIGIT_POSITIONS = (0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18)
_SEPARATORS = ((4, 0x2D), (7, 0x2D), (10, 0x20), (13, 0x3A), (16, 0x3A))
_MONTH_DAYS = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)


def _days_from_civil(year: np.ndarray, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Days from 1970-01-01 to a proleptic Gregorian date (integer arithmetic)."""
    y = year - (month <= 2)
    era = y // 400
    year_of_era = y - era * 400
    day_of_year = (153 * ((month + 9) % 12) + 2) // 5 + day - 1
    day_of_era = year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year
    return era * 146_097 + day_of_era - 719_468


def parse_timestamps(strings: Sequence[bytes]) -> np.ndarray:
    """Inverse of :func:`format_timestamps`: ``int64`` seconds since
    :data:`RANGE_START`.

    Raises:
        ValueError: a string is not exactly ``YYYY-MM-DD HH:MM:SS``, is not a
            valid date, or lies outside the range.
    """
    count = len(strings)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    if not all(isinstance(item, bytes) and len(item) == TIMESTAMP_BYTES for item in strings):
        raise ValueError("a timestamp is not a 19-byte string of the form YYYY-MM-DD HH:MM:SS")
    raw = np.frombuffer(b"".join(strings), dtype=np.uint8).reshape(count, TIMESTAMP_BYTES)
    for position, byte in _SEPARATORS:
        if bool(np.any(raw[:, position] != byte)):
            raise ValueError("a timestamp is not of the form YYYY-MM-DD HH:MM:SS")
    digits = raw[:, _DIGIT_POSITIONS].astype(np.int64) - 0x30
    if bool(np.any((digits < 0) | (digits > 9))):
        raise ValueError("a timestamp is not of the form YYYY-MM-DD HH:MM:SS")
    year = digits[:, 0] * 1000 + digits[:, 1] * 100 + digits[:, 2] * 10 + digits[:, 3]
    month = digits[:, 4] * 10 + digits[:, 5]
    day = digits[:, 6] * 10 + digits[:, 7]
    hour = digits[:, 8] * 10 + digits[:, 9]
    minute = digits[:, 10] * 10 + digits[:, 11]
    second = digits[:, 12] * 10 + digits[:, 13]
    if bool(np.any((month < 1) | (month > 12))):
        raise ValueError("a timestamp is not a valid date (month)")
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    last_day = _MONTH_DAYS[month] + ((month == 2) & leap)
    if bool(np.any((day < 1) | (day > last_day))):
        raise ValueError("a timestamp is not a valid date (day)")
    if bool(np.any((hour > 23) | (minute > 59) | (second > 59))):
        raise ValueError("a timestamp is not a valid time of day")
    days = _days_from_civil(year, month, day) - _start_day_number()
    seconds = days * _DAY + hour * 3600 + minute * 60 + second
    if bool(np.any((seconds < 0) | (seconds >= range_seconds()))):
        raise ValueError("a timestamp lies outside the range")
    return seconds.astype(np.int64, copy=False)


def oracle(strings: Sequence[bytes]) -> np.ndarray:
    """The oracle classifier: ``in_window(parse_timestamps(strings))``.

    By construction it has no false negative on keys, no false positive on the
    non-keys and accepts every element of W.
    """
    return in_window(parse_timestamps(strings))


def class_sizes() -> tuple[int, int]:
    """Number of in-window and of out-of-window seconds in the range."""
    table = _period_table()
    total = range_seconds()
    full_weeks, rest = divmod(total, _WEEK)
    inside = full_weeks * int(np.count_nonzero(table)) + int(np.count_nonzero(table[:rest]))
    return inside, total - inside


def _nth_of_class(ranks: np.ndarray, inside: bool) -> np.ndarray:
    """The second with rank ``ranks[i]`` (0-based, in time order) among the
    in-window seconds of the range, or among the out-of-window ones."""
    table = _period_table()
    positions = np.flatnonzero(table if inside else ~table).astype(np.int64)
    return (ranks // positions.shape[0]) * _WEEK + positions[ranks % positions.shape[0]]


def _check_size(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must not be negative")
    return int(value)


def generate(
    seed: int,
    n_keys: int = N_KEYS,
    n_nonkeys: int = N_NONKEYS,
    n_w: int = N_W,
) -> TimestampSet:
    """Draw one dataset.

    With ``rng = numpy.random.Generator(numpy.random.PCG64(seed))``:
    ``n_keys + n_w`` distinct in-window seconds are drawn uniformly without
    replacement from all in-window seconds of the range; a uniformly random
    ``n_keys`` of them are the keys and the rest are W; then ``n_nonkeys``
    distinct out-of-window seconds are drawn uniformly without replacement
    from all out-of-window seconds. The function asserts before returning that
    every key and every element of W satisfies :func:`in_window`, that no
    non-key does, and that the three arrays are pairwise disjoint.

    The draws, in this order: ``r = rng.choice(T_in, n_keys + n_w,
    replace=False)`` over the ranks (in time order) of the in-window seconds,
    whose first ``n_keys`` entries are the keys and the rest W (``choice``
    returns the sample in random order); then ``rng.choice(T_out, n_nonkeys,
    replace=False)`` over the ranks of the out-of-window seconds.

    Args:
        seed: generator seed.
        n_keys, n_nonkeys, n_w: class sizes (fixed, not random).

    Returns:
        A :class:`TimestampSet`; the same seed and sizes give the same arrays.

    Raises:
        ValueError: a size is negative, or exceeds the number of seconds in
            its class (sampling more items than exist raises).
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    seed = int(seed)
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed out of range [0, 2**64): {seed}")
    n_keys = _check_size(n_keys, "n_keys")
    n_nonkeys = _check_size(n_nonkeys, "n_nonkeys")
    n_w = _check_size(n_w, "n_w")
    total_in, total_out = class_sizes()
    if n_keys + n_w > total_in:
        raise ValueError(
            f"n_keys + n_w = {n_keys + n_w} exceeds the {total_in} in-window seconds of the range"
        )
    if n_nonkeys > total_out:
        raise ValueError(f"n_nonkeys = {n_nonkeys} exceeds the {total_out} out-of-window seconds of the range")

    rng = np.random.Generator(np.random.PCG64(seed))
    inside_ranks = rng.choice(total_in, n_keys + n_w, replace=False).astype(np.int64, copy=False)
    outside_ranks = rng.choice(total_out, n_nonkeys, replace=False).astype(np.int64, copy=False)
    keys = np.sort(_nth_of_class(inside_ranks[:n_keys], True))
    w = np.sort(_nth_of_class(inside_ranks[n_keys:], True))
    nonkeys = np.sort(_nth_of_class(outside_ranks, False))

    result = TimestampSet(seed=seed, keys=keys, nonkeys=nonkeys, w=w)
    _assert_classes(result, n_keys, n_nonkeys, n_w)
    return result


def _assert_classes(ts: TimestampSet, n_keys: int, n_nonkeys: int, n_w: int) -> None:
    """The class assertions of :func:`generate`, on the arrays themselves."""
    for array, size, label in ((ts.keys, n_keys, "keys"), (ts.nonkeys, n_nonkeys, "non-keys"), (ts.w, n_w, "W")):
        if array.dtype != np.int64 or array.shape != (size,):
            raise lbf.DataAssertionError(f"{label}: expected {size} int64 timestamps")
        if size > 1 and bool(np.any(array[1:] <= array[:-1])):
            raise lbf.DataAssertionError(f"{label}: timestamps are not distinct and ascending")
    if not bool(np.all(in_window(ts.keys))):
        raise lbf.DataAssertionError("a key is outside its weekday's windows")
    if not bool(np.all(in_window(ts.w))):
        raise lbf.DataAssertionError("an element of W is outside its weekday's windows")
    if bool(np.any(in_window(ts.nonkeys))):
        raise lbf.DataAssertionError("a non-key is inside its weekday's windows")
    for a, b, label in ((ts.keys, ts.w, "keys and W"), (ts.keys, ts.nonkeys, "keys and non-keys"),
                        (ts.w, ts.nonkeys, "W and non-keys")):
        if np.intersect1d(a, b, assume_unique=True).shape[0]:
            raise lbf.DataAssertionError(f"{label} are not disjoint")


def digest(ts: TimestampSet) -> str:
    """SHA-256 (64 hex digits) over the little-endian ``int64`` bytes of
    ``keys``, then ``nonkeys``, then ``w``, each preceded by its length as an
    8-byte little-endian unsigned integer."""
    hasher = hashlib.sha256()
    for array in (ts.keys, ts.nonkeys, ts.w):
        values = np.ascontiguousarray(np.asarray(array), dtype="<i8")
        hasher.update(int(values.shape[0]).to_bytes(8, "little"))
        hasher.update(values.tobytes())
    return hasher.hexdigest()
