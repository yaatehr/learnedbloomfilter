"""Encoding rules: alphabets, windows counted in bytes, left padding, symbol ids.

Synthetic strings only.
"""

from collections.abc import Sequence

import numpy as np
import pytest

from lbf import encode
from lbf.encode import HOST, TIMESTAMP, URL

KINDS = (HOST, URL, TIMESTAMP)


def random_strings(seed, count, max_len, low=0, high=256):
    """Byte strings with lengths 0..max_len and byte values in [low, high)."""
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for _ in range(count):
        size = int(rng.integers(0, max_len + 1))
        out.append(rng.integers(low, high, size=size, dtype=np.uint8).tobytes())
    return out


def reference_window(string, kind, window):
    """The kept bytes of one string, written out plainly."""
    if kind.keep == encode.KEEP_LAST:
        return string[-window:] if len(string) > window else string
    return string[:window]


def reference_symbols(string, kind, window):
    """Symbol ids of one string, one position at a time."""
    kept = reference_window(string, kind, window)
    ids = [encode.PAD_ID] * (window - len(kept))
    for byte in kept:
        position = kind.alphabet.find(bytes([byte]))
        ids.append(encode.UNK_ID if position < 0 else encode.FIRST_CHAR_ID + position)
    return ids


# --------------------------------------------------------------------------
# kinds and symbol tables


def test_get_kind_accepts_names_and_objects():
    for kind in KINDS:
        assert encode.get_kind(kind.name) is kind
        assert encode.get_kind(kind) is kind


@pytest.mark.parametrize("bad", ["hostname", "", "HOST", None, 1, b"host"])
def test_get_kind_rejects_unknown_names(bad):
    with pytest.raises(ValueError):
        encode.get_kind(bad)


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k.name)
def test_symbol_table_maps_the_alphabet_in_order_and_everything_else_to_unknown(kind):
    table = encode.symbol_table(kind)
    assert table.dtype == np.uint8 and table.shape == (256,)
    for i, byte in enumerate(kind.alphabet):
        assert table[byte] == 2 + i
    outside = [b for b in range(256) if b not in kind.alphabet]
    assert all(table[b] == encode.UNK_ID for b in outside)
    # Explicit cases of the rule: the zero byte, every byte of 0x80 or above,
    # and upper-case letters (canonical strings are lower-case) are unknown.
    assert table[0] == encode.UNK_ID
    assert (table[0x80:] == encode.UNK_ID).all()
    assert (table[ord("A"):ord("Z") + 1] == encode.UNK_ID).all()
    # No real byte maps to the padding id, and ids fill 2..n_symbols-1 exactly.
    assert encode.PAD_ID not in table
    assert sorted(set(table.tolist())) == list(range(1, kind.n_symbols))


def test_symbol_table_by_name_equals_by_object():
    assert (encode.symbol_table("url") == encode.symbol_table(URL)).all()


def test_alphabet_membership_of_the_three_kinds():
    assert set(HOST.alphabet) == set(b"abcdefghijklmnopqrstuvwxyz0123456789-._")
    assert set(URL.alphabet) == set(
        b"abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
    )
    assert set(TIMESTAMP.alphabet) == set(b"0123456789-: ")
    # Hostname symbols that are not hostname characters are unknown.
    table = encode.symbol_table(HOST)
    for byte in b"/:?%~ ":
        assert table[byte] == encode.UNK_ID


# --------------------------------------------------------------------------
# windows


def test_windows_left_pads_and_reports_byte_lengths():
    raw, length = encode.windows([b"abc", b"", b"z"], HOST, 5)
    assert raw.dtype == np.uint8 and raw.shape == (3, 5)
    assert length.dtype == np.int32 and length.tolist() == [3, 0, 1]
    assert raw.tolist() == [
        [0, 0, 97, 98, 99],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 122],
    ]


def test_default_windows_are_64_128_and_19_bytes():
    for kind, expected in ((HOST, 64), (URL, 128), (TIMESTAMP, 19)):
        raw, _ = encode.windows([b"a"], kind)
        assert raw.shape == (1, expected)
        raw, _ = encode.windows([b"a"], kind.name)
        assert raw.shape == (1, expected)


def test_hostnames_keep_the_last_bytes_and_urls_and_timestamps_the_first():
    long_host = b"h" * 10 + bytes(range(97, 123)) * 3          # 88 bytes
    raw, length = encode.windows([long_host], HOST)
    assert length.tolist() == [64]
    assert raw[0].tobytes() == long_host[-64:]

    long_url = b"example.com/" + b"p" * 200 + b"?tail"
    raw, length = encode.windows([long_url], URL)
    assert length.tolist() == [128]
    assert raw[0].tobytes() == long_url[:128]

    long_ts = b"2015-06-07 08:09:10 and more"
    raw, length = encode.windows([long_ts], TIMESTAMP)
    assert length.tolist() == [19]
    assert raw[0].tobytes() == b"2015-06-07 08:09:10"


def test_a_string_of_exactly_the_window_length_fills_the_row():
    for kind in KINDS:
        string = bytes([kind.alphabet[i % len(kind.alphabet)] for i in range(kind.window)])
        raw, length = encode.windows([string], kind)
        assert length.tolist() == [kind.window]
        assert raw[0].tobytes() == string


def test_windows_are_counted_in_bytes_not_characters():
    text = "é" * 40                       # 80 bytes of UTF-8
    data = text.encode("utf-8")
    raw, length = encode.windows([data], HOST)
    assert length.tolist() == [64]
    assert raw[0].tobytes() == data[-64:]
    symbols = encode.to_symbols(raw, length, HOST)
    assert (symbols == encode.UNK_ID).all()


def test_a_zero_byte_inside_the_real_part_is_a_real_byte():
    raw, length = encode.windows([b"\x00a\x00"], HOST, 6)
    assert length.tolist() == [3]
    assert raw.tolist() == [[0, 0, 0, 0, 97, 0]]
    symbols = encode.to_symbols(raw, length, HOST)
    assert symbols.tolist() == [[0, 0, 0, 1, 2, 1]]


def test_empty_input_has_the_documented_shapes():
    raw, length = encode.windows([], HOST)
    assert raw.shape == (0, 64) and raw.dtype == np.uint8
    assert length.shape == (0,) and length.dtype == np.int32
    assert encode.to_symbols(raw, length, HOST).shape == (0, 64)
    assert encode.encode([], URL, 7).shape == (0, 7)


def test_all_empty_strings_give_all_padding():
    raw, length = encode.windows([b"", b"", b""], URL, 4)
    assert not raw.any() and not length.any()
    assert not encode.to_symbols(raw, length, URL).any()


@pytest.mark.parametrize("kind", KINDS, ids=lambda k: k.name)
@pytest.mark.parametrize("window", [None, 1, 2, 3, 17, 200])
def test_windows_match_a_plain_reference_on_random_bytes(kind, window):
    L = kind.window if window is None else window
    strings = random_strings(seed=11 + L, count=400, max_len=2 * L + 3)
    strings += [b"", b"a" * L, b"b" * (L + 1), b"c" * (L - 1) if L > 1 else b""]
    raw, length = encode.windows(strings, kind, window)
    assert raw.shape == (len(strings), L)
    for i, string in enumerate(strings):
        kept = reference_window(string, kind, L)
        assert length[i] == min(len(string), L) == len(kept)
        assert raw[i].tobytes() == b"\x00" * (L - len(kept)) + kept
    symbols = encode.to_symbols(raw, length, kind)
    assert symbols.dtype == np.uint8
    for i, string in enumerate(strings):
        assert symbols[i].tolist() == reference_symbols(string, kind, L)
    assert (encode.encode(strings, kind, window) == symbols).all()


def test_the_result_does_not_depend_on_the_internal_block_size(monkeypatch):
    strings = random_strings(seed=5, count=300, max_len=150)
    expected = encode.windows(strings, HOST)
    for block in (1, 7, 64):
        monkeypatch.setattr(encode, "_WINDOW_BLOCK", block)
        raw, length = encode.windows(strings, HOST)
        assert (raw == expected[0]).all() and (length == expected[1]).all()


def test_any_sequence_of_bytes_is_accepted():
    class Table(Sequence):
        def __init__(self, items):
            self._items = list(items)

        def __len__(self):
            return len(self._items)

        def __getitem__(self, i):
            if isinstance(i, slice):
                raise TypeError("no slicing")
            return self._items[i]

    strings = [b"abc.example", b"", b"x" * 100]
    expected = encode.windows(strings, HOST)
    for container in (tuple(strings), Table(strings)):
        raw, length = encode.windows(container, HOST)
        assert (raw == expected[0]).all() and (length == expected[1]).all()


@pytest.mark.parametrize("window", [0, -1, 65536, 1.5, "64", True])
def test_window_out_of_range_raises(window):
    with pytest.raises(ValueError):
        encode.windows([b"a"], HOST, window)


def test_the_largest_window_is_accepted():
    raw, length = encode.windows([b"ab"], HOST, 65535)
    assert raw.shape == (1, 65535) and length.tolist() == [2]
    assert raw[0, -2:].tobytes() == b"ab" and not raw[0, :-2].any()


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        encode.windows([b"a"], "hostname")
    with pytest.raises(ValueError):
        encode.encode([b"a"], "nope")


@pytest.mark.parametrize("bad", ["text", bytearray(b"ab"), memoryview(b"ab"), 5, None])
def test_an_element_that_is_not_bytes_raises_type_error(bad):
    with pytest.raises(TypeError):
        encode.windows([b"ok", bad], HOST)


def test_a_single_bytes_object_is_not_a_list_of_strings():
    with pytest.raises(TypeError):
        encode.windows(b"abc", HOST)
    with pytest.raises(TypeError):
        encode.windows("abc", HOST)


# --------------------------------------------------------------------------
# symbol ids


def test_to_symbols_uses_padding_unknown_and_alphabet_ids():
    raw, length = encode.windows([b"a-_.z9", b"A/\xc3\xa9"], HOST, 8)
    symbols = encode.to_symbols(raw, length, HOST)
    a = HOST.alphabet
    expected_first = [0, 0] + [2 + a.index(bytes([c])) for c in b"a-_.z9"]
    assert symbols[0].tolist() == expected_first
    assert symbols[1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_padding_is_decided_by_length_not_by_byte_value():
    # Two rows with identical bytes and different lengths differ only in how
    # many leading positions are padding.
    raw = np.zeros((2, 4), dtype=np.uint8)
    raw[:, 3] = ord("a")
    length = np.array([1, 3], dtype=np.int32)
    symbols = encode.to_symbols(raw, length, HOST)
    assert symbols.tolist() == [[0, 0, 0, 2], [0, 1, 1, 2]]


def test_to_symbols_does_not_modify_its_inputs():
    raw, length = encode.windows([b"abc", b"de"], URL, 6)
    raw_copy, length_copy = raw.copy(), length.copy()
    encode.to_symbols(raw, length, URL)
    assert (raw == raw_copy).all() and (length == length_copy).all()


def test_to_symbols_rejects_wrong_dtypes_shapes_and_lengths():
    raw, length = encode.windows([b"abc", b"de"], HOST, 6)
    with pytest.raises(ValueError):
        encode.to_symbols(raw.astype(np.int64), length, HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, length.astype(np.int64), HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, length[:1], HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw[0], length, HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, length.reshape(2, 1), HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, np.array([7, 1], dtype=np.int32), HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, np.array([-1, 1], dtype=np.int32), HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw.tolist(), length, HOST)
    with pytest.raises(ValueError):
        encode.to_symbols(raw, length, "nope")


def test_symbol_ids_stay_below_the_number_of_symbols():
    for kind in KINDS:
        strings = random_strings(seed=3, count=200, max_len=2 * kind.window)
        symbols = encode.encode(strings, kind)
        assert symbols.max() < kind.n_symbols
        assert symbols.shape == (200, kind.window)


def test_timestamp_strings_encode_without_unknowns():
    strings = [b"2010-01-01 00:00:00", b"2019-12-31 23:59:59"]
    symbols = encode.encode(strings, TIMESTAMP)
    assert symbols.shape == (2, 19)
    assert (symbols >= encode.FIRST_CHAR_ID).all()
