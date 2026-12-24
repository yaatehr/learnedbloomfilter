"""Hashed n-gram logistic regression, the character-count control and their
exact scorer.

Synthetic strings and synthetic weights only. The small training loop in this
file exists to exercise the models; the harness's recipe is ``lbf.train``.
"""

import math
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
import torch

import lbf
from lbf import encode, models, serialize
from lbf.encode import HOST, TIMESTAMP, URL
from lbf.models import ngram_lr
from lbf.models.ngram_lr import CharCountLR, LinearScorer, NGramLR

MASK64 = (1 << 64) - 1


# --------------------------------------------------------------------------
# helpers


def random_strings(seed, count, max_len, alphabet=None):
    """Byte strings of length 0..max_len: arbitrary bytes, or mostly drawn
    from ``alphabet`` with a few arbitrary bytes mixed in."""
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for _ in range(count):
        size = int(rng.integers(0, max_len + 1))
        data = rng.integers(0, 256, size=size, dtype=np.uint8)
        if alphabet is not None:
            letters = np.frombuffer(alphabet, dtype=np.uint8)
            drawn = letters[rng.integers(0, len(letters), size=size)]
            data = np.where(rng.random(size) < 0.95, drawn, data).astype(np.uint8)
        out.append(data.tobytes())
    return out


def real_bytes(string, kind, window):
    """The part of a string inside its window."""
    if len(string) <= window:
        return string
    return string[-window:] if kind.keep == encode.KEEP_LAST else string[:window]


def plain_fnv1a64(data):
    """FNV-1a 64 written out independently of the module under test."""
    h = 14695981039346656037
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) % (1 << 64)
    return h


def plain_index(ngram, log2_d):
    return ((plain_fnv1a64(ngram) * 0x9E3779B97F4A7C15) % (1 << 64)) >> (64 - log2_d)


def with_random_weights(model, seed, spread=1.0):
    rng = np.random.Generator(np.random.PCG64(seed))
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(
            (spread * rng.standard_normal(model.weight.shape[0])).astype(np.float32)))
        model.bias.copy_(torch.from_numpy(rng.standard_normal(1).astype(np.float32)))
    return model


def export_and_load(model, directory, precision):
    path = directory / f"{type(model).__name__}.{precision}.lbfm"
    written = model.export(path, precision)
    assert path.stat().st_size == written
    return LinearScorer.from_file(path), path


def stored_weights(path):
    """``(scale, integer or float weights, bias)`` exactly as stored."""
    _, (weight, bias) = serialize.read_model_raw(path)
    return weight.scale, weight.values, np.float32(bias.values[0])


def float32_fused(scale, total, bias):
    """What a fused multiply-add would return: the exact value of
    ``scale * total + bias`` rounded once to float32."""
    exact = Fraction(float(np.float32(scale))) * int(total) + Fraction(float(np.float32(bias)))
    return nearest_float32(exact)


def nearest_float32(exact):
    """Round an exact rational to the nearest float32 (ties to even)."""
    as_double = float(exact)            # exact rationals here are far from double ties
    candidate = np.float32(as_double)
    neighbours = [candidate, np.nextafter(candidate, np.float32(np.inf)),
                  np.nextafter(candidate, np.float32(-np.inf))]
    best = min(neighbours, key=lambda v: (abs(Fraction(float(v)) - exact), int(v.view(np.uint32)) & 1))
    return np.float32(best)


def run_steps(model, keys, nonkeys, steps, batch=64, lr=3e-2, seed=0):
    """A few optimiser steps on balanced batches; returns the loss per step."""
    key_features = model.featurize(keys)
    nonkey_features = model.featurize(nonkeys)
    rng = np.random.Generator(np.random.PCG64(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    labels = torch.cat([torch.ones(batch), torch.zeros(batch)])
    losses = []
    model.train()
    for _ in range(steps):
        ik = rng.integers(0, len(keys), size=batch)
        inn = rng.integers(0, len(nonkeys), size=batch)
        features = [
            torch.from_numpy(np.concatenate([a[ik], b[inn]]))
            for a, b in zip(key_features, nonkey_features)
        ]
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(*features), labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def learnable_strings(seed, count, key_like):
    """Hostname-like strings; the key-like ones contain digit pairs and the
    others do not."""
    rng = np.random.Generator(np.random.PCG64(seed))
    letters = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz", dtype=np.uint8)
    digits = np.frombuffer(b"0123456789-", dtype=np.uint8)
    out = []
    for _ in range(count):
        size = int(rng.integers(4, 30))
        chars = letters[rng.integers(0, len(letters), size=size)].copy()
        if key_like:
            for position in rng.integers(0, size - 1, size=3):
                chars[position:position + 2] = digits[rng.integers(0, len(digits), size=2)]
        out.append(chars.tobytes() + (b".example" if rng.random() < 0.5 else b".test"))
    return out


# --------------------------------------------------------------------------
# the hash


def test_fnv1a64_known_vectors():
    # Published FNV-1a 64-bit test vectors.
    assert ngram_lr.fnv1a64(b"") == 0xCBF29CE484222325
    assert ngram_lr.fnv1a64(b"a") == 0xAF63DC4C8601EC8C
    assert ngram_lr.fnv1a64(b"foobar") == 0x85944171F73967E8
    assert ngram_lr.FNV_OFFSET == 14695981039346656037
    assert ngram_lr.FNV_PRIME == 1099511628211
    assert ngram_lr.MIX == 0x9E3779B97F4A7C15


def test_fnv1a64_matches_a_plain_loop_on_random_bytes():
    for data in random_strings(seed=1, count=300, max_len=40):
        assert ngram_lr.fnv1a64(data) == plain_fnv1a64(data)


@pytest.mark.parametrize("log2_d", [1, 8, 10, 12, 14, 16, 30])
def test_feature_index_is_the_top_bits_of_the_mixed_hash(log2_d):
    for ngram in (b"a", b"ab", b"abc", b"\x00", b"\xff\xfe\xfd", b"-.", b"9"):
        expected = ((ngram_lr.fnv1a64(ngram) * ngram_lr.MIX) & MASK64) >> (64 - log2_d)
        assert ngram_lr.feature_index(ngram, log2_d) == expected == plain_index(ngram, log2_d)
        assert 0 <= expected < (1 << log2_d)


@pytest.mark.parametrize("log2_d", [0, -1, 31, 64, 2.0, True])
def test_log2_d_out_of_range_raises(log2_d):
    with pytest.raises(ValueError):
        ngram_lr.feature_index(b"a", log2_d)
    with pytest.raises(ValueError):
        ngram_lr.reference_indices(b"abc", log2_d)
    raw, length = encode.windows([b"abc"], HOST)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw, length, log2_d)
    with pytest.raises(ValueError):
        NGramLR(HOST, log2_d)


def test_an_empty_ngram_raises():
    with pytest.raises(ValueError):
        ngram_lr.feature_index(b"", 12)


def test_reference_indices_lists_1_grams_then_2_grams_then_3_grams():
    data = b"abcde"
    expected = (
        [plain_index(data[i:i + 1], 12) for i in range(5)]
        + [plain_index(data[i:i + 2], 12) for i in range(4)]
        + [plain_index(data[i:i + 3], 12) for i in range(3)]
    )
    assert ngram_lr.reference_indices(data, 12) == expected
    assert ngram_lr.reference_indices(b"", 12) == []
    assert ngram_lr.reference_indices(b"a", 12) == [plain_index(b"a", 12)]
    assert ngram_lr.reference_indices(b"ab", 12) == [
        plain_index(b"a", 12), plain_index(b"b", 12), plain_index(b"ab", 12)
    ]


def test_n_columns():
    assert ngram_lr.NGRAM_ORDERS == (1, 2, 3)
    assert [ngram_lr.n_columns(L) for L in (1, 2, 3, 19, 64, 128)] == [1, 3, 6, 54, 189, 381]
    for L in range(1, 40):
        assert ngram_lr.n_columns(L) == len(ngram_lr.reference_indices(b"x" * L, 8))


# --------------------------------------------------------------------------
# vectorised indices


@pytest.mark.parametrize("kind", [HOST, URL, TIMESTAMP], ids=lambda k: k.name)
@pytest.mark.parametrize("log2_d", [8, 12, 16])
def test_vectorised_indices_equal_the_pure_python_reference_on_1000_strings(kind, log2_d):
    window = kind.window
    strings = random_strings(seed=100 + log2_d, count=500, max_len=window + 30)
    strings += random_strings(seed=200 + log2_d, count=494, max_len=window + 30, alphabet=kind.alphabet)
    strings += [b"", b"a", b"ab", b"abc", b"\x00\x00\x00", b"z" * window]
    assert len(strings) == 1000
    raw, length = encode.windows(strings, kind)
    index, valid = ngram_lr.ngram_indices(raw, length, log2_d)
    columns = ngram_lr.n_columns(window)
    assert index.shape == valid.shape == (1000, columns)
    assert index.dtype == np.int64 and valid.dtype == np.bool_
    assert (index[~valid] == 0).all()
    assert index.min() >= 0 and index.max() < (1 << log2_d)
    for i, string in enumerate(strings):
        real = real_bytes(string, kind, window)
        reference = ngram_lr.reference_indices(real, log2_d)
        # Valid slots in column order are the reference list itself (1-grams,
        # 2-grams, 3-grams, each by start position), so also as a multiset.
        assert index[i][valid[i]].tolist() == reference
        plain = [plain_index(real[s:s + n], log2_d) for n in (1, 2, 3) for s in range(len(real) - n + 1)]
        assert reference == plain


def test_slots_touching_padding_are_invalid_and_real_zero_bytes_are_counted():
    window = 6
    raw, length = encode.windows([b"abcd", b"\x00\x00", b"", b"abcdefgh"], HOST, window)
    index, valid = ngram_lr.ngram_indices(raw, length, 10)
    # Layout: 6 one-gram slots, 5 two-gram slots, 4 three-gram slots.
    assert valid.shape == (4, 15)
    assert valid[0].tolist() == [False, False, True, True, True, True,
                                 False, False, True, True, True,
                                 False, False, True, True]
    # Two real zero bytes: the row's bytes equal padding, yet its n-grams count.
    assert valid[1].tolist() == [False] * 4 + [True, True] + [False] * 4 + [True] + [False] * 4
    assert index[1][valid[1]].tolist() == ngram_lr.reference_indices(b"\x00\x00", 10)
    assert not valid[2].any()
    assert valid[3].all()
    assert valid.sum(axis=1).tolist() == [4 + 3 + 2, 2 + 1, 0, 15]


def test_ngram_indices_for_windows_shorter_than_the_orders():
    for window, strings in ((1, [b"", b"a", b"xyz"]), (2, [b"", b"a", b"ab", b"xyz"])):
        raw, length = encode.windows(strings, HOST, window)
        index, valid = ngram_lr.ngram_indices(raw, length, 9)
        assert index.shape == (len(strings), ngram_lr.n_columns(window))
        for i, string in enumerate(strings):
            real = real_bytes(string, HOST, window)
            assert index[i][valid[i]].tolist() == ngram_lr.reference_indices(real, 9)


def test_ngram_indices_of_no_rows():
    raw, length = encode.windows([], HOST)
    index, valid = ngram_lr.ngram_indices(raw, length, 8)
    assert index.shape == valid.shape == (0, 189)


def test_ngram_indices_rejects_wrong_dtypes_and_shapes():
    raw, length = encode.windows([b"abc", b"de"], HOST)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw.astype(np.int32), length, 8)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw, length.astype(np.int64), 8)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw, length[:1], 8)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw[0], length, 8)
    with pytest.raises(ValueError):
        ngram_lr.ngram_indices(raw, np.array([65, 0], dtype=np.int32), 8)


# --------------------------------------------------------------------------
# character counts


@pytest.mark.parametrize("kind", [HOST, URL, TIMESTAMP], ids=lambda k: k.name)
def test_symbol_counts_match_a_plain_count(kind):
    window = kind.window
    strings = random_strings(seed=7, count=300, max_len=window + 20, alphabet=kind.alphabet)
    strings += [b"", b"\x00" * 3, bytes(kind.alphabet), b"\xff" * (window + 5)]
    raw, length = encode.windows(strings, kind)
    counts = ngram_lr.symbol_counts(raw, length, kind)
    assert counts.dtype == np.int32 and counts.shape == (len(strings), kind.n_symbols)
    for i, string in enumerate(strings):
        real = real_bytes(string, kind, window)
        tally = Counter()
        for byte in real:
            position = kind.alphabet.find(bytes([byte]))
            tally[encode.UNK_ID if position < 0 else encode.FIRST_CHAR_ID + position] += 1
        assert counts[i, 0] == len(real)
        assert counts[i, 1:].tolist() == [tally[s] for s in range(1, kind.n_symbols)]
        # Padding is counted nowhere: the symbol counts add up to the length.
        assert counts[i, 1:].sum() == len(real)


def test_symbol_counts_does_not_depend_on_the_block_size(monkeypatch):
    strings = random_strings(seed=8, count=200, max_len=90, alphabet=HOST.alphabet)
    raw, length = encode.windows(strings, HOST)
    expected = ngram_lr.symbol_counts(raw, length, HOST)
    monkeypatch.setattr(ngram_lr, "_ROW_BLOCK", 1)
    assert (ngram_lr.symbol_counts(raw, length, HOST) == expected).all()


# --------------------------------------------------------------------------
# int8_score


def test_int8_score_is_one_float32_product_then_one_float32_sum_never_fused():
    rng = np.random.Generator(np.random.PCG64(5))
    differs_from_fused = 0
    for _ in range(40):
        scale = np.float32(rng.uniform(1e-4, 0.05))
        bias = np.float32(rng.normal())
        total = rng.integers(-40000, 40000, size=200).astype(np.int32)
        scores = ngram_lr.int8_score(total, scale, bias)
        assert scores.dtype == np.float32 and scores.shape == (200,)
        for t, score in zip(total.tolist(), scores):
            product = nearest_float32(Fraction(float(scale)) * t)
            unfused = nearest_float32(Fraction(float(product)) + Fraction(float(bias)))
            assert score.tobytes() == unfused.tobytes()
            differs_from_fused += unfused.tobytes() != float32_fused(scale, t, bias).tobytes()
    # The check can tell the two apart: on some inputs a fused multiply-add
    # would have returned other bits.
    assert differs_from_fused > 0


def test_int8_score_limits_and_dtypes():
    scale, bias = np.float32(0.01), np.float32(0.5)
    edge = np.array([1 << 24, -(1 << 24), 0], dtype=np.int32)
    assert ngram_lr.int8_score(edge, scale, bias).shape == (3,)
    with pytest.raises(ValueError):
        ngram_lr.int8_score(np.array([(1 << 24) + 1], dtype=np.int32), scale, bias)
    with pytest.raises(ValueError):
        ngram_lr.int8_score(np.array([-(1 << 24) - 1], dtype=np.int32), scale, bias)
    with pytest.raises(ValueError):
        ngram_lr.int8_score(np.array([np.iinfo(np.int32).min], dtype=np.int32), scale, bias)
    with pytest.raises(ValueError):
        ngram_lr.int8_score(np.array([1, 2], dtype=np.int64), scale, bias)
    with pytest.raises(ValueError):
        ngram_lr.int8_score(np.array([1.0, 2.0], dtype=np.float32), scale, bias)
    empty = ngram_lr.int8_score(np.zeros(0, dtype=np.int32), scale, bias)
    assert empty.shape == (0,) and empty.dtype == np.float32
    # A zero scale (all-zero weight tensor) gives the bias exactly.
    zero = ngram_lr.int8_score(np.array([5, -7], dtype=np.int32), np.float32(0.0), bias)
    assert zero.tolist() == [0.5, 0.5]


# --------------------------------------------------------------------------
# models: construction, headers, file sizes


def test_models_start_from_zero_whatever_the_seed():
    for seed in (0, 1, 12345):
        torch.manual_seed(seed)
        for model in (NGramLR(HOST, 10), CharCountLR(URL)):
            assert all(not t.any() for t in model.tensors())
    ngram, count = NGramLR(HOST, 10), CharCountLR(URL)
    assert [t.shape for t in ngram.tensors()] == [(1024,), (1,)]
    assert [t.shape for t in count.tensors()] == [(61,), (1,)]
    assert all(t.dtype == np.float32 for t in ngram.tensors() + count.tensors())
    assert sorted(name for name, _ in ngram.named_parameters()) == ["bias", "weight"]
    assert sorted(name for name, _ in count.named_parameters()) == ["bias", "weight"]
    assert isinstance(ngram, models.TrainableModel) and isinstance(count, models.TrainableModel)


def test_untrained_models_score_exactly_zero_in_both_precisions(tmp_path):
    strings = random_strings(seed=3, count=50, max_len=100)
    for model in (NGramLR(HOST, 8), CharCountLR(HOST)):
        for precision in lbf.PRECISIONS:
            scorer, _ = export_and_load(model, tmp_path, precision)
            scores = scorer.score(strings)
            assert scores.dtype == np.float32
            assert scores.tobytes() == np.zeros(50, dtype=np.float32).tobytes()


@pytest.mark.parametrize("log2_d", [8, 10, 12, 14, 16])
def test_ngram_file_bits(log2_d, tmp_path):
    d = 1 << log2_d
    model = with_random_weights(NGramLR(HOST, log2_d), seed=log2_d)
    scorer, path = export_and_load(model, tmp_path, "int8")
    # weights, scale, float32 bias, header
    assert 8 * path.stat().st_size == 8 * d + 32 + 32 + 128
    assert scorer.model_bits == 8 * d + 32 + 32 + 128
    scorer, path = export_and_load(model, tmp_path, "float32")
    assert 8 * path.stat().st_size == 32 * d + 32 + 128
    assert scorer.model_bits == 32 * d + 32 + 128


@pytest.mark.parametrize("kind", [HOST, URL], ids=lambda k: k.name)
def test_character_count_file_bits(kind, tmp_path):
    model = with_random_weights(CharCountLR(kind), seed=2)
    a = kind.n_symbols
    scorer, path = export_and_load(model, tmp_path, "int8")
    assert 8 * path.stat().st_size == 8 * a + 32 + 32 + 128 == scorer.model_bits
    scorer, path = export_and_load(model, tmp_path, "float32")
    assert 8 * path.stat().st_size == 32 * a + 32 + 128 == scorer.model_bits


def test_headers_and_scorer_attributes(tmp_path):
    ngram = with_random_weights(NGramLR(URL, 12), seed=1)
    count = with_random_weights(CharCountLR(HOST, window=40), seed=1)
    header = ngram.header("int8")
    assert (header.model_type, header.precision) == (serialize.TYPE_NGRAM, serialize.PREC_INT8)
    assert (header.alphabet_id, header.embedding, header.hidden, header.window) == (2, 12, 0, 128)
    header = count.header("float32")
    assert (header.model_type, header.precision) == (serialize.TYPE_CHARCOUNT, serialize.PREC_FLOAT32)
    assert (header.alphabet_id, header.embedding, header.hidden, header.window) == (1, 0, 0, 40)
    for model in (ngram, count):
        with pytest.raises(ValueError):
            model.header("float64")
        with pytest.raises(ValueError):
            model.export(tmp_path / "x.lbfm", "int16")
        for precision in lbf.PRECISIONS:
            scorer, path = export_and_load(model, tmp_path, precision)
            assert scorer.header == model.header(precision)
            assert scorer.kind_name == model.kind.name
            assert scorer.window == model.window
            assert scorer.feature_id == model.feature_id
            assert scorer.feature_id == models.window_feature_id(model.kind, model.window)
            assert scorer.model_bits == 8 * path.stat().st_size == serialize.model_bits(path)
            assert isinstance(scorer, models.Scorer)
            strings = [b"abc.example/x?y", b"", b"q" * 300]
            raw, length = scorer.featurize(strings)
            expected = encode.windows(strings, model.kind, model.window)
            assert (raw == expected[0]).all() and (length == expected[1]).all()
            trainable = model.featurize(strings)
            assert (trainable[0] == raw).all() and (trainable[1] == length).all()


def test_window_out_of_range_raises():
    for window in (0, 65536, -3):
        with pytest.raises(ValueError):
            NGramLR(HOST, 10, window)
        with pytest.raises(ValueError):
            CharCountLR(HOST, window)


def test_from_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        LinearScorer.from_file(tmp_path / "missing.lbfm")
    model = with_random_weights(NGramLR(HOST, 8), seed=1)
    _, path = export_and_load(model, tmp_path, "int8")
    data = path.read_bytes()
    (tmp_path / "short.lbfm").write_bytes(data[:-1])
    with pytest.raises(lbf.FormatError):
        LinearScorer.from_file(tmp_path / "short.lbfm")
    (tmp_path / "magic.lbfm").write_bytes(b"NOPE" + data[4:])
    with pytest.raises(lbf.FormatError):
        LinearScorer.from_file(tmp_path / "magic.lbfm")

    # A well-formed recurrent file is not a linear model.
    header = serialize.ModelHeader(
        model_type=serialize.TYPE_GRU, precision=serialize.PREC_FLOAT32,
        alphabet_id=HOST.alphabet_id, embedding=2, hidden=2, window=64,
    )
    tensors = [np.zeros(shape, dtype=np.float32) for _, shape in serialize.tensor_layout(header)]
    serialize.write_model(tmp_path / "gru.lbfm", header, tensors)
    with pytest.raises(lbf.FormatError):
        LinearScorer.from_file(tmp_path / "gru.lbfm")
    with pytest.raises(TypeError):
        LinearScorer()


# --------------------------------------------------------------------------
# exact scores from a file


@pytest.mark.parametrize("log2_d", [8, 12])
def test_int8_ngram_score_is_bit_identical_under_any_order_of_the_ngrams(log2_d, tmp_path):
    model = with_random_weights(NGramLR(HOST, log2_d), seed=17)
    scorer, path = export_and_load(model, tmp_path, "int8")
    scale, quantised, bias = stored_weights(path)
    assert quantised.dtype == np.int8 and isinstance(scale, np.float32)
    strings = random_strings(seed=19, count=200, max_len=90, alphabet=HOST.alphabet)
    strings += [b"", b"a", b"\xff" * 70]
    scores = scorer.score(strings)
    rng = np.random.Generator(np.random.PCG64(23))
    for i, string in enumerate(strings):
        occurrences = ngram_lr.reference_indices(real_bytes(string, HOST, 64), log2_d)
        orders = [list(occurrences), list(reversed(occurrences)), sorted(occurrences)]
        orders += [[occurrences[j] for j in rng.permutation(len(occurrences))] for _ in range(3)]
        for order in orders:
            # Plain integer accumulation, one n-gram at a time, in this order.
            total = 0
            for feature in order:
                total += int(quantised[feature])
            expected = np.float32(bias) + np.float32(scale) * np.float32(total)
            assert np.float32(expected).tobytes() == scores[i].tobytes()
            # The same in int32 array arithmetic, accumulated in this order.
            running = np.int32(0)
            for feature in order:
                running = np.int32(running + np.int32(quantised[feature]))
            via_function = ngram_lr.int8_score(np.array([running], dtype=np.int32), scale, bias)
            assert via_function.tobytes() == scores[i].tobytes()


def test_int8_scores_do_not_depend_on_batching_or_row_order(tmp_path, monkeypatch):
    strings = random_strings(seed=29, count=400, max_len=90, alphabet=HOST.alphabet)
    rng = np.random.Generator(np.random.PCG64(31))
    perm = rng.permutation(len(strings))
    for model in (with_random_weights(NGramLR(HOST, 10), seed=1), with_random_weights(CharCountLR(HOST), seed=2)):
        for precision in lbf.PRECISIONS:
            scorer, _ = export_and_load(model, tmp_path, precision)
            base = scorer.score(strings)
            assert scorer.score([strings[i] for i in perm]).tobytes() == base[perm].tobytes()
            for i in range(60):
                assert scorer.score([strings[i]]).tobytes() == base[i:i + 1].tobytes()
            with monkeypatch.context() as patch:
                patch.setattr(ngram_lr, "_ROW_BLOCK", 7)
                assert scorer.score(strings).tobytes() == base.tobytes()
            assert scorer.score_features(*scorer.featurize(strings)).tobytes() == base.tobytes()
            assert scorer.score([]).shape == (0,) and scorer.score([]).dtype == np.float32


def test_float32_ngram_score_is_the_float64_sum_rounded_once(tmp_path):
    model = with_random_weights(NGramLR(HOST, 12), seed=37)
    scorer, path = export_and_load(model, tmp_path, "float32")
    scale, weights, bias = stored_weights(path)
    assert scale is None and weights.dtype == np.float32
    assert weights.tobytes() == model.tensors()[0].tobytes()
    strings = random_strings(seed=41, count=300, max_len=90, alphabet=HOST.alphabet)
    scores = scorer.score(strings)
    assert scores.dtype == np.float32
    exact_matches = 0
    for i, string in enumerate(strings):
        occurrences = ngram_lr.reference_indices(real_bytes(string, HOST, 64), 12)
        exact = math.fsum(float(weights[j]) for j in occurrences) + float(bias)
        target = np.float32(exact)
        # The float64 accumulation may differ from the exact sum in its last
        # bits, which can move the float32 rounding by at most one step.
        step = np.spacing(np.abs(target)) if target != 0 else np.float32(1e-45)
        assert abs(float(scores[i]) - float(target)) <= float(step)
        exact_matches += scores[i].tobytes() == target.tobytes()
    assert exact_matches >= 0.99 * len(strings)


def test_trainable_forward_agrees_with_the_float32_scorer(tmp_path):
    strings = random_strings(seed=43, count=200, max_len=140, alphabet=URL.alphabet)
    for model in (with_random_weights(NGramLR(URL, 12), seed=3), with_random_weights(CharCountLR(URL), seed=4, spread=0.1)):
        scorer, _ = export_and_load(model, tmp_path, "float32")
        raw, length = model.featurize(strings)
        logits = model(torch.from_numpy(raw), torch.from_numpy(length))
        assert logits.shape == (200,) and logits.dtype == torch.float32 and logits.requires_grad
        scores = scorer.score_features(raw, length)
        tolerance = 1e-4 * np.maximum(1.0, np.abs(scores))
        assert (np.abs(logits.detach().numpy() - scores) <= tolerance).all()
        with pytest.raises(ValueError):
            model(torch.from_numpy(raw[:, :-1]), torch.from_numpy(length))


def test_int8_scores_stay_within_the_quantisation_error_of_float32(tmp_path):
    model = with_random_weights(NGramLR(HOST, 12), seed=47)
    int8_scorer, path = export_and_load(model, tmp_path, "int8")
    float_scorer, _ = export_and_load(model, tmp_path, "float32")
    scale, _, _ = stored_weights(path)
    strings = random_strings(seed=53, count=300, max_len=90, alphabet=HOST.alphabet)
    raw, length = encode.windows(strings, HOST)
    _, valid = ngram_lr.ngram_indices(raw, length, 12)
    occurrences = valid.sum(axis=1)
    difference = np.abs(int8_scorer.score(strings).astype(np.float64) - float_scorer.score(strings))
    # Each weight moves by at most half a quantisation step.
    assert (difference <= 0.5 * float(scale) * occurrences + 1e-4).all()
    assert difference.max() > 0


def test_character_count_scores_are_exact_integer_sums(tmp_path):
    model = with_random_weights(CharCountLR(HOST), seed=59, spread=0.3)
    scorer, path = export_and_load(model, tmp_path, "int8")
    scale, quantised, bias = stored_weights(path)
    assert quantised.shape == (HOST.n_symbols,) and quantised.dtype == np.int8
    strings = random_strings(seed=61, count=200, max_len=90, alphabet=HOST.alphabet) + [b"", b"\xc3\xa9"]
    scores = scorer.score(strings)
    table = encode.symbol_table(HOST)
    for i, string in enumerate(strings):
        real = real_bytes(string, HOST, 64)
        # weight[0] multiplies the window length in bytes; weight[s] the count
        # of symbol id s.
        total = int(quantised[0]) * len(real) + sum(int(quantised[table[byte]]) for byte in real)
        expected = np.float32(bias) + np.float32(scale) * np.float32(total)
        assert np.float32(expected).tobytes() == scores[i].tobytes()

    float_scorer, float_path = export_and_load(model, tmp_path, "float32")
    _, weights, float_bias = stored_weights(float_path)
    float_scores = float_scorer.score(strings)
    for i, string in enumerate(strings):
        real = real_bytes(string, HOST, 64)
        exact = math.fsum(
            [float(weights[0]) * len(real)] + [float(weights[table[byte]]) for byte in real]
        ) + float(float_bias)
        assert abs(float(float_scores[i]) - exact) <= 1e-5 * max(1.0, abs(exact))


def test_character_count_ignores_order_and_the_ngram_model_does_not(tmp_path):
    count_scorer, _ = export_and_load(with_random_weights(CharCountLR(HOST), seed=5), tmp_path, "int8")
    ngram_scorer, _ = export_and_load(with_random_weights(NGramLR(HOST, 14), seed=6), tmp_path, "int8")
    a, b = [b"abc123.example"], [b"elpmaxe.321cba"]
    assert count_scorer.score(a).tobytes() == count_scorer.score(b).tobytes()
    assert ngram_scorer.score(a).tobytes() != ngram_scorer.score(b).tobytes()


def test_only_the_window_is_scored(tmp_path):
    tail = bytes(HOST.alphabet[i % len(HOST.alphabet)] for i in range(64))
    head = bytes(URL.alphabet[i % len(URL.alphabet)] for i in range(128))
    for cls, args in ((NGramLR, (12,)), (CharCountLR, ())):
        host_scorer, _ = export_and_load(with_random_weights(cls(HOST, *args), seed=7), tmp_path, "int8")
        scores = host_scorer.score([tail, b"zzzz" + tail, b"\xff" * 90 + tail, tail[1:]])
        assert scores[0].tobytes() == scores[1].tobytes() == scores[2].tobytes()
        assert scores[3].tobytes() != scores[0].tobytes()
        url_scorer, _ = export_and_load(with_random_weights(cls(URL, *args), seed=8), tmp_path, "int8")
        scores = url_scorer.score([head, head + b"zzzz", head + b"\xff" * 90, head[:-1]])
        assert scores[0].tobytes() == scores[1].tobytes() == scores[2].tobytes()
        assert scores[3].tobytes() != scores[0].tobytes()


def test_score_features_rejects_wrong_shapes_and_dtypes(tmp_path):
    scorer, _ = export_and_load(with_random_weights(NGramLR(HOST, 8), seed=1), tmp_path, "int8")
    raw, length = scorer.featurize([b"abc", b"de"])
    with pytest.raises(ValueError):
        scorer.score_features(raw.astype(np.int64), length)
    with pytest.raises(ValueError):
        scorer.score_features(raw, length.astype(np.int64))
    with pytest.raises(ValueError):
        scorer.score_features(raw[:, 1:], length)
    with pytest.raises(ValueError):
        scorer.score_features(raw, length[:1])


def test_memory_mapped_features_are_accepted(tmp_path):
    scorer, _ = export_and_load(with_random_weights(NGramLR(HOST, 10), seed=1), tmp_path, "int8")
    strings = random_strings(seed=67, count=100, max_len=80, alphabet=HOST.alphabet)
    raw, length = scorer.featurize(strings)
    np.save(tmp_path / "raw.npy", raw)
    np.save(tmp_path / "length.npy", length)
    mapped = scorer.score_features(
        np.load(tmp_path / "raw.npy", mmap_mode="r"), np.load(tmp_path / "length.npy", mmap_mode="r")
    )
    assert mapped.tobytes() == scorer.score_features(raw, length).tobytes()


# --------------------------------------------------------------------------
# training


@pytest.mark.parametrize("make", [lambda: NGramLR(HOST, 10), lambda: CharCountLR(HOST)],
                         ids=["ngram", "charcount"])
def test_training_runs_more_than_one_batch_and_learns(make):
    model = make()
    keys = learnable_strings(seed=1, count=400, key_like=True)
    nonkeys = learnable_strings(seed=2, count=400, key_like=False)
    losses = run_steps(model, keys, nonkeys, steps=120)
    assert abs(losses[0] - math.log(2.0)) < 1e-6        # zero weights: every logit is 0
    assert all(np.isfinite(losses))
    assert np.mean(losses[-10:]) < 0.35
    assert all(t.any() for t in model.tensors())


def test_gradients_reach_exactly_the_weights_of_the_ngrams_present():
    model = NGramLR(HOST, 12)
    raw, length = model.featurize([b"abc"])
    model(torch.from_numpy(raw), torch.from_numpy(length)).sum().backward()
    touched = Counter(ngram_lr.reference_indices(b"abc", 12))
    gradient = model.weight.grad.numpy()
    assert set(np.flatnonzero(gradient).tolist()) == set(touched)
    for feature, occurrences in touched.items():
        assert gradient[feature] == occurrences
    assert model.bias.grad.tolist() == [1.0]


def test_a_trained_model_keeps_its_ranking_after_int8_quantisation(tmp_path):
    model = NGramLR(HOST, 10)
    keys = learnable_strings(seed=3, count=400, key_like=True)
    nonkeys = learnable_strings(seed=4, count=400, key_like=False)
    run_steps(model, keys, nonkeys, steps=150)
    scorer, _ = export_and_load(model, tmp_path, "int8")
    held_out_keys = learnable_strings(seed=5, count=300, key_like=True)
    held_out_nonkeys = learnable_strings(seed=6, count=300, key_like=False)
    key_scores, nonkey_scores = scorer.score(held_out_keys), scorer.score(held_out_nonkeys)
    assert np.median(key_scores) > np.median(nonkey_scores) + 1.0
    assert (key_scores > 0).mean() > 0.8 and (nonkey_scores <= 0).mean() > 0.8


def test_the_harness_training_loop_drives_the_linear_models():
    from lbf import train

    keys = learnable_strings(seed=7, count=200, key_like=True)
    nonkeys = learnable_strings(seed=8, count=200, key_like=False)
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=10, batch_keys=16, batch_nonkeys=16,
                            log_every=2)
    for model in (NGramLR(HOST, 8), CharCountLR(HOST)):
        try:
            log = train.train(model, model.featurize(keys), model.featurize(nonkeys), 5, 99, cfg)
        except NotImplementedError:
            pytest.skip("lbf.train.train is not implemented in this tree")
        assert log.steps == 5
        assert all(t.any() for t in model.tensors())
