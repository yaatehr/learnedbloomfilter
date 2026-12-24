"""Per-character recurrent models and their chunked scorer.

Synthetic strings and synthetic weights only. The small training loop in this
file exists to exercise the models; the harness's recipe is ``lbf.train``.
"""

import numpy as np
import pytest
import torch

import lbf
from lbf import encode, envcheck, models, serialize
from lbf.encode import HOST, TIMESTAMP, URL
from lbf.models import char_rnn
from lbf.models.char_rnn import SCORE_CHUNK, CharRNN, CharRNNScorer

#: Guard band of the protocol; the tolerances below are stated in
#: units of it.
DELTA = 1e-3


# --------------------------------------------------------------------------
# synthetic data and helpers


def synthetic_strings(kind, seed, count, key_like):
    """Strings over the kind's alphabet (plus a few bytes outside it).

    ``key_like`` strings draw mostly from the second half of the alphabet and
    the others mostly from the first half, so a model can tell them apart.
    Lengths run from 0 to beyond the window.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    alphabet = np.frombuffer(kind.alphabet, dtype=np.uint8)
    half = len(alphabet) // 2
    favoured = alphabet[half:] if key_like else alphabet[:half]
    other = np.frombuffer(b"\x00\xc3\xa9 %ABZ", dtype=np.uint8)
    out = []
    for _ in range(count):
        size = int(rng.integers(0, int(kind.window * 1.4) + 2))
        choice = rng.random(size)
        chars = np.where(
            choice < 0.75,
            favoured[rng.integers(0, len(favoured), size=size)],
            np.where(
                choice < 0.97,
                alphabet[rng.integers(0, len(alphabet), size=size)],
                other[rng.integers(0, len(other), size=size)],
            ),
        ).astype(np.uint8)
        out.append(chars.tobytes())
    return out


def run_steps(model, keys, nonkeys, steps, batch=48, lr=3e-3, seed=0):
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


def build(cell, kind, embedding, hidden, seed, window=None):
    torch.manual_seed(seed)
    return CharRNN(cell, kind, embedding, hidden, window)


def exported_scorer(model, directory, precision):
    path = directory / f"model.{precision}.lbfm"
    model.export(path, precision)
    return CharRNNScorer.from_file(path), path


#: (id, cell, kind, E, H, training steps, precision)
VARIANTS = (
    ("gru32x16-host-f32-untrained", "gru", HOST, 32, 16, 0, "float32"),
    ("gru8x8-host-i8-trained", "gru", HOST, 8, 8, 150, "int8"),
    ("lstm32x16-host-f32-trained", "lstm", HOST, 32, 16, 80, "float32"),
    ("gru8x8-url-f32-trained", "gru", URL, 8, 8, 50, "float32"),
    ("gru8x4-timestamp-i8-untrained", "gru", TIMESTAMP, 8, 4, 0, "int8"),
)


@pytest.fixture(scope="module", params=VARIANTS, ids=[v[0] for v in VARIANTS])
def variant(request, tmp_path_factory):
    """A model file of one configuration with its scorer and test strings."""
    name, cell, kind, embedding, hidden, steps, precision = request.param
    keys = synthetic_strings(kind, seed=101, count=600, key_like=True)
    nonkeys = synthetic_strings(kind, seed=202, count=600, key_like=False)
    model = build(cell, kind, embedding, hidden, seed=7)
    if steps:
        run_steps(model, keys, nonkeys, steps)
    scorer, path = exported_scorer(model, tmp_path_factory.mktemp(name), precision)
    strings = keys[:450] + nonkeys[:450] + [b"", b"a", bytes(kind.alphabet), b"\xff" * 300]
    return {
        "name": name, "cell": cell, "kind": kind, "embedding": embedding, "hidden": hidden,
        "precision": precision, "model": model, "scorer": scorer, "path": path,
        "strings": strings,
    }


@pytest.fixture(scope="module")
def chunk_invariant():
    """Result of the run-time self-probe (probe 2) in this process."""
    return bool(envcheck.probe_chunk_invariance())


def compositions(scorer, strings, seed=0):
    """Score the same strings alone and in batches of many compositions.

    Yields ``(label, reference, observed)`` float32 arrays of equal length,
    where ``reference`` holds the scores of the same strings from one in-order
    call over the whole list.
    """
    base = scorer.score(strings)
    yield "twice", base, scorer.score(strings)
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(strings)

    for trial in range(2):
        perm = rng.permutation(n)
        yield f"permutation {trial}", base[perm], scorer.score([strings[i] for i in perm])
    yield "reversed", base[::-1], scorer.score(strings[::-1])

    # Each of the first strings alone (a single query is a padded chunk).
    for i in range(120):
        yield f"alone {i}", base[i:i + 1], scorer.score([strings[i]])
    # The special strings at the end of the list, alone.
    for i in range(n - 4, n):
        yield f"alone {i}", base[i:i + 1], scorer.score([strings[i]])

    # Sub-batches of many sizes, drawn at random, in random order.
    for size in (1, 2, 3, 7, 100, SCORE_CHUNK - 1, SCORE_CHUNK, SCORE_CHUNK + 1, 2 * SCORE_CHUNK + 1):
        pick = rng.choice(n, size=min(size, n), replace=False)
        yield f"subset {size}", base[pick], scorer.score([strings[i] for i in pick])

    # One string among companions of very different content, at several
    # positions of the batch.
    fillers = {
        "empty": [b""] * 40,
        "long": [b"\xff" * 300] * 40,
        "self": None,
        "mixed": [strings[int(j)] for j in rng.choice(n, size=300, replace=False)],
    }
    for i in range(12):
        for label, companions in fillers.items():
            companions = [strings[i]] * 40 if companions is None else companions
            for position in (0, len(companions) // 2, len(companions)):
                batch = companions[:position] + [strings[i]] + companions[position:]
                observed = scorer.score(batch)[position:position + 1]
                yield f"string {i} among {label} at {position}", base[i:i + 1], observed


def numpy_recurrence(cell, tensors, symbols):
    """Per-character recurrence in float64, written from the cell equations.

    ``tensors`` are the file's tensors in file order; ``symbols`` is
    ``uint8[N, L]``. Returns ``float64[N]`` logits: the output layer applied
    to the hidden state after the last position.
    """
    emb, w_ih, w_hh, b_ih, b_hh, out_w, out_b = [np.asarray(t, dtype=np.float64) for t in tensors]
    hidden = w_hh.shape[1]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    n, length = symbols.shape
    h = np.zeros((n, hidden))
    c = np.zeros((n, hidden))
    for t in range(length):
        x = emb[symbols[:, t]]
        gi = x @ w_ih.T + b_ih
        gh = h @ w_hh.T + b_hh
        if cell == "gru":
            r = sigmoid(gi[:, :hidden] + gh[:, :hidden])
            z = sigmoid(gi[:, hidden:2 * hidden] + gh[:, hidden:2 * hidden])
            cand = np.tanh(gi[:, 2 * hidden:] + r * gh[:, 2 * hidden:])
            h = (1.0 - z) * cand + z * h
        else:
            gates = gi + gh
            i = sigmoid(gates[:, :hidden])
            f = sigmoid(gates[:, hidden:2 * hidden])
            g = np.tanh(gates[:, 2 * hidden:3 * hidden])
            o = sigmoid(gates[:, 3 * hidden:])
            c = f * c + i * g
            h = o * np.tanh(c)
    return (h @ out_w.T)[:, 0] + out_b[0]


# --------------------------------------------------------------------------
# parameter counts and structure


def test_gru_32_16_has_2417_recurrent_and_output_parameters_plus_32_per_symbol():
    assert char_rnn.recurrent_parameter_count("gru", 32, 16) == 2417
    for kind in (HOST, URL, TIMESTAMP):
        model = build("gru", kind, 32, 16, seed=0)
        total = sum(p.numel() for p in model.parameters())
        assert total == 2417 + 32 * kind.n_symbols
        assert model.embedding.weight.numel() == 32 * kind.n_symbols
        assert sum(t.size for t in model.tensors()) == total


@pytest.mark.parametrize("cell,gates", [("gru", 3), ("lstm", 4)])
@pytest.mark.parametrize("embedding,hidden", [(8, 4), (8, 8), (8, 16), (32, 16), (5, 3), (1, 1)])
def test_parameter_count_formula_matches_the_modules(cell, gates, embedding, hidden):
    expected = gates * hidden * (embedding + hidden) + 2 * gates * hidden + hidden + 1
    assert char_rnn.recurrent_parameter_count(cell, embedding, hidden) == expected
    model = build(cell, HOST, embedding, hidden, seed=0)
    recurrent = sum(p.numel() for p in model.rnn.parameters())
    output = sum(p.numel() for p in model.out.parameters())
    assert recurrent + output == expected
    header = model.header("float32")
    assert serialize.parameter_count(header) == expected + embedding * HOST.n_symbols


@pytest.mark.parametrize(
    "cell,embedding,hidden", [("rnn", 8, 8), ("GRU", 8, 8), ("gru", 0, 8), ("gru", 8, 0),
                               ("lstm", -1, 4), ("gru", 8, 65536), ("gru", 2.5, 4)]
)
def test_invalid_cell_or_size_raises(cell, embedding, hidden):
    with pytest.raises(ValueError):
        char_rnn.recurrent_parameter_count(cell, embedding, hidden)
    with pytest.raises(ValueError):
        CharRNN(cell, HOST, embedding, hidden)


def test_module_structure_is_embedding_one_recurrent_layer_and_a_linear_output():
    for cell, cls in (("gru", torch.nn.GRU), ("lstm", torch.nn.LSTM)):
        model = build(cell, URL, 8, 4, seed=0)
        assert isinstance(model.embedding, torch.nn.Embedding)
        assert model.embedding.num_embeddings == URL.n_symbols == 61
        assert model.embedding.embedding_dim == 8
        assert model.embedding.padding_idx is None
        assert type(model.rnn) is cls
        assert model.rnn.input_size == 8 and model.rnn.hidden_size == 4
        assert model.rnn.num_layers == 1 and model.rnn.batch_first and model.rnn.bias
        assert not model.rnn.bidirectional and model.rnn.dropout == 0
        assert isinstance(model.out, torch.nn.Linear)
        assert (model.out.in_features, model.out.out_features) == (4, 1)
        assert model.window == 128 and model.kind is URL
        assert (model.cell, model.embedding_size, model.hidden_size) == (cell, 8, 4)
        assert isinstance(model, models.TrainableModel)
        # Nothing but the three sub-modules holds tensors (no stored state).
        assert [name for name, _ in model.named_children()] == ["embedding", "rnn", "out"]
        assert list(model.buffers()) == []


def test_window_argument_and_feature_id():
    default = build("gru", HOST, 8, 4, seed=0)
    assert default.window == 64
    assert default.feature_id == models.window_feature_id(HOST, 64)
    custom = build("gru", HOST, 8, 4, seed=0, window=20)
    assert custom.window == 20
    assert custom.feature_id == models.window_feature_id(HOST, 20)
    raw, length = custom.featurize([b"abc", b"x" * 50])
    assert raw.shape == (2, 20) and length.tolist() == [3, 20]
    expected = encode.windows([b"abc", b"x" * 50], HOST, 20)
    assert (raw == expected[0]).all() and (length == expected[1]).all()
    with pytest.raises(ValueError):
        CharRNN("gru", HOST, 8, 4, window=0)


def test_default_initialisation_follows_the_torch_seed():
    first = build("gru", HOST, 8, 8, seed=123).tensors()
    again = build("gru", HOST, 8, 8, seed=123).tensors()
    other = build("gru", HOST, 8, 8, seed=124).tensors()
    assert all(a.tobytes() == b.tobytes() for a, b in zip(first, again))
    assert any(a.tobytes() != b.tobytes() for a, b in zip(first, other))


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_tensors_are_in_file_order_with_the_layout_shapes(cell):
    model = build(cell, HOST, 8, 4, seed=1)
    tensors = model.tensors()
    layout = serialize.tensor_layout(model.header("float32"))
    assert [name for name, _ in layout] == [
        "embedding", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "out_weight", "out_bias",
    ]
    assert [t.shape for t in tensors] == [shape for _, shape in layout]
    assert all(t.dtype == np.float32 for t in tensors)
    sources = (
        model.embedding.weight, model.rnn.weight_ih_l0, model.rnn.weight_hh_l0,
        model.rnn.bias_ih_l0, model.rnn.bias_hh_l0, model.out.weight, model.out.bias,
    )
    for tensor, source in zip(tensors, sources):
        assert tensor.tobytes() == source.detach().numpy().tobytes()
    # The arrays are copies: changing them leaves the model untouched.
    tensors[0][...] = 0.0
    assert model.embedding.weight.abs().sum() > 0


# --------------------------------------------------------------------------
# forward pass


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_forward_returns_one_float32_logit_per_row(cell):
    model = build(cell, HOST, 8, 4, seed=2)
    strings = synthetic_strings(HOST, seed=1, count=9, key_like=True)
    raw, length = model.featurize(strings)
    logits = model(torch.from_numpy(raw), torch.from_numpy(length))
    assert logits.shape == (9,) and logits.dtype == torch.float32
    assert logits.requires_grad
    single = model(torch.from_numpy(raw[:1]), torch.from_numpy(length[:1]))
    assert single.shape == (1,)


def test_forward_rejects_another_window_and_wrong_dtypes():
    model = build("gru", HOST, 8, 4, seed=2)
    raw, length = encode.windows([b"abc"], HOST, 32)
    with pytest.raises(ValueError):
        model(torch.from_numpy(raw), torch.from_numpy(length))
    raw, length = model.featurize([b"abc"])
    with pytest.raises(ValueError):
        model(torch.from_numpy(raw.astype(np.int64)), torch.from_numpy(length))
    with pytest.raises(ValueError):
        model(torch.from_numpy(raw), torch.from_numpy(length.astype(np.int64)))


def test_the_logit_is_the_per_character_recurrence_of_the_file_weights(variant):
    # The network must run one recurrent step per window position (left
    # padding included, with the padding symbol's own embedding row) and read
    # the hidden state after the last position. A float64 recurrence written
    # from the cell equations, fed with the file's tensors, must agree.
    scorer, kind = variant["scorer"], variant["kind"]
    strings = variant["strings"][:150] + variant["strings"][-4:]
    _, tensors = serialize.read_model(variant["path"])
    symbols = encode.encode(strings, kind, scorer.window)
    expected = numpy_recurrence(variant["cell"], tensors, symbols)
    scores = scorer.score(strings)
    assert scores.dtype == np.float32 and scores.shape == (len(strings),)
    assert np.abs(scores - expected).max() <= 2e-5 * max(1.0, np.abs(expected).max())


def test_the_output_is_a_logit_not_a_probability():
    model = build("gru", HOST, 8, 8, seed=3)
    with torch.no_grad():
        model.out.bias.fill_(-25.0)
    raw, length = model.featurize([b"example.org", b""])
    logits = model(torch.from_numpy(raw), torch.from_numpy(length))
    assert (logits < -20).all()
    with torch.no_grad():
        model.out.bias.fill_(25.0)
    logits = model(torch.from_numpy(raw), torch.from_numpy(length))
    assert (logits > 20).all()


def test_position_matters_so_the_model_is_not_a_bag_of_characters():
    model = build("gru", HOST, 8, 8, seed=4)
    raw, length = model.featurize([b"abcdefgh.example", b"hgfedcba.example"[::-1][::-1], b"example.abcdefgh"])
    with torch.no_grad():
        a, b, c = model(torch.from_numpy(raw), torch.from_numpy(length)).tolist()
    assert a != b and a != c


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_no_state_is_kept_between_calls(cell):
    model = build(cell, HOST, 8, 8, seed=5)
    first = synthetic_strings(HOST, seed=1, count=40, key_like=True)
    second = synthetic_strings(HOST, seed=2, count=17, key_like=False)
    a = [torch.from_numpy(x) for x in model.featurize(first)]
    b = [torch.from_numpy(x) for x in model.featurize(second)]
    with torch.no_grad():
        before = model(*a).numpy().copy()
        model(*b)
        model(*b)
        after = model(*a).numpy().copy()
    assert before.tobytes() == after.tobytes()
    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model(*b)
    assert set(model.state_dict()) == set(state_before)
    assert all(torch.equal(v, state_before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_training_runs_more_than_one_batch(cell):
    # Every batch builds its own graph: several consecutive backward passes
    # must work without retaining a graph, and every tensor must move.
    model = build(cell, HOST, 8, 8, seed=6)
    keys = synthetic_strings(HOST, seed=11, count=300, key_like=True)
    nonkeys = synthetic_strings(HOST, seed=12, count=300, key_like=False)
    before = model.tensors()
    losses = run_steps(model, keys, nonkeys, steps=6)
    assert len(losses) == 6 and all(np.isfinite(losses))
    after = model.tensors()
    assert all(a.tobytes() != b.tobytes() for a, b in zip(before, after))


def test_the_model_learns_a_separable_synthetic_problem():
    model = build("gru", HOST, 8, 8, seed=7)
    keys = synthetic_strings(HOST, seed=21, count=500, key_like=True)
    nonkeys = synthetic_strings(HOST, seed=22, count=500, key_like=False)
    losses = run_steps(model, keys, nonkeys, steps=150, lr=1e-2)
    assert np.mean(losses[:5]) > 0.55
    assert np.mean(losses[-10:]) < 0.35


def test_the_harness_training_loop_drives_the_model():
    from lbf import train

    model = build("gru", HOST, 8, 4, seed=8)
    keys = synthetic_strings(HOST, seed=31, count=200, key_like=True)
    nonkeys = synthetic_strings(HOST, seed=32, count=200, key_like=False)
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=10, batch_keys=16, batch_nonkeys=16,
                            log_every=2)
    before = model.tensors()
    try:
        log = train.train(model, model.featurize(keys), model.featurize(nonkeys), 5, 99, cfg)
    except NotImplementedError:
        pytest.skip("lbf.train.train is not implemented in this tree")
    assert log.steps == 5
    assert all(a.tobytes() != b.tobytes() for a, b in zip(before, model.tensors()))


# --------------------------------------------------------------------------
# model file and scorer


def test_scorer_attributes_come_from_the_file(variant):
    scorer, model, kind = variant["scorer"], variant["model"], variant["kind"]
    header = scorer.header
    assert header.model_type == {"gru": serialize.TYPE_GRU, "lstm": serialize.TYPE_LSTM}[variant["cell"]]
    assert header.precision == serialize.PRECISION_CODES[variant["precision"]]
    assert header.alphabet_id == kind.alphabet_id
    assert (header.embedding, header.hidden) == (variant["embedding"], variant["hidden"])
    assert header.window == kind.window == scorer.window
    assert header == model.header(variant["precision"])
    assert scorer.kind_name == kind.name
    assert scorer.feature_id == model.feature_id == models.window_feature_id(kind, kind.window)
    size = variant["path"].stat().st_size
    assert scorer.model_bits == 8 * size == serialize.model_bits(variant["path"])
    assert size == serialize.expected_file_bytes(header)
    assert isinstance(scorer, models.Scorer)
    raw, length = scorer.featurize(variant["strings"][:5])
    expected = encode.windows(variant["strings"][:5], kind)
    assert (raw == expected[0]).all() and (length == expected[1]).all()


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_export_sizes_in_both_precisions(cell, tmp_path):
    gates = 3 if cell == "gru" else 4
    embedding, hidden, symbols = 8, 16, HOST.n_symbols
    model = build(cell, HOST, embedding, hidden, seed=9)
    n_parameters = symbols * embedding + char_rnn.recurrent_parameter_count(cell, embedding, hidden)
    assert n_parameters == symbols * embedding + gates * hidden * (embedding + hidden) + 2 * gates * hidden + hidden + 1
    written = model.export(tmp_path / "a.lbfm", "float32")
    assert 8 * written == 128 + 32 * n_parameters
    assert (tmp_path / "a.lbfm").stat().st_size == written
    written = model.export(tmp_path / "b.lbfm", "int8")
    # Six multi-element tensors carry a scale; the single output bias is float32.
    assert 8 * written == 128 + 8 * (n_parameters - 1) + 6 * 32 + 32
    assert (tmp_path / "b.lbfm").stat().st_size == written
    with pytest.raises(ValueError):
        model.export(tmp_path / "c.lbfm", "float16")
    with pytest.raises(ValueError):
        model.header("INT8")
    assert not (tmp_path / "c.lbfm").exists()


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_float32_file_reproduces_the_training_model_bit_for_bit(cell, tmp_path):
    model = build(cell, HOST, 8, 8, seed=10)
    scorer, path = exported_scorer(model, tmp_path, "float32")
    _, tensors = serialize.read_model(path)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(tensors, model.tensors()))
    strings = synthetic_strings(HOST, seed=41, count=SCORE_CHUNK, key_like=True)
    raw, length = scorer.featurize(strings)
    model.eval()
    with torch.no_grad():
        direct = model(torch.from_numpy(raw), torch.from_numpy(length)).numpy()
    # Same weights, same rows, same batch shape: the same bits.
    assert scorer.score_features(raw, length).tobytes() == direct.tobytes()
    assert scorer.raw_forward(raw, length).tobytes() == direct.tobytes()


def test_int8_file_is_scored_with_its_dequantised_weights(tmp_path):
    model = build("gru", HOST, 8, 8, seed=11)
    keys = synthetic_strings(HOST, seed=51, count=300, key_like=True)
    nonkeys = synthetic_strings(HOST, seed=52, count=300, key_like=False)
    run_steps(model, keys, nonkeys, steps=40)
    int8_scorer, int8_path = exported_scorer(model, tmp_path, "int8")
    float_scorer, _ = exported_scorer(model, tmp_path, "float32")

    # A float32 file holding the dequantised tensors must score identically.
    header, dequantised = serialize.read_model(int8_path)
    as_float = serialize.ModelHeader(
        model_type=header.model_type, precision=serialize.PREC_FLOAT32,
        alphabet_id=header.alphabet_id, embedding=header.embedding, hidden=header.hidden,
        window=header.window,
    )
    twin_path = tmp_path / "twin.lbfm"
    serialize.write_model(twin_path, as_float, dequantised)
    twin = CharRNNScorer.from_file(twin_path)
    strings = keys[:200] + nonkeys[:200]
    assert int8_scorer.score(strings).tobytes() == twin.score(strings).tobytes()

    # Quantisation changes the weights, so the scores move, but only a little.
    difference = np.abs(int8_scorer.score(strings) - float_scorer.score(strings))
    assert difference.max() > 0
    assert difference.max() < 0.5
    assert int8_scorer.model_bits < float_scorer.model_bits


def test_from_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        CharRNNScorer.from_file(tmp_path / "missing.lbfm")

    model = build("gru", HOST, 8, 4, seed=12)
    path = tmp_path / "m.lbfm"
    model.export(path, "float32")
    data = path.read_bytes()

    (tmp_path / "short.lbfm").write_bytes(data[:-3])
    with pytest.raises(lbf.FormatError):
        CharRNNScorer.from_file(tmp_path / "short.lbfm")
    (tmp_path / "long.lbfm").write_bytes(data + b"\x00")
    with pytest.raises(lbf.FormatError):
        CharRNNScorer.from_file(tmp_path / "long.lbfm")
    (tmp_path / "magic.lbfm").write_bytes(b"XXXX" + data[4:])
    with pytest.raises(lbf.FormatError):
        CharRNNScorer.from_file(tmp_path / "magic.lbfm")

    # A well-formed file of a linear model is not a recurrent model.
    linear_header = serialize.ModelHeader(
        model_type=serialize.TYPE_CHARCOUNT, precision=serialize.PREC_FLOAT32,
        alphabet_id=HOST.alphabet_id, embedding=0, hidden=0, window=64,
    )
    linear_path = tmp_path / "linear.lbfm"
    serialize.write_model(
        linear_path, linear_header,
        [np.zeros(HOST.n_symbols, dtype=np.float32), np.zeros(1, dtype=np.float32)],
    )
    with pytest.raises(lbf.FormatError):
        CharRNNScorer.from_file(linear_path)

    with pytest.raises(TypeError):
        CharRNNScorer()


def test_loading_a_scorer_leaves_the_torch_generator_untouched(tmp_path):
    model = build("lstm", HOST, 8, 4, seed=13)
    path = tmp_path / "m.lbfm"
    model.export(path, "float32")
    torch.manual_seed(2024)
    expected = torch.rand(5)
    torch.manual_seed(2024)
    CharRNNScorer.from_file(path)
    assert torch.equal(torch.rand(5), expected)


def test_scorer_weights_are_frozen_and_scoring_builds_no_graph(variant):
    scorer = variant["scorer"]
    assert not scorer._net.training
    assert all(not p.requires_grad for p in scorer._net.parameters())
    before = [p.detach().clone() for p in scorer._net.parameters()]
    scorer.score(variant["strings"][:300])
    assert all(torch.equal(a, b) for a, b in zip(before, scorer._net.parameters()))


# --------------------------------------------------------------------------
# the chunk rule


@pytest.mark.parametrize("n", [1, 2, SCORE_CHUNK - 1, SCORE_CHUNK, SCORE_CHUNK + 1, 2 * SCORE_CHUNK + 44])
def test_every_forward_pass_of_the_scorer_has_exactly_256_rows(variant, n, monkeypatch):
    assert SCORE_CHUNK == 256
    scorer = variant["scorer"]
    strings = (variant["strings"] * 2)[:n]
    raw, length = scorer.featurize(strings)
    seen = []
    net_forward = scorer._net.forward

    def recording_forward(raw_tensor, length_tensor):
        seen.append((raw_tensor.numpy().copy(), length_tensor.numpy().copy()))
        return net_forward(raw_tensor, length_tensor)

    monkeypatch.setattr(scorer._net, "forward", recording_forward)
    scores = scorer.score_features(raw, length)
    assert scores.shape == (n,) and scores.dtype == np.float32

    assert len(seen) == -(-n // SCORE_CHUNK)
    for index, (chunk_raw, chunk_length) in enumerate(seen):
        assert chunk_raw.shape == (SCORE_CHUNK, scorer.window)
        assert chunk_length.shape == (SCORE_CHUNK,)
        start = index * SCORE_CHUNK
        rows = min(SCORE_CHUNK, n - start)
        # Rows in order, then the chunk's last row repeated.
        assert (chunk_raw[:rows] == raw[start:start + rows]).all()
        assert (chunk_length[:rows] == length[start:start + rows]).all()
        assert (chunk_raw[rows:] == raw[start + rows - 1]).all()
        assert (chunk_length[rows:] == length[start + rows - 1]).all()


def test_no_rows_means_no_forward_pass(variant, monkeypatch):
    scorer = variant["scorer"]

    def fail(*_):
        raise AssertionError("the network must not be called for zero rows")

    monkeypatch.setattr(scorer._net, "forward", fail)
    for scores in (scorer.score([]), scorer.raw_forward(*scorer.featurize([]))):
        assert scores.shape == (0,) and scores.dtype == np.float32


def test_score_is_score_features_of_featurize(variant):
    scorer = variant["scorer"]
    strings = variant["strings"][:300]
    assert scorer.score(strings).tobytes() == scorer.score_features(*scorer.featurize(strings)).tobytes()


def test_score_features_rejects_wrong_shapes_and_dtypes(variant):
    scorer, kind = variant["scorer"], variant["kind"]
    raw, length = scorer.featurize([b"abc", b"de"])
    for call in (scorer.score_features, scorer.raw_forward):
        with pytest.raises(ValueError):
            call(raw.astype(np.int64), length)
        with pytest.raises(ValueError):
            call(raw, length.astype(np.int64))
        with pytest.raises(ValueError):
            call(raw[:, 1:], length)
        with pytest.raises(ValueError):
            call(raw, length[:1])
        with pytest.raises(ValueError):
            call(raw, np.array([kind.window + 1, 0], dtype=np.int32))


def test_memory_mapped_features_are_accepted(variant, tmp_path):
    scorer = variant["scorer"]
    strings = variant["strings"][:300]
    raw, length = scorer.featurize(strings)
    np.save(tmp_path / "raw.npy", raw)
    np.save(tmp_path / "length.npy", length)
    mapped = scorer.score_features(
        np.load(tmp_path / "raw.npy", mmap_mode="r"), np.load(tmp_path / "length.npy", mmap_mode="r")
    )
    assert mapped.tobytes() == scorer.score_features(raw, length).tobytes()


# --------------------------------------------------------------------------
# a string's logit alone and in any batch


def test_logit_alone_and_in_any_batch_within_the_guard_band_tolerances(variant):
    scorer, strings = variant["scorer"], variant["strings"]
    base = scorer.score(strings)
    assert np.isfinite(base).all()
    # The test's threshold: the score with the most scores within 1 of it, so
    # that the tighter tolerance near tau is exercised on many strings.
    ordered = np.sort(base.astype(np.float64))
    crowd = np.searchsorted(ordered, ordered + 1.0) - np.searchsorted(ordered, ordered - 1.0)
    tau = np.float32(ordered[int(np.argmax(crowd))])
    worst = worst_near = 0.0
    n_near = 0
    for label, reference, observed in compositions(scorer, strings):
        assert observed.shape == reference.shape and observed.dtype == np.float32, label
        difference = np.abs(observed.astype(np.float64) - reference.astype(np.float64))
        bound = DELTA / 100 * np.maximum(1.0, np.abs(reference.astype(np.float64)))
        assert (difference <= bound).all(), (label, float(difference.max()))
        near = np.abs(reference.astype(np.float64) - float(tau)) < 1.0
        if near.any():
            assert (difference[near] < DELTA / 10).all(), (label, float(difference[near].max()))
            worst_near = max(worst_near, float(difference[near].max()))
            n_near += int(near.sum())
        worst = max(worst, float(difference.max()))
    assert n_near > 100, "the tolerance near tau was not exercised"
    print(f"{variant['name']}: largest difference {worst:.3g}, within 1 of tau {worst_near:.3g}")


def test_logit_alone_and_in_any_batch_is_bit_identical_when_probe_2_holds(variant, chunk_invariant):
    if not chunk_invariant:
        pytest.skip(
            "self-probe 2 (lbf.envcheck.probe_chunk_invariance) reports no chunk invariance "
            "in this environment: bit-identity is not asserted, only the tolerances"
        )
    scorer, strings = variant["scorer"], variant["strings"]
    for label, reference, observed in compositions(scorer, strings, seed=1):
        assert observed.tobytes() == reference.tobytes(), label


def test_raw_batch_of_one_forward_is_within_8e_6_of_the_scoring_function(variant):
    scorer, strings = variant["scorer"], variant["strings"]
    picks = list(range(250)) + list(range(len(strings) - 4, len(strings)))
    raw, length = scorer.featurize([strings[i] for i in picks])
    scored = scorer.score_features(raw, length).astype(np.float64)
    worst = 0.0
    for row in range(len(picks)):
        single = scorer.raw_forward(raw[row:row + 1], length[row:row + 1])
        assert single.shape == (1,) and single.dtype == np.float32
        difference = abs(float(single[0]) - scored[row])
        assert difference <= 8e-6 * max(1.0, abs(scored[row])), (row, difference)
        worst = max(worst, difference)
    print(f"{variant['name']}: largest batch-of-one difference {worst:.3g}")


# --------------------------------------------------------------------------
# what the model sees of a string


def test_a_long_string_is_scored_on_its_window_only(variant):
    scorer, kind = variant["scorer"], variant["kind"]
    body = bytes(kind.alphabet[i % len(kind.alphabet)] for i in range(kind.window))
    if kind.keep == encode.KEEP_LAST:
        same = [b"aaaa" + body, b"\xff\xff" * 40 + body, body]
    else:
        same = [body + b"aaaa", body + b"\xff\xff" * 40, body]
    scores = [scorer.score([s]) for s in same]
    assert scores[0].tobytes() == scores[1].tobytes() == scores[2].tobytes()
    # Control: a change inside the window (its last position, the input of the
    # final recurrent step) does change the score.
    different = body[:-1] + b"\xff"
    assert scorer.score([different]).tobytes() != scores[0].tobytes()


def test_every_byte_outside_the_alphabet_is_the_same_unknown_symbol(variant):
    scorer, kind = variant["scorer"], variant["kind"]
    outside = [b for b in (0x00, 0x7F, 0x80, 0xC3, 0xFF, ord("A"), ord("\t")) if b not in kind.alphabet]
    first = kind.alphabet[:1]
    scores = [scorer.score([first + bytes([b]) + first * 3]) for b in outside]
    assert all(s.tobytes() == scores[0].tobytes() for s in scores)
    # Unknown is not padding: a string of one unknown byte is not the empty string.
    assert scorer.score([b"\xff"]).tobytes() != scorer.score([b""]).tobytes()
