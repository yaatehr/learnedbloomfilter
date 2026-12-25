"""Model file format, int8 quantisation and model bits.

The models here are built in the test from ``torch.nn`` modules with seeded
random weights; nothing is read from a dataset and no expected value derives
from one. Expected sizes are counted from the torch modules themselves.
"""

import hashlib
import os
import struct

import numpy as np
import pytest
import torch

import lbf
from lbf import encode, serialize

# (cell, embedding size I, hidden size H, alphabet). E == H cases are included
# on purpose: there the two weight matrices have the same shape, so only the
# logits can tell a swapped order.
CASES = [
    ("gru", 8, 4, encode.HOST),
    ("gru", 8, 8, encode.HOST),
    ("gru", 32, 16, encode.URL),
    ("gru", 5, 3, encode.TIMESTAMP),
    ("gru", 1, 1, encode.HOST),
    ("gru", 3, 1, encode.URL),
    ("gru", 1, 7, encode.TIMESTAMP),
    ("lstm", 32, 16, encode.HOST),
    ("lstm", 6, 6, encode.URL),
    ("lstm", 1, 1, encode.TIMESTAMP),
    ("lstm", 13, 2, encode.HOST),
    ("lstm", 2, 9, encode.URL),
]
CASE_IDS = [f"{c}-{e}-{h}-{k.name}" for c, e, h, k in CASES]

TYPE_OF = {"gru": serialize.TYPE_GRU, "lstm": serialize.TYPE_LSTM}
NAMES = ["embedding", "weight_ih", "weight_hh", "bias_ih", "bias_hh", "out_weight", "out_bias"]


class Net(torch.nn.Module):
    """Embedding, one recurrent layer over the positions, a linear output."""

    def __init__(self, cell, n_symbols, embedding, hidden):
        super().__init__()
        self.emb = torch.nn.Embedding(n_symbols, embedding)
        rnn = torch.nn.GRU if cell == "gru" else torch.nn.LSTM
        self.rnn = rnn(embedding, hidden, batch_first=True)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, symbols):
        states, _ = self.rnn(self.emb(symbols))
        return self.out(states[:, -1, :]).squeeze(1)

    def file_parameters(self):
        """The parameters in the file order of the format."""
        return [
            self.emb.weight, self.rnn.weight_ih_l0, self.rnn.weight_hh_l0,
            self.rnn.bias_ih_l0, self.rnn.bias_hh_l0, self.out.weight, self.out.bias,
        ]

    def file_tensors(self):
        return [p.detach().numpy().copy() for p in self.file_parameters()]

    def load_file_tensors(self, tensors):
        with torch.no_grad():
            for parameter, value in zip(self.file_parameters(), tensors, strict=True):
                assert tuple(parameter.shape) == value.shape
                parameter.copy_(torch.from_numpy(np.ascontiguousarray(value)))


def make_net(cell, embedding, hidden, kind, seed=0):
    torch.manual_seed(seed)
    net = Net(cell, kind.n_symbols, embedding, hidden)
    with torch.no_grad():
        # Biases and embeddings away from the default ranges, so that every
        # tensor has its own scale.
        for i, parameter in enumerate(net.file_parameters()):
            parameter.mul_(1.0 + 0.37 * i)
    return net


def make_header(cell, embedding, hidden, kind, precision, window=24):
    return serialize.ModelHeader(
        model_type=TYPE_OF[cell],
        precision=precision,
        alphabet_id=kind.alphabet_id,
        embedding=embedding,
        hidden=hidden,
        window=window,
    )


def symbols_for(kind, window=24, rows=37, seed=1):
    rng = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(rng.integers(0, kind.n_symbols, size=(rows, window), dtype=np.int64))


def logits(net, symbols):
    with torch.no_grad():
        out = net(symbols).numpy().copy()
    assert out.dtype == np.float32
    return out


def bits_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# --------------------------------------------------------------------------
# File size
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cell,embedding,hidden,kind", CASES, ids=CASE_IDS)
def test_file_bits_for_arbitrary_recurrent_sizes(cell, embedding, hidden, kind, tmp_path):
    net = make_net(cell, embedding, hidden, kind)
    # Counted from the torch modules, not from the layout under test.
    module_parameters = (
        list(net.emb.parameters()) + list(net.rnn.parameters()) + list(net.out.parameters())
    )
    assert len(module_parameters) == 7
    n_parameters = sum(p.numel() for p in module_parameters)
    multi = [p.numel() for p in module_parameters if p.numel() > 1]
    single = [p.numel() for p in module_parameters if p.numel() == 1]
    assert len(single) == (2 if hidden == 1 else 1)

    expect = {
        serialize.PREC_FLOAT32: 128 + 32 * n_parameters,
        serialize.PREC_INT8: 128 + 8 * sum(multi) + 32 * len(multi) + 32 * len(single),
    }
    for precision, bits in expect.items():
        header = make_header(cell, embedding, hidden, kind, precision)
        path = tmp_path / f"model.{precision}.lbfm"
        written = serialize.write_model(path, header, net.file_tensors())
        assert 8 * written == bits
        assert 8 * os.path.getsize(path) == bits
        assert serialize.model_bits(path) == bits
        assert 8 * serialize.expected_file_bytes(header) == bits
        assert serialize.parameter_count(header) == n_parameters
    assert expect[serialize.PREC_INT8] < expect[serialize.PREC_FLOAT32]


def test_parameter_count_of_a_gru_32_16():
    for kind in (encode.HOST, encode.URL, encode.TIMESTAMP):
        header = make_header("gru", 32, 16, kind, serialize.PREC_FLOAT32)
        assert serialize.parameter_count(header) == 2_417 + 32 * kind.n_symbols


def test_layout_names_shapes_and_gate_counts():
    for cell, gates in (("gru", 3), ("lstm", 4)):
        header = make_header(cell, 5, 7, encode.HOST, serialize.PREC_INT8)
        assert serialize.tensor_layout(header) == [
            ("embedding", (41, 5)),
            ("weight_ih", (gates * 7, 5)),
            ("weight_hh", (gates * 7, 7)),
            ("bias_ih", (gates * 7,)),
            ("bias_hh", (gates * 7,)),
            ("out_weight", (1, 7)),
            ("out_bias", (1,)),
        ]
        # The layout does not depend on the precision.
        other = make_header(cell, 5, 7, encode.HOST, serialize.PREC_FLOAT32)
        assert serialize.tensor_layout(other) == serialize.tensor_layout(header)


@pytest.mark.parametrize("log2_d", [0, 1, 4, 8, 12, 16])
def test_linear_model_layouts_and_sizes(log2_d, tmp_path):
    d = 2 ** log2_d
    for kind in (encode.HOST, encode.URL):
        ngram = {
            p: serialize.ModelHeader(serialize.TYPE_NGRAM, p, kind.alphabet_id, log2_d, 0, kind.window)
            for p in (serialize.PREC_FLOAT32, serialize.PREC_INT8)
        }
        assert serialize.tensor_layout(ngram[serialize.PREC_INT8]) == [("weight", (d,)), ("bias", (1,))]
        assert 8 * serialize.expected_file_bytes(ngram[serialize.PREC_FLOAT32]) == 128 + 32 * d + 32
        if d > 1:
            assert 8 * serialize.expected_file_bytes(ngram[serialize.PREC_INT8]) == 8 * d + 32 + 32 + 128
        else:   # a single weight is a single-element tensor
            assert 8 * serialize.expected_file_bytes(ngram[serialize.PREC_INT8]) == 32 + 32 + 128

        count = {
            p: serialize.ModelHeader(serialize.TYPE_CHARCOUNT, p, kind.alphabet_id, 0, 0, kind.window)
            for p in (serialize.PREC_FLOAT32, serialize.PREC_INT8)
        }
        a = kind.n_symbols
        assert serialize.tensor_layout(count[serialize.PREC_INT8]) == [("weight", (a,)), ("bias", (1,))]
        assert 8 * serialize.expected_file_bytes(count[serialize.PREC_FLOAT32]) == 128 + 32 * a + 32
        assert 8 * serialize.expected_file_bytes(count[serialize.PREC_INT8]) == 128 + 8 * a + 32 + 32

    rng = np.random.Generator(np.random.PCG64(log2_d))
    header = serialize.ModelHeader(serialize.TYPE_NGRAM, serialize.PREC_INT8, 1, log2_d, 0, 64)
    tensors = [rng.normal(size=d).astype(np.float32), np.array([0.25], dtype=np.float32)]
    path = tmp_path / "ngram.lbfm"
    assert serialize.write_model(path, header, tensors) == serialize.expected_file_bytes(header)
    back_header, back = serialize.read_model(path)
    assert back_header == header
    assert bits_equal(back[1], tensors[1]), "the bias is stored as float32 in an int8 file"


# --------------------------------------------------------------------------
# Reload
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cell,embedding,hidden,kind", CASES, ids=CASE_IDS)
def test_float32_reload_is_bit_exact_and_reproduces_logits(cell, embedding, hidden, kind, tmp_path):
    net = make_net(cell, embedding, hidden, kind)
    tensors = net.file_tensors()
    header = make_header(cell, embedding, hidden, kind, serialize.PREC_FLOAT32)
    path = tmp_path / "model.f32.lbfm"
    serialize.write_model(path, header, tensors)

    back_header, back = serialize.read_model(path)
    assert back_header == header
    assert len(back) == 7
    for written, read in zip(tensors, back):
        assert bits_equal(written, read)

    raw_header, raw = serialize.read_model_raw(path)
    assert raw_header == header
    assert [t.name for t in raw] == NAMES
    assert all(t.scale is None and t.values.dtype == np.float32 for t in raw)

    symbols = symbols_for(kind)
    reloaded = Net(cell, kind.n_symbols, embedding, hidden)
    reloaded.load_file_tensors(back)
    reference = logits(net, symbols)
    assert np.isfinite(reference).all() and np.unique(reference).size > 1
    assert bits_equal(logits(reloaded, symbols), reference)


@pytest.mark.parametrize("cell,embedding,hidden,kind", CASES, ids=CASE_IDS)
def test_int8_reload_gives_the_dequantised_weights_and_their_logits(cell, embedding, hidden, kind, tmp_path):
    net = make_net(cell, embedding, hidden, kind)
    tensors = net.file_tensors()
    header = make_header(cell, embedding, hidden, kind, serialize.PREC_INT8)
    path = tmp_path / "model.i8.lbfm"
    serialize.write_model(path, header, tensors)

    raw_header, raw = serialize.read_model_raw(path)
    assert raw_header == header
    assert [t.name for t in raw] == NAMES
    _header, back = serialize.read_model(path)

    expected = []
    for original, stored, read in zip(tensors, raw, back):
        assert stored.values.shape == original.shape
        if original.size == 1:
            assert stored.scale is None and stored.values.dtype == np.float32
            assert bits_equal(stored.values, original)
            expected.append(original)
        else:
            # The stored integers follow the rule, written out here in full.
            scale = np.float32(np.abs(original).max()) / np.float32(127)
            q = np.clip(np.rint(original / scale), -127, 127).astype(np.int8)
            assert type(stored.scale) is np.float32 and stored.scale == scale
            assert stored.values.dtype == np.int8
            assert np.array_equal(stored.values, q)
            assert np.abs(q).max() == 127
            weights = q.astype(np.float32) * scale
            assert np.abs(weights - original).max() <= 0.5000001 * float(scale)
            expected.append(weights)
        assert bits_equal(stored.as_float32(), expected[-1])
        assert bits_equal(read, expected[-1])

    # Scores come from the file: a net with the reloaded weights reproduces,
    # bit for bit, the logits of the weights dequantised by hand, and reading
    # the file twice changes nothing.
    symbols = symbols_for(kind)
    by_hand = Net(cell, kind.n_symbols, embedding, hidden)
    by_hand.load_file_tensors(expected)
    reloaded = Net(cell, kind.n_symbols, embedding, hidden)
    reloaded.load_file_tensors(back)
    again = Net(cell, kind.n_symbols, embedding, hidden)
    again.load_file_tensors(serialize.read_model(path)[1])
    reference = logits(by_hand, symbols)
    assert bits_equal(logits(reloaded, symbols), reference)
    assert bits_equal(logits(again, symbols), reference)
    # And the quantised model is a different model from the float32 one.
    assert not bits_equal(reference, logits(net, symbols))


def test_reloaded_arrays_are_independent_and_writable(tmp_path):
    net = make_net("gru", 4, 4, encode.HOST)
    for precision in (serialize.PREC_FLOAT32, serialize.PREC_INT8):
        header = make_header("gru", 4, 4, encode.HOST, precision)
        path = tmp_path / "m.lbfm"
        serialize.write_model(path, header, net.file_tensors())
        first = serialize.read_model(path)[1]
        for tensor in first:
            assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
            tensor += 1.0   # must not raise, and must not reach the file
        second = serialize.read_model(path)[1]
        assert all(not np.array_equal(a, b) for a, b in zip(first, second))


# --------------------------------------------------------------------------
# Header and tensor order on disk
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_header_fields_and_tensor_order_on_disk(cell, tmp_path):
    kind, embedding, hidden, window = encode.URL, 6, 6, 128
    gates = 3 if cell == "gru" else 4
    net = make_net(cell, embedding, hidden, kind)
    tensors = net.file_tensors()
    shapes = [
        (kind.n_symbols, embedding), (gates * hidden, embedding), (gates * hidden, hidden),
        (gates * hidden,), (gates * hidden,), (1, hidden), (1,),
    ]
    assert [t.shape for t in tensors] == shapes

    # float32: header, then each tensor row-major as little-endian float32.
    path = tmp_path / "m.f32.lbfm"
    serialize.write_model(path, make_header(cell, embedding, hidden, kind, serialize.PREC_FLOAT32, window), tensors)
    data = path.read_bytes()
    assert data[:4] == b"LBFM"
    magic, = struct.unpack_from("<I", data, 0)
    version, model_type, precision, alphabet_id = struct.unpack_from("<BBBB", data, 4)
    emb, hid, win, reserved = struct.unpack_from("<HHHH", data, 8)
    assert magic == serialize.MODEL_MAGIC and version == 1
    assert model_type == (1 if cell == "gru" else 2)
    assert precision == 0 and alphabet_id == kind.alphabet_id == 2
    assert (emb, hid, win, reserved) == (embedding, hidden, window, 0)
    offset = 16
    for tensor in tensors:
        flat = np.frombuffer(data, dtype="<f4", count=tensor.size, offset=offset)
        assert flat.tobytes() == np.ascontiguousarray(tensor).astype("<f4").tobytes()
        assert flat[1 % tensor.size] == tensor.reshape(-1)[1 % tensor.size]   # row-major
        offset += 4 * tensor.size
    assert offset == len(data)

    # int8: per multi-element tensor a float32 scale, then the int8 values;
    # the single-element output bias as float32.
    path = tmp_path / "m.i8.lbfm"
    serialize.write_model(path, make_header(cell, embedding, hidden, kind, serialize.PREC_INT8, window), tensors)
    data = path.read_bytes()
    assert struct.unpack_from("<BBBB", data, 4) == (1, 1 if cell == "gru" else 2, 1, 2)
    assert struct.unpack_from("<HHHH", data, 8) == (embedding, hidden, window, 0)
    offset = 16
    for tensor in tensors[:-1]:
        scale, q = serialize.quantize(tensor)
        assert data[offset:offset + 4] == struct.pack("<f", float(scale))
        offset += 4
        assert data[offset:offset + tensor.size] == q.tobytes(order="C")
        offset += tensor.size
    assert data[offset:offset + 4] == struct.pack("<f", float(tensors[-1][0]))
    assert offset + 4 == len(data)


def test_non_contiguous_input_is_written_row_major(tmp_path):
    header = make_header("gru", 3, 2, encode.TIMESTAMP, serialize.PREC_FLOAT32)
    rng = np.random.Generator(np.random.PCG64(5))
    tensors = [rng.normal(size=shape).astype(np.float32) for _n, shape in serialize.tensor_layout(header)]
    fortran = [np.asfortranarray(t) for t in tensors]
    a, b = tmp_path / "a.lbfm", tmp_path / "b.lbfm"
    serialize.write_model(a, header, tensors)
    serialize.write_model(b, header, fortran)
    assert a.read_bytes() == b.read_bytes()
    assert serialize.file_sha256(a) == serialize.file_sha256(b) == hashlib.sha256(a.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Rejected files
# --------------------------------------------------------------------------

def _model_bytes(tmp_path, precision, cell="gru", embedding=4, hidden=3, kind=encode.HOST):
    net = make_net(cell, embedding, hidden, kind)
    path = tmp_path / "valid.lbfm"
    serialize.write_model(path, make_header(cell, embedding, hidden, kind, precision), net.file_tensors())
    return path.read_bytes()


def _rejected(tmp_path, blob):
    path = tmp_path / "bad.lbfm"
    path.write_bytes(blob)
    with pytest.raises(lbf.FormatError):
        serialize.read_model_raw(path)
    with pytest.raises(lbf.FormatError):
        serialize.read_model(path)


@pytest.mark.parametrize("precision", [serialize.PREC_FLOAT32, serialize.PREC_INT8])
def test_a_file_whose_length_disagrees_with_its_header_is_rejected(precision, tmp_path):
    data = _model_bytes(tmp_path, precision)
    serialize.read_model_raw(tmp_path / "valid.lbfm")   # the starting point is valid
    _rejected(tmp_path, data + b"\x00")
    _rejected(tmp_path, data[:-1])
    _rejected(tmp_path, data[:16])
    _rejected(tmp_path, data[:15])
    _rejected(tmp_path, b"")
    # Each size field changed alone, with the payload left as it is.
    for offset in (8, 10):
        value, = struct.unpack_from("<H", data, offset)
        for other in (value + 1, value - 1):
            _rejected(tmp_path, data[:offset] + struct.pack("<H", other) + data[offset + 2:])
    # Another model type, alphabet or precision implies another length.
    _rejected(tmp_path, data[:5] + bytes([serialize.TYPE_LSTM]) + data[6:])
    _rejected(tmp_path, data[:7] + bytes([encode.URL.alphabet_id]) + data[8:])
    _rejected(tmp_path, data[:6] + bytes([1 - precision]) + data[7:])


def test_malformed_headers_are_rejected(tmp_path):
    data = _model_bytes(tmp_path, serialize.PREC_FLOAT32)
    _rejected(tmp_path, b"LBFF" + data[4:])                      # magic of the other format
    _rejected(tmp_path, data[:4] + bytes([2]) + data[5:])        # version
    _rejected(tmp_path, data[:14] + struct.pack("<H", 1) + data[16:])   # reserved
    _rejected(tmp_path, data[:6] + bytes([2]) + data[7:])        # precision
    _rejected(tmp_path, data[:5] + bytes([0]) + data[6:])        # model type
    _rejected(tmp_path, data[:5] + bytes([99]) + data[6:])
    _rejected(tmp_path, data[:5] + bytes([200]) + data[6:])      # plug-in type nobody registered
    _rejected(tmp_path, data[:7] + bytes([0]) + data[8:])        # alphabet id
    _rejected(tmp_path, data[:7] + bytes([77]) + data[8:])
    _rejected(tmp_path, data[:12] + struct.pack("<H", 0) + data[14:])   # window
    with pytest.raises(FileNotFoundError):
        serialize.read_model_raw(tmp_path / "absent.lbfm")
    with pytest.raises(FileNotFoundError):
        serialize.model_bits(tmp_path / "absent.lbfm")


def test_files_the_writer_cannot_produce_are_rejected(tmp_path):
    f32 = _model_bytes(tmp_path, serialize.PREC_FLOAT32)
    _rejected(tmp_path, f32[:16] + struct.pack("<f", float("nan")) + f32[20:])
    _rejected(tmp_path, f32[:-4] + struct.pack("<f", float("inf")))

    i8 = _model_bytes(tmp_path, serialize.PREC_INT8)
    first_value = 16 + 4
    _rejected(tmp_path, i8[:first_value] + b"\x80" + i8[first_value + 1:])           # -128
    _rejected(tmp_path, i8[:16] + struct.pack("<f", -1.0) + i8[20:])                 # negative scale
    _rejected(tmp_path, i8[:16] + struct.pack("<f", float("nan")) + i8[20:])
    _rejected(tmp_path, i8[:16] + struct.pack("<f", float("inf")) + i8[20:])
    _rejected(tmp_path, i8[:16] + struct.pack("<f", 0.0) + i8[20:])                  # zero scale, non-zero values
    _rejected(tmp_path, i8[:-4] + struct.pack("<f", float("nan")))                   # the float32 bias
    # A finite scale whose dequantised weights would overflow float32.
    largest = float(np.finfo(np.float32).max)
    _rejected(tmp_path, i8[:16] + struct.pack("<f", 3.0e38) + i8[20:])
    _rejected(tmp_path, i8[:16] + struct.pack("<f", largest) + i8[20:])
    edge = np.float32(largest) / np.float32(127)          # rounds up: 127 x edge overflows
    with np.errstate(over="ignore"):
        assert not np.isfinite(np.float32(127) * edge)
    _rejected(tmp_path, i8[:16] + struct.pack("<f", float(edge)) + i8[20:])
    # The largest scale whose dequantised weights are finite is accepted, and
    # every weight read back is finite.
    below = np.nextafter(edge, np.float32(0), dtype=np.float32)
    assert np.isfinite(np.float32(127) * below)
    path = tmp_path / "edge.lbfm"
    path.write_bytes(i8[:16] + struct.pack("<f", float(below)) + i8[20:])
    _header, tensors = serialize.read_model(path)
    assert all(np.isfinite(t).all() for t in tensors)


def test_the_quantiser_never_writes_a_scale_the_reader_refuses():
    largest = np.finfo(np.float32).max
    # At the float32 maximum 127 x scale overflows: refused when writing.
    with pytest.raises(ValueError):
        serialize.quantize(np.array([largest, 0.0, -1.0], dtype=np.float32))
    # Just below, the tensor quantises and dequantises to finite values.
    w = np.array([np.float32(largest) / np.float32(2), 0.0, -1.0], dtype=np.float32)
    scale, q = serialize.quantize(w)
    assert np.isfinite(np.float32(127) * scale)
    assert np.isfinite(serialize.dequantize(scale, q)).all()
    # Scan the floats just below the maximum: quantize either raises or gives
    # a scale whose dequantised extreme is finite.
    x = np.float32(largest)
    raised = accepted = 0
    for _ in range(64):
        try:
            scale, q = serialize.quantize(np.array([x, -x], dtype=np.float32))
        except ValueError:
            raised += 1
        else:
            accepted += 1
            assert np.isfinite(serialize.dequantize(scale, q)).all()
        x = np.nextafter(x, np.float32(0), dtype=np.float32)
    assert raised >= 1 and accepted >= 1


def test_invalid_size_fields_give_no_layout():
    def header(model_type, embedding, hidden, alphabet_id=1, window=64):
        return serialize.ModelHeader(model_type, serialize.PREC_FLOAT32, alphabet_id, embedding, hidden, window)

    for bad in [
        header(serialize.TYPE_GRU, 8, 0),
        header(serialize.TYPE_GRU, 0, 8),
        header(serialize.TYPE_LSTM, 8, 0),
        header(serialize.TYPE_LSTM, 0, 8),
        header(serialize.TYPE_GRU, 8, 8, window=0),
        header(serialize.TYPE_GRU, 8, 8, alphabet_id=0),
        header(serialize.TYPE_GRU, 8, 8, alphabet_id=4),
        header(serialize.TYPE_NGRAM, 12, 3),
        header(serialize.TYPE_NGRAM, 65, 0),
        header(serialize.TYPE_CHARCOUNT, 1, 0),
        header(serialize.TYPE_CHARCOUNT, 0, 1),
        header(0, 8, 8),
        header(5, 8, 8),
        header(127, 8, 8),
        header(255, 8, 8),
    ]:
        with pytest.raises(lbf.FormatError):
            serialize.tensor_layout(bad)
        with pytest.raises(lbf.FormatError):
            serialize.expected_file_bytes(bad)
        with pytest.raises(lbf.FormatError):
            serialize.parameter_count(bad)
    unknown_precision = serialize.ModelHeader(serialize.TYPE_GRU, 2, 1, 8, 8, 64)
    with pytest.raises(lbf.FormatError):
        serialize.expected_file_bytes(unknown_precision)


# --------------------------------------------------------------------------
# write_model argument checks
# --------------------------------------------------------------------------

def test_write_model_rejects_wrong_tensors(tmp_path):
    header = make_header("gru", 4, 3, encode.HOST, serialize.PREC_FLOAT32)
    good = make_net("gru", 4, 3, encode.HOST).file_tensors()
    path = tmp_path / "m.lbfm"

    def fails(tensors, head=header):
        with pytest.raises(ValueError):
            serialize.write_model(path, head, tensors)
        assert not path.exists()
        assert list(tmp_path.iterdir()) == []

    fails(good[:-1])
    fails(good + [good[-1]])
    fails([])
    fails([good[0].astype(np.float64)] + good[1:])
    fails([good[0].tolist()] + good[1:])
    fails(good[:1] + [good[1].T.copy()] + good[2:])            # transposed matrix
    fails(good[:1] + [good[2], good[1]] + good[3:])            # weight_ih and weight_hh swapped
    fails(good[:-1] + [good[-1].reshape(())])                  # scalar instead of shape (1,)
    fails(good[:-1] + [np.zeros(2, dtype=np.float32)])
    for value in (np.nan, np.inf, -np.inf):
        poisoned = [t.copy() for t in good]
        poisoned[2][0, 0] = value
        fails(poisoned)
        fails(poisoned, make_header("gru", 4, 3, encode.HOST, serialize.PREC_INT8))
    # Header fields that do not fit their width, and an unknown precision.
    for field, value in [("embedding", 65_536), ("hidden", -1), ("window", 65_536),
                         ("alphabet_id", 256), ("model_type", 256), ("precision", 2)]:
        values = dict(model_type=serialize.TYPE_GRU, precision=0, alphabet_id=1, embedding=4, hidden=3, window=24)
        values[field] = value
        fails(good, serialize.ModelHeader(**values))

    serialize.write_model(path, header, good)                  # and the good one goes through
    assert [p.name for p in tmp_path.iterdir()] == ["m.lbfm"]


def test_write_model_replaces_an_existing_file(tmp_path):
    path = tmp_path / "m.lbfm"
    small = make_net("gru", 2, 2, encode.TIMESTAMP)
    large = make_net("lstm", 8, 8, encode.TIMESTAMP)
    serialize.write_model(path, make_header("gru", 2, 2, encode.TIMESTAMP, serialize.PREC_INT8), small.file_tensors())
    first = path.read_bytes()
    header = make_header("lstm", 8, 8, encode.TIMESTAMP, serialize.PREC_FLOAT32)
    serialize.write_model(path, header, large.file_tensors())
    assert path.read_bytes() != first
    assert serialize.read_model(path)[0] == header
    assert [p.name for p in tmp_path.iterdir()] == ["m.lbfm"]
    with pytest.raises(FileNotFoundError):
        serialize.write_model(tmp_path / "no-such-dir" / "m.lbfm", header, large.file_tensors())


def test_header_accepts_the_largest_values_of_each_width(tmp_path):
    header = serialize.ModelHeader(serialize.TYPE_CHARCOUNT, serialize.PREC_INT8, 3, 0, 0, 65_535)
    tensors = [np.linspace(-1, 1, 15, dtype=np.float32), np.array([2.0], dtype=np.float32)]
    path = tmp_path / "m.lbfm"
    serialize.write_model(path, header, tensors)
    assert serialize.read_model_raw(path)[0] == header
    assert struct.unpack_from("<H", path.read_bytes(), 12) == (65_535,)


# --------------------------------------------------------------------------
# Quantiser
# --------------------------------------------------------------------------

def test_quantiser_rounds_ties_to_even():
    # max|w| = 127 gives scale exactly 1, so w / scale is w and the halves are ties.
    w = np.array([127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 126.5, -126.5, 0.49999997, 0.50000006],
                 dtype=np.float32)
    scale, q = serialize.quantize(w)
    assert type(scale) is np.float32 and scale == np.float32(1.0)
    assert q.dtype == np.int8
    assert q.tolist() == [127, 0, 2, 2, 4, 0, -2, -2, -4, 126, -126, 0, 1]
    # The same ties at another power-of-two scale.
    scale, q = serialize.quantize(w * np.float32(0.25))
    assert scale == np.float32(0.25)
    assert q.tolist() == [127, 0, 2, 2, 4, 0, -2, -2, -4, 126, -126, 0, 1]


def test_quantiser_is_the_stated_rule_on_random_tensors():
    rng = np.random.Generator(np.random.PCG64(11))
    for trial in range(200):
        shape = tuple(int(s) for s in rng.integers(1, 9, size=int(rng.integers(1, 4))))
        magnitude = np.float32(10.0 ** rng.uniform(-30, 30))
        w = (rng.standard_normal(size=shape) * magnitude).astype(np.float32)
        if w.size < 2:
            continue
        scale, q = serialize.quantize(w)
        expect_scale = np.float32(np.abs(w).max()) / np.float32(127)
        assert expect_scale.dtype == np.float32
        assert scale == expect_scale and type(scale) is np.float32
        ratio = w / expect_scale
        assert ratio.dtype == np.float32
        expect = np.clip(np.rint(ratio), -127, 127)
        assert q.dtype == np.int8 and q.shape == w.shape
        assert np.array_equal(q, expect)
        assert q.min() >= -127 and np.abs(q).max() == 127
        # Symmetric: negating the tensor negates the integers.
        scale_neg, q_neg = serialize.quantize(-w)
        assert scale_neg == scale and np.array_equal(q_neg, -q)
        # The largest weight sits at +-127 and the error is at most half a step.
        assert abs(int(q.reshape(-1)[np.abs(w).argmax()])) == 127
        back = serialize.dequantize(scale, q)
        assert back.dtype == np.float32 and back.shape == w.shape
        assert bits_equal(back, q.astype(np.float32) * scale)
        assert np.abs(back.astype(np.float64) - w.astype(np.float64)).max() <= 0.5000001 * float(scale)


def test_quantiser_clips_to_the_symmetric_range():
    # Whatever the rounding of the scale does, -128 never appears.
    rng = np.random.Generator(np.random.PCG64(12))
    for _ in range(2_000):
        a = np.float32(rng.uniform(0.001, 1_000.0))
        w = np.array([-a, a, np.nextafter(a, np.float32(0)), -np.nextafter(a, np.float32(0))], dtype=np.float32)
        _scale, q = serialize.quantize(w)
        assert q.tolist()[:2] == [-127, 127]
        assert q.min() == -127 and q.max() == 127
    # The clip itself acts only where the scale is a subnormal number: with
    # max|w| = 190 units of the smallest float32, the scale rounds to one unit
    # and w / scale is 190.
    unit = np.float32(1e-45)
    assert unit > 0 and unit / np.float32(2) == 0
    w = np.array([-190, 190, 64, -128, -127.6], dtype=np.float32) * unit
    scale, q = serialize.quantize(w)
    assert scale == unit
    assert q.tolist() == [-127, 127, 64, -127, -127]


def test_all_zero_tensor_has_scale_zero_and_reloads_as_zeros(tmp_path):
    for zero in (np.zeros((3, 4), dtype=np.float32), -np.zeros(5, dtype=np.float32)):
        scale, q = serialize.quantize(zero)
        assert type(scale) is np.float32 and scale == 0 and not np.signbit(scale)
        assert q.dtype == np.int8 and q.shape == zero.shape and not q.any()
        back = serialize.dequantize(scale, q)
        assert back.dtype == np.float32 and not back.any()

    header = make_header("gru", 4, 3, encode.HOST, serialize.PREC_INT8)
    tensors = make_net("gru", 4, 3, encode.HOST).file_tensors()
    tensors[2] = np.zeros_like(tensors[2])      # weight_hh
    tensors[3] = np.zeros_like(tensors[3])      # bias_ih
    path = tmp_path / "zeros.lbfm"
    assert serialize.write_model(path, header, tensors) == serialize.expected_file_bytes(header)
    raw = serialize.read_model_raw(path)[1]
    for index in (2, 3):
        assert raw[index].scale == 0 and type(raw[index].scale) is np.float32
        assert raw[index].values.dtype == np.int8 and not raw[index].values.any()
    back = serialize.read_model(path)[1]
    for index in (2, 3):
        assert back[index].dtype == np.float32 and back[index].shape == tensors[index].shape
        assert bits_equal(back[index], np.zeros_like(tensors[index]))
    assert back[1].any() and back[4].any()
    # On disk: a zero scale followed by zero bytes.
    data = path.read_bytes()
    offset = 16 + (4 + tensors[0].size) + (4 + tensors[1].size)
    assert data[offset:offset + 4 + tensors[2].size] == bytes(4 + tensors[2].size)


def test_a_tensor_too_small_for_a_float32_scale_is_stored_as_zero():
    tiny = np.array([1e-45, -1e-45, 0.0], dtype=np.float32)
    assert tiny[0] > 0
    scale, q = serialize.quantize(tiny)
    assert scale == 0 and not q.any()
    # Just above the underflow the ordinary rule applies.
    small = np.array([1e-40, -5e-41, 0.0], dtype=np.float32)
    scale, q = serialize.quantize(small)
    assert scale > 0
    assert np.array_equal(q, np.clip(np.rint(small / scale), -127, 127))


def test_quantiser_rejects_bad_input():
    with pytest.raises(ValueError):
        serialize.quantize(np.ones(4, dtype=np.float64))
    with pytest.raises(ValueError):
        serialize.quantize(np.ones(4, dtype=np.int8))
    with pytest.raises(ValueError):
        serialize.quantize([1.0, 2.0])
    with pytest.raises(ValueError):
        serialize.quantize(np.zeros(0, dtype=np.float32))
    for value in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            serialize.quantize(np.array([1.0, value], dtype=np.float32))


# --------------------------------------------------------------------------
# Plug-in layouts
# --------------------------------------------------------------------------

def _plugin_layout(header):
    return [("table", (header.embedding, 3)), ("gain", ()), ("bias", (1,))]


def _other_layout(header):
    return [("weight", (4,))]


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(serialize, "_PLUGIN_LAYOUTS", {})


def test_plugin_layouts_are_registered_and_used(clean_registry, tmp_path):
    header = serialize.ModelHeader(200, serialize.PREC_INT8, 150, 5, 0, 10)
    with pytest.raises(lbf.FormatError):
        serialize.tensor_layout(header)

    serialize.register_layout(200, _plugin_layout)
    serialize.register_layout(200, _plugin_layout)             # the same function again is fine
    with pytest.raises(ValueError):
        serialize.register_layout(200, _other_layout)
    for bad_type in (0, 1, 4, 127, 256, -1):
        with pytest.raises(ValueError):
            serialize.register_layout(bad_type, _other_layout)
    serialize.register_layout(128, _other_layout)
    serialize.register_layout(255, _other_layout)

    assert serialize.tensor_layout(header) == [("table", (5, 3)), ("gain", ()), ("bias", (1,))]
    assert serialize.parameter_count(header) == 17
    assert serialize.expected_file_bytes(header) == 16 + (4 + 15) + 4 + 4
    rng = np.random.Generator(np.random.PCG64(2))
    tensors = [rng.normal(size=(5, 3)).astype(np.float32), np.array(1.5, dtype=np.float32),
               np.array([-2.0], dtype=np.float32)]
    path = tmp_path / "plugin.lbfm"
    assert serialize.write_model(path, header, tensors) == 43
    back_header, back = serialize.read_model(path)
    assert back_header == header
    assert bits_equal(back[1], tensors[1]) and bits_equal(back[2], tensors[2])
    scale, q = serialize.quantize(tensors[0])
    assert bits_equal(back[0], serialize.dequantize(scale, q))


def test_a_plugin_layout_with_an_empty_tensor_is_refused(clean_registry):
    serialize.register_layout(201, lambda header: [("table", (header.embedding, 3))])
    with pytest.raises(lbf.FormatError):
        serialize.tensor_layout(serialize.ModelHeader(201, 0, 150, 0, 0, 10))
    serialize.register_layout(202, lambda header: [])
    with pytest.raises(lbf.FormatError):
        serialize.tensor_layout(serialize.ModelHeader(202, 0, 150, 0, 0, 10))


# --------------------------------------------------------------------------
# Digests
# --------------------------------------------------------------------------

def test_file_sha256(tmp_path):
    path = tmp_path / "blob"
    rng = np.random.Generator(np.random.PCG64(4))
    for size in (0, 1, 1 << 20, (1 << 21) + 17):
        blob = rng.bytes(size)
        path.write_bytes(blob)
        digest = serialize.file_sha256(path)
        assert digest == hashlib.sha256(blob).hexdigest()
        assert len(digest) == 64 and digest == digest.lower()
        assert serialize.model_bits(path) == 8 * size
