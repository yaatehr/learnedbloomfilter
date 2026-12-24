"""Flat model file format, int8 weight quantisation and model bits.

Model bits M are 8 x the bytes of the model file the
scores were computed from, so every scorer is built from a file read back with
:func:`read_model`, never from in-memory training weights.

File format (little-endian)::

    offset  size  field
    0       4     magic          u32 = MODEL_MAGIC (the bytes b"LBFM")
    4       1     version        u8  = MODEL_VERSION
    5       1     model type     u8  TYPE_* (128-255: plug-in models)
    6       1     precision      u8  PREC_FLOAT32 or PREC_INT8
    7       1     alphabet id    u8  lbf.encode.StringKind.alphabet_id
    8       2     embedding      u16 embedding size E; log2 D for the n-gram
                                     model; 0 for the character-count model
    10      2     hidden         u16 hidden size H; 0 for the linear models
    12      2     window         u16 window length L in bytes
    14      2     reserved       u16 = 0
    16      ...   tensors, in the order of tensor_layout(header)

Each tensor is stored row-major (C order):

* precision float32: its values as float32 (32 bits per parameter);
* precision int8, tensor with more than one element: one float32 scale, then
  its values as int8 (8 bits per parameter plus 32 per tensor);
* precision int8, tensor with exactly one element: the value as float32
  (32 bits), exactly as in a float32 file.

Tensor order and shapes (A = number of symbol ids of the alphabet, g = 3 gates
for a GRU and 4 for an LSTM, PyTorch's gate order inside a tensor):

* recurrent models: ``embedding (A, E)``, ``weight_ih (g*H, E)``,
  ``weight_hh (g*H, H)``, ``bias_ih (g*H,)``, ``bias_hh (g*H,)``,
  ``out_weight (1, H)``, ``out_bias (1,)``;
* n-gram model: ``weight (2**log2D,)``, ``bias (1,)``;
* character-count model: ``weight (A,)``, ``bias (1,)``; ``weight[0]`` is the
  coefficient of the window length in bytes and ``weight[s]`` (s = 1..A-1) the
  coefficient of the count of symbol id ``s`` in the window.

Code, alphabet constants and hash functions are not part of the file and are
not counted.
"""

from __future__ import annotations

import hashlib
import operator
import os
import secrets
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from lbf import FormatError, encode

MODEL_MAGIC = int.from_bytes(b"LBFM", "little")
MODEL_VERSION = 1
MODEL_HEADER = struct.Struct("<IBBBBHHHH")   # 16 bytes
MODEL_HEADER_BYTES = 16
MODEL_HEADER_BITS = 128

TYPE_GRU = 1
TYPE_LSTM = 2
TYPE_NGRAM = 3
TYPE_CHARCOUNT = 4
#: Model types from this value up are plug-in models registered with
#: :func:`register_layout`.
TYPE_PLUGIN_MIN = 128

PREC_FLOAT32 = 0
PREC_INT8 = 1

#: Precision code of each precision name (``lbf.PRECISIONS``).
PRECISION_CODES: dict[str, int] = {"float32": PREC_FLOAT32, "int8": PREC_INT8}
#: Precision name of each code.
PRECISION_NAMES: dict[int, str] = {PREC_FLOAT32: "float32", PREC_INT8: "int8"}

#: Largest magnitude of a quantised weight (symmetric range -127..127).
Q_MAX = 127

#: Largest log2 D of an n-gram model: the feature index is the top log2 D bits
#: of a 64-bit hash.
_LOG2_D_MAX = 64

#: Number of gates of each recurrent model type.
_GATES = {TYPE_GRU: 3, TYPE_LSTM: 4}

_F32 = np.dtype("<f4")


@dataclass(frozen=True)
class ModelHeader:
    """The header fields of a model file (magic, version and reserved are
    implied).

    Attributes:
        model_type: ``TYPE_*``.
        precision: ``PREC_FLOAT32`` or ``PREC_INT8``.
        alphabet_id: alphabet id (``lbf.encode.BY_ALPHABET_ID``).
        embedding: embedding size; log2 D for the n-gram model; 0 for the
            character-count model.
        hidden: hidden size; 0 for the linear models.
        window: window length in bytes.

    Every field must fit its on-disk width (u8 or u16).
    """

    model_type: int
    precision: int
    alphabet_id: int
    embedding: int
    hidden: int
    window: int


#: A layout function returns the tensors of a model file in file order as
#: ``(name, shape)`` pairs.
LayoutFn = Callable[[ModelHeader], "list[tuple[str, tuple[int, ...]]]"]

#: Layout functions of the registered plug-in model types.
_PLUGIN_LAYOUTS: dict[int, LayoutFn] = {}

# Header fields with their on-disk widths in bits.
_FIELD_BITS = (
    ("model_type", 8),
    ("precision", 8),
    ("alphabet_id", 8),
    ("embedding", 16),
    ("hidden", 16),
    ("window", 16),
)


def _header_fields(header: ModelHeader) -> tuple[int, ...]:
    """The header fields as Python ints, each checked against its width.

    Raises:
        ValueError: a field is not an integer or does not fit its width.
    """
    if not isinstance(header, ModelHeader):
        raise TypeError(f"header must be a ModelHeader, got {type(header).__name__}")
    out = []
    for name, bits in _FIELD_BITS:
        value = getattr(header, name)
        if isinstance(value, bool):
            raise ValueError(f"header field {name} must be an integer, not bool")
        try:
            value = operator.index(value)
        except TypeError:
            raise ValueError(
                f"header field {name} must be an integer, got {type(value).__name__}"
            ) from None
        if not 0 <= value < (1 << bits):
            raise ValueError(f"header field {name}={value} does not fit {bits} bits")
        out.append(value)
    return tuple(out)


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def _stored_bytes(count: int, precision: int) -> int:
    """Bytes one tensor of ``count`` elements occupies in a file."""
    if precision == PREC_FLOAT32 or count == 1:
        return 4 * count
    return 4 + count


def _write_atomic(path: Path, data: bytes) -> int:
    """Write ``data`` under a temporary name in the destination directory,
    then rename it over ``path``."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        with open(tmp, "xb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return len(data)


def register_layout(model_type: int, layout: LayoutFn) -> None:
    """Register the tensor layout of a plug-in model type.

    Raises:
        ValueError: ``model_type`` is below :data:`TYPE_PLUGIN_MIN`, above 255,
            or already registered with a different function.
    """
    if isinstance(model_type, bool) or not isinstance(model_type, int):
        raise ValueError(f"model_type must be an int, got {type(model_type).__name__}")
    if not TYPE_PLUGIN_MIN <= model_type <= 255:
        raise ValueError(
            f"plug-in model types are {TYPE_PLUGIN_MIN}..255, got {model_type}"
        )
    if not callable(layout):
        raise TypeError("layout must be callable")
    current = _PLUGIN_LAYOUTS.get(model_type)
    if current is not None and current is not layout:
        raise ValueError(f"model type {model_type} is already registered with another layout")
    _PLUGIN_LAYOUTS[model_type] = layout


def tensor_layout(header: ModelHeader) -> list[tuple[str, tuple[int, ...]]]:
    """Names and shapes of the tensors of a model file, in file order (see the
    module docstring; plug-in types use their registered function).

    Raises:
        lbf.FormatError: unknown model type or alphabet id, or a field that
            makes a shape invalid (for example ``hidden == 0`` for a GRU). For
            the built-in types this includes a zero window, a non-zero hidden
            size in a linear model, a non-zero embedding field in the
            character-count model and ``log2 D > 64``.
        ValueError: a header field does not fit its on-disk width.
    """
    model_type, _precision, alphabet_id, embedding, hidden, window = _header_fields(header)

    if model_type >= TYPE_PLUGIN_MIN:
        layout_fn = _PLUGIN_LAYOUTS.get(model_type)
        if layout_fn is None:
            raise FormatError(f"model type {model_type} is not a registered plug-in type")
        layout = []
        for entry in layout_fn(header):
            try:
                name, shape = entry
                shape = tuple(operator.index(dim) for dim in shape)
            except (TypeError, ValueError):
                raise FormatError(
                    f"layout of plug-in model type {model_type} has a malformed entry {entry!r}"
                ) from None
            if not isinstance(name, str) or any(dim < 1 for dim in shape):
                raise FormatError(
                    f"layout of plug-in model type {model_type} has an invalid entry {entry!r}"
                )
            layout.append((name, shape))
        if not layout:
            raise FormatError(f"layout of plug-in model type {model_type} is empty")
        return layout

    if model_type not in (TYPE_GRU, TYPE_LSTM, TYPE_NGRAM, TYPE_CHARCOUNT):
        raise FormatError(f"unknown model type {model_type}")
    kind = encode.BY_ALPHABET_ID.get(alphabet_id)
    if kind is None:
        raise FormatError(f"unknown alphabet id {alphabet_id}")
    if window < 1:
        raise FormatError("window length must be at least 1")
    n_symbols = kind.n_symbols

    if model_type in _GATES:
        if embedding < 1 or hidden < 1:
            raise FormatError(
                f"a recurrent model needs embedding >= 1 and hidden >= 1, "
                f"got {embedding} and {hidden}"
            )
        rows = _GATES[model_type] * hidden
        return [
            ("embedding", (n_symbols, embedding)),
            ("weight_ih", (rows, embedding)),
            ("weight_hh", (rows, hidden)),
            ("bias_ih", (rows,)),
            ("bias_hh", (rows,)),
            ("out_weight", (1, hidden)),
            ("out_bias", (1,)),
        ]

    if hidden != 0:
        raise FormatError(f"a linear model has hidden size 0, got {hidden}")
    if model_type == TYPE_NGRAM:
        if embedding > _LOG2_D_MAX:
            raise FormatError(f"log2 D must be at most {_LOG2_D_MAX}, got {embedding}")
        return [("weight", (1 << embedding,)), ("bias", (1,))]
    if embedding != 0:
        raise FormatError(
            f"the character-count model has embedding field 0, got {embedding}"
        )
    return [("weight", (n_symbols,)), ("bias", (1,))]


def parameter_count(header: ModelHeader) -> int:
    """Total number of parameters: the sum of the element counts of
    :func:`tensor_layout`."""
    return sum(_element_count(shape) for _name, shape in tensor_layout(header))


def expected_file_bytes(header: ModelHeader) -> int:
    """File size implied by a header.

    ``16`` plus, per tensor with N elements: ``4 * N`` in float32; in int8
    ``4 + N`` if ``N > 1`` and ``4`` if ``N == 1``.

    Raises:
        lbf.FormatError: as :func:`tensor_layout`, or an unknown precision.
        ValueError: a header field does not fit its on-disk width.
    """
    layout = tensor_layout(header)
    precision = operator.index(header.precision)
    if precision not in PRECISION_NAMES:
        raise FormatError(f"unknown precision {precision}")
    return MODEL_HEADER_BYTES + sum(
        _stored_bytes(_element_count(shape), precision) for _name, shape in layout
    )


def quantize(w: np.ndarray) -> tuple[np.float32, np.ndarray]:
    """Per-tensor symmetric int8 quantisation.

    ``scale = float32(max|w|) / float32(127)`` (float32 division) and
    ``q = clip(rint(w / scale), -127, 127)`` with the division in float32 and
    ``numpy.rint`` (ties to even). An all-zero tensor gives scale 0 and zeros.

    Args:
        w: float32 array of any shape with more than one element.

    Returns:
        ``(scale, q)``: a ``numpy.float32`` and an ``int8`` array of ``w``'s
        shape.

    Raises:
        ValueError: ``w`` is not float32, is empty or contains a non-finite
            value, or its largest magnitude is so close to the float32
            maximum that ``float32(127) * scale`` is not finite (the
            dequantised tensor would not be).

    A tensor whose scale underflows to zero in float32 (``max|w|`` below
    about 9e-44) is treated as all-zero: scale 0 and zeros. So a zero scale
    always comes with zero values.
    """
    if not isinstance(w, np.ndarray) or w.dtype != np.float32:
        raise ValueError(
            f"w must be a float32 array, got {getattr(w, 'dtype', type(w).__name__)}"
        )
    if w.size == 0:
        raise ValueError("w must not be empty")
    if not np.isfinite(w).all():
        raise ValueError("w contains a non-finite value")
    largest = np.float32(np.max(np.abs(w)))
    scale = np.float32(largest / np.float32(Q_MAX))
    if scale == 0:
        return np.float32(0.0), np.zeros(w.shape, dtype=np.int8)
    if not _scale_in_range(scale):
        raise ValueError(
            f"max|w| = {largest!r} is too large to quantise: 127 x scale overflows float32"
        )
    ratio = w / scale
    if ratio.dtype != np.float32:   # the division is specified in float32
        raise AssertionError(f"quantiser division ran in {ratio.dtype}")
    q = np.clip(np.rint(ratio), -Q_MAX, Q_MAX).astype(np.int8)
    return scale, q


def _scale_in_range(scale: np.float32) -> bool:
    """True iff ``float32(127) * scale`` is finite, i.e. every dequantised
    value of a tensor with this scale is a finite float32."""
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.isfinite(np.float32(Q_MAX) * np.float32(scale)))


def dequantize(scale: np.float32, q: np.ndarray) -> np.ndarray:
    """Float32 weights of a quantised tensor: ``q.astype(float32) * scale``
    (one float32 multiplication per element)."""
    return np.asarray(q).astype(np.float32) * np.float32(scale)


def write_model(path: Path, header: ModelHeader, tensors: Sequence[np.ndarray]) -> int:
    """Write a model file (temporary name, then rename).

    Args:
        path: destination.
        header: header fields; ``header.precision`` selects the encoding.
        tensors: float32 arrays in the order and shapes of
            ``tensor_layout(header)``. With ``PREC_INT8`` each multi-element
            tensor is quantised with :func:`quantize`.

    Returns:
        The number of bytes written (equals ``expected_file_bytes(header)``).

    Raises:
        ValueError: wrong number of tensors, a wrong shape or dtype, a
            non-finite value, a header field that does not fit its width, or
            an unknown precision.
        lbf.FormatError: as :func:`tensor_layout` (unknown model type or
            alphabet id, or sizes that give no valid layout).
    """
    fields = _header_fields(header)
    precision = fields[1]
    if precision not in PRECISION_NAMES:
        raise ValueError(f"unknown precision {precision}")
    layout = tensor_layout(header)
    tensors = list(tensors)
    if len(tensors) != len(layout):
        raise ValueError(f"expected {len(layout)} tensors, got {len(tensors)}")
    parts = [MODEL_HEADER.pack(MODEL_MAGIC, MODEL_VERSION, *fields, 0)]
    for (name, shape), tensor in zip(layout, tensors):
        if not isinstance(tensor, np.ndarray):
            raise ValueError(f"tensor {name} must be a numpy array, got {type(tensor).__name__}")
        if tensor.dtype != np.float32:
            raise ValueError(f"tensor {name} must be float32, got {tensor.dtype}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"tensor {name} must have shape {shape}, got {tuple(tensor.shape)}")
        if not np.isfinite(tensor).all():
            raise ValueError(f"tensor {name} contains a non-finite value")
        if precision == PREC_FLOAT32 or tensor.size == 1:
            parts.append(tensor.astype(_F32).tobytes(order="C"))
        else:
            scale, q = quantize(tensor)
            parts.append(np.asarray(scale, dtype=_F32).tobytes())
            parts.append(q.tobytes(order="C"))
    data = b"".join(parts)
    expected = expected_file_bytes(header)
    if len(data) != expected:
        raise AssertionError(f"model file has {len(data)} bytes, layout implies {expected}")
    return _write_atomic(Path(path), data)


@dataclass(frozen=True)
class StoredTensor:
    """One tensor as stored in a file.

    Attributes:
        name: name from the layout.
        scale: ``numpy.float32`` scale of an int8 tensor; ``None`` for a
            tensor stored as float32.
        values: the stored values in the layout's shape: ``int8`` when
            ``scale`` is not ``None``, else ``float32``.
    """

    name: str
    scale: np.float32 | None
    values: np.ndarray

    def as_float32(self) -> np.ndarray:
        """The weights to compute with: ``values`` if stored as float32, else
        ``dequantize(scale, values)``."""
        if self.scale is None:
            return self.values
        return dequantize(self.scale, self.values)


def _parse_model(data: bytes) -> tuple[ModelHeader, list[StoredTensor]]:
    """Parse the content of a model file (see :func:`read_model_raw`)."""
    if len(data) < MODEL_HEADER_BYTES:
        raise FormatError(f"model file has {len(data)} bytes, shorter than its header")
    (magic, version, model_type, precision, alphabet_id,
     embedding, hidden, window, reserved) = MODEL_HEADER.unpack_from(data, 0)
    if magic != MODEL_MAGIC:
        raise FormatError(f"wrong model magic 0x{magic:08x}")
    if version != MODEL_VERSION:
        raise FormatError(f"unsupported model version {version}")
    if reserved != 0:
        raise FormatError(f"reserved header field is {reserved}, not 0")
    if precision not in PRECISION_NAMES:
        raise FormatError(f"unknown precision {precision}")
    header = ModelHeader(
        model_type=model_type,
        precision=precision,
        alphabet_id=alphabet_id,
        embedding=embedding,
        hidden=hidden,
        window=window,
    )
    layout = tensor_layout(header)
    # Sizes are compared as Python ints before anything is allocated.
    expected = MODEL_HEADER_BYTES + sum(
        _stored_bytes(_element_count(shape), precision) for _name, shape in layout
    )
    if len(data) != expected:
        raise FormatError(
            f"model file has {len(data)} bytes but its header implies {expected}"
        )
    tensors = []
    offset = MODEL_HEADER_BYTES
    for name, shape in layout:
        count = _element_count(shape)
        if precision == PREC_FLOAT32 or count == 1:
            values = np.frombuffer(data, dtype=_F32, count=count, offset=offset)
            values = values.astype(np.float32).reshape(shape)
            offset += 4 * count
            if not np.isfinite(values).all():
                raise FormatError(f"tensor {name} contains a non-finite value")
            tensors.append(StoredTensor(name=name, scale=None, values=values))
            continue
        scale = np.float32(np.frombuffer(data, dtype=_F32, count=1, offset=offset)[0])
        offset += 4
        values = np.frombuffer(data, dtype=np.int8, count=count, offset=offset)
        values = values.copy().reshape(shape)
        offset += count
        if not (np.isfinite(scale) and scale >= 0):
            raise FormatError(f"tensor {name} has an invalid scale {scale!r}")
        if not _scale_in_range(scale):
            raise FormatError(
                f"tensor {name} has scale {scale!r}: 127 x scale is not a finite float32"
            )
        if (values == -128).any():
            raise FormatError(f"tensor {name} holds -128, outside the range of the quantiser")
        if scale == 0 and values.any():
            raise FormatError(f"tensor {name} has scale 0 but non-zero values")
        tensors.append(StoredTensor(name=name, scale=scale, values=values))
    if offset != len(data):
        raise AssertionError("model file was not consumed exactly")
    return header, tensors


def read_model_raw(path: Path) -> tuple[ModelHeader, list[StoredTensor]]:
    """Read a model file as stored (int8 tensors stay int8).

    Raises:
        FileNotFoundError.
        lbf.FormatError: wrong magic or version, non-zero reserved field,
            unknown precision, model type or alphabet id, or a file length
            different from ``expected_file_bytes(header)`` (a file whose length
            disagrees with its header is rejected). Also a file that
            :func:`write_model` cannot have produced: a non-finite value or
            scale, a negative scale, a scale so large that ``127 x scale``
            overflows float32 (the dequantised weights would not be finite),
            the int8 value -128, or a zero scale with a non-zero value.
    """
    return _parse_model(Path(path).read_bytes())


def read_model(path: Path) -> tuple[ModelHeader, list[np.ndarray]]:
    """Read a model file as float32 tensors in layout order
    (``StoredTensor.as_float32`` of each tensor of :func:`read_model_raw`).

    For a float32 file the arrays equal the written ones bit for bit.
    """
    header, stored = read_model_raw(path)
    return header, [tensor.as_float32() for tensor in stored]


def model_bits(path: Path) -> int:
    """Model bits M: 8 x the size of the file in bytes."""
    return 8 * os.stat(path).st_size


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, 64 lower-case hex digits."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
