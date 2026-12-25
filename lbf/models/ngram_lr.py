"""Linear models: hashed character n-gram logistic regression and the
character-count control.

N-gram features: every contiguous 1-, 2- and 3-byte substring of the raw bytes
inside the window (the same window as the recurrent models, ``lbf.encode``);
n-grams touching padding are not counted. The feature index of an n-gram is::

    (fnv1a64(ngram_bytes) * MIX mod 2**64) >> (64 - log2_d)

and the score is the bias plus the sum, over n-gram occurrences, of the weight
at the occurrence's index.

Character-count features: the window length in bytes and the count of each
non-padding symbol id in the window (raw counts and raw length, no scaling).

Exactness of scores from a file:

* int8 file: the int8 weights are accumulated exactly in int32, and
  ``score = float32(bias) + float32(scale) * float32(sum)`` (one float32
  multiplication, then one float32 addition, never fused), so the score does
  not depend on summation order;
* float32 file: the float32 weights are accumulated in float64, the bias is
  added in float64 and the result is rounded to float32 once.

Both models start from zero weights and zero bias.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

import lbf
from lbf import encode, serialize
from lbf.encode import StringKind
from lbf.models import window_feature_id
from lbf.serialize import ModelHeader

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
#: Multiplier applied to the FNV hash before taking the top bits.
MIX = 0x9E3779B97F4A7C15

#: Allowed range of log2 D.
LOG2_D_MIN = 1
LOG2_D_MAX = 30

NGRAM_ORDERS = (1, 2, 3)

_MASK64 = (1 << 64) - 1
#: Largest integer sum whose conversion to float32 is exact.
_EXACT_FLOAT32 = 1 << 24
#: Rows handled per block by the scorer and the feature functions (bounds the
#: size of the temporary index arrays; no result depends on it).
_ROW_BLOCK = 4096


def _check_log2_d(log2_d: int) -> int:
    """Return ``log2_d`` as an int after the range check (``ValueError``)."""
    if isinstance(log2_d, bool) or not isinstance(log2_d, (int, np.integer)):
        raise ValueError(f"log2_d must be an integer, got {log2_d!r}")
    if not LOG2_D_MIN <= int(log2_d) <= LOG2_D_MAX:
        raise ValueError(f"log2_d must be in {LOG2_D_MIN}..{LOG2_D_MAX}, got {log2_d}")
    return int(log2_d)


def _precision_code(precision: str) -> int:
    """Header code of a precision name (``ValueError`` if unknown)."""
    if not isinstance(precision, str) or precision not in serialize.PRECISION_CODES:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {list(lbf.PRECISIONS)}"
        )
    return serialize.PRECISION_CODES[precision]


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64-bit hash, pure Python (reference implementation):
    ``h = FNV_OFFSET``; for each byte ``h = ((h ^ byte) * FNV_PRIME) mod 2**64``.
    """
    h = FNV_OFFSET
    for byte in bytes(data):
        h = ((h ^ byte) * FNV_PRIME) & _MASK64
    return h


def feature_index(ngram: bytes, log2_d: int) -> int:
    """Feature index of one n-gram, pure Python (reference implementation):
    ``((fnv1a64(ngram) * MIX) mod 2**64) >> (64 - log2_d)``.

    Raises:
        ValueError: ``log2_d`` outside ``[LOG2_D_MIN, LOG2_D_MAX]`` or an empty
            n-gram.
    """
    log2_d = _check_log2_d(log2_d)
    if len(ngram) == 0:
        raise ValueError("an n-gram has at least one byte")
    return ((fnv1a64(ngram) * MIX) & _MASK64) >> (64 - log2_d)


def reference_indices(window_bytes: bytes, log2_d: int) -> list[int]:
    """Feature indices of all n-gram occurrences of one window, pure Python
    (reference implementation): all 1-grams by start position, then all
    2-grams, then all 3-grams. ``window_bytes`` is the real part of the window
    (no padding)."""
    log2_d = _check_log2_d(log2_d)
    window_bytes = bytes(window_bytes)
    return [
        feature_index(window_bytes[start:start + order], log2_d)
        for order in NGRAM_ORDERS
        for start in range(len(window_bytes) - order + 1)
    ]


def n_columns(window: int) -> int:
    """Number of n-gram slots of a window of length L:
    ``L + max(L - 1, 0) + max(L - 2, 0)``."""
    window = int(window)
    if window < 0:
        raise ValueError(f"window must not be negative, got {window}")
    return sum(max(window - order + 1, 0) for order in NGRAM_ORDERS)


def ngram_indices(raw: np.ndarray, length: np.ndarray, log2_d: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised feature indices of a window table.

    Column layout for window length L: columns ``0..L-1`` are the 1-grams
    starting at positions ``0..L-1``; the next ``L-1`` columns the 2-grams
    starting at positions ``0..L-2``; the next ``L-2`` columns the 3-grams
    starting at positions ``0..L-3``. A slot is valid iff its start position is
    at least ``L - length[i]`` (the n-gram touches no padding).

    Args:
        raw: ``uint8[N, L]`` window bytes (``lbf.encode.windows``).
        length: ``int32[N]`` real lengths.
        log2_d: log2 of the number of weights.

    Returns:
        ``(index, valid)``: ``int64[N, n_columns(L)]`` and
        ``bool[N, n_columns(L)]``. ``index`` is 0 where ``valid`` is False. For
        every row the multiset of valid indices equals
        ``reference_indices(real bytes of the row, log2_d)``.

    Raises:
        ValueError: wrong shape or dtype, or ``log2_d`` out of range.
    """
    log2_d = _check_log2_d(log2_d)
    encode.check_window_table(raw, length)
    n, L = raw.shape
    columns = n_columns(L)
    index = np.zeros((n, columns), dtype=np.int64)
    valid = np.zeros((n, columns), dtype=bool)
    first_real = (L - length.astype(np.int64))[:, None]           # (N, 1)
    prime = np.uint64(FNV_PRIME)
    mix = np.uint64(MIX)
    shift = np.uint64(64 - log2_d)
    wide = raw.astype(np.uint64)
    column = 0
    for order in NGRAM_ORDERS:
        slots = L - order + 1
        if slots <= 0:
            continue
        # FNV-1a over the bytes of every n-gram of this order at once. uint64
        # array arithmetic wraps modulo 2**64, which is the hash's own rule.
        h = np.full((n, slots), FNV_OFFSET, dtype=np.uint64)
        for j in range(order):
            h ^= wide[:, j:j + slots]
            h *= prime
        h *= mix
        h >>= shift
        ok = np.arange(slots, dtype=np.int64)[None, :] >= first_real
        block = h.astype(np.int64)
        block[~ok] = 0
        index[:, column:column + slots] = block
        valid[:, column:column + slots] = ok
        column += slots
    return index, valid


def symbol_counts(raw: np.ndarray, length: np.ndarray, kind: StringKind) -> np.ndarray:
    """Character-count features of a window table.

    Returns:
        ``int32[N, kind.n_symbols]``: column 0 is ``length``; column ``s``
        (``1 <= s < n_symbols``) is the number of positions of the window with
        symbol id ``s``. Padding is not counted anywhere.
    """
    kind = encode.get_kind(kind)
    encode.check_window_table(raw, length)
    n = raw.shape[0]
    a = kind.n_symbols
    counts = np.zeros((n, a), dtype=np.int32)
    for start in range(0, n, _ROW_BLOCK * 16):
        stop = min(start + _ROW_BLOCK * 16, n)
        symbols = encode.to_symbols(raw[start:stop], length[start:stop], kind).astype(np.int64)
        rows = stop - start
        flat = symbols + (np.arange(rows, dtype=np.int64) * a)[:, None]
        block = np.bincount(flat.ravel(), minlength=rows * a).reshape(rows, a)
        counts[start:stop] = block
    # Column 0 counted the padding positions; it is replaced by the length, so
    # padding is not counted anywhere.
    counts[:, encode.PAD_ID] = length
    return counts


def int8_score(total: np.ndarray, scale: np.float32, bias: np.float32) -> np.ndarray:
    """Score of an int8 linear model from exact integer sums:
    ``float32(bias) + float32(scale) * total.astype(float32)``, computed as one
    float32 multiplication followed by one float32 addition.

    Args:
        total: ``int32[N]`` exact sums of int8 weights (times integer feature
            values).
        scale: the weight tensor's scale.
        bias: the float32 bias.

    Returns:
        ``float32[N]``.

    Raises:
        ValueError: ``|total|`` exceeds ``2**24`` somewhere (the conversion to
            float32 would not be exact).
    """
    if not isinstance(total, np.ndarray) or total.dtype != np.int32 or total.ndim != 1:
        raise ValueError("total must be a 1-D int32 array")
    if total.size and int(np.abs(total.astype(np.int64)).max()) > _EXACT_FLOAT32:
        raise ValueError("an integer sum exceeds 2**24 in magnitude")
    # Two separate float32 array operations: numpy evaluates the product into
    # a float32 array and then adds, so no multiply-add is fused.
    product = np.multiply(np.float32(scale), total.astype(np.float32), dtype=np.float32)
    return np.add(np.float32(bias), product, dtype=np.float32)


def _window_tensors(raw: torch.Tensor, length: torch.Tensor, window: int) -> tuple[np.ndarray, np.ndarray]:
    """The numpy window table behind a batch of feature tensors.

    Raises:
        ValueError: ``raw`` is not ``(B, window)``.
    """
    if raw.dim() != 2 or raw.shape[1] != window:
        raise ValueError(f"raw must have shape (B, {window}), got {tuple(raw.shape)}")
    return raw.detach().cpu().numpy(), length.detach().cpu().numpy()


class NGramLR(torch.nn.Module):
    """Trainable hashed n-gram logistic regression (a
    ``lbf.models.TrainableModel``).

    Parameters: ``weight`` (``float32[2**log2_d]``) and ``bias``
    (``float32[1]``), both zero at construction.
    """

    feature_id: str

    def __init__(self, kind: StringKind, log2_d: int, window: int | None = None) -> None:
        """
        Raises:
            ValueError: ``log2_d`` or ``window`` out of range.
        """
        super().__init__()
        kind = encode.get_kind(kind)
        self.kind = kind
        self.log2_d = _check_log2_d(log2_d)
        self.window = encode.resolve_window(kind, window)
        self.feature_id = window_feature_id(kind, self.window)
        self.weight = torch.nn.Parameter(torch.zeros(1 << self.log2_d, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """``lbf.encode.windows(strings, kind, window)``."""
        return encode.windows(strings, self.kind, self.window)

    def forward(self, raw: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        """Differentiable float32 logits ``(B,)`` for a window-table batch
        (``raw`` uint8 ``(B, L)``, ``length`` int32 ``(B,)``): bias plus the
        sum of ``weight`` over the valid n-gram occurrences. Used for training
        only; reported scores come from :class:`LinearScorer`."""
        index, valid = ngram_indices(*_window_tensors(raw, length, self.window), self.log2_d)
        device = self.weight.device
        gathered = self.weight[torch.from_numpy(index).to(device)]            # (B, C)
        gathered = gathered * torch.from_numpy(valid).to(device=device, dtype=torch.float32)
        return gathered.sum(dim=1) + self.bias

    def header(self, precision: str) -> ModelHeader:
        """Header of the exported file for a precision name."""
        return ModelHeader(
            model_type=serialize.TYPE_NGRAM,
            precision=_precision_code(precision),
            alphabet_id=self.kind.alphabet_id,
            embedding=self.log2_d,
            hidden=0,
            window=self.window,
        )

    def tensors(self) -> list[np.ndarray]:
        """``[weight (D,), bias (1,)]`` as float32 arrays."""
        return [
            np.array(p.detach().cpu().numpy(), dtype=np.float32, order="C", copy=True)
            for p in (self.weight, self.bias)
        ]

    def export(self, path: Path, precision: str) -> int:
        """Write the model file; returns bytes written. In int8 the file is
        ``8 D + 32 + 32 + 128`` bits (weights, scale, float32 bias, header)."""
        return serialize.write_model(Path(path), self.header(precision), self.tensors())


class CharCountLR(torch.nn.Module):
    """Trainable character-count logistic regression, the trivial-feature
    control (a ``lbf.models.TrainableModel``).

    Parameters: ``weight`` (``float32[kind.n_symbols]``; index 0 multiplies the
    window length, index ``s >= 1`` the count of symbol id ``s``) and ``bias``
    (``float32[1]``), both zero at construction.
    """

    feature_id: str

    def __init__(self, kind: StringKind, window: int | None = None) -> None:
        """
        Raises:
            ValueError: ``window`` out of range.
        """
        super().__init__()
        kind = encode.get_kind(kind)
        self.kind = kind
        self.window = encode.resolve_window(kind, window)
        self.feature_id = window_feature_id(kind, self.window)
        self.weight = torch.nn.Parameter(torch.zeros(kind.n_symbols, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """``lbf.encode.windows(strings, kind, window)``."""
        return encode.windows(strings, self.kind, self.window)

    def forward(self, raw: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        """Differentiable float32 logits ``(B,)``:
        ``bias + weight . symbol_counts`` (training only)."""
        counts = symbol_counts(*_window_tensors(raw, length, self.window), self.kind)
        features = torch.from_numpy(counts.astype(np.float32)).to(self.weight.device)
        return features @ self.weight + self.bias

    def header(self, precision: str) -> ModelHeader:
        """Header of the exported file for a precision name."""
        return ModelHeader(
            model_type=serialize.TYPE_CHARCOUNT,
            precision=_precision_code(precision),
            alphabet_id=self.kind.alphabet_id,
            embedding=0,
            hidden=0,
            window=self.window,
        )

    def tensors(self) -> list[np.ndarray]:
        """``[weight (A,), bias (1,)]`` as float32 arrays."""
        return [
            np.array(p.detach().cpu().numpy(), dtype=np.float32, order="C", copy=True)
            for p in (self.weight, self.bias)
        ]

    def export(self, path: Path, precision: str) -> int:
        """Write the model file; returns bytes written."""
        return serialize.write_model(Path(path), self.header(precision), self.tensors())


class LinearScorer:
    """Scorer of an n-gram or character-count model file (a
    ``lbf.models.Scorer``), in either precision, with the exactness rules of
    the module docstring.

    Attributes:
        header, model_bits, kind_name, window, feature_id: as
            ``lbf.models.char_rnn.CharRNNScorer``.
    """

    header: ModelHeader
    model_bits: int
    kind_name: str
    window: int
    feature_id: str

    def __init__(self) -> None:
        raise TypeError("a LinearScorer is built with LinearScorer.from_file(path)")

    @classmethod
    def from_file(cls, path: Path) -> "LinearScorer":
        """Read a model file of type n-gram or character-count
        (``lbf.serialize.read_model_raw``; int8 weights are kept as int8).

        Raises:
            FileNotFoundError.
            lbf.FormatError: malformed file or another model type.
        """
        path = Path(path)
        header, stored = serialize.read_model_raw(path)
        if header.model_type not in (serialize.TYPE_NGRAM, serialize.TYPE_CHARCOUNT):
            raise lbf.FormatError(f"{path}: model type {header.model_type} is not a linear model")
        if header.alphabet_id not in encode.BY_ALPHABET_ID:
            raise lbf.FormatError(f"{path}: unknown alphabet id {header.alphabet_id}")
        kind = encode.BY_ALPHABET_ID[header.alphabet_id]
        if not 1 <= header.window <= 65535:
            raise lbf.FormatError(f"{path}: window {header.window} out of range")
        if header.model_type == serialize.TYPE_NGRAM:
            if not LOG2_D_MIN <= header.embedding <= LOG2_D_MAX:
                raise lbf.FormatError(f"{path}: log2 D = {header.embedding} out of range")
            n_weights = 1 << header.embedding
        else:
            n_weights = kind.n_symbols
        if len(stored) != 2:
            raise lbf.FormatError(f"{path}: {len(stored)} tensors in file, 2 expected")
        weight, bias = stored
        int8_file = header.precision == serialize.PREC_INT8
        if header.precision not in (serialize.PREC_FLOAT32, serialize.PREC_INT8):
            raise lbf.FormatError(f"{path}: unknown precision code {header.precision}")
        weight_values = np.asarray(weight.values)
        bias_values = np.asarray(bias.values)
        if weight_values.shape != (n_weights,):
            raise lbf.FormatError(
                f"{path}: weight tensor of shape {weight_values.shape}, expected ({n_weights},)"
            )
        if bias.scale is not None or bias_values.dtype != np.float32 or bias_values.shape != (1,):
            raise lbf.FormatError(f"{path}: the bias must be one float32 value")
        if int8_file:
            if weight.scale is None or weight_values.dtype != np.int8:
                raise lbf.FormatError(f"{path}: int8 file whose weight tensor is not int8")
        elif weight.scale is not None or weight_values.dtype != np.float32:
            raise lbf.FormatError(f"{path}: float32 file whose weight tensor is not float32")

        self = object.__new__(cls)
        self.header = header
        self.model_bits = serialize.model_bits(path)
        self.kind_name = kind.name
        self.window = header.window
        self.feature_id = window_feature_id(kind, header.window)
        self._kind = kind
        self._is_ngram = header.model_type == serialize.TYPE_NGRAM
        self._log2_d = header.embedding if self._is_ngram else 0
        self._int8 = int8_file
        self._bias = np.float32(bias_values[0])
        if int8_file:
            self._scale = np.float32(weight.scale)
            # int8 weights widened once; every sum below is integer arithmetic.
            self._weight = weight_values.astype(np.int64)
        else:
            self._scale = None
            self._weight = weight_values.astype(np.float64)
        return self

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """``lbf.encode.windows(strings, kind, window)``."""
        return encode.windows(strings, self._kind, self.window)

    def _terms(self, raw: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Per-row terms of the score sum, ``(B, columns)`` in the dtype of
        the stored weights (int64 for an int8 file, float64 for a float32
        file): the weight of each valid n-gram slot (0 for an invalid slot),
        or count times weight for the character-count model."""
        if self._is_ngram:
            index, valid = ngram_indices(raw, length, self._log2_d)
            terms = self._weight[index]
            terms[~valid] = 0
            return terms
        counts = symbol_counts(raw, length, self._kind)
        return counts.astype(self._weight.dtype) * self._weight[None, :]

    def score_features(self, raw: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Scores of a window table: ``float32[N]``.

        int8 file: integer accumulation and :func:`int8_score`; the result is
        bit-identical under any order of the n-grams and any batching.
        float32 file: per row, the float64 sum of the weights of the valid
        slots in column order (``numpy.add.reduce`` along the row, invalid
        slots contributing 0.0), plus the float64 bias, cast to float32.
        """
        encode.check_window_table(raw, length)
        if raw.shape[1] != self.window:
            raise ValueError(f"raw has {raw.shape[1]} columns, the model's window is {self.window}")
        n = raw.shape[0]
        scores = np.empty(n, dtype=np.float32)
        for start in range(0, n, _ROW_BLOCK):
            stop = min(start + _ROW_BLOCK, n)
            terms = self._terms(
                np.ascontiguousarray(raw[start:stop]), np.ascontiguousarray(length[start:stop])
            )
            if self._int8:
                total = np.add.reduce(terms, axis=1, dtype=np.int64)
                if total.size and int(np.abs(total).max()) > _EXACT_FLOAT32:
                    raise ValueError("an integer sum exceeds 2**24 in magnitude")
                scores[start:stop] = int8_score(total.astype(np.int32), self._scale, self._bias)
            else:
                total = np.add.reduce(np.ascontiguousarray(terms), axis=1, dtype=np.float64)
                scores[start:stop] = (total + np.float64(self._bias)).astype(np.float32)
        return scores

    def score(self, strings: Sequence[bytes]) -> np.ndarray:
        """``self.score_features(*self.featurize(strings))``."""
        return self.score_features(*self.featurize(strings))
