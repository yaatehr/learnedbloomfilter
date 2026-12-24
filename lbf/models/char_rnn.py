"""Per-character recurrent models (GRU and LSTM) and their scorer.

Architecture: a learned embedding of the symbol ids of ``lbf.encode`` (one row
per symbol id, padding and unknown included; no ``padding_idx``), one
recurrent layer (``batch_first=True``) run over the character positions of the
window from a zero initial state, and a linear layer applied to the hidden
state after the last position. The output is the float32 logit; no sigmoid is
applied anywhere. No state is kept between calls and every call builds a new
graph.

Scoring rule: the scorer always runs the network on chunks of exactly
:data:`SCORE_CHUNK` rows. A shorter chunk, a single query included, is padded
by repeating its last row, and the padding rows' outputs are discarded. In the
frozen evaluation environment this makes a row's logit independent of the rows
it is scored with (checked at run time by ``lbf.envcheck``, never assumed).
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

#: Number of rows of every forward pass of the scorer.
SCORE_CHUNK = 256

CELL_GRU = "gru"
CELL_LSTM = "lstm"

#: Gates per cell: the row blocks of the recurrent weight tensors.
_GATES = {CELL_GRU: 3, CELL_LSTM: 4}
#: Model-type code of each cell in a model-file header, and back.
_TYPE_OF_CELL = {CELL_GRU: serialize.TYPE_GRU, CELL_LSTM: serialize.TYPE_LSTM}
_CELL_OF_TYPE = {code: cell for cell, code in _TYPE_OF_CELL.items()}


def _check_sizes(cell: str, embedding: int, hidden: int) -> None:
    """Raise ``ValueError`` for an unknown cell or a size outside 1..65535."""
    if cell not in _GATES:
        raise ValueError(f"unknown cell {cell!r}; expected 'gru' or 'lstm'")
    for name, value in (("embedding", embedding), ("hidden", hidden)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        if not 1 <= int(value) <= 65535:
            raise ValueError(f"{name} must be in 1..65535, got {value}")


def _precision_code(precision: str) -> int:
    """Header code of a precision name.

    Raises:
        ValueError: unknown precision.
    """
    if not isinstance(precision, str) or precision not in serialize.PRECISION_CODES:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {list(lbf.PRECISIONS)}"
        )
    return serialize.PRECISION_CODES[precision]


def recurrent_parameter_count(cell: str, embedding: int, hidden: int) -> int:
    """Parameters of the recurrent layer and the output layer, without the
    embedding table: ``g*H*(E + H) + 2*g*H + H + 1`` with g = 3 (GRU) or
    4 (LSTM). Example: a GRU with E = 32, H = 16 has 2,417.

    Raises:
        ValueError: unknown cell or a non-positive size.
    """
    _check_sizes(cell, embedding, hidden)
    g, e, h = _GATES[cell], int(embedding), int(hidden)
    return g * h * (e + h) + 2 * g * h + h + 1


class CharRNN(torch.nn.Module):
    """Trainable per-character GRU or LSTM (a ``lbf.models.TrainableModel``).

    Sub-modules, in the tensor order of the model file: ``embedding``
    (``torch.nn.Embedding(kind.n_symbols, E)``), ``rnn`` (``torch.nn.GRU`` or
    ``torch.nn.LSTM`` with ``input_size=E``, ``hidden_size=H``,
    ``num_layers=1``, ``bias=True``, ``batch_first=True``), ``out``
    (``torch.nn.Linear(H, 1)``).

    Attributes:
        cell, kind, embedding_size, hidden_size, window: constructor arguments.
        feature_id: ``lbf.models.window_feature_id(kind, window)``.
    """

    feature_id: str

    def __init__(
        self,
        cell: str,
        kind: StringKind,
        embedding: int,
        hidden: int,
        window: int | None = None,
    ) -> None:
        """Build the module with PyTorch's default initialisation (the caller
        seeds torch first; see ``lbf.models.build_model``).

        Args:
            cell: ``"gru"`` or ``"lstm"``.
            kind: string kind (alphabet and default window).
            embedding: embedding size E, 1..65535.
            hidden: hidden size H, 1..65535.
            window: window length L; ``None`` uses ``kind.window``.

        Raises:
            ValueError: unknown cell or a size out of range.
        """
        super().__init__()
        _check_sizes(cell, embedding, hidden)
        kind = encode.get_kind(kind)
        self.cell = cell
        self.kind = kind
        self.embedding_size = int(embedding)
        self.hidden_size = int(hidden)
        self.window = encode.resolve_window(kind, window)
        self.feature_id = window_feature_id(kind, self.window)
        # Construction order is embedding, recurrent layer, output layer: the
        # default initialisation draws from torch's generator in this order.
        self.embedding = torch.nn.Embedding(kind.n_symbols, self.embedding_size)
        rnn_class = torch.nn.GRU if cell == CELL_GRU else torch.nn.LSTM
        self.rnn = rnn_class(
            input_size=self.embedding_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            bias=True,
            batch_first=True,
        )
        self.out = torch.nn.Linear(self.hidden_size, 1)

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """``lbf.encode.windows(strings, kind, window)``."""
        return encode.windows(strings, self.kind, self.window)

    def forward(self, raw: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        """Logits of a batch.

        Args:
            raw: ``uint8`` tensor ``(B, L)``, a window table's bytes.
            length: ``int32`` tensor ``(B,)``, the real lengths.

        Returns:
            ``float32`` tensor ``(B,)``. The batch is run as given (no
            chunking); the initial state is zero for every row.

        Raises:
            ValueError: ``raw.shape[1] != window``.
        """
        if raw.dim() != 2 or raw.shape[1] != self.window:
            raise ValueError(
                f"raw must have shape (B, {self.window}), got {tuple(raw.shape)}"
            )
        # The symbol ids come from the one encoding function of the package
        # (inputs carry no gradient, so the numpy round trip loses nothing).
        symbols = encode.to_symbols(
            raw.detach().cpu().numpy(), length.detach().cpu().numpy(), self.kind
        )
        ids = torch.from_numpy(symbols.astype(np.int64)).to(self.embedding.weight.device)
        embedded = self.embedding(ids)                    # (B, L, E)
        # No initial state is passed: every call starts every row from zeros,
        # and nothing is kept on the module afterwards.
        _, state = self.rnn(embedded)
        last_hidden = state[0] if self.cell == CELL_LSTM else state   # (1, B, H)
        return self.out(last_hidden[0]).squeeze(-1)

    def header(self, precision: str) -> ModelHeader:
        """Header of the file :meth:`export` writes for a precision name."""
        return ModelHeader(
            model_type=_TYPE_OF_CELL[self.cell],
            precision=_precision_code(precision),
            alphabet_id=self.kind.alphabet_id,
            embedding=self.embedding_size,
            hidden=self.hidden_size,
            window=self.window,
        )

    def tensors(self) -> list[np.ndarray]:
        """Current weights as float32 arrays in file order: embedding,
        ``weight_ih_l0``, ``weight_hh_l0``, ``bias_ih_l0``, ``bias_hh_l0``,
        output weight ``(1, H)``, output bias ``(1,)``."""
        parameters = (
            self.embedding.weight,
            self.rnn.weight_ih_l0,
            self.rnn.weight_hh_l0,
            self.rnn.bias_ih_l0,
            self.rnn.bias_hh_l0,
            self.out.weight,
            self.out.bias,
        )
        return [
            np.array(p.detach().cpu().numpy(), dtype=np.float32, order="C", copy=True)
            for p in parameters
        ]

    def export(self, path: Path, precision: str) -> int:
        """Write the model file (``lbf.serialize.write_model``).

        Returns:
            Bytes written.

        Raises:
            ValueError: unknown precision.
        """
        return serialize.write_model(Path(path), self.header(precision), self.tensors())


class CharRNNScorer:
    """Scorer of a recurrent model file (a ``lbf.models.Scorer``).

    Built only by :meth:`from_file`. int8 files are run with their dequantised
    float32 weights (``lbf.serialize.read_model``).

    Attributes:
        header: the file's header.
        model_bits: 8 x file bytes.
        kind_name: name of the string kind of ``header.alphabet_id``.
        window: ``header.window``.
        feature_id: ``lbf.models.window_feature_id(kind, window)``.
    """

    header: ModelHeader
    model_bits: int
    kind_name: str
    window: int
    feature_id: str

    def __init__(self) -> None:
        raise TypeError("a CharRNNScorer is built with CharRNNScorer.from_file(path)")

    @classmethod
    def from_file(cls, path: Path) -> "CharRNNScorer":
        """Read a model file of type GRU or LSTM.

        Raises:
            FileNotFoundError.
            lbf.FormatError: malformed file or another model type.
        """
        path = Path(path)
        header, tensors = serialize.read_model(path)
        if header.model_type not in _CELL_OF_TYPE:
            raise lbf.FormatError(
                f"{path}: model type {header.model_type} is not a recurrent model"
            )
        if header.alphabet_id not in encode.BY_ALPHABET_ID:
            raise lbf.FormatError(f"{path}: unknown alphabet id {header.alphabet_id}")
        kind = encode.BY_ALPHABET_ID[header.alphabet_id]
        cell = _CELL_OF_TYPE[header.model_type]

        # Building the network draws its default initialisation from torch's
        # global generator; the state is restored so that loading a scorer
        # leaves no trace on later random draws. Every value is then
        # overwritten by the file's tensors.
        rng_state = torch.get_rng_state()
        try:
            try:
                net = CharRNN(cell, kind, header.embedding, header.hidden, header.window)
            except ValueError as error:
                raise lbf.FormatError(f"{path}: invalid header: {error}") from error
        finally:
            torch.set_rng_state(rng_state)
        targets = (
            net.embedding.weight,
            net.rnn.weight_ih_l0,
            net.rnn.weight_hh_l0,
            net.rnn.bias_ih_l0,
            net.rnn.bias_hh_l0,
            net.out.weight,
            net.out.bias,
        )
        if len(tensors) != len(targets):
            raise lbf.FormatError(
                f"{path}: {len(tensors)} tensors in file, {len(targets)} expected"
            )
        with torch.no_grad():
            for parameter, array in zip(targets, tensors):
                array = np.asarray(array)
                if array.dtype != np.float32 or tuple(array.shape) != tuple(parameter.shape):
                    raise lbf.FormatError(
                        f"{path}: tensor of dtype {array.dtype} and shape {array.shape}, "
                        f"expected float32 {tuple(parameter.shape)}"
                    )
                parameter.copy_(torch.from_numpy(np.ascontiguousarray(array)))
        net.eval()
        for parameter in net.parameters():
            parameter.requires_grad_(False)

        self = object.__new__(cls)
        self.header = header
        self.model_bits = serialize.model_bits(path)
        self.kind_name = kind.name
        self.window = header.window
        self.feature_id = net.feature_id
        self._kind = kind
        self._net = net
        return self

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """``lbf.encode.windows(strings, kind, window)``."""
        return encode.windows(strings, self._kind, self.window)

    def _check(self, raw: np.ndarray, length: np.ndarray) -> None:
        """Validate a window table for this scorer (``ValueError``)."""
        encode.check_window_table(raw, length)
        if raw.shape[1] != self.window:
            raise ValueError(f"raw has {raw.shape[1]} columns, the model's window is {self.window}")

    def _forward(self, raw: np.ndarray, length: np.ndarray) -> np.ndarray:
        """One forward pass on exactly the rows given: ``float32[B]``."""
        with torch.no_grad():
            logits = self._net(
                torch.from_numpy(np.ascontiguousarray(raw)),
                torch.from_numpy(np.ascontiguousarray(length)),
            )
        return logits.numpy().astype(np.float32, copy=True)

    def score_features(self, raw: np.ndarray, length: np.ndarray) -> np.ndarray:
        """Scores of a window table, computed in chunks of exactly
        :data:`SCORE_CHUNK` rows under ``torch.no_grad()``.

        Rows are taken in order, :data:`SCORE_CHUNK` at a time; the last chunk,
        if shorter, is padded by repeating its last row.

        Args:
            raw: ``uint8[N, L]`` with ``L == window``.
            length: ``int32[N]``.

        Returns:
            ``float32[N]`` logits; an empty array when ``N == 0`` (the network
            is not called).

        Raises:
            ValueError: wrong shape or dtype.
        """
        self._check(raw, length)
        n = raw.shape[0]
        scores = np.empty(n, dtype=np.float32)
        for start in range(0, n, SCORE_CHUNK):
            stop = min(start + SCORE_CHUNK, n)
            rows = stop - start
            chunk_raw = np.empty((SCORE_CHUNK, self.window), dtype=np.uint8)
            chunk_length = np.empty(SCORE_CHUNK, dtype=np.int32)
            chunk_raw[:rows] = raw[start:stop]
            chunk_length[:rows] = length[start:stop]
            if rows < SCORE_CHUNK:
                chunk_raw[rows:] = chunk_raw[rows - 1]
                chunk_length[rows:] = chunk_length[rows - 1]
            logits = self._forward(chunk_raw, chunk_length)
            if logits.shape != (SCORE_CHUNK,):
                raise RuntimeError(f"forward returned shape {logits.shape}")
            scores[start:stop] = logits[:rows]
        return scores

    def score(self, strings: Sequence[bytes]) -> np.ndarray:
        """``self.score_features(*self.featurize(strings))``."""
        return self.score_features(*self.featurize(strings))

    def raw_forward(self, raw: np.ndarray, length: np.ndarray) -> np.ndarray:
        """One forward pass on the batch exactly as given, without chunking or
        padding (``float32[N]``). For tests and probes only: the protocol never
        uses these values."""
        self._check(raw, length)
        if raw.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        return self._forward(raw, length)
