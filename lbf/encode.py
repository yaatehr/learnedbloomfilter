"""String encoding: alphabets, windows and symbol ids.

Every model sees a string through the functions of this module, so Python
training, Python scoring and any other implementation of the scoring path
agree on the encoding by construction.

Rules:

* Strings are UTF-8 bytes. Windows are counted in bytes.
* A string longer than the window is scored on the window only (the backup
  filter hashes the full canonical string, so correctness does not depend on
  the window).
* A window is **left-padded**: in a row of length L the real bytes occupy the
  last ``length`` positions and the first ``L - length`` positions are padding.
* Symbol ids: :data:`PAD_ID` for padding, :data:`UNK_ID` for a real byte
  outside the alphabet (every byte of 0x80 or above included), and
  ``2 + i`` for the byte ``alphabet[i]``. Alphabets are fixed ordered
  constants.

The pair ``(raw, length)`` returned by :func:`windows` is the *window table*:
the one input format of every scorer in ``lbf.models`` (recurrent models map
it to symbol ids with :func:`to_symbols`; n-gram models read the raw bytes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import lbf

PAD_ID = 0
UNK_ID = 1
#: Symbol id of ``alphabet[0]``.
FIRST_CHAR_ID = 2

KEEP_FIRST = "first"   # a long string keeps its first `window` bytes
KEEP_LAST = "last"     # a long string keeps its last `window` bytes


@dataclass(frozen=True)
class StringKind:
    """Encoding parameters of one string kind.

    Attributes:
        name: one of ``lbf.STRING_KINDS``.
        alphabet_id: value of the ``alphabet id`` field of a model-file header.
        alphabet: the ordered alphabet; byte ``alphabet[i]`` has symbol id
            ``2 + i``.
        window: default window length in bytes.
        keep: which end of a string longer than the window is kept.
    """

    name: str
    alphabet_id: int
    alphabet: bytes
    window: int
    keep: str

    @property
    def n_symbols(self) -> int:
        """Number of symbol ids: the alphabet plus padding and unknown."""
        return len(self.alphabet) + 2


#: Hostnames: ``a-z 0-9 - . _`` (41 symbols), last 64 bytes.
HOST = StringKind(
    name=lbf.KIND_HOST,
    alphabet_id=1,
    alphabet=b"abcdefghijklmnopqrstuvwxyz0123456789-._",
    window=64,
    keep=KEEP_LAST,
)

#: URLs: lower-case letters, digits and ``-._~:/?#[]@!$&'()*+,;=%``
#: (61 symbols), first 128 bytes.
URL = StringKind(
    name=lbf.KIND_URL,
    alphabet_id=2,
    alphabet=b"abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%",
    window=128,
    keep=KEEP_FIRST,
)

#: Timestamps: digits, ``-``, ``:`` and space (15 symbols), 19 bytes.
TIMESTAMP = StringKind(
    name=lbf.KIND_TIMESTAMP,
    alphabet_id=3,
    alphabet=b"0123456789-: ",
    window=19,
    keep=KEEP_FIRST,
)

#: String kinds by name.
STRING_KINDS: dict[str, StringKind] = {k.name: k for k in (HOST, URL, TIMESTAMP)}

#: String kinds by the alphabet id stored in a model-file header. Ids 128-255
#: are reserved for plug-in models, which define their own encoding.
BY_ALPHABET_ID: dict[int, StringKind] = {k.alphabet_id: k for k in (HOST, URL, TIMESTAMP)}


def get_kind(kind: str | StringKind) -> StringKind:
    """Return the :class:`StringKind` for a name (or the object unchanged).

    Raises:
        ValueError: unknown name.
    """
    if isinstance(kind, StringKind):
        return kind
    if isinstance(kind, str) and kind in STRING_KINDS:
        return STRING_KINDS[kind]
    raise ValueError(f"unknown string kind {kind!r}; expected one of {sorted(STRING_KINDS)}")


def symbol_table(kind: str | StringKind) -> np.ndarray:
    """Lookup table from byte value to symbol id for real (non-padding) bytes.

    Returns:
        ``uint8[256]``: ``2 + i`` at index ``alphabet[i]``, :data:`UNK_ID`
        everywhere else (index 0 included).
    """
    kind = get_kind(kind)
    table = np.full(256, UNK_ID, dtype=np.uint8)
    for i, byte in enumerate(kind.alphabet):
        table[byte] = FIRST_CHAR_ID + i
    return table


#: Strings handled per vectorised block of :func:`windows` (bounds the size of
#: the temporary index arrays; the result does not depend on it).
_WINDOW_BLOCK = 1 << 16


def resolve_window(kind: StringKind, window: int | None) -> int:
    """Window length to use: ``kind.window`` for ``None``, else ``window``
    after the range check ``1 <= window <= 65535``."""
    if window is None:
        window = kind.window
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError(f"window must be an integer, got {window!r}")
    window = int(window)
    if not 1 <= window <= 65535:
        raise ValueError(f"window must be in 1..65535, got {window}")
    return window


def windows(
    strings: Sequence[bytes],
    kind: str | StringKind,
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut each string to its window and left-pad it: the window table.

    Args:
        strings: canonical strings (any bytes; may be empty).
        kind: string kind (gives which end is kept).
        window: window length L in bytes, ``1 <= L <= 65535``; ``None`` uses
            ``kind.window``.

    Returns:
        ``(raw, length)``:
        ``raw`` is ``uint8[N, L]``; row ``i`` holds the kept bytes of string
        ``i`` in its last ``length[i]`` positions and zeros before them;
        ``length`` is ``int32[N]`` with ``length[i] = min(len(strings[i]), L)``.
        A zero byte inside the last ``length[i]`` positions is a real byte.
        An empty input gives shapes ``(0, L)`` and ``(0,)``.

    Raises:
        ValueError: ``window`` out of range or unknown kind.
        TypeError: an element is not ``bytes``.
    """
    kind = get_kind(kind)
    L = resolve_window(kind, window)
    if kind.keep not in (KEEP_FIRST, KEEP_LAST):
        raise ValueError(f"unknown keep rule {kind.keep!r}")
    if isinstance(strings, (bytes, bytearray, memoryview, str)):
        raise TypeError("strings must be a sequence of bytes objects, not a single string")
    n = len(strings)
    raw = np.zeros((n, L), dtype=np.uint8)
    length = np.zeros(n, dtype=np.int32)
    for start in range(0, n, _WINDOW_BLOCK):
        stop = min(start + _WINDOW_BLOCK, n)
        block = [strings[i] for i in range(start, stop)]
        for s in block:
            if not isinstance(s, bytes):
                raise TypeError(f"every string must be bytes, got {type(s).__name__}")
        full = np.fromiter((len(s) for s in block), dtype=np.int64, count=len(block))
        kept = np.minimum(full, L)
        length[start:stop] = kept
        total = int(kept.sum())
        if total == 0:
            continue
        blob = np.frombuffer(b"".join(block), dtype=np.uint8)
        # Offset of each string in the blob, and of the first kept byte.
        offset = np.zeros(len(block), dtype=np.int64)
        np.cumsum(full[:-1], out=offset[1:])
        first = offset + (full - kept) if kind.keep == KEEP_LAST else offset
        # One entry per kept byte: its row, its rank inside the kept part.
        row = np.repeat(np.arange(len(block), dtype=np.int64), kept)
        kept_start = np.zeros(len(block), dtype=np.int64)
        np.cumsum(kept[:-1], out=kept_start[1:])
        rank = np.arange(total, dtype=np.int64) - kept_start[row]
        raw[start + row, (L - kept)[row] + rank] = blob[first[row] + rank]
    return raw, length


def to_symbols(raw: np.ndarray, length: np.ndarray, kind: str | StringKind) -> np.ndarray:
    """Map a window table to symbol ids.

    Args:
        raw: ``uint8[N, L]`` from :func:`windows`.
        length: ``int32[N]`` from :func:`windows`.
        kind: string kind (gives the alphabet).

    Returns:
        ``uint8[N, L]``: :data:`PAD_ID` in the first ``L - length[i]``
        positions of row ``i`` and ``symbol_table(kind)[raw]`` in the rest.

    Raises:
        ValueError: shapes or dtypes do not match, or a length is outside
            ``[0, L]``.
    """
    kind = get_kind(kind)
    check_window_table(raw, length)
    L = raw.shape[1]
    out = symbol_table(kind)[raw]
    pad = np.arange(L, dtype=np.int64)[None, :] < (L - length.astype(np.int64))[:, None]
    out[pad] = PAD_ID
    return out


def check_window_table(raw: np.ndarray, length: np.ndarray) -> None:
    """Validate a window table ``(raw, length)``.

    Raises:
        ValueError: ``raw`` is not a 2-D ``uint8`` array with at least one
            column, ``length`` is not a 1-D ``int32`` array with one entry per
            row, or a length is outside ``[0, L]``.
    """
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.ndim != 2:
        raise ValueError("raw must be a 2-D uint8 array")
    if not isinstance(length, np.ndarray) or length.dtype != np.int32 or length.ndim != 1:
        raise ValueError("length must be a 1-D int32 array")
    if raw.shape[1] < 1:
        raise ValueError("raw must have at least one column")
    if length.shape[0] != raw.shape[0]:
        raise ValueError(
            f"raw has {raw.shape[0]} rows but length has {length.shape[0]} entries"
        )
    if length.size and (int(length.min()) < 0 or int(length.max()) > raw.shape[1]):
        raise ValueError(f"a length is outside [0, {raw.shape[1]}]")


def encode(
    strings: Sequence[bytes],
    kind: str | StringKind,
    window: int | None = None,
) -> np.ndarray:
    """``to_symbols(*windows(strings, kind, window), kind)``: ``uint8[N, L]``."""
    kind = get_kind(kind)
    raw, length = windows(strings, kind, window)
    return to_symbols(raw, length, kind)
