"""Data: canonical forms, de-duplication, groups, splits and key subsets.

The timestamp toy generator is in
``lbf.synth_timestamps``.

Nothing in this module touches the network. The registrable-domain lookup uses
the suffix list bundled with tldextract and never fetches one.

Objects defined here and used by other modules (see ``lbf/interfaces.py``):
:class:`StrTable`, :class:`Dataset`, :class:`Split`.

Determinism: no result of this module may depend on ``PYTHONHASHSEED`` or on
the iteration order of a ``set`` or ``dict`` keyed by strings. Every random
choice is drawn from ``numpy.random.Generator(numpy.random.PCG64(seed))`` with
an explicit integer seed.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import operator
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

import lbf

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

#: Purposes for which a sub-seed is derived from a run seed. The Bloom hash
#: seed is the run seed itself and is not derived.
SEED_PURPOSES = (
    "split",        # dealing groups into the three non-key pools
    "keys",         # the key permutation (nested key subsets)
    "init",         # model initialisation (torch.manual_seed)
    "batch",        # training batch sampling
    "boot-test",    # bootstrap resampling counts of the test pool's groups
    "boot-val",     # the same for the validation pool (sensitivity variant)
    "random-queries",  # the 10^6 random strings queried against baselines
    "zero-fn",      # query order and the single-query sample of the zero-FN check
    "data",         # generated or sampled datasets (timestamps, random half, synthetic)
    "domain-split",  # dealing key groups in the unseen-keys sensitivity run
)

#: Schema number written to ``meta.json`` of a dataset directory.
DATASET_SCHEMA = 2


def _rng(seed: int) -> np.random.Generator:
    """The one way this module builds a random generator."""
    return np.random.Generator(np.random.PCG64(_check_seed(seed)))


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    seed = int(seed)
    if not 0 <= seed < 2**64:
        raise ValueError(f"seed out of range [0, 2**64): {seed}")
    return seed


def derive_seed(run_seed: int, purpose: str) -> int:
    """Derive the sub-seed of ``run_seed`` for one purpose.

    Definition (fixed; part of the reproducibility contract)::

        int.from_bytes(
            hashlib.sha256(f"lbf:{run_seed}:{purpose}".encode("ascii")).digest()[:8],
            "little")

    Args:
        run_seed: the run seed, ``0 <= run_seed < 2**64``.
        purpose: one of :data:`SEED_PURPOSES`.

    Returns:
        An integer in ``[0, 2**64)``.

    Raises:
        ValueError: ``purpose`` is not in :data:`SEED_PURPOSES` or ``run_seed``
            is out of range.
    """
    if purpose not in SEED_PURPOSES:
        raise ValueError(f"unknown seed purpose {purpose!r}; expected one of {SEED_PURPOSES}")
    run_seed = _check_seed(run_seed)
    digest = hashlib.sha256(f"lbf:{run_seed}:{purpose}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


# ---------------------------------------------------------------------------
# Small file helpers
# ---------------------------------------------------------------------------


def _tmp_path(path: Path) -> Path:
    """Temporary sibling of ``path`` (same directory, so the rename is atomic)."""
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def _write_bytes_atomic(path: Path, data: bytes | memoryview) -> None:
    tmp = _tmp_path(path)
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _save_npy_atomic(path: Path, array: np.ndarray) -> None:
    tmp = _tmp_path(path)
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_npy(path: Path, mmap: bool) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(str(path))
    try:
        return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
    except ValueError as error:
        raise lbf.FormatError(f"{path}: not a readable array file ({error})") from error


def _load_index_array(path: Path, mmap: bool, what: str) -> np.ndarray:
    array = _load_npy(path, mmap)
    if array.dtype != np.int64 or array.ndim != 1:
        raise lbf.FormatError(f"{path}: {what} must be a 1-D int64 array, found {array.dtype}{array.shape}")
    return array


# ---------------------------------------------------------------------------
# String tables
# ---------------------------------------------------------------------------

#: Number of strings handled per vectorised block (bounds temporary memory).
_BLOCK = 1 << 16


class StrTable(Sequence[bytes]):
    """An immutable sequence of byte strings stored as one blob plus offsets.

    This is the container for key and non-key lists (up to about 10^6
    strings). It behaves as a ``Sequence[bytes]``, so every function in the
    package that takes ``Sequence[bytes]`` accepts it, and it can be
    memory-mapped from the cache.

    Attributes:
        blob: 1-D ``uint8`` array, the concatenation of all strings.
        offsets: 1-D ``int64`` array of length ``len(self) + 1``; string ``i``
            is ``blob[offsets[i]:offsets[i + 1]]``. ``offsets[0] == 0`` and the
            array is non-decreasing.

    Strings may contain any byte, including ``\\n`` and ``\\x00``, and may be
    empty.
    """

    blob: np.ndarray
    offsets: np.ndarray

    def __init__(self, blob: np.ndarray, offsets: np.ndarray) -> None:
        """Wrap existing arrays (not copied).

        Raises:
            ValueError: wrong dtype or shape, ``offsets[0] != 0``, decreasing
                offsets, or ``offsets[-1] != len(blob)``.
        """
        if not isinstance(blob, np.ndarray) or blob.dtype != np.uint8 or blob.ndim != 1:
            raise ValueError("blob must be a 1-D uint8 array")
        if not isinstance(offsets, np.ndarray) or offsets.dtype != np.int64 or offsets.ndim != 1:
            raise ValueError("offsets must be a 1-D int64 array")
        if offsets.shape[0] < 1:
            raise ValueError("offsets must have at least one element")
        if int(offsets[0]) != 0:
            raise ValueError("offsets[0] must be 0")
        if offsets.shape[0] > 1 and bool(np.any(offsets[1:] < offsets[:-1])):
            raise ValueError("offsets must be non-decreasing")
        if int(offsets[-1]) != blob.shape[0]:
            raise ValueError("offsets[-1] must equal len(blob)")
        self.blob = blob
        self.offsets = offsets

    @classmethod
    def from_list(cls, strings: Iterable[bytes]) -> "StrTable":
        """Build a table from byte strings, keeping their order.

        Raises:
            TypeError: an element is not ``bytes``.
        """
        items = strings if isinstance(strings, list) else list(strings)
        for item in items:
            if not isinstance(item, bytes):
                raise TypeError(f"StrTable elements must be bytes, got {type(item).__name__}")
        offsets = np.zeros(len(items) + 1, dtype=np.int64)
        if items:
            np.cumsum(np.fromiter(map(len, items), dtype=np.int64, count=len(items)), out=offsets[1:])
        blob = np.frombuffer(b"".join(items), dtype=np.uint8)
        return cls(blob, offsets)

    def __len__(self) -> int:
        return int(self.offsets.shape[0]) - 1

    def __getitem__(self, i: int | slice) -> "bytes | StrTable":  # type: ignore[override]
        """``table[i]`` returns ``bytes``; ``table[a:b]`` returns a ``StrTable``.

        Negative indices follow list semantics. Raises ``IndexError`` when out
        of range.
        """
        n = len(self)
        if isinstance(i, slice):
            start, stop, step = i.indices(n)
            if step != 1:
                return self.take(np.arange(start, stop, step, dtype=np.int64))
            stop = max(stop, start)
            first = int(self.offsets[start])
            last = int(self.offsets[stop])
            return StrTable(self.blob[first:last], np.asarray(self.offsets[start:stop + 1]) - first)
        index = operator.index(i)
        if index < 0:
            index += n
        if not 0 <= index < n:
            raise IndexError("StrTable index out of range")
        return self.blob[int(self.offsets[index]):int(self.offsets[index + 1])].tobytes()

    def __iter__(self) -> Iterator[bytes]:
        n = len(self)
        for start in range(0, n, _BLOCK):
            stop = min(start + _BLOCK, n)
            base = int(self.offsets[start])
            data = self.blob[base:int(self.offsets[stop])].tobytes()
            cuts = (np.asarray(self.offsets[start:stop + 1]) - base).tolist()
            for j in range(stop - start):
                yield data[cuts[j]:cuts[j + 1]]

    def take(self, indices: np.ndarray) -> "StrTable":
        """Return the strings at ``indices`` (1-D integer array), in that order,
        as a new in-memory table. Raises ``IndexError`` when out of range."""
        idx = np.asarray(indices)
        if idx.ndim != 1:
            raise ValueError("indices must be a 1-D integer array")
        if idx.shape[0] and not np.issubdtype(idx.dtype, np.integer):
            raise TypeError("indices must be integers")
        idx = idx.astype(np.int64, copy=False)
        n = len(self)
        if idx.shape[0] and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise IndexError("StrTable.take index out of range")
        starts = np.asarray(self.offsets)[idx]
        lengths = np.asarray(self.offsets)[idx + 1] - starts
        new_offsets = np.zeros(idx.shape[0] + 1, dtype=np.int64)
        np.cumsum(lengths, out=new_offsets[1:])
        new_blob = np.empty(int(new_offsets[-1]), dtype=np.uint8)
        for a in range(0, idx.shape[0], _BLOCK):
            b = min(a + _BLOCK, idx.shape[0])
            lo, hi = int(new_offsets[a]), int(new_offsets[b])
            if hi == lo:
                continue
            # source position of every destination byte of the block
            shift = np.repeat(starts[a:b] - new_offsets[a:b], lengths[a:b])
            new_blob[lo:hi] = self.blob[np.arange(lo, hi, dtype=np.int64) + shift]
        return StrTable(new_blob, new_offsets)

    def lengths(self) -> np.ndarray:
        """Byte length of every string: ``int64`` array of shape ``(len(self),)``."""
        return np.diff(np.asarray(self.offsets)).astype(np.int64, copy=False)

    def to_list(self) -> list[bytes]:
        """All strings as a list of ``bytes``."""
        return list(self)

    def digest(self) -> str:
        """Order-sensitive SHA-256 of the list, as 64 lower-case hex digits.

        The hash input is, for each string in order, its length as an 8-byte
        little-endian unsigned integer followed by its bytes. An empty table
        hashes the empty input.
        """
        hasher = hashlib.sha256()
        n = len(self)
        eight = np.arange(8, dtype=np.int64)
        for a in range(0, n, _BLOCK):
            b = min(a + _BLOCK, n)
            offs = np.asarray(self.offsets[a:b + 1])
            base = int(offs[0])
            lengths = np.diff(offs)
            count = b - a
            total = int(offs[-1]) - base
            buffer = np.empty(8 * count + total, dtype=np.uint8)
            record = (offs[:-1] - base) + 8 * np.arange(count, dtype=np.int64)
            buffer[record[:, None] + eight] = lengths.astype("<u8").view(np.uint8).reshape(count, 8)
            if total:
                position = np.arange(total, dtype=np.int64) + 8 * (
                    np.repeat(np.arange(count, dtype=np.int64), lengths) + 1
                )
                buffer[position] = self.blob[base:base + total]
            hasher.update(buffer.tobytes())
        return hasher.hexdigest()

    def save(self, stem: Path) -> None:
        """Write ``<stem>.bin`` (the blob, raw bytes) and ``<stem>.off.npy``
        (the offsets, ``numpy.save`` format, ``int64``). Each file is written
        to a temporary name and renamed."""
        blob_path, offsets_path = _table_paths(Path(stem))
        _write_bytes_atomic(blob_path, np.ascontiguousarray(self.blob).tobytes())
        _save_npy_atomic(offsets_path, np.asarray(self.offsets, dtype=np.int64))

    @classmethod
    def load(cls, stem: Path, mmap: bool = True) -> "StrTable":
        """Read a table written by :meth:`save`.

        Args:
            stem: path without the ``.bin`` / ``.off.npy`` suffixes.
            mmap: memory-map both files read-only instead of reading them.

        Raises:
            FileNotFoundError: a file is missing.
            lbf.FormatError: the two files are inconsistent.
        """
        blob_path, offsets_path = _table_paths(Path(stem))
        if not blob_path.exists():
            raise FileNotFoundError(str(blob_path))
        offsets = _load_npy(offsets_path, mmap)
        if offsets.dtype != np.int64 or offsets.ndim != 1:
            raise lbf.FormatError(f"{offsets_path}: offsets must be a 1-D int64 array")
        size = blob_path.stat().st_size
        if size == 0:
            blob = np.zeros(0, dtype=np.uint8)  # an empty file cannot be memory-mapped
        elif mmap:
            blob = np.memmap(blob_path, dtype=np.uint8, mode="r")
        else:
            blob = np.fromfile(blob_path, dtype=np.uint8)
        try:
            return cls(blob, offsets)
        except ValueError as error:
            raise lbf.FormatError(f"{stem}: blob and offsets are inconsistent ({error})") from error


def _table_paths(stem: Path) -> tuple[Path, Path]:
    return stem.with_name(stem.name + ".bin"), stem.with_name(stem.name + ".off.npy")


def _as_table(strings: Sequence[bytes]) -> StrTable:
    return strings if isinstance(strings, StrTable) else StrTable.from_list(strings)


def _count_strings_with(table: StrTable, byte_mask: np.ndarray) -> int:
    """Number of strings of ``table`` holding at least one byte ``b`` with
    ``byte_mask[b]`` true (``byte_mask`` is ``bool[256]``)."""
    if len(table) == 0 or table.blob.shape[0] == 0:
        return 0
    marked = np.zeros(table.blob.shape[0] + 1, dtype=np.int64)
    np.cumsum(byte_mask[np.asarray(table.blob)], out=marked[1:])
    offsets = np.asarray(table.offsets)
    return int(np.count_nonzero(marked[offsets[1:]] - marked[offsets[:-1]]))


def _is_strictly_ascending(strings: Sequence[bytes]) -> bool:
    previous: bytes | None = None
    for item in strings:
        if previous is not None and not previous < item:
            return False
        previous = item
    return True


# ---------------------------------------------------------------------------
# Canonical forms
# ---------------------------------------------------------------------------

_SCHEMES = (b"http://", b"https://")
_WWW = b"www."


def to_bytes(s: str | bytes) -> bytes:
    """Return ``s`` as UTF-8 bytes (``bytes`` input is returned unchanged).

    Raises:
        UnicodeEncodeError: a ``str`` cannot be encoded as UTF-8 (lone surrogate).
        TypeError: ``s`` is neither ``str`` nor ``bytes``.
    """
    if isinstance(s, bytes):
        return s
    if isinstance(s, str):
        return s.encode("utf-8")
    raise TypeError(f"expected str or bytes, got {type(s).__name__}")


def _url_pass(b: bytes) -> bytes:
    b = b.strip().lower()
    for scheme in _SCHEMES:
        if b.startswith(scheme):
            b = b[len(scheme):]
            break
    if b.startswith(_WWW):
        b = b[len(_WWW):]
    return b.rstrip(b"/")


def _host_pass(b: bytes) -> bytes:
    b = b.strip().lower().rstrip(b".")
    if b.startswith(_WWW):
        b = b[len(_WWW):]
    return b


def _fixed_point(one_pass, b: bytes) -> bytes:
    # Every pass that changes the string shortens it or lower-cases a letter,
    # so the loop terminates.
    while True:
        after = one_pass(b)
        if after == b:
            return b
        b = after


def canonical_url(s: str | bytes) -> bytes:
    """Canonical form of a URL.

    One pass, on the UTF-8 bytes: strip surrounding ASCII whitespace
    (``bytes.strip()``), lower-case ASCII letters only (``bytes.lower()``),
    drop one leading ``http://`` or ``https://``, drop one leading ``www.``,
    strip all trailing ``/``. Passes repeat until the string stops changing, so
    the function is idempotent by construction:
    ``canonical_url(canonical_url(x)) == canonical_url(x)`` for every ``x``.

    Bytes of 0x80 or above are never changed. The result may be empty.
    """
    return _fixed_point(_url_pass, to_bytes(s))


def canonical_host(s: str | bytes) -> bytes:
    """Canonical form of a hostname.

    One pass, on the UTF-8 bytes: strip surrounding ASCII whitespace,
    lower-case ASCII letters only, strip all trailing ``.``, drop one leading
    ``www.``. Passes repeat until the string stops changing (idempotent).

    The input is not validated: an entry that is not a hostname (for example a
    full URL) is transformed by the same rules and otherwise kept verbatim.
    """
    return _fixed_point(_host_pass, to_bytes(s))


def canonical_timestamp(s: str | bytes) -> bytes:
    """Canonical form of a timestamp string: surrounding ASCII whitespace
    stripped, nothing else (idempotent)."""
    return to_bytes(s).strip()


_CANONICAL = {
    lbf.KIND_URL: canonical_url,
    lbf.KIND_HOST: canonical_host,
    lbf.KIND_TIMESTAMP: canonical_timestamp,
}


def _canonical_function(kind: str):
    try:
        return _CANONICAL[kind]
    except (KeyError, TypeError):
        raise ValueError(f"unknown string kind {kind!r}; expected one of {lbf.STRING_KINDS}") from None


def canonicalize(s: str | bytes, kind: str) -> bytes:
    """Canonical form of ``s`` for a string kind.

    This is the one function the public query path applies to every query
    and the one the dataset builders apply to every list entry.

    Args:
        s: raw string.
        kind: one of ``lbf.STRING_KINDS``.

    Raises:
        ValueError: unknown ``kind``.
    """
    return _canonical_function(kind)(s)


def canonicalize_many(strings: Iterable[str | bytes], kind: str) -> list[bytes]:
    """:func:`canonicalize` applied to each element, order kept."""
    function = _canonical_function(kind)
    return [function(s) for s in strings]


def _strip_port(host: bytes) -> bytes:
    """Remove a trailing ``:<decimal digits>`` (at least one digit) unless the
    string starts with ``[`` and the colon lies inside the brackets."""
    colon = host.rfind(b":")
    if colon < 0:
        return host
    port = host[colon + 1:]
    if not port or not port.isdigit() or not port.isascii():
        return host
    if host.startswith(b"["):
        close = host.find(b"]")
        if close < 0 or colon < close:
            return host
    return host[:colon]


def url_host(canonical: bytes) -> bytes:
    """Host part of a canonical URL or of a canonical host-list entry.

    Definition: if the string starts with ``http://`` or ``https://`` that
    prefix is removed (a canonical URL has none; a host-list entry that is a
    full URL may); the result is cut at the first ``/``, ``?`` or ``#``;
    anything up to and including the last ``@`` is removed; a trailing
    ``:<decimal digits>`` is removed unless the remainder starts with ``[``
    and the colon lies inside the brackets. For a plain hostname the function
    is the identity.
    """
    if not isinstance(canonical, bytes):
        raise TypeError(f"expected bytes, got {type(canonical).__name__}")
    host = canonical
    for scheme in _SCHEMES:
        if host.startswith(scheme):
            host = host[len(scheme):]
            break
    cut = len(host)
    for separator in (b"/", b"?", b"#"):
        position = host.find(separator)
        if 0 <= position < cut:
            cut = position
    host = host[:cut]
    at = host.rfind(b"@")
    if at >= 0:
        host = host[at + 1:]
    return _strip_port(host)


def dedup_sorted(strings: Iterable[bytes]) -> StrTable:
    """Exact de-duplication: the distinct strings in ascending byte order.

    Sorting makes the result a function of the set of strings only, whatever
    the input order and whatever ``PYTHONHASHSEED`` is.
    """
    return StrTable.from_list(sorted(set(strings)))


_NON_ASCII = np.arange(256) >= 0x80


def count_non_ascii(strings: Sequence[bytes]) -> int:
    """Number of strings that contain at least one byte of 0x80 or above."""
    if isinstance(strings, StrTable):
        return _count_strings_with(strings, _NON_ASCII)
    return sum(1 for s in strings if not s.isascii())


def _count_outside_alphabet(table: StrTable, kind: str) -> int:
    """Number of strings with at least one byte outside the kind's alphabet
    (the alphabet constants of ``lbf.encode``)."""
    from lbf import encode

    outside = np.ones(256, dtype=bool)
    outside[np.frombuffer(encode.STRING_KINDS[kind].alphabet, dtype=np.uint8)] = False
    return _count_strings_with(table, outside)


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------

#: Name of the suffix snapshot file inside the tldextract package.
_SNAPSHOT_FILE = ".tld_set_snapshot"

_EXTRACTORS: dict[bool, Any] = {}


def suffix_snapshot_sha256() -> str:
    """SHA-256 (64 hex digits) of the public-suffix snapshot file bundled with
    the installed tldextract, the only suffix data this module uses."""
    import tldextract

    return sha256_file(Path(tldextract.__file__).resolve().parent / _SNAPSHOT_FILE)


def _extractor(icann_only: bool) -> Any:
    """The per-process extractor for one setting of ``icann_only``."""
    key = bool(icann_only)
    if key not in _EXTRACTORS:
        import tldextract

        _EXTRACTORS[key] = tldextract.TLDExtract(
            suffix_list_urls=(),
            cache_dir=None,
            fallback_to_snapshot=True,
            include_psl_private_domains=not key,
        )
    return _EXTRACTORS[key]


def _grouping_meta(icann_only: bool = False) -> dict[str, Any]:
    import tldextract

    return {
        "tldextract": tldextract.__version__,
        "include_psl_private_domains": not icann_only,
        "suffix_snapshot_sha256": suffix_snapshot_sha256(),
    }


def _grouping_record_problem(grouping: Any) -> str:
    """Empty string if ``grouping`` is a valid ``meta["grouping"]`` record,
    else what is wrong with it."""
    if not isinstance(grouping, Mapping):
        return "missing"
    private = grouping.get("include_psl_private_domains")
    snapshot = grouping.get("suffix_snapshot_sha256")
    if not isinstance(private, bool):
        return "'include_psl_private_domains' must be true or false"
    if not isinstance(snapshot, str) or len(snapshot) != 64 or any(c not in "0123456789abcdef" for c in snapshot):
        return "'suffix_snapshot_sha256' must be 64 lower-case hex digits"
    return ""


def recomputed_group_ids(dataset: "Dataset", list_name: str = "nonkeys") -> np.ndarray:
    """Group ids of one list of a dataset, recomputed from its strings.

    The registrable domain of every string of ``dataset.keys`` or
    ``dataset.nonkeys`` is computed again with :func:`group_labels` (with the
    private-suffix setting recorded in ``meta["grouping"]``) and looked up in
    ``dataset.group_names``. The result must equal the stored id array: this
    is what binds the stored group ids to the strings they label, so that
    "no group id in two pools" means "no registrable domain in two pools".

    Returns:
        ``int64`` ids, equal to ``dataset.key_group`` / ``dataset.nonkey_group``.

    Raises:
        ValueError: the dataset has no group structure, or ``list_name`` is
            not ``"keys"`` or ``"nonkeys"``.
        lbf.EnvironmentMismatch: the dataset was grouped with another suffix
            snapshot than the installed one.
        lbf.DataAssertionError: no valid grouping record; group names that
            are not distinct and ascending; a string whose registrable domain
            is not among the group names; or a stored id that differs from
            the recomputed one.
    """
    if dataset.group_names is None:
        raise ValueError("the dataset has no group structure")
    if list_name not in ("keys", "nonkeys"):
        raise ValueError(f"list_name must be 'keys' or 'nonkeys', got {list_name!r}")
    grouping = dataset.meta.get("grouping") if isinstance(dataset.meta, Mapping) else None
    problem = _grouping_record_problem(grouping)
    if problem:
        raise lbf.DataAssertionError(f"dataset {dataset.name!r}: grouping record: {problem}")
    installed = suffix_snapshot_sha256()
    if grouping["suffix_snapshot_sha256"] != installed:
        raise lbf.EnvironmentMismatch(
            f"dataset {dataset.name!r} was grouped with suffix snapshot "
            f"{grouping['suffix_snapshot_sha256'][:12]}..., the installed one is {installed[:12]}..."
        )
    names = dataset.group_names
    if not _is_strictly_ascending(names):
        raise lbf.DataAssertionError(f"dataset {dataset.name!r}: group names are not distinct and ascending")
    table = dataset.keys if list_name == "keys" else dataset.nonkeys
    stored = dataset.key_group if list_name == "keys" else dataset.nonkey_group
    if stored is None or np.asarray(stored).shape != (len(table),):
        raise lbf.DataAssertionError(f"dataset {dataset.name!r}: {list_name} need one group id per string")
    position = {name: index for index, name in enumerate(names)}  # lookups only
    labels = group_labels(table, icann_only=not grouping["include_psl_private_domains"])
    recomputed = np.fromiter((position.get(label, -1) for label in labels), dtype=np.int64, count=len(labels))
    unknown = int(np.count_nonzero(recomputed < 0))
    if unknown:
        raise lbf.DataAssertionError(
            f"dataset {dataset.name!r}: the registrable domain of {unknown} of {len(table)} {list_name} "
            "is not among the group names"
        )
    differing = int(np.count_nonzero(recomputed != np.asarray(stored)))
    if differing:
        raise lbf.DataAssertionError(
            f"dataset {dataset.name!r}: {differing} of {len(table)} {list_name} carry a group id that is "
            "not the registrable domain of the string"
        )
    return recomputed


def group_labels(strings: Sequence[bytes], *, icann_only: bool = False) -> list[bytes]:
    """Group label (registrable domain) of each canonical string.

    For each string the host is ``url_host(string)``; its registrable domain is
    taken from::

        tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                              fallback_to_snapshot=True,
                              include_psl_private_domains=not icann_only)

    (the bundled snapshot; no network fetch; private suffixes included unless
    ``icann_only``). The label is the registrable domain as UTF-8 bytes. A host
    with no registrable domain (IP literal, no known suffix, a bare public
    suffix, the empty string) is its own group: its label is the host itself.
    A host that cannot be decoded as UTF-8 is decoded as latin-1 for the lookup
    and, if no registrable domain results, labelled by its raw bytes.

    The extractor is created once per process and reused.

    Args:
        strings: canonical URLs or canonical hosts.
        icann_only: use ICANN suffixes only (sensitivity analysis).

    Returns:
        A list of ``len(strings)`` labels.
    """
    extract = _extractor(icann_only).extract_str
    known: dict[bytes, bytes] = {}  # host -> label; lookups only, never iterated
    labels: list[bytes] = []
    for string in strings:
        host = url_host(string)
        label = known.get(host)
        if label is None:
            try:
                text = host.decode("utf-8")
            except UnicodeDecodeError:
                text = host.decode("latin-1")
            registrable = extract(text).top_domain_under_public_suffix
            label = registrable.encode("utf-8") if registrable else host
            known[host] = label
        labels.append(label)
    return labels


def index_groups(*label_lists: Sequence[bytes]) -> tuple[StrTable, list[np.ndarray]]:
    """Map labels to dense group ids shared by several lists.

    Returns:
        ``(names, ids)``: ``names`` holds the distinct labels of all lists in
        ascending byte order; ``ids[j]`` is an ``int64`` array giving, for each
        element of ``label_lists[j]``, the index of its label in ``names``.
    """
    distinct: set[bytes] = set()
    for labels in label_lists:
        distinct.update(labels)
    ordered = sorted(distinct)
    position = {label: index for index, label in enumerate(ordered)}
    ids = [
        np.fromiter((position[label] for label in labels), dtype=np.int64, count=len(labels))
        for labels in label_lists
    ]
    return StrTable.from_list(ordered), ids


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """A key list and a non-key list in canonical form, with groups.

    Invariants (established by :func:`build_dataset`, re-checked per cell by
    :func:`check_cell`):

    * ``keys`` and ``nonkeys`` each hold distinct canonical strings in
      ascending byte order;
    * no string is in both (a string found in both source lists is a key and
      was removed from the non-keys);
    * ``key_group[i]`` / ``nonkey_group[i]`` index ``group_names``.

    Attributes:
        name: dataset name as used in configs, run paths and the ``dataset``
            column.
        kind: string kind, one of ``lbf.STRING_KINDS``.
        keys: the key population K (all keys; a cell uses a subset K_n).
        nonkeys: the non-key population (split into three pools per seed).
        key_group: ``int64[len(keys)]`` group id of each key, or ``None`` when
            ``group_names`` is ``None``.
        nonkey_group: ``int64[len(nonkeys)]`` group id of each non-key. When
            ``group_names`` is ``None`` (no group structure, for example the
            timestamp toy) it is ``arange(len(nonkeys))``.
        group_names: label of each group id, or ``None``.
        extras: further canonical string lists used only as query sets, by
            name (for example ``"w"``, the in-window non-keys of the timestamp
            toy). Each is distinct, sorted and disjoint from ``keys``.
        meta: JSON-serialisable description: sources with their SHA-256,
            counts logged while building (entries read, duplicates removed,
            overlap removed, non-ASCII strings, entries with bytes outside the
            kind's alphabet), grouping parameters and
            :func:`suffix_snapshot_sha256`, and under ``meta["digests"]`` the
            list digests (``StrTable.digest``) and, for a dataset with group
            structure, the digests of the group-name table, of the two
            group-id arrays and of the grouping parameters (so the grouping
            is part of the dataset's identity).
    """

    name: str
    kind: str
    keys: StrTable
    nonkeys: StrTable
    key_group: np.ndarray | None
    nonkey_group: np.ndarray
    group_names: StrTable | None
    extras: Mapping[str, StrTable] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)


def _check_name(name: str, what: str = "dataset name") -> str:
    if not isinstance(name, str) or not name or any(
        not (c.isascii() and (c.isalnum() or c in "_-")) for c in name
    ):
        raise ValueError(f"{what} must be a non-empty string of ASCII letters, digits, '_' or '-': {name!r}")
    return name


def _list_counts(table: StrTable, kind: str, read: int, duplicates: int, overlap: int) -> dict[str, int]:
    """Counts logged for one list (``lbf/interfaces.py`` 4.2, ``counts``)."""
    return {
        "read": int(read),
        "duplicates_removed": int(duplicates),
        "overlap_removed": int(overlap),
        "non_ascii": count_non_ascii(table),
        "outside_alphabet": _count_outside_alphabet(table, kind),
        "empty": int(np.count_nonzero(table.lengths() == 0)),
    }


def _index_digest(ids: np.ndarray) -> str:
    """SHA-256 of an index array as little-endian int64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def _grouping_digest(grouping: Any) -> str:
    """SHA-256 of the grouping parameters (tldextract version, private
    suffixes or not, suffix snapshot hash) as sorted compact JSON."""
    text = json.dumps(grouping, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _group_digests(dataset: Dataset, grouping: Any) -> dict[str, str]:
    """Digests that bind the grouping of a dataset with group structure:
    group names, both id arrays and the grouping parameters."""
    if dataset.group_names is None:
        return {}
    if dataset.key_group is None:
        raise ValueError("a dataset with group names needs key_group")
    return {
        "groups": dataset.group_names.digest(),
        "key_group": _index_digest(dataset.key_group),
        "nonkey_group": _index_digest(dataset.nonkey_group),
        "grouping": _grouping_digest(grouping),
    }


def _standard_meta(dataset: Dataset, grouping: Any = None) -> dict[str, Any]:
    """The fields of ``meta`` that are functions of the lists and of the
    grouping, recomputed from the actual arrays. ``grouping`` is the
    ``meta["grouping"]`` record the dataset is stored with."""
    digests = {"keys": dataset.keys.digest(), "nonkeys": dataset.nonkeys.digest()}
    for extra_name in sorted(dataset.extras):
        digests[f"extra_{extra_name}"] = dataset.extras[extra_name].digest()
    digests.update(_group_digests(dataset, grouping))
    return {
        "schema": DATASET_SCHEMA,
        "name": dataset.name,
        "kind": dataset.kind,
        "n_keys": len(dataset.keys),
        "n_nonkeys": len(dataset.nonkeys),
        "n_groups": 0 if dataset.group_names is None else len(dataset.group_names),
        "extras": {extra_name: len(dataset.extras[extra_name]) for extra_name in sorted(dataset.extras)},
        "digests": digests,
    }


def _with_meta(dataset: Dataset, extra_meta: Mapping[str, Any]) -> Dataset:
    meta = dict(extra_meta)
    meta.update(_standard_meta(dataset, meta.get("grouping")))
    return Dataset(
        name=dataset.name,
        kind=dataset.kind,
        keys=dataset.keys,
        nonkeys=dataset.nonkeys,
        key_group=dataset.key_group,
        nonkey_group=dataset.nonkey_group,
        group_names=dataset.group_names,
        extras=dict(dataset.extras),
        meta=meta,
    )


def build_dataset(
    name: str,
    kind: str,
    raw_keys: Iterable[str | bytes],
    raw_nonkeys: Iterable[str | bytes],
    *,
    grouped: bool = True,
    extras: Mapping[str, Iterable[str | bytes]] | None = None,
    sources: Sequence[Mapping[str, Any]] = (),
) -> Dataset:
    """Build a :class:`Dataset` from raw lists.

    Steps: canonicalise every entry with :func:`canonicalize`; de-duplicate
    each list exactly (:func:`dedup_sorted`); apply the class-overlap rule (a
    canonical string in both lists is a key and leaves the non-keys; the same
    for every extra list); if ``grouped``, compute :func:`group_labels` and
    dense ids over keys, non-keys and extras together. The counts of each step
    go into ``meta``.

    An entry whose canonical form is the empty string is kept like any other
    entry; the number of such strings per list is logged under ``"empty"``.

    Args:
        name: dataset name.
        kind: string kind.
        raw_keys, raw_nonkeys: raw entries.
        grouped: ``False`` gives a dataset without group structure
            (``group_names`` is ``None``).
        extras: further raw lists, by name.
        sources: provenance records copied into ``meta["sources"]``.

    Raises:
        ValueError: unknown kind, or a list is empty after canonicalisation.
    """
    _check_name(name)
    _canonical_function(kind)
    extras = {} if extras is None else extras
    for extra_name in extras:
        _check_name(extra_name, "extra list name")

    canonical_keys = canonicalize_many(raw_keys, kind)
    keys = dedup_sorted(canonical_keys)
    if len(keys) == 0:
        raise ValueError("the key list is empty after canonicalisation")
    key_set = frozenset(keys)  # membership tests only
    counts = {"keys": _list_counts(keys, kind, len(canonical_keys), len(canonical_keys) - len(keys), 0)}
    del canonical_keys

    def other_list(raw: Iterable[str | bytes]) -> tuple[StrTable, int, int, int]:
        canonical = canonicalize_many(raw, kind)
        distinct = set(canonical)
        kept = sorted(distinct - key_set)
        return StrTable.from_list(kept), len(canonical), len(canonical) - len(distinct), len(distinct) - len(kept)

    nonkeys, read, duplicates, overlap = other_list(raw_nonkeys)
    if len(nonkeys) == 0:
        raise ValueError("the non-key list is empty after canonicalisation and the class-overlap rule")
    counts["nonkeys"] = _list_counts(nonkeys, kind, read, duplicates, overlap)

    extra_tables: dict[str, StrTable] = {}
    for extra_name in sorted(extras):
        table, read, duplicates, overlap = other_list(extras[extra_name])
        extra_tables[extra_name] = table
        counts[f"extra_{extra_name}"] = _list_counts(table, kind, read, duplicates, overlap)

    if grouped:
        label_lists = [group_labels(keys), group_labels(nonkeys)]
        label_lists.extend(group_labels(extra_tables[extra_name]) for extra_name in sorted(extra_tables))
        group_names, ids = index_groups(*label_lists)
        key_group, nonkey_group = ids[0], ids[1]
        grouping: dict[str, Any] | None = _grouping_meta()
    else:
        group_names, key_group = None, None
        nonkey_group = np.arange(len(nonkeys), dtype=np.int64)
        grouping = None

    dataset = Dataset(
        name=name,
        kind=kind,
        keys=keys,
        nonkeys=nonkeys,
        key_group=key_group,
        nonkey_group=nonkey_group,
        group_names=group_names,
        extras=extra_tables,
    )
    return _with_meta(
        dataset,
        {"counts": counts, "sources": [dict(source) for source in sources], "grouping": grouping},
    )


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def save_dataset(dataset: Dataset, directory: Path) -> None:
    """Write a dataset directory (format in ``lbf/interfaces.py``):
    ``meta.json``, ``keys.*``, ``nonkeys.*``, ``groups.*``, ``key_group.npy``,
    ``nonkey_group.npy`` and ``extra_<name>.*``. The directory must not exist
    or must be empty.

    The three group files are written only for a dataset with group structure.
    ``meta.json`` is written last, so a directory without it is incomplete.
    The fields of ``meta`` that describe the lists (``schema``, ``name``,
    ``kind``, the counts ``n_*``, ``extras`` and ``digests``) are recomputed
    from the arrays being written. For a dataset with group structure the
    digests cover the group names, both group-id arrays and the
    ``meta["grouping"]`` record, which must be present.

    Raises:
        FileExistsError: the directory exists and is not empty.
        ValueError: the dataset violates its own shape invariants, or has
            group structure but no valid ``meta["grouping"]`` record.
    """
    directory = Path(directory)
    if directory.exists():
        if not directory.is_dir() or any(directory.iterdir()):
            raise FileExistsError(f"{directory} exists and is not an empty directory")
    grouped = dataset.group_names is not None
    if grouped:
        if dataset.key_group is None or dataset.key_group.shape != (len(dataset.keys),):
            raise ValueError("key_group must have one id per key")
        problem = _grouping_record_problem(dataset.meta.get("grouping"))
        if problem:
            raise ValueError(f"a dataset with group structure needs meta['grouping']: {problem}")
    if dataset.nonkey_group.shape != (len(dataset.nonkeys),):
        raise ValueError("nonkey_group must have one id per non-key")
    for extra_name in dataset.extras:
        _check_name(extra_name, "extra list name")
    directory.mkdir(parents=True, exist_ok=True)
    dataset.keys.save(directory / "keys")
    dataset.nonkeys.save(directory / "nonkeys")
    if grouped:
        dataset.group_names.save(directory / "groups")
        _save_npy_atomic(directory / "key_group.npy", np.asarray(dataset.key_group, dtype=np.int64))
        _save_npy_atomic(directory / "nonkey_group.npy", np.asarray(dataset.nonkey_group, dtype=np.int64))
    for extra_name in sorted(dataset.extras):
        dataset.extras[extra_name].save(directory / f"extra_{extra_name}")
    meta = dict(dataset.meta)
    meta.update(_standard_meta(dataset, meta.get("grouping")))
    _write_bytes_atomic(directory / "meta.json", _json_bytes(meta))


def load_dataset(directory: Path, mmap: bool = True) -> Dataset:
    """Read a dataset directory written by :func:`save_dataset` and verify the
    digests recorded in its ``meta.json``: of every string list and, for a
    dataset with group structure, of the group names, of both group-id arrays
    and of the grouping record. The suffix snapshot the groups were computed
    with must be the installed one.

    Raises:
        FileNotFoundError: the directory or a file is missing.
        lbf.FormatError: inconsistent files, a digest mismatch, or a dataset
            with group structure whose grouping record is missing or invalid.
        lbf.EnvironmentMismatch: the dataset was grouped with another suffix
            snapshot than :func:`suffix_snapshot_sha256` of this environment.
    """
    directory = Path(directory)
    meta_path = directory / "meta.json"
    if not directory.is_dir() or not meta_path.exists():
        raise FileNotFoundError(str(meta_path))
    try:
        meta = json.loads(meta_path.read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError) as error:
        raise lbf.FormatError(f"{meta_path}: not valid JSON ({error})") from error
    required = ("schema", "name", "kind", "n_keys", "n_nonkeys", "n_groups", "extras", "digests")
    if not isinstance(meta, dict) or any(key not in meta for key in required):
        raise lbf.FormatError(f"{meta_path}: missing one of the fields {required}")
    if meta["schema"] != DATASET_SCHEMA:
        raise lbf.FormatError(f"{meta_path}: schema {meta['schema']!r}, expected {DATASET_SCHEMA}")
    if meta["kind"] not in lbf.STRING_KINDS:
        raise lbf.FormatError(f"{meta_path}: unknown string kind {meta['kind']!r}")
    if not isinstance(meta["extras"], dict) or not isinstance(meta["digests"], dict):
        raise lbf.FormatError(f"{meta_path}: 'extras' and 'digests' must be objects")

    keys = StrTable.load(directory / "keys", mmap)
    nonkeys = StrTable.load(directory / "nonkeys", mmap)
    extras = {extra_name: StrTable.load(directory / f"extra_{extra_name}", mmap) for extra_name in sorted(meta["extras"])}

    def verify(table: StrTable, label: str, count: Any) -> None:
        if len(table) != count:
            raise lbf.FormatError(f"{directory}: {label} holds {len(table)} strings, meta.json says {count}")
        if meta["digests"].get(label) != table.digest():
            raise lbf.FormatError(f"{directory}: digest of {label} differs from meta.json")

    verify(keys, "keys", meta["n_keys"])
    verify(nonkeys, "nonkeys", meta["n_nonkeys"])
    for extra_name, table in extras.items():
        verify(table, f"extra_{extra_name}", meta["extras"][extra_name])

    groups_present = _table_paths(directory / "groups")[1].exists()
    if groups_present:
        group_names: StrTable | None = StrTable.load(directory / "groups", mmap)
        key_group: np.ndarray | None = _load_index_array(directory / "key_group.npy", mmap, "key_group")
        nonkey_group = _load_index_array(directory / "nonkey_group.npy", mmap, "nonkey_group")
        n_groups = len(group_names)
        if n_groups != meta["n_groups"]:
            raise lbf.FormatError(f"{directory}: {n_groups} group names, meta.json says {meta['n_groups']}")
        for ids, table, label in ((key_group, keys, "key_group"), (nonkey_group, nonkeys, "nonkey_group")):
            if ids.shape != (len(table),):
                raise lbf.FormatError(f"{directory}: {label} has {ids.shape[0]} ids for {len(table)} strings")
            if ids.shape[0] and (int(ids.min()) < 0 or int(ids.max()) >= n_groups):
                raise lbf.FormatError(f"{directory}: {label} holds an id outside the group names")
        grouping = meta.get("grouping")
        problem = _grouping_record_problem(grouping)
        if problem:
            raise lbf.FormatError(f"{directory}: grouping record in meta.json: {problem}")
        recorded = {
            "groups": group_names.digest(),
            "key_group": _index_digest(key_group),
            "nonkey_group": _index_digest(nonkey_group),
            "grouping": _grouping_digest(grouping),
        }
        for label, value in recorded.items():
            if meta["digests"].get(label) != value:
                raise lbf.FormatError(f"{directory}: digest of {label} differs from meta.json")
        installed = suffix_snapshot_sha256()
        if grouping["suffix_snapshot_sha256"] != installed:
            raise lbf.EnvironmentMismatch(
                f"{directory}: grouped with suffix snapshot {grouping['suffix_snapshot_sha256'][:12]}..., "
                f"the installed tldextract bundles {installed[:12]}...; rebuild the dataset or "
                "install the tldextract version it was built with"
            )
    else:
        if meta["n_groups"] != 0:
            raise lbf.FormatError(f"{directory}: meta.json lists groups but the group files are missing")
        for label in ("groups", "key_group", "nonkey_group", "grouping"):
            if label in meta["digests"]:
                raise lbf.FormatError(f"{directory}: meta.json has a digest of {label} but the group files are missing")
        group_names, key_group = None, None
        nonkey_group = np.arange(len(nonkeys), dtype=np.int64)
    return Dataset(
        name=meta["name"],
        kind=meta["kind"],
        keys=keys,
        nonkeys=nonkeys,
        key_group=key_group,
        nonkey_group=nonkey_group,
        group_names=group_names,
        extras=extras,
        meta=meta,
    )


def swap_roles(dataset: Dataset, name: str) -> Dataset:
    """The dataset with keys and non-keys exchanged (extras dropped), under a
    new name. Used for the roles-swapped host corpus.

    The exchange is made on the stored lists. A string that was in both source
    lists is a key of ``dataset`` and therefore a non-key of the result; a
    dataset in which such strings are keys again must be built from the source
    lists with :func:`build_dataset`.
    """
    _check_name(name)
    grouped = dataset.group_names is not None
    swapped = Dataset(
        name=name,
        kind=dataset.kind,
        keys=dataset.nonkeys,
        nonkeys=dataset.keys,
        key_group=dataset.nonkey_group if grouped else None,
        nonkey_group=dataset.key_group if grouped else np.arange(len(dataset.keys), dtype=np.int64),
        group_names=dataset.group_names,
        extras={},
    )
    old_counts = dict(dataset.meta.get("counts", {}))
    counts = {}
    if "nonkeys" in old_counts:
        counts["keys"] = old_counts["nonkeys"]
    if "keys" in old_counts:
        counts["nonkeys"] = old_counts["keys"]
    return _with_meta(
        swapped,
        {
            "counts": counts,
            "sources": list(dataset.meta.get("sources", [])),
            "grouping": dataset.meta.get("grouping"),
            "derived": {"operation": "swap_roles", "from": dataset.name},
        },
    )


def random_half(strings: StrTable, seed: int, name: str, kind: str) -> Dataset:
    """Nothing-learnable control: a seeded random half of one
    list is the key population, the other half the non-keys.

    ``numpy.random.Generator(PCG64(seed)).permutation(len(strings))`` is drawn;
    the first ``len(strings) // 2`` positions are keys. Groups are computed as
    in :func:`build_dataset`.

    Raises:
        ValueError: ``strings`` is not distinct and sorted, or has fewer than 2
            elements.
    """
    _check_name(name)
    _canonical_function(kind)
    strings = _as_table(strings)
    total = len(strings)
    if total < 2:
        raise ValueError("random_half needs at least 2 strings")
    if not _is_strictly_ascending(strings):
        raise ValueError("random_half needs distinct strings in ascending byte order")
    permutation = _rng(seed).permutation(total).astype(np.int64, copy=False)
    half = total // 2
    key_index = np.sort(permutation[:half])
    nonkey_index = np.sort(permutation[half:])
    group_names, (ids,) = index_groups(group_labels(strings))
    keys = strings.take(key_index)
    nonkeys = strings.take(nonkey_index)
    dataset = Dataset(
        name=name,
        kind=kind,
        keys=keys,
        nonkeys=nonkeys,
        key_group=ids[key_index],
        nonkey_group=ids[nonkey_index],
        group_names=group_names,
        extras={},
    )
    return _with_meta(
        dataset,
        {
            "counts": {
                "keys": _list_counts(keys, kind, len(keys), 0, 0),
                "nonkeys": _list_counts(nonkeys, kind, len(nonkeys), 0, 0),
            },
            "sources": [{"list_digest": strings.digest(), "n": total}],
            "grouping": _grouping_meta(),
            "derived": {"operation": "random_half", "seed": _check_seed(seed)},
        },
    )


# -- synthetic hostnames ------------------------------------------------------

_SYN_LETTERS = b"abcdefghijklmnopqrstuvwxyz"
_SYN_DIGITS = b"0123456789"
#: Suffixes of the bundled snapshot used by the synthetic generator: ICANN
#: suffixes, then suffixes of the private section.
_SYN_ICANN = (b"com", b"net", b"org", b"info", b"de", b"co.uk", b"com.br", b"io")
_SYN_PRIVATE = (b"blogspot.com", b"github.io", b"duckdns.org", b"herokuapp.com", b"web.app")
_SYN_SUFFIXLESS = (b"lan", b"corp-intranet", b"localhost")


class _Uniforms:
    """Uniform draws in ``[0, 1)`` taken block-wise from one generator."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._block: list[float] = []
        self._next = 0

    def u(self) -> float:
        if self._next >= len(self._block):
            self._block = self._rng.random(8192).tolist()
            self._next = 0
        value = self._block[self._next]
        self._next += 1
        return value

    def below(self, k: int) -> int:
        """Uniform integer in ``[0, k)``."""
        return min(int(self.u() * k), k - 1)


def _syn_label(draw: _Uniforms, style: int) -> bytes:
    """One DNS label. Style 0: short, almost all letters. Style 1: longer,
    with many digits and inner hyphens."""
    if style == 0:
        length, p_digit, p_hyphen = 3 + draw.below(8), 0.04, 0.0
    else:
        length, p_digit, p_hyphen = 5 + draw.below(12), 0.35, 0.08
    out = bytearray()
    for position in range(length):
        u = draw.u()
        if u < p_hyphen and 0 < position < length - 1 and out[-1] != 0x2D:
            out.append(0x2D)
        elif u < p_hyphen + p_digit:
            out.append(_SYN_DIGITS[draw.below(10)])
        else:
            out.append(_SYN_LETTERS[draw.below(26)])
    return bytes(out)


def _syn_hosts(draw: _Uniforms, count: int, style: int | None, used: set[bytes]) -> list[bytes]:
    """``count`` new distinct canonical hosts, none of them in ``used`` (which
    is updated). ``style`` is 0 or 1, or ``None`` for a per-domain mixture."""
    if count == 0:
        return []
    n_domains = max(4, count // 3)
    domains: list[tuple[bytes, int]] = []
    for _ in range(n_domains):
        domain_style = draw.below(2) if style is None else style
        if draw.u() < 0.2:
            suffix = _SYN_PRIVATE[draw.below(len(_SYN_PRIVATE))]
        else:
            suffix = _SYN_ICANN[draw.below(len(_SYN_ICANN))]
        domains.append((_syn_label(draw, domain_style) + b"." + suffix, domain_style))
    # Skewed domain weights: weight of domain i proportional to 1 / (i + 16).
    cumulative = np.cumsum(1.0 / (np.arange(n_domains) + 16.0))
    cumulative /= cumulative[-1]
    hosts: list[bytes] = []
    while len(hosts) < count:
        u = draw.u()
        if u < 0.01:
            host = b"%d.%d.%d.%d" % (1 + draw.below(223), draw.below(256), draw.below(256), 1 + draw.below(254))
        elif u < 0.02:
            host_style = draw.below(2) if style is None else style
            tail = _SYN_SUFFIXLESS[draw.below(len(_SYN_SUFFIXLESS))]
            host = _syn_label(draw, host_style) + (b"." + tail if draw.u() < 0.5 else b"")
        else:
            index = min(int(np.searchsorted(cumulative, draw.u(), side="right")), n_domains - 1)
            domain, domain_style = domains[index]
            v = draw.u()
            if v < 0.25:
                host = domain
            elif v < 0.85:
                host = _syn_label(draw, domain_style) + b"." + domain
            else:
                host = _syn_label(draw, domain_style) + b"." + _syn_label(draw, domain_style) + b"." + domain
        if host in used or canonical_host(host) != host:
            continue
        used.add(host)
        hosts.append(host)
    return hosts


def make_synthetic_hosts(
    seed: int,
    n_keys: int,
    n_nonkeys: int,
    *,
    learnable: bool = True,
) -> tuple[list[bytes], list[bytes]]:
    """Synthetic hostname lists for tests, the smoke of the grouped path and
    nothing else. Generated in code; nothing is derived from any data file.

    Contract: deterministic in ``seed``; the two lists are disjoint and each
    is distinct after :func:`canonical_host`; hosts lie under suffixes of the
    bundled suffix snapshot, both ICANN and private, plus a few IP literals and
    suffix-less names; group sizes are skewed (some groups with hundreds of
    hosts when the lists are large enough, many singletons); with
    ``learnable`` the two classes differ in their character statistics, and
    without it they are drawn from one distribution.

    Returns:
        ``(raw_keys, raw_nonkeys)`` with exactly ``n_keys`` and ``n_nonkeys``
        entries.
    """
    for value, label in ((n_keys, "n_keys"), (n_nonkeys, "n_nonkeys")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{label} must be a non-negative integer")
    rng = _rng(seed)
    draw = _Uniforms(rng)
    used: set[bytes] = set()  # membership tests only
    if learnable:
        keys = _syn_hosts(draw, int(n_keys), 1, used)
        nonkeys = _syn_hosts(draw, int(n_nonkeys), 0, used)
        return keys, nonkeys
    pool = _syn_hosts(draw, int(n_keys) + int(n_nonkeys), None, used)
    order = rng.permutation(len(pool))
    return [pool[i] for i in order[:n_keys]], [pool[i] for i in order[n_keys:]]


# -- config dataset block -------------------------------------------------------

_DATASET_FIELDS = {
    "stored": ("name", "path"),
    "random_half": ("name", "path", "string_kind", "data_seed"),
    "timestamps": ("name", "data_seed", "n_keys", "n_nonkeys", "n_w"),
    "synthetic_hosts": ("name", "data_seed", "n_keys", "n_nonkeys", "learnable"),
}
_GENERATED_KINDS = ("random_half", "timestamps", "synthetic_hosts")


def _check_dataset_spec(spec: Mapping[str, Any]) -> str:
    if not isinstance(spec, Mapping) or "kind" not in spec:
        raise lbf.FormatError("dataset block: missing field 'kind'")
    kind = spec["kind"]
    if not isinstance(kind, str) or kind not in _DATASET_FIELDS:
        raise lbf.FormatError(f"dataset block: unknown kind {kind!r}; expected one of {sorted(_DATASET_FIELDS)}")
    fields = _DATASET_FIELDS[kind]
    for name in fields:
        if name not in spec:
            raise lbf.FormatError(f"dataset block of kind {kind!r}: missing field {name!r}")
    unknown = sorted(set(spec) - set(fields) - {"kind"})
    if unknown:
        raise lbf.FormatError(f"dataset block of kind {kind!r}: unknown fields {unknown}")
    if kind in _GENERATED_KINDS:
        data_seed = spec["data_seed"]
        if data_seed != "run" and (isinstance(data_seed, bool) or not isinstance(data_seed, int)):
            raise lbf.FormatError("dataset block: 'data_seed' must be an integer or the string \"run\"")
    return kind


def check_dataset_spec(spec: Mapping[str, Any]) -> str:
    """Validate the ``dataset`` block of a config without reading any data:
    the kind and its exact field set, the dataset name, the form of
    ``data_seed`` and, where the kind has one, that ``path`` is relative to
    the data directory.

    Returns:
        The kind.

    Raises:
        lbf.FormatError: naming the first invalid field.
    """
    kind = _check_dataset_spec(spec)
    try:
        _check_name(spec["name"])
    except (ValueError, TypeError) as error:
        raise lbf.FormatError(f"dataset block: {error}") from error
    if "path" in spec:
        _relative_path(Path("."), spec["path"])
    return kind


def _data_seed(spec: Mapping[str, Any], run_seed: int) -> int:
    if spec["data_seed"] == "run":
        return derive_seed(run_seed, "data")
    return _check_seed(spec["data_seed"])


def _relative_path(data_dir: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative:
        raise lbf.FormatError("dataset block: 'path' must be a non-empty string")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise lbf.FormatError(f"dataset block: 'path' must be relative to the data directory: {relative!r}")
    return Path(data_dir) / path


def get_dataset(spec: Mapping[str, Any], run_seed: int, data_dir: Path) -> Dataset:
    """Resolve the ``dataset`` block of a config (schema in ``lbf/interfaces.py``).

    ``spec["kind"]`` is one of:

    * ``"stored"``: ``load_dataset(data_dir / spec["path"])``;
    * ``"random_half"``: :func:`random_half` of the string list stored at
      ``data_dir / spec["path"]`` (a ``StrTable`` stem);
    * ``"timestamps"``: ``lbf.synth_timestamps.generate`` wrapped as an
      ungrouped dataset with the extra list ``"w"``;
    * ``"synthetic_hosts"``: :func:`make_synthetic_hosts` passed through
      :func:`build_dataset`.

    For the generated kinds ``spec["data_seed"]`` is an integer, or the string
    ``"run"`` meaning ``derive_seed(run_seed, "data")``.

    A stored dataset whose recorded name differs from ``spec["name"]`` is
    rejected, because the name selects run paths and the ``dataset`` column.

    Raises:
        lbf.FormatError: unknown kind or missing field.
    """
    kind = _check_dataset_spec(spec)
    name = spec["name"]
    try:
        _check_name(name)
    except ValueError as error:
        raise lbf.FormatError(f"dataset block: {error}") from error

    if kind == "stored":
        dataset = load_dataset(_relative_path(data_dir, spec["path"]))
        if dataset.name != name:
            raise lbf.FormatError(
                f"dataset block names {name!r} but the stored dataset at {spec['path']!r} is {dataset.name!r}"
            )
        return dataset

    seed = _data_seed(spec, run_seed)
    if kind == "random_half":
        if spec["string_kind"] not in lbf.STRING_KINDS:
            raise lbf.FormatError(f"dataset block: unknown string_kind {spec['string_kind']!r}")
        strings = StrTable.load(_relative_path(data_dir, spec["path"]))
        return random_half(strings, seed, name, spec["string_kind"])

    for size in ("n_keys", "n_nonkeys") + (("n_w",) if kind == "timestamps" else ()):
        if isinstance(spec[size], bool) or not isinstance(spec[size], int) or spec[size] < 0:
            raise lbf.FormatError(f"dataset block: {size!r} must be a non-negative integer")

    if kind == "timestamps":
        from lbf import synth_timestamps

        drawn = synth_timestamps.generate(seed, spec["n_keys"], spec["n_nonkeys"], spec["n_w"])
        return build_dataset(
            name,
            lbf.KIND_TIMESTAMP,
            synth_timestamps.format_timestamps(drawn.keys),
            synth_timestamps.format_timestamps(drawn.nonkeys),
            grouped=False,
            extras={"w": synth_timestamps.format_timestamps(drawn.w)},
            sources=[{
                "generator": "lbf.synth_timestamps.generate",
                "seed": seed,
                "n_keys": spec["n_keys"],
                "n_nonkeys": spec["n_nonkeys"],
                "n_w": spec["n_w"],
                "digest": synth_timestamps.digest(drawn),
            }],
        )

    if not isinstance(spec["learnable"], bool):
        raise lbf.FormatError("dataset block: 'learnable' must be a boolean")
    raw_keys, raw_nonkeys = make_synthetic_hosts(seed, spec["n_keys"], spec["n_nonkeys"], learnable=spec["learnable"])
    return build_dataset(
        name,
        lbf.KIND_HOST,
        raw_keys,
        raw_nonkeys,
        sources=[{
            "generator": "lbf.data.make_synthetic_hosts",
            "seed": seed,
            "n_keys": spec["n_keys"],
            "n_nonkeys": spec["n_nonkeys"],
            "learnable": spec["learnable"],
        }],
    )


def dataset_is_seed_dependent(spec: Mapping[str, Any]) -> bool:
    """True iff :func:`get_dataset` returns different data for different run
    seeds (a generated kind with ``data_seed == "run"``)."""
    kind = _check_dataset_spec(spec)
    return kind in _GENERATED_KINDS and spec["data_seed"] == "run"


# ---------------------------------------------------------------------------
# Raw-source readers (used by scripts/build_d1.py and scripts/fetch_d3.py)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes, 64 lower-case hex digits."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json_list(path: Path) -> list[str]:
    """Read a JSON file whose top-level value is a list of strings.

    Raises:
        lbf.FormatError: the top-level value is not a list of strings.
    """
    with open(path, "rb") as handle:
        try:
            value = json.loads(handle.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            raise lbf.FormatError(f"{path}: not valid UTF-8 JSON ({error})") from error
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise lbf.FormatError(f"{path}: the top-level value is not a list of strings")
    return value


def _open_binary(path: Path):
    path = Path(path)
    return gzip.open(path, "rb") if path.name.endswith(".gz") else open(path, "rb")


def read_lines(path: Path) -> list[bytes]:
    """Read a text file of one entry per line as bytes: lines are split on
    ``\\n``, surrounding ASCII whitespace is stripped, empty lines dropped.
    ``.gz`` files are decompressed."""
    with _open_binary(path) as handle:
        data = handle.read()
    return [line for line in (raw.strip() for raw in data.split(b"\n")) if line]


def read_origin_hosts(path: Path, column: str = "origin") -> list[bytes]:
    """Read a (possibly gzip-compressed) CSV with a header row and return the
    hostname of each value in ``column``: the scheme (``http://`` or
    ``https://``) and any ``:port`` are removed.

    Rows are returned in file order, one host per data row, as UTF-8 bytes;
    nothing else is changed (canonical forms are applied by the builders).

    Raises:
        lbf.FormatError: the column is missing.
    """
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    hosts: list[bytes] = []
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            raise lbf.FormatError(f"{path}: empty file, no header row") from None
        if column not in header:
            raise lbf.FormatError(f"{path}: no column {column!r} in the header {header}")
        index = header.index(column)
        for row in reader:
            if not row:
                continue
            if len(row) <= index:
                raise lbf.FormatError(f"{path}: line {reader.line_num} has no column {column!r}")
            value = row[index].encode("utf-8")
            for scheme in _SCHEMES:
                if value.startswith(scheme):
                    value = value[len(scheme):]
                    break
            hosts.append(_strip_port(value))
    return hosts


# ---------------------------------------------------------------------------
# Splits and key subsets
# ---------------------------------------------------------------------------

#: Size strata in which groups are dealt, largest first, as inclusive
#: (low, high) item counts; ``None`` means no upper limit.
GROUP_STRATA = ((1000, None), (100, 999), (10, 99), (2, 9), (1, 1))

#: Train / validation / test target shares as integer weights (40% / 20% / 40%).
SPLIT_WEIGHTS = (2, 1, 2)

#: Allowed deviation of each pool's share from its target, in share points.
SPLIT_TOLERANCE = 0.01

SPLIT_GROUPED = "grouped"   # deal registrable-domain groups (headline)
SPLIT_ITEM = "item"         # every item is its own group (timestamps; random-split retrain)
SPLIT_TYPES = (SPLIT_GROUPED, SPLIT_ITEM)

_POOL_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class Split:
    """The non-key pools and the key permutation of one (dataset, seed).

    Attributes:
        seed: the run seed.
        split_type: ``"grouped"`` or ``"item"``.
        train_idx, val_idx, test_idx: ``int64`` index arrays into
            ``dataset.nonkeys``, each sorted ascending; together a partition of
            ``range(len(dataset.nonkeys))``.
        key_perm: ``int64`` permutation of ``range(len(dataset.keys))``. The
            key set of size n is ``dataset.keys.take(key_perm[:n])``, so key
            sets are nested; the pools are the same for every n.
        stats: JSON-serialisable record: ``n_train``, ``n_val``,
            ``n_test``, ``groups_train``, ``groups_val``, ``groups_test``,
            ``val_top_group_share``, ``test_top_group_share`` (largest group's
            share of the pool's items), ``groups_disjoint`` (``True`` after
            the pairwise group-disjointness assertion on the stored ids
            passed; ``None`` for an item split) and ``labels_disjoint``
            (``True`` after the stored ids were found equal to the ids
            recomputed from the strings and the pools were found pairwise
            disjoint by recomputed registrable domain; ``None`` for an item
            split).
    """

    seed: int
    split_type: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    key_perm: np.ndarray
    stats: Mapping[str, Any]


def _integer_array(values: np.ndarray, what: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{what} must be a 1-D integer array")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{what} must be an integer array, found {array.dtype}")
    return array.astype(np.int64, copy=False)


def _strata_orders(sizes: np.ndarray, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """For each stratum of :data:`GROUP_STRATA` in order: the positions (into
    ``sizes``, which is in ascending group-id order) of its groups, permuted
    with one ``rng.permutation`` call per stratum (also for an empty one)."""
    for low, high in GROUP_STRATA:
        in_stratum = sizes >= low
        if high is not None:
            in_stratum &= sizes <= high
        members = np.flatnonzero(in_stratum)
        yield members[rng.permutation(members.shape[0])]


def _pools_share_a_value(arrays: Sequence[np.ndarray]) -> bool:
    for a in range(len(arrays)):
        for b in range(a + 1, len(arrays)):
            if np.intersect1d(arrays[a], arrays[b]).shape[0]:
                return True
    return False


def deal_groups(
    group_of_item: np.ndarray,
    seed: int,
    weights: tuple[int, int, int] = SPLIT_WEIGHTS,
    tolerance: float = SPLIT_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Size-balanced seeded split of items into three pools by group.

    Algorithm: groups are dealt stratum by stratum in the order of
    :data:`GROUP_STRATA`. Inside a stratum the groups, taken in ascending
    group-id order, are permuted with ``rng.permutation``. Each group goes
    whole to the pool whose fill ratio (items so far divided by the pool's
    target ``N * weights_p / sum(weights)``) is lowest. Ratios are compared
    exactly, by integer cross-multiplication: pool a is below pool b iff
    ``items_a * weights_b < items_b * weights_a``. Among tied pools one is
    chosen with
    ``rng.integers(number_of_tied_pools)`` (drawn only when there is a tie;
    tied pools are listed in the order train, validation, test).
    ``rng = numpy.random.Generator(numpy.random.PCG64(seed))`` is used for
    nothing else.

    Order of the draws: for each stratum in turn, one ``rng.permutation(g)``
    with g the number of groups in the stratum (drawn for an empty stratum
    too), then the tie draws of that stratum's groups in dealing order.

    Args:
        group_of_item: ``int64[N]`` group id of each item (any integers).
        seed: integer seed (the caller passes ``derive_seed(run_seed, "split")``).
        weights: integer target weights of the three pools.
        tolerance: maximum allowed ``|pool share - target share|``.

    Returns:
        ``(train_idx, val_idx, test_idx)``, ``int64`` arrays sorted ascending.

    Raises:
        lbf.DataAssertionError: a pool misses its target share by more than
            ``tolerance``, or a group id ends up in two pools.
        ValueError: ``N == 0`` or a weight is not positive.
    """
    groups = _integer_array(group_of_item, "group_of_item")
    total = groups.shape[0]
    if total == 0:
        raise ValueError("cannot split an empty list")
    if len(weights) != 3:
        raise ValueError("weights must have three entries")
    for weight in weights:
        if isinstance(weight, bool) or not isinstance(weight, (int, np.integer)) or weight <= 0:
            raise ValueError(f"weights must be positive integers, got {weights!r}")
    w0, w1, w2 = (int(weight) for weight in weights)
    # Fill ratios items_p / w_p on the common denominator w0 * w1 * w2.
    f0, f1, f2 = w1 * w2, w0 * w2, w0 * w1

    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    rng = _rng(seed)
    pool_of_group = np.full(sizes.shape[0], -1, dtype=np.int8)
    items = [0, 0, 0]
    for order in _strata_orders(sizes, rng):
        order_list = order.tolist()
        size_list = sizes[order].tolist()
        chosen = [0] * len(order_list)
        for j, size in enumerate(size_list):
            a0, a1, a2 = items[0] * f0, items[1] * f1, items[2] * f2
            lowest = min(a0, a1, a2)
            tied = [pool for pool, fill in enumerate((a0, a1, a2)) if fill == lowest]
            pool = tied[0] if len(tied) == 1 else tied[int(rng.integers(len(tied)))]
            chosen[j] = pool
            items[pool] += size
        pool_of_group[order] = chosen
    if bool(np.any(pool_of_group < 0)):
        raise lbf.DataAssertionError("a group was not dealt to any pool")

    pool_of_item = pool_of_group[inverse.reshape(-1)]
    pools = tuple(np.flatnonzero(pool_of_item == pool).astype(np.int64) for pool in range(3))

    weight_sum = w0 + w1 + w2
    for name, index, weight in zip(_POOL_NAMES, pools, (w0, w1, w2)):
        share, target = index.shape[0] / total, weight / weight_sum
        if abs(share - target) > tolerance:
            raise lbf.DataAssertionError(
                f"pool {name!r} holds a share of {share:.4f} of the items; target {target:.4f}, "
                f"allowed deviation {tolerance}"
            )
    if _pools_share_a_value([np.unique(groups[index]) for index in pools]):
        raise lbf.DataAssertionError("a group id ended up in two pools")
    return pools


def key_permutation(n_keys: int, seed: int) -> np.ndarray:
    """``numpy.random.Generator(PCG64(seed)).permutation(n_keys)`` as ``int64``
    (the caller passes ``derive_seed(run_seed, "keys")``)."""
    if isinstance(n_keys, bool) or not isinstance(n_keys, (int, np.integer)) or n_keys < 0:
        raise ValueError("n_keys must be a non-negative integer")
    return _rng(seed).permutation(int(n_keys)).astype(np.int64, copy=False)


def _pool_group_stats(group_ids: np.ndarray) -> tuple[int, float]:
    """Number of groups in a pool and the largest group's share of its items."""
    if group_ids.shape[0] == 0:
        return 0, 0.0
    _, counts = np.unique(group_ids, return_counts=True)
    return int(counts.shape[0]), float(int(counts.max()) / group_ids.shape[0])


def make_split(dataset: Dataset, run_seed: int, split_type: str = SPLIT_GROUPED) -> Split:
    """Build the :class:`Split` of one (dataset, seed).

    ``"grouped"`` deals ``dataset.nonkey_group``; ``"item"`` deals
    ``arange(len(nonkeys))``. A dataset without group structure accepts only
    ``"item"``. For a grouped split the group ids of the non-keys are first
    recomputed from the strings (:func:`recomputed_group_ids`) and must equal
    the stored ones; the three pools are then asserted pairwise disjoint both
    by stored group id and by recomputed registrable domain, and the results
    are recorded in ``stats`` (``groups_disjoint``, ``labels_disjoint``).

    The group counts and largest-group shares in ``stats`` are computed from
    ``dataset.nonkey_group`` for both split types (for a dataset without group
    structure every item is its own group).

    Raises:
        ValueError: unknown split type, or ``"grouped"`` for an ungrouped
            dataset.
        lbf.DataAssertionError: as :func:`deal_groups` and, for a grouped
            split, as :func:`recomputed_group_ids`.
        lbf.EnvironmentMismatch: as :func:`recomputed_group_ids`.
    """
    if split_type not in SPLIT_TYPES:
        raise ValueError(f"unknown split type {split_type!r}; expected one of {SPLIT_TYPES}")
    if split_type == SPLIT_GROUPED and dataset.group_names is None:
        raise ValueError("a dataset without group structure accepts only the 'item' split")
    run_seed = _check_seed(run_seed)
    nonkey_group = np.asarray(dataset.nonkey_group)
    n_nonkeys = len(dataset.nonkeys)
    if nonkey_group.shape != (n_nonkeys,):
        raise lbf.DataAssertionError("nonkey_group must have one id per non-key")
    recomputed = recomputed_group_ids(dataset, "nonkeys") if split_type == SPLIT_GROUPED else None
    dealt = nonkey_group if split_type == SPLIT_GROUPED else np.arange(n_nonkeys, dtype=np.int64)
    pools = deal_groups(dealt, derive_seed(run_seed, "split"))

    pool_groups = [nonkey_group[index] for index in pools]
    groups_disjoint: bool | None = None
    labels_disjoint: bool | None = None
    if split_type == SPLIT_GROUPED:
        if _pools_share_a_value([np.unique(ids) for ids in pool_groups]):
            raise lbf.DataAssertionError("a group id is in two non-key pools")
        groups_disjoint = True
        # The same statement on the domains recomputed from the strings.
        if _pools_share_a_value([np.unique(recomputed[index]) for index in pools]):
            raise lbf.DataAssertionError("a registrable domain is in two non-key pools")
        labels_disjoint = True
    stats: dict[str, Any] = {}
    for name, index in zip(_POOL_NAMES, pools):
        stats[f"n_{name}"] = int(index.shape[0])
    shares = {}
    for name, ids in zip(_POOL_NAMES, pool_groups):
        stats[f"groups_{name}"], shares[name] = _pool_group_stats(ids)
    stats["val_top_group_share"] = shares["val"]
    stats["test_top_group_share"] = shares["test"]
    stats["groups_disjoint"] = groups_disjoint
    stats["labels_disjoint"] = labels_disjoint
    return Split(
        seed=run_seed,
        split_type=split_type,
        train_idx=pools[0],
        val_idx=pools[1],
        test_idx=pools[2],
        key_perm=key_permutation(len(dataset.keys), derive_seed(run_seed, "keys")),
        stats=stats,
    )


_SPLIT_ARRAYS = ("train_idx", "val_idx", "test_idx", "key_perm")
_SPLIT_STATS = (
    "n_train", "n_val", "n_test", "groups_train", "groups_val", "groups_test",
    "val_top_group_share", "test_top_group_share", "groups_disjoint", "labels_disjoint",
)


def save_split(split: Split, directory: Path) -> None:
    """Write ``train_idx.npy``, ``val_idx.npy``, ``test_idx.npy``,
    ``key_perm.npy`` and ``split.json`` (seed, type, stats) into ``directory``.

    ``split.json`` is written last, so a directory without it is incomplete.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in _SPLIT_ARRAYS:
        _save_npy_atomic(directory / f"{name}.npy", np.asarray(getattr(split, name), dtype=np.int64))
    record = {"schema": 1, "seed": int(split.seed), "type": split.split_type, "stats": dict(split.stats)}
    _write_bytes_atomic(directory / "split.json", _json_bytes(record))


def load_split(directory: Path, mmap: bool = True) -> Split:
    """Read a split written by :func:`save_split`.

    Raises:
        FileNotFoundError, lbf.FormatError.
    """
    directory = Path(directory)
    record_path = directory / "split.json"
    if not directory.is_dir() or not record_path.exists():
        raise FileNotFoundError(str(record_path))
    try:
        record = json.loads(record_path.read_text(encoding="ascii"))
    except (ValueError, UnicodeDecodeError) as error:
        raise lbf.FormatError(f"{record_path}: not valid JSON ({error})") from error
    if not isinstance(record, dict) or any(key not in record for key in ("seed", "type", "stats")):
        raise lbf.FormatError(f"{record_path}: missing 'seed', 'type' or 'stats'")
    if record["type"] not in SPLIT_TYPES:
        raise lbf.FormatError(f"{record_path}: unknown split type {record['type']!r}")
    stats = record["stats"]
    if not isinstance(stats, dict) or any(key not in stats for key in _SPLIT_STATS):
        raise lbf.FormatError(f"{record_path}: 'stats' lacks one of {_SPLIT_STATS}")
    arrays = {name: _load_index_array(directory / f"{name}.npy", mmap, name) for name in _SPLIT_ARRAYS}
    for name, pool in zip(_POOL_NAMES, _SPLIT_ARRAYS[:3]):
        if arrays[pool].shape[0] != stats[f"n_{name}"]:
            raise lbf.FormatError(f"{directory}: {pool} has {arrays[pool].shape[0]} items, split.json says {stats[f'n_{name}']}")
    return Split(
        seed=int(record["seed"]),
        split_type=record["type"],
        train_idx=arrays["train_idx"],
        val_idx=arrays["val_idx"],
        test_idx=arrays["test_idx"],
        key_perm=arrays["key_perm"],
        stats=stats,
    )


def resolve_key_count(n: int | str, dataset: Dataset) -> int:
    """Resolve a key-grid entry: the string ``"all"`` is ``len(dataset.keys)``;
    an integer is returned unchanged.

    Raises:
        lbf.DataAssertionError: ``n > len(dataset.keys)`` or ``n < 1``.
    """
    total = len(dataset.keys)
    if isinstance(n, str):
        if n != "all":
            raise ValueError(f"a key count is an integer or the string \"all\", got {n!r}")
        return total
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"a key count is an integer or the string \"all\", got {type(n).__name__}")
    if n < 1 or n > total:
        raise lbf.DataAssertionError(f"key count {n} outside [1, {total}] for dataset {dataset.name!r}")
    return int(n)


def key_subset(split: Split, n: int) -> np.ndarray:
    """Indices (into ``dataset.keys``) of the key set K_n: ``key_perm[:n]``,
    in permutation order (``int64[n]``).

    Raises:
        lbf.DataAssertionError: ``n < 1`` or ``n > len(key_perm)``.
    """
    total = int(split.key_perm.shape[0])
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    if n < 1 or n > total:
        raise lbf.DataAssertionError(f"key count {n} outside [1, {total}]")
    return np.array(split.key_perm[:int(n)], dtype=np.int64)


def uninserted_indices(split: Split, n: int, size: int) -> np.ndarray:
    """Indices of the fixed sample of key-source strings outside K_n (the
    "pass rate on un-inserted key-source strings").

    Definition: ``key_perm[max(n, K - size):]`` with ``K = len(key_perm)``:
    the last ``size`` keys of the seed's permutation that are not in K_n. For
    every n up to ``K - size`` this is the same ``size`` strings; above that
    it is all of ``K \\ K_n``; it is empty when ``n == K``.

    Returns:
        ``int64`` index array (possibly empty), disjoint from
        ``key_subset(split, n)``.

    Raises:
        ValueError: ``size < 1`` or ``n`` outside ``[1, K]``.
    """
    total = int(split.key_perm.shape[0])
    for value, label in ((n, "n"), (size, "size")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
    if size < 1:
        raise ValueError("size must be at least 1")
    if n < 1 or n > total:
        raise ValueError(f"n = {n} outside [1, {total}]")
    return np.array(split.key_perm[max(int(n), total - int(size)):], dtype=np.int64)


def sample_indices(n_population: int, size: int, seed: int) -> np.ndarray:
    """A uniform sample without replacement of ``size`` indices out of
    ``range(n_population)``, sorted ascending (``int64``):
    ``numpy.sort(Generator(PCG64(seed)).choice(n_population, size,
    replace=False))``.

    Raises:
        lbf.DataAssertionError: ``size > n_population`` (sampling more items
            than exist raises; nothing is ever padded or repeated).
        ValueError: a negative argument.
    """
    for value, label in ((n_population, "n_population"), (size, "size")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{label} must not be negative")
    rng = _rng(seed)
    if size > n_population:
        raise lbf.DataAssertionError(f"cannot sample {size} items without replacement from {n_population}")
    if size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.sort(rng.choice(int(n_population), int(size), replace=False)).astype(np.int64, copy=False)


def check_cell(dataset: Dataset, split: Split, n: int) -> None:
    """Runner assertions for the cell (dataset, seed, n).

    Checked on the actual strings and ids, not on metadata:
    ``len(set(K_n)) == n``; ``n <= |K|``; K_n disjoint from each of the three
    non-key pools; the pools pairwise disjoint by item (index and string); for
    a grouped split, pairwise disjoint by group id, and the split must
    record that its group ids were recomputed from the strings when it was
    built (``stats["labels_disjoint"]``, see :func:`make_split`); the stored
    id arrays themselves are bound to the dataset by its digests.

    Raises:
        lbf.DataAssertionError: naming the first violated assertion.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    n = int(n)
    n_keys, n_nonkeys = len(dataset.keys), len(dataset.nonkeys)
    if n > n_keys:
        raise lbf.DataAssertionError(f"n <= |K| violated: n = {n}, |K| = {n_keys}")
    if n < 1:
        raise lbf.DataAssertionError(f"n >= 1 violated: n = {n}")
    key_perm = np.asarray(split.key_perm)
    if key_perm.ndim != 1 or key_perm.shape[0] < n:
        raise lbf.DataAssertionError(f"n <= |K| violated: the key permutation holds {key_perm.shape[0]} entries, n = {n}")
    key_index = key_perm[:n]
    if not np.issubdtype(key_index.dtype, np.integer) or int(key_index.min()) < 0 or int(key_index.max()) >= n_keys:
        raise lbf.DataAssertionError("a key index of K_n lies outside the key list")
    key_strings = set(dataset.keys.take(key_index))
    if len(key_strings) != n:
        raise lbf.DataAssertionError(f"len(set(K_n)) == n violated: {len(key_strings)} distinct strings, n = {n}")

    pools = []
    for name in _POOL_NAMES:
        index = np.asarray(getattr(split, f"{name}_idx"))
        if index.ndim != 1 or (index.shape[0] and not np.issubdtype(index.dtype, np.integer)):
            raise lbf.DataAssertionError(f"pool {name!r} is not a 1-D integer index array")
        if index.shape[0] and (int(index.min()) < 0 or int(index.max()) >= n_nonkeys):
            raise lbf.DataAssertionError(f"pool {name!r} holds an index outside the non-key list")
        pools.append((name, index.astype(np.int64, copy=False)))

    pool_strings = []
    for name, index in pools:
        strings = dataset.nonkeys.take(index).to_list()
        if not key_strings.isdisjoint(strings):
            raise lbf.DataAssertionError(f"K_n is not disjoint from the {name} non-key pool")
        pool_strings.append(strings)

    seen_index = np.zeros(n_nonkeys, dtype=bool)
    seen_strings: set[bytes] = set()
    for (name, index), strings in zip(pools, pool_strings):
        if np.unique(index).shape[0] != index.shape[0] or bool(np.any(seen_index[index])):
            raise lbf.DataAssertionError(f"non-key pools are not pairwise disjoint by index (pool {name!r})")
        seen_index[index] = True
        before = len(seen_strings)
        seen_strings.update(strings)
        if len(seen_strings) != before + len(strings):
            raise lbf.DataAssertionError(f"non-key pools are not pairwise disjoint by string (pool {name!r})")

    if split.split_type == SPLIT_GROUPED:
        nonkey_group = np.asarray(dataset.nonkey_group)
        if nonkey_group.shape != (n_nonkeys,):
            raise lbf.DataAssertionError("nonkey_group must have one id per non-key")
        if _pools_share_a_value([np.unique(nonkey_group[index]) for _, index in pools]):
            raise lbf.DataAssertionError("non-key pools are not pairwise disjoint by group id")
        if split.stats.get("labels_disjoint") is not True:
            raise lbf.DataAssertionError(
                "the grouped split does not record that its group ids were recomputed from the strings"
            )
    elif split.split_type != SPLIT_ITEM:
        raise lbf.DataAssertionError(f"unknown split type {split.split_type!r}")


def split_keys_by_domain(
    key_group: np.ndarray,
    seed: int,
    n_new: int,
    tolerance: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Key split of the unseen-keys sensitivity run.

    Key groups are dealt in the :data:`GROUP_STRATA` order and seeded order of
    :func:`deal_groups` into K_new until it holds ``n_new`` keys within
    ``tolerance`` (relative); a group that would overshoot
    ``n_new * (1 + tolerance)`` is skipped. All other keys form K_train, so no
    group has keys on both sides.

    Precisely: with ``rng = Generator(PCG64(seed))``, for each stratum in turn
    one ``rng.permutation`` orders its groups (as in :func:`deal_groups`; no
    other draw is made). A group is added to K_new iff K_new holds fewer than
    ``n_new`` keys and adding it would not exceed ``n_new * (1 + tolerance)``.
    Dealing therefore ends with at least ``n_new`` keys whenever small groups
    remain; the result is accepted if it holds at least
    ``n_new * (1 - tolerance)``.

    ``key_group`` should be the ids returned by
    ``recomputed_group_ids(dataset, "keys")``, which are checked against the
    strings, not the stored array taken on trust.

    Returns:
        ``(new_idx, train_idx)``: ``int64`` index arrays into the key list,
        sorted ascending, disjoint, together covering all keys.

    Raises:
        lbf.DataAssertionError: K_new cannot reach ``n_new * (1 - tolerance)``.
    """
    groups = _integer_array(key_group, "key_group")
    if isinstance(n_new, bool) or not isinstance(n_new, (int, np.integer)) or n_new < 1:
        raise ValueError("n_new must be a positive integer")
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must lie in [0, 1)")
    n_new = int(n_new)
    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    rng = _rng(seed)
    upper = n_new * (1 + tolerance)
    is_new = np.zeros(sizes.shape[0], dtype=bool)
    held = 0
    for order in _strata_orders(sizes, rng):
        if held >= n_new:
            continue  # the permutation of the stratum is still drawn
        order_list = order.tolist()
        for position, size in zip(order_list, sizes[order].tolist()):
            if held >= n_new:
                break
            if held + size <= upper:
                is_new[position] = True
                held += size
    if held < n_new * (1 - tolerance):
        raise lbf.DataAssertionError(
            f"K_new holds {held} keys and cannot reach {n_new} within a relative tolerance of {tolerance}"
        )
    new_item = is_new[inverse.reshape(-1)]
    new_idx = np.flatnonzero(new_item).astype(np.int64)
    train_idx = np.flatnonzero(~new_item).astype(np.int64)
    if np.intersect1d(groups[new_idx], groups[train_idx]).shape[0]:
        raise lbf.DataAssertionError("a key group has keys on both sides of the domain split")
    return new_idx, train_idx
