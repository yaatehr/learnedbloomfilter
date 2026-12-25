"""Bloom filter: sizing, hashing, construction, queries and the file format.

Size accounting and the false-positive budget of a filter. One implementation
sizes and builds both the plain baseline filter and the backup filter of a
learned filter.

All sizes are in bits. The charged size of a filter is 8 x the bytes of its
file, header included.

File format (little-endian), identical for baseline and backup filters::

    offset  size  field
    0       4     magic            u32  = FILTER_MAGIC (the bytes b"LBFF")
    4       2     version          u16  = FILTER_VERSION
    6       2     k                u16  number of probes (0 iff m == 0)
    8       8     m                u64  number of bits
    16      8     hash seed        u64
    24      4     tau              f32  model threshold; NaN for a plain filter
    28      4     delta            f32  guard band; 0.0 for a plain filter
    32      ceil(m / 8)            the bit array

Bit ``j`` of the filter is mask ``1 << (j & 7)`` of byte ``j >> 3`` of the
array. Bits at positions ``m`` and above in the last byte are zero. The number
of inserted keys is not a header field; it is kept in the metrics row and the
run manifest.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import operator
import os
import secrets
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import xxhash

from lbf import FormatError, SizeAssertionError

FILTER_MAGIC = int.from_bytes(b"LBFF", "little")
FILTER_VERSION = 1
FILTER_HEADER = struct.Struct("<IHHQQff")   # 32 bytes
FILTER_HEADER_BYTES = 32
FILTER_HEADER_BITS = 256

#: Largest number of probes the sizing function considers.
K_MAX = 32

#: Constants of the analytic reference lines ``c * n * log2(1 / eps)``.
C_BLOOM = 1.4427   # classical Bloom filter (log2 e to four decimals, used literally)
C_FUSE = 1.125     # binary-fuse class: an idealised cost, not a measured structure
C_INFO = 1.0       # information bound

_U64 = 1 << 64
#: Rows handled per step when probing, to bound temporary memory.
_ROW_CHUNK = 1 << 20


def _as_count(value: object, name: str) -> int:
    """A non-negative Python int from an integer argument (bool is rejected)."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        out = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from None
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _as_seed(seed: object) -> int:
    seed = _as_count(seed, "seed")
    if seed >= _U64:
        raise ValueError(f"seed must be below 2**64, got {seed}")
    return seed


def _check_digests(digests: object) -> np.ndarray:
    if not isinstance(digests, np.ndarray):
        raise ValueError(f"digests must be a numpy array, got {type(digests).__name__}")
    if digests.dtype != np.uint64:
        raise ValueError(f"digests must have dtype uint64, got {digests.dtype}")
    if digests.ndim != 2 or digests.shape[1] != 2:
        raise ValueError(f"digests must have shape (N, 2), got {digests.shape}")
    return digests


def _as_f32(value: object, name: str) -> float:
    """The float32 nearest to ``value``, as a Python float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    with np.errstate(over="ignore"):
        return float(np.float32(value))


def _check_tau_delta(tau: object, delta: object) -> tuple[float, float]:
    tau = _as_f32(tau, "tau")
    delta = _as_f32(delta, "delta")
    if not (math.isfinite(delta) and delta >= 0.0):
        raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
    return tau, delta


def _pack_header(m: int, k: int, seed: int, tau: float, delta: float) -> bytes:
    return FILTER_HEADER.pack(FILTER_MAGIC, FILTER_VERSION, k, m, seed, tau, delta)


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


def size_filter(n: int, fpr: float) -> tuple[int, int]:
    """The sizing function S(n, B): bits and probes of a filter for ``n`` keys
    at false-positive rate ``fpr``.

    Definition, in float64 exactly as written: for each integer ``k`` in
    ``1..K_MAX``::

        m_k = math.ceil(-k * n / math.log1p(-math.pow(fpr, 1.0 / k)))

    (the smallest ``m`` with ``(1 - exp(-k n / m)) ** k <= fpr``). The result
    is the smallest ``m_k`` with its ``k``; ties go to the smaller ``k``.
    ``n == 0`` gives ``(0, 0)``: a header-only filter that answers "absent"
    without probing.

    Examples: ``size_filter(100_000, 0.01) == (959_296, 7)``;
    ``size_filter(20_000, 0.001) == (287_553, 10)``.

    Args:
        n: number of keys to be inserted, ``n >= 0``.
        fpr: target false-positive rate B, strictly between 0 and 1.

    Returns:
        ``(m, k)``.

    Raises:
        ValueError: ``fpr`` is not strictly inside (0, 1) (checked first, also
            when ``n == 0``), is NaN, or ``n < 0``.

    A ``k`` whose ``m_k`` cannot be evaluated in float64 is skipped: this
    happens only when ``fpr ** (1 / k)`` rounds to 1.0 (``fpr`` within about
    1e-15 of 1) or the quotient overflows (``fpr`` below about 1e-300), and in
    both cases another ``k`` gives a smaller ``m``. ``k = 1`` can always be
    evaluated in the first case and ``k = 32`` in the second.
    """
    if isinstance(fpr, bool) or not isinstance(fpr, numbers.Real):
        raise TypeError(f"fpr must be a real number, got {type(fpr).__name__}")
    fpr = float(fpr)
    if not (0.0 < fpr < 1.0):   # also rejects NaN
        raise ValueError(f"fpr must be strictly between 0 and 1, got {fpr!r}")
    n = _as_count(n, "n")
    if n == 0:
        return 0, 0
    best_m = -1
    best_k = 0
    for k in range(1, K_MAX + 1):
        root = math.pow(fpr, 1.0 / k)
        if root >= 1.0:
            continue
        quotient = -k * n / math.log1p(-root)
        if not math.isfinite(quotient):
            continue
        m_k = math.ceil(quotient)
        if best_k == 0 or m_k < best_m:   # strict: a tie keeps the smaller k
            best_m, best_k = m_k, k
    if best_k == 0 or best_m < 1:
        raise ValueError(f"no filter size can be computed for n={n}, fpr={fpr!r}")
    return best_m, best_k


def filter_file_bits(m: int) -> int:
    """Charged bits of a filter file with ``m`` filter bits:
    ``256 + 8 * ceil(m / 8)``."""
    m = _as_count(m, "m")
    return FILTER_HEADER_BITS + 8 * ((m + 7) // 8)


def charged_bits(n: int, fpr: float) -> int:
    """F(n, B): ``filter_file_bits(size_filter(n, fpr)[0])``.

    Raises:
        ValueError: as :func:`size_filter`.
    """
    return filter_file_bits(size_filter(n, fpr)[0])


def analytic_fpr(n: int, m: int, k: int) -> float:
    """Analytic false-positive rate ``(1 - exp(-k n / m)) ** k`` of a filter
    holding ``n`` keys. Returns 0.0 when ``n == 0`` (including ``m == 0``).

    Raises:
        ValueError: ``m == 0`` or ``k == 0`` with ``n > 0``, or a negative
            argument.
    """
    n = _as_count(n, "n")
    m = _as_count(m, "m")
    k = _as_count(k, "k")
    if n == 0:
        return 0.0
    if m == 0 or k == 0:
        raise ValueError(f"a filter holding n={n} keys needs m >= 1 and k >= 1, got m={m}, k={k}")
    return (1.0 - math.exp(-k * n / m)) ** k


def reference_bits(n: int, eps: float, c: float) -> float:
    """Analytic reference line without header: ``c * n * log2(1 / eps)``.

    Args:
        n: number of keys, ``n >= 0``.
        eps: false-positive rate in (0, 1].
        c: one of :data:`C_BLOOM`, :data:`C_FUSE`, :data:`C_INFO`.

    Raises:
        ValueError: ``eps`` outside (0, 1] or ``n < 0``.
    """
    n = _as_count(n, "n")
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        raise TypeError(f"eps must be a real number, got {type(eps).__name__}")
    eps = float(eps)
    if not (0.0 < eps <= 1.0):   # also rejects NaN
        raise ValueError(f"eps must be in (0, 1], got {eps!r}")
    return float(c) * n * math.log2(1.0 / eps)


def hash_digests(strings: Sequence[bytes], seed: int) -> np.ndarray:
    """Hash strings once; every probe position derives from the result.

    For each string ``d = xxh3_128(bytes, seed=seed)``; ``h1`` is the low 64
    bits of ``d`` (``XXH128_hash_t.low64``;
    ``xxhash.xxh3_128_intdigest(b, seed) & (2**64 - 1)``) and ``h2`` is the
    high 64 bits with the lowest bit set
    (``(xxhash.xxh3_128_intdigest(b, seed) >> 64) | 1``).

    The full canonical string is hashed, whatever window a model uses.

    Args:
        strings: byte strings (may be empty).
        seed: hash seed, ``0 <= seed < 2**64`` (the run seed).

    Returns:
        ``uint64`` array of shape ``(len(strings), 2)`` with columns
        ``(h1, h2)``. An empty input gives shape ``(0, 2)``.

    Raises:
        ValueError: ``seed`` out of range.
        TypeError: an element is not a bytes-like object (a ``str`` is never
            encoded implicitly).
    """
    seed = _as_seed(seed)
    digest = xxhash.xxh3_128_digest
    parts = []
    for s in strings:
        if not isinstance(s, (bytes, bytearray, memoryview)):
            raise TypeError(f"strings must be bytes, got {type(s).__name__}")
        parts.append(digest(s, seed))
    # xxh3_128_digest is the canonical (big-endian) form of the 128-bit value:
    # its first 8 bytes are the high 64 bits, its last 8 bytes the low 64 bits.
    pairs = np.frombuffer(b"".join(parts), dtype=">u8").reshape(-1, 2)
    out = np.empty(pairs.shape, dtype=np.uint64)
    out[:, 0] = pairs[:, 1]
    out[:, 1] = pairs[:, 0] | np.uint64(1)
    return out


def probe_positions(digests: np.ndarray, m: int, k: int) -> np.ndarray:
    """Bit positions probed for each digest.

    Probe ``i`` (``i = 0..k-1``) is ``((h1 + i * h2) mod 2**64) mod m``.

    Args:
        digests: ``uint64[N, 2]`` from :func:`hash_digests`.
        m: number of bits, ``m >= 1``.
        k: number of probes, ``k >= 1``.

    Returns:
        ``uint64`` array of shape ``(N, k)``.

    Raises:
        ValueError: ``m < 1`` or ``k < 1`` or a wrong array shape or dtype.
    """
    digests = _check_digests(digests)
    m = _as_count(m, "m")
    k = _as_count(k, "k")
    if m < 1 or m >= _U64:
        raise ValueError(f"m must be in [1, 2**64), got {m}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    out = np.empty((digests.shape[0], k), dtype=np.uint64)
    for i in range(k):
        out[:, i] = _probe(digests[:, 0], digests[:, 1], i, m)
    return out


def _probe(h1: np.ndarray, h2: np.ndarray, i: int, m: int) -> np.ndarray:
    """Probe ``i`` for uint64 arrays ``h1`` and ``h2``:
    ``((h1 + i * h2) mod 2**64) mod m``. Unsigned 64-bit array arithmetic
    wraps, which is the reduction mod 2**64."""
    return (h1 + np.uint64(i) * h2) % np.uint64(m)


@dataclass(frozen=True)
class BloomFilter:
    """A built filter. Construct with :func:`build_filter`,
    :func:`build_filter_with_params` or :func:`read_filter`.

    Attributes:
        m: number of bits (0 for a filter built for zero keys).
        k: number of probes (0 iff ``m == 0``).
        seed: hash seed.
        tau: model threshold stored in the header as float32; NaN for a plain
            filter.
        delta: guard band stored in the header as float32; 0.0 for a plain
            filter.
        bits: ``uint8`` array of ``ceil(m / 8)`` bytes (read-only).
    """

    m: int
    k: int
    seed: int
    tau: float
    delta: float
    bits: np.ndarray

    def __eq__(self, other: object) -> bool:
        """Two filters are equal iff their files are identical byte for byte
        (so two plain filters, whose tau is NaN, can be equal)."""
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self.to_bytes() == other.to_bytes()

    @property
    def file_bits(self) -> int:
        """Charged bits: ``filter_file_bits(self.m)``."""
        return filter_file_bits(self.m)

    def contains(self, digests: np.ndarray) -> np.ndarray:
        """Membership answers for pre-hashed strings.

        Args:
            digests: ``uint64[N, 2]`` from :func:`hash_digests` **with this
                filter's seed**.

        Returns:
            ``bool[N]``; True means "possibly present" (all ``k`` probed bits
            set). A filter with ``m == 0`` answers False for every query
            without probing.

        Raises:
            ValueError: a wrong array shape or dtype.
        """
        digests = _check_digests(digests)
        n = digests.shape[0]
        out = np.zeros(n, dtype=bool)
        if self.m == 0:
            return out
        three = np.uint64(3)
        seven = np.uint64(7)
        for start in range(0, n, _ROW_CHUNK):
            stop = min(start + _ROW_CHUNK, n)
            # Rows still answering "present"; a row leaves at its first unset bit.
            alive = np.arange(start, stop, dtype=np.intp)
            for i in range(self.k):
                if alive.size == 0:
                    break
                pos = _probe(digests[alive, 0], digests[alive, 1], i, self.m)
                byte = self.bits[(pos >> three).astype(np.intp)]
                hit = ((byte >> (pos & seven).astype(np.uint8)) & np.uint8(1)).astype(bool)
                alive = alive[hit]
            out[alive] = True
        return out

    def contains_strings(self, strings: Sequence[bytes]) -> np.ndarray:
        """``self.contains(hash_digests(strings, self.seed))``."""
        return self.contains(hash_digests(strings, self.seed))

    def to_bytes(self) -> bytes:
        """The complete file content (header and bit array)."""
        return _pack_header(self.m, self.k, self.seed, self.tau, self.delta) + self.bits.tobytes()

    def sha256(self) -> str:
        """SHA-256 of :meth:`to_bytes`, 64 lower-case hex digits."""
        return hashlib.sha256(self.to_bytes()).hexdigest()


def build_filter(
    digests: np.ndarray,
    n_sized: int,
    fpr: float,
    seed: int,
    tau: float = float("nan"),
    delta: float = 0.0,
) -> BloomFilter:
    """Size a filter for ``n_sized`` keys at ``fpr`` and insert the keys.

    ``(m, k) = size_filter(n_sized, fpr)``. The caller guarantees that the
    digests belong to distinct strings.

    Args:
        digests: ``uint64[n, 2]`` from ``hash_digests(keys, seed)``.
        n_sized: the number of keys the filter is sized for.
        fpr: target false-positive rate, in (0, 1).
        seed: hash seed the digests were computed with; stored in the header.
        tau: threshold to store (NaN for a plain filter); rounded to float32.
        delta: guard band to store; rounded to float32.

    Returns:
        The filter. With ``n_sized == 0`` it has ``m == 0`` and ``k == 0``.

    Raises:
        lbf.SizeAssertionError: ``digests.shape[0] != n_sized`` (inserting a
            number of keys different from the sized number raises).
        ValueError: as :func:`size_filter`, or a wrong array shape or dtype,
            a seed out of range, or a ``delta`` that is negative or not
            finite.
    """
    m, k = size_filter(n_sized, fpr)
    digests = _check_digests(digests)
    n_sized = operator.index(n_sized)
    if digests.shape[0] != n_sized:
        raise SizeAssertionError(
            f"filter sized for {n_sized} keys but {digests.shape[0]} digests were given"
        )
    return build_filter_with_params(digests, m, k, seed, tau=tau, delta=delta)


def build_filter_with_params(
    digests: np.ndarray,
    m: int,
    k: int,
    seed: int,
    tau: float = float("nan"),
    delta: float = 0.0,
) -> BloomFilter:
    """Insert keys into a filter of given ``m`` and ``k`` (no sizing).

    Used only to rebuild a filter from its recorded header fields.

    Raises:
        ValueError: ``(m == 0) != (k == 0)``; ``m == 0`` with a non-empty
            ``digests``; ``k > 65535``; ``m >= 2**64``; a wrong array shape
            or dtype; a seed out of range; a ``delta`` that is negative or
            not finite.
    """
    digests = _check_digests(digests)
    m = _as_count(m, "m")
    k = _as_count(k, "k")
    seed = _as_seed(seed)
    tau, delta = _check_tau_delta(tau, delta)
    if (m == 0) != (k == 0):
        raise ValueError(f"m and k must be zero together, got m={m}, k={k}")
    if k > 0xFFFF:
        raise ValueError(f"k must fit 16 bits, got {k}")
    if m >= _U64:
        raise ValueError(f"m must be below 2**64, got {m}")
    n = digests.shape[0]
    if m == 0 and n > 0:
        raise ValueError(f"a filter with m == 0 cannot hold {n} keys")
    bits = np.zeros((m + 7) // 8, dtype=np.uint8)
    three = np.uint64(3)
    seven = np.uint64(7)
    one = np.uint8(1)
    for start in range(0, n, _ROW_CHUNK):
        h1 = digests[start:start + _ROW_CHUNK, 0]
        h2 = digests[start:start + _ROW_CHUNK, 1]
        for i in range(k):
            pos = _probe(h1, h2, i, m)
            # Unbuffered OR: several probes may fall in one byte.
            np.bitwise_or.at(
                bits,
                (pos >> three).astype(np.intp),
                one << (pos & seven).astype(np.uint8),
            )
    bits.flags.writeable = False
    return BloomFilter(m=m, k=k, seed=seed, tau=tau, delta=delta, bits=bits)


def write_filter(flt: BloomFilter, path: Path) -> int:
    """Write the filter file (temporary name, then rename).

    Returns:
        The number of bytes written, ``32 + ceil(m / 8)``.
    """
    data = flt.to_bytes()
    if len(data) * 8 != flt.file_bits:
        raise SizeAssertionError(
            f"filter file has {len(data)} bytes but m={flt.m} implies {flt.file_bits // 8}"
        )
    return _write_atomic(Path(path), data)


def filter_from_bytes(data: bytes) -> BloomFilter:
    """Parse a filter file.

    Raises:
        lbf.FormatError: wrong magic or version; length different from
            ``32 + ceil(m / 8)``; ``(m == 0) != (k == 0)``; a set bit at
            position ``m`` or above; a ``delta`` that is negative or not
            finite; a header that does not re-serialise to the same bytes (a
            NaN ``tau`` with a non-canonical bit pattern), so that for every
            accepted file ``filter_from_bytes(data).to_bytes() == data``.
    """
    data = bytes(data)
    if len(data) < FILTER_HEADER_BYTES:
        raise FormatError(f"filter file has {len(data)} bytes, shorter than its header")
    magic, version, k, m, seed, tau, delta = FILTER_HEADER.unpack_from(data, 0)
    if magic != FILTER_MAGIC:
        raise FormatError(f"wrong filter magic 0x{magic:08x}")
    if version != FILTER_VERSION:
        raise FormatError(f"unsupported filter version {version}")
    if (m == 0) != (k == 0):
        raise FormatError(f"m and k must be zero together, got m={m}, k={k}")
    n_bytes = (m + 7) // 8
    if len(data) != FILTER_HEADER_BYTES + n_bytes:
        raise FormatError(
            f"filter file has {len(data)} bytes but its header (m={m}) implies "
            f"{FILTER_HEADER_BYTES + n_bytes}"
        )
    if not (math.isfinite(delta) and delta >= 0.0):
        raise FormatError(f"invalid guard band {delta!r} in filter header")
    if _pack_header(m, k, seed, tau, delta) != data[:FILTER_HEADER_BYTES]:
        raise FormatError("filter header is not in canonical form")
    bits = np.frombuffer(data, dtype=np.uint8, offset=FILTER_HEADER_BYTES).copy()
    if m & 7 and int(bits[-1]) >> (m & 7):
        raise FormatError(f"a bit at position {m} or above is set")
    bits.flags.writeable = False
    return BloomFilter(m=m, k=k, seed=seed, tau=tau, delta=delta, bits=bits)


def read_filter(path: Path) -> BloomFilter:
    """``filter_from_bytes`` of a file's content.

    Raises:
        FileNotFoundError, lbf.FormatError.
    """
    return filter_from_bytes(Path(path).read_bytes())


def random_query_digests(n: int, rng_seed: int, hash_seed: int) -> np.ndarray:
    """Digests of ``n`` random strings for measuring a filter's FPR.

    The strings are the consecutive 16-byte slices of
    ``numpy.random.Generator(numpy.random.PCG64(rng_seed)).bytes(16 * n)``.
    They are hashed as they are (not canonicalised, never scored by a model).

    Returns:
        ``uint64[n, 2]`` as :func:`hash_digests` with ``hash_seed``.

    Raises:
        ValueError: ``n < 0`` or a seed out of range.
    """
    n = _as_count(n, "n")
    rng_seed = _as_count(rng_seed, "rng_seed")
    hash_seed = _as_seed(hash_seed)
    stream = np.random.Generator(np.random.PCG64(rng_seed)).bytes(16 * n)
    return hash_digests([stream[i:i + 16] for i in range(0, 16 * n, 16)], hash_seed)
