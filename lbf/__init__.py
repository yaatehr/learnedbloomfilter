"""Experiment harness for a single-threshold learned Bloom filter with a backup filter.

The package layout, the
objects passed between modules, the on-disk formats and the ownership of every
file are described in ``lbf/interfaces.py``.

Importing this package imports nothing heavy (no numpy, no torch), so that
:func:`lbf.envcheck.set_single_thread` can run before torch is loaded.

Conventions used throughout the package:

* A *string* is a ``bytes`` object holding UTF-8 bytes. Every
  function that takes several strings takes a ``Sequence[bytes]``.
* A *score* is the float32 logit (no sigmoid) computed from a reloaded model
  file. Score arrays are 1-D ``numpy.float32``.
* All sizes are in **bits** unless a name ends in ``_bytes``.
* A *string kind* is one of :data:`STRING_KINDS`; it selects the
  canonicalisation (``lbf.data``), the alphabet and the window (``lbf.encode``).
* A *precision* is one of :data:`PRECISIONS`.
"""

__version__ = "0.1.0"

# String kinds. The same names are used in configs, in
# dataset metadata and as keys of ``lbf.encode.STRING_KINDS``.
KIND_HOST = "host"
KIND_URL = "url"
KIND_TIMESTAMP = "timestamp"
STRING_KINDS = (KIND_HOST, KIND_URL, KIND_TIMESTAMP)

# Weight precisions of a model file. The same names are used in
# configs and in the ``precision`` column of the metrics table.
PRECISION_FLOAT32 = "float32"
PRECISION_INT8 = "int8"
PRECISIONS = (PRECISION_FLOAT32, PRECISION_INT8)


class LBFError(Exception):
    """Base class of every error the harness raises on purpose."""


class FormatError(LBFError):
    """A model file, filter file, dataset directory or config is malformed."""


class DataAssertionError(LBFError):
    """A per-cell data assertion failed (duplicate key, key among
    the non-keys, overlapping pools, a group in two pools, n > |K|)."""


class SizeAssertionError(LBFError):
    """A size assertion failed (charged bits differ from 8 x file
    bytes, or a filter was sized for a different number of keys)."""


class FalseNegativeError(LBFError):
    """The zero-false-negative check failed."""


class BaselineCheckError(LBFError):
    """A built baseline filter failed the run-time self-check."""


class EnvironmentMismatch(LBFError):
    """The process environment differs from the frozen one."""


class PathPolicyError(LBFError):
    """An output, data or cache directory lies where results must not be
    written."""
