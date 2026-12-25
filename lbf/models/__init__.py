"""Model interfaces: specifications, trainable models, scorers and plug-ins.

Model and family definitions (the concrete models are in ``char_rnn`` and
``ngram_lr``).

Two interfaces separate the models from the rest of the harness:

* a :class:`TrainableModel` is a ``torch.nn.Module`` that the training loop of
  ``lbf.train`` optimises and that exports itself to a model file;
* a :class:`Scorer` is built **from a model file** and produces every score
  the protocol uses (a score is the float32 logit computed from the
  reloaded model file).

Both see strings only through *features*: a tuple of numpy arrays whose first
dimension is the number of strings, produced by ``featurize``. The built-in
models all use the window table of ``lbf.encode.windows`` (feature id
``"win-<kind>-<L>"``); a plug-in model may define its own featurisation.
Features are cached by the runner under their ``feature_id``.

Importing this package does not import torch; ``char_rnn`` and ``ngram_lr`` do.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

import lbf

if TYPE_CHECKING:  # pragma: no cover
    import torch

    from lbf.encode import StringKind
    from lbf.serialize import ModelHeader

MODEL_GRU = "gru"
MODEL_LSTM = "lstm"
MODEL_NGRAM = "ngram"
MODEL_CHARCOUNT = "charcount"
MODEL_PLUGIN = "plugin"
MODEL_TYPES = (MODEL_GRU, MODEL_LSTM, MODEL_NGRAM, MODEL_CHARCOUNT, MODEL_PLUGIN)

#: Families. Precision is part of the family.
FAMILIES = ("GRU-f32", "GRU-i8", "LSTM-f32", "LSTM-i8", "NGRAM-i8", "NGRAM-f32")

_NAME_RE = re.compile(r"[a-z0-9_]+")
_FAMILY_STEM = {MODEL_GRU: "GRU", MODEL_LSTM: "LSTM", MODEL_NGRAM: "NGRAM"}
_FAMILY_SUFFIX = {"float32": "f32", "int8": "i8"}
#: Size fields each model type needs (every other size field must be absent).
_SIZES = {
    MODEL_GRU: ("embedding", "hidden"),
    MODEL_LSTM: ("embedding", "hidden"),
    MODEL_NGRAM: ("log2_d",),
    MODEL_CHARCOUNT: (),
    MODEL_PLUGIN: (),
}
_ENTRY_FIELDS = (
    "name", "type", "embedding", "hidden", "log2_d", "precisions",
    "window", "key_counts", "plugin", "options",
)
#: Registered plug-ins by name and by model-type id.
_PLUGINS_BY_NAME: dict[str, "ModelPlugin"] = {}
_PLUGINS_BY_TYPE: dict[int, "ModelPlugin"] = {}


def _positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise lbf.FormatError(f"{what} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class ModelSpec:
    """One entry of the ``models`` list of a config.

    Attributes:
        name: unique name inside the config; used as a path component and in
            the ``model`` column. Must match ``[a-z0-9_]+``.
        type: one of :data:`MODEL_TYPES`.
        embedding: embedding size E (recurrent models), else 0.
        hidden: hidden size H (recurrent models), else 0.
        log2_d: log2 of the number of weights D (n-gram model), else 0.
        window: window length in bytes, or ``None`` for the string kind's
            default.
        precisions: precisions to export and evaluate from the one training
            run, a non-empty subset of ``lbf.PRECISIONS`` in that order.
        key_counts: key-grid entries at which the model runs, or ``None`` for
            every entry of the config's grid.
        plugin: name of a registered plug-in (type ``"plugin"`` only).
        options: free-form options passed to a plug-in.
    """

    name: str
    type: str
    embedding: int = 0
    hidden: int = 0
    log2_d: int = 0
    window: int | None = None
    precisions: tuple[str, ...] = ("float32", "int8")
    key_counts: tuple[int | str, ...] | None = None
    plugin: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


def spec_from_config(entry: Mapping[str, Any]) -> ModelSpec:
    """Validate one ``models`` entry of a config and return its spec.

    Raises:
        lbf.FormatError: unknown type or field, a missing size, a size given
            for a type that has none, an invalid name, an unknown precision or
            an empty ``precisions``.
    """
    if not isinstance(entry, Mapping):
        raise lbf.FormatError("a model entry must be an object")
    unknown = sorted(set(entry) - set(_ENTRY_FIELDS))
    if unknown:
        raise lbf.FormatError(f"unknown field(s) in a model entry: {unknown}")
    for required in ("name", "type", "precisions"):
        if required not in entry:
            raise lbf.FormatError(f"a model entry needs the field {required!r}")
    name = entry["name"]
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise lbf.FormatError(f"invalid model name {name!r}: must match [a-z0-9_]+")
    model_type = entry["type"]
    if not isinstance(model_type, str) or model_type not in MODEL_TYPES:
        raise lbf.FormatError(f"model {name}: unknown type {model_type!r}")
    sizes = {}
    for size in ("embedding", "hidden", "log2_d"):
        if size in _SIZES[model_type]:
            if size not in entry:
                raise lbf.FormatError(f"model {name}: type {model_type} needs {size!r}")
            sizes[size] = _positive_int(entry[size], f"model {name}: {size}")
        elif size in entry:
            raise lbf.FormatError(f"model {name}: type {model_type} has no {size!r}")
    precisions = entry["precisions"]
    if not isinstance(precisions, (list, tuple)) or len(precisions) == 0:
        raise lbf.FormatError(f"model {name}: precisions must be a non-empty list")
    for precision in precisions:
        if precision not in lbf.PRECISIONS:
            raise lbf.FormatError(f"model {name}: unknown precision {precision!r}")
    if len(set(precisions)) != len(precisions):
        raise lbf.FormatError(f"model {name}: a precision is listed twice")
    precisions = tuple(p for p in lbf.PRECISIONS if p in precisions)
    window = entry.get("window")
    if window is not None:
        window = _positive_int(window, f"model {name}: window")
        if window > 65535:
            raise lbf.FormatError(f"model {name}: window must be at most 65535")
    key_counts = entry.get("key_counts")
    if key_counts is not None:
        if not isinstance(key_counts, (list, tuple)) or len(key_counts) == 0:
            raise lbf.FormatError(f"model {name}: key_counts must be a non-empty list")
        for count in key_counts:
            if count != "all":
                _positive_int(count, f"model {name}: key count")
        key_counts = tuple(key_counts)
    plugin = entry.get("plugin")
    if model_type == MODEL_PLUGIN:
        if not isinstance(plugin, str) or not plugin:
            raise lbf.FormatError(f"model {name}: type plugin needs a 'plugin' name")
    elif plugin is not None:
        raise lbf.FormatError(f"model {name}: 'plugin' is only for type plugin")
    options = entry.get("options", {})
    if not isinstance(options, Mapping):
        raise lbf.FormatError(f"model {name}: options must be an object")
    return ModelSpec(
        name=name,
        type=model_type,
        embedding=sizes.get("embedding", 0),
        hidden=sizes.get("hidden", 0),
        log2_d=sizes.get("log2_d", 0),
        window=window,
        precisions=precisions,
        key_counts=key_counts,
        plugin=plugin,
        options=dict(options),
    )


def family_of(model_type: str, precision: str) -> str:
    """Family of a (model type, precision): one of :data:`FAMILIES`, or the
    empty string for a model that belongs to no family (the character-count
    control and every plug-in model)."""
    if precision not in _FAMILY_SUFFIX:
        raise ValueError(f"unknown precision {precision!r}")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"unknown model type {model_type!r}")
    stem = _FAMILY_STEM.get(model_type)
    return f"{stem}-{_FAMILY_SUFFIX[precision]}" if stem else ""


def window_feature_id(kind: "StringKind", window: int) -> str:
    """Feature id of the window table: ``f"win-{kind.name}-{window}"``."""
    return f"win-{kind.name}-{int(window)}"


@runtime_checkable
class Scorer(Protocol):
    """A model loaded from a model file. Stateless between calls.

    Attributes:
        header: the file's header.
        model_bits: M = 8 x the bytes of the file this scorer was read from.
        kind_name: string kind the model was trained for (``lbf.STRING_KINDS``).
        feature_id: identifies the featurisation (cache key).
    """

    header: "ModelHeader"
    model_bits: int
    kind_name: str
    feature_id: str

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, ...]:
        """Features of canonical strings: arrays with first dimension
        ``len(strings)``. Depends only on ``feature_id``, not on the weights."""
        ...

    def score_features(self, *features: np.ndarray) -> np.ndarray:
        """Scores for features from :meth:`featurize`.

        Returns:
            ``float32[N]`` logits. A row's score must not depend on which other
            rows are passed with it beyond what ``lbf.envcheck`` probes
            (recurrent scorers always run chunks of exactly
            ``lbf.models.char_rnn.SCORE_CHUNK`` rows). ``N == 0`` returns an
            empty array.
        """
        ...

    def score(self, strings: Sequence[bytes]) -> np.ndarray:
        """``self.score_features(*self.featurize(strings))``."""
        ...


@runtime_checkable
class TrainableModel(Protocol):
    """A ``torch.nn.Module`` the training loop can optimise.

    Attributes:
        feature_id: as :attr:`Scorer.feature_id`; the exported file's scorer
            has the same value.
    """

    feature_id: str

    def featurize(self, strings: Sequence[bytes]) -> tuple[np.ndarray, ...]:
        """Same featurisation as the scorer of the exported file."""
        ...

    def forward(self, *features: "torch.Tensor") -> "torch.Tensor":
        """Differentiable logits.

        Args:
            features: one tensor per feature array, converted with
                ``torch.from_numpy`` (same dtype), restricted to the rows of
                one batch.

        Returns:
            ``float32`` tensor of shape ``(B,)``. No state is kept between
            calls; every call builds a new graph.
        """
        ...

    def export(self, path: Path, precision: str) -> int:
        """Write the current weights as a model file of the given precision
        (``lbf.serialize.write_model``) and return the bytes written."""
        ...

    def parameters(self) -> Any:
        """``torch.nn.Module.parameters``: the trainable parameters."""
        ...


def build_model(spec: ModelSpec, kind: "StringKind", init_seed: int) -> TrainableModel:
    """Construct an untrained model.

    Calls ``torch.manual_seed(init_seed)`` and then builds the module, so
    recurrent models start from the PyTorch default initialisation under that
    seed. The linear models start from zero weights and zero bias whatever the
    seed. Plug-in types are built by their registered plug-in.

    Args:
        spec: model specification.
        kind: string kind of the dataset.
        init_seed: the caller passes ``derive_seed(run_seed, "init")``.

    Raises:
        lbf.FormatError: unknown type or unregistered plug-in.
    """
    import torch

    if spec.type == MODEL_PLUGIN:
        plugin = _PLUGINS_BY_NAME.get(spec.plugin or "")
        if plugin is None:
            raise lbf.FormatError(f"model {spec.name}: plug-in {spec.plugin!r} is not registered")
        return plugin.build(spec, kind, init_seed)
    if spec.type not in MODEL_TYPES:
        raise lbf.FormatError(f"model {spec.name}: unknown type {spec.type!r}")
    torch.manual_seed(init_seed)
    if spec.type in (MODEL_GRU, MODEL_LSTM):
        from lbf.models.char_rnn import CharRNN

        return CharRNN(spec.type, kind, spec.embedding, spec.hidden, spec.window)
    from lbf.models.ngram_lr import CharCountLR, NGramLR

    if spec.type == MODEL_NGRAM:
        return NGramLR(kind, spec.log2_d, spec.window)
    return CharCountLR(kind, spec.window)


def load_scorer(path: Path) -> Scorer:
    """Read a model file and return its scorer, dispatching on the header's
    model type (built-in types, then registered plug-ins).

    Raises:
        FileNotFoundError.
        lbf.FormatError: malformed file or a model type nobody registered.
    """
    from lbf import serialize

    path = Path(path)
    with open(path, "rb") as handle:
        head = handle.read(serialize.MODEL_HEADER_BYTES)
    if len(head) != serialize.MODEL_HEADER_BYTES:
        raise lbf.FormatError(f"{path}: shorter than a model-file header")
    magic, _version, model_type = serialize.MODEL_HEADER.unpack(head)[:3]
    if magic != serialize.MODEL_MAGIC:
        raise lbf.FormatError(f"{path}: not a model file")
    if model_type in (serialize.TYPE_GRU, serialize.TYPE_LSTM):
        from lbf.models.char_rnn import CharRNNScorer

        return CharRNNScorer.from_file(path)
    if model_type in (serialize.TYPE_NGRAM, serialize.TYPE_CHARCOUNT):
        from lbf.models.ngram_lr import LinearScorer

        return LinearScorer.from_file(path)
    plugin = _PLUGINS_BY_TYPE.get(model_type)
    if plugin is None:
        raise lbf.FormatError(f"{path}: no scorer registered for model type {model_type}")
    return plugin.load(path)


@dataclass(frozen=True)
class ModelPlugin:
    """A model defined outside the package (loaded through the runner's
    ``--plugin`` argument).

    Attributes:
        name: value of the ``plugin`` field of a config entry.
        model_type: model-type id written to the file header, in 128..255.
        layout: tensor layout function for ``lbf.serialize.register_layout``.
        build: ``build(spec, kind, init_seed) -> TrainableModel``.
        load: ``load(path) -> Scorer``.
    """

    name: str
    model_type: int
    layout: Callable[..., Any]
    build: Callable[..., TrainableModel]
    load: Callable[[Path], Scorer]


def register_plugin(plugin: ModelPlugin) -> None:
    """Register a plug-in (also registers its layout with ``lbf.serialize``).

    Raises:
        ValueError: the name or the model type is already registered with a
            different plug-in, or the model type is outside 128..255.
    """
    from lbf import serialize

    if not isinstance(plugin, ModelPlugin):
        raise TypeError("plugin must be a ModelPlugin")
    if isinstance(plugin.model_type, bool) or not isinstance(plugin.model_type, int) \
            or not serialize.TYPE_PLUGIN_MIN <= plugin.model_type <= 255:
        raise ValueError(f"plug-in model types are 128..255, got {plugin.model_type!r}")
    by_name = _PLUGINS_BY_NAME.get(plugin.name)
    by_type = _PLUGINS_BY_TYPE.get(plugin.model_type)
    if (by_name is not None and by_name != plugin) or (by_type is not None and by_type != plugin):
        raise ValueError(
            f"plug-in name {plugin.name!r} or model type {plugin.model_type} is already "
            "registered with a different plug-in"
        )
    serialize.register_layout(plugin.model_type, plugin.layout)
    _PLUGINS_BY_NAME[plugin.name] = plugin
    _PLUGINS_BY_TYPE[plugin.model_type] = plugin


def load_plugin_module(module_name: str) -> None:
    """Import ``module_name`` and call its ``register()`` function, which must
    call :func:`register_plugin`. The module is found on ``sys.path``; the
    harness never adds a path itself.

    Raises:
        ImportError: the module cannot be imported.
        lbf.FormatError: it has no callable ``register``.
    """
    module = importlib.import_module(module_name)
    register = getattr(module, "register", None)
    if not callable(register):
        raise lbf.FormatError(f"plug-in module {module_name!r} has no callable register()")
    register()
