"""Config-driven runner: one model run in two stage processes, with manifest,
caches, assertions and path policy.

Holds the result-code hash, the halt conditions, the execution layout and
the path policy. The driver that claims model runs and launches the stage
processes is ``scripts/drive.py``.

A **model run** is one model at one (dataset, n, seed); it covers every
precision and every target of the config. It is executed as two fresh
processes:

* ``python -m lbf.run train ...``: builds or loads the cached data, trains,
  exports one model file per precision, writes the training curve and a
  manifest with status ``"trained"``;
* ``python -m lbf.run eval ...``: in the frozen evaluation environment, loads
  the model files, computes every score in chunks, and for each precision and
  target selects tau, builds and checks the filter, measures, and writes the
  rows, the per-tau tables and the final manifest (status ``"complete"``).

Test non-keys are read only by the evaluation stage.

Environment variables (all required; directories are created if missing):
``LBF_OUT`` (run outputs), ``LBF_DATA`` (datasets), ``LBF_CACHE`` (regenerable
caches). Path policy is enforced by :func:`check_dirs`.

There are no git calls anywhere in ``lbf/``: work trees are recognised by
their ``.git`` entry and the origin is read from the ``config`` file inside it.

Layouts of the run directory, the cache, the config and the manifest are in
``lbf/interfaces.py``.

This module imports neither torch nor any model module at import time; the
stage functions import them when they run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import lbf
from lbf.models import ModelSpec

CONFIG_SCHEMA = 1
MANIFEST_SCHEMA = 1

ENV_OUT = "LBF_OUT"
ENV_DATA = "LBF_DATA"
ENV_CACHE = "LBF_CACHE"

#: Normalised ``owner/repo`` of the public repository. Outputs are
#: never written inside a work tree whose origin is this repository.
PUBLIC_OWNER_REPO = "yaatehr/learnedbloomfilter"
#: Files at the top of every checkout of this code (path policy).
PACKAGE_MARKERS = ("lbf/interfaces.py", "lbf/protocol.py", "scripts/drive.py")
#: How many local-path origins the path policy follows from a work tree.
PUBLIC_ORIGIN_DEPTH = 8

#: Files whose bytes make up the result-code hash, relative to the
#: package directory, in hash order. ``models`` stands for every ``*.py`` file
#: under ``lbf/models`` in ascending path order.
RESULT_CODE_FILES = (
    "data.py", "encode.py", "models", "serialize.py", "bloom.py",
    "protocol.py", "stats.py", "train.py",
)

VARIANT_STANDARD = "standard"
#: The filter is built for keys the model was not trained on: the filter's
#: keys are K_n (the first n keys of the seed's permutation, as in the
#: standard variant) and the model is trained on all other keys.
VARIANT_UNSEEN = "unseen"
#: Variants a schema-1 config may name.
VARIANTS = (VARIANT_STANDARD, VARIANT_UNSEEN)

#: Seeds reserved for reporting runs. A config that is not marked
#: ``reporting`` may name them (a draft of a reporting config validates), but
#: it does not start: results at these seeds are made only by configs marked
#: ``reporting``, which run from a pinned checkout under a commit id. Trial
#: and smoke runs use other seeds (:func:`check_startable`).
REPORTING_SEEDS = (101, 102, 103, 104, 105)

STATUS_TRAINED = "trained"
STATUS_COMPLETE = "complete"

#: The throughput guard stops with an error below this fraction of the
#: reference rate recorded in the config.
THROUGHPUT_GUARD_FRACTION = 0.5

#: A lock older than this many seconds is reclaimed.
LOCK_MAX_AGE_S = 3 * 3600

#: The only thread count and scoring chunk a schema-1 config may state.
THREADS = 1
SCORE_CHUNK = 256

#: Short precision names used in file names.
PRECISION_SHORT = {lbf.PRECISION_FLOAT32: "f32", lbf.PRECISION_INT8: "i8"}

#: Names a dataset may not have, because they are directories of ``runs/``.
RESERVED_DATASET_NAMES = ("superseded",)

KEEP_ALL = "all"
KEEP_NONE = "none"

#: Columns of a metrics row that are timings: a rescore does not compare them.
TIMING_COLUMNS = ("train_seqs_per_s", "train_wall_s", "eval_wall_s")

#: Rescore under another evaluation environment: the counts of a
#: rebuilt cell must be within ``max(RESCORE_ABS, RESCORE_REL * committed)``.
RESCORE_ABS = 3
RESCORE_REL = 0.001

RESCORE_SAME = "same eval_env"
RESCORE_OTHER = "different eval_env"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_HALT = 3

_CONFIG_KEYS = (
    "schema", "name", "reporting", "variant", "label", "dataset", "split", "seeds",
    "key_counts", "targets", "delta", "models", "training", "runtime", "keep_filters",
)
_RUNTIME_KEYS = ("threads", "score_chunk", "train_vars", "eval_vars", "throughput_reference")
_SELECTOR_KEYS = ("n", "seed", "model")
_NAME_RE = re.compile(r"[a-z0-9_]+")
_CURVE_COLUMNS = ("step", "loss", "accuracy", "lr")
#: Rows scored per call of a scorer: a multiple of the scoring chunk, so that
#: blocking never changes which rows share a chunk.
_SCORE_BLOCK = SCORE_CHUNK * 512


class ThroughputError(lbf.LBFError):
    """A model run trained below the throughput guard."""


class HaltCondition(lbf.LBFError):
    """A halt condition was met; reporting runs stop until it is
    explained."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _jsonable(value: Any) -> Any:
    """A JSON-serialisable copy: numpy scalars become Python numbers, tuples
    lists, fractions ``"a/b"``, and a float that is not finite its ``repr``."""
    import numpy as np

    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write a {type(value).__name__} to a manifest")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Configs and hashes
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> bytes:
    """Canonical JSON bytes: ``json.dumps(obj, sort_keys=True,
    separators=(",", ":"), ensure_ascii=True, allow_nan=False)`` encoded as
    ASCII."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_key_count(value: Any, where: str) -> None:
    if value == "all" and isinstance(value, str):
        return
    if not _is_int(value) or value < 1:
        raise lbf.FormatError(f"{where}: a key count is a positive integer or \"all\", got {value!r}")


def validate_config(config: Any) -> None:
    """Validate an experiment config object (schema in ``lbf/interfaces.py``).

    Raises:
        lbf.FormatError: naming the first invalid key.
    """
    from lbf import data, envcheck, models, protocol, train

    if not isinstance(config, Mapping):
        raise lbf.FormatError("a config must be a JSON object")
    for key in _CONFIG_KEYS:
        if key not in config:
            raise lbf.FormatError(f"config: missing key {key!r}")
    unknown = sorted(set(config) - set(_CONFIG_KEYS))
    if unknown:
        raise lbf.FormatError(f"config: unknown key {unknown[0]!r}")
    if not _is_int(config["schema"]) or config["schema"] != CONFIG_SCHEMA:
        raise lbf.FormatError(f"config key 'schema': expected {CONFIG_SCHEMA}, got {config['schema']!r}")
    name = config["name"]
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise lbf.FormatError(f"config key 'name': must match [a-z0-9_]+, got {name!r}")
    if not isinstance(config["reporting"], bool):
        raise lbf.FormatError("config key 'reporting': must be true or false")
    if config["variant"] not in VARIANTS or not isinstance(config["variant"], str):
        raise lbf.FormatError(f"config key 'variant': expected one of {VARIANTS}, got {config['variant']!r}")
    if not isinstance(config["label"], str) or "\n" in config["label"] or "\r" in config["label"]:
        raise lbf.FormatError("config key 'label': must be a one-line string")

    try:
        data.check_dataset_spec(config["dataset"])
    except lbf.FormatError as error:
        raise lbf.FormatError(f"config key 'dataset': {error}") from error
    dataset_name = config["dataset"]["name"]
    if not isinstance(dataset_name, str) or not dataset_name or dataset_name in RESERVED_DATASET_NAMES \
            or dataset_name.startswith((".", "-")):
        raise lbf.FormatError(f"config key 'dataset': the name {dataset_name!r} cannot be used")

    split = config["split"]
    if not isinstance(split, Mapping) or set(split) != {"type"} or split["type"] not in data.SPLIT_TYPES:
        raise lbf.FormatError(f"config key 'split': expected {{\"type\": one of {data.SPLIT_TYPES}}}")

    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise lbf.FormatError("config key 'seeds': must be a non-empty list")
    for seed in seeds:
        if not _is_int(seed) or not 0 <= seed < 2 ** 64:
            raise lbf.FormatError(f"config key 'seeds': {seed!r} is not an integer in [0, 2**64)")
    if len(set(seeds)) != len(seeds):
        raise lbf.FormatError("config key 'seeds': a seed is listed twice")

    key_counts = config["key_counts"]
    if not isinstance(key_counts, list) or not key_counts:
        raise lbf.FormatError("config key 'key_counts': must be a non-empty list")
    for count in key_counts:
        _check_key_count(count, "config key 'key_counts'")
    if len({str(count) for count in key_counts}) != len(key_counts):
        raise lbf.FormatError("config key 'key_counts': an entry is listed twice")
    if config["variant"] == VARIANT_UNSEEN and "all" in key_counts:
        raise lbf.FormatError(
            "config key 'key_counts': the unseen variant trains on the keys outside the filter, "
            "so \"all\" cannot be a key count"
        )

    targets = config["targets"]
    if not isinstance(targets, list) or not targets:
        raise lbf.FormatError("config key 'targets': must be a non-empty list")
    parsed = []
    for text in targets:
        if not isinstance(text, str):
            raise lbf.FormatError(f"config key 'targets': {text!r} is not a string \"a/b\"")
        try:
            parsed.append(protocol.parse_target(text))
        except ValueError as error:
            raise lbf.FormatError(f"config key 'targets': {error}") from error
    if len(set(parsed)) != len(parsed):
        raise lbf.FormatError("config key 'targets': a target is listed twice")

    delta = config["delta"]
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
        raise lbf.FormatError(f"config key 'delta': must be a finite non-negative number, got {delta!r}")

    entries = config["models"]
    if not isinstance(entries, list) or not entries:
        raise lbf.FormatError("config key 'models': must be a non-empty list")
    names = []
    for entry in entries:
        try:
            spec = models.spec_from_config(entry)
        except lbf.FormatError as error:
            raise lbf.FormatError(f"config key 'models': {error}") from error
        names.append(spec.name)
        for count in spec.key_counts or ():
            if count not in key_counts:
                raise lbf.FormatError(
                    f"config key 'models': model {spec.name} lists the key count {count!r}, "
                    "which is not in 'key_counts'"
                )
    if len(set(names)) != len(names):
        raise lbf.FormatError("config key 'models': a model name is used twice")

    try:
        train.train_config_from(config["training"])
    except lbf.FormatError as error:
        raise lbf.FormatError(f"config key 'training': {error}") from error

    runtime = config["runtime"]
    if not isinstance(runtime, Mapping) or set(runtime) != set(_RUNTIME_KEYS):
        raise lbf.FormatError(f"config key 'runtime': expected exactly the fields {_RUNTIME_KEYS}")
    if not _is_int(runtime["threads"]) or runtime["threads"] != THREADS:
        raise lbf.FormatError(f"config key 'runtime': threads must be {THREADS}")
    if not _is_int(runtime["score_chunk"]) or runtime["score_chunk"] != SCORE_CHUNK:
        raise lbf.FormatError(f"config key 'runtime': score_chunk must be {SCORE_CHUNK}")
    for stage in envcheck.STAGES:
        try:
            envcheck.stage_vars(stage, runtime)
        except lbf.FormatError as error:
            raise lbf.FormatError(f"config key 'runtime': {error}") from error
    reference = runtime["throughput_reference"]
    if not isinstance(reference, Mapping):
        raise lbf.FormatError("config key 'runtime': throughput_reference must be an object")
    for model_name, rate in reference.items():
        if model_name not in names:
            raise lbf.FormatError(
                f"config key 'runtime': throughput_reference names {model_name!r}, which is not a model"
            )
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise lbf.FormatError(
                f"config key 'runtime': the throughput reference of {model_name} must be a positive number"
            )

    keep = config["keep_filters"]
    if isinstance(keep, str):
        if keep not in (KEEP_ALL, KEEP_NONE):
            raise lbf.FormatError("config key 'keep_filters': expected \"all\", \"none\" or a list of selectors")
    elif isinstance(keep, list):
        for selector in keep:
            if not isinstance(selector, Mapping) or set(selector) != set(_SELECTOR_KEYS):
                raise lbf.FormatError(
                    f"config key 'keep_filters': a selector has exactly the fields {_SELECTOR_KEYS}"
                )
            _check_key_count(selector["n"], "config key 'keep_filters'")
            if selector["n"] not in key_counts:
                raise lbf.FormatError("config key 'keep_filters': a selector names a key count that is not run")
            if selector["seed"] not in seeds or not _is_int(selector["seed"]):
                raise lbf.FormatError("config key 'keep_filters': a selector names a seed that is not run")
            if selector["model"] not in names:
                raise lbf.FormatError("config key 'keep_filters': a selector names an unknown model")
    else:
        raise lbf.FormatError("config key 'keep_filters': expected \"all\", \"none\" or a list of selectors")


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate an experiment config (schema in
    ``lbf/interfaces.py``).

    Every key of the schema is required and unknown keys are rejected, so a
    frozen config states everything that affects results.

    Raises:
        FileNotFoundError.
        lbf.FormatError: naming the first invalid key.
    """
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise lbf.FormatError(f"{path}: not valid JSON ({error})") from error
    try:
        validate_config(config)
    except lbf.FormatError as error:
        raise lbf.FormatError(f"{path}: {error}") from error
    return config


def check_startable(config: Mapping[str, Any], code_commit: str | None) -> None:
    """The two rules for starting model runs of a (valid) config:

    * a config marked ``reporting`` needs the commit id of the run checkout;
    * a config that is not marked ``reporting`` must not name a seed of
      :data:`REPORTING_SEEDS`, so that no cell of a reporting grid is
      computed, and seen, by a trial or smoke run.

    Raises:
        lbf.FormatError.
    """
    if config["reporting"]:
        if not code_commit:
            raise lbf.FormatError(
                "a reporting config does not start without the commit id of the run checkout (--commit)"
            )
        return
    reserved = sorted(set(config["seeds"]) & set(REPORTING_SEEDS))
    if reserved:
        raise lbf.FormatError(
            f"config {config['name']!r} is not marked reporting and names the reporting seed(s) "
            f"{', '.join(str(seed) for seed in reserved)}: it does not start. Seeds "
            f"{REPORTING_SEEDS[0]}-{REPORTING_SEEDS[-1]} are run only by reporting configs; use another seed"
        )


def config_hash(config: Mapping[str, Any]) -> str:
    """SHA-256 (64 hex digits) of :func:`canonical_json` of the whole config.
    The thread setting and the stage variables are part of the config and so
    of this hash."""
    return hashlib.sha256(canonical_json(config)).hexdigest()


def result_code_files(package_dir: Path | None = None) -> list[Path]:
    """The files of :data:`RESULT_CODE_FILES` in hash order (``models``
    expanded to its ``*.py`` files in ascending relative POSIX path order)."""
    package = Path(lbf.__file__).resolve().parent if package_dir is None else Path(package_dir)
    files: list[Path] = []
    for name in RESULT_CODE_FILES:
        entry = package / name
        if entry.is_dir():
            files.extend(sorted(entry.rglob("*.py"), key=lambda f: f.relative_to(package).as_posix()))
        else:
            files.append(entry)
    return files


def result_code_hash(package_dir: Path | None = None) -> str:
    """Result-code hash: SHA-256 over the files of
    :data:`RESULT_CODE_FILES`. For each file in order the hash input is its
    path relative to the package directory in POSIX form as UTF-8, one zero
    byte, its length as an 8-byte little-endian unsigned integer, and its
    bytes.

    Args:
        package_dir: directory of the ``lbf`` package; ``None`` means the one
            this module was imported from.

    Returns:
        64 lower-case hex digits.
    """
    package = Path(lbf.__file__).resolve().parent if package_dir is None else Path(package_dir)
    digest = hashlib.sha256()
    for path in result_code_files(package):
        content = path.read_bytes()
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(len(content).to_bytes(8, "little"))
        digest.update(content)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelRun:
    """Identity of one model run.

    Attributes:
        experiment: the config's ``name``.
        dataset: the config's ``dataset.name``.
        n: key-grid entry as written in the config (an integer or ``"all"``).
        seed: run seed.
        model: the model's spec.
        variant: the config's ``variant``.
    """

    experiment: str
    dataset: str
    n: int | str
    seed: int
    model: ModelSpec
    variant: str = VARIANT_STANDARD


def enumerate_model_runs(config: Mapping[str, Any]) -> list[ModelRun]:
    """All model runs of a config, in the fixed order: seeds as listed, then
    key counts as listed, then models as listed (a model with ``key_counts``
    runs only at those entries)."""
    from lbf import models

    specs = [models.spec_from_config(entry) for entry in config["models"]]
    runs = []
    for seed in config["seeds"]:
        for count in config["key_counts"]:
            for spec in specs:
                if spec.key_counts is not None and count not in spec.key_counts:
                    continue
                runs.append(ModelRun(config["name"], config["dataset"]["name"], count, seed, spec, config["variant"]))
    return runs


def find_model_run(config: Mapping[str, Any], n: int | str, seed: int, model: str) -> ModelRun:
    """The model run of a config with the given grid entry, seed and model
    name.

    Raises:
        lbf.FormatError: the config has no such model run.
    """
    for run in enumerate_model_runs(config):
        if run.n == n and type(run.n) is type(n) and run.seed == seed and run.model.name == model:
            return run
    raise lbf.FormatError(f"the config has no model run with n = {n!r}, seed = {seed!r}, model = {model!r}")


# ---------------------------------------------------------------------------
# Directories and path policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dirs:
    """Resolved directories of a process.

    Attributes:
        out: ``LBF_OUT``; run directories are ``out/runs/...``.
        data: ``LBF_DATA``; stored datasets are ``data/<dataset path>``.
        cache: ``LBF_CACHE``.
    """

    out: Path
    data: Path
    cache: Path


def normalize_owner_repo(url: str) -> str:
    """Normalised ``owner/repo`` of a git URL: the last two path components,
    lower-cased, without a trailing ``/`` or ``.git``; scheme and host are
    ignored. Works for ``https://host/owner/repo.git``, ``git@host:owner/repo``
    and proxy forms with extra leading path components."""
    text = url.strip().lower()
    while text.endswith("/"):
        text = text[:-1]
    if text.endswith(".git"):
        text = text[:-4]
    while text.endswith("/"):
        text = text[:-1]
    if "://" in text:
        text = text.split("://", 1)[1]
        text = text.split("/", 1)[1] if "/" in text else ""
    elif ":" in text.split("/", 1)[0]:
        # scp-like form: [user@]host:path
        text = text.split(":", 1)[1]
    parts = [part for part in text.split("/") if part]
    return "/".join(parts[-2:])


def _ancestors(path: Path) -> list[Path]:
    """``path`` resolved (symlinks followed as far as the path exists) and all
    its parents, nearest first."""
    resolved = Path(os.path.realpath(path))
    return [resolved, *resolved.parents]


def work_tree_of(path: Path) -> Path | None:
    """The nearest ancestor of ``path`` (itself included, symlinks resolved)
    that contains a ``.git`` entry (directory or file), or ``None``."""
    for directory in _ancestors(Path(path)):
        if os.path.lexists(directory / ".git"):
            return directory
    return None


def _work_trees_containing(path: Path) -> list[Path]:
    """Every ancestor of ``path`` (itself included) with a ``.git`` entry."""
    return [directory for directory in _ancestors(Path(path)) if os.path.lexists(directory / ".git")]


def _git_dir(work_tree: Path) -> Path | None:
    entry = Path(work_tree) / ".git"
    if entry.is_dir():
        return entry
    try:
        text = entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("gitdir:"):
            target = Path(line[len("gitdir:"):].strip())
            return target if target.is_absolute() else (Path(work_tree) / target)
    return None


_SECTION_RE = re.compile(r"^\s*\[\s*([A-Za-z0-9.-]+)(?:\s+\"((?:[^\"\\]|\\.)*)\")?\s*\]")


def _common_git_dir(work_tree: Path) -> Path | None:
    """The directory that holds the git ``config`` of a work tree (following a
    ``.git`` file's ``gitdir:`` and a linked work tree's ``commondir``)."""
    git_dir = _git_dir(Path(work_tree))
    if git_dir is None:
        return None
    common = git_dir / "commondir"
    if common.is_file():
        try:
            target = Path(common.read_text(encoding="utf-8", errors="replace").strip())
        except OSError:
            target = None
        if target is not None:
            git_dir = target if target.is_absolute() else (git_dir / target)
    return git_dir


def _config_origin_url(git_dir: Path) -> str | None:
    """The ``url`` of the ``origin`` remote in the ``config`` file of a git
    directory, as written; ``None`` if there is none."""
    try:
        text = (Path(git_dir) / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_origin = False
    url = None
    for line in text.splitlines():
        section = _SECTION_RE.match(line)
        if section:
            in_origin = section.group(1).lower() == "remote" and section.group(2) == "origin"
            continue
        if in_origin:
            name, separator, value = line.partition("=")
            if separator and name.strip().lower() == "url":
                url = value.strip()
    return url


def origin_url(work_tree: Path) -> str | None:
    """The ``url`` of the ``origin`` remote of a work tree as its git
    ``config`` file has it; ``None`` if there is no origin."""
    git_dir = _common_git_dir(Path(work_tree))
    return None if git_dir is None else _config_origin_url(git_dir)


def origin_owner_repo(work_tree: Path) -> str | None:
    """Normalised ``owner/repo`` of the ``origin`` remote of a work tree, read
    from its git ``config`` file (following a ``.git`` file's ``gitdir:`` and a
    linked work tree's ``commondir``); ``None`` if there is no origin."""
    url = origin_url(work_tree)
    return None if url is None else normalize_owner_repo(url)


def _local_origin(url: str, base: Path) -> Path | None:
    """The directory a remote URL names on this file system, or ``None`` for
    a URL of another host. ``file://`` URLs and plain paths are local (a
    relative path is taken from ``base``); ``scheme://`` and the scp-like
    ``host:path`` are not."""
    text = url.strip()
    if text.lower().startswith("file://"):
        rest = text[len("file://"):]
        if not rest.startswith("/"):
            # file://host/path: only the local host names this file system.
            host, _, rest = rest.partition("/")
            if host.lower() != "localhost":
                return None
            rest = "/" + rest
        return Path(rest)
    if "://" in text:
        return None
    if ":" in text.split("/", 1)[0]:
        return None
    path = Path(os.path.expanduser(text))
    return path if path.is_absolute() else Path(base) / path


def _repository_at(path: Path) -> tuple[Path | None, Path | None]:
    """``(work tree or None, git directory or None)`` of the repository a
    local remote path names: a work tree (``path/.git``), a git directory
    (``path`` itself holds ``config``: a bare repository, or the ``.git``
    directory of a work tree, whose parent is then the work tree), or either
    under ``path + ".git"``."""
    for candidate in (Path(path), Path(str(path).rstrip("/") + ".git")):
        if os.path.lexists(candidate / ".git"):
            return candidate, _common_git_dir(candidate)
        if (candidate / "config").is_file():
            return (candidate.parent if candidate.name == ".git" else None), candidate
    return None, None


def holds_this_package(work_tree: Path) -> bool:
    """True iff the work tree is a checkout of this code: it has the files
    of :data:`PACKAGE_MARKERS` at its top. Such a tree is a copy of a public
    repository whatever remote it names."""
    return all((Path(work_tree) / marker).is_file() for marker in PACKAGE_MARKERS)


def is_public_tree(work_tree: Path, max_depth: int = PUBLIC_ORIGIN_DEPTH) -> bool:
    """True iff a work tree is a copy of the public repository:

    * it is a checkout of this code (:func:`holds_this_package`); or
    * its ``origin`` normalises to :data:`PUBLIC_OWNER_REPO` (exact
      comparison); or
    * its ``origin`` is a path on this file system (a clone of a clone) and
      the repository there is public by these rules, followed for at most
      ``max_depth`` steps. A chain longer than that counts as public: the
      rule refuses what it cannot establish.

    Only files are read; git is not called.
    """
    tree: Path | None = Path(work_tree)
    git_dir = _common_git_dir(tree)
    seen: set[str] = set()
    for _ in range(max_depth + 1):
        if tree is not None and holds_this_package(tree):
            return True
        if git_dir is None:
            return False
        identity = os.path.realpath(git_dir)
        if identity in seen:
            return False        # a cycle of local clones, none of them public
        seen.add(identity)
        url = _config_origin_url(git_dir)
        if url is None:
            return False
        if normalize_owner_repo(url) == PUBLIC_OWNER_REPO:
            return True
        base = tree if tree is not None else git_dir
        target = _local_origin(url, base)
        if target is None:
            return False
        tree, git_dir = _repository_at(target)
        if tree is None and git_dir is None:
            return False        # the origin is not there to be read
    return True


def check_output_dir(path: Path, code_dir: Path | None = None, what: str = "output directory") -> None:
    """The rule for a directory that receives results or data: it must not lie
    inside the work tree that contains the running code (``code_dir``;
    default: the directory of this package), nor inside any work tree that
    is a copy of the public repository (:func:`is_public_tree`: a checkout
    of this code, a tree whose origin is :data:`PUBLIC_OWNER_REPO`, or a
    local clone of such a tree).

    Raises:
        lbf.PathPolicyError: naming ``what`` and the path.
    """
    code = Path(lbf.__file__).resolve().parent if code_dir is None else Path(code_dir)
    code_tree = work_tree_of(code)
    trees = _work_trees_containing(Path(path))
    if code_tree is not None and code_tree in trees:
        raise lbf.PathPolicyError(
            f"{what} {str(path)!r} lies inside the work tree of the running code ({code_tree})"
        )
    for tree in trees:
        if is_public_tree(tree):
            raise lbf.PathPolicyError(
                f"{what} {str(path)!r} lies inside a work tree of the public repository ({tree})"
            )


def check_dirs(dirs: Dirs, code_dir: Path | None = None) -> None:
    """Enforce the path policy.

    * ``out`` and ``data`` must not lie inside the work tree that contains the
      running code (``code_dir``; default: the directory of this package), nor
      inside any work tree that is a copy of the public repository
      (:func:`is_public_tree`): :func:`check_output_dir`.
    * ``cache`` must not lie inside any git work tree.

    Raises:
        lbf.PathPolicyError: naming the offending variable and path.
    """
    check_output_dir(dirs.out, code_dir, ENV_OUT)
    check_output_dir(dirs.data, code_dir, ENV_DATA)
    tree = work_tree_of(dirs.cache)
    if tree is not None:
        raise lbf.PathPolicyError(f"{ENV_CACHE} {str(dirs.cache)!r} lies inside a git work tree ({tree})")


def resolve_dirs(environ: Mapping[str, str] | None = None, code_dir: Path | None = None) -> Dirs:
    """Read the three directory variables (default ``os.environ``), resolve
    them to absolute paths, apply :func:`check_dirs`, create them.

    Raises:
        lbf.PathPolicyError: a variable is unset or empty, or violates the
            policy.
    """
    source = os.environ if environ is None else environ
    resolved = {}
    for variable in (ENV_OUT, ENV_DATA, ENV_CACHE):
        value = source.get(variable)
        if not value:
            raise lbf.PathPolicyError(f"the environment variable {variable} is not set")
        resolved[variable] = Path(os.path.realpath(os.path.abspath(value)))
    dirs = Dirs(out=resolved[ENV_OUT], data=resolved[ENV_DATA], cache=resolved[ENV_CACHE])
    check_dirs(dirs, code_dir)
    for directory in (dirs.out, dirs.data, dirs.cache):
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def run_tree(dataset: str, variant: str) -> str:
    """Name of the directory under ``runs/`` (and prefix of lock and cache
    names) that holds the runs of a dataset under a variant: the dataset name
    for the standard variant, ``f"{dataset}.{variant}"`` otherwise. A dataset
    name contains no dot, so the two never collide."""
    return dataset if variant == VARIANT_STANDARD else f"{dataset}.{variant}"


def run_dir(dirs: Dirs, run: ModelRun, n_resolved: int) -> Path:
    """Run directory:
    ``dirs.out / "runs" / run_tree(run.dataset, run.variant) / str(n_resolved)
    / str(run.seed) / run.model.name``."""
    tree = run_tree(run.dataset, run.variant)
    return dirs.out / "runs" / tree / str(int(n_resolved)) / str(run.seed) / run.model.name


def experiment_manifest_path(dirs: Dirs, config: Mapping[str, Any]) -> Path:
    """Experiment manifest written by the driver:
    ``dirs.out / "runs" / run_tree(dataset name, variant) /
    f"experiment.{name}.json"``."""
    tree = run_tree(config["dataset"]["name"], config["variant"])
    return dirs.out / "runs" / tree / f"experiment.{config['name']}.json"


def key_sets(config: Mapping[str, Any], dataset: Any, split: Any, n: int) -> tuple[Any, Any]:
    """The keys of the filter and the keys the model is trained on, as index
    arrays into ``dataset.keys``: ``(filter_idx, train_idx)``.

    Standard variant: both are K_n (``lbf.data.key_subset``). Unseen variant:
    the filter's keys are K_n and the model's keys are all the others, in the
    order of the seed's key permutation; the two are checked to be disjoint
    and to cover the key list.

    Raises:
        lbf.DataAssertionError: the unseen variant with no key left to train
            on, or with overlapping key sets.
    """
    import numpy as np

    from lbf import data

    filter_idx = np.asarray(data.key_subset(split, n))
    if config["variant"] == VARIANT_STANDARD:
        return filter_idx, filter_idx
    train_idx = np.array(split.key_perm[int(n):], dtype=np.int64)
    if train_idx.shape[0] == 0:
        raise lbf.DataAssertionError(f"key count {n}: no key is left to train on in the unseen variant")
    total = int(split.key_perm.shape[0])
    if np.intersect1d(filter_idx, train_idx).shape[0] or filter_idx.shape[0] + train_idx.shape[0] != total:
        raise lbf.DataAssertionError("the filter's keys and the model's training keys are not a partition of the keys")
    return filter_idx, train_idx


# ---------------------------------------------------------------------------
# Manifest and resume
# ---------------------------------------------------------------------------


def read_manifest(directory: Path) -> dict[str, Any] | None:
    """The ``manifest.json`` of a run directory, or ``None`` if absent.

    Raises:
        lbf.FormatError: unreadable or of another schema.
    """
    path = Path(directory) / "manifest.json"
    if not path.exists():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise lbf.FormatError(f"{path}: unreadable manifest ({error})") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise lbf.FormatError(f"{path}: not a manifest of schema {MANIFEST_SCHEMA}")
    return manifest


def write_manifest(directory: Path, manifest: Mapping[str, Any]) -> None:
    """Write ``manifest.json`` atomically (temporary name, then rename), as
    indented JSON with sorted keys."""
    text = json.dumps(_jsonable(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    _write_bytes_atomic(Path(directory) / "manifest.json", text.encode("utf-8"))


def run_status(directory: Path, cfg_hash: str, code_hash: str, data_digest: str) -> str | None:
    """Resume state of a run directory: :data:`STATUS_COMPLETE` or
    :data:`STATUS_TRAINED` if its manifest has that status **and** the same
    config hash, result-code hash and ``data_sha256`` (``data_digest``: the
    digest of the dataset as it is now, :func:`current_data_digest`) and
    every file it lists exists with the recorded size; otherwise ``None``
    (the run is to be done again). A run made on a dataset that has since
    been replaced under the same name is therefore not resumed and not
    counted as complete."""
    directory = Path(directory)
    try:
        manifest = read_manifest(directory)
    except lbf.FormatError:
        return None
    if manifest is None or manifest.get("status") not in (STATUS_TRAINED, STATUS_COMPLETE):
        return None
    if manifest.get("config_hash") != cfg_hash or manifest.get("code_hash") != code_hash:
        return None
    recorded = manifest.get("dataset")
    if not isinstance(recorded, dict) or not data_digest or recorded.get("data_sha256") != data_digest:
        return None
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    for name, record in files.items():
        path = directory / name
        try:
            if not path.is_file() or path.stat().st_size != record["bytes"]:
                return None
        except (OSError, KeyError, TypeError):
            return None
    return manifest["status"]


def _file_records(directory: Path) -> dict[str, dict[str, Any]]:
    """``{relative POSIX path: {"bytes", "sha256"}}`` for every file kept in a
    run directory, the manifest itself and the rescore record excepted."""
    records = {}
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        relative = path.relative_to(directory).as_posix()
        if relative in ("manifest.json", "rescore.json"):
            continue
        records[relative] = {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    return records


# ---------------------------------------------------------------------------
# Locks and the pause flag (used by scripts/drive.py)
# ---------------------------------------------------------------------------


def lock_path(dirs: Dirs, run: ModelRun, n_resolved: int) -> Path:
    """Lock file of a model run:
    ``dirs.out / "locks" / f"{tree}__{n}__{seed}__{model}.lock"`` with
    ``tree = run_tree(run.dataset, run.variant)``."""
    tree = run_tree(run.dataset, run.variant)
    return dirs.out / "locks" / f"{tree}__{int(n_resolved)}__{run.seed}__{run.model.name}.lock"


def _process_start_ticks(pid: int) -> int | None:
    """Start time of a live process in clock ticks since boot (field 22 of
    ``/proc/<pid>/stat``); ``None`` where that cannot be read. Two processes
    that carry the same pid at different times differ in this value."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _lock_is_stale(path: Path, now: float) -> bool:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        pid, start = record["pid"], record["start_time"]
        if not _is_int(pid) or pid < 1 or isinstance(start, bool) or not isinstance(start, (int, float)):
            return True
    except (OSError, ValueError, KeyError, TypeError):
        return True
    if now - start > LOCK_MAX_AGE_S:
        return True
    if not _pid_alive(pid):
        return True
    # The pid is in use. If the lock recorded its owner's process start and
    # the process that now carries the pid started at another moment, the
    # owner is gone and its number was given to another process.
    recorded = record.get("proc_start")
    current = _process_start_ticks(pid)
    return _is_int(recorded) and current is not None and current != recorded


def acquire_lock(path: Path, now: float | None = None) -> bool:
    """Try to claim a lock.

    The lock file is JSON ``{"pid": int, "start_time": float, "proc_start":
    int | null}``: the owner's pid, the time the lock was taken (seconds since
    the epoch) and the owner's process start in clock ticks since boot where
    the system reports it. An existing lock is reclaimed (replaced
    atomically) when its pid is not a live process, when it is older than
    :data:`LOCK_MAX_AGE_S`, or when its pid now belongs to a process with
    another process start; an unreadable lock file counts as stale. Claims
    are serialised by an advisory lock on a guard file beside the lock files,
    so two processes cannot both reclaim the same stale lock.

    Args:
        path: lock file.
        now: current time for the age test (default ``time.time()``).

    Returns:
        True if this process now holds the lock.
    """
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    moment = time.time() if now is None else float(now)
    payload = json.dumps(
        {"pid": os.getpid(), "start_time": moment, "proc_start": _process_start_ticks(os.getpid())}
    ).encode("ascii")
    with open(path.parent / ".guard", "a+b") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.lexists(path) and not _lock_is_stale(path, moment):
                return False
            _write_bytes_atomic(path, payload)
            return True
        finally:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def release_lock(path: Path) -> None:
    """Remove a lock held by this process (no error if it is gone; a lock
    owned by another pid is left alone)."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(record, dict) and record.get("pid") == os.getpid():
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def tie_to_parent(parent_pid: int) -> str:
    """Make this process end when the process that started it ends.

    A stage process works under a lock that its driver holds. If the driver
    is killed outright, its lock becomes reclaimable while the stage would
    still be writing the run directory; a stage tied to its driver ends
    instead (SIGTERM, the same signal the driver sends when it is stopped).

    Where the kernel offers it (Linux ``PR_SET_PDEATHSIG``) the signal is
    requested there; elsewhere a daemon thread looks at the parent pid once
    a second. In both cases the parent is checked once more afterwards, so a
    parent that ended before the request was in place is noticed.

    Args:
        parent_pid: pid of the driver, as it passed it on the command line.

    Returns:
        ``"pdeathsig"`` or ``"poll"``: the mechanism in use.

    Raises:
        lbf.EnvironmentMismatch: the parent of this process is not
            ``parent_pid`` (the driver is gone already, or the process was
            not started by it).
    """
    import signal

    mechanism = "poll"
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_PDEATHSIG = 1
        if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0) == 0:
            mechanism = "pdeathsig"
    except (OSError, AttributeError, ImportError):
        pass
    if mechanism == "poll":
        import threading

        def watch() -> None:
            while os.getppid() == parent_pid:
                time.sleep(1.0)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=watch, name="parent-watch", daemon=True).start()
    if os.getppid() != int(parent_pid):
        raise lbf.EnvironmentMismatch(
            f"this stage process was started for the driver with pid {parent_pid}, which is not its parent "
            f"(pid {os.getppid()}): the driver has ended"
        )
    return mechanism


def pause_requested(dirs: Dirs, worker: int | None = None) -> bool:
    """True iff the pause flag exists: the file ``dirs.out / "PAUSE"`` (all
    workers) or ``dirs.out / f"PAUSE.{worker}"`` (one worker). A worker
    honours it between model runs: it finishes its run and claims no other."""
    if (dirs.out / "PAUSE").exists():
        return True
    return worker is not None and (dirs.out / f"PAUSE.{worker}").exists()


# ---------------------------------------------------------------------------
# Cache (regenerable; layout in lbf/interfaces.py)
# ---------------------------------------------------------------------------


def _save_npy_atomic(path: Path, array: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _load_npy(path: Path) -> Any:
    """A cached array, memory-mapped read-only (an empty array is read into
    memory, because an empty file cannot be mapped)."""
    import numpy as np

    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except ValueError:
        return np.load(path, allow_pickle=False)


def _cached_array(path: Path, build: Callable[[], Any]) -> Any:
    if not path.exists():
        _save_npy_atomic(path, build())
    return _load_npy(path)


def _cached_directory(final: Path, write: Callable[[Path], None]) -> None:
    """Create ``final`` by writing into a temporary sibling and renaming it.
    If another process creates it first, its copy is kept."""
    if final.exists():
        return
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{final.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        write(tmp)
        try:
            os.rename(tmp, final)
        except OSError:
            if not final.exists():
                raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def data_sha256(dataset_meta: Mapping[str, Any]) -> str:
    """The ``data_sha256`` of a dataset: SHA-256 of :func:`canonical_json` of
    the digests recorded in its metadata (the string lists and, for a dataset
    with groups, the group names, the group-id arrays and the grouping
    parameters)."""
    return hashlib.sha256(canonical_json(dataset_meta["digests"])).hexdigest()


def _generated_key(spec: Mapping[str, Any], run_seed: int, dirs: Dirs) -> str:
    """Identity of a generated dataset: the spec, the seed it depends on, the
    code that generates it and, for a sampled list, the bytes of that list."""
    from lbf import data, synth_timestamps

    digest = hashlib.sha256()
    digest.update(canonical_json(spec))
    digest.update(b"\x00")
    digest.update(str(run_seed if data.dataset_is_seed_dependent(spec) else "").encode("ascii"))
    for module in (data, synth_timestamps):
        digest.update(b"\x00")
        digest.update(Path(module.__file__).read_bytes())
    if "path" in spec:
        stem = dirs.data / spec["path"]
        for suffix in (".bin", ".off.npy"):
            digest.update(b"\x00")
            digest.update(_sha256_file(stem.with_name(stem.name + suffix)).encode("ascii"))
    return digest.hexdigest()[:24]


def cache_root(dirs: Dirs, dataset_name: str, data_digest: str, code_hash: str) -> Path:
    """Cache directory of one dataset under one result code:
    ``dirs.cache / f"{name}-{data_sha256[:12]}-{code_hash[:12]}"``. A change
    of the result code therefore never reuses a cached split, feature,
    digest, bootstrap or score array."""
    return dirs.cache / f"{dataset_name}-{data_digest[:12]}-{code_hash[:12]}"


def load_run_dataset(config: Mapping[str, Any], run_seed: int, dirs: Dirs, code_hash: str) -> tuple[Any, str, Path]:
    """The dataset of a config for one run seed, its ``data_sha256`` and its
    cache directory. Stored datasets are read from ``LBF_DATA`` (digests
    verified); generated ones are built once, stored in the cache and read
    back from there (digests verified on every load).
    """
    from lbf import data

    spec = config["dataset"]
    if spec["kind"] == "stored":
        dataset = data.get_dataset(spec, run_seed, dirs.data)
        digest = data_sha256(dataset.meta)
        return dataset, digest, cache_root(dirs, dataset.name, digest, code_hash)

    pointer = dirs.cache / "generated" / f"{spec['name']}-{_generated_key(spec, run_seed, dirs)}.json"
    if pointer.exists():
        try:
            digest = json.loads(pointer.read_text(encoding="ascii"))["data_sha256"]
            root = cache_root(dirs, spec["name"], digest, code_hash)
            if (root / "dataset" / "meta.json").exists():
                dataset = data.load_dataset(root / "dataset")
                if data_sha256(dataset.meta) == digest:
                    return dataset, digest, root
        except (ValueError, KeyError, TypeError, lbf.FormatError):
            pass
    built = data.get_dataset(spec, run_seed, dirs.data)
    digest = data_sha256(built.meta)
    root = cache_root(dirs, built.name, digest, code_hash)
    _cached_directory(root / "dataset", lambda tmp: data.save_dataset(built, tmp))
    _write_bytes_atomic(pointer, canonical_json({"data_sha256": digest}))
    return data.load_dataset(root / "dataset"), digest, root


def current_data_digest(config: Mapping[str, Any], run_seed: int, dirs: Dirs, code_hash: str | None = None) -> str:
    """The ``data_sha256`` of a config's dataset for a run seed as the
    dataset is now. For a stored dataset it is formed from the digests in
    its ``meta.json`` without reading the lists (every stage process verifies
    the files against these digests when it loads the dataset); a generated
    dataset is loaded or built as :func:`load_run_dataset` does.

    Raises:
        lbf.FormatError: a stored dataset without a readable ``meta.json`` of
            the current dataset schema.
    """
    from lbf import data

    spec = config["dataset"]
    if spec["kind"] == "stored":
        meta_path = dirs.data / spec["path"] / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="ascii"))
            if meta["schema"] != data.DATASET_SCHEMA:
                raise ValueError(f"schema {meta['schema']!r}, expected {data.DATASET_SCHEMA}")
            if not isinstance(meta["digests"], dict) or not meta["digests"]:
                raise ValueError("no digests")
            return data_sha256(meta)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise lbf.FormatError(f"{meta_path}: no data digest ({error})") from error
    _, digest, _ = load_run_dataset(config, run_seed, dirs, code_hash or result_code_hash())
    return digest


def key_count_total(config: Mapping[str, Any], run_seed: int, dirs: Dirs, code_hash: str | None = None) -> int:
    """Size of the key population of a config for a run seed (what the grid
    entry ``"all"`` resolves to). A stored dataset is answered from its
    ``meta.json`` without reading the lists."""
    spec = config["dataset"]
    if spec["kind"] == "stored":
        meta_path = dirs.data / spec["path"] / "meta.json"
        try:
            return int(json.loads(meta_path.read_text(encoding="ascii"))["n_keys"])
        except (ValueError, KeyError, TypeError) as error:
            raise lbf.FormatError(f"{meta_path}: no key count ({error})") from error
    dataset, _, _ = load_run_dataset(config, run_seed, dirs, code_hash or result_code_hash())
    return len(dataset.keys)


def _load_split(config: Mapping[str, Any], dataset: Any, run_seed: int, root: Path) -> Any:
    from lbf import data

    split_type = config["split"]["type"]
    directory = root / f"seed{run_seed}" / f"split-{split_type}"

    def write(tmp: Path) -> None:
        try:
            split = data.make_split(dataset, run_seed, split_type)
        except ValueError as error:
            raise lbf.FormatError(f"config key 'split': {error}") from error
        data.save_split(split, tmp)

    _cached_directory(directory, write)
    split = data.load_split(directory)
    if split.seed != run_seed or split.split_type != split_type:
        raise lbf.FormatError(f"{directory}: the cached split is for another seed or split type")
    return split


def _list_strings(dataset: Any, list_name: str) -> Any:
    if list_name == "keys":
        return dataset.keys
    if list_name == "nonkeys":
        return dataset.nonkeys
    return dataset.extras[list_name[len("extra_"):]]


def _features(root: Path, featurizer: Any, dataset: Any, list_name: str) -> tuple[Any, ...]:
    """Cached features of one whole list of the dataset, in list order."""
    directory = root / "features" / featurizer.feature_id
    marker = directory / f"{list_name}.json"
    strings = _list_strings(dataset, list_name)
    if not marker.exists():
        arrays = featurizer.featurize(strings)
        for i, array in enumerate(arrays):
            _save_npy_atomic(directory / f"{list_name}.{i}.npy", array)
        _write_bytes_atomic(marker, canonical_json({"arrays": len(arrays), "rows": len(strings)}))
    record = json.loads(marker.read_text(encoding="ascii"))
    arrays = tuple(_load_npy(directory / f"{list_name}.{i}.npy") for i in range(record["arrays"]))
    if record["rows"] != len(strings) or any(array.shape[0] != len(strings) for array in arrays):
        raise lbf.FormatError(f"{directory}: cached features of {list_name} do not match the list")
    return arrays


def _take_rows(features: Sequence[Any], index: Any) -> tuple[Any, ...]:
    import numpy as np

    if index is None:
        return tuple(np.ascontiguousarray(array) for array in features)
    return tuple(np.ascontiguousarray(array[index]) for array in features)


def _digests(root: Path, dataset: Any, run_seed: int, list_name: str) -> Any:
    from lbf import bloom

    path = root / f"seed{run_seed}" / f"digests_{list_name}.npy"
    array = _cached_array(path, lambda: bloom.hash_digests(_list_strings(dataset, list_name), run_seed))
    if array.shape != (len(_list_strings(dataset, list_name)), 2):
        raise lbf.FormatError(f"{path}: cached digests do not match the list")
    return array


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _stage_fingerprint(stage: str, probes: Mapping[str, Any] | None) -> dict[str, Any]:
    """The fingerprint a stage writes to its manifest. The probes are the ones
    the driver ran in this stage's environment at the start of its invocation
    (``probes[stage]``), provided this process agrees with that probe process
    on every static field; without them the stage runs the probes itself."""
    from lbf import envcheck

    if probes is None or stage not in probes:
        result = envcheck.fingerprint(stage, run_probes=True)
        result["probe_source"] = "stage process"
        return result
    static = envcheck.fingerprint(stage, run_probes=False)
    given = probes[stage]
    if not envcheck.same_static_environment(static, given):
        different = [
            name for name in envcheck.STATIC_FINGERPRINT_FIELDS if static.get(name) != given.get(name)
        ]
        raise lbf.EnvironmentMismatch(
            f"the {stage} stage process differs from the process that ran the probes in: {different}"
        )
    for name in ("digest", "env_id", "chunk_invariant"):
        if name not in given:
            raise lbf.EnvironmentMismatch(f"the probe record of the {stage} stage has no {name!r}")
        static[name] = given[name]
    static["probe_source"] = "driver invocation"
    return static


def _enter_stage(stage: str, config: Mapping[str, Any], code_commit: str | None) -> None:
    from lbf import envcheck

    envcheck.set_single_thread(strict_env=True)
    envcheck.assert_stage_environment(stage, config["runtime"])
    validate_config(config)
    check_startable(config, code_commit)


def _budget_limited(flag: str) -> bool:
    return bool(flag)


def _supersede(dirs: Dirs, directory: Path, experiment: str) -> None:
    """Empty a run directory before it is trained again. A directory that
    holds rows is moved to ``runs/superseded/<code hash>-<config hash>/...``
    (superseded rows are kept); anything else is removed.

    Raises:
        lbf.FormatError: the directory holds the rows of another experiment.
            Two experiments never share a run directory: one would replace
            the other's rows each time it ran.
    """
    if not directory.exists():
        return
    manifest = None
    try:
        manifest = read_manifest(directory)
    except lbf.FormatError:
        pass
    if manifest is not None and (directory / "rows.csv").exists():
        if manifest.get("experiment") != experiment:
            raise lbf.FormatError(
                f"{directory} holds the rows of experiment {manifest.get('experiment')!r}; experiment "
                f"{experiment!r} needs another dataset name for the same (n, seed, model)"
            )
        tag = f"{str(manifest.get('code_hash'))[:12]}-{str(manifest.get('config_hash'))[:12]}"
        relative = directory.relative_to(dirs.out / "runs")
        target = dirs.out / "runs" / "superseded" / tag / relative
        suffix = 1
        while target.exists():
            suffix += 1
            target = dirs.out / "runs" / "superseded" / f"{tag}.{suffix}" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        os.rename(directory, target)
        return
    shutil.rmtree(directory)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    from lbf import report

    _write_bytes_atomic(path, report.csv_text(header, rows).encode("utf-8"))


def assert_charged_bits(total_bits: int, model_path: Path, filter_path: Path) -> None:
    """Size assertion: the charged T of a cell must equal 8 x the
    on-disk bytes of its model file plus its filter file.

    Raises:
        lbf.SizeAssertionError.
    """
    on_disk = 8 * (os.path.getsize(model_path) + os.path.getsize(filter_path))
    if int(total_bits) != on_disk:
        raise lbf.SizeAssertionError(
            f"charged T = {int(total_bits)} bits, but the model file and the filter file "
            f"hold {on_disk} bits ({model_path.name}, {filter_path.name})"
        )


def train_stage(
    config: Mapping[str, Any],
    run: ModelRun,
    dirs: Dirs,
    code_commit: str | None = None,
    probes: Mapping[str, Any] | None = None,
) -> Path:
    """Training stage of one model run (call from a fresh process).

    Steps: thread settings and stage-environment check; refuse a ``reporting``
    config without ``code_commit``; dataset, split and features from the cache
    (built on first use); the per-cell data assertions
    (``lbf.data.check_cell``); ``lbf.models.build_model`` under the init seed;
    ``lbf.train.train`` on the keys K_n (in the order of the seed's key
    permutation) and the training non-keys only; one model file per precision;
    training curve; throughput guard; manifest with status ``"trained"`` and
    the training-stage fingerprint.

    A run directory left by an earlier config or result code is emptied
    first; if it holds rows it is moved under ``runs/superseded/``.

    Args:
        probes: ``{"train": fingerprint, "eval": fingerprint}`` from the
            driver's probe processes of this invocation, or ``None`` (the
            stage then runs its probe itself).

    Returns:
        The run directory.

    Raises:
        lbf.EnvironmentMismatch, lbf.DataAssertionError, lbf.PathPolicyError,
        lbf.FormatError, ThroughputError.
    """
    started_wall = time.time()
    started = time.perf_counter()
    _enter_stage("train", config, code_commit)
    check_dirs(dirs)

    import numpy as np

    from lbf import data, encode, models, train

    cfg_hash = config_hash(config)
    code_hash = result_code_hash()
    fingerprint = _stage_fingerprint("train", probes)

    dataset, data_digest, root = load_run_dataset(config, run.seed, dirs, code_hash)
    split = _load_split(config, dataset, run.seed, root)
    n = data.resolve_key_count(run.n, dataset)
    data.check_cell(dataset, split, n)

    directory = run_dir(dirs, run, n)
    _supersede(dirs, directory, config["name"])
    directory.mkdir(parents=True, exist_ok=True)

    spec = run.model
    kind = encode.get_kind(dataset.kind)
    init_seed = data.derive_seed(run.seed, "init")
    batch_seed = data.derive_seed(run.seed, "batch")
    model = models.build_model(spec, kind, init_seed)

    # The keys the model sees: K_n itself, or (unseen variant) every other key.
    # The step count, key epochs and budget flag follow the number of keys
    # trained on.
    _, key_index = key_sets(config, dataset, split, n)
    n_trained = int(key_index.shape[0])
    key_features = _take_rows(_features(root, model, dataset, "keys"), key_index)
    nonkey_features = _take_rows(_features(root, model, dataset, "nonkeys"), np.asarray(split.train_idx))

    train_cfg = train.train_config_from(config["training"])
    steps = train.steps_for(n_trained, train_cfg)
    log = train.train(model, key_features, nonkey_features, steps, batch_seed, train_cfg)

    for precision in spec.precisions:
        model.export(directory / f"model.{PRECISION_SHORT[precision]}.lbfm", precision)
    _write_csv(
        directory / "train_curve.csv", _CURVE_COLUMNS,
        [[int(r["step"]), float(r["loss"]), float(r["accuracy"]), float(r["lr"])] for r in log.curve],
    )

    reference = config["runtime"]["throughput_reference"].get(spec.name)
    if reference is not None and log.seqs_per_s < THROUGHPUT_GUARD_FRACTION * reference:
        raise ThroughputError(
            f"model {spec.name} trained at {log.seqs_per_s:.0f} sequences/s, below "
            f"{THROUGHPUT_GUARD_FRACTION:.0%} of the reference rate {reference}"
        )

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "status": STATUS_TRAINED,
        "experiment": config["name"],
        "config_hash": cfg_hash,
        "code_hash": code_hash,
        "code_commit": code_commit or None,
        "reporting": config["reporting"],
        "run": {"dataset": run.dataset, "variant": run.variant, "n": n, "n_config": run.n, "seed": run.seed,
                "model": spec.name},
        "model": {
            "name": spec.name, "type": spec.type, "embedding": spec.embedding, "hidden": spec.hidden,
            "log2_d": spec.log2_d, "window": spec.window, "precisions": list(spec.precisions),
            "key_counts": None if spec.key_counts is None else list(spec.key_counts),
            "plugin": spec.plugin, "options": dict(spec.options), "feature_id": model.feature_id,
        },
        "dataset": {
            "name": dataset.name, "kind": dataset.kind, "n_keys_total": len(dataset.keys),
            "digests": dict(dataset.meta["digests"]), "data_sha256": data_digest,
        },
        "split": {"type": split.split_type, "stats": dict(split.stats)},
        "training": {
            "steps": steps,
            "n_keys_trained": n_trained,
            "key_epochs": train.key_epochs(steps, n_trained, train_cfg),
            "budget_flag": train.budget_flag(n_trained, train_cfg),
            "init_seed": init_seed,
            "batch_seed": batch_seed,
            "wall_s": log.wall_s,
            "seqs_per_s": log.seqs_per_s,
            "stage_wall_s": time.perf_counter() - started,
        },
        "files": _file_records(directory),
        "filters": [],
        "checks": {"data": "passed"},
        "train_fingerprint": fingerprint,
        "eval_fingerprint": None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_wall)),
        "trained_utc": _utc_now(),
        "finished_utc": None,
    }
    write_manifest(directory, manifest)
    return directory


@dataclass
class _EvalContext:
    """What the evaluation of one model run reads, prepared once."""

    config: Mapping[str, Any]
    run: ModelRun
    n: int
    dataset: Any
    split: Any
    root: Path
    directory: Path
    manifest: dict[str, Any]
    fingerprint: dict[str, Any]
    code_commit: str | None
    key_index: Any
    key_strings: Any
    sets: dict[str, tuple[str, Any]]
    digests: dict[str, Any]
    test_groups: tuple[Any, Any]
    boot: tuple[Any, Any]
    random_digests: Any
    targets: list[Fraction]


def _prepare_eval(
    config: Mapping[str, Any], run: ModelRun, dirs: Dirs, code_commit: str | None,
    probes: Mapping[str, Any] | None,
) -> _EvalContext:
    import numpy as np

    from lbf import bloom, data, protocol, stats

    cfg_hash = config_hash(config)
    code_hash = result_code_hash()
    fingerprint = _stage_fingerprint("eval", probes)

    dataset, data_digest, root = load_run_dataset(config, run.seed, dirs, code_hash)
    split = _load_split(config, dataset, run.seed, root)
    n = data.resolve_key_count(run.n, dataset)
    data.check_cell(dataset, split, n)

    directory = run_dir(dirs, run, n)
    manifest = read_manifest(directory)
    recorded = None if manifest is None else manifest.get("dataset")
    if isinstance(recorded, dict) and recorded.get("data_sha256") != data_digest:
        raise lbf.FormatError(f"{directory}: the model was trained on other data (data_sha256 differs)")
    if manifest is None or run_status(directory, cfg_hash, code_hash, data_digest) is None:
        raise lbf.FormatError(
            f"{directory}: no trained model of this config and result code (run the training stage first)"
        )
    if (manifest.get("code_commit") or None) != (code_commit or None):
        raise lbf.FormatError(f"{directory}: the model was trained at another code commit")

    seed = run.seed
    key_index, trained_index = key_sets(config, dataset, split, n)
    sets: dict[str, tuple[str, Any]] = {
        "keys": ("keys", key_index),
        "val": ("nonkeys", np.asarray(split.val_idx)),
        "test": ("nonkeys", np.asarray(split.test_idx)),
    }
    # The fixed sample of key-source strings outside the filter. In the unseen
    # variant these are keys the model was trained on.
    uninserted = data.uninserted_indices(split, n, protocol.N_UNINSERTED)
    if uninserted.shape[0]:
        sets["uninserted"] = ("keys", uninserted)
    if config["variant"] == VARIANT_UNSEEN:
        # Scored and cached for analyses of the gap between the keys the
        # model saw and the filter's keys; no cell metric reads it.
        sets["trained_keys"] = ("keys", trained_index)
    for extra in sorted(dataset.extras):
        sets[f"extra_{extra}"] = (f"extra_{extra}", None)

    digests = {}
    for set_name, (list_name, index) in sets.items():
        whole = _digests(root, dataset, seed, list_name)
        digests[set_name] = np.ascontiguousarray(whole if index is None else whole[index])

    # Resampling unit = split unit: groups for a grouped split,
    # items for an item split.
    split_type = split.split_type
    if split_type == data.SPLIT_GROUPED:
        test_group_ids = np.asarray(dataset.nonkey_group)[np.asarray(split.test_idx)]
    else:
        test_group_ids = np.asarray(split.test_idx)
    local, sizes, _ = stats.index_pool_groups(test_group_ids)
    boot_path = root / f"seed{seed}" / f"boot_test-{split_type}.npy"
    counts = _cached_array(
        boot_path, lambda: stats.bootstrap_counts(int(sizes.shape[0]), data.derive_seed(seed, "boot-test"))
    )
    if counts.shape != (stats.N_RESAMPLES, sizes.shape[0]):
        raise lbf.FormatError(f"{boot_path}: cached bootstrap counts do not match the test pool")
    denominators = _cached_array(
        boot_path.with_name(boot_path.name[:-4] + ".den.npy"),
        lambda: stats.bootstrap_denominators(counts, sizes),
    )
    random_digests = _cached_array(
        root / f"seed{seed}" / "random_digests.npy",
        lambda: bloom.random_query_digests(
            protocol.N_RANDOM_QUERIES, data.derive_seed(seed, "random-queries"), seed
        ),
    )
    return _EvalContext(
        config=config, run=run, n=n, dataset=dataset, split=split, root=root, directory=directory,
        manifest=manifest, fingerprint=fingerprint, code_commit=code_commit,
        key_index=key_index, key_strings=dataset.keys.take(key_index), sets=sets, digests=digests,
        test_groups=(local, sizes), boot=(counts, np.asarray(denominators)),
        random_digests=np.asarray(random_digests),
        targets=[protocol.parse_target(text) for text in config["targets"]],
    )


def _score_sets(ctx: _EvalContext, precision: str, eval_env: str) -> tuple[Any, Path, dict[str, Any]]:
    """Load the scorer of one precision from its model file and score every
    set of the run. Scores are always recomputed; they are also written to
    the cache with a record of the model file and environment they belong to,
    for analyses that run on cached scores."""
    import numpy as np

    from lbf import models

    short = PRECISION_SHORT[precision]
    model_path = ctx.directory / f"model.{short}.lbfm"
    recorded = ctx.manifest["files"].get(model_path.name)
    model_sha = _sha256_file(model_path)
    if recorded is None or recorded["sha256"] != model_sha:
        raise lbf.FormatError(f"{model_path}: the model file differs from the one the manifest records")
    scorer = models.load_scorer(model_path)
    if scorer.model_bits != 8 * os.path.getsize(model_path):
        raise lbf.SizeAssertionError(f"{model_path}: model bits differ from 8 x the file size")
    if scorer.kind_name != ctx.dataset.kind:
        raise lbf.FormatError(f"{model_path}: a model for {scorer.kind_name} strings, dataset kind {ctx.dataset.kind}")

    scores: dict[str, Any] = {}
    scores_name = run_tree("scores", ctx.config["variant"])
    score_dir = ctx.root / f"seed{ctx.run.seed}" / scores_name / str(ctx.n) / ctx.run.model.name / short
    record: dict[str, Any] = {
        "model_sha256": model_sha, "eval_env": eval_env,
        "config_hash": ctx.manifest["config_hash"], "code_hash": ctx.manifest["code_hash"], "sets": {},
    }
    for set_name, (list_name, index) in ctx.sets.items():
        features = _features(ctx.root, scorer, ctx.dataset, list_name)
        rows = features[0].shape[0] if index is None else index.shape[0]
        parts = []
        for start in range(0, rows, _SCORE_BLOCK):
            stop = min(rows, start + _SCORE_BLOCK)
            block = slice(start, stop) if index is None else index[start:stop]
            parts.append(scorer.score_features(*_take_rows(features, block)))
        values = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        if values.dtype != np.float32 or values.shape != (rows,):
            raise lbf.FormatError(f"{model_path}: the scorer did not return one float32 score per string")
        scores[set_name] = values
        _save_npy_atomic(score_dir / f"{set_name}.npy", values)
        record["sets"][set_name] = {"rows": int(rows), "sha256": hashlib.sha256(values.tobytes()).hexdigest()}
    _write_bytes_atomic(score_dir / "meta.json", canonical_json(record))
    return scorer, model_path, scores


def _keep_filters(config: Mapping[str, Any], run: ModelRun) -> bool:
    keep = config["keep_filters"]
    if keep == KEEP_ALL:
        return True
    if keep == KEEP_NONE:
        return False
    return any(
        selector["n"] == run.n and selector["seed"] == run.seed and selector["model"] == run.model.name
        for selector in keep
    )


def _target_tag(target: Fraction) -> str:
    return f"{target.numerator}-{target.denominator}"


def _filter_record(precision: str, target: Fraction, role: str, flt: Any, n_inserted: int, kept: bool) -> dict[str, Any]:
    return {
        "precision": precision,
        "target": f"{target.numerator}/{target.denominator}",
        "role": role,
        "m": int(flt.m), "k": int(flt.k), "seed": int(flt.seed),
        "tau": None if math.isnan(flt.tau) else float(flt.tau),
        "delta": float(flt.delta),
        "n_inserted": int(n_inserted),
        "bytes": len(flt.to_bytes()),
        "sha256": flt.sha256(),
        "kept": bool(kept),
    }


def _check_filter_file(flt: Any, path: Path) -> None:
    """A filter written to disk must read back as the same filter and be
    charged for exactly its bytes."""
    from lbf import bloom

    written = bloom.write_filter(flt, path)
    if bloom.read_filter(path) != flt or written != os.path.getsize(path):
        raise lbf.SizeAssertionError(f"{path}: the filter file does not read back as the built filter")
    if flt.file_bits != 8 * os.path.getsize(path):
        raise lbf.SizeAssertionError(f"{path}: charged bits differ from 8 x the file size")


def _zero_fn(ctx: _EvalContext, model_path: Path, filter_path: Path, key_scores: Any) -> dict[str, Any]:
    """The zero-false-negative check through the public query
    path, from the two files. A score that differs on re-query although chunk
    invariance was reported is a halt condition."""
    from lbf import data, protocol

    try:
        report = protocol.check_zero_false_negatives(
            protocol.LearnedFilter.load(model_path, filter_path),
            ctx.key_strings, key_scores, data.derive_seed(ctx.run.seed, "zero-fn"),
            chunk_invariant=bool(ctx.fingerprint["chunk_invariant"]),
        )
    except lbf.EnvironmentMismatch as error:
        raise HaltCondition(f"zero-false-negative re-query: {error}") from error
    return {
        "n_keys": report.n_keys, "n_single": report.n_single,
        "bit_identical": report.bit_identical, "max_abs_diff": report.max_abs_diff,
    }


def _cell_inputs(ctx: _EvalContext, target: Fraction, model_bits: int, scores: Mapping[str, Any]) -> Any:
    from lbf import protocol

    def pool(name: str) -> Any:
        return protocol.PoolScores(scores[name], ctx.digests[name]) if name in scores else None

    local, sizes = ctx.test_groups
    counts, denominators = ctx.boot
    return protocol.CellInputs(
        n=ctx.n, seed=ctx.run.seed, target=target, delta=ctx.config["delta"], model_bits=model_bits,
        keys=pool("keys"), val=pool("val"),
        test=protocol.TestPool(scores["test"], ctx.digests["test"], local, sizes, counts, denominators),
        random_digests=ctx.random_digests,
        uninserted=pool("uninserted"), w=pool("extra_w"),
    )


def _row(ctx: _EvalContext, precision: str, target: Fraction, model_bits: int, metrics: Mapping[str, Any],
         eval_wall_s: float | None) -> dict[str, Any]:
    from lbf import models, protocol, report

    config, run, manifest = ctx.config, ctx.run, ctx.manifest
    stats = ctx.split.stats
    training = manifest["training"]
    row: dict[str, Any] = {
        "experiment": config["name"], "dataset": run.dataset, "variant": config["variant"],
        "split_type": ctx.split.split_type, "n": ctx.n, "seed": run.seed,
        "model": run.model.name, "model_type": run.model.type, "precision": precision,
        "family": models.family_of(run.model.type, precision),
        "eps_target": protocol.format_target(target), "label": config["label"],
        "model_bits": int(model_bits), "steps": training["steps"], "key_epochs": training["key_epochs"],
        "budget_flag": training["budget_flag"], "n_keys_total": len(ctx.dataset.keys),
        "n_train": stats["n_train"], "n_val": stats["n_val"], "n_test": stats["n_test"],
        "val_top_group_share": stats["val_top_group_share"],
        "test_top_group_share": stats["test_top_group_share"],
        "train_seqs_per_s": training["seqs_per_s"], "train_wall_s": training["stage_wall_s"],
        "eval_wall_s": eval_wall_s,
    }
    for name in protocol.CELL_METRICS:
        row[name] = metrics.get(name)
    row.update({
        "train_env": manifest["train_fingerprint"]["env_id"],
        "eval_env": ctx.fingerprint["env_id"],
        "chunk_invariant": bool(ctx.fingerprint["chunk_invariant"]),
        "aten_capability": ctx.fingerprint["aten_capability"],
        "cpu_model": ctx.fingerprint["cpu_model"],
        "config_hash": manifest["config_hash"], "code_hash": manifest["code_hash"],
        "code_commit": ctx.code_commit or "", "data_sha256": manifest["dataset"]["data_sha256"],
    })
    if set(row) != set(report.COLUMNS):
        raise lbf.FormatError("internal error: a metrics row does not have the columns of lbf.report.COLUMNS")
    return row


@dataclass
class _Evaluated:
    """Everything the evaluation of a model run produced, before any of it is
    written as a result."""

    rows: list[dict[str, Any]]
    filters: list[dict[str, Any]]
    zero_fn: dict[str, dict[str, Any]]
    tau_tables: dict[str, list[list[Any]]]


def _evaluate_all(ctx: _EvalContext, filters_dir: Path, keep: bool) -> _Evaluated:
    """Score, select, build, check and measure every cell of the run. Filter
    files are written under ``filters_dir`` (each backup filter always,
    because the checks read it back; it is removed again unless ``keep``)."""
    from lbf import protocol

    out = _Evaluated(rows=[], filters=[], zero_fn={}, tau_tables={})
    eval_env = ctx.fingerprint["env_id"]
    for precision in ctx.run.model.precisions:
        short = PRECISION_SHORT[precision]
        scorer, model_path, scores = _score_sets(ctx, precision, eval_env)
        model_bits = int(scorer.model_bits)
        table: list[list[Any]] = []
        out.zero_fn[precision] = {}
        for target in ctx.targets:
            tag = _target_tag(target)
            result = protocol.evaluate_cell(_cell_inputs(ctx, target, model_bits, scores))
            metrics = dict(result.metrics)
            if result.status == protocol.STATUS_OK:
                selection, backup = result.selection, result.backup
                filter_path = filters_dir / f"{short}_{tag}.lbff"
                _check_filter_file(backup, filter_path)
                if metrics["total_bits"] != selection.total_bits or metrics["filter_sha256"] != backup.sha256():
                    raise lbf.SizeAssertionError(f"{filter_path}: the row does not describe the built filter")
                assert_charged_bits(metrics["total_bits"], model_path, filter_path)
                out.zero_fn[precision][protocol.format_target(target)] = _zero_fn(
                    ctx, model_path, filter_path, scores["keys"]
                )
                out.filters.append(_filter_record(precision, target, "backup", backup, selection.n_b, keep))
                if not keep:
                    filter_path.unlink()
            for role, flt in (("baseline_target", result.baseline_target), ("baseline_hat", result.baseline_hat)):
                if flt is None:
                    continue
                out.filters.append(_filter_record(precision, target, role, flt, ctx.n, keep))
                if keep:
                    name = f"base_{tag}_target.lbff" if role == "baseline_target" else f"{short}_{tag}_base_hat.lbff"
                    _check_filter_file(flt, filters_dir / name)
            out.rows.append(_row(ctx, precision, target, model_bits, metrics, None))

            if result.selection is not None:
                candidates = result.selection.candidates
            elif result.status == protocol.STATUS_INFEASIBLE:
                candidates = protocol.candidate_table(
                    scores["keys"], scores["val"], target, model_bits, ctx.config["delta"]
                )
            else:
                candidates = ()
            for c in candidates:
                table.append([
                    protocol.format_target(target), c.j, c.tau, c.fp_count, c.fp_val, c.n_b, c.fn,
                    c.feasible,
                    c.backup_fpr if c.feasible else None, c.m if c.feasible else None,
                    c.k if c.feasible else None, c.total_bits if c.feasible else None,
                ])
        roc = protocol.tau_table(
            scores["keys"], scores["val"], ctx.config["delta"],
            protocol.roc_taus(scores["keys"], scores["val"]),
        )
        for r in roc:
            table.append([
                None, None, float(r["tau"]), int(r["fp_count"]), float(r["fp_val"]), int(r["n_b"]),
                float(r["fn"]), None, None, None, None, None,
            ])
        out.tau_tables[precision] = table
    return out


def _comparable(row: Mapping[str, Any]) -> dict[str, str]:
    from lbf import report

    return {name: report.format_value(row[name]) for name in report.COLUMNS if name not in TIMING_COLUMNS}


def _read_rows_text(path: Path) -> list[dict[str, str]]:
    """The rows of a metrics CSV as written (strings), keyed by column."""
    import csv

    from lbf import report

    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != report.COLUMNS:
            raise lbf.FormatError(f"{path}: the header is not lbf.report.COLUMNS")
        return [dict(zip(header, fields)) for fields in reader]


def _rescore_same(ctx: _EvalContext, recorded_rows: list[dict[str, str]], work: Path) -> dict[str, Any]:
    """Rescore under the evaluation environment of the recorded rows: every
    regenerated filter digest and every regenerated row, timings excepted,
    must equal the record. Nothing recorded is rewritten."""
    evaluated = _evaluate_all(ctx, work, keep=False)
    recorded_filters = {
        (f["precision"], f["target"], f["role"]): f["sha256"] for f in ctx.manifest.get("filters", [])
    }
    new_filters = {(f["precision"], f["target"], f["role"]): f["sha256"] for f in evaluated.filters}
    if new_filters != recorded_filters:
        different = sorted(
            key for key in set(new_filters) | set(recorded_filters)
            if new_filters.get(key) != recorded_filters.get(key)
        )
        raise HaltCondition(
            f"{ctx.directory}: {len(different)} regenerated filter(s) differ from the recorded SHA-256 "
            f"under an unchanged eval_env (first: {different[0]})"
        )
    if len(evaluated.rows) != len(recorded_rows):
        raise HaltCondition(f"{ctx.directory}: {len(evaluated.rows)} regenerated rows, {len(recorded_rows)} recorded")
    for new, old in zip(evaluated.rows, recorded_rows):
        new_text = _comparable(new)
        for name, value in new_text.items():
            if old[name] != value:
                raise HaltCondition(
                    f"{ctx.directory}: regenerated row ({new['precision']}, {new_text['eps_target']}) differs "
                    f"from the recorded row in {name!r}: {value!r} against {old[name]!r}, "
                    "under an unchanged eval_env"
                )
    return {"mode": RESCORE_SAME, "rows": len(recorded_rows), "filters": len(new_filters)}


def _within(new: int, committed: int) -> bool:
    return abs(int(new) - int(committed)) <= max(RESCORE_ABS, RESCORE_REL * int(committed))


def _rescore_other(ctx: _EvalContext, recorded_rows: list[dict[str, str]], work: Path) -> dict[str, Any]:
    """Rescore under another evaluation environment: no digest is
    compared and no row is rewritten. Each cell is rebuilt from its recorded
    header fields (tau, delta, m, k, seed) without re-selecting tau, must
    show zero false negatives, and its counts must be within
    ``max(RESCORE_ABS, RESCORE_REL x committed)`` of the recorded ones."""
    import numpy as np

    from lbf import bloom, protocol

    eval_env = ctx.fingerprint["env_id"]
    cells = []
    for precision in ctx.run.model.precisions:
        short = PRECISION_SHORT[precision]
        _, model_path, scores = _score_sets(ctx, precision, eval_env)
        for old in recorded_rows:
            if old["precision"] != precision or old["status"] != protocol.STATUS_OK:
                continue
            tau, delta = float(old["tau"]), float(old["delta"])
            mask = protocol.backup_mask(scores["keys"], tau, delta)
            backup = bloom.build_filter_with_params(
                np.ascontiguousarray(ctx.digests["keys"][mask]), int(old["backup_m"]), int(old["backup_k"]),
                ctx.run.seed, tau=tau, delta=delta,
            )
            present, _ = protocol.query_arrays(scores["keys"], ctx.digests["keys"], backup)
            if not bool(present.all()):
                raise lbf.FalseNegativeError(
                    f"{ctx.directory}: {int((~present).sum())} keys answered 'absent' by the rebuilt cell "
                    f"({precision}, {old['eps_target']})"
                )
            filter_path = work / f"{short}_{old['eps_target'].replace('/', '-')}.lbff"
            _check_filter_file(backup, filter_path)
            zero_fn = _zero_fn(ctx, model_path, filter_path, scores["keys"])
            filter_path.unlink()
            counts = {"n_b": int(mask.sum())}
            for pool in ("val", "test"):
                answered, by_model = protocol.query_arrays(scores[pool], ctx.digests[pool], backup)
                counts[f"{pool}_fp_model"] = int(by_model.sum())
                counts[f"{pool}_fp_backup"] = int((answered & ~by_model).sum())
            for name, value in counts.items():
                if not _within(value, int(old[name])):
                    raise HaltCondition(
                        f"{ctx.directory}: rebuilt cell ({precision}, {old['eps_target']}) has {name} = {value}, "
                        f"recorded {old[name]}: outside max({RESCORE_ABS}, {RESCORE_REL:.1%})"
                    )
            cells.append({
                "precision": precision, "eps_target": old["eps_target"], "recorded_eval_env": old["eval_env"],
                **counts, "recorded": {name: int(old[name]) for name in counts}, "zero_fn": zero_fn,
            })
    return {"mode": RESCORE_OTHER, "cells": cells}


def eval_stage(
    config: Mapping[str, Any],
    run: ModelRun,
    dirs: Dirs,
    code_commit: str | None = None,
    rescore: bool = False,
    canary: Mapping[str, Any] | None = None,
    probes: Mapping[str, Any] | None = None,
) -> Path:
    """Evaluation stage of one model run (call from a fresh process started
    with the frozen evaluation variables).

    Steps, per precision: load the scorer from the model file; score the keys
    K_n, the validation and test non-keys and the optional query sets
    (written to the cache); then per target ``lbf.protocol.evaluate_cell``;
    write the filter file and reload it; assert that the charged T equals 8 x
    the on-disk bytes of the model file plus the filter file; run
    ``lbf.protocol.check_zero_false_negatives`` through
    ``lbf.protocol.LearnedFilter.load`` on those files; keep or delete the
    filter file as the config says (its header fields and SHA-256 always go to
    the manifest); write ``tau_table.<precision>.csv``. Finally ``rows.csv``
    (one row per precision and target, ``lbf.report.COLUMNS``) and the
    manifest with status ``"complete"`` and the evaluation-stage fingerprint.
    Nothing is written to ``rows.csv`` until every cell of the run has passed
    its checks.

    With ``rescore`` the stage regenerates scores and filters from the
    existing model files and compares with the recorded rows. If
    the measured ``eval_env`` equals the one in the recorded rows, and the
    frozen one of ``canary`` when that is given and frozen, every filter
    SHA-256 and every row (timings excepted) must be equal. Otherwise each
    cell is rebuilt from its recorded header fields and the counts must agree
    within the tolerance. In both cases no row, filter or
    manifest is overwritten; the outcome is written to ``rescore.json`` in
    the run directory.

    Args:
        probes: as :func:`train_stage`.

    Returns:
        The run directory.

    Raises:
        lbf.EnvironmentMismatch: the process was not started with the frozen
            evaluation variables.
        lbf.FalseNegativeError, lbf.BaselineCheckError, lbf.SizeAssertionError,
        HaltCondition (a rescore difference under an unchanged ``eval_env``,
        or a re-query score that differs although chunk invariance was
        reported), lbf.DataAssertionError, lbf.FormatError.
    """
    started = time.perf_counter()
    _enter_stage("eval", config, code_commit)
    check_dirs(dirs)

    from lbf import envcheck, report

    ctx = _prepare_eval(config, run, dirs, code_commit, probes)
    directory = ctx.directory
    eval_env = ctx.fingerprint["env_id"]

    if rescore:
        if ctx.manifest.get("status") != STATUS_COMPLETE or not (directory / "rows.csv").exists():
            raise lbf.FormatError(f"{directory}: a rescore needs a complete run with its rows")
        recorded_rows = _read_rows_text(directory / "rows.csv")
        recorded_envs = {row["eval_env"] for row in recorded_rows}
        same = recorded_envs == {eval_env}
        canary_result = None
        if canary is not None:
            canary_result = envcheck.compare_canary("eval", eval_env, canary)
            same = same and canary_result != envcheck.CANARY_DIFFERS
        work = directory / f".rescore-{os.getpid()}"
        work.mkdir()
        try:
            outcome = (_rescore_same if same else _rescore_other)(ctx, recorded_rows, work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        outcome.update({
            "eval_env": eval_env, "recorded_eval_env": sorted(recorded_envs), "canary": canary_result,
            "chunk_invariant": ctx.fingerprint["chunk_invariant"], "finished_utc": _utc_now(),
        })
        _write_bytes_atomic(
            directory / "rescore.json",
            (json.dumps(_jsonable(outcome), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
        )
        return directory

    # A complete run evaluated again starts from its trained state.
    for stale in ("rows.csv", "rescore.json", *(p.name for p in directory.glob("tau_table.*.csv"))):
        if (directory / stale).exists():
            (directory / stale).unlink()
    filters_dir = directory / "filters"
    if filters_dir.exists():
        shutil.rmtree(filters_dir)
    filters_dir.mkdir()
    keep = _keep_filters(config, run)

    evaluated = _evaluate_all(ctx, filters_dir, keep)

    if not any(filters_dir.iterdir()):
        filters_dir.rmdir()
    for precision, table in evaluated.tau_tables.items():
        _write_csv(directory / f"tau_table.{PRECISION_SHORT[precision]}.csv", report.TAU_TABLE_COLUMNS, table)
    eval_wall_s = time.perf_counter() - started
    for row in evaluated.rows:
        row["eval_wall_s"] = eval_wall_s
    report.write_rows(directory / "rows.csv", evaluated.rows)

    manifest = dict(ctx.manifest)
    manifest.update({
        "status": STATUS_COMPLETE,
        "files": _file_records(directory),
        "filters": evaluated.filters,
        "checks": {"data": "passed", "sizes": "passed", "zero_fn": evaluated.zero_fn},
        "eval_fingerprint": ctx.fingerprint,
        "evaluation": {"wall_s": eval_wall_s, "rows": len(evaluated.rows), "filters_kept": keep},
        "finished_utc": _utc_now(),
    })
    write_manifest(directory, manifest)
    return directory


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

#: Errors that are halt conditions (exit status 3).
HALT_ERRORS = (
    lbf.FalseNegativeError, lbf.BaselineCheckError, lbf.SizeAssertionError, lbf.DataAssertionError,
    HaltCondition, ThroughputError,
)
#: Errors of the config, the environment or the path policy (exit status 2).
CONFIG_ERRORS = (lbf.FormatError, lbf.EnvironmentMismatch, lbf.PathPolicyError, FileNotFoundError)


def exit_status_of(error: BaseException) -> int:
    """Exit status for an error raised by a stage: 3 for a halt condition, 2
    for a config, environment or path-policy error, 1 otherwise."""
    if isinstance(error, HALT_ERRORS):
        return EXIT_HALT
    if isinstance(error, CONFIG_ERRORS):
        return EXIT_CONFIG
    return EXIT_ERROR


def _parse_n(text: str) -> int | str:
    if text == "all":
        return "all"
    try:
        return int(text)
    except ValueError:
        raise lbf.FormatError(f"--n takes an integer or 'all', got {text!r}") from None


def main(argv: Sequence[str] | None = None) -> int:
    """Command line::

        python -m lbf.run list  --config PATH
        python -m lbf.run train --config PATH --n N --seed S --model NAME
                                [--commit ID] [--plugin MODULE]... [--probes PATH]
                                [--driver-pid PID]
        python -m lbf.run eval  --config PATH --n N --seed S --model NAME
                                [--commit ID] [--plugin MODULE]... [--probes PATH]
                                [--driver-pid PID] [--rescore] [--canary PATH]

    ``list`` prints one JSON object per model run (``dataset``, ``n``,
    ``seed``, ``model``) in :func:`enumerate_model_runs` order. ``--n`` takes
    an integer or ``all``. ``--plugin`` imports a module with
    ``lbf.models.load_plugin_module``. ``--probes`` names the JSON file in
    which the driver recorded the probe results of this invocation.
    ``--driver-pid`` is given by the driver: the stage ends when that process
    does (:func:`tie_to_parent`). Exit
    status: 0 on success; 2 for an environment, path-policy or config error;
    3 for a halt condition (false negative, baseline self-check, size or data
    assertion, rescore difference, throughput guard); 1 otherwise.
    """
    import argparse
    import traceback

    parser = argparse.ArgumentParser(prog="python -m lbf.run")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--config", type=Path, required=True)
    for name in ("train", "eval"):
        stage = commands.add_parser(name)
        stage.add_argument("--config", type=Path, required=True)
        stage.add_argument("--n", required=True)
        stage.add_argument("--seed", type=int, required=True)
        stage.add_argument("--model", required=True)
        stage.add_argument("--commit", default=None)
        stage.add_argument("--plugin", action="append", default=[])
        stage.add_argument("--probes", type=Path, default=None)
        stage.add_argument("--driver-pid", type=int, default=None)
        if name == "eval":
            stage.add_argument("--rescore", action="store_true")
            stage.add_argument("--canary", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        if getattr(args, "driver_pid", None) is not None:
            tie_to_parent(args.driver_pid)
        config = load_config(args.config)
        if args.command == "list":
            for run in enumerate_model_runs(config):
                print(json.dumps(
                    {"dataset": run.dataset, "n": run.n, "seed": run.seed, "model": run.model.name},
                    sort_keys=True,
                ))
            return EXIT_OK

        from lbf import envcheck, models

        envcheck.set_single_thread(strict_env=True)
        for module in args.plugin:
            models.load_plugin_module(module)
        run = find_model_run(config, _parse_n(args.n), args.seed, args.model)
        dirs = resolve_dirs()
        probes = None
        if args.probes is not None:
            probes = json.loads(Path(args.probes).read_text(encoding="utf-8"))
        if args.command == "train":
            directory = train_stage(config, run, dirs, code_commit=args.commit, probes=probes)
        else:
            canary = envcheck.load_canary(args.canary) if args.canary is not None else None
            directory = eval_stage(
                config, run, dirs, code_commit=args.commit, rescore=args.rescore, canary=canary, probes=probes,
            )
        print(str(directory))
        return EXIT_OK
    except Exception as error:  # noqa: BLE001 - every failure maps to an exit status
        status = exit_status_of(error)
        print(f"lbf.run: {type(error).__name__}: {error}", file=sys.stderr)
        if status == EXIT_ERROR:
            traceback.print_exc()
        return status


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
