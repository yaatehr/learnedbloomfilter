"""Thread settings, the frozen numerical environment, the environment
fingerprint and the synthetic canary.

Runtime and execution layout: the thread
helper, the per-stage environment variables, and the two probes that every
driver invocation runs once in each stage's environment.

A model run is two processes. The **training stage** uses the default
numerical dispatch. The **evaluation stage**, which produces every score,
threshold, filter and row, runs with the variables frozen in the config
(``MKL_CBWR=COMPATIBLE``) and aborts if its variables differ.

The canary is synthetic: a fixed-seed model and fixed-seed strings generated
in code. Nothing in it derives from any dataset.

* Probe 1 (digests). Evaluation stage: SHA-256 of the canary logits; training
  stage: SHA-256 of the weights after a fixed number of training steps. The
  first 12 hex digits are the row columns ``eval_env`` and ``train_env``.
* Probe 2 (chunk invariance). The canary strings scored in order, permuted,
  and the first few one at a time must give the same bits. Bit-identity
  assertions elsewhere are gated on this probe, never on the lock file.

This module must be importable before torch: it imports torch only inside
functions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import lbf

STAGE_TRAIN = "train"
STAGE_EVAL = "eval"
STAGES = (STAGE_TRAIN, STAGE_EVAL)

#: Environment variable that fixes the OpenMP thread count.
THREAD_VAR = "OMP_NUM_THREADS"

#: A stage process is checked on every variable whose name starts with one of
#: these prefixes: the set of such variables must equal the frozen one exactly.
WATCHED_PREFIXES = ("OMP_", "MKL_", "ATEN_")

#: Frozen variables per stage when a config does not override them.
DEFAULT_STAGE_VARS: dict[str, dict[str, str]] = {
    STAGE_TRAIN: {"OMP_NUM_THREADS": "1"},
    STAGE_EVAL: {"OMP_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE"},
}

#: Canary parameters (frozen with the first canary digests).
CANARY_SEED = 12345
CANARY_N_STRINGS = 10_000
CANARY_EMBEDDING = 32
CANARY_HIDDEN = 16
CANARY_TRAIN_STEPS = 300
CANARY_N_SINGLE = 200

#: Number of hex digits of a digest kept in the ``train_env`` / ``eval_env``
#: columns.
ENV_DIGEST_HEX = 12

CANARY_MATCH = "match"
CANARY_DIFFERS = "differs"
CANARY_UNFROZEN = "unfrozen"   # the canary file holds no digest for the stage yet

CANARY_SCHEMA = 1

_ENV_ID_RE = re.compile(r"\A[0-9a-f]{%d}\Z" % ENV_DIGEST_HEX)


def _check_stage(stage: str) -> str:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    return stage


def _watched(environ: Mapping[str, str]) -> dict[str, str]:
    """The variables of ``environ`` whose name has a watched prefix."""
    return {name: value for name, value in environ.items() if name.startswith(WATCHED_PREFIXES)}


def set_single_thread(strict_env: bool = False) -> None:
    """Apply the frozen thread settings: one torch thread per process.

    Call once at the entry point of every process, before any tensor work.
    Calling it again in the same process is allowed and does nothing new.

    Effect: ``OMP_NUM_THREADS`` is set to ``"1"`` in ``os.environ``;
    ``torch.set_num_threads(1)``; ``torch.set_num_interop_threads(1)`` unless
    ``torch.get_num_interop_threads()`` is already 1 (a second call would
    raise); then the three values are verified.

    Args:
        strict_env: stage processes pass True: ``OMP_NUM_THREADS`` must
            already be ``"1"`` when the function is called (the driver
            launches them with the frozen environment), and it is an error if
            it is not. With False (tests, interactive use) the variable is
            overwritten.

    Raises:
        lbf.EnvironmentMismatch: ``strict_env`` and the variable is not
            ``"1"``; or a value is not 1 after the calls.
        RuntimeError: from torch, when the inter-op thread count can no longer
            be changed because parallel work has already started.
    """
    current = os.environ.get(THREAD_VAR)
    if strict_env and current != "1":
        raise lbf.EnvironmentMismatch(
            f"{THREAD_VAR} must be '1' in a stage process, found {current!r}"
        )
    os.environ[THREAD_VAR] = "1"

    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    intra, inter = torch.get_num_threads(), torch.get_num_interop_threads()
    if intra != 1 or inter != 1 or os.environ.get(THREAD_VAR) != "1":
        raise lbf.EnvironmentMismatch(
            f"thread settings not applied: intra-op {intra}, inter-op {inter}, "
            f"{THREAD_VAR}={os.environ.get(THREAD_VAR)!r}"
        )


def stage_vars(stage: str, runtime: Mapping[str, Any] | None = None) -> dict[str, str]:
    """The frozen watched variables of a stage: ``runtime["train_vars"]`` or
    ``runtime["eval_vars"]`` of a config's ``runtime`` block, or
    :data:`DEFAULT_STAGE_VARS` when ``runtime`` is ``None``.

    Raises:
        ValueError: unknown stage.
        lbf.FormatError: a variable name without a watched prefix, a
            non-string value, or ``OMP_NUM_THREADS`` different from ``"1"``.
    """
    _check_stage(stage)
    if runtime is None:
        return dict(DEFAULT_STAGE_VARS[stage])
    key = f"{stage}_vars"
    if not isinstance(runtime, Mapping) or key not in runtime:
        raise lbf.FormatError(f"runtime block: missing field {key!r}")
    block = runtime[key]
    if not isinstance(block, Mapping):
        raise lbf.FormatError(f"runtime.{key} must be an object of variable names and values")
    out: dict[str, str] = {}
    for name, value in block.items():
        if not isinstance(name, str) or not name.startswith(WATCHED_PREFIXES):
            raise lbf.FormatError(
                f"runtime.{key}: {name!r} is not a watched variable (prefixes {WATCHED_PREFIXES})"
            )
        if not isinstance(value, str):
            raise lbf.FormatError(f"runtime.{key}: the value of {name} must be a string")
        out[name] = value
    if out.get(THREAD_VAR) != "1":
        raise lbf.FormatError(f"runtime.{key}: {THREAD_VAR} must be \"1\"")
    return out


def stage_environment(
    stage: str,
    runtime: Mapping[str, Any] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The complete environment for launching a stage subprocess: ``base``
    (default ``os.environ``) with every watched variable removed, plus
    ``stage_vars(stage, runtime)``."""
    frozen = stage_vars(stage, runtime)
    source = os.environ if base is None else base
    environment = {
        name: value for name, value in source.items() if not name.startswith(WATCHED_PREFIXES)
    }
    environment.update(frozen)
    return environment


def assert_stage_environment(
    stage: str,
    runtime: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Abort unless the watched variables of ``environ`` (default
    ``os.environ``) equal ``stage_vars(stage, runtime)`` exactly: none missing,
    none extra, same values.

    Raises:
        lbf.EnvironmentMismatch: listing the differences.
    """
    frozen = stage_vars(stage, runtime)
    found = _watched(os.environ if environ is None else environ)
    if found == frozen:
        return
    problems = []
    for name in sorted(set(frozen) | set(found)):
        if name not in found:
            problems.append(f"{name} is not set (frozen value {frozen[name]!r})")
        elif name not in frozen:
            problems.append(f"{name}={found[name]!r} is set but is not a frozen variable")
        elif found[name] != frozen[name]:
            problems.append(f"{name}={found[name]!r}, frozen value {frozen[name]!r}")
    raise lbf.EnvironmentMismatch(
        f"the {stage} stage was not started with its frozen variables: " + "; ".join(problems)
    )


def cpu_info() -> dict[str, Any]:
    """CPU description from ``/proc/cpuinfo``: ``{"cpu_model": str,
    "avx2": bool, "avx512f": bool}`` (``"unknown"`` and False when the file
    cannot be read)."""
    model, flags = "unknown", set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                name, _, value = line.partition(":")
                name = name.strip()
                if name == "model name" and model == "unknown":
                    model = value.strip()
                elif name == "flags" and not flags:
                    flags = set(value.split())
    except OSError:
        pass
    return {"cpu_model": model, "avx2": "avx2" in flags, "avx512f": "avx512f" in flags}


def canary_strings() -> list[bytes]:
    """The canary inputs: :data:`CANARY_N_STRINGS` hostname-like byte strings
    generated from ``numpy.random.Generator(PCG64(CANARY_SEED))``.

    For each string, in order: ``length = rng.integers(1, 81)`` and then
    ``length`` bytes ``pool[rng.integers(0, len(pool), size=length)]`` with
    ``pool = lbf.encode.HOST.alphabet + b"/:%\\xc3"`` (so some strings exceed
    the 64-byte window and some bytes are outside the alphabet).
    """
    import numpy as np

    from lbf import encode

    rng = np.random.Generator(np.random.PCG64(CANARY_SEED))
    pool = np.frombuffer(encode.HOST.alphabet + b"/:%\xc3", dtype=np.uint8)
    strings = []
    for _ in range(CANARY_N_STRINGS):
        length = int(rng.integers(1, 81))
        strings.append(pool[rng.integers(0, len(pool), size=length)].tobytes())
    return strings


def canary_model() -> Any:
    """The canary network: ``torch.manual_seed(CANARY_SEED)`` followed by
    ``lbf.models.char_rnn.CharRNN("gru", lbf.encode.HOST, CANARY_EMBEDDING,
    CANARY_HIDDEN)``."""
    import torch

    from lbf import encode
    from lbf.models.char_rnn import CharRNN

    torch.manual_seed(CANARY_SEED)
    return CharRNN("gru", encode.HOST, CANARY_EMBEDDING, CANARY_HIDDEN)


class _KeepTorchRNG:
    """Restore torch's global generator state on exit, so that a probe does
    not shift later random draws of the process that runs it."""

    def __enter__(self) -> None:
        import torch

        self._state = torch.random.get_rng_state()

    def __exit__(self, *exc: Any) -> None:
        import torch

        torch.random.set_rng_state(self._state)


def _canary_scorer() -> Any:
    """The scorer of the untrained canary model, loaded from a model file."""
    from lbf.models.char_rnn import CharRNNScorer

    with _KeepTorchRNG(), tempfile.TemporaryDirectory(prefix="lbf-canary-") as directory:
        path = Path(directory) / "canary.f32.lbfm"
        canary_model().export(path, lbf.PRECISION_FLOAT32)
        return CharRNNScorer.from_file(path)


def _logit_digest(scores: Any) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(scores, dtype="<f4").tobytes()).hexdigest()


def _chunk_invariant(scorer: Any, strings: Sequence[bytes], base: Any) -> bool:
    import numpy as np

    perm = np.random.Generator(np.random.PCG64(CANARY_SEED + 1)).permutation(len(strings))
    permuted = scorer.score([strings[int(i)] for i in perm])
    if np.ascontiguousarray(base[perm]).tobytes() != permuted.tobytes():
        return False
    for i in range(min(CANARY_N_SINGLE, len(strings))):
        if scorer.score([strings[i]]).tobytes() != base[i:i + 1].tobytes():
            return False
    return True


def eval_probes() -> tuple[str, bool]:
    """Both evaluation-stage probes from one scorer and one in-order scoring
    pass: ``(probe_eval_digest(), probe_chunk_invariance())``."""
    scorer = _canary_scorer()
    strings = canary_strings()
    base = scorer.score(strings)
    return _logit_digest(base), _chunk_invariant(scorer, strings, base)


def probe_eval_digest() -> str:
    """Probe 1, evaluation stage: export :func:`canary_model` in float32 to a
    temporary model file, load its scorer, score :func:`canary_strings` in
    order, and return the SHA-256 hex digest of the little-endian float32
    logits."""
    return _logit_digest(_canary_scorer().score(canary_strings()))


def probe_train_digest() -> str:
    """Probe 1, training stage: train :func:`canary_model` for
    :data:`CANARY_TRAIN_STEPS` steps with ``lbf.train.train`` (keys = the
    canary strings at even positions, non-keys = those at odd positions,
    ``batch_seed = CANARY_SEED``, and a ``lbf.train.TrainConfig`` whose batch
    sizes and learning rate are the class defaults), export in float32 and
    return the SHA-256 hex digest of the model file."""
    from lbf import train

    strings = canary_strings()
    keys, nonkeys = strings[0::2], strings[1::2]
    config = train.TrainConfig(
        epochs=1, min_steps=CANARY_TRAIN_STEPS, max_steps=CANARY_TRAIN_STEPS,
        log_every=CANARY_TRAIN_STEPS,
    )
    with _KeepTorchRNG(), tempfile.TemporaryDirectory(prefix="lbf-canary-") as directory:
        model = canary_model()
        train.train(
            model, model.featurize(keys), model.featurize(nonkeys),
            CANARY_TRAIN_STEPS, CANARY_SEED, config,
        )
        path = Path(directory) / "canary.f32.lbfm"
        model.export(path, lbf.PRECISION_FLOAT32)
        return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_chunk_invariance() -> bool:
    """Probe 2: with the scorer of :func:`probe_eval_digest`, the canary
    strings are scored in order, in a fixed permutation
    (``Generator(PCG64(CANARY_SEED + 1)).permutation``), and the first
    :data:`CANARY_N_SINGLE` of them one at a time. True iff every string gets
    the same float32 bits in all three."""
    return eval_probes()[1]


def _mkl_lines(config_text: str) -> list[str]:
    """The MKL part of ``torch.__config__.show()``: every line that mentions
    MKL, stripped; of the long ``Build settings`` line only the settings that
    mention MKL."""
    lines = []
    for line in config_text.splitlines():
        if "MKL" not in line.upper():
            continue
        line = line.strip()
        head, separator, rest = line.partition("Build settings:")
        if separator:
            settings = [item.strip() for item in rest.split(",") if "MKL" in item.upper()]
            line = "Build settings: " + ", ".join(settings)
        lines.append(line)
    return lines


def fingerprint(stage: str, run_probes: bool = True) -> dict[str, Any]:
    """The environment fingerprint a stage process writes to its manifest.

    Keys: ``stage``; ``cpu_model``, ``avx2``, ``avx512f`` (:func:`cpu_info`);
    ``mkl`` (the lines of ``torch.__config__.show()`` that mention MKL; of
    its build-settings line only the settings that mention MKL);
    ``aten_capability`` (``torch.backends.cpu.get_cpu_capability()``);
    ``env`` (every variable with a watched prefix); ``torch_threads`` and
    ``interop_threads``; ``python``, ``torch``, ``numpy`` (version strings);
    and, when ``run_probes``: ``digest`` (full hex digest of probe 1 for the
    stage), ``env_id`` (its first :data:`ENV_DIGEST_HEX` digits, the value of
    the ``train_env`` or ``eval_env`` column) and, for the evaluation stage,
    ``chunk_invariant`` (probe 2; ``None`` for the training stage).

    Raises:
        ValueError: unknown stage.
    """
    _check_stage(stage)
    import numpy
    import torch

    info = cpu_info()
    out: dict[str, Any] = {
        "stage": stage,
        "cpu_model": info["cpu_model"],
        "avx2": info["avx2"],
        "avx512f": info["avx512f"],
        "mkl": _mkl_lines(torch.__config__.show()),
        "aten_capability": str(torch.backends.cpu.get_cpu_capability()),
        "env": dict(sorted(_watched(os.environ).items())),
        "torch_threads": int(torch.get_num_threads()),
        "interop_threads": int(torch.get_num_interop_threads()),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "numpy": str(numpy.__version__),
    }
    if run_probes:
        if stage == STAGE_EVAL:
            digest, invariant = eval_probes()
            chunk_invariant: bool | None = bool(invariant)
        else:
            digest, chunk_invariant = probe_train_digest(), None
        out["digest"] = digest
        out["env_id"] = digest[:ENV_DIGEST_HEX]
        out["chunk_invariant"] = chunk_invariant
    return out


#: Fingerprint fields that describe the process environment without running a
#: probe. Two processes that agree on all of them were started the same way on
#: the same machine with the same libraries.
STATIC_FINGERPRINT_FIELDS = (
    "stage", "cpu_model", "avx2", "avx512f", "mkl", "aten_capability", "env",
    "torch_threads", "interop_threads", "python", "torch", "numpy",
)


def same_static_environment(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """True iff two fingerprints agree on every field of
    :data:`STATIC_FINGERPRINT_FIELDS` (probe results are not compared)."""
    return all(name in a and name in b and a[name] == b[name] for name in STATIC_FINGERPRINT_FIELDS)


def load_canary(path: Path) -> dict[str, Any]:
    """Read a canary file (``configs/canary.json``; schema in ``lbf/interfaces.py``):
    ``{"schema": 1, "train_env": <12 hex or null>, "eval_env": <12 hex or
    null>, ...}``.

    Raises:
        FileNotFoundError.
        lbf.FormatError: malformed file.
    """
    path = Path(path)
    try:
        canary = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise lbf.FormatError(f"{path}: not a JSON canary file ({error})") from error
    if not isinstance(canary, dict) or canary.get("schema") != CANARY_SCHEMA:
        raise lbf.FormatError(f"{path}: not a canary file of schema {CANARY_SCHEMA}")
    for key in ("train_env", "eval_env"):
        if key not in canary:
            raise lbf.FormatError(f"{path}: missing field {key!r}")
        value = canary[key]
        if value is not None and not (isinstance(value, str) and _ENV_ID_RE.fullmatch(value)):
            raise lbf.FormatError(
                f"{path}: {key} must be null or {ENV_DIGEST_HEX} lower-case hex digits"
            )
    return canary


def compare_canary(stage: str, env_id: str, canary: Mapping[str, Any]) -> str:
    """Compare a measured ``env_id`` with the frozen one of the stage:
    :data:`CANARY_MATCH`, :data:`CANARY_DIFFERS` or :data:`CANARY_UNFROZEN`."""
    _check_stage(stage)
    frozen = canary.get(f"{stage}_env")
    if frozen is None:
        return CANARY_UNFROZEN
    return CANARY_MATCH if env_id == frozen else CANARY_DIFFERS


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``python -m lbf.envcheck --stage {train,eval}
    [--config PATH] [--canary PATH] [--no-probes]``.

    Applies ``set_single_thread(strict_env=True)``, checks the stage
    environment against the ``runtime`` block of the config (against the
    defaults without ``--config``), prints :func:`fingerprint` as one JSON
    object on standard output (with ``"canary"``: the :func:`compare_canary`
    result when ``--canary`` is given) and returns 0. Environment errors
    return 2 with the message on standard error.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="python -m lbf.envcheck")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--canary", type=Path, default=None)
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args(argv)
    try:
        runtime = None
        if args.config is not None:
            try:
                runtime = json.loads(args.config.read_text(encoding="utf-8"))["runtime"]
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as error:
                raise lbf.FormatError(f"{args.config}: no runtime block ({error})") from error
        set_single_thread(strict_env=True)
        assert_stage_environment(args.stage, runtime)
        canary = load_canary(args.canary) if args.canary is not None else None
        result = fingerprint(args.stage, run_probes=not args.no_probes)
        if canary is not None and "env_id" in result:
            result["canary"] = compare_canary(args.stage, result["env_id"], canary)
    except (lbf.EnvironmentMismatch, lbf.FormatError, FileNotFoundError) as error:
        print(f"lbf.envcheck: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
