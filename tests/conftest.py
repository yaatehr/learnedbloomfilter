"""Shared test setup.

The thread settings of the harness are applied once, before any test imports
torch for tensor work, with the same helper every entry point uses. Tests that
run cells start them as subprocesses (``scripts/drive.py`` or
``python -m lbf.run``), each of which applies the helper itself.

All tests use synthetic inputs generated in the test or by the package's own
synthetic generators. No test reads a dataset file, and no expected value in a
test derives from one.

A test of this suite is skipped only for one of the reasons in
:data:`ALLOWED_SKIP_REASONS`. Any other skip or expected failure is turned
into a failure, so a run that passes is a run in which the code under test
was executed.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from lbf.envcheck import set_single_thread

set_single_thread()

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The only reasons a test may be skipped for (the start of the skip
#: message). Both describe the host, not the code: the evaluation environment
#: does not give bit-identical scores across batch compositions, so the
#: bit-identity test has nothing to assert (the tolerance tests still run);
#: or the system has no process start times to tell a reused pid by.
ALLOWED_SKIP_REASONS = (
    "self-probe 2 (lbf.envcheck.probe_chunk_invariance) reports no chunk invariance",
    "this system does not report process start times",
)

_SKIP_PREFIX = "Skipped: "
_unexpected_collection_skips: list[str] = []


def _skip_reason(report: Any) -> str:
    longrepr = report.longrepr
    text = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)
    return text[len(_SKIP_PREFIX):] if text.startswith(_SKIP_PREFIX) else text


def _skip_is_allowed(reason: str) -> bool:
    return any(reason.startswith(allowed) for allowed in ALLOWED_SKIP_REASONS)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: Any, call: Any) -> Any:
    """Turn every skip outside :data:`ALLOWED_SKIP_REASONS`, and every
    expected failure, into a failure of the test."""
    outcome = yield
    report = outcome.get_result()
    if hasattr(report, "wasxfail"):
        expected = report.wasxfail
        del report.wasxfail
        report.outcome = "failed"
        report.longrepr = f"expected failures are not accepted in this suite (xfail: {expected or 'no reason'})"
    elif report.skipped:
        reason = _skip_reason(report)
        if not _skip_is_allowed(reason):
            report.outcome = "failed"
            report.longrepr = (
                f"unexpected skip: {reason!r}. A test of this suite is skipped only for a reason listed in "
                "tests/conftest.py (ALLOWED_SKIP_REASONS)."
            )


def pytest_collectreport(report: Any) -> None:
    """A module skipped at collection runs none of its tests."""
    if report.skipped:
        _unexpected_collection_skips.append(f"{report.nodeid}: {_skip_reason(report)}")


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    if _unexpected_collection_skips and int(session.exitstatus) == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    for line in _unexpected_collection_skips:
        terminalreporter.write_line(f"UNEXPECTED SKIP at collection (counted as a failure): {line}", red=True)

#: A small experiment on generated hostnames: two key counts, one seed, a
#: recurrent model in both precisions and an n-gram model, three targets of
#: which the smallest is below the count rule (its cells are "not run").
SYNTHETIC_CONFIG: dict[str, Any] = {
    "schema": 1,
    "name": "synth",
    "reporting": False,
    "variant": "standard",
    "label": "synthetic test run",
    "dataset": {
        "kind": "synthetic_hosts", "name": "syn", "data_seed": 7,
        "n_keys": 600, "n_nonkeys": 3000, "learnable": True,
    },
    "split": {"type": "grouped"},
    "seeds": [1],
    "key_counts": [200, "all"],
    "targets": ["1/10", "1/20", "1/100"],
    "delta": 0.001,
    "models": [
        {"name": "gru_e4_h4", "type": "gru", "embedding": 4, "hidden": 4, "precisions": ["float32", "int8"]},
        {"name": "ngram_d8", "type": "ngram", "log2_d": 8, "precisions": ["int8"]},
    ],
    "training": {
        "epochs": 2, "min_steps": 30, "max_steps": 60, "batch_keys": 64, "batch_nonkeys": 64,
        "lr": 0.003, "flag_epochs_below": None, "flag_floor": False, "log_every": 10,
    },
    "runtime": {
        "threads": 1, "score_chunk": 256,
        "train_vars": {"OMP_NUM_THREADS": "1"},
        "eval_vars": {"OMP_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE"},
        "throughput_reference": {},
    },
    "keep_filters": "all",
}


@dataclass
class DriverRun:
    """One finished invocation of ``scripts/drive.py`` on a config."""

    config_path: Path
    config: dict[str, Any]
    out: Path
    data: Path
    cache: Path
    probes: dict[str, Any]
    stdout: str

    def environ(self, out: Path | None = None) -> dict[str, str]:
        """The process environment with the three directory variables."""
        return directory_environ(self.out if out is None else out, self.data, self.cache)

    def run_dirs(self) -> list[Path]:
        return sorted(path.parent for path in (self.out / "runs").rglob("manifest.json"))


def directory_environ(out: Path, data: Path, cache: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(LBF_OUT=str(out), LBF_DATA=str(data), LBF_CACHE=str(cache))
    return env


def write_config(directory: Path, config: dict[str, Any], name: str = "config.json") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(config, indent=1))
    return path


def drive_subprocess(config_path: Path, env: dict[str, str], *arguments: str) -> subprocess.CompletedProcess:
    """Run the driver script as its own process."""
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "drive.py"), "--config", str(config_path), *arguments],
        env=env, cwd=REPO_ROOT, capture_output=True, text=True,
    )


def _driver_run(root: Path, workers: int) -> DriverRun:
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config_path = write_config(root, config)
    out, data, cache = root / "out", root / "data", root / "cache"
    done = drive_subprocess(config_path, directory_environ(out, data, cache), "--workers", str(workers))
    assert done.returncode == 0, done.stdout + done.stderr
    manifest = json.loads((out / "runs" / "syn" / "experiment.synth.json").read_text())
    return DriverRun(config_path, config, out, data, cache, manifest["invocations"][-1]["probes"], done.stdout)


@pytest.fixture(scope="session")
def synthetic_config() -> dict[str, Any]:
    """The config of the synthetic runs (do not modify; copy it)."""
    return copy.deepcopy(SYNTHETIC_CONFIG)


@pytest.fixture(scope="session")
def one_worker_run(tmp_path_factory: pytest.TempPathFactory) -> DriverRun:
    """The synthetic experiment run once by the driver with one worker."""
    return _driver_run(tmp_path_factory.mktemp("one-worker"), 1)


@pytest.fixture(scope="session")
def three_worker_run(tmp_path_factory: pytest.TempPathFactory) -> DriverRun:
    """The same experiment run again, in other directories and with its own
    cache, by the driver with three workers."""
    return _driver_run(tmp_path_factory.mktemp("three-workers"), 3)


@pytest.fixture(scope="session")
def probes_file(one_worker_run: DriverRun, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The probe results of the one-worker invocation, as the file a stage
    process accepts through ``--probes`` (same host, same environment)."""
    path = tmp_path_factory.mktemp("probes") / "probes.json"
    path.write_text(json.dumps(one_worker_run.probes))
    return path
