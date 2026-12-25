#!/usr/bin/env python3
"""Driver: claims unfinished model runs of a config and runs each as two
stage processes.

Usage::

    python scripts/drive.py --config PATH [--workers N] [--max-minutes M]
                            [--commit ID] [--plugin MODULE]...
                            [--canary PATH] [--rescore] [--report]

Behaviour:

* At the start of every invocation the canary probes run once in each stage's
  environment (``python -m lbf.envcheck --stage train`` and ``--stage eval``,
  each launched with ``lbf.envcheck.stage_environment``). The results are
  written to the experiment manifest
  ``$LBF_OUT/runs/<tree>/experiment.<experiment>.json`` (``<tree>`` is the
  dataset name, followed by a dot and the variant for a variant other than
  the standard one), compared with the
  canary file when one is given, and handed to every stage process of the
  invocation (``--probes``). A difference from the canary file is recorded
  and printed; it does not stop new model runs, whose rows carry the
  environment they were made in.
* A config marked ``reporting`` is refused without ``--commit``. The driver
  itself never calls git; a wrapper supplies the commit id. A config that is
  not marked ``reporting`` is refused if it names a reporting seed
  (``lbf.run.check_startable``).
* Each of ``--workers`` workers repeatedly claims the next unfinished model
  run in ``lbf.run.enumerate_model_runs`` order with
  ``lbf.run.acquire_lock``, launches ``python -m lbf.run train`` and then
  ``python -m lbf.run eval`` as subprocesses with their stage environments,
  and releases the lock. A finished run (``lbf.run.run_status`` complete) is
  skipped; a trained one resumes at the evaluation stage. The output of each
  stage process goes to ``$LBF_OUT/logs/``.
* The digest of the config's dataset as it is now is taken once per
  invocation (``lbf.run.current_data_digest``). A run directory made on
  other data (a stored dataset replaced under the same name) counts as not
  done: it is run again, and its rows are kept under ``runs/superseded/``.
* Every stage process is tied to the driver (``--driver-pid``,
  ``lbf.run.tie_to_parent``): if the driver is killed, its stage processes
  end too, so a lock that has become reclaimable never has a writer behind
  it.
* Between model runs a worker honours the pause flag
  (``lbf.run.pause_requested``) and the time limit: after ``--max-minutes``
  (default 80) no new run is claimed; running ones finish.
* A stage that exits with the halt status stops the whole driver: no further
  run is claimed and the driver exits with status 3 after the running stages
  end. A stage that exits with the config status does the same with status
  2. A stage that fails otherwise is not retried in the same invocation; the
  other runs continue and the driver exits with status 1.
* All locks held by the driver are released on exit. On SIGTERM or SIGINT
  the driver stops its stage processes, releases its locks and exits.
* ``--rescore`` runs only the evaluation stage, with ``--rescore``, for every
  complete run, and skips a run already rescored in the evaluation
  environment of this invocation.
* ``--report``: when the invocation ends with every model run of the config
  complete, the tables and figures of this experiment are built from its
  rows under ``$LBF_OUT/runs`` (``python -m lbf.report --config PATH`` with
  ``$LBF_OUT/results/<experiment>`` and ``$LBF_OUT/figures/<experiment>``),
  and the driver exits with the status of that command. The report takes
  the rows of this experiment only and requires them to be exactly the
  config's grid; the driver also compares their number with the experiment
  manifest. With model runs left over, nothing is built.

Results do not depend on the number of workers.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_WORKERS = 3
DEFAULT_MAX_MINUTES = 80

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_HALT = 3

EXPERIMENT_SCHEMA = 1


def _say(message: str) -> None:
    print(f"drive: {message}", flush=True)


def run_canary(
    runtime: Mapping[str, Any],
    canary_path: Path | None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run the two probes, one subprocess per stage (both at once).

    Args:
        runtime: the ``runtime`` block of the config (stage variables).
        canary_path: canary file to compare with, or ``None``.
        config_path: the config, so that each probe process checks its
            environment against the config's stage variables.

    Returns:
        ``{"train": fingerprint, "eval": fingerprint}`` as printed by
        ``python -m lbf.envcheck`` (each with its ``"canary"`` comparison when
        a canary file is given).

    Raises:
        RuntimeError: a probe process fails; its message is the process's
            standard error.
    """
    from lbf import envcheck

    processes = {}
    for stage in envcheck.STAGES:
        command = [sys.executable, "-m", "lbf.envcheck", "--stage", stage]
        if config_path is not None:
            command += ["--config", str(config_path)]
        if canary_path is not None:
            command += ["--canary", str(canary_path)]
        processes[stage] = subprocess.Popen(
            command, env=envcheck.stage_environment(stage, runtime), cwd=REPO_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    results: dict[str, Any] = {}
    failures = []
    for stage, process in processes.items():
        out, err = process.communicate()
        if process.returncode != 0:
            failures.append(f"the {stage} probe exited with status {process.returncode}: {err.strip()}")
            continue
        try:
            results[stage] = json.loads(out)
        except json.JSONDecodeError:
            failures.append(f"the {stage} probe printed no fingerprint")
    if failures:
        raise RuntimeError("; ".join(failures))
    return results


def stage_command(
    stage: str,
    config_path: Path,
    run: Any,
    commit: str | None,
    plugins: Sequence[str],
    rescore: bool = False,
    canary_path: Path | None = None,
    probes_path: Path | None = None,
    driver_pid: int | None = None,
) -> list[str]:
    """Argument vector of one stage process (``sys.executable -m lbf.run
    <stage> ...``) for a ``lbf.run.ModelRun``. With ``driver_pid`` the stage
    ties itself to that process."""
    command = [
        sys.executable, "-m", "lbf.run", stage,
        "--config", str(config_path),
        "--n", str(run.n), "--seed", str(run.seed), "--model", run.model.name,
    ]
    if commit:
        command += ["--commit", commit]
    for module in plugins:
        command += ["--plugin", module]
    if probes_path is not None:
        command += ["--probes", str(probes_path)]
    if driver_pid is not None:
        command += ["--driver-pid", str(driver_pid)]
    if stage == "eval":
        if rescore:
            command.append("--rescore")
        if canary_path is not None:
            command += ["--canary", str(canary_path)]
    return command


class _Driver:
    """State of one driver invocation, shared by its worker threads."""

    def __init__(
        self, config_path: Path, config: Mapping[str, Any], dirs: Any, workers: int, max_minutes: float,
        commit: str | None, plugins: Sequence[str], canary_path: Path | None, rescore: bool,
        probes: Mapping[str, Any], probes_path: Path,
    ) -> None:
        from lbf import run

        self.run = run
        self.config_path = config_path
        self.config = config
        self.dirs = dirs
        self.workers = workers
        self.deadline = time.monotonic() + 60.0 * max_minutes
        self.commit = commit
        self.plugins = list(plugins)
        self.canary_path = canary_path
        self.rescore = rescore
        self.probes = probes
        self.probes_path = probes_path
        self.cfg_hash = run.config_hash(config)
        self.code_hash = run.result_code_hash()
        self.model_runs = run.enumerate_model_runs(config)
        # Identity of this invocation in the experiment manifest.
        self._pid_start = f"{os.getpid()}-{time.time_ns()}"
        self._totals: dict[int, int] = {}
        self.resolved = [self._resolve(model_run) for model_run in self.model_runs]
        # The dataset as it is at the start of this invocation: one digest
        # per run seed (one in all for a dataset that does not depend on the
        # seed).
        self._digests: dict[int | None, str] = {}
        self.data_digests = [self._data_digest(model_run) for model_run in self.model_runs]

        self.mutex = threading.Lock()
        self.settled: set[int] = set()       # indices not to be claimed again in this invocation
        self.held: dict[int, Path] = {}       # index -> lock file held by this driver
        self.processes: set[subprocess.Popen] = set()
        self.stop = threading.Event()
        self.terminated = False
        self.halted = False
        self.config_failure = False
        self.failed: list[str] = []
        self.finished = 0
        self.busy_elsewhere = 0

    # -- model runs ---------------------------------------------------------

    def _resolve(self, model_run: Any) -> int:
        if model_run.n != "all":
            return int(model_run.n)
        if model_run.seed not in self._totals:
            self._totals[model_run.seed] = self.run.key_count_total(
                self.config, model_run.seed, self.dirs, self.code_hash
            )
        return self._totals[model_run.seed]

    def _data_digest(self, model_run: Any) -> str:
        from lbf import data

        key = model_run.seed if data.dataset_is_seed_dependent(self.config["dataset"]) else None
        if key not in self._digests:
            self._digests[key] = self.run.current_data_digest(
                self.config, model_run.seed, self.dirs, self.code_hash
            )
        return self._digests[key]

    def name(self, index: int) -> str:
        model_run = self.model_runs[index]
        tree = self.run.run_tree(model_run.dataset, model_run.variant)
        return f"{tree} n={self.resolved[index]} seed={model_run.seed} {model_run.model.name}"

    def directory(self, index: int) -> Path:
        return self.run.run_dir(self.dirs, self.model_runs[index], self.resolved[index])

    def status(self, index: int) -> str | None:
        return self.run.run_status(
            self.directory(index), self.cfg_hash, self.code_hash, self.data_digests[index]
        )

    def _rescored(self, index: int) -> bool:
        try:
            record = json.loads((self.directory(index) / "rescore.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(record, dict) and record.get("eval_env") == self.probes["eval"].get("env_id")

    def _to_do(self, index: int) -> bool:
        status = self.status(index)
        if self.rescore:
            return status == self.run.STATUS_COMPLETE and not self._rescored(index)
        return status != self.run.STATUS_COMPLETE

    def claim(self, worker: int) -> tuple[int, str | None] | None:
        """The next model run for a worker, locked, with its resume status;
        ``None`` when the worker should stop."""
        with self.mutex:
            if self.stop.is_set():
                return None
            if time.monotonic() >= self.deadline:
                return None
            if self.run.pause_requested(self.dirs, worker):
                return None
            self.busy_elsewhere = 0
            for index, model_run in enumerate(self.model_runs):
                if index in self.settled:
                    continue
                if not self._to_do(index):
                    self.settled.add(index)
                    continue
                lock = self.run.lock_path(self.dirs, model_run, self.resolved[index])
                if not self.run.acquire_lock(lock):
                    self.busy_elsewhere += 1
                    continue
                # Another driver may have finished the run before the lock
                # was taken.
                if not self._to_do(index):
                    self.run.release_lock(lock)
                    self.settled.add(index)
                    continue
                self.settled.add(index)
                self.held[index] = lock
                return index, self.status(index)
            return None

    def release(self, index: int) -> None:
        with self.mutex:
            lock = self.held.pop(index, None)
        if lock is not None:
            self.run.release_lock(lock)

    # -- stage processes ----------------------------------------------------

    def launch(self, stage: str, index: int) -> int:
        """Run one stage process to its end; returns its exit status (a
        negative number for a signal)."""
        from lbf import envcheck

        model_run = self.model_runs[index]
        command = stage_command(
            stage, self.config_path, model_run, self.commit, self.plugins,
            rescore=self.rescore, canary_path=self.canary_path, probes_path=self.probes_path,
            driver_pid=os.getpid(),
        )
        log_dir = self.dirs.out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        tree = self.run.run_tree(model_run.dataset, model_run.variant)
        log_path = log_dir / f"{tree}__{self.resolved[index]}__{model_run.seed}__{model_run.model.name}.{stage}.log"
        with open(log_path, "ab") as log:
            log.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(command)}\n".encode())
            log.flush()
            with self.mutex:
                if self.stop.is_set() and self.terminated:
                    return -signal.SIGTERM
                process = subprocess.Popen(
                    command, env=envcheck.stage_environment(stage, self.config["runtime"]), cwd=REPO_ROOT,
                    stdout=log, stderr=subprocess.STDOUT,
                )
                self.processes.add(process)
            try:
                return process.wait()
            finally:
                with self.mutex:
                    self.processes.discard(process)

    def _stage_failed(self, index: int, stage: str, status: int) -> None:
        name = self.name(index)
        if self.terminated:
            return
        if status == EXIT_HALT:
            self.halted = True
            self.stop.set()
            _say(f"HALT: the {stage} stage of {name} met a halt condition (see its log)")
        elif status == EXIT_CONFIG:
            self.config_failure = True
            self.stop.set()
            _say(f"the {stage} stage of {name} stopped on a config, environment or path-policy error (see its log)")
        else:
            _say(f"the {stage} stage of {name} failed with status {status} (see its log)")
        with self.mutex:
            self.failed.append(f"{name} ({stage}: status {status})")

    def work(self, worker: int) -> None:
        while True:
            claimed = self.claim(worker)
            if claimed is None:
                return
            index, status = claimed
            try:
                stages = ["eval"] if (self.rescore or status == self.run.STATUS_TRAINED) else ["train", "eval"]
                started = time.monotonic()
                _say(f"worker {worker}: {self.name(index)}: {' + '.join(stages)}" + (" (rescore)" if self.rescore else ""))
                for stage in stages:
                    result = self.launch(stage, index)
                    if result != EXIT_OK:
                        self._stage_failed(index, stage, result)
                        break
                else:
                    with self.mutex:
                        self.finished += 1
                    _say(f"worker {worker}: {self.name(index)}: done in {time.monotonic() - started:.0f} s")
            finally:
                self.release(index)

    def terminate(self) -> None:
        """Stop claiming and stop the stage processes this driver started."""
        self.terminated = True
        self.stop.set()
        with self.mutex:
            processes = list(self.processes)
        for process in processes:
            try:
                process.terminate()
            except OSError:
                pass

    def release_all(self) -> None:
        with self.mutex:
            locks = list(self.held.values())
            self.held.clear()
        for lock in locks:
            self.run.release_lock(lock)

    # -- experiment manifest ------------------------------------------------

    def write_manifest(self, started_utc: str, exit_status: int | None) -> dict[str, Any]:
        from lbf import report

        path = self.run.experiment_manifest_path(self.dirs, self.config)
        previous: list[Any] = []
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("config_hash") == self.cfg_hash and old.get("code_hash") == self.code_hash:
                previous = [entry for entry in old.get("invocations", []) if entry.get("pid_start") != self._pid_start]
        except (OSError, ValueError, AttributeError):
            pass
        statuses = [self.status(index) for index in range(len(self.model_runs))]
        runs = [
            {
                "dataset": model_run.dataset, "n": self.resolved[index], "n_config": model_run.n,
                "seed": model_run.seed, "model": model_run.model.name, "status": statuses[index],
            }
            for index, model_run in enumerate(self.model_runs)
        ]
        manifest = {
            "schema": EXPERIMENT_SCHEMA,
            "experiment": self.config["name"],
            "config": self.config,
            "config_hash": self.cfg_hash,
            "code_hash": self.code_hash,
            "code_commit": self.commit or None,
            "reporting": self.config["reporting"],
            "expected_rows": report.expected_cells(self.config),
            "model_runs": len(runs),
            "model_runs_complete": sum(status == self.run.STATUS_COMPLETE for status in statuses),
            "complete": all(status == self.run.STATUS_COMPLETE for status in statuses),
            "runs": runs,
            "invocations": previous + [{
                "pid_start": self._pid_start,
                "started_utc": started_utc,
                "finished_utc": None if exit_status is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "exit_status": exit_status,
                "workers": self.workers,
                "rescore": self.rescore,
                "canary_file": None if self.canary_path is None else self.canary_path.name,
                "probes": self.probes,
                "finished_model_runs": self.finished,
                "failed": list(self.failed),
            }],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return manifest


def drive(
    config_path: Path,
    workers: int = DEFAULT_WORKERS,
    max_minutes: float = DEFAULT_MAX_MINUTES,
    commit: str | None = None,
    plugins: Sequence[str] = (),
    canary_path: Path | None = None,
    rescore: bool = False,
) -> int:
    """Run the driver loop described in the module docstring.

    Returns:
        :data:`EXIT_OK` when it stops with nothing left to claim or at the
        time limit or pause flag; :data:`EXIT_HALT` after a halt condition;
        :data:`EXIT_CONFIG` for a config, environment or path-policy error;
        :data:`EXIT_ERROR` when a stage failed for another reason;
        ``128 + signal number`` when it was stopped by a signal.
    """
    import lbf
    from lbf import envcheck, models, run

    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    config_path = Path(config_path).resolve()
    canary_path = None if canary_path is None else Path(canary_path).resolve()
    try:
        if workers < 1:
            raise lbf.FormatError("--workers must be at least 1")
        for module in plugins:
            models.load_plugin_module(module)
        config = run.load_config(config_path)
        run.check_startable(config, commit)
        dirs = run.resolve_dirs()
        if canary_path is not None:
            envcheck.load_canary(canary_path)
        probes = run_canary(config["runtime"], canary_path, config_path)
    except (lbf.FormatError, lbf.EnvironmentMismatch, lbf.PathPolicyError, FileNotFoundError, RuntimeError) as error:
        print(f"drive: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return EXIT_CONFIG

    for stage in envcheck.STAGES:
        result = probes[stage]
        _say(
            f"{stage} probe: env {result['env_id']}"
            + (f", chunk invariant: {result['chunk_invariant']}" if stage == envcheck.STAGE_EVAL else "")
            + (f", canary file: {result['canary']}" if "canary" in result else "")
        )

    logs = dirs.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    probes_path = logs / f"probes.{config['name']}.{os.getpid()}.json"
    probes_path.write_text(json.dumps(probes, sort_keys=True) + "\n", encoding="utf-8")

    try:
        driver = _Driver(
            config_path, config, dirs, workers, max_minutes, commit, plugins, canary_path, rescore,
            probes, probes_path,
        )
    except (lbf.FormatError, lbf.EnvironmentMismatch, FileNotFoundError) as error:
        print(f"drive: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        probes_path.unlink(missing_ok=True)
        return EXIT_CONFIG
    except lbf.DataAssertionError as error:
        print(f"drive: HALT: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        probes_path.unlink(missing_ok=True)
        return EXIT_HALT

    received: list[int] = []

    def on_signal(number: int, frame: Any) -> None:
        received.append(number)
        driver.terminate()

    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[number] = signal.signal(number, on_signal)

    exit_status = EXIT_ERROR
    try:
        driver.write_manifest(started_utc, None)
        threads = [
            threading.Thread(target=driver.work, args=(worker,), name=f"worker-{worker}", daemon=True)
            for worker in range(workers)
        ]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=0.2)

        if received:
            exit_status = 128 + received[0]
        elif driver.halted:
            exit_status = EXIT_HALT
        elif driver.config_failure:
            exit_status = EXIT_CONFIG
        elif driver.failed:
            exit_status = EXIT_ERROR
        else:
            exit_status = EXIT_OK
    finally:
        driver.release_all()
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
        probes_path.unlink(missing_ok=True)
        manifest = driver.write_manifest(started_utc, exit_status)

    remaining = manifest["model_runs"] - manifest["model_runs_complete"]
    _say(
        f"{driver.finished} model run(s) finished in this invocation; "
        f"{manifest['model_runs_complete']} of {manifest['model_runs']} complete"
        + (f"; {driver.busy_elsewhere} held by another driver" if driver.busy_elsewhere else "")
        + (f"; {len(driver.failed)} failed" if driver.failed else "")
        + (f"; stopped with {remaining} left" if remaining and exit_status == EXIT_OK and not rescore else "")
    )
    return exit_status


def report_dirs(dirs: Any, config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Results and figures directories of the report the driver builds for
    one experiment: ``$LBF_OUT/results/<experiment>`` and
    ``$LBF_OUT/figures/<experiment>``."""
    return dirs.out / "results" / config["name"], dirs.out / "figures" / config["name"]


def build_report(config_path: Path) -> int:
    """Build the tables and figures of the config's experiment from its rows
    under ``$LBF_OUT/runs`` if every model run of the config is complete;
    returns the exit status of ``python -m lbf.report --config`` (:data:`EXIT_OK`
    without building when runs are left; :data:`EXIT_CONFIG` when the row
    count of the built metrics table differs from the experiment manifest)."""
    from lbf import run

    config = run.load_config(config_path)
    dirs = run.resolve_dirs()
    try:
        manifest = json.loads(run.experiment_manifest_path(dirs, config).read_text())
    except (OSError, ValueError):
        manifest = {}
    if (
        manifest.get("complete") is not True
        or manifest.get("config_hash") != run.config_hash(config)
        or manifest.get("code_hash") != run.result_code_hash()
    ):
        _say("report: not built, model runs are left")
        return EXIT_OK
    results, figures = report_dirs(dirs, config)
    command = [
        sys.executable, "-m", "lbf.report", "--runs", str(dirs.out / "runs"),
        "--results", str(results), "--figures", str(figures), "--config", str(Path(config_path).resolve()),
    ]
    done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    if done.returncode != EXIT_OK:
        sys.stderr.write(done.stderr)
        _say(f"report: failed with status {done.returncode}")
        return done.returncode
    # The report has checked the rows against the config's grid; the count
    # is compared with what this driver recorded for the experiment as well.
    with open(results / "metrics.csv", "r", encoding="utf-8", newline="") as handle:
        rows = sum(1 for _ in handle) - 1
    if rows != manifest.get("expected_rows"):
        _say(
            f"report: the metrics table has {rows} rows, the experiment manifest expects "
            f"{manifest.get('expected_rows')}"
        )
        return EXIT_CONFIG
    written = done.stdout.split()
    _say(f"report: {len(written)} file(s) in {results} and {figures}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    import argparse

    parser = argparse.ArgumentParser(prog="drive.py", description="Run the model runs of a config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)
    parser.add_argument("--commit", default=None)
    parser.add_argument("--plugin", action="append", default=[])
    parser.add_argument("--canary", type=Path, default=None)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    status = drive(
        args.config, workers=args.workers, max_minutes=args.max_minutes, commit=args.commit,
        plugins=args.plugin, canary_path=args.canary, rescore=args.rescore,
    )
    if status == EXIT_OK and args.report and not args.rescore:
        status = build_report(args.config)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
