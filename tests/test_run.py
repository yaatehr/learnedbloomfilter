"""Runner and driver: configs and hashes, path policy, manifest and resume,
locks, the two stage processes and their assertions, rescore.

Cells are run as subprocesses on generated hostnames (the session fixtures of
``conftest.py``). Nothing here reads a dataset file.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import lbf
from lbf import data, envcheck, protocol, report, run, train

from conftest import REPO_ROOT, SYNTHETIC_CONFIG, directory_environ, drive_subprocess, write_config


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_driver():
    spec = importlib.util.spec_from_file_location("lbf_test_drive", REPO_ROOT / "scripts" / "drive.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(stage_name: str, config_path: Path, env: dict, n, seed: int, model: str, *extra: str, runtime=None):
    """Run one stage process the way the driver does."""
    return subprocess.run(
        [sys.executable, "-m", "lbf.run", stage_name, "--config", str(config_path),
         "--n", str(n), "--seed", str(seed), "--model", model, *extra],
        env=envcheck.stage_environment(stage_name, runtime or SYNTHETIC_CONFIG["runtime"], base=env),
        cwd=REPO_ROOT, capture_output=True, text=True,
    )


def rows_text(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def tree_bytes(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def small_config(**changes) -> dict:
    """The synthetic config reduced to the n-gram model (two fast model
    runs), with ``changes`` applied."""
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config["models"] = [config["models"][1]]
    config["targets"] = ["1/10"]
    config.update(changes)
    return config


@pytest.fixture
def in_process_driver(one_worker_run, monkeypatch):
    """The driver module with the probes of the session's one-worker
    invocation in place of a new probe run (same host and environment), and
    a function that points the directory variables at a test's directories."""
    driver = load_driver()
    monkeypatch.setattr(driver, "run_canary", lambda *args, **kwargs: copy.deepcopy(one_worker_run.probes))

    def use(out: Path, data_dir: Path | None = None, cache: Path | None = None):
        monkeypatch.setenv("LBF_OUT", str(out))
        monkeypatch.setenv("LBF_DATA", str(data_dir or one_worker_run.data))
        monkeypatch.setenv("LBF_CACHE", str(cache or one_worker_run.cache))
        return driver

    return use


# ---------------------------------------------------------------------------
# Configs and hashes
# ---------------------------------------------------------------------------


def test_the_synthetic_config_and_the_public_configs_are_valid():
    run.validate_config(copy.deepcopy(SYNTHETIC_CONFIG))
    smoke = run.load_config(REPO_ROOT / "configs" / "smoke.json")
    assert smoke["reporting"] is False
    # The smoke run is not a reporting run: it uses a development seed and
    # touches no cell of a reporting grid.
    assert smoke["seeds"] == [1000] and not set(smoke["seeds"]) & set(run.REPORTING_SEEDS)
    run.check_startable(smoke, None)
    canary = envcheck.load_canary(REPO_ROOT / "configs" / "canary.json")
    assert set(canary) >= {"schema", "train_env", "eval_env"}


def test_reporting_seeds_are_run_only_by_reporting_configs(tmp_path, one_worker_run, in_process_driver, probes_file):
    assert run.REPORTING_SEEDS == (101, 102, 103, 104, 105)
    run.check_startable(small_config(), None)
    run.check_startable(small_config(seeds=[1000, 1001, 100, 106]), None)
    for seeds in ([101], [1000, 103], [105, 104]):
        draft = small_config(seeds=seeds)
        run.validate_config(copy.deepcopy(draft))          # a draft of a reporting config is a valid config
        with pytest.raises(lbf.FormatError, match="is not marked reporting and names the reporting seed"):
            run.check_startable(draft, None)
        with pytest.raises(lbf.FormatError, match="reporting seed"):
            run.check_startable(draft, "0" * 40)           # a commit id does not make it a reporting config
    reporting = small_config(seeds=[101, 102], reporting=True)
    run.check_startable(reporting, "0" * 40)
    with pytest.raises(lbf.FormatError, match="commit id"):
        run.check_startable(reporting, None)
    run.check_startable(small_config(reporting=True), "0" * 40)

    # Neither the driver nor a stage process starts such a config.
    config_path = write_config(tmp_path, small_config(seeds=[101], key_counts=[200]))
    out = tmp_path / "out"
    driver = in_process_driver(out)
    assert driver.drive(config_path, workers=1) == driver.EXIT_CONFIG
    for stage_name in ("train", "eval"):
        done = stage(stage_name, config_path, one_worker_run.environ(out), 200, 101, "ngram_d8",
                     "--probes", str(probes_file))
        assert done.returncode == run.EXIT_CONFIG and "reporting seed" in done.stderr, done.stderr
    assert not (out / "runs").exists()


@pytest.mark.parametrize("change, key", [
    (lambda c: c.pop("delta"), "delta"),
    (lambda c: c.update(extra=1), "extra"),
    (lambda c: c.update(schema=2), "schema"),
    (lambda c: c.update(name="Bad Name"), "name"),
    (lambda c: c.update(reporting="yes"), "reporting"),
    (lambda c: c.update(variant="other"), "variant"),
    (lambda c: c.update(label="two\nlines"), "label"),
    (lambda c: c["dataset"].update(name="superseded"), "dataset"),
    (lambda c: c["dataset"].pop("data_seed"), "dataset"),
    (lambda c: c.update(split={"type": "random"}), "split"),
    (lambda c: c.update(seeds=[]), "seeds"),
    (lambda c: c.update(seeds=[1, 1]), "seeds"),
    (lambda c: c.update(seeds=[-1]), "seeds"),
    (lambda c: c.update(key_counts=[0]), "key_counts"),
    (lambda c: c.update(key_counts=[200, 200]), "key_counts"),
    (lambda c: c.update(key_counts=["some"]), "key_counts"),
    (lambda c: c.update(targets=["0.1"]), "targets"),
    (lambda c: c.update(targets=["1/10", "2/20"]), "targets"),
    (lambda c: c.update(delta=-0.1), "delta"),
    (lambda c: c.update(models=[]), "models"),
    (lambda c: c["models"].append(dict(c["models"][0])), "models"),
    (lambda c: c["models"][0].update(key_counts=[999]), "models"),
    (lambda c: c["training"].update(min_steps=100), "training"),
    (lambda c: c["runtime"].update(threads=2), "runtime"),
    (lambda c: c["runtime"].update(score_chunk=128), "runtime"),
    (lambda c: c["runtime"].pop("eval_vars"), "runtime"),
    (lambda c: c["runtime"].update(throughput_reference={"unknown_model": 5.0}), "runtime"),
    (lambda c: c["runtime"].update(throughput_reference={"ngram_d8": 0}), "runtime"),
    (lambda c: c.update(keep_filters="some"), "keep_filters"),
    (lambda c: c.update(keep_filters=[{"n": 5, "seed": 1, "model": "ngram_d8"}]), "keep_filters"),
])
def test_an_invalid_config_is_rejected_by_key(change, key):
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    change(config)
    with pytest.raises(lbf.FormatError, match=key):
        run.validate_config(config)


def test_load_config_reads_json_and_names_the_file(tmp_path):
    path = write_config(tmp_path, copy.deepcopy(SYNTHETIC_CONFIG))
    assert run.load_config(path) == SYNTHETIC_CONFIG
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(lbf.FormatError, match="bad.json"):
        run.load_config(bad)
    with pytest.raises(FileNotFoundError):
        run.load_config(tmp_path / "missing.json")


def test_config_hash_is_over_canonical_json():
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    reordered = dict(reversed(list(config.items())))
    assert run.canonical_json({"b": 1, "a": [1.5, "x"]}) == b'{"a":[1.5,"x"],"b":1}'
    assert run.config_hash(config) == run.config_hash(reordered)
    assert run.config_hash(config) == hashlib.sha256(run.canonical_json(config)).hexdigest()
    changed = copy.deepcopy(config)
    changed["runtime"]["eval_vars"]["MKL_CBWR"] = "AUTO"
    assert run.config_hash(changed) != run.config_hash(config)
    with pytest.raises(ValueError):
        run.canonical_json({"x": float("nan")})


def test_result_code_hash_covers_exactly_the_result_code(tmp_path):
    package = tmp_path / "lbf"
    shutil.copytree(REPO_ROOT / "lbf", package, ignore=shutil.ignore_patterns("__pycache__"))
    reference = run.result_code_hash(package)
    assert reference == run.result_code_hash()
    names = [path.relative_to(package).as_posix() for path in run.result_code_files(package)]
    assert names[:2] == ["data.py", "encode.py"] and names[-1] == "train.py"
    assert "models/__init__.py" in names and "models/char_rnn.py" in names and "models/ngram_lr.py" in names
    assert "run.py" not in names and "report.py" not in names and "envcheck.py" not in names

    # The definition, recomputed.
    digest = hashlib.sha256()
    for name in names:
        content = (package / name).read_bytes()
        digest.update(name.encode() + b"\x00" + len(content).to_bytes(8, "little") + content)
    assert digest.hexdigest() == reference

    (package / "report.py").write_text("# changed\n")
    (package / "run.py").write_text("# changed\n")
    assert run.result_code_hash(package) == reference
    with open(package / "protocol.py", "a") as handle:
        handle.write("\n")
    changed = run.result_code_hash(package)
    assert changed != reference
    (package / "models" / "extra.py").write_text("")
    assert run.result_code_hash(package) != changed


def test_model_runs_are_enumerated_in_config_order():
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config["seeds"] = [5, 3]
    config["models"][1]["key_counts"] = ["all"]
    runs = run.enumerate_model_runs(config)
    assert [(r.seed, r.n, r.model.name) for r in runs] == [
        (5, 200, "gru_e4_h4"), (5, "all", "gru_e4_h4"), (5, "all", "ngram_d8"),
        (3, 200, "gru_e4_h4"), (3, "all", "gru_e4_h4"), (3, "all", "ngram_d8"),
    ]
    assert all(r.experiment == "synth" and r.dataset == "syn" for r in runs)
    assert run.find_model_run(config, "all", 3, "ngram_d8") == runs[-1]
    with pytest.raises(lbf.FormatError):
        run.find_model_run(config, 200, 3, "ngram_d8")
    assert report.expected_cells(config) == 2 * (2 * 2 * 3 + 1 * 1 * 3)


def test_list_command_prints_the_model_runs(tmp_path):
    path = write_config(tmp_path, copy.deepcopy(SYNTHETIC_CONFIG))
    done = subprocess.run(
        [sys.executable, "-m", "lbf.run", "list", "--config", str(path)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert done.returncode == 0
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert lines == [
        {"dataset": "syn", "model": "gru_e4_h4", "n": 200, "seed": 1},
        {"dataset": "syn", "model": "ngram_d8", "n": 200, "seed": 1},
        {"dataset": "syn", "model": "gru_e4_h4", "n": "all", "seed": 1},
        {"dataset": "syn", "model": "ngram_d8", "n": "all", "seed": 1},
    ]


def test_the_package_makes_no_git_or_subprocess_call():
    for path in sorted((REPO_ROOT / "lbf").rglob("*.py")):
        text = path.read_text()
        assert "import subprocess" not in text and "os.system" not in text and "os.popen" not in text, path


# ---------------------------------------------------------------------------
# Path policy
# ---------------------------------------------------------------------------


def make_work_tree(root: Path, url: str | None) -> Path:
    (root / ".git").mkdir(parents=True)
    config = "[core]\n\trepositoryformatversion = 0\n"
    if url is not None:
        config += f'[remote "origin"]\n\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
    config += '[branch "main"]\n\tremote = origin\n'
    (root / ".git" / "config").write_text(config)
    return root


@pytest.mark.parametrize("url, expected", [
    ("https://github.com/yaatehr/learnedbloomfilter", "yaatehr/learnedbloomfilter"),
    ("https://github.com/yaatehr/learnedbloomfilter.git", "yaatehr/learnedbloomfilter"),
    ("https://github.com/Yaatehr/LearnedBloomFilter.git/", "yaatehr/learnedbloomfilter"),
    ("git@github.com:yaatehr/learnedbloomfilter.git", "yaatehr/learnedbloomfilter"),
    ("ssh://git@github.com/yaatehr/learnedbloomfilter", "yaatehr/learnedbloomfilter"),
    ("http://local_proxy@127.0.0.1:8080/git/yaatehr/learnedbloomfilter", "yaatehr/learnedbloomfilter"),
    ("https://github.com/yaatehr/learnedbloomfilter-extra.git", "yaatehr/learnedbloomfilter-extra"),
    ("https://example.org/a/b/c/d.git", "c/d"),
])
def test_owner_and_repository_of_a_url(url, expected):
    assert run.normalize_owner_repo(url) == expected


def test_work_trees_and_their_origin_are_read_from_files(tmp_path):
    public = make_work_tree(tmp_path / "public", "https://github.com/yaatehr/learnedbloomfilter.git")
    assert run.work_tree_of(public / "a" / "b") == public
    assert run.work_tree_of(tmp_path / "elsewhere") is None
    assert run.origin_owner_repo(public) == run.PUBLIC_OWNER_REPO
    assert run.origin_owner_repo(make_work_tree(tmp_path / "plain", None)) is None

    # A linked work tree: ".git" is a file naming a directory whose
    # "commondir" leads to the repository that holds the config.
    linked = tmp_path / "linked"
    linked.mkdir()
    private_dir = public / ".git" / "worktrees" / "linked"
    private_dir.mkdir(parents=True)
    (private_dir / "commondir").write_text("../..\n")
    (linked / ".git").write_text(f"gitdir: {private_dir}\n")
    assert run.work_tree_of(linked / "runs") == linked
    assert run.origin_owner_repo(linked) == run.PUBLIC_OWNER_REPO

    # A symbolic link into a work tree is resolved first.
    (tmp_path / "link").symlink_to(public / "inside", target_is_directory=True)
    assert run.work_tree_of(tmp_path / "link" / "x") == public


def test_outputs_inside_a_public_work_tree_are_refused(tmp_path):
    code = make_work_tree(tmp_path / "code", "https://example.org/someone/fork.git")
    public = make_work_tree(tmp_path / "public", "git@github.com:yaatehr/learnedbloomfilter.git")
    sibling = make_work_tree(tmp_path / "other", "https://github.com/yaatehr/learnedbloomfilter-extra")
    free = tmp_path / "free"
    good = run.Dirs(out=sibling / "runs-root", data=sibling / "data", cache=free / "cache")
    run.check_dirs(good, code_dir=code / "lbf")

    for name in ("out", "data"):
        for place in (public / "results", code / "out", code):
            dirs = run.Dirs(**{**good.__dict__, name: place})
            with pytest.raises(lbf.PathPolicyError, match=f"LBF_{name.upper()}"):
                run.check_dirs(dirs, code_dir=code / "lbf")
    # The running code's own tree is refused whatever its origin, and the
    # default code directory is this checkout.
    with pytest.raises(lbf.PathPolicyError):
        run.check_dirs(run.Dirs(out=REPO_ROOT / "runs", data=free, cache=free / "cache"))
    with pytest.raises(lbf.PathPolicyError):
        run.check_output_dir(public / "figures", code_dir=code, what="figures directory")
    run.check_output_dir(sibling / "figures", code_dir=code)


def test_a_cache_inside_any_git_work_tree_is_refused(tmp_path):
    code = make_work_tree(tmp_path / "code", None)
    sibling = make_work_tree(tmp_path / "other", "https://github.com/yaatehr/learnedbloomfilter-extra")
    plain = make_work_tree(tmp_path / "plain", None)
    for place in (sibling / "cache", plain, code / "cache"):
        with pytest.raises(lbf.PathPolicyError, match="LBF_CACHE"):
            run.check_dirs(run.Dirs(out=tmp_path / "o", data=tmp_path / "d", cache=place), code_dir=code)


def test_resolve_dirs_requires_and_creates_the_three_directories(tmp_path):
    code = make_work_tree(tmp_path / "code", None)
    environ = {"LBF_OUT": str(tmp_path / "o"), "LBF_DATA": str(tmp_path / "d"), "LBF_CACHE": str(tmp_path / "c")}
    dirs = run.resolve_dirs(environ, code_dir=code)
    assert dirs == run.Dirs(tmp_path / "o", tmp_path / "d", tmp_path / "c")
    assert all(path.is_dir() for path in (dirs.out, dirs.data, dirs.cache))
    for missing in environ:
        with pytest.raises(lbf.PathPolicyError, match=missing):
            run.resolve_dirs({k: v for k, v in environ.items() if k != missing}, code_dir=code)
    public = make_work_tree(tmp_path / "public", "https://github.com/yaatehr/learnedbloomfilter")
    with pytest.raises(lbf.PathPolicyError):
        run.resolve_dirs({**environ, "LBF_OUT": str(public / "runs")}, code_dir=code)
    assert not (public / "runs").exists()


def test_a_stage_process_refuses_output_inside_this_checkout_or_a_public_tree(tmp_path, one_worker_run, probes_file):
    public = make_work_tree(tmp_path / "public", "https://github.com/yaatehr/learnedbloomfilter.git")
    git_tree = make_work_tree(tmp_path / "tree", None)
    # A local clone of the public clone: its origin is a path on this file
    # system, not the public URL.
    local_clone = make_work_tree(tmp_path / "local-clone", str(public))
    cases = [
        ({"LBF_OUT": str(public / "out")}, "LBF_OUT"),
        ({"LBF_OUT": str(REPO_ROOT / "runs" / "x")}, "LBF_OUT"),
        ({"LBF_DATA": str(public / "data")}, "LBF_DATA"),
        ({"LBF_CACHE": str(git_tree / "cache")}, "LBF_CACHE"),
        ({"LBF_OUT": str(local_clone / "out")}, "LBF_OUT"),
        ({"LBF_DATA": str(local_clone / "data")}, "LBF_DATA"),
    ]
    for change, name in cases:
        env = directory_environ(tmp_path / "out", tmp_path / "data", tmp_path / "cache")
        env.update(change)
        done = stage("train", one_worker_run.config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
        assert done.returncode == run.EXIT_CONFIG, done.stderr
        assert "PathPolicyError" in done.stderr and name in done.stderr
    assert not (public / "out").exists() and not (REPO_ROOT / "runs").exists()
    assert not (git_tree / "cache").exists() and not (tmp_path / "out" / "runs").exists()
    assert not (local_clone / "out").exists() and not (local_clone / "data").exists()


def make_bare_repository(root: Path, url: str | None) -> Path:
    root.mkdir(parents=True)
    (root / "HEAD").write_text("ref: refs/heads/main\n")
    config = "[core]\n\tbare = true\n"
    if url is not None:
        config += f'[remote "origin"]\n\turl = {url}\n'
    (root / "config").write_text(config)
    return root


def test_local_clones_of_a_public_tree_are_public_trees(tmp_path, monkeypatch):
    public = make_work_tree(tmp_path / "public", "git@github.com:yaatehr/learnedbloomfilter.git")
    private = make_work_tree(tmp_path / "private", None)
    elsewhere = make_work_tree(tmp_path / "elsewhere", "https://example.org/someone/notes.git")
    code = make_work_tree(tmp_path / "code", None)

    def refused(tree: Path) -> bool:
        assert run.is_public_tree(tree) == (run.is_public_tree(tree, max_depth=run.PUBLIC_ORIGIN_DEPTH))
        try:
            run.check_output_dir(tree / "runs", code_dir=code)
        except lbf.PathPolicyError as error:
            assert "public repository" in str(error)
            assert run.is_public_tree(tree)
            return True
        assert not run.is_public_tree(tree)
        return False

    assert refused(public) and not refused(private) and not refused(elsewhere)

    # Every way git writes a local origin.
    assert refused(make_work_tree(tmp_path / "c1", str(public)))
    assert refused(make_work_tree(tmp_path / "c2", str(public) + "/"))
    assert refused(make_work_tree(tmp_path / "c3", str(public / ".git")))
    assert refused(make_work_tree(tmp_path / "c4", f"file://{public}"))
    assert refused(make_work_tree(tmp_path / "c5", f"file://localhost{public}"))
    assert refused(make_work_tree(tmp_path / "c6", "../public"))            # relative to the work tree
    # Through a bare mirror, named with or without its ".git".
    mirror = make_bare_repository(tmp_path / "mirror.git", str(public))
    assert refused(make_work_tree(tmp_path / "c7", str(mirror)))
    assert refused(make_work_tree(tmp_path / "c8", str(tmp_path / "mirror")))
    # A clone of a clone of a clone.
    chain = public
    for step in range(run.PUBLIC_ORIGIN_DEPTH):
        chain = make_work_tree(tmp_path / f"chain{step}", str(chain))
        assert refused(chain)
    # One step further than the rule follows: refused, because what cannot
    # be established is not accepted.
    assert refused(make_work_tree(tmp_path / "too-deep", str(chain)))
    assert not run.is_public_tree(make_work_tree(tmp_path / "shallow", str(private)), max_depth=1)

    # Local clones of trees that are not public stay usable, also when the
    # chain is long, ends nowhere or runs in a circle.
    assert not refused(make_work_tree(tmp_path / "p1", str(private)))
    assert not refused(make_work_tree(tmp_path / "p2", str(elsewhere)))
    assert not refused(make_work_tree(tmp_path / "p3", str(tmp_path / "gone")))
    assert not refused(make_work_tree(tmp_path / "p4", "file://otherhost/" + str(public).lstrip("/")))
    assert not refused(make_work_tree(tmp_path / "p5", "otherhost:" + str(public).lstrip("/")))
    first = make_work_tree(tmp_path / "loop-a", str(tmp_path / "loop-b"))
    make_work_tree(tmp_path / "loop-b", str(first))
    assert not refused(first)

    # A checkout of this code is a public tree whatever remote it names: a
    # fork, a copy without an origin, a clone whose origin is gone.
    for name, url in (("fork", "https://example.org/someone/fork.git"), ("copy", None), ("lost", str(tmp_path / "gone"))):
        tree = make_work_tree(tmp_path / name, url)
        assert not refused(tree)
        for marker in run.PACKAGE_MARKERS:
            (tree / marker).parent.mkdir(parents=True, exist_ok=True)
            (tree / marker).write_text("")
        assert run.holds_this_package(tree) and refused(tree)
        assert refused(make_work_tree(tmp_path / f"{name}-clone", str(tree)))
    assert run.holds_this_package(REPO_ROOT) and run.is_public_tree(REPO_ROOT)


# ---------------------------------------------------------------------------
# Manifest, locks and the pause flag
# ---------------------------------------------------------------------------


def test_manifest_round_trip_and_resume_status(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    assert run.read_manifest(directory) is None
    assert run.run_status(directory, "c", "k", "d") is None
    (directory / "model.f32.lbfm").write_bytes(b"12345")
    manifest = {
        "schema": run.MANIFEST_SCHEMA, "status": run.STATUS_TRAINED, "config_hash": "c", "code_hash": "k",
        "dataset": {"name": "ds", "data_sha256": "d"},
        "files": {"model.f32.lbfm": {"bytes": 5, "sha256": "x"}}, "value": np.float64(1.5), "count": np.int64(3),
    }
    run.write_manifest(directory, manifest)
    assert run.read_manifest(directory)["value"] == 1.5 and run.read_manifest(directory)["count"] == 3
    assert not list(directory.glob(".*"))
    assert run.run_status(directory, "c", "k", "d") == run.STATUS_TRAINED
    assert run.run_status(directory, "other", "k", "d") is None
    assert run.run_status(directory, "c", "other", "d") is None
    # A run made on other data than the dataset holds now is not resumed.
    assert run.run_status(directory, "c", "k", "other") is None
    assert run.run_status(directory, "c", "k", "") is None
    run.write_manifest(directory, {key: value for key, value in manifest.items() if key != "dataset"})
    assert run.run_status(directory, "c", "k", "d") is None
    run.write_manifest(directory, {**manifest, "dataset": {"name": "ds"}})
    assert run.run_status(directory, "c", "k", "d") is None and run.run_status(directory, "c", "k", "") is None
    run.write_manifest(directory, {**manifest, "status": run.STATUS_COMPLETE})
    assert run.run_status(directory, "c", "k", "d") == run.STATUS_COMPLETE
    (directory / "model.f32.lbfm").write_bytes(b"1234")
    assert run.run_status(directory, "c", "k", "d") is None
    (directory / "model.f32.lbfm").unlink()
    assert run.run_status(directory, "c", "k", "d") is None
    (directory / "manifest.json").write_text("{broken")
    assert run.run_status(directory, "c", "k", "d") is None
    with pytest.raises(lbf.FormatError):
        run.read_manifest(directory)


def test_a_lock_is_exclusive_and_released_only_by_its_owner(tmp_path):
    path = tmp_path / "locks" / "a.lock"
    assert run.acquire_lock(path) is True
    record = json.loads(path.read_text())
    assert record["pid"] == os.getpid() and abs(record["start_time"] - time.time()) < 60
    assert run.acquire_lock(path) is False

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        foreign = tmp_path / "locks" / "b.lock"
        foreign.write_text(json.dumps({"pid": other.pid, "start_time": time.time()}))
        assert run.acquire_lock(foreign) is False
        run.release_lock(foreign)
        assert foreign.exists()
    finally:
        other.kill()
        other.wait()
    run.release_lock(path)
    assert not path.exists()
    run.release_lock(path)


def test_a_lock_of_a_dead_process_is_reclaimed(tmp_path):
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    path = tmp_path / "dead.lock"
    path.write_text(json.dumps({"pid": finished.pid, "start_time": time.time()}))
    assert run.acquire_lock(path) is True
    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_a_lock_older_than_three_hours_is_reclaimed(tmp_path):
    assert run.LOCK_MAX_AGE_S == 3 * 3600
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        now = time.time()
        path = tmp_path / "old.lock"
        path.write_text(json.dumps({"pid": other.pid, "start_time": now - 3 * 3600 + 30}))
        assert run.acquire_lock(path, now=now) is False
        path.write_text(json.dumps({"pid": other.pid, "start_time": now - 3 * 3600 - 30}))
        assert run.acquire_lock(path, now=now) is True
        assert json.loads(path.read_text())["pid"] == os.getpid()
    finally:
        other.kill()
        other.wait()


def test_an_unreadable_lock_and_a_reused_pid_are_stale(tmp_path):
    path = tmp_path / "broken.lock"
    path.write_text("not json")
    assert run.acquire_lock(path) is True
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        ticks = run._process_start_ticks(other.pid)
        if ticks is None:
            pytest.skip("this system does not report process start times")
        reused = tmp_path / "reused.lock"
        reused.write_text(json.dumps({"pid": other.pid, "start_time": time.time(), "proc_start": ticks}))
        assert run.acquire_lock(reused) is False
        reused.write_text(json.dumps({"pid": other.pid, "start_time": time.time(), "proc_start": ticks - 1000}))
        assert run.acquire_lock(reused) is True
    finally:
        other.kill()
        other.wait()


def test_the_pause_flag_is_a_file(tmp_path):
    dirs = run.Dirs(out=tmp_path, data=tmp_path, cache=tmp_path)
    assert not run.pause_requested(dirs) and not run.pause_requested(dirs, 1)
    (tmp_path / "PAUSE.1").write_text("")
    assert run.pause_requested(dirs, 1) and not run.pause_requested(dirs, 0) and not run.pause_requested(dirs)
    (tmp_path / "PAUSE").write_text("")
    assert run.pause_requested(dirs) and run.pause_requested(dirs, 0)


def test_the_thread_helper_can_be_called_twice():
    import torch

    envcheck.set_single_thread()
    envcheck.set_single_thread()
    assert torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1


# ---------------------------------------------------------------------------
# A whole experiment through the driver
# ---------------------------------------------------------------------------


def test_every_grid_cell_has_a_row_and_every_run_its_files(one_worker_run):
    config = one_worker_run.config
    directories = one_worker_run.run_dirs()
    assert [d.relative_to(one_worker_run.out / "runs").as_posix() for d in directories] == [
        "syn/200/1/gru_e4_h4", "syn/200/1/ngram_d8", "syn/600/1/gru_e4_h4", "syn/600/1/ngram_d8",
    ]
    frame = report.collect(one_worker_run.out / "runs")
    assert len(frame) == report.expected_cells(config) == 18
    cfg_hash, code_hash = run.config_hash(config), run.result_code_hash()
    dirs = run.Dirs(out=one_worker_run.out, data=one_worker_run.data, cache=one_worker_run.cache)
    data_digest = run.current_data_digest(config, 1, dirs)
    assert set(frame["data_sha256"]) == {data_digest}
    for directory in directories:
        manifest = run.read_manifest(directory)
        assert run.run_status(directory, cfg_hash, code_hash, data_digest) == run.STATUS_COMPLETE
        assert run.run_status(directory, cfg_hash, code_hash, "0" * 64) is None
        assert manifest["config_hash"] == cfg_hash and manifest["code_hash"] == code_hash
        assert manifest["code_commit"] is None and manifest["reporting"] is False
        for name, record in manifest["files"].items():
            assert (directory / name).stat().st_size == record["bytes"]
            assert sha256(directory / name) == record["sha256"]
        assert set(manifest["files"]) == set(tree_bytes(directory)) - {"manifest.json"}
        for fingerprint, stage_name in ((manifest["train_fingerprint"], "train"), (manifest["eval_fingerprint"], "eval")):
            assert fingerprint["stage"] == stage_name and fingerprint["torch_threads"] == 1
            assert fingerprint["env"] == config["runtime"][f"{stage_name}_vars"]
            assert fingerprint["env_id"] == one_worker_run.probes[stage_name]["env_id"]
            assert fingerprint["probe_source"] == "driver invocation"
        assert isinstance(manifest["eval_fingerprint"]["chunk_invariant"], bool)
        assert manifest["checks"]["data"] == "passed" and manifest["checks"]["sizes"] == "passed"
    manifest = json.loads((one_worker_run.out / "runs" / "syn" / "experiment.synth.json").read_text())
    assert manifest["complete"] is True and manifest["model_runs_complete"] == 4 and manifest["expected_rows"] == 18
    assert manifest["config"] == config and manifest["invocations"][-1]["exit_status"] == 0
    assert not list((one_worker_run.out / "locks").glob("*.lock"))


def test_rows_describe_the_files_on_disk(one_worker_run):
    for directory in one_worker_run.run_dirs():
        manifest = run.read_manifest(directory)
        chunk_invariant = manifest["eval_fingerprint"]["chunk_invariant"]
        for row in rows_text(directory / "rows.csv"):
            short = run.PRECISION_SHORT[row["precision"]]
            model_path = directory / f"model.{short}.lbfm"
            assert int(row["model_bits"]) == 8 * model_path.stat().st_size
            assert row["train_env"] == one_worker_run.probes["train"]["env_id"]
            assert row["eval_env"] == one_worker_run.probes["eval"]["env_id"]
            assert row["config_hash"] == manifest["config_hash"] and row["code_commit"] == ""
            assert row["label"] == "synthetic test run" and row["experiment"] == "synth"
            tag = row["eps_target"].replace("/", "-")
            if row["status"] != protocol.STATUS_OK:
                assert row["eps_target"] == "1/100" and row["status"] == protocol.STATUS_NOT_RUN
                assert row["total_bits"] == "" and not (directory / "filters" / f"{short}_{tag}.lbff").exists()
                continue
            filter_path = directory / "filters" / f"{short}_{tag}.lbff"
            # Charged T = 8 x (model file + filter file), and the filter on
            # disk is the one the row names.
            assert int(row["total_bits"]) == 8 * (model_path.stat().st_size + filter_path.stat().st_size)
            assert row["filter_sha256"] == sha256(filter_path)
            assert sha256(directory / "filters" / f"base_{tag}_target.lbff") == row["base_target_sha256"]
            assert sha256(directory / "filters" / f"{short}_{tag}_base_hat.lbff") == row["base_hat_sha256"]
            assert row["selfcheck"] == "pass"
            # The zero-false-negative check ran through the files, on every key.
            check = manifest["checks"]["zero_fn"][row["precision"]][row["eps_target"]]
            assert check["n_keys"] == int(row["n"]) and check["n_single"] == min(200, int(row["n"]))
            assert check["bit_identical"] is (True if chunk_invariant else None)
            flt = protocol.LearnedFilter.load(model_path, filter_path)
            assert flt.total_bits == int(row["total_bits"])
            if int(row["n"]) < int(row["n_keys_total"]):
                assert int(row["uninserted_n"]) == int(row["n_keys_total"]) - int(row["n"])
            else:
                assert row["uninserted_n"] == ""
        records = {(f["precision"], f["target"], f["role"]): f for f in manifest["filters"]}
        assert all(record["kept"] for record in records.values())
        for (precision, target, role), record in records.items():
            if role == "backup":
                name = f"{run.PRECISION_SHORT[precision]}_{target.replace('/', '-')}.lbff"
                assert record["sha256"] == sha256(directory / "filters" / name)
                assert record["bytes"] == (directory / "filters" / name).stat().st_size


def test_every_model_has_its_threshold_table_and_training_curve(one_worker_run):
    for directory in one_worker_run.run_dirs():
        manifest = run.read_manifest(directory)
        with open(directory / "train_curve.csv", newline="") as handle:
            curve = list(csv.DictReader(handle))
        assert [int(r["step"]) for r in curve] == [10, 20, 30]
        assert manifest["training"]["steps"] == 30 and float(curve[-1]["lr"]) < float(curve[0]["lr"])
        for precision in manifest["model"]["precisions"]:
            path = directory / f"tau_table.{run.PRECISION_SHORT[precision]}.csv"
            with open(path, newline="") as handle:
                reader = csv.reader(handle)
                assert tuple(next(reader)) == report.TAU_TABLE_COLUMNS
                table = [dict(zip(report.TAU_TABLE_COLUMNS, fields)) for fields in reader]
            candidates = [r for r in table if r["target"] != ""]
            roc = [r for r in table if r["target"] == ""]
            # 49 candidates for each target that was run; the ROC grid.
            assert sorted({r["target"] for r in candidates}) == ["1/10", "1/20"]
            assert len(candidates) == 2 * protocol.N_CANDIDATES
            assert [int(r["j"]) for r in candidates[:protocol.N_CANDIDATES]] == list(range(1, 50))
            assert len(roc) >= 50
            taus = [float(r["tau"]) for r in roc]
            fp = [float(r["fp_val"]) for r in roc]
            fn = [float(r["fn"]) for r in roc]
            assert taus == sorted(taus)
            assert all(a >= b for a, b in zip(fp, fp[1:])) and all(a <= b for a, b in zip(fn, fn[1:]))
            assert fn[-1] == 1.0 and fp[-1] == 0.0
            # The selected threshold of each row is one of its candidates.
            for row in rows_text(directory / "rows.csv"):
                if row["precision"] == precision and row["status"] == protocol.STATUS_OK:
                    feasible = [r for r in candidates if r["target"] == row["eps_target"] and r["feasible"] == "1"]
                    best = min(int(r["total_bits"]) for r in feasible)
                    assert int(row["total_bits"]) == best
                    assert any(r["tau"] == row["tau"] and int(r["total_bits"]) == best for r in feasible)


def test_results_are_the_same_with_one_worker_or_three(one_worker_run, three_worker_run):
    assert one_worker_run.probes["train"]["env_id"] == three_worker_run.probes["train"]["env_id"]
    assert one_worker_run.probes["eval"]["env_id"] == three_worker_run.probes["eval"]["env_id"]
    assert one_worker_run.probes["eval"]["digest"] == three_worker_run.probes["eval"]["digest"]
    first, second = one_worker_run.run_dirs(), three_worker_run.run_dirs()
    assert len(first) == len(second) == 4
    for a, b in zip(first, second):
        assert a.relative_to(one_worker_run.out) == b.relative_to(three_worker_run.out)
        files_a, files_b = tree_bytes(a), tree_bytes(b)
        assert set(files_a) == set(files_b)
        for name in files_a:
            if name in ("manifest.json", "rows.csv"):
                continue
            # Model files, filter files, threshold tables, training curve.
            assert files_a[name] == files_b[name], name
        rows_a, rows_b = rows_text(a / "rows.csv"), rows_text(b / "rows.csv")
        assert len(rows_a) == len(rows_b) > 0
        for row_a, row_b in zip(rows_a, rows_b):
            for column in report.COLUMNS:
                if column not in run.TIMING_COLUMNS:
                    assert row_a[column] == row_b[column], column
        manifest_a, manifest_b = run.read_manifest(a), run.read_manifest(b)
        for key in ("config_hash", "code_hash", "filters", "checks", "dataset", "split", "model", "run"):
            assert manifest_a[key] == manifest_b[key], key
        for name in ("steps", "key_epochs", "budget_flag", "init_seed", "batch_seed"):
            assert manifest_a["training"][name] == manifest_b["training"][name]


def test_a_stage_started_by_hand_runs_its_own_probes_and_agrees(tmp_path, one_worker_run):
    """One model run repeated without the driver: each stage runs the probes
    itself and reproduces the driver's files."""
    out = tmp_path / "out"
    env = directory_environ(out, tmp_path / "data", tmp_path / "cache")
    for stage_name in ("train", "eval"):
        done = stage(stage_name, one_worker_run.config_path, env, "all", 1, "ngram_d8")
        assert done.returncode == 0, done.stderr
    mine = out / "runs" / "syn" / "600" / "1" / "ngram_d8"
    assert done.stdout.strip() == str(mine)
    theirs = one_worker_run.out / "runs" / "syn" / "600" / "1" / "ngram_d8"
    manifest = run.read_manifest(mine)
    assert manifest["train_fingerprint"]["probe_source"] == "stage process"
    assert manifest["train_fingerprint"]["env_id"] == one_worker_run.probes["train"]["env_id"]
    assert manifest["eval_fingerprint"]["digest"] == one_worker_run.probes["eval"]["digest"]
    files_mine, files_theirs = tree_bytes(mine), tree_bytes(theirs)
    for name in files_theirs:
        if name not in ("manifest.json", "rows.csv"):
            assert files_mine[name] == files_theirs[name], name
    for row_a, row_b in zip(rows_text(mine / "rows.csv"), rows_text(theirs / "rows.csv")):
        assert {k: v for k, v in row_a.items() if k not in run.TIMING_COLUMNS} == {
            k: v for k, v in row_b.items() if k not in run.TIMING_COLUMNS
        }


# ---------------------------------------------------------------------------
# Environment of the stage processes
# ---------------------------------------------------------------------------


def test_an_evaluation_process_without_the_frozen_variables_aborts(tmp_path, one_worker_run, probes_file):
    out = tmp_path / "out"
    shutil.copytree(one_worker_run.out, out)
    directory = out / "runs" / "syn" / "200" / "1" / "ngram_d8"
    before = tree_bytes(directory)
    arguments = [sys.executable, "-m", "lbf.run", "eval", "--config", str(one_worker_run.config_path),
                 "--n", "200", "--seed", "1", "--model", "ngram_d8", "--probes", str(probes_file)]
    base = one_worker_run.environ(out)
    wrong_environments = [
        envcheck.stage_environment("train", base=base),                                  # MKL_CBWR missing
        {**envcheck.stage_environment("eval", base=base), "MKL_CBWR": "AUTO"},           # another value
        {**envcheck.stage_environment("eval", base=base), "MKL_NUM_THREADS": "1"},       # an extra variable
        {**envcheck.stage_environment("eval", base=base), "OMP_NUM_THREADS": "2"},
    ]
    for env in wrong_environments:
        done = subprocess.run(arguments, env=env, cwd=REPO_ROOT, capture_output=True, text=True)
        assert done.returncode == run.EXIT_CONFIG, done.stderr
        assert "EnvironmentMismatch" in done.stderr
        assert tree_bytes(directory) == before
    # The training stage is as strict about its own variables.
    done = subprocess.run(
        [a if a != "eval" else "train" for a in arguments],
        env=envcheck.stage_environment("eval", base=base), cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert done.returncode == run.EXIT_CONFIG and "EnvironmentMismatch" in done.stderr
    assert tree_bytes(directory) == before


def test_probe_results_of_another_environment_are_not_accepted(tmp_path, one_worker_run):
    out = tmp_path / "out"
    shutil.copytree(one_worker_run.out, out)
    probes = copy.deepcopy(one_worker_run.probes)
    probes["eval"]["aten_capability"] = "another capability"
    path = tmp_path / "probes.json"
    path.write_text(json.dumps(probes))
    done = stage("eval", one_worker_run.config_path, one_worker_run.environ(out), 200, 1, "ngram_d8",
                 "--probes", str(path))
    assert done.returncode == run.EXIT_CONFIG and "aten_capability" in done.stderr


# ---------------------------------------------------------------------------
# Assertions of a stage
# ---------------------------------------------------------------------------


def stored_dataset_config(tmp_path: Path, dataset: data.Dataset, **changes) -> tuple[Path, dict]:
    data_dir = tmp_path / "data"
    data.save_dataset(dataset, data_dir / dataset.name)
    config = small_config(dataset={"kind": "stored", "name": dataset.name, "path": dataset.name}, **changes)
    return write_config(tmp_path, config), directory_environ(tmp_path / "out", data_dir, tmp_path / "cache")


def good_dataset(name: str = "planted") -> data.Dataset:
    keys, nonkeys = data.make_synthetic_hosts(3, 300, 1500)
    return data.build_dataset(name, lbf.KIND_HOST, keys, nonkeys)


def replace_lists(dataset: data.Dataset, keys=None, nonkeys=None) -> data.Dataset:
    """The dataset with a list replaced as it is given (no de-duplication,
    no overlap rule), as a faulty builder would have stored it. The groups
    are the true registrable domains of the strings, so the planted list is
    the only fault."""
    keys = dataset.keys if keys is None else data.StrTable.from_list(keys)
    nonkeys = dataset.nonkeys if nonkeys is None else data.StrTable.from_list(nonkeys)
    group_names, (key_group, nonkey_group) = data.index_groups(data.group_labels(keys), data.group_labels(nonkeys))
    return data.Dataset(
        name=dataset.name, kind=dataset.kind, keys=keys, nonkeys=nonkeys,
        key_group=key_group, nonkey_group=nonkey_group, group_names=group_names, extras={},
        meta={"grouping": dataset.meta["grouping"]},
    )


def assert_halts_on_data(done: subprocess.CompletedProcess, out: Path) -> None:
    assert done.returncode == run.EXIT_HALT, done.stdout + done.stderr
    assert "DataAssertionError" in done.stderr
    assert not list(out.rglob("rows.csv")) and not list(out.rglob("*.lbfm"))


def test_a_cell_with_a_duplicated_key_aborts(tmp_path, probes_file):
    dataset = good_dataset()
    keys = dataset.keys.to_list()
    config_path, env = stored_dataset_config(tmp_path, replace_lists(dataset, keys=keys + [keys[5]]))
    done = stage("train", config_path, env, "all", 1, "ngram_d8", "--probes", str(probes_file))
    assert_halts_on_data(done, tmp_path / "out")


def test_a_cell_with_a_key_among_the_non_keys_aborts(tmp_path, probes_file):
    dataset = good_dataset()
    nonkeys = sorted(dataset.nonkeys.to_list() + [dataset.keys[7]])
    config_path, env = stored_dataset_config(tmp_path, replace_lists(dataset, nonkeys=nonkeys))
    done = stage("train", config_path, env, "all", 1, "ngram_d8", "--probes", str(probes_file))
    assert_halts_on_data(done, tmp_path / "out")


def test_a_cell_with_more_keys_than_the_dataset_holds_aborts(tmp_path, probes_file):
    config_path, env = stored_dataset_config(tmp_path, good_dataset(), key_counts=[301])
    done = stage("train", config_path, env, 301, 1, "ngram_d8", "--probes", str(probes_file))
    assert_halts_on_data(done, tmp_path / "out")


def split_directory(cache: Path) -> Path:
    (directory,) = cache.glob("planted-*/seed1/split-grouped")
    return directory


def test_cells_with_overlapping_pools_or_a_group_in_two_pools_abort(tmp_path, probes_file):
    config_path, env = stored_dataset_config(tmp_path, good_dataset())
    out, cache = tmp_path / "out", tmp_path / "cache"
    done = stage("train", config_path, env, "all", 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    shutil.rmtree(out)
    directory = split_directory(cache)
    original = {name: np.load(directory / f"{name}.npy") for name in ("train_idx", "val_idx", "test_idx")}

    # Overlapping non-key pools: one test item is also a validation item.
    planted = original["val_idx"].copy()
    planted[0] = original["test_idx"][0]
    np.save(directory / "val_idx.npy", np.sort(planted))
    for stage_name in ("train", "eval"):
        done = stage(stage_name, config_path, env, "all", 1, "ngram_d8", "--probes", str(probes_file))
        assert_halts_on_data(done, out)
        assert "disjoint by index" in done.stderr

    # A group id in two pools of a grouped split: an item of a training
    # group with several members changes places with a test item. The pools
    # keep their sizes and stay disjoint by item.
    np.save(directory / "val_idx.npy", original["val_idx"])
    dataset = data.load_dataset(tmp_path / "data" / "planted")
    groups = np.asarray(dataset.nonkey_group)
    sizes = np.bincount(groups)
    train, test = original["train_idx"].copy(), original["test_idx"].copy()
    position = int(np.flatnonzero(sizes[groups[train]] > 1)[0])
    train[position], test[0] = test[0], train[position]
    assert set(groups[train]) & set(groups[test])
    np.save(directory / "train_idx.npy", np.sort(train))
    np.save(directory / "test_idx.npy", np.sort(test))
    done = stage("train", config_path, env, "all", 1, "ngram_d8", "--probes", str(probes_file))
    assert_halts_on_data(done, out)
    assert "group id" in done.stderr


def test_a_cell_whose_charged_size_differs_from_the_files_aborts(tmp_path, one_worker_run, probes_file):
    assert run.assert_charged_bits  # the assertion the stage applies to every built cell
    model_path, filter_path = tmp_path / "m.lbfm", tmp_path / "f.lbff"
    model_path.write_bytes(b"\0" * 10)
    filter_path.write_bytes(b"\0" * 6)
    run.assert_charged_bits(128, model_path, filter_path)
    for wrong in (127, 129, 120, 136):
        with pytest.raises(lbf.SizeAssertionError):
            run.assert_charged_bits(wrong, model_path, filter_path)

    # In a stage process: every filter file is written one byte longer than
    # the filter that was charged.
    out = tmp_path / "out"
    env = one_worker_run.environ(out)
    done = stage("train", one_worker_run.config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    program = (
        "import sys\n"
        "from lbf import bloom, run\n"
        "def padded(flt, path):\n"
        "    bloom.write_filter(flt, path)\n"
        "    with open(path, 'ab') as handle:\n"
        "        handle.write(b'\\0')\n"
        "run._check_filter_file = padded\n"
        "raise SystemExit(run.main(sys.argv[1:]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program, "eval", "--config", str(one_worker_run.config_path),
         "--n", "200", "--seed", "1", "--model", "ngram_d8", "--probes", str(probes_file)],
        env=envcheck.stage_environment("eval", base=env), cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert done.returncode == run.EXIT_HALT, done.stdout + done.stderr
    assert "SizeAssertionError" in done.stderr
    directory = out / "runs" / "syn" / "200" / "1" / "ngram_d8"
    assert not (directory / "rows.csv").exists()
    assert run.read_manifest(directory)["status"] == run.STATUS_TRAINED


def test_an_evaluation_needs_the_trained_model_of_the_same_config(tmp_path, one_worker_run, probes_file):
    out = tmp_path / "out"
    shutil.copytree(one_worker_run.out, out)
    env = one_worker_run.environ(out)
    directory = out / "runs" / "syn" / "200" / "1" / "ngram_d8"
    before = tree_bytes(directory)
    changed = copy.deepcopy(one_worker_run.config)
    changed["label"] = "another label"
    changed_path = write_config(tmp_path, changed, "changed.json")
    done = stage("eval", changed_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == run.EXIT_CONFIG and "FormatError" in done.stderr
    assert tree_bytes(directory) == before
    # A model file that is not the one the manifest records is not scored.
    model = directory / "model.i8.lbfm"
    content = bytearray(model.read_bytes())
    content[-1] ^= 1
    model.write_bytes(bytes(content))
    done = stage("eval", one_worker_run.config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == run.EXIT_CONFIG and "differs from the one the manifest records" in done.stderr


# ---------------------------------------------------------------------------
# Rescore
# ---------------------------------------------------------------------------


def test_rescore_in_the_same_environment_reproduces_every_row_and_filter(tmp_path, one_worker_run, in_process_driver):
    out = tmp_path / "out"
    shutil.copytree(one_worker_run.out, out)
    before = tree_bytes(out / "runs")
    driver = in_process_driver(out)
    assert driver.drive(one_worker_run.config_path, workers=3, rescore=True) == 0
    after = tree_bytes(out / "runs")
    records = {name: json.loads(content) for name, content in after.items() if name.endswith("rescore.json")}
    assert len(records) == 4
    for record in records.values():
        assert record["mode"] == run.RESCORE_SAME
        assert record["eval_env"] == one_worker_run.probes["eval"]["env_id"] and record["rows"] > 0
    # Nothing that was recorded changed.
    unchanged = {n: c for n, c in after.items() if not n.endswith("rescore.json") and "experiment." not in n}
    assert unchanged == {n: c for n, c in before.items() if "experiment." not in n}
    # A second invocation finds every run already rescored in this environment.
    stamps = {path: path.stat().st_mtime_ns for path in (out / "runs").rglob("rescore.json")}
    assert driver.drive(one_worker_run.config_path, workers=1, rescore=True) == 0
    assert stamps == {path: path.stat().st_mtime_ns for path in (out / "runs").rglob("rescore.json")}


def test_rescore_with_a_planted_canary_digest_takes_the_fallback_and_overwrites_nothing(
    tmp_path, one_worker_run, in_process_driver
):
    out = tmp_path / "out"
    shutil.copytree(one_worker_run.out, out)
    before = tree_bytes(out / "runs")
    canary = tmp_path / "canary.json"
    canary.write_text(json.dumps({
        "schema": 1, "train_env": one_worker_run.probes["train"]["env_id"], "eval_env": "0123456789ab",
    }))
    driver = in_process_driver(out)
    assert driver.drive(one_worker_run.config_path, workers=3, rescore=True, canary_path=canary) == 0
    after = tree_bytes(out / "runs")
    records = {name: json.loads(content) for name, content in after.items() if name.endswith("rescore.json")}
    assert len(records) == 4
    for name, record in records.items():
        assert record["mode"] == run.RESCORE_OTHER and record["canary"] == envcheck.CANARY_DIFFERS
        rows = [r for r in rows_text(out / "runs" / Path(name).parent / "rows.csv") if r["status"] == "ok"]
        assert len(record["cells"]) == len(rows) > 0
        for cell in record["cells"]:
            # Rebuilt from the recorded header fields: on this host the
            # counts come out equal, and every key is answered "present".
            assert all(cell[key] == cell["recorded"][key] for key in cell["recorded"])
            assert cell["zero_fn"]["n_keys"] > 0
    unchanged = {n: c for n, c in after.items() if not n.endswith("rescore.json") and "experiment." not in n}
    assert unchanged == {n: c for n, c in before.items() if "experiment." not in n}


def tamper_rows(path: Path, column: str, change) -> None:
    with open(path, newline="") as handle:
        table = list(csv.reader(handle))
    index = table[0].index(column)
    for fields in table[1:]:
        if fields[index] != "":
            fields[index] = change(fields[index])
    with open(path, "w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(table)


def test_a_row_or_filter_that_differs_on_rescore_is_a_halt_condition(tmp_path, one_worker_run, probes_file):
    arguments = (200, 1, "ngram_d8", "--rescore", "--probes", str(probes_file))
    relative = Path("runs") / "syn" / "200" / "1" / "ngram_d8"

    # A recorded row differs from the regenerated one.
    out = tmp_path / "row"
    shutil.copytree(one_worker_run.out, out)
    tamper_rows(out / relative / "rows.csv", "test_fp_model", lambda v: str(int(v) + 1))
    done = stage("eval", one_worker_run.config_path, one_worker_run.environ(out), *arguments)
    assert done.returncode == run.EXIT_HALT and "test_fp_model" in done.stderr
    assert not (out / relative / "rescore.json").exists()

    # A recorded filter digest differs from the regenerated one.
    out = tmp_path / "filter"
    shutil.copytree(one_worker_run.out, out)
    manifest = run.read_manifest(out / relative)
    manifest["filters"][0]["sha256"] = "0" * 64
    run.write_manifest(out / relative, manifest)
    done = stage("eval", one_worker_run.config_path, one_worker_run.environ(out), *arguments)
    assert done.returncode == run.EXIT_HALT and "HaltCondition" in done.stderr

    # Another evaluation environment: counts are compared with a tolerance
    # of max(3, 0.1%), so 3 passes and 4 halts.
    canary = tmp_path / "canary.json"
    canary.write_text(json.dumps({"schema": 1, "train_env": None, "eval_env": "0123456789ab"}))
    for shift, expected in ((3, run.EXIT_OK), (4, run.EXIT_HALT)):
        out = tmp_path / f"shift{shift}"
        shutil.copytree(one_worker_run.out, out)
        tamper_rows(out / relative / "rows.csv", "n_b", lambda v: str(int(v) + shift))
        done = stage("eval", one_worker_run.config_path, one_worker_run.environ(out), *arguments,
                     "--canary", str(canary))
        assert done.returncode == expected, done.stderr
        assert (out / relative / "rescore.json").exists() == (expected == run.EXIT_OK)
    assert run.RESCORE_ABS == 3 and run.RESCORE_REL == 0.001


# ---------------------------------------------------------------------------
# Driver: resume, pause, commit id, halt, interruption
# ---------------------------------------------------------------------------


def test_a_reporting_config_needs_the_commit_id_and_writes_it_to_every_row(
    tmp_path, one_worker_run, probes_file, in_process_driver
):
    config = small_config(reporting=True, keep_filters="none", name="reporting")
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    driver = in_process_driver(out)
    env = one_worker_run.environ(out)

    # Without the commit id nothing starts: not the driver, not a stage.
    assert driver.drive(config_path, workers=1) == driver.EXIT_CONFIG
    done = stage("train", config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == run.EXIT_CONFIG and "commit" in done.stderr
    assert not (out / "runs").exists()

    # An interrupted experiment: one model run is trained but not evaluated.
    commit = "0123abcd" * 5
    done = stage("train", config_path, env, 200, 1, "ngram_d8", "--commit", commit, "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    first = out / "runs" / "syn" / "200" / "1" / "ngram_d8"
    assert run.read_manifest(first)["status"] == run.STATUS_TRAINED
    model_stamp = (first / "model.i8.lbfm").stat().st_mtime_ns

    # The evaluation of a model trained at another commit is refused.
    done = stage("eval", config_path, env, 200, 1, "ngram_d8", "--commit", "f" * 40, "--probes", str(probes_file))
    assert done.returncode == run.EXIT_CONFIG and "another code commit" in done.stderr

    # A paused driver claims nothing.
    (out / "PAUSE").write_text("")
    assert driver.drive(config_path, workers=2, commit=commit) == 0
    assert run.read_manifest(first)["status"] == run.STATUS_TRAINED and not list(out.rglob("rows.csv"))
    (out / "PAUSE").unlink()
    # So does a driver past its time limit.
    assert driver.drive(config_path, workers=2, commit=commit, max_minutes=0) == 0
    assert not list(out.rglob("rows.csv"))

    # The driver resumes: the trained run goes straight to evaluation.
    assert driver.drive(config_path, workers=1, commit=commit) == 0
    assert (first / "model.i8.lbfm").stat().st_mtime_ns == model_stamp
    logs = sorted(path.name for path in (out / "logs").glob("*.log"))
    assert logs == ["syn__200__1__ngram_d8.eval.log", "syn__600__1__ngram_d8.eval.log", "syn__600__1__ngram_d8.train.log"]
    rows = [row for path in sorted(out.rglob("rows.csv")) for row in rows_text(path)]
    assert len(rows) == report.expected_cells(config) == 2
    assert all(row["code_commit"] == commit for row in rows)
    for directory in (first, first.parent.parent.parent / "600" / "1" / "ngram_d8"):
        manifest = run.read_manifest(directory)
        assert manifest["code_commit"] == commit and manifest["reporting"] is True
        # keep_filters "none": no filter file stays, the header fields and digests do.
        assert not (directory / "filters").exists()
        assert manifest["filters"] and all(not record["kept"] for record in manifest["filters"])
        assert all(len(record["sha256"]) == 64 and record["m"] >= 0 for record in manifest["filters"])
        backup = next(record for record in manifest["filters"] if record["role"] == "backup")
        row = next(r for r in rows_text(directory / "rows.csv"))
        assert backup["sha256"] == row["filter_sha256"] and str(backup["m"]) == row["backup_m"]

    # A further invocation recomputes nothing.
    def result_stamps() -> dict[Path, int]:
        # Every result file; the experiment manifest is rewritten by each invocation.
        return {
            path: path.stat().st_mtime_ns for path in (out / "runs").rglob("*")
            if path.is_file() and path.name != "experiment.reporting.json"
        }

    stamps = result_stamps()
    log_sizes = {path: path.stat().st_size for path in (out / "logs").glob("*.log")}
    assert driver.drive(config_path, workers=3, commit=commit) == 0
    assert stamps == result_stamps() and len(stamps) >= 8
    assert log_sizes == {path: path.stat().st_size for path in (out / "logs").glob("*.log")}
    manifest = json.loads((out / "runs" / "syn" / "experiment.reporting.json").read_text())
    assert manifest["complete"] is True and manifest["code_commit"] == commit
    assert len(manifest["invocations"]) == 4


def test_rows_of_a_changed_config_are_kept_as_superseded(tmp_path, one_worker_run, in_process_driver):
    config = small_config(key_counts=[200])
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    driver = in_process_driver(out)
    assert driver.drive(config_path, workers=1) == 0
    directory = out / "runs" / "syn" / "200" / "1" / "ngram_d8"
    old_rows = (directory / "rows.csv").read_bytes()
    old_hash = run.config_hash(config)

    config["label"] = "second version"
    write_config(tmp_path, config)
    assert driver.drive(config_path, workers=1) == 0
    new_rows = rows_text(directory / "rows.csv")
    assert [row["label"] for row in new_rows] == ["second version"]
    kept = list((out / "runs" / "superseded").rglob("rows.csv"))
    assert len(kept) == 1 and kept[0].read_bytes() == old_rows
    assert kept[0].parent.relative_to(out / "runs" / "superseded").as_posix() == (
        f"{run.result_code_hash()[:12]}-{old_hash[:12]}/syn/200/1/ngram_d8"
    )
    # Aggregation reads the current rows only.
    frame = report.collect(out / "runs")
    assert list(frame["label"]) == ["second version"]

    # Another experiment on the same (dataset, n, seed, model) is refused: it
    # would replace these rows each time it ran.
    config["name"] = "another"
    other_path = write_config(tmp_path, config, "another.json")
    current = tree_bytes(directory)
    assert driver.drive(other_path, workers=1) == driver.EXIT_CONFIG
    assert "holds the rows of experiment 'synth'" in (out / "logs" / "syn__200__1__ngram_d8.train.log").read_text()
    assert tree_bytes(directory) == current and len(list((out / "runs" / "superseded").rglob("rows.csv"))) == 1


def test_the_unseen_variant_trains_on_the_keys_outside_the_filter(tmp_path, one_worker_run, in_process_driver):
    config = small_config(key_counts=[200])
    config["name"], config["variant"] = "synth_unseen", "unseen"
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    driver = in_process_driver(out)
    assert driver.drive(config_path, workers=1) == 0

    # Its runs live in a tree of their own; nothing is written to the tree of
    # the standard variant.
    directory = out / "runs" / "syn.unseen" / "200" / "1" / "ngram_d8"
    assert not (out / "runs" / "syn").exists()
    assert json.loads((out / "runs" / "syn.unseen" / "experiment.synth_unseen.json").read_text())["complete"] is True
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = rows_text(directory / "rows.csv")
    total = int(rows[0]["n_keys_total"])
    assert manifest["run"]["variant"] == "unseen"
    assert manifest["training"]["n_keys_trained"] == total - 200
    training = train.train_config_from(config["training"])
    assert manifest["training"]["steps"] == train.steps_for(total - 200, training)
    assert {row["variant"] for row in rows} == {"unseen"} and {row["n"] for row in rows} == {"200"}
    # The filter still holds every one of its 200 keys.
    checked = manifest["checks"]["zero_fn"]["int8"]
    assert checked and all(record["n_keys"] == 200 for record in checked.values())

    # The model differs from the one trained on the filter's own keys.
    standard = one_worker_run.out / "runs" / "syn" / "200" / "1" / "ngram_d8" / "model.i8.lbfm"
    assert (directory / "model.i8.lbfm").read_bytes() != standard.read_bytes()

    # The two key sets partition the key list.
    dirs = run.Dirs(out=out, data=one_worker_run.data, cache=one_worker_run.cache)
    dataset, _, root = run.load_run_dataset(config, 1, dirs, run.result_code_hash())
    split = run._load_split(config, dataset, 1, root)
    filter_idx, train_idx = run.key_sets(config, dataset, split, 200)
    assert filter_idx.tolist() == split.key_perm[:200].tolist()
    assert sorted(filter_idx.tolist() + train_idx.tolist()) == list(range(total))
    same, also = run.key_sets(small_config(), dataset, split, 200)
    assert same.tolist() == also.tolist() == filter_idx.tolist()
    with pytest.raises(lbf.DataAssertionError):
        run.key_sets(config, dataset, split, total)

    # The report takes the experiment as it does any other.
    report.check_against_config(report.collect(out / "runs"), config)


def test_the_unseen_variant_has_no_top_key_count_and_its_own_paths(tmp_path):
    config = small_config()
    config["variant"] = "unseen"
    with pytest.raises(lbf.FormatError, match="key_counts"):
        run.validate_config(config)
    config["key_counts"] = [200]
    run.validate_config(config)
    (model_run,) = [r for r in run.enumerate_model_runs(config) if r.model.name == "ngram_d8"]
    (standard,) = [r for r in run.enumerate_model_runs(small_config(key_counts=[200])) if r.model.name == "ngram_d8"]
    dirs = run.Dirs(out=tmp_path / "o", data=tmp_path / "d", cache=tmp_path / "c")
    assert model_run.variant == "unseen" and standard.variant == "standard"
    assert run.run_dir(dirs, model_run, 200) == tmp_path / "o" / "runs" / "syn.unseen" / "200" / "1" / "ngram_d8"
    assert run.run_dir(dirs, standard, 200) == tmp_path / "o" / "runs" / "syn" / "200" / "1" / "ngram_d8"
    assert run.lock_path(dirs, model_run, 200) != run.lock_path(dirs, standard, 200)
    assert run.experiment_manifest_path(dirs, config).parent.name == "syn.unseen"


def test_runs_on_a_replaced_stored_dataset_are_not_resumed(tmp_path, one_worker_run, in_process_driver, probes_file):
    first = good_dataset()
    config_path, env = stored_dataset_config(tmp_path, first, key_counts=[200, 300])
    config = json.loads(config_path.read_text())
    out, data_dir, cache = tmp_path / "out", tmp_path / "data", tmp_path / "cache"
    dirs = run.Dirs(out=out, data=data_dir, cache=cache)
    driver = in_process_driver(out, data_dir, cache)
    cfg_hash, code_hash = run.config_hash(config), run.result_code_hash()
    old_digest = run.data_sha256(first.meta)
    assert run.current_data_digest(config, 1, dirs) == old_digest

    # Half of the experiment on the first version of the dataset.
    done = stage("train", config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    done = stage("eval", config_path, env, 200, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    done = stage("train", config_path, env, 300, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == 0, done.stderr
    finished, trained = (out / "runs" / "planted" / n / "1" / "ngram_d8" for n in ("200", "300"))
    assert run.run_status(finished, cfg_hash, code_hash, old_digest) == run.STATUS_COMPLETE
    assert run.run_status(trained, cfg_hash, code_hash, old_digest) == run.STATUS_TRAINED
    old_rows = (finished / "rows.csv").read_bytes()
    assert {row["data_sha256"] for row in rows_text(finished / "rows.csv")} == {old_digest}

    # The stored dataset is replaced under the same name.
    keys, nonkeys = data.make_synthetic_hosts(4, 300, 1500)
    second = data.build_dataset("planted", lbf.KIND_HOST, keys, nonkeys)
    new_digest = run.data_sha256(second.meta)
    assert new_digest != old_digest
    shutil.rmtree(data_dir / "planted")
    data.save_dataset(second, data_dir / "planted")
    assert run.current_data_digest(config, 1, dirs) == new_digest
    assert run.run_status(finished, cfg_hash, code_hash, new_digest) is None
    assert run.run_status(trained, cfg_hash, code_hash, new_digest) is None

    # The evaluation stage does not score the old model on the new data.
    before = tree_bytes(trained)
    done = stage("eval", config_path, env, 300, 1, "ngram_d8", "--probes", str(probes_file))
    assert done.returncode == run.EXIT_CONFIG and "trained on other data" in done.stderr
    assert tree_bytes(trained) == before

    # A driver stopped at once by its time limit already counts no run as done.
    assert driver.drive(config_path, workers=1, max_minutes=0) == 0
    manifest = json.loads((out / "runs" / "planted" / "experiment.synth.json").read_text())
    assert manifest["complete"] is False and manifest["model_runs_complete"] == 0
    assert [entry["status"] for entry in manifest["runs"]] == [None, None]
    assert (finished / "rows.csv").read_bytes() == old_rows

    # The next one does both runs again, from the training stage, on the new
    # data; the rows made on the old data are kept as superseded.
    assert driver.drive(config_path, workers=2) == 0
    manifest = json.loads((out / "runs" / "planted" / "experiment.synth.json").read_text())
    assert manifest["complete"] is True
    for directory in (finished, trained):
        assert run.run_status(directory, cfg_hash, code_hash, new_digest) == run.STATUS_COMPLETE
        assert run.read_manifest(directory)["dataset"]["data_sha256"] == new_digest
        assert {row["data_sha256"] for row in rows_text(directory / "rows.csv")} == {new_digest}
    logs = (out / "logs" / "planted__300__1__ngram_d8.train.log").read_text()
    assert logs.count("=== ") == 1                      # the stage run by hand wrote no driver log
    kept = list((out / "runs" / "superseded").rglob("rows.csv"))
    assert len(kept) == 1 and kept[0].read_bytes() == old_rows
    frame = report.collect(out / "runs")
    assert set(frame["data_sha256"]) == {new_digest} and len(frame) == 2
    report.check_combinable(frame)

    # Had the old rows stayed in place, aggregation would refuse the mixture.
    mixed = tmp_path / "mixed" / "runs"
    shutil.copytree(out / "runs", mixed, ignore=shutil.ignore_patterns("superseded"))
    (mixed / "planted" / "200" / "1" / "ngram_d8" / "rows.csv").write_bytes(old_rows)
    with pytest.raises(report.AggregationError, match="different data digests"):
        report.build(mixed, tmp_path / "mixed" / "r", tmp_path / "mixed" / "f")

    # A stored dataset of another schema has no digest to resume against.
    meta_path = data_dir / "planted" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "schema": 1}))
    with pytest.raises(lbf.FormatError, match="no data digest"):
        run.current_data_digest(config, 1, dirs)
    assert driver.drive(config_path, workers=1) == driver.EXIT_CONFIG


def test_the_report_of_a_dataset_generated_from_the_run_seed(tmp_path, one_worker_run, in_process_driver):
    # A dataset drawn anew for every seed: the seeds of one cell carry
    # different data digests, and the report still forms the cell.
    config = small_config(name="perseed", seeds=[1, 2], key_counts=[200])
    config["dataset"] = dict(config["dataset"], data_seed="run")
    config_path = write_config(tmp_path, config, "perseed.json")
    out = tmp_path / "out"
    driver = in_process_driver(out)
    assert driver.main(["--config", str(config_path), "--workers", "2", "--report"]) == 0
    results = out / "results" / "perseed"
    frame = report.read_rows(results / "metrics.csv")
    assert sorted(frame["seed"]) == [1, 2] and len(set(frame["data_sha256"])) == 2
    with open(results / "config_table.bloom.csv", newline="") as handle:
        (cell,) = list(csv.DictReader(handle))
    assert cell["seeds"] == "1 2" and cell["n_seeds"] == "2"
    assert (out / "figures" / "perseed" / "pareto.syn.n200.png").exists()

    # Without the config the dataset has to be named; unnamed, the strict rule holds.
    runs = out / "runs"
    with pytest.raises(report.AggregationError, match="different data digests"):
        report.build(runs, tmp_path / "r1", tmp_path / "f1", experiment="perseed")
    assert not (tmp_path / "r1" / "metrics.csv").exists()
    named = report.build(runs, tmp_path / "r2", tmp_path / "f2", experiment="perseed", per_seed_data=["syn"])
    assert (tmp_path / "r2" / "config_table.bloom.csv").read_bytes() == (results / "config_table.bloom.csv").read_bytes()
    assert sorted(named) == sorted(path.name for path in [*results.iterdir(), *(out / "figures" / "perseed").iterdir()])
    arguments = ["--runs", str(runs), "--results", str(tmp_path / "r3"), "--figures", str(tmp_path / "f3"),
                 "--experiment", "perseed"]
    assert report.main(arguments) == 2
    assert report.main([*arguments, "--per-seed-data", "syn"]) == 0


def test_the_driver_builds_the_report_only_for_a_complete_experiment(tmp_path, one_worker_run, in_process_driver):
    config_path = write_config(tmp_path, small_config())
    out = tmp_path / "out"
    driver = in_process_driver(out)
    arguments = ["--config", str(config_path), "--workers", "2", "--report"]
    # Stopped at once by the time limit: model runs are left, nothing is built.
    assert driver.main([*arguments, "--max-minutes", "0"]) == 0
    assert not (out / "results").exists() and not (out / "figures").exists()
    assert driver.main(arguments) == 0
    # The report of an experiment goes to its own directories.
    results, figures = out / "results" / "synth", out / "figures" / "synth"
    assert driver.report_dirs(run.resolve_dirs(), small_config()) == (results, figures)
    assert sorted(path.name for path in (out / "results").iterdir()) == ["synth"]
    frame = report.read_rows(results / "metrics.csv")
    assert len(frame) == report.expected_cells(small_config()) == 2
    assert sorted(path.name for path in figures.glob("pareto.*.png")) == [
        "pareto.syn.n200.png", "pareto.syn.n600.png",
    ]

    # A second experiment on the same dataset name (another key count, so
    # another run directory) has its own report; neither holds the other's rows.
    second = small_config(name="second", key_counts=[300])
    second_path = write_config(tmp_path, second, "second.json")
    assert driver.main(["--config", str(second_path), "--workers", "1", "--report"]) == 0
    assert list(report.read_rows(out / "results" / "second" / "metrics.csv")["n"]) == [300]
    stamp = (results / "metrics.csv").stat().st_mtime_ns
    assert driver.main(arguments) == 0                   # rebuilt from the two rows of "synth"
    assert sorted(report.read_rows(results / "metrics.csv")["n"]) == [200, 600]
    assert (results / "metrics.csv").stat().st_mtime_ns != stamp
    # All rows under runs/ at once: two configs under one dataset name.
    with pytest.raises(report.AggregationError, match="different configs"):
        report.build(out / "runs", tmp_path / "all-r", tmp_path / "all-f")
    assert len(report.build(out / "runs", tmp_path / "one-r", tmp_path / "one-f", experiment="second")) > 0

    # Rows that may not be combined make the command fail with the report's status.
    rows = out / "runs" / "syn" / "200" / "1" / "ngram_d8" / "rows.csv"
    original = rows.read_text()
    rows.write_text(original.replace(run.result_code_hash(), "f" * 64))
    assert driver.main(arguments) == driver.EXIT_CONFIG
    # So does a row set that is not the grid of the config: a row of another
    # config hash, or a missing row.
    rows.write_text(original.replace(run.config_hash(small_config()), "e" * 64))
    assert driver.build_report(config_path) == driver.EXIT_CONFIG
    rows.write_text(original.splitlines(keepends=True)[0])
    assert driver.build_report(config_path) == driver.EXIT_CONFIG
    rows.write_text(original)
    assert driver.build_report(config_path) == driver.EXIT_OK
    # A manifest that expects another number of rows than the report wrote.
    manifest_path = out / "runs" / "syn" / "experiment.synth.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "expected_rows": 3}))
    assert driver.build_report(config_path) == driver.EXIT_CONFIG
    # Result code other than the one the experiment was completed under: not built.
    manifest_path.write_text(json.dumps({**manifest, "code_hash": "0" * 64}))
    shutil.rmtree(results)
    assert driver.build_report(config_path) == driver.EXIT_OK and not results.exists()


def test_a_throughput_guard_stop_halts_the_driver(tmp_path, one_worker_run, in_process_driver):
    config = small_config()
    config["runtime"]["throughput_reference"] = {"ngram_d8": 1e12}
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    driver = in_process_driver(out)
    assert driver.drive(config_path, workers=1) == driver.EXIT_HALT
    # The first model run stopped; the second was not started.
    logs = sorted(path.name for path in (out / "logs").glob("*.log"))
    assert logs == ["syn__200__1__ngram_d8.train.log"]
    assert "ThroughputError" in (out / "logs" / logs[0]).read_text()
    assert not list(out.rglob("rows.csv")) and not list((out / "locks").glob("*.lock"))
    manifest = json.loads((out / "runs" / "syn" / "experiment.synth.json").read_text())
    assert manifest["complete"] is False and manifest["invocations"][-1]["exit_status"] == driver.EXIT_HALT

    # With a reference the model does reach, the same config runs.
    config["runtime"]["throughput_reference"] = {"ngram_d8": 1.0}
    write_config(tmp_path, config)
    assert driver.drive(config_path, workers=2) == 0
    assert len(list(out.rglob("rows.csv"))) == 2


def test_a_run_locked_by_another_live_driver_is_left_alone(tmp_path, one_worker_run, in_process_driver):
    config = small_config(key_counts=[200])
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    driver = in_process_driver(out)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        lock = out / "locks" / "syn__200__1__ngram_d8.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text(json.dumps({"pid": other.pid, "start_time": time.time()}))
        assert driver.drive(config_path, workers=2) == 0
        assert not list(out.rglob("rows.csv")) and lock.exists()
    finally:
        other.kill()
        other.wait()
    # The owner is gone: the lock is reclaimed and the run is done.
    assert driver.drive(config_path, workers=2) == 0
    assert len(list(out.rglob("rows.csv"))) == 1 and not lock.exists()


def test_an_interrupted_driver_releases_its_locks_and_the_next_one_finishes(tmp_path, one_worker_run):
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config["training"].update(min_steps=3000, max_steps=3000)   # long enough to be interrupted
    config["models"] = [config["models"][0]]
    config["key_counts"] = [200]
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    env = one_worker_run.environ(out)
    process = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "scripts" / "drive.py"), "--config", str(config_path), "--workers", "1"],
        env=env, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        lock = out / "locks" / "syn__200__1__gru_e4_h4.lock"
        deadline = time.time() + 120
        while not lock.exists() and time.time() < deadline and process.poll() is None:
            time.sleep(0.1)
        assert lock.exists(), "the driver did not claim the model run"
        assert json.loads(lock.read_text())["pid"] == process.pid
        time.sleep(1.0)
        process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == 128 + signal.SIGTERM, output
    assert not lock.exists()
    assert not list(out.rglob("rows.csv"))

    config["training"].update(min_steps=30, max_steps=60)
    # The interrupted run left no manifest of this config, so it is done again.
    write_config(tmp_path, config)
    done = drive_subprocess(config_path, env, "--workers", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(list(out.rglob("rows.csv"))) == 1


def _process_state(pid: int) -> str | None:
    """State letter of a process from ``/proc`` (``Z`` for one that has
    ended and waits to be reaped), or ``None`` if there is no such process."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat[stat.rindex(")") + 2:].split()[0]


def _stage_children(pid: int) -> list[int]:
    """Pids of the live stage processes whose parent is ``pid``."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            command = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if fields[0] != "Z" and int(fields[1]) == pid and b"lbf.run" in command:
            found.append(int(entry.name))
    return found


def test_a_stage_process_ends_when_its_driver_is_killed(tmp_path, one_worker_run):
    if run._process_start_ticks(os.getpid()) is None:
        pytest.skip("this system does not report process start times")
    config = copy.deepcopy(SYNTHETIC_CONFIG)
    config["training"].update(min_steps=20000, max_steps=20000)   # far longer than the test waits
    config["models"] = [config["models"][0]]
    config["key_counts"] = [200]
    config_path = write_config(tmp_path, config)
    out = tmp_path / "out"
    env = one_worker_run.environ(out)
    process = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "scripts" / "drive.py"), "--config", str(config_path), "--workers", "1"],
        env=env, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    stages: list[int] = []
    try:
        lock = out / "locks" / "syn__200__1__gru_e4_h4.lock"
        deadline = time.time() + 120
        while time.time() < deadline and process.poll() is None:
            stages = _stage_children(process.pid) if lock.exists() else []
            if stages:
                break
            time.sleep(0.1)
        assert len(stages) == 1, "the driver did not start a stage process"
        (stage_pid,) = stages
        assert f"--driver-pid\0{process.pid}\0".encode() in Path(f"/proc/{stage_pid}/cmdline").read_bytes()
        time.sleep(2.0)                                  # the stage is past its start-up
        assert _process_state(stage_pid) not in (None, "Z"), "the stage ended before the driver was killed"

        # Killed outright: the driver cannot stop its stage or release its lock.
        process.send_signal(signal.SIGKILL)
        process.wait(timeout=30)
        deadline = time.time() + 30
        while time.time() < deadline and _process_state(stage_pid) not in (None, "Z"):
            time.sleep(0.1)
        assert _process_state(stage_pid) in (None, "Z"), "the stage process outlived its driver"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for pid in stages:
            if _process_state(pid) not in (None, "Z"):
                os.kill(pid, signal.SIGKILL)
    # The lock is left behind and names a process that is gone; nothing is
    # writing the run directory any more.
    assert json.loads(lock.read_text())["pid"] == process.pid
    assert not list(out.rglob("rows.csv")) and not list(out.rglob("manifest.json"))
    snapshot = tree_bytes(out / "runs")
    time.sleep(1.0)
    assert tree_bytes(out / "runs") == snapshot

    # The next driver reclaims the lock and does the run.
    config["training"].update(min_steps=30, max_steps=60)
    write_config(tmp_path, config)
    done = drive_subprocess(config_path, env, "--workers", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert len(list(out.rglob("rows.csv"))) == 1 and not lock.exists()


def test_a_stage_started_for_a_driver_that_is_gone_does_nothing(tmp_path, one_worker_run, probes_file):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    out = tmp_path / "out"
    env = one_worker_run.environ(out)
    for stage_name in ("train", "eval"):
        done = stage(stage_name, one_worker_run.config_path, env, 200, 1, "ngram_d8",
                     "--probes", str(probes_file), "--driver-pid", str(gone.pid))
        assert done.returncode == run.EXIT_CONFIG, done.stderr
        assert "EnvironmentMismatch" in done.stderr and "the driver has ended" in done.stderr
    assert not (out / "runs").exists()
    # Started by a live parent that names itself, it runs.
    done = stage("train", one_worker_run.config_path, env, 200, 1, "ngram_d8",
                 "--probes", str(probes_file), "--driver-pid", str(os.getpid()))
    assert done.returncode == 0, done.stderr
    # The mechanism, asked in a process of its own (the request would
    # otherwise bind this test process to whatever started it).
    program = "import os; from lbf import run; print(run.tie_to_parent(os.getppid()))"
    done = subprocess.run([sys.executable, "-c", program], cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() in ("pdeathsig", "poll"), done.stderr
