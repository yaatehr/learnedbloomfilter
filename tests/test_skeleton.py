"""The package imports and its interface constants are self-consistent.

These tests check only declared constants and the one helper every test run
depends on (the thread settings). They use no data.
"""

import importlib
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

MODULES = (
    "lbf",
    "lbf.data",
    "lbf.synth_timestamps",
    "lbf.bloom",
    "lbf.serialize",
    "lbf.encode",
    "lbf.models",
    "lbf.models.char_rnn",
    "lbf.models.ngram_lr",
    "lbf.train",
    "lbf.protocol",
    "lbf.stats",
    "lbf.report",
    "lbf.run",
    "lbf.envcheck",
    "lbf.interfaces",
)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_and_has_a_docstring(name):
    module = importlib.import_module(name)
    assert module.__doc__ and module.__doc__.strip()


def test_thread_settings_are_applied_and_the_helper_is_idempotent():
    import torch

    from lbf.envcheck import set_single_thread

    # conftest.py has already called it; a second and a third call must not raise.
    set_single_thread()
    set_single_thread()
    assert torch.get_num_threads() == 1
    assert torch.get_num_interop_threads() == 1
    assert os.environ["OMP_NUM_THREADS"] == "1"


def test_thread_helper_strict_mode_rejects_another_value(monkeypatch):
    import lbf
    from lbf.envcheck import set_single_thread

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(lbf.EnvironmentMismatch):
        set_single_thread(strict_env=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    set_single_thread(strict_env=True)


def test_alphabets_have_the_specified_sizes_and_no_repeats():
    from lbf import encode

    assert encode.HOST.n_symbols == 41
    assert encode.URL.n_symbols == 61
    assert encode.TIMESTAMP.n_symbols == 15
    assert (encode.HOST.window, encode.URL.window, encode.TIMESTAMP.window) == (64, 128, 19)
    assert (encode.HOST.keep, encode.URL.keep) == (encode.KEEP_LAST, encode.KEEP_FIRST)
    for kind in encode.STRING_KINDS.values():
        assert len(set(kind.alphabet)) == len(kind.alphabet)
        assert all(byte < 0x80 for byte in kind.alphabet)
        assert not any(65 <= byte <= 90 for byte in kind.alphabet), "upper case in an alphabet"
        assert encode.BY_ALPHABET_ID[kind.alphabet_id] is kind
        assert 1 <= kind.alphabet_id < 128
    assert set(encode.STRING_KINDS) == set(__import__("lbf").STRING_KINDS)
    assert (encode.PAD_ID, encode.UNK_ID, encode.FIRST_CHAR_ID) == (0, 1, 2)


def test_file_header_structs_have_the_specified_sizes():
    from lbf import bloom, serialize

    assert serialize.MODEL_HEADER.size == serialize.MODEL_HEADER_BYTES == 16
    assert serialize.MODEL_HEADER_BITS == 128
    assert serialize.MODEL_HEADER.format == "<IBBBBHHHH"
    assert struct.pack("<I", serialize.MODEL_MAGIC) == b"LBFM"

    assert bloom.FILTER_HEADER.size == bloom.FILTER_HEADER_BYTES == 32
    assert bloom.FILTER_HEADER_BITS == 256
    assert bloom.FILTER_HEADER.format == "<IHHQQff"
    assert struct.pack("<I", bloom.FILTER_MAGIC) == b"LBFF"

    assert set(serialize.PRECISION_CODES) == set(__import__("lbf").PRECISIONS)
    assert {v: k for k, v in serialize.PRECISION_CODES.items()} == serialize.PRECISION_NAMES


def test_metrics_columns_are_unique_and_cover_the_cell_metrics():
    from lbf import protocol, report

    assert len(set(report.COLUMNS)) == len(report.COLUMNS)
    assert set(protocol.CELL_METRICS) <= set(report.COLUMNS)
    assert set(report.KEY_COLUMNS) <= set(report.ID_COLUMNS)
    assert report.COLUMNS == (
        report.ID_COLUMNS + report.MODEL_COLUMNS + protocol.CELL_METRICS + report.PROVENANCE_COLUMNS
    )


def test_timestamp_windows_are_ordered_disjoint_and_inside_the_day():
    from lbf import synth_timestamps as st

    assert sorted(st.WINDOWS) == list(range(7))
    total = 0
    for day, spans in st.WINDOWS.items():
        previous_end = 0
        for start, end in spans:
            assert 0 <= start < end <= 86_400, (day, start, end)
            assert start >= previous_end, (day, start, end)
            previous_end = end
            total += end - start
    # 27 h 15 min of windows per week.
    assert total == 27 * 3600 + 15 * 60


def test_result_code_files_exist():
    from pathlib import Path

    import lbf
    from lbf import run

    package = Path(lbf.__file__).parent
    for name in run.RESULT_CODE_FILES:
        assert (package / name).exists(), name


def test_smoke_config_is_valid_json_with_the_schema_keys():
    import json
    from pathlib import Path

    from lbf import run

    path = Path(__file__).resolve().parent.parent / "configs" / "smoke.json"
    config = json.loads(path.read_text())
    assert config["schema"] == run.CONFIG_SCHEMA
    assert set(config) == {
        "schema", "name", "reporting", "variant", "label", "dataset", "split", "seeds",
        "key_counts", "targets", "delta", "models", "training", "runtime", "keep_filters",
    }
    assert config["variant"] in run.VARIANTS
    assert config["reporting"] is False
    names = [m["name"] for m in config["models"]]
    assert len(set(names)) == len(names)


# ---------------------------------------------------------------------------
# What may be skipped
# ---------------------------------------------------------------------------

PLANTED_TESTS = '''
import pytest

def test_passes():
    pass

def test_unexpected_skip():
    pytest.skip("lbf.something is not implemented yet")

def test_guarded_skip():
    try:
        raise NotImplementedError
    except NotImplementedError:
        pytest.skip("lbf.train.train is not implemented in this tree")

def test_allowed_process_times():
    pytest.skip("this system does not report process start times")

def test_allowed_chunk_invariance():
    pytest.skip("self-probe 2 (lbf.envcheck.probe_chunk_invariance) reports no chunk invariance "
                "in this environment: bit-identity is not asserted, only the tolerances")

@pytest.mark.skip(reason="later")
def test_marked_skip():
    pass

@pytest.mark.skipif(True, reason="not on this host")
def test_marked_skipif():
    pass

@pytest.mark.xfail(reason="known")
def test_expected_failure():
    assert False

def test_missing_dependency():
    pytest.importorskip("a_module_that_does_not_exist_anywhere")

def test_not_implemented():
    raise NotImplementedError

def test_reason_that_only_contains_an_allowed_one():
    pytest.skip("not really: this system does not report process start times")
'''


def _run_planted(tmp_path: Path, files: dict[str, str]) -> subprocess.CompletedProcess:
    """pytest on planted test files in a directory of their own, with this
    suite's conftest loaded as a plugin."""
    repo = Path(__file__).resolve().parent.parent
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(repo / "tests"), str(repo)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "conftest", "-rA",
         "--rootdir", str(tmp_path), *sorted(files)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )


def _outcomes(output: str) -> dict[str, str]:
    found = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("PASSED", "FAILED", "SKIPPED", "XFAIL", "XPASS", "ERROR") and "::" in parts[1]:
            found[parts[1].split("::", 1)[1]] = parts[0]
    return found


def test_a_skip_for_any_other_than_the_documented_reasons_fails_the_run(tmp_path):
    import conftest

    assert len(conftest.ALLOWED_SKIP_REASONS) == 2
    done = _run_planted(tmp_path, {"test_planted.py": PLANTED_TESTS})
    output = done.stdout + done.stderr
    assert done.returncode == 1, output
    # A skip mark stops a test in its setup phase, where a failure is
    # reported as an error.
    assert "6 failed, 1 passed, 2 skipped, 2 errors" in output, output
    outcomes = {name: outcome for name, outcome in _outcomes(output).items() if outcome != "SKIPPED"}
    assert outcomes == {
        "test_passes": "PASSED",
        "test_unexpected_skip": "FAILED", "test_guarded_skip": "FAILED", "test_marked_skip": "ERROR",
        "test_marked_skipif": "ERROR", "test_expected_failure": "FAILED", "test_missing_dependency": "FAILED",
        "test_not_implemented": "FAILED", "test_reason_that_only_contains_an_allowed_one": "FAILED",
    }, output
    assert "unexpected skip: 'lbf.train.train is not implemented in this tree'" in output
    assert "expected failures are not accepted" in output

    # Only the allowed skips: the run passes and reports them as skipped.
    allowed = "import pytest\n" + "".join(
        f"def test_allowed_{index}():\n    pytest.skip({reason + ' (details)'!r})\n"
        for index, reason in enumerate(conftest.ALLOWED_SKIP_REASONS)
    )
    other = tmp_path / "allowed"
    other.mkdir()
    done = _run_planted(other, {"test_allowed.py": allowed})
    assert done.returncode == 0 and "2 skipped" in done.stdout and "failed" not in done.stdout, done.stdout

    # A module skipped at collection runs nothing and fails the run too.
    module = tmp_path / "module"
    module.mkdir()
    done = _run_planted(module, {
        "test_module.py": "import pytest\npytest.skip('whole module', allow_module_level=True)\n\ndef test_x():\n    pass\n",
        "test_other.py": "def test_y():\n    pass\n",
    })
    assert done.returncode == 1, done.stdout + done.stderr
    assert "UNEXPECTED SKIP at collection" in done.stdout and "whole module" in done.stdout


def test_no_test_guards_against_code_that_is_not_there():
    # The suite was written against stubs at first; a guard left from then
    # would let a missing function pass as a skip.
    tests = Path(__file__).resolve().parent
    for path in sorted(tests.glob("*.py")):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text()
        assert "except NotImplementedError" not in text, path.name
        assert "importorskip" not in text and "mark.skip" not in text and "mark.xfail" not in text, path.name
