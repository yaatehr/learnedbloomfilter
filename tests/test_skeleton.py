"""The package imports and its interface constants are self-consistent.

These tests check only declared constants and the one helper every test run
depends on (the thread settings). They use no data.
"""

import importlib
import os
import struct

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
