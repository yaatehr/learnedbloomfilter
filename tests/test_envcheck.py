"""Stage environments, fingerprint and canary probes."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import lbf
from lbf import envcheck

from conftest import REPO_ROOT


def envcheck_process(stage: str, env: dict, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "lbf.envcheck", "--stage", stage, *arguments],
        env=env, cwd=REPO_ROOT, capture_output=True, text=True,
    )


def test_stage_variables_default_and_from_a_config():
    assert envcheck.stage_vars("train") == {"OMP_NUM_THREADS": "1"}
    assert envcheck.stage_vars("eval") == {"OMP_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE"}
    runtime = {"train_vars": {"OMP_NUM_THREADS": "1", "MKL_VERBOSE": "0"}, "eval_vars": {"OMP_NUM_THREADS": "1"}}
    assert envcheck.stage_vars("train", runtime) == runtime["train_vars"]
    assert envcheck.stage_vars("eval", runtime) == runtime["eval_vars"]
    # The returned mapping is a copy.
    envcheck.stage_vars("train")["X"] = "1"
    assert envcheck.stage_vars("train") == {"OMP_NUM_THREADS": "1"}
    with pytest.raises(ValueError):
        envcheck.stage_vars("test")
    for bad in ({"train_vars": {"OMP_NUM_THREADS": 1}, "eval_vars": {}}, {"eval_vars": {}},
                {"train_vars": {"PATH": "/bin"}, "eval_vars": {}}, {"train_vars": [], "eval_vars": {}}):
        with pytest.raises(lbf.FormatError):
            envcheck.stage_vars("train", bad)


def test_stage_environment_replaces_every_watched_variable():
    base = {"PATH": "/bin", "HOME": "/h", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "4", "MKL_CBWR": "AVX2",
            "ATEN_CPU_CAPABILITY": "avx2", "LBF_OUT": "/o", "OMPI_X": "kept"}
    train = envcheck.stage_environment("train", base=base)
    assert train == {"PATH": "/bin", "HOME": "/h", "LBF_OUT": "/o", "OMPI_X": "kept", "OMP_NUM_THREADS": "1"}
    evaluation = envcheck.stage_environment("eval", base=base)
    assert evaluation == {**train, "MKL_CBWR": "COMPATIBLE"}
    assert base["OMP_NUM_THREADS"] == "8"
    envcheck.assert_stage_environment("train", environ=train)
    envcheck.assert_stage_environment("eval", environ=evaluation)


@pytest.mark.parametrize("stage, environ", [
    ("eval", {"OMP_NUM_THREADS": "1"}),                                              # a variable is missing
    ("eval", {"OMP_NUM_THREADS": "1", "MKL_CBWR": "AUTO"}),                          # another value
    ("eval", {"OMP_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE", "MKL_DYNAMIC": "0"}),  # one too many
    ("train", {"OMP_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE"}),
    ("train", {"OMP_NUM_THREADS": "2"}),
    ("train", {}),
    ("train", {"OMP_NUM_THREADS": "1", "ATEN_CPU_CAPABILITY": "default"}),
])
def test_a_stage_environment_that_differs_from_the_frozen_one_is_refused(stage, environ):
    with pytest.raises(lbf.EnvironmentMismatch):
        envcheck.assert_stage_environment(stage, environ={"PATH": "/bin", **environ})


def test_cpu_description():
    info = envcheck.cpu_info()
    assert set(info) == {"cpu_model", "avx2", "avx512f"}
    assert isinstance(info["cpu_model"], str) and info["cpu_model"]
    assert isinstance(info["avx2"], bool) and isinstance(info["avx512f"], bool)


def test_the_canary_inputs_are_generated_in_code_and_fixed():
    from lbf import encode

    strings = envcheck.canary_strings()
    assert len(strings) == envcheck.CANARY_N_STRINGS == 10_000
    assert all(isinstance(s, bytes) and 1 <= len(s) <= 80 for s in strings)
    assert strings == envcheck.canary_strings()
    # Some strings are longer than the input window, some bytes are outside
    # the alphabet: both paths of the encoder are part of the probe.
    assert any(len(s) > encode.HOST.window for s in strings)
    assert set(b"".join(strings)) == set(encode.HOST.alphabet + b"/:%\xc3")
    # The generator is the documented one.
    rng = np.random.Generator(np.random.PCG64(envcheck.CANARY_SEED))
    pool = np.frombuffer(encode.HOST.alphabet + b"/:%\xc3", dtype=np.uint8)
    length = int(rng.integers(1, 81))
    assert strings[0] == pool[rng.integers(0, len(pool), size=length)].tobytes()

    model, other = envcheck.canary_model(), envcheck.canary_model()
    assert model.embedding_size == envcheck.CANARY_EMBEDDING and model.hidden_size == envcheck.CANARY_HIDDEN
    for a, b in zip(model.parameters(), other.parameters()):
        assert np.array_equal(a.detach().numpy(), b.detach().numpy())


def test_only_the_mkl_part_of_the_build_description_is_kept():
    text = (
        "PyTorch built with:\n  - GCC 13.3\n"
        "  - Intel(R) oneAPI Math Kernel Library Version 2025.3 for Intel(R) 64 architecture applications\n"
        "  - Intel(R) MKL-DNN v3.7.1\n  - OpenMP 201511\n"
        "  - Build settings: BLAS_INFO=mkl, BUILD_TYPE=Release, CXX_FLAGS=-O2 -fPIC, LAPACK_INFO=mkl, "
        "USE_MKL=ON, USE_MKLDNN=ON, USE_OPENMP=ON,\n"
    )
    assert envcheck._mkl_lines(text) == [
        "- Intel(R) MKL-DNN v3.7.1",
        "Build settings: BLAS_INFO=mkl, LAPACK_INFO=mkl, USE_MKL=ON, USE_MKLDNN=ON",
    ]
    assert envcheck._mkl_lines("no such library\n  - OpenMP 201511\n") == []


def test_canary_file_and_comparison(tmp_path):
    path = tmp_path / "canary.json"
    path.write_text(json.dumps({"schema": 1, "train_env": None, "eval_env": "0123456789ab", "note": "x"}))
    canary = envcheck.load_canary(path)
    assert envcheck.compare_canary("train", "ffffffffffff", canary) == envcheck.CANARY_UNFROZEN
    assert envcheck.compare_canary("eval", "0123456789ab", canary) == envcheck.CANARY_MATCH
    assert envcheck.compare_canary("eval", "0123456789ac", canary) == envcheck.CANARY_DIFFERS
    for bad in (
        {"schema": 2, "train_env": None, "eval_env": None},
        {"schema": 1, "train_env": None},
        {"schema": 1, "train_env": "0123", "eval_env": None},
        {"schema": 1, "train_env": "0123456789AB", "eval_env": None},
        {"schema": 1, "train_env": 5, "eval_env": None},
        [1],
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(lbf.FormatError):
            envcheck.load_canary(path)
    path.write_text("{")
    with pytest.raises(lbf.FormatError):
        envcheck.load_canary(path)
    with pytest.raises(FileNotFoundError):
        envcheck.load_canary(tmp_path / "missing.json")


def test_fingerprint_fields_without_probes():
    first = envcheck.fingerprint("eval", run_probes=False)
    assert set(first) == set(envcheck.STATIC_FINGERPRINT_FIELDS)
    assert first["stage"] == "eval" and first["torch_threads"] == 1 and first["interop_threads"] == 1
    assert isinstance(first["mkl"], list) and all(len(line) < 300 for line in first["mkl"])
    assert isinstance(first["aten_capability"], str) and first["aten_capability"]
    assert all(name.startswith(envcheck.WATCHED_PREFIXES) for name in first["env"])
    import torch

    assert first["torch"] == str(torch.__version__) and first["numpy"] == str(np.__version__)
    assert envcheck.same_static_environment(first, envcheck.fingerprint("eval", run_probes=False))
    assert not envcheck.same_static_environment(first, envcheck.fingerprint("train", run_probes=False))
    assert not envcheck.same_static_environment(first, {**first, "avx2": not first["avx2"]})
    assert not envcheck.same_static_environment(first, {k: v for k, v in first.items() if k != "numpy"})
    assert envcheck.same_static_environment(first, {**first, "env_id": "0" * 12, "digest": "x"})
    with pytest.raises(ValueError):
        envcheck.fingerprint("other", run_probes=False)


def test_the_probes_of_two_driver_invocations_agree(one_worker_run, three_worker_run):
    """Each probe ran in a process of its own in both invocations: the digests
    are a function of the environment, not of the process."""
    for stage in envcheck.STAGES:
        first, second = one_worker_run.probes[stage], three_worker_run.probes[stage]
        assert first["digest"] == second["digest"] and len(first["digest"]) == 64
        assert first["env_id"] == first["digest"][:12] == second["env_id"]
        assert first["env"] == envcheck.DEFAULT_STAGE_VARS[stage]
        assert envcheck.same_static_environment(first, second)
    assert one_worker_run.probes["train"]["chunk_invariant"] is None
    assert isinstance(one_worker_run.probes["eval"]["chunk_invariant"], bool)
    assert one_worker_run.probes["train"]["digest"] != one_worker_run.probes["eval"]["digest"]


def test_the_evaluation_probes_in_process_match_and_leave_the_generator_alone(one_worker_run):
    import torch

    torch.manual_seed(5)
    expected = torch.rand(4)
    torch.manual_seed(5)
    digest, invariant = envcheck.eval_probes()
    assert torch.equal(torch.rand(4), expected)
    assert len(digest) == 64 and isinstance(invariant, bool)
    static = envcheck.fingerprint("eval", run_probes=False)
    recorded = one_worker_run.probes["eval"]
    if static["env"] == recorded["env"]:
        # This process has the frozen evaluation variables: same digest.
        assert digest == recorded["digest"]
    # The digest is the SHA-256 of the canary logits; a second pass repeats it.
    assert envcheck.probe_eval_digest() == digest
    assert envcheck.probe_chunk_invariance() is invariant


def test_command_line_checks_the_environment_and_reports(tmp_path, one_worker_run):
    base = dict(one_worker_run.environ())
    canary = tmp_path / "canary.json"
    recorded = one_worker_run.probes["eval"]
    canary.write_text(json.dumps({"schema": 1, "train_env": None, "eval_env": recorded["env_id"]}))

    done = envcheck_process("eval", envcheck.stage_environment("eval", base=base), "--canary", str(canary))
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert result["digest"] == recorded["digest"] and result["canary"] == envcheck.CANARY_MATCH
    assert result["chunk_invariant"] == recorded["chunk_invariant"] and result["stage"] == "eval"

    done = envcheck_process("eval", envcheck.stage_environment("train", base=base), "--no-probes")
    assert done.returncode == 2 and "MKL_CBWR" in done.stderr and done.stdout == ""
    done = envcheck_process("train", envcheck.stage_environment("train", base=base), "--no-probes")
    assert done.returncode == 0
    result = json.loads(done.stdout)
    assert "env_id" not in result and result["env"] == {"OMP_NUM_THREADS": "1"}

    # With a config, the stage variables are the config's.
    config = {"runtime": {"train_vars": {"OMP_NUM_THREADS": "1", "MKL_DYNAMIC": "FALSE"},
                          "eval_vars": {"OMP_NUM_THREADS": "1"}}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    done = envcheck_process("train", envcheck.stage_environment("train", base=base), "--no-probes", "--config", str(path))
    assert done.returncode == 2 and "MKL_DYNAMIC" in done.stderr
    done = envcheck_process(
        "train", envcheck.stage_environment("train", config["runtime"], base=base), "--no-probes", "--config", str(path)
    )
    assert done.returncode == 0 and json.loads(done.stdout)["env"] == config["runtime"]["train_vars"]
    done = envcheck_process("train", envcheck.stage_environment("train", base=base), "--no-probes",
                            "--canary", str(tmp_path / "missing.json"))
    assert done.returncode == 2
