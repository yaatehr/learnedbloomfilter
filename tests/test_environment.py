"""The running environment is the one requirements.lock describes.

These tests use no data files: they read requirements.lock and pyproject.toml,
query the installed distributions, and run each library once on inputs
written in the test.
"""

import importlib.metadata as md
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Distributions that may be installed without being in the lock file: the
# installer that a new venv ships with.
UNLOCKED_OK = {"pip"}


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _read_lock():
    """Return {normalised name: (version, [sha256, ...])} from requirements.lock."""
    text = (ROOT / "requirements.lock").read_text()
    logical, cur = [], ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            assert not cur, f"comment or blank line inside a continued requirement: {raw!r}"
            continue
        if line.endswith("\\"):
            cur += line[:-1] + " "
        else:
            logical.append(cur + line)
            cur = ""
    assert not cur, "requirements.lock ends inside a continued line"
    pins = {}
    for req in logical:
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)((?:\s+--hash=sha256:[0-9a-f]{64})*)", req)
        assert m, f"not an exact, hashed pin: {req!r}"
        hashes = re.findall(r"--hash=sha256:([0-9a-f]{64})", m.group(3))
        assert hashes, f"no hash for {m.group(1)}"
        name = _norm(m.group(1))
        assert name not in pins, f"{name} is pinned twice"
        pins[name] = (m.group(2), hashes)
    return pins


def _installed():
    out = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name is None:
            continue
        out[_norm(name)] = dist.version
    return out


def test_python_version():
    assert sys.version_info[:2] == (3, 13)


def test_lock_file_is_fully_pinned_and_hashed():
    pins = _read_lock()
    for name in ("torch", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib",
                 "tldextract", "xxhash", "pytest", "pyfusefilter", "cffi"):
        assert name in pins, f"{name} missing from requirements.lock"


def test_installed_versions_equal_the_lock():
    pins = _read_lock()
    installed = _installed()
    missing = sorted(n for n in pins if n not in installed)
    assert not missing, f"in the lock file but not installed: {missing}"
    wrong = {n: (installed[n], v) for n, (v, _) in pins.items() if installed[n] != v}
    assert not wrong, f"installed version differs from the lock (installed, locked): {wrong}"


def test_nothing_installed_outside_the_lock():
    pins = _read_lock()
    extra = sorted(n for n in _installed() if n not in pins and n not in UNLOCKED_OK)
    assert not extra, f"installed but not in requirements.lock: {extra}"


def test_pyproject_pins_agree_with_the_lock():
    pins = _read_lock()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    reqs = list(project["dependencies"])
    for group in project.get("optional-dependencies", {}).values():
        reqs.extend(group)
    assert reqs
    for req in reqs:
        m = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)", req)
        assert m, f"pyproject dependency is not an exact pin: {req!r}"
        name = _norm(m.group(1))
        assert name in pins, f"{name} is in pyproject.toml but not in the lock"
        assert pins[name][0] == m.group(2), f"{name}: pyproject {m.group(2)} != lock {pins[name][0]}"


def test_torch_runs_on_cpu_and_repeats():
    import torch

    assert torch.__version__.split("+")[0] == _read_lock()["torch"][0]

    def run():
        torch.manual_seed(0)
        emb = torch.nn.Embedding(40, 8)
        rnn = torch.nn.GRU(8, 8, batch_first=True)
        out = torch.nn.Linear(8, 1)
        x = torch.randint(0, 40, (16, 32), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            h, _ = rnn(emb(x))
            return out(h[:, -1]).squeeze(-1)

    a, b = run(), run()
    assert a.device.type == "cpu"
    assert a.dtype == torch.float32 and a.shape == (16,)
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)

    # One optimiser step changes the parameters (autograd works on the CPU).
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 1)
    before = lin.weight.detach().clone()
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    loss = lin(torch.ones(3, 4)).pow(2).sum()
    loss.backward()
    opt.step()
    assert not torch.equal(before, lin.weight.detach())


def test_numeric_stack_imports():
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy.stats
    import sklearn.linear_model

    matplotlib.use("Agg")
    assert np.array_equal(np.arange(3) * 2, [0, 2, 4])
    assert pd.DataFrame({"a": [1, 2]})["a"].sum() == 3
    # Exact binomial tail: P(X <= 0) for n = 10, p = 0.5 is 2**-10.
    assert scipy.stats.binom.cdf(0, 10, 0.5) == pytest.approx(2.0 ** -10, rel=1e-12)
    assert hasattr(sklearn.linear_model, "LogisticRegression")


def test_xxhash_reference_value():
    import xxhash

    # Published XXH64 value of the empty input with seed 0.
    assert xxhash.xxh64(b"", seed=0).hexdigest() == "ef46db3751d8e999"
    assert xxhash.xxh64(b"abc", seed=1).intdigest() != xxhash.xxh64(b"abc", seed=2).intdigest()


def test_tldextract_uses_bundled_snapshot_offline():
    import tldextract

    def registrable(extractor, host):
        return extractor(host).top_domain_under_public_suffix

    private = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                                    fallback_to_snapshot=True, include_psl_private_domains=True)
    icann = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                                  fallback_to_snapshot=True, include_psl_private_domains=False)
    assert registrable(private, "a.b.example.co.uk") == "example.co.uk"
    # github.io is in the private section of the public suffix list.
    assert registrable(private, "user.github.io") == "user.github.io"
    assert registrable(icann, "user.github.io") == "github.io"
    # No registrable domain for an IP literal or a name without a known suffix.
    assert registrable(private, "192.168.0.1") == ""
    assert registrable(private, "localhost") == ""


def test_pyfusefilter_builds_a_filter():
    from pyfusefilter import Fuse8

    keys = list(range(1000))
    f = Fuse8(len(keys))
    assert f.populate(keys)
    assert all(f.contains(k) for k in keys)
    assert f.size_in_bytes() > 0
