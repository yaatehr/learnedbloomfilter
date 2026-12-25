"""The training loop: step count, budget flags, recipe, determinism."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import lbf
from lbf import data, encode, models, train

BLOCK = {
    "epochs": 20, "min_steps": 4000, "max_steps": 20000, "batch_keys": 256, "batch_nonkeys": 256,
    "lr": 0.003, "flag_epochs_below": None, "flag_floor": False, "log_every": 100,
}


def config(**changes) -> train.TrainConfig:
    return train.train_config_from({**BLOCK, **changes})


def test_training_block_is_validated():
    cfg = config()
    assert cfg == train.TrainConfig(epochs=20, min_steps=4000, max_steps=20000)
    assert (cfg.batch_keys, cfg.batch_nonkeys, cfg.lr, cfg.log_every) == (256, 256, 3e-3, 100)
    assert config(flag_epochs_below=40, flag_floor=True).flag_epochs_below == 40
    for bad in (
        {"epochs": 0}, {"epochs": 1.5}, {"epochs": True}, {"min_steps": 0}, {"min_steps": 30000},
        {"batch_keys": -1}, {"batch_nonkeys": "256"}, {"lr": 0}, {"lr": float("inf")}, {"lr": "0.003"},
        {"flag_epochs_below": 0}, {"flag_floor": 1}, {"log_every": 0}, {"extra": 1},
    ):
        with pytest.raises(lbf.FormatError):
            train.train_config_from({**BLOCK, **bad})
    missing = dict(BLOCK)
    del missing["lr"]
    with pytest.raises(lbf.FormatError):
        train.train_config_from(missing)
    with pytest.raises(lbf.FormatError):
        train.train_config_from([1, 2])


@pytest.mark.parametrize("n, steps", [
    (1, 4000), (5000, 4000), (51_200, 4000), (51_201, 4001), (100_000, 7813),
    (256_000, 20000), (256_001, 20000), (400_000, 20000), (1_000_000, 20000),
])
def test_step_count_is_the_clamped_ceiling(n, steps):
    cfg = config()
    assert train.steps_for(n, cfg) == steps == max(4000, min(20000, math.ceil(20 * n / 256)))
    assert train.steps_for(np.int64(n), cfg) == steps
    assert train.key_epochs(steps, n, cfg) == steps * 256 / n


def test_step_count_uses_integer_arithmetic_and_rejects_bad_counts():
    # ceil(E n / B) exactly, where a float quotient would round the wrong way.
    cfg = train.TrainConfig(epochs=3, min_steps=1, max_steps=10**30, batch_keys=3)
    n = 10**17 + 1
    assert train.steps_for(n, cfg) == n
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=10**30, batch_keys=10)
    assert train.steps_for(10**17 + 1, cfg) == 10**16 + 1
    for bad in (0, -5, True, 2.0, "3", None):
        with pytest.raises(ValueError):
            train.steps_for(bad, config())


def test_budget_flags_follow_the_recorded_evidence():
    plain = config()
    # "cap": fewer steps than the targeted epochs ask for.
    assert train.budget_flag(256_000, plain) == ""
    assert train.budget_flag(256_001, plain) == train.BUDGET_CAP
    assert train.budget_flag(5000, plain) == "" and train.budget_flag(100_000, plain) == ""

    # "epochs": below 40 key epochs, whichever bound sets the step count.
    epochs = config(flag_epochs_below=40)
    assert train.budget_flag(100_000, epochs) == train.BUDGET_EPOCHS        # set by neither bound
    assert train.budget_flag(50_000, epochs) == train.BUDGET_EPOCHS         # set by the floor
    assert train.budget_flag(25_600, epochs) == ""                          # the floor gives exactly 40
    assert train.budget_flag(25_601, epochs) == train.BUDGET_EPOCHS
    assert train.budget_flag(300_000, epochs) == "cap+epochs"
    raised = config(flag_epochs_below=40, min_steps=8000)
    assert train.steps_for(100_000, raised) == 8000
    assert train.budget_flag(100_000, raised) == train.BUDGET_EPOCHS        # 20.5 key epochs
    assert train.budget_flag(51_200, raised) == ""

    # "floor": only where the floor sets the step count.
    floor = config(flag_floor=True)
    assert train.budget_flag(5000, floor) == train.BUDGET_FLOOR
    assert train.budget_flag(51_187, floor) == train.BUDGET_FLOOR   # ceil(20 n / 256) = 3,999
    assert train.budget_flag(51_188, floor) == ""                   # the target itself is 4,000 steps
    assert train.budget_flag(51_200, floor) == ""
    assert train.budget_flag(100_000, floor) == "" and train.budget_flag(300_000, floor) == train.BUDGET_CAP
    both = config(flag_floor=True, flag_epochs_below=40)
    assert train.budget_flag(30_000, both) == "epochs+floor"
    assert train.budget_flag(300_000, both) == "cap+epochs"
    assert train.budget_flag(1000, both) == train.BUDGET_FLOOR


def small_problem(n_keys: int = 60, n_nonkeys: int = 90):
    keys, nonkeys = data.make_synthetic_hosts(11, n_keys, n_nonkeys)
    return list(keys), list(nonkeys)


def build(spec_entry: dict, seed: int = 5):
    spec = models.spec_from_config(spec_entry)
    return models.build_model(spec, encode.HOST, data.derive_seed(seed, "init"))


GRU = {"name": "g", "type": "gru", "embedding": 4, "hidden": 4, "precisions": ["float32"]}
NGRAM = {"name": "n", "type": "ngram", "log2_d": 8, "precisions": ["int8"]}


def state(model) -> list[np.ndarray]:
    return [p.detach().numpy().copy() for p in model.parameters()]


@pytest.mark.parametrize("entry", [GRU, NGRAM], ids=["gru", "ngram"])
def test_training_is_reproducible_and_logs_the_curve(entry):
    keys, nonkeys = small_problem()
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=100, batch_keys=16, batch_nonkeys=24, lr=0.01, log_every=4)
    results = []
    for _ in range(2):
        model = build(entry)
        log = train.train(model, model.featurize(keys), model.featurize(nonkeys), 10, data.derive_seed(5, "batch"), cfg)
        results.append((state(model), log))
    (state_a, log_a), (state_b, log_b) = results
    assert all(np.array_equal(a, b) for a, b in zip(state_a, state_b))
    assert log_a.curve.dtype == train.CURVE_DTYPE and log_a.steps == 10
    assert list(log_a.curve["step"]) == [4, 8, 10]       # every log_every steps, and the last step
    for name in ("step", "loss", "accuracy", "lr"):
        assert np.array_equal(log_a.curve[name], log_b.curve[name])
    assert log_a.wall_s > 0 and log_a.seqs_per_s == pytest.approx(10 * 40 / log_a.wall_s)
    assert np.all((log_a.curve["accuracy"] >= 0) & (log_a.curve["accuracy"] <= 1))
    # Cosine decay to zero over the run: the rate used by step s is
    # lr * (1 + cos(pi (s - 1) / steps)) / 2.
    expected = [0.01 * (1 + math.cos(math.pi * (s - 1) / 10)) / 2 for s in (4, 8, 10)]
    assert log_a.curve["lr"] == pytest.approx(expected, rel=1e-9)

    # Another batch seed gives other weights; another initialisation seed
    # changes a recurrent model (the linear models start from zero).
    model = build(entry)
    train.train(model, model.featurize(keys), model.featurize(nonkeys), 10, data.derive_seed(6, "batch"), cfg)
    assert not all(np.array_equal(a, b) for a, b in zip(state_a, state(model)))
    other = build(entry, seed=6)
    train.train(other, other.featurize(keys), other.featurize(nonkeys), 10, data.derive_seed(5, "batch"), cfg)
    same = all(np.array_equal(a, b) for a, b in zip(state_a, state(other)))
    assert same is (entry["type"] == "ngram")


def test_batches_are_drawn_as_documented():
    """The first step of the loop, redone by hand from the documented draws."""
    keys, nonkeys = small_problem()
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=1, batch_keys=8, batch_nonkeys=12, lr=0.05, log_every=1)
    model = build(NGRAM)
    key_features, nonkey_features = model.featurize(keys), model.featurize(nonkeys)
    log = train.train(model, key_features, nonkey_features, 1, 77, cfg)

    rng = np.random.Generator(np.random.PCG64(77))
    ik = rng.integers(0, len(keys), size=8)
    inn = rng.integers(0, len(nonkeys), size=12)
    reference = build(NGRAM)
    batch = [
        torch.from_numpy(np.concatenate([np.asarray(kf[ik]), np.asarray(nf[inn])]))
        for kf, nf in zip(key_features, nonkey_features)
    ]
    labels = torch.cat([torch.ones(8), torch.zeros(12)])
    optimizer = torch.optim.Adam(reference.parameters(), lr=0.05)
    logits = reference(*batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    loss.backward()
    optimizer.step()
    assert all(np.array_equal(a, b) for a, b in zip(state(model), state(reference)))
    # A zero-initialised model scores 0 everywhere: loss ln 2, and the
    # accuracy at threshold 0 is the share of non-keys.
    assert log.curve["loss"][0] == pytest.approx(math.log(2)) and float(loss.detach()) == pytest.approx(math.log(2))
    assert log.curve["accuracy"][0] == pytest.approx(12 / 20)
    assert log.curve["lr"][0] == 0.05


def test_training_learns_a_separable_problem():
    keys = [b"aaaa%d.example" % i for i in range(40)]
    nonkeys = [b"zzzz%d.example" % i for i in range(40)]
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=1000, batch_keys=16, batch_nonkeys=16, lr=0.05, log_every=20)
    model = build(NGRAM)
    log = train.train(model, model.featurize(keys), model.featurize(nonkeys), 200, 3, cfg)
    assert log.curve["loss"][-1] < 0.1 < log.curve["loss"][0]
    assert log.curve["accuracy"][-1] == 1.0
    assert log.curve["lr"][-1] < log.curve["lr"][0]


def test_training_rejects_empty_or_inconsistent_inputs():
    keys, nonkeys = small_problem(20, 20)
    cfg = train.TrainConfig(epochs=1, min_steps=1, max_steps=10, batch_keys=4, batch_nonkeys=4)
    model = build(NGRAM)
    key_features, nonkey_features = model.featurize(keys), model.featurize(nonkeys)
    before = state(model)
    for steps in (0, -1, True):
        with pytest.raises(ValueError):
            train.train(model, key_features, nonkey_features, steps, 1, cfg)
    with pytest.raises(ValueError):
        train.train(model, (), (), 1, 1, cfg)
    with pytest.raises(ValueError):
        train.train(model, tuple(a[:0] for a in key_features), nonkey_features, 1, 1, cfg)
    with pytest.raises(ValueError):
        train.train(model, key_features, tuple(a[:0] for a in nonkey_features), 1, 1, cfg)
    with pytest.raises(ValueError):
        train.train(model, key_features, nonkey_features + nonkey_features, 1, 1, cfg)
    assert all(np.array_equal(a, b) for a, b in zip(before, state(model)))
