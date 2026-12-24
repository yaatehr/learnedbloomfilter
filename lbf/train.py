"""The training loop, identical for every model.

Recipe, step count and budget-limited flags. This file is "the training
loop" of the result-code hash (``lbf.run.RESULT_CODE_FILES``).

Recipe: each step draws ``batch_keys`` keys and ``batch_nonkeys`` training
non-keys uniformly with replacement; Adam with learning rate ``lr`` and
PyTorch's default betas and epsilon, no weight decay; cosine decay of the
learning rate to zero over the run; binary cross-entropy on logits (mean over
the batch); no dropout; the final weights are the result (no checkpoint
selection).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

import lbf

if TYPE_CHECKING:  # pragma: no cover
    from lbf.models import TrainableModel

BUDGET_CAP = "cap"
BUDGET_EPOCHS = "epochs"
BUDGET_FLOOR = "floor"

#: dtype of :attr:`TrainLog.curve`.
CURVE_DTYPE = np.dtype(
    [("step", np.int64), ("loss", np.float64), ("accuracy", np.float64), ("lr", np.float64)]
)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class TrainConfig:
    """The ``training`` block of a config.

    Attributes:
        epochs: E, key epochs targeted before clamping.
        min_steps: S_min, the floor on the number of steps.
        max_steps: S_max, the cap on the number of steps.
        batch_keys: keys per step.
        batch_nonkeys: training non-keys per step.
        lr: initial Adam learning rate.
        flag_epochs_below: if not ``None``, a cell whose step count is below
            ``ceil(flag_epochs_below * n / batch_keys)`` gets the flag
            ``"epochs"``.
        flag_floor: if True, a cell whose step count is set by the floor gets
            the flag ``"floor"``.
        log_every: steps between two records of the training curve.
    """

    epochs: int
    min_steps: int
    max_steps: int
    batch_keys: int = 256
    batch_nonkeys: int = 256
    lr: float = 3e-3
    flag_epochs_below: int | None = None
    flag_floor: bool = False
    log_every: int = 100


def train_config_from(block: Mapping[str, Any]) -> TrainConfig:
    """Validate the ``training`` block of a config.

    Raises:
        lbf.FormatError: a missing or unknown field, a non-positive value, or
            ``min_steps > max_steps``.
    """
    if not isinstance(block, Mapping):
        raise lbf.FormatError("the training block must be an object")
    names = [f.name for f in fields(TrainConfig)]
    missing = sorted(set(names) - set(block))
    unknown = sorted(set(block) - set(names))
    if missing or unknown:
        raise lbf.FormatError(f"training block: missing {missing}, unknown {unknown}")

    def positive_int(name: str) -> int:
        value = block[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise lbf.FormatError(f"training.{name} must be a positive integer, got {value!r}")
        return value

    lr = block["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not 0 < lr < float("inf"):
        raise lbf.FormatError(f"training.lr must be a positive number, got {lr!r}")
    below = block["flag_epochs_below"]
    if below is not None:
        below = positive_int("flag_epochs_below")
    if not isinstance(block["flag_floor"], bool):
        raise lbf.FormatError("training.flag_floor must be true or false")
    cfg = TrainConfig(
        epochs=positive_int("epochs"),
        min_steps=positive_int("min_steps"),
        max_steps=positive_int("max_steps"),
        batch_keys=positive_int("batch_keys"),
        batch_nonkeys=positive_int("batch_nonkeys"),
        lr=float(lr),
        flag_epochs_below=below,
        flag_floor=block["flag_floor"],
        log_every=positive_int("log_every"),
    )
    if cfg.min_steps > cfg.max_steps:
        raise lbf.FormatError("training.min_steps exceeds training.max_steps")
    return cfg


def steps_for(n_keys: int, cfg: TrainConfig) -> int:
    """Steps(n) = clamp(ceil(E * n / batch_keys), S_min, S_max), in integer
    arithmetic.

    Raises:
        ValueError: ``n_keys < 1``.
    """
    if isinstance(n_keys, bool) or not isinstance(n_keys, (int, np.integer)) or int(n_keys) < 1:
        raise ValueError(f"n_keys must be an integer of at least 1, got {n_keys!r}")
    wanted = _ceil_div(cfg.epochs * int(n_keys), cfg.batch_keys)
    return max(cfg.min_steps, min(cfg.max_steps, wanted))


def key_epochs(steps: int, n_keys: int, cfg: TrainConfig) -> float:
    """Key epochs of a run: ``steps * batch_keys / n_keys``."""
    return steps * cfg.batch_keys / n_keys


def budget_flag(n_keys: int, cfg: TrainConfig) -> str:
    """Budget-limited flag of a cell, from evidence recorded in the
    config, not from which bound nominally sets the step count.

    With ``s = steps_for(n_keys, cfg)``:

    * ``"cap"`` iff ``s < ceil(E * n / batch_keys)``;
    * ``"epochs"`` iff ``cfg.flag_epochs_below`` is set and
      ``s < ceil(cfg.flag_epochs_below * n / batch_keys)``;
    * ``"floor"`` iff ``cfg.flag_floor`` and the floor sets the step count
      (``s == S_min`` and ``ceil(E * n / batch_keys) < S_min``).

    Returns:
        The flags that apply, joined by ``"+"`` in the order cap, epochs,
        floor; the empty string if none applies.
    """
    steps = steps_for(n_keys, cfg)
    wanted = _ceil_div(cfg.epochs * int(n_keys), cfg.batch_keys)
    flags = []
    if steps < wanted:
        flags.append(BUDGET_CAP)
    if cfg.flag_epochs_below is not None and steps < _ceil_div(
        cfg.flag_epochs_below * int(n_keys), cfg.batch_keys
    ):
        flags.append(BUDGET_EPOCHS)
    if cfg.flag_floor and steps == cfg.min_steps and wanted < cfg.min_steps:
        flags.append(BUDGET_FLOOR)
    return "+".join(flags)


@dataclass(frozen=True)
class TrainLog:
    """What a training run records (stored with the run).

    Attributes:
        steps: number of optimiser steps taken.
        curve: structured array with fields ``step`` (int64, steps done when
            the record was written), ``loss`` (float64, mean training loss over
            the steps since the previous record), ``accuracy`` (float64, mean
            batch accuracy at threshold 0 over the same steps) and ``lr``
            (float64, learning rate used by the last of those steps). One
            record every ``log_every`` steps and one at the last step.
        wall_s: wall-clock seconds of the loop.
        seqs_per_s: ``steps * (batch_keys + batch_nonkeys) / wall_s``.
    """

    steps: int
    curve: np.ndarray
    wall_s: float
    seqs_per_s: float


def train(
    model: "TrainableModel",
    key_features: Sequence[np.ndarray],
    nonkey_features: Sequence[np.ndarray],
    steps: int,
    batch_seed: int,
    cfg: TrainConfig,
) -> TrainLog:
    """Train ``model`` in place for exactly ``steps`` steps.

    Batch sampling (fixed; part of the reproducibility contract): with
    ``rng = numpy.random.Generator(numpy.random.PCG64(batch_seed))``, each step
    draws ``ik = rng.integers(0, n_keys, size=batch_keys)`` and then
    ``inn = rng.integers(0, n_nonkeys, size=batch_nonkeys)``. The batch is the
    key rows followed by the non-key rows, with labels 1 then 0.

    Optimisation: ``torch.optim.Adam(model.parameters(), lr=cfg.lr)``;
    ``torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps,
    eta_min=0.0)`` stepped once after every optimiser step; loss
    ``torch.nn.functional.binary_cross_entropy_with_logits`` with mean
    reduction. The model is put in training mode; a new graph is built per
    batch and nothing is carried from one batch to the next.

    The caller has already seeded the initialisation
    (``lbf.models.build_model``) and applied the thread settings
    (``lbf.envcheck.set_single_thread``).

    Args:
        model: the model; its weights are updated in place.
        key_features: ``model.featurize`` of the cell's keys K_n (arrays with
            first dimension ``n_keys``; may be memory-mapped).
        nonkey_features: the same for the training non-keys.
        steps: number of steps, ``>= 1``.
        batch_seed: the caller passes ``derive_seed(run_seed, "batch")``.
        cfg: recipe.

    Returns:
        The :class:`TrainLog`.

    Raises:
        ValueError: ``steps < 1``, no keys, no training non-keys, or feature
            arrays whose first dimensions disagree.
    """
    import torch

    if isinstance(steps, bool) or int(steps) < 1:
        raise ValueError(f"steps must be at least 1, got {steps!r}")
    steps = int(steps)
    if len(key_features) == 0 or len(key_features) != len(nonkey_features):
        raise ValueError("key and non-key features must be the same non-empty tuple of arrays")
    n_keys = int(key_features[0].shape[0])
    n_nonkeys = int(nonkey_features[0].shape[0])
    if any(int(a.shape[0]) != n_keys for a in key_features) or any(
        int(a.shape[0]) != n_nonkeys for a in nonkey_features
    ):
        raise ValueError("feature arrays disagree on their first dimension")
    if n_keys < 1:
        raise ValueError("no keys")
    if n_nonkeys < 1:
        raise ValueError("no training non-keys")

    rng = np.random.Generator(np.random.PCG64(batch_seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.0)
    labels = torch.cat(
        [torch.ones(cfg.batch_keys, dtype=torch.float32),
         torch.zeros(cfg.batch_nonkeys, dtype=torch.float32)]
    )
    model.train()
    records = []
    loss_sum = accuracy_sum = 0.0
    since = 0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        ik = rng.integers(0, n_keys, size=cfg.batch_keys)
        inn = rng.integers(0, n_nonkeys, size=cfg.batch_nonkeys)
        batch = [
            torch.from_numpy(np.concatenate([np.asarray(kf[ik]), np.asarray(nf[inn])]))
            for kf, nf in zip(key_features, nonkey_features)
        ]
        optimizer.zero_grad(set_to_none=True)
        logits = model(*batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        lr_used = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        loss_sum += float(loss.detach())
        accuracy_sum += float(((logits.detach() > 0) == (labels > 0.5)).float().mean())
        since += 1
        if step % cfg.log_every == 0 or step == steps:
            records.append((step, loss_sum / since, accuracy_sum / since, lr_used))
            loss_sum = accuracy_sum = 0.0
            since = 0
    wall_s = time.perf_counter() - started
    return TrainLog(
        steps=steps,
        curve=np.array(records, dtype=CURVE_DTYPE),
        wall_s=wall_s,
        seqs_per_s=steps * (cfg.batch_keys + cfg.batch_nonkeys) / wall_s if wall_s > 0 else float("inf"),
    )
