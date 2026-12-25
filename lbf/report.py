"""Metrics table, aggregation, verdict tables and figures.

Rules:

* one CSV row per (dataset, n, seed, model, precision, target), for every
  cell of the grid: cells that were not run or have no feasible threshold
  still have a row with their status; nothing is filtered;
* every plotted point is a CSV row, and every figure is rebuilt from CSV
  files alone;
* aggregation refuses to mix rows with different result-code hashes, and
  combines rows with different ``eval_env`` only under an explicit flag;
* the tables and figures pool rows by (dataset, variant) and never by
  experiment, so rows of two configs, two stored versions of a dataset or
  two split types under one (dataset, variant) are refused as well; a run
  tree that holds several experiments on one dataset is reported one
  experiment at a time (``--experiment`` or ``--config``);
* a dataset generated from the run seed has different data for every seed by
  design: for such a dataset, named by the config or by ``per_seed_data``,
  the rule is one data digest per seed instead of one per dataset.

The verdict, family-selection and break-even rules themselves are in
``lbf.protocol`` (they are part of the result code); this module applies them
to tables.

CSV conventions: UTF-8, comma-separated, a header row with exactly
:data:`COLUMNS` in order, ``\\n`` line ends. An undefined value is the empty
field. Booleans are ``0`` / ``1``. Integers are decimal. Floats are written
with ``repr`` (shortest round-trip form; ``inf``, ``-inf``, ``nan`` as
Python writes them). Targets are written ``a/b``. Text fields are quoted by
the rules of the ``csv`` module when they need it and never hold a line
break.

Figures are static PNG files (matplotlib ``Agg`` backend). Colour carries the
model type (three hues), the marker fill or the line style carries the
precision, and every curve is named in the figure, so no reading depends on
colour alone.
"""

from __future__ import annotations

import csv
import io
import math
import os
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Iterable, Mapping, Sequence

import lbf
from lbf.protocol import CELL_METRICS

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

#: Identity of a row.
ID_COLUMNS = (
    "experiment", "dataset", "variant", "split_type", "n", "seed",
    "model", "model_type", "precision", "family", "eps_target", "label",
)

#: Model, training and pool columns (the same for every target of a model
#: run and precision).
MODEL_COLUMNS = (
    "model_bits", "steps", "key_epochs", "budget_flag",
    "n_keys_total", "n_train", "n_val", "n_test",
    "val_top_group_share", "test_top_group_share",
    "train_seqs_per_s", "train_wall_s", "eval_wall_s",
)

#: Environment and provenance columns.
PROVENANCE_COLUMNS = (
    "train_env", "eval_env", "chunk_invariant", "aten_capability", "cpu_model",
    "config_hash", "code_hash", "code_commit", "data_sha256",
)

#: All columns of the metrics table, in file order.
COLUMNS = ID_COLUMNS + MODEL_COLUMNS + CELL_METRICS + PROVENANCE_COLUMNS

#: Columns that identify a row uniquely.
KEY_COLUMNS = ("experiment", "dataset", "variant", "n", "seed", "model", "precision", "eps_target")

#: Column types of the metrics table. Every column not listed is a float.
TEXT_COLUMNS = (
    "experiment", "dataset", "variant", "split_type", "model", "model_type", "precision",
    "family", "eps_target", "label", "budget_flag",
    "status", "count_status", "cluster_status", "filter_sha256",
    "base_target_sha256", "base_hat_sha256", "selfcheck",
    "train_env", "eval_env", "aten_capability", "cpu_model",
    "config_hash", "code_hash", "code_commit", "data_sha256",
)
INT_COLUMNS = (
    "n", "seed", "model_bits", "steps", "n_keys_total", "n_train", "n_val", "n_test",
    "n_b", "backup_k", "backup_m", "filter_bits", "total_bits",
    "val_fp_model", "val_fp_backup", "test_fp_model", "test_fp_backup", "fp_groups",
    "base_target_k", "base_target_m", "base_target_bits", "base_target_fp_test", "base_target_fp_random",
    "base_hat_k", "base_hat_m", "base_hat_bits", "base_hat_fp_test", "base_hat_fp_random",
    "n_random", "uninserted_n", "uninserted_present", "w_n", "w_present",
)
BOOL_COLUMNS = ("target_attained", "cond_holds", "seed_win", "seed_lose", "chunk_invariant")

BASELINE_BLOOM = "bloom"   # the Bloom filter as built (rho, rho_plus, rho_minus)
BASELINE_FUSE = "fuse"     # the idealised fuse-class line (rho_fuse, ...)
BASELINES = (BASELINE_BLOOM, BASELINE_FUSE)

#: Ratio columns (point, conservative, optimistic) of each baseline.
RATIO_COLUMNS = {
    BASELINE_BLOOM: ("rho", "rho_plus", "rho_minus"),
    BASELINE_FUSE: ("rho_fuse", "rho_fuse_plus", "rho_fuse_minus"),
}
#: How a baseline is named wherever a verdict is stated.
BASELINE_NAMES = {
    BASELINE_BLOOM: "Bloom filter as built",
    BASELINE_FUSE: "fuse-class line (idealised)",
}

CONFIGS_ALL = "all configurations run at the cell"
CONFIGS_COMMON = "configurations present at every key count"

VARIANT_STANDARD = "standard"

# Chart inks (light surface). Three categorical hues, checked as a set for
# separation under colour-vision deficiencies; two of them have low contrast
# against white, which is why every curve also carries a text label.
_SURFACE = "#ffffff"
_INK = "#191919"
_INK_2 = "#666666"
_GRID = "#e7e7e7"
_AXIS = "#c2c2c2"
_TYPE_COLORS = {"gru": "#257de0", "lstm": "#f47230", "ngram": "#00b894"}
_OTHER_COLOR = "#8a8a8a"
_PRECISION_COLORS = {lbf.PRECISION_FLOAT32: "#257de0", lbf.PRECISION_INT8: "#f47230"}
_PRECISION_STYLES = {lbf.PRECISION_FLOAT32: "-", lbf.PRECISION_INT8: "--"}


class AggregationError(lbf.LBFError):
    """Rows that must not be combined were passed to an aggregation."""


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def format_value(value: Any) -> str:
    """One CSV field by the conventions of the module docstring (``None`` is
    the empty field).

    Raises:
        TypeError: a value that is not ``None``, ``bool``, ``int``, ``float``,
            ``str`` or a numpy scalar of those kinds.
        ValueError: a string with a line break.
    """
    import numpy as np

    if value is None:
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        if "\n" in value or "\r" in value:
            raise ValueError(f"a CSV field cannot hold a line break: {value!r}")
        return value
    raise TypeError(f"cannot write a {type(value).__name__} to a CSV field")


def csv_text(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """A CSV table as text: ``header``, then one line per row with every
    field passed through :func:`format_value`; ``\\n`` line ends."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(list(header))
    for row in rows:
        writer.writerow([format_value(value) for value in row])
    return buffer.getvalue()


def _write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write a metrics CSV (temporary name, then rename).

    Every row must have exactly the keys of :data:`COLUMNS`.

    Returns:
        The number of rows written.

    Raises:
        ValueError: a row with a missing or unknown key, or two rows with the
            same :data:`KEY_COLUMNS`.
    """
    expected = set(COLUMNS)
    seen: set[tuple[str, ...]] = set()
    table = []
    for row in rows:
        keys = set(row)
        if keys != expected:
            missing = sorted(expected - keys)
            unknown = sorted(keys - expected)
            raise ValueError(f"a metrics row has missing keys {missing} or unknown keys {unknown}")
        key = tuple(format_value(row[name]) for name in KEY_COLUMNS)
        if key in seen:
            raise ValueError(f"two metrics rows share the key {key}")
        seen.add(key)
        table.append([row[name] for name in COLUMNS])
    _write_text_atomic(Path(path), csv_text(COLUMNS, table))
    return len(table)


def _typed_frame(records: list[list[str]]) -> "pd.DataFrame":
    import numpy as np
    import pandas as pd

    raw = pd.DataFrame(records, columns=list(COLUMNS), dtype=object)
    typed: dict[str, Any] = {}
    for name in COLUMNS:
        column = raw[name]
        if name in TEXT_COLUMNS:
            typed[name] = column.astype(object)
        elif name in INT_COLUMNS:
            typed[name] = pd.array([None if v == "" else int(v) for v in column], dtype="Int64")
        elif name in BOOL_COLUMNS:
            for v in column:
                if v not in ("", "0", "1"):
                    raise lbf.FormatError(f"column {name}: {v!r} is not a boolean field")
            typed[name] = pd.array([None if v == "" else v == "1" for v in column], dtype="boolean")
        else:
            typed[name] = np.array([np.nan if v == "" else float(v) for v in column], dtype=np.float64)
    return pd.DataFrame(typed, columns=list(COLUMNS))


def read_rows(paths: Path | Sequence[Path]) -> "pd.DataFrame":
    """Read one or more metrics CSVs into one DataFrame with typed columns.
    Row order is file order.

    Integer columns have the nullable dtype ``Int64`` and boolean columns
    ``boolean`` (an empty field is a missing value); float columns are
    ``float64`` (an empty field is NaN); text columns hold Python strings (an
    empty field is the empty string).

    Raises:
        lbf.FormatError: a header different from :data:`COLUMNS`, a line with
            another number of fields, or a field that is not of its column's
            type.
        AggregationError: duplicate :data:`KEY_COLUMNS` across the files.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [Path(paths)]
    records: list[list[str]] = []
    seen: dict[tuple[str, ...], Path] = {}
    key_index = [COLUMNS.index(name) for name in KEY_COLUMNS]
    for path in paths:
        path = Path(path)
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None or tuple(header) != COLUMNS:
                raise lbf.FormatError(f"{path}: the header is not the metrics header")
            for fields in reader:
                if len(fields) != len(COLUMNS):
                    raise lbf.FormatError(f"{path}: a line with {len(fields)} fields, expected {len(COLUMNS)}")
                key = tuple(fields[i] for i in key_index)
                if key in seen:
                    raise AggregationError(f"the row {key} is in {seen[key]} and in {path}")
                seen[key] = path
                records.append(fields)
    try:
        return _typed_frame(records)
    except ValueError as error:
        raise lbf.FormatError(f"a metrics field is not of its column's type: {error}") from error


def _rows_files(runs_dir: Path) -> list[Path]:
    found = []
    for directory, subdirs, files in os.walk(runs_dir):
        subdirs[:] = sorted(d for d in subdirs if d != "superseded" and not d.startswith("."))
        if "rows.csv" in files:
            found.append(Path(directory) / "rows.csv")
    return sorted(found)


def collect(runs_dir: Path) -> "pd.DataFrame":
    """``read_rows`` of every ``rows.csv`` under ``runs_dir`` (found by a
    sorted recursive walk; ``superseded`` directories are skipped)."""
    return read_rows(_rows_files(Path(runs_dir)))


def env_pair_counts(df: "pd.DataFrame") -> "pd.DataFrame":
    """Row count per (``train_env``, ``eval_env``) pair."""
    counts = df.groupby(["train_env", "eval_env"], sort=True).size()
    return counts.rename("rows").reset_index()


def check_combinable(
    df: "pd.DataFrame", allow_mixed_eval_env: bool = False, per_seed_data: Collection[str] = (),
) -> None:
    """Refuse rows that must not be aggregated together.

    The tables and figures form their cells from (dataset, variant, n,
    target, ...) and take the seeds of a cell from whatever rows carry these
    values, so rows that agree in them must come from one experiment on one
    version of the data.

    Args:
        per_seed_data: names of datasets that are generated from the run seed
            (``lbf.data.dataset_is_seed_dependent``: every seed has its own
            data by design). For these the rule is one ``data_sha256`` per
            (dataset, seed) instead of one per dataset. :func:`build` takes
            the names from the config; a caller that passes none gets the
            strict rule.

    Raises:
        AggregationError: more than one ``code_hash``; more than one
            ``data_sha256`` under one dataset name (under one dataset name
            and seed for a dataset in ``per_seed_data``); more than one
            ``config_hash`` (two experiments, or two versions of one
            experiment's config) or more than one ``split_type`` under one
            (dataset, variant); or more than one ``eval_env`` without
            ``allow_mixed_eval_env``. There is no flag for the first four:
            select the rows of one experiment instead
            (:func:`select_experiment`).
    """
    hashes = sorted(set(df["code_hash"]))
    if len(hashes) > 1:
        short = ", ".join(h[:12] for h in hashes)
        raise AggregationError(f"rows of {len(hashes)} different result-code hashes are not combined ({short})")
    per_seed_data = set(per_seed_data)
    for dataset, part in df.groupby("dataset", sort=True):
        if dataset in per_seed_data:
            for seed, of_seed in part.groupby("seed", sort=True):
                digests = sorted(set(of_seed["data_sha256"]))
                if len(digests) > 1:
                    raise AggregationError(
                        f"dataset {dataset!r}, seed {int(seed)}: rows of {len(digests)} different data digests "
                        f"are not combined ({', '.join(d[:12] for d in digests)})"
                    )
            continue
        digests = sorted(set(part["data_sha256"]))
        if len(digests) > 1:
            raise AggregationError(
                f"dataset {dataset!r}: rows of {len(digests)} different data digests are not combined "
                f"({', '.join(d[:12] for d in digests)})"
            )
    for (dataset, variant), part in df.groupby(["dataset", "variant"], sort=True):
        configs = sorted(set(part["config_hash"]))
        if len(configs) > 1:
            experiments = ", ".join(sorted(set(part["experiment"])))
            raise AggregationError(
                f"dataset {dataset!r}, variant {variant!r}: rows of {len(configs)} different configs are not "
                f"combined (experiments: {experiments}; config hashes: {', '.join(c[:12] for c in configs)}); "
                "report one experiment at a time"
            )
        splits = sorted(set(part["split_type"]))
        if len(splits) > 1:
            raise AggregationError(
                f"dataset {dataset!r}, variant {variant!r}: rows of {len(splits)} split types are not combined "
                f"({', '.join(splits)})"
            )
    environments = sorted(set(df["eval_env"]))
    if len(environments) > 1 and not allow_mixed_eval_env:
        raise AggregationError(
            f"rows of {len(environments)} evaluation environments ({', '.join(environments)}) are combined "
            "only under the explicit flag"
        )


def select_experiment(df: "pd.DataFrame", experiment: str) -> "pd.DataFrame":
    """The rows of one experiment (the ``experiment`` column equals the
    config name), in their order.

    Raises:
        AggregationError: no such row.
    """
    part = df[df["experiment"] == experiment]
    if part.empty:
        names = ", ".join(sorted(set(df["experiment"]))) or "none"
        raise AggregationError(f"no row of experiment {experiment!r} (experiments present: {names})")
    return part.reset_index(drop=True)


def expected_cell_keys(config: Mapping[str, Any], n_keys_total: int) -> set[tuple[int, int, str, str, str]]:
    """The grid cells of a config as ``(n, seed, model, precision, target)``
    with the key count ``"all"`` resolved to ``n_keys_total``."""
    from lbf import protocol, run

    targets = [protocol.format_target(protocol.parse_target(text)) for text in config["targets"]]
    keys = set()
    for model_run in run.enumerate_model_runs(config):
        n = int(n_keys_total) if model_run.n == "all" else int(model_run.n)
        for precision in model_run.model.precisions:
            for target in targets:
                keys.add((n, int(model_run.seed), model_run.model.name, precision, target))
    return keys


def check_against_config(df: "pd.DataFrame", config: Mapping[str, Any]) -> None:
    """Require that ``df`` is the complete row set of one config, and of
    nothing else: every row carries the config's name, hash, dataset name and
    variant, and the rows are exactly the config's grid cells
    (:func:`expected_cell_keys`), each once.

    Raises:
        AggregationError: naming what differs.
    """
    from lbf import run

    name, cfg_hash = config["name"], run.config_hash(config)
    for column, wanted in (
        ("experiment", name), ("config_hash", cfg_hash),
        ("dataset", config["dataset"]["name"]), ("variant", config["variant"]),
    ):
        found = sorted(set(df[column]))
        if found != [wanted]:
            shown = ", ".join(value[:12] if column == "config_hash" else value for value in found) or "none"
            raise AggregationError(
                f"experiment {name!r}: the rows carry {column} {shown}, the config has "
                f"{wanted[:12] if column == 'config_hash' else wanted}"
            )
    totals = sorted({int(v) for v in df["n_keys_total"]})
    if len(totals) != 1:
        raise AggregationError(f"experiment {name!r}: the rows name {len(totals)} key-population sizes ({totals})")
    expected = expected_cell_keys(config, totals[0])
    found_keys = [
        (int(r.n), int(r.seed), r.model, r.precision, r.eps_target) for r in df.itertuples(index=False)
    ]
    missing, extra = expected - set(found_keys), set(found_keys) - expected
    if missing or extra or len(found_keys) != len(expected):
        example = sorted(missing)[:1] or sorted(extra)[:1]
        raise AggregationError(
            f"experiment {name!r}: {len(found_keys)} rows for {len(expected)} grid cells "
            f"({len(missing)} cells without a row, {len(extra)} rows outside the grid"
            + (f"; for example {example[0]}" if example else "") + ")"
        )


def expected_cells(config: Mapping[str, Any], n_keys_total: int | None = None) -> int:
    """Number of grid cells of a config: the number of rows its metrics table
    must have (model runs x precisions x targets).

    Args:
        n_keys_total: size of the key population; when given, a key count
            above it is an error.

    Raises:
        ValueError: a key count above ``n_keys_total``.
    """
    from lbf import run

    cells = 0
    for model_run in run.enumerate_model_runs(config):
        if n_keys_total is not None and model_run.n != "all" and model_run.n > n_keys_total:
            raise ValueError(f"the key count {model_run.n} exceeds the {n_keys_total} keys of the dataset")
        cells += len(model_run.model.precisions) * len(config["targets"])
    return cells


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _check_baseline(baseline: str) -> tuple[str, str, str]:
    if baseline not in BASELINES:
        raise ValueError(f"unknown baseline {baseline!r}; expected one of {BASELINES}")
    return RATIO_COLUMNS[baseline]


def _target_value(text: str) -> Fraction:
    from lbf import protocol

    return protocol.parse_target(text)


def _number(value: Any) -> float | None:
    """A cell of a float or nullable column as a Python float, ``None`` if
    missing."""
    import pandas as pd

    if value is None or value is pd.NA:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def _assessable(row: Any) -> bool:
    from lbf import protocol

    return (
        row.status == protocol.STATUS_OK
        and row.count_status == protocol.COUNT_REPORTABLE
        and row.cluster_status == protocol.CLUSTER_OK
    )


def _n_star(row: Any, baseline: str) -> float | None:
    """Structural break-even of a row against a baseline: the ``n_star``
    column for the built Bloom filter; for the fuse-class line the same
    formula with the reference costing of both sides."""
    from lbf import bloom, protocol

    if baseline == BASELINE_BLOOM:
        return _number(row.n_star)
    eps_hat, total_c = _number(row.eps_hat), _number(row.total_bits_fuse)
    if eps_hat is None or total_c is None or not 0.0 < eps_hat < 1.0:
        return None
    n = int(row.n)
    return protocol.structural_break_even(
        int(row.model_bits), total_c, bloom.reference_bits(n, eps_hat, bloom.C_FUSE), n
    )


def _ratio_summary(rows: Sequence[Any], baseline: str) -> dict[str, Any]:
    """Across-seed summary and verdict of one cell from its per-seed rows
    (the rows of one configuration, or each seed's selected configuration)."""
    import numpy as np

    from lbf import protocol, stats

    point, plus, minus = RATIO_COLUMNS[baseline]
    ok_rows = [row for row in rows if row.status == protocol.STATUS_OK]
    rho = [_number(getattr(row, point)) for row in rows]
    defined = [value for value in rho if value is not None]
    summary: dict[str, Any] = {
        "n_seeds": len(rows),
        "seeds": " ".join(str(int(row.seed)) for row in rows),
        "status": " ".join(sorted({row.status for row in rows})),
        "count_status": protocol.worst_count_status([row.count_status for row in rows]),
        "cluster_status": (
            protocol.worst_cluster_status([row.cluster_status for row in ok_rows]) if ok_rows else None
        ),
        "rho_mean": float(np.mean(defined)) if defined else None,
        "rho_min": min(defined) if defined else None,
        "rho_max": max(defined) if defined else None,
        "rho_geo_mean": None, "rho_log_lo": None, "rho_log_hi": None,
    }
    if defined and len(defined) == len(rows) and all(value > 0.0 for value in defined):
        mean, lo, hi = stats.mean_log_interval(defined)
        summary["rho_geo_mean"] = mean
        summary["rho_log_lo"] = None if math.isnan(lo) else lo
        summary["rho_log_hi"] = None if math.isnan(hi) else hi
    plus_values = [_number(getattr(row, plus)) for row in rows]
    minus_values = [_number(getattr(row, minus)) for row in rows]
    summary["rho_plus_max"] = max((v for v in plus_values if v is not None), default=None)
    summary["rho_minus_min"] = min((v for v in minus_values if v is not None), default=None)
    budget_limited = any(row.budget_flag != "" for row in rows)
    summary["budget_limited"] = budget_limited
    summary["verdict"] = protocol.verdict(
        plus_values, minus_values, [_assessable(row) for row in rows], budget_limited
    )
    summary["baseline"] = BASELINE_NAMES[baseline]
    summary["verdict_seeds"] = f"{len(rows)} seeds"

    eps = [_number(row.eps_hat) for row in ok_rows]
    eps = [value for value in eps if value is not None]
    summary["eps_hat_mean"] = float(np.mean(eps)) if eps else None
    summary["eps_hat_min"] = min(eps) if eps else None
    summary["eps_hat_max"] = max(eps) if eps else None
    bits = [int(row.total_bits) for row in ok_rows]
    summary["total_bits_mean"] = float(np.mean(bits)) if bits else None
    stars = [_n_star(row, baseline) for row in ok_rows]
    stars = [value for value in stars if value is not None]
    summary["n_star_median"] = float(np.median(stars)) if stars else None
    summary["n_star_min"] = min(stars) if stars else None
    summary["n_star_max"] = max(stars) if stars else None
    return summary


_SUMMARY_COLUMNS = (
    "baseline", "n_seeds", "seeds", "status", "count_status", "cluster_status",
    "rho_mean", "rho_min", "rho_max", "rho_geo_mean", "rho_log_lo", "rho_log_hi",
    "rho_plus_max", "rho_minus_min", "budget_limited", "verdict", "verdict_seeds",
    "eps_hat_mean", "eps_hat_min", "eps_hat_max", "total_bits_mean",
    "n_star_median", "n_star_min", "n_star_max",
)
CONFIG_TABLE_COLUMNS = (
    "dataset", "variant", "n", "eps_target", "model", "model_type", "precision", "family", "model_bits",
) + _SUMMARY_COLUMNS
FAMILY_TABLE_COLUMNS = (
    "dataset", "variant", "n", "eps_target", "family", "config_set", "selected",
) + _SUMMARY_COLUMNS
BREAK_EVEN_COLUMNS = (
    "dataset", "variant", "family", "eps_target", "baseline", "config_set", "verdict_seeds",
    "key_counts", "pattern", "monotone", "lower", "upper", "lower_n", "upper_n", "unresolved",
    "n_star_at_lower_median", "n_star_at_lower_min", "n_star_at_lower_max",
    "n_star_at_upper_median", "n_star_at_upper_min", "n_star_at_upper_max", "note",
)


def _frame(records: list[dict[str, Any]], columns: Sequence[str]) -> "pd.DataFrame":
    import pandas as pd

    # Object columns, so that an undefined value stays ``None`` and an integer
    # stays an integer beside it.
    rows = [[record.get(name) for name in columns] for record in records]
    return pd.DataFrame(rows, columns=list(columns), dtype=object)


def _sorted_rows(group: "pd.DataFrame") -> list[Any]:
    return list(group.sort_values("seed", kind="stable").itertuples(index=False))


def _cells(df: "pd.DataFrame", by: Sequence[str]) -> list[tuple[tuple[Any, ...], "pd.DataFrame"]]:
    """Groups of ``df`` by the columns ``by``, ordered by dataset, variant, n
    ascending, target descending (largest FPR first), then the other keys."""
    groups = []
    for key, group in df.groupby(list(by), sort=False):
        groups.append((key if isinstance(key, tuple) else (key,), group))
    position = {name: i for i, name in enumerate(by)}

    def order(item: tuple[tuple[Any, ...], Any]) -> tuple[Any, ...]:
        key = item[0]
        parts: list[Any] = []
        for name in ("dataset", "variant", "n"):
            if name in position:
                parts.append(key[position[name]])
        if "eps_target" in position:
            parts.append(-_target_value(key[position["eps_target"]]))
        parts.extend(str(key[position[name]]) for name in by if name not in ("dataset", "variant", "n", "eps_target"))
        return tuple(parts)

    return sorted(groups, key=order)


def config_table(
    df: "pd.DataFrame", baseline: str = BASELINE_BLOOM, per_seed_data: Collection[str] = (),
) -> "pd.DataFrame":
    """Per-configuration table: one row per (dataset, variant, n, target,
    model, precision) with the across-seed summary (mean and range of the
    ratio, the t-interval on its mean log, worst count and cluster status)
    and the verdict of ``lbf.protocol.verdict`` against the named baseline.
    Columns: :data:`CONFIG_TABLE_COLUMNS`.

    Args:
        per_seed_data: as :func:`check_combinable` (the same in every table
            and figure function of this module).

    Raises:
        ValueError: unknown baseline.
        AggregationError: more than one result-code hash.
    """
    _check_baseline(baseline)
    check_combinable(df, allow_mixed_eval_env=True, per_seed_data=per_seed_data)
    records = []
    for key, group in _cells(df, ("dataset", "variant", "n", "eps_target", "model", "precision")):
        rows = _sorted_rows(group)
        record = dict(zip(("dataset", "variant", "n", "eps_target", "model", "precision"), key))
        record["n"] = int(record["n"])
        record.update(model_type=rows[0].model_type, family=rows[0].family, model_bits=int(rows[0].model_bits))
        record.update(_ratio_summary(rows, baseline))
        records.append(record)
    return _frame(records, CONFIG_TABLE_COLUMNS)


def _common_configs(df: "pd.DataFrame") -> dict[tuple[str, str, str], set[str]]:
    """(dataset, variant, family) -> the model names with rows at every key
    count of that (dataset, variant)."""
    common: dict[tuple[str, str, str], set[str]] = {}
    families = df[df["family"] != ""]
    for (dataset, variant), part in df.groupby(["dataset", "variant"], sort=False):
        key_counts = {int(n) for n in part["n"]}
        family_part = families[(families["dataset"] == dataset) & (families["variant"] == variant)]
        for family, rows in family_part.groupby("family", sort=False):
            present: dict[str, set[int]] = {}
            for model, n in zip(rows["model"], rows["n"]):
                present.setdefault(model, set()).add(int(n))
            common[(dataset, variant, family)] = {m for m, ns in present.items() if ns == key_counts}
    return common


def _family_cells(
    df: "pd.DataFrame", baseline: str, common_configs_only: bool, per_seed_data: Collection[str] = (),
) -> list[dict[str, Any]]:
    """One record per (dataset, variant, n, target, family): the table columns
    plus, under ``"_rows"``, each seed's selected row (``None`` for a seed
    with no configuration of status ok)."""
    from lbf import protocol

    _check_baseline(baseline)
    check_combinable(df, allow_mixed_eval_env=True, per_seed_data=per_seed_data)
    families = df[df["family"] != ""]
    common = _common_configs(df) if common_configs_only else None
    records = []
    for key, group in _cells(families, ("dataset", "variant", "n", "eps_target", "family")):
        dataset, variant, n, target, family = key
        if common is not None:
            group = group[group["model"].isin(sorted(common[(dataset, variant, family)]))]
            if group.empty:
                continue
        selected_rows = []
        selected_names = []
        for seed, seed_rows in group.groupby("seed", sort=True):
            candidates = {
                row.model: (int(row.total_bits), int(row.model_bits))
                for row in seed_rows.itertuples(index=False)
                if row.status == protocol.STATUS_OK
            }
            if candidates:
                name = protocol.select_family_config(candidates)
                chosen = next(row for row in seed_rows.itertuples(index=False) if row.model == name)
            else:
                # No configuration of the family is usable in this seed: the
                # seed is carried by its first row, which is not assessable.
                chosen = next(iter(seed_rows.sort_values("model", kind="stable").itertuples(index=False)))
                name = "-"
            selected_rows.append(chosen)
            selected_names.append(f"{int(seed)}:{name}")
        record = {
            "dataset": dataset, "variant": variant, "n": int(n), "eps_target": target, "family": family,
            "config_set": CONFIGS_COMMON if common_configs_only else CONFIGS_ALL,
            "selected": " ".join(selected_names),
        }
        record.update(_ratio_summary(selected_rows, baseline))
        record["_rows"] = selected_rows
        records.append(record)
    return records


def family_table(
    df: "pd.DataFrame",
    baseline: str = BASELINE_BLOOM,
    common_configs_only: bool = False,
    per_seed_data: Collection[str] = (),
) -> "pd.DataFrame":
    """Per-family table: for each (dataset, variant, n, target, seed) the
    family's configuration chosen by ``lbf.protocol.select_family_config`` on
    validation-side T among its configurations of status ok, then the verdict
    over seeds with each seed's selected configuration. A seed in which no
    configuration of the family has status ok makes the cell "not assessed".
    Columns: :data:`FAMILY_TABLE_COLUMNS`.

    Args:
        common_configs_only: select only among the configurations present at
            every key count of the dataset (the set the break-even tables
            use); the column ``config_set`` states which set was used.
    """
    records = _family_cells(df, baseline, common_configs_only, per_seed_data)
    return _frame(records, FAMILY_TABLE_COLUMNS)


def _n_star_range(rows: Sequence[Any], baseline: str) -> tuple[float, float, float] | None:
    import numpy as np

    from lbf import protocol

    stars = [_n_star(row, baseline) for row in rows if row.status == protocol.STATUS_OK]
    stars = [value for value in stars if value is not None]
    if not stars:
        return None
    return float(np.median(stars)), min(stars), max(stars)


def break_even_table(
    df: "pd.DataFrame", baseline: str = BASELINE_BLOOM, per_seed_data: Collection[str] = (),
) -> "pd.DataFrame":
    """Break-even table: one row per (dataset, variant, family, target) for
    families run at three or more key counts, from ``lbf.protocol.break_even``
    on the family verdicts (configurations present at every key count), with
    the structural estimate n* (median and range over seeds) at the
    bracketing grid cells and a note when that range lies outside the
    bracket or extends beyond it. Columns: :data:`BREAK_EVEN_COLUMNS`.

    With an open end the estimate is given at the single cell that exists.
    """
    from lbf import protocol

    cells = _family_cells(df, baseline, common_configs_only=True, per_seed_data=per_seed_data)
    sweeps: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for cell in cells:
        sweeps.setdefault((cell["dataset"], cell["variant"], cell["family"], cell["eps_target"]), []).append(cell)
    records = []
    for (dataset, variant, family, target), sweep in sweeps.items():
        sweep = sorted(sweep, key=lambda cell: cell["n"])
        if len(sweep) < 3:
            continue
        ns = [cell["n"] for cell in sweep]
        result = protocol.break_even(ns, [cell["verdict"] for cell in sweep])
        record: dict[str, Any] = {
            "dataset": dataset, "variant": variant, "family": family, "eps_target": target,
            "baseline": BASELINE_NAMES[baseline], "config_set": CONFIGS_COMMON,
            "verdict_seeds": " ".join(sorted({cell["verdict_seeds"] for cell in sweep})),
            "key_counts": " ".join(str(n) for n in ns),
            "pattern": result.pattern, "monotone": result.monotone,
            "lower": result.lower, "upper": result.upper,
            "lower_n": result.lower_n, "upper_n": result.upper_n,
            "unresolved": " ".join(str(n) for n in result.unresolved),
        }
        notes = []
        low = -math.inf if result.lower_n is None else float(result.lower_n)
        high = math.inf if result.upper_n is None else float(result.upper_n)
        for end, grid_n in (("lower", result.lower_n), ("upper", result.upper_n)):
            estimate = None
            if result.monotone and grid_n is not None:
                cell = next(cell for cell in sweep if cell["n"] == grid_n)
                estimate = _n_star_range(cell["_rows"], baseline)
            for i, part in enumerate(("median", "min", "max")):
                record[f"n_star_at_{end}_{part}"] = None if estimate is None else estimate[i]
            if estimate is None:
                continue
            _, star_min, star_max = estimate
            if star_max < low or star_min > high:
                notes.append(f"n* range at n = {grid_n} lies outside the bracket")
            elif star_min < low or star_max > high:
                notes.append(f"n* range at n = {grid_n} extends beyond the bracket")
        record["note"] = "; ".join(notes)
        records.append(record)
    return _frame(records, BREAK_EVEN_COLUMNS)


def frame_csv(frame: "pd.DataFrame") -> str:
    """A table as CSV text by the conventions of the module docstring
    (missing values are empty fields)."""
    import pandas as pd

    def cell(value: Any) -> Any:
        if value is None or value is pd.NA:
            return None
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    return csv_text(
        list(frame.columns),
        ([cell(value) for value in row] for row in frame.itertuples(index=False, name=None)),
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


_RC = {
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": _INK,
    "axes.edgecolor": _AXIS, "axes.labelcolor": _INK_2, "axes.titlesize": 10,
    "axes.titlecolor": _INK, "axes.linewidth": 0.8, "axes.facecolor": _SURFACE,
    "figure.facecolor": _SURFACE, "savefig.facecolor": _SURFACE,
    "xtick.color": _INK_2, "ytick.color": _INK_2, "grid.color": _GRID, "grid.linewidth": 0.6,
    "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2.0,
    "svg.hashsalt": "lbf", "path.simplify": False,
}


def _save(figure: Any, path: Path) -> None:
    plt = _pyplot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.png")
    try:
        figure.savefig(tmp, format="png", dpi=150, metadata={"Software": None})
        os.replace(tmp, path)
    finally:
        plt.close(figure)
        if tmp.exists():
            tmp.unlink()


def _variant_rows(df: "pd.DataFrame", dataset: str, variant: str) -> "pd.DataFrame":
    return df[(df["dataset"] == dataset) & (df["variant"] == variant)]


def _type_color(model_type: str) -> str:
    return _TYPE_COLORS.get(model_type, _OTHER_COLOR)


def _spread(positions: Sequence[float], gap: float) -> list[float]:
    """Positions in ascending order moved apart so that neighbours are at
    least ``gap`` apart, keeping their order and their mean."""
    out = list(positions)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    if out:
        shift = (sum(out) - sum(positions)) / len(out)
        out = [value - shift for value in out]
    return out


def figure_pareto(
    df: "pd.DataFrame", path: Path, dataset: str, n: int, variant: str = VARIANT_STANDARD,
    per_seed_data: Collection[str] = (),
) -> dict[str, int]:
    """Total bits against held-out FPR for one (dataset, n): every model and
    precision, the Bloom filter as built, and the analytic reference lines
    with the fuse-class line marked idealised. Written as PNG (matplotlib
    ``Agg`` backend).

    Every marker is one CSV row: a learned filter at (``eps_hat``,
    ``total_bits``) with its reported interval as a horizontal bar, joined
    across the targets of the same model, precision and seed; a built
    baseline at its FPR measured on the test non-keys and its file bits.
    Rows without a built filter (status other than ok) have no marker and
    are counted in the caption, and so are the built baselines without a
    marker (no false positive on the test pool: the rate axis is
    logarithmic). The reference lines are functions of n and the FPR alone.

    Returns:
        The counts stated in the caption: ``cells``,
        ``cells_without_marker``, ``baselines`` (distinct built baseline
        filters) and ``baselines_without_marker``.

    Raises:
        ValueError: no row for the (dataset, variant, n).
    """
    import numpy as np

    from lbf import bloom, protocol

    part = _variant_rows(df, dataset, variant)
    part = part[part["n"] == int(n)]
    if part.empty:
        raise ValueError(f"no rows for dataset {dataset!r}, variant {variant!r}, n = {n}")
    check_combinable(part, allow_mixed_eval_env=True, per_seed_data=per_seed_data)
    ok = part[part["status"] == protocol.STATUS_OK]
    n = int(n)

    plt = _pyplot()
    with plt.rc_context(_RC):
        figure, axes = plt.subplots(figsize=(8.0, 6.6), constrained_layout=True)
        positive = []

        base_x: list[float] = []
        base_y: list[float] = []
        seen_baselines = set()
        base_unmarked = 0
        for row in part.itertuples(index=False):
            for prefix in ("base_target", "base_hat"):
                bits, fp, sha = getattr(row, f"{prefix}_bits"), getattr(row, f"{prefix}_fp_test"), getattr(row, f"{prefix}_sha256")
                if _number(bits) is None or _number(fp) is None or sha in seen_baselines:
                    continue
                seen_baselines.add(sha)
                if int(fp) > 0:
                    base_x.append(int(fp) / int(row.n_test))
                    base_y.append(int(bits))
                else:
                    base_unmarked += 1
        if base_x:
            axes.scatter(
                base_x, base_y, marker="x", s=34, linewidths=1.3, color=_INK, zorder=3,
                label="Bloom filter as built (measured FPR)",
            )
            positive.extend(base_x)

        labelled = []
        for (model, precision), rows in ok.groupby(["model", "precision"], sort=True):
            color = _type_color(rows["model_type"].iloc[0])
            filled = precision == lbf.PRECISION_FLOAT32
            anchor = None
            for _, seed_rows in rows.groupby("seed", sort=True):
                seed_rows = seed_rows[seed_rows["eps_hat"] > 0].sort_values("eps_hat", kind="stable")
                if seed_rows.empty:
                    continue
                x = seed_rows["eps_hat"].to_numpy(dtype=float)
                y = seed_rows["total_bits"].to_numpy(dtype=float)
                lo = np.maximum(seed_rows["eps_lo"].to_numpy(dtype=float), x * 1e-3)
                hi = seed_rows["eps_hi"].to_numpy(dtype=float)
                axes.errorbar(
                    x, y, xerr=[np.clip(x - lo, 0, None), np.clip(hi - x, 0, None)],
                    fmt="none", ecolor=color, elinewidth=0.7, alpha=0.55, zorder=2,
                )
                axes.plot(
                    x, y, linestyle=_PRECISION_STYLES[precision], linewidth=1.0, color=color, alpha=0.8,
                    marker="o", markersize=5.5, markerfacecolor=color if filled else _SURFACE,
                    markeredgecolor=color, markeredgewidth=1.3, zorder=4,
                )
                positive.extend(x.tolist())
                positive.append(float(lo[0]))
                if anchor is None:
                    anchor = (float(x[0]), float(y[0]), float(lo[0]))
            if anchor is not None:
                labelled.append((anchor, f"{model} {'f32' if filled else 'i8'}"))

        if positive:
            lo, hi = min(positive) / 2.5, min(max(positive) * 2.0, 0.999)
        else:
            lo, hi = 1e-3, 0.1
        grid = np.geomspace(lo, hi, 200)
        axes.plot(
            grid, [bloom.charged_bits(n, float(e)) for e in grid], color=_INK_2, linewidth=1.2,
            label="Bloom filter, analytic file size F(n, FPR)", zorder=1,
        )
        axes.plot(
            grid, [bloom.reference_bits(n, float(e), bloom.C_FUSE) for e in grid], color=_INK_2,
            linewidth=1.2, linestyle=(0, (5, 3)), label="fuse-class line, 1.125 n log2(1/FPR) (idealised)", zorder=1,
        )
        axes.plot(
            grid, [bloom.reference_bits(n, float(e), bloom.C_INFO) for e in grid], color=_INK_2,
            linewidth=1.2, linestyle=(0, (1, 2)), label="information bound, n log2(1/FPR)", zorder=1,
        )

        handles, labels = axes.get_legend_handles_labels()
        from matplotlib.lines import Line2D

        for model_type in sorted(set(ok["model_type"])):
            handles.append(Line2D([], [], color=_type_color(model_type), marker="o", linestyle="none", markersize=6))
            labels.append(f"learned filter, {model_type} model")
        if not ok.empty:
            handles.append(Line2D([], [], color=_INK_2, marker="o", linestyle="-", linewidth=1.0, markersize=6))
            labels.append("float32 weights: filled marker, solid")
            handles.append(Line2D(
                [], [], color=_INK_2, marker="o", linestyle="--", linewidth=1.0, markersize=6,
                markerfacecolor=_SURFACE,
            ))
            labels.append("int8 weights: open marker, dashed")
        figure.legend(handles, labels, loc="outside lower center", ncols=2)

        axes.set_xscale("log")
        axes.set_yscale("log")
        # Direct labels: one per model and precision, left of the interval bar
        # of its tightest cell. Labels of close points are moved apart along
        # the size axis and joined to their point by a thin line.
        low, high = axes.get_ylim()
        gap = (math.log(high) - math.log(low)) * 0.035
        labelled.sort(key=lambda item: (item[0][1], item[1]))
        places = _spread([math.log(anchor[1]) for anchor, _ in labelled], gap)
        for ((x, y, x_lo), text), place in zip(labelled, places):
            moved = abs(place - math.log(y)) > gap / 4
            axes.annotate(
                text, xy=(x, y), xytext=(x_lo / 1.06, math.exp(place)), textcoords="data",
                ha="right", va="center", fontsize=7.5, color=_INK, zorder=5,
                arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": _INK_2, "shrinkA": 1, "shrinkB": 4}
                if moved else None,
            )
        axes.set_xlabel("false-positive rate on held-out test non-keys (bar: reported 95% interval)")
        axes.set_ylabel("total bits (model file + backup filter file)")
        not_plotted = len(part) - len(ok[ok["eps_hat"] > 0])
        figure.suptitle(
            f"Total size against measured FPR: {dataset}, n = {n:,} keys"
            + ("" if variant == VARIANT_STANDARD else f", variant {variant}"),
            x=0.01, ha="left", fontsize=10,
        )
        counts = {
            "cells": len(part), "cells_without_marker": int(not_plotted),
            "baselines": len(seen_baselines), "baselines_without_marker": base_unmarked,
        }
        axes.set_title(_pareto_caption(counts, sorted(set(int(s) for s in part["seed"]))),
                       loc="left", fontsize=7.5, color=_INK_2)
        _save(figure, Path(path))
    return counts


def _pareto_caption(counts: Mapping[str, int], seeds: Sequence[int]) -> str:
    return (
        f"{counts['cells']} cells, {counts['cells_without_marker']} without a marker (no filter built, or no "
        f"false positive on the test pool); {counts['baselines']} built Bloom filters, "
        f"{counts['baselines_without_marker']} without a marker\n(no false positive on the test pool); "
        f"seeds: {' '.join(str(s) for s in seeds)}"
    )


def figure_ratio(
    df: "pd.DataFrame",
    path: Path,
    dataset: str,
    target: str,
    baseline: str = BASELINE_BLOOM,
    variant: str = VARIANT_STANDARD,
    per_seed_data: Collection[str] = (),
) -> dict[str, int]:
    """Ratio to the named baseline against key count for one (dataset,
    target), with break-even brackets and unresolved cells marked.

    One panel per family (configurations present at every key count, each
    seed's selected configuration). A marker is one CSV row: the point ratio
    of a seed, with a bar from its optimistic to its conservative version.
    The thin line joins the geometric means over seeds (the ``rho_geo_mean``
    column of the family table, where every seed has a ratio). The line at 1
    is the baseline. The shaded span is the break-even bracket
    of ``lbf.protocol.break_even``; a key count whose verdict is unresolved
    is marked with an open diamond on the line at 1.

    The ratio axis is logarithmic, so three kinds of row cannot be drawn as
    a point with a two-sided bar. None of them is dropped silently:

    * optimistic ratio 0 (the lower end of the FPR interval is 0): the bar
      runs to the lower edge of the panel and ends in a downward caret;
    * no point ratio (no false positive on the test pool) but a finite
      conservative ratio: an open marker at the conservative ratio with such
      a bar below it;
    * a conservative ratio or a point ratio that is infinite or undefined:
      the bar runs to the upper edge and ends in an upward caret; with no
      finite point the caret alone is drawn at the upper edge.

    Seed rows without a built filter (status other than ok) have no mark.
    The counts of all four kinds are stated under the panels.

    Returns:
        The counts stated in the figure: ``rows`` (selected seed rows),
        ``points`` (rows with a point marker), ``to_zero`` (bars ending at
        the lower edge), ``no_point`` (open markers), ``off_scale`` (bars or
        carets at the upper edge) and ``not_built``.

    Raises:
        ValueError: unknown baseline, or no family row for the (dataset,
            variant, target).
    """
    import numpy as np

    from lbf import protocol

    point, plus, minus = _check_baseline(baseline)
    part = _variant_rows(df, dataset, variant)
    cells = [
        cell for cell in _family_cells(part, baseline, True, per_seed_data) if cell["eps_target"] == target
    ]
    if not cells:
        raise ValueError(f"no family rows for dataset {dataset!r}, variant {variant!r}, target {target}")
    families = sorted({cell["family"] for cell in cells})

    plt = _pyplot()
    with plt.rc_context(_RC):
        columns = min(3, len(families))
        rows_n = math.ceil(len(families) / columns)
        figure, grid = plt.subplots(
            rows_n, columns, figsize=(max(3.6 * columns + 0.8, 8.4), 3.1 * rows_n + 1.7),
            sharex=True, sharey=True, squeeze=False, constrained_layout=True,
        )
        color = _PRECISION_COLORS[lbf.PRECISION_FLOAT32]
        counts = dict.fromkeys(("rows", "points", "to_zero", "no_point", "off_scale", "not_built"), 0)
        # Bars that leave the panel, drawn once the shared ratio axis has its
        # limits: (axes, n, ratio the bar starts from or None).
        to_lower: list[tuple[Any, int, float]] = []
        to_upper: list[tuple[Any, int, float | None]] = []
        open_x: list[int] = []
        open_y: list[float] = []
        for axes, family in zip(grid.flat, families):
            sweep = sorted((cell for cell in cells if cell["family"] == family), key=lambda cell: cell["n"])
            ns = [cell["n"] for cell in sweep]
            mean_x, mean_y = [], []
            for cell in sweep:
                xs, ys, los, his = [], [], [], []
                for row in cell["_rows"]:
                    counts["rows"] += 1
                    if row.status != protocol.STATUS_OK:
                        counts["not_built"] += 1
                        continue
                    value = _number(getattr(row, point))
                    low, high = _number(getattr(row, minus)), _number(getattr(row, plus))
                    has_point = value is not None and math.isfinite(value) and value > 0
                    high_finite = high is not None and math.isfinite(high) and high > 0
                    if has_point:
                        counts["points"] += 1
                        xs.append(cell["n"])
                        ys.append(value)
                        los.append(value - low if low is not None and 0 < low <= value else 0.0)
                        his.append(high - value if high_finite and high >= value else 0.0)
                        if low is None or low <= 0:
                            counts["to_zero"] += 1
                            to_lower.append((axes, cell["n"], value))
                        if not high_finite:
                            counts["off_scale"] += 1
                            to_upper.append((axes, cell["n"], value))
                    elif high_finite:
                        # No point ratio: the row is the interval from 0 to
                        # its conservative ratio.
                        counts["no_point"] += 1
                        counts["to_zero"] += 1
                        open_x.append(cell["n"])
                        open_y.append(high)
                        to_lower.append((axes, cell["n"], high))
                    else:
                        counts["off_scale"] += 1
                        to_upper.append((axes, cell["n"], None))
                if xs:
                    axes.errorbar(
                        xs, ys, yerr=[np.clip(los, 0, None), np.clip(his, 0, None)], fmt="o", color=color,
                        markersize=4.5, markeredgecolor=_SURFACE, markeredgewidth=0.6, elinewidth=0.8,
                        alpha=0.85, zorder=3,
                    )
                if open_x:
                    axes.plot(
                        open_x, open_y, linestyle="none", marker="o", markersize=4.5, markerfacecolor=_SURFACE,
                        markeredgecolor=color, markeredgewidth=1.0, alpha=0.85, zorder=3,
                    )
                    open_x, open_y = [], []
                if cell["rho_geo_mean"] is not None:
                    mean_x.append(cell["n"])
                    mean_y.append(cell["rho_geo_mean"])
            if len(mean_x) > 1:
                axes.plot(mean_x, mean_y, color=color, linewidth=1.2, alpha=0.6, zorder=2)
            axes.axhline(1.0, color=_INK_2, linewidth=1.0, zorder=1)
            title = family
            if len(ns) >= 3:
                result = protocol.break_even(ns, [cell["verdict"] for cell in sweep])
                if result.monotone:
                    title = f"{family}: break-even [{result.lower}, {result.upper}]"
                    if result.lower_n is not None and result.upper_n is not None:
                        axes.axvspan(result.lower_n, result.upper_n, color=_INK_2, alpha=0.10, linewidth=0, zorder=0)
                else:
                    title = f"{family}: non-monotone"
                if result.unresolved:
                    axes.plot(
                        list(result.unresolved), [1.0] * len(result.unresolved), linestyle="none", marker="D",
                        markersize=6, markerfacecolor=_SURFACE, markeredgecolor=_INK, markeredgewidth=1.1, zorder=4,
                    )
            axes.set_title(title, loc="left", fontsize=9)
            axes.set_xscale("log")
            axes.set_yscale("log")
        for axes in grid.flat[len(families):]:
            axes.set_visible(False)
        # The panels share the ratio axis. Fix its limits, then draw the bars
        # that leave the panel up to the edge, each ending in a caret.
        lower, upper = grid.flat[0].get_ylim()
        if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower < upper):
            lower, upper = 0.5, 2.0
        grid.flat[0].set_ylim(lower, upper)
        edge = {"color": color, "linewidth": 0.8, "alpha": 0.85, "zorder": 3}
        caret = {"linestyle": "none", "color": color, "markersize": 6, "alpha": 0.85, "zorder": 4, "clip_on": False}
        for axes, x, start in to_lower:
            axes.plot([x, x], [lower, min(max(start, lower), upper)], **edge)
            axes.plot([x], [lower], marker=7, **caret)                       # caret down, tip on the edge
        for axes, x, start in to_upper:
            if start is not None:
                axes.plot([x, x], [min(max(start, lower), upper), upper], **edge)
            axes.plot([x], [upper], marker=6, **caret)                       # caret up, tip on the edge
        figure.supxlabel(_ratio_caption(counts), color=_INK_2, fontsize=8)
        figure.supylabel("total bits / baseline bits", color=_INK_2, fontsize=9)
        figure.suptitle(
            f"Size ratio to the {BASELINE_NAMES[baseline]} at the measured FPR: {dataset}, target FPR {target}"
            + ("" if variant == VARIANT_STANDARD else f", variant {variant}"),
            fontsize=10,
        )
        _save(figure, Path(path))
    return counts


def _ratio_caption(counts: Mapping[str, int]) -> str:
    """Text under the panels of the ratio figure: how to read it, and how
    many seed rows are drawn in each way (every row is accounted for)."""
    return (
        "number of keys n\n"
        "marker: one seed, bar from its optimistic to its conservative ratio; thin line: geometric mean over "
        "seeds;\nline at 1: the baseline; shaded span: break-even bracket; open diamond: unresolved key count\n"
        f"{counts['rows']} seed rows: {counts['points']} with a point ratio; {counts['to_zero']} bars end in a "
        f"caret at the lower edge (optimistic ratio 0),\n{counts['no_point']} of them from an open marker at the "
        f"conservative ratio (no point ratio: no false positive on the test pool);\n{counts['off_scale']} carets "
        f"at the upper edge (ratio or conservative ratio infinite or undefined); {counts['not_built']} rows "
        "without a built filter (no mark)"
    )


#: Columns of a ``tau_table.<precision>.csv`` written by the runner. Rows with
#: an empty ``target`` are the threshold grid of the ROC log; the others are
#: the candidates of that target.
TAU_TABLE_COLUMNS = (
    "target", "j", "tau", "fp_count", "fp_val", "n_b", "fn",
    "feasible", "backup_fpr", "m", "k", "total_bits",
)


def read_roc(path: Path) -> tuple[list[float], list[float]]:
    """The ROC rows of a tau table: ``(fp_val, fn)`` in file order.

    Raises:
        lbf.FormatError: another header.
    """
    fp, fn = [], []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != TAU_TABLE_COLUMNS:
            raise lbf.FormatError(f"{path}: not a tau table")
        i_target, i_fp, i_fn = (TAU_TABLE_COLUMNS.index(name) for name in ("target", "fp_val", "fn"))
        for fields in reader:
            if fields[i_target] == "":
                fp.append(float(fields[i_fp]))
                fn.append(float(fields[i_fn]))
    return fp, fn


def figure_roc(tau_tables: Mapping[tuple[str, str], Path], path: Path, title: str = "") -> None:
    """Model false-positive rate on validation non-keys against the
    false-negative rate on keys: one panel per model, one curve per
    precision, from the ROC rows of the ``tau_table.*.csv`` files written by
    the runner.

    Args:
        tau_tables: (model name, precision) -> path of its tau table.

    Raises:
        ValueError: an empty mapping or an unknown precision.
    """
    if not tau_tables:
        raise ValueError("no tau table to draw")
    models: dict[str, dict[str, Path]] = {}
    for (model, precision), table in tau_tables.items():
        if precision not in lbf.PRECISIONS:
            raise ValueError(f"unknown precision {precision!r}")
        models.setdefault(model, {})[precision] = Path(table)

    plt = _pyplot()
    with plt.rc_context(_RC):
        columns = min(3, len(models))
        rows_n = math.ceil(len(models) / columns)
        figure, grid = plt.subplots(
            rows_n, columns, figsize=(3.4 * columns + 0.8, 3.0 * rows_n + 1.2),
            sharex=True, sharey=True, squeeze=False, constrained_layout=True,
        )
        for axes, model in zip(grid.flat, sorted(models)):
            for precision in lbf.PRECISIONS:
                if precision not in models[model]:
                    continue
                fp, fn = read_roc(models[model][precision])
                axes.plot(
                    fp, fn, color=_PRECISION_COLORS[precision], linestyle=_PRECISION_STYLES[precision],
                    linewidth=1.8, label=f"{precision} weights",
                )
            axes.set_title(model, loc="left", fontsize=9)
            axes.set_xlim(-0.02, 1.02)
            axes.set_ylim(-0.02, 1.02)
        for axes in grid.flat[len(models):]:
            axes.set_visible(False)
        handles, labels = [], []
        for axes in grid.flat:
            for handle, label in zip(*axes.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
        # The curves fall from the upper left to the lower right, so the
        # upper right corner of a panel is free.
        grid.flat[0].legend(handles, labels, loc="upper right")
        figure.supxlabel("model false-positive rate on validation non-keys", color=_INK_2, fontsize=9)
        figure.supylabel("false-negative rate on keys", color=_INK_2, fontsize=9)
        figure.suptitle(title or "Model operating points over the threshold", fontsize=10)
        _save(figure, Path(path))


# ---------------------------------------------------------------------------
# Build everything
# ---------------------------------------------------------------------------


def _concatenate_rows(files: Sequence[Path], out: Path) -> None:
    """The combined metrics CSV: the lines of every ``rows.csv`` as they are
    on disk, under one header. No field is reformatted."""
    header = csv_text(COLUMNS, [])
    parts = [header]
    for path in files:
        text = Path(path).read_text(encoding="utf-8")
        if not text.startswith(header):
            raise lbf.FormatError(f"{path}: the header is not the metrics header")
        body = text[len(header):]
        if body and not body.endswith("\n"):
            raise lbf.FormatError(f"{path}: the last line is not terminated")
        parts.append(body)
    _write_text_atomic(out, "".join(parts))


def _target_tag(target: str) -> str:
    return target.replace("/", "-")


def _rows_files_of(files: Sequence[Path], experiment: str) -> list[Path]:
    """The ``rows.csv`` files whose rows belong to ``experiment`` (a run
    directory holds the rows of one experiment)."""
    position = COLUMNS.index("experiment")
    chosen = []
    for path in files:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            names = {fields[position] for fields in reader if len(fields) == len(COLUMNS)}
        if names == {experiment}:
            chosen.append(path)
        elif experiment in names:
            raise lbf.FormatError(f"{path}: rows of more than one experiment ({', '.join(sorted(names))})")
    return chosen


def build(
    runs_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    allow_mixed_eval_env: bool = False,
    experiment: str | None = None,
    config: Mapping[str, Any] | None = None,
    per_seed_data: Collection[str] = (),
) -> dict[str, Path]:
    """Regenerate every aggregate from the run directories: the combined
    metrics CSV, the per-configuration, family and break-even tables (both
    baselines) as CSV under ``results_dir``, and the figures under
    ``figures_dir``. Figures are drawn from the CSV files just written (and,
    for the ROC figures, from the tau tables of the run directories), not
    from in-memory data.

    Outputs: ``metrics.csv``; ``env_pairs.csv``; for each baseline
    ``config_table.<baseline>.csv``, ``family_table.<baseline>.csv`` (all
    configurations run at the cell), ``family_table.<baseline>.common.csv``
    (configurations present at every key count) and
    ``break_even.<baseline>.csv``; ``pareto.<dataset>.n<n>.png`` per
    (dataset, n); ``ratio.<dataset>.<a>-<b>.<baseline>.png`` per (dataset,
    target, baseline) of a dataset with two or more key counts and at least
    one family; ``roc.<dataset>.n<n>.seed<seed>.png`` per (dataset, n) for
    the dataset's first seed. Names of a variant other than the standard one
    carry the variant after the dataset.

    Args:
        experiment: use only the rows of this experiment (config name). Needed
            when the run directories hold more than one experiment under one
            (dataset, variant).
        config: a loaded config. Use only the rows of its experiment and
            require them to be exactly its grid under its config hash
            (:func:`check_against_config`). If its dataset is generated from
            the run seed, the dataset's name is added to ``per_seed_data``.
        per_seed_data: as :func:`check_combinable`; needed without a config
            for an experiment on a dataset generated from the run seed.

    Returns:
        Output name -> path.

    Raises:
        AggregationError: as :func:`check_combinable` and
            :func:`check_against_config`; when the run directories hold no
            row (of the experiment); when ``experiment`` and ``config`` name
            different experiments.
        lbf.PathPolicyError: an output directory violates the path policy of
            ``lbf.run.check_output_dir``.
    """
    from lbf import data, run

    per_seed_data = set(per_seed_data)
    if config is not None and data.dataset_is_seed_dependent(config["dataset"]):
        per_seed_data.add(config["dataset"]["name"])
    runs_dir, results_dir, figures_dir = Path(runs_dir), Path(results_dir), Path(figures_dir)
    run.check_output_dir(results_dir, what="results directory")
    run.check_output_dir(figures_dir, what="figures directory")
    if config is not None:
        if experiment is not None and experiment != config["name"]:
            raise AggregationError(
                f"the config is experiment {config['name']!r}, the selection asks for {experiment!r}"
            )
        experiment = config["name"]
    files = _rows_files(runs_dir)
    if not files:
        raise AggregationError(f"{runs_dir}: no rows.csv found")
    if experiment is not None:
        files = _rows_files_of(files, experiment)
        if not files:
            raise AggregationError(f"{runs_dir}: no rows of experiment {experiment!r}")
    df = read_rows(files)
    if config is not None:
        check_against_config(df, config)
    check_combinable(df, allow_mixed_eval_env, per_seed_data)

    outputs: dict[str, Path] = {}
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = results_dir / "metrics.csv"
    _concatenate_rows(files, metrics)
    outputs["metrics.csv"] = metrics
    df = read_rows(metrics)

    def table(name: str, frame: "pd.DataFrame") -> None:
        _write_text_atomic(results_dir / name, frame_csv(frame))
        outputs[name] = results_dir / name

    table("env_pairs.csv", env_pair_counts(df))
    for baseline in BASELINES:
        table(f"config_table.{baseline}.csv", config_table(df, baseline, per_seed_data))
        table(f"family_table.{baseline}.csv", family_table(df, baseline, per_seed_data=per_seed_data))
        table(
            f"family_table.{baseline}.common.csv",
            family_table(df, baseline, common_configs_only=True, per_seed_data=per_seed_data),
        )
        table(f"break_even.{baseline}.csv", break_even_table(df, baseline, per_seed_data))

    for (dataset, variant), part in df.groupby(["dataset", "variant"], sort=True):
        stem = dataset if variant == VARIANT_STANDARD else f"{dataset}.{variant}"
        key_counts = sorted({int(n) for n in part["n"]})
        for n in key_counts:
            name = f"pareto.{stem}.n{n}.png"
            figure_pareto(df, figures_dir / name, dataset, n, variant, per_seed_data)
            outputs[name] = figures_dir / name
        if len(key_counts) >= 2 and (part["family"] != "").any():
            targets = sorted(set(part["eps_target"]), key=_target_value, reverse=True)
            for target in targets:
                for baseline in BASELINES:
                    name = f"ratio.{stem}.{_target_tag(target)}.{baseline}.png"
                    figure_ratio(df, figures_dir / name, dataset, target, baseline, variant, per_seed_data)
                    outputs[name] = figures_dir / name
        seed = min(int(s) for s in part["seed"])
        for n in key_counts:
            tables: dict[tuple[str, str], Path] = {}
            cell = part[(part["n"] == n) & (part["seed"] == seed)]
            for model, precision in sorted(set(zip(cell["model"], cell["precision"]))):
                tau_table = (
                    runs_dir / dataset / str(n) / str(seed) / model
                    / f"tau_table.{run.PRECISION_SHORT[precision]}.csv"
                )
                if tau_table.exists():
                    tables[(model, precision)] = tau_table
            if tables:
                name = f"roc.{stem}.n{n}.seed{seed}.png"
                figure_roc(
                    tables, figures_dir / name,
                    title=f"Model operating points over the threshold: {dataset}, n = {n:,} keys, seed {seed}",
                )
                outputs[name] = figures_dir / name
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``python -m lbf.report --runs DIR --results DIR
    --figures DIR [--experiment NAME | --config FILE]
    [--allow-mixed-eval-env] [--per-seed-data DATASET ...]``. ``--experiment``
    reports the rows of one experiment; ``--config`` does the same for the
    experiment of a config file and requires the rows to be exactly that
    config's grid. ``--per-seed-data`` names a dataset generated from the
    run seed (one data digest per seed); with ``--config`` the config says
    so and the option is not needed. Prints one
    output path per line. Exit status: 0; 2 for rows that must not be
    combined, a row set that is not the config's, a malformed file or a
    path-policy error."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m lbf.report")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--allow-mixed-eval-env", action="store_true")
    parser.add_argument("--per-seed-data", action="append", default=[], metavar="DATASET")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--experiment", default=None)
    selection.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        config = None
        if args.config is not None:
            from lbf import run

            config = run.load_config(args.config)
        outputs = build(
            args.runs, args.results, args.figures, args.allow_mixed_eval_env,
            experiment=args.experiment, config=config, per_seed_data=args.per_seed_data,
        )
    except (AggregationError, lbf.FormatError, lbf.PathPolicyError, FileNotFoundError) as error:
        print(f"lbf.report: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    for name in sorted(outputs):
        print(outputs[name])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
