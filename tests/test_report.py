"""Metrics table, aggregation and figures.

The tables are checked on hand-made rows; the files and figures on the
synthetic experiment run by the driver (session fixture of ``conftest.py``).
"""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lbf
from lbf import protocol, report, run

from conftest import REPO_ROOT

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_row(**values):
    """A metrics row: an assessable cell of a learned filter of 9,000 bits
    against a 10,000-bit baseline, with the given columns replaced."""
    row = dict.fromkeys(report.COLUMNS)
    row.update(
        experiment="exp", dataset="ds", variant="standard", split_type="grouped", n=1000, seed=101,
        model="gru_a", model_type="gru", precision="float32", family="GRU-f32", eps_target="1/100", label="",
        model_bits=4000, steps=100, key_epochs=25.6, budget_flag="",
        n_keys_total=5000, n_train=4000, n_val=10000, n_test=20000,
        val_top_group_share=0.01, test_top_group_share=0.01,
        train_seqs_per_s=1000.0, train_wall_s=1.0, eval_wall_s=1.0,
        status="ok", count_status="reportable", cluster_status="ok",
        tau=0.5, delta=0.001, fp_val=0.004, backup_fpr=0.006, n_b=500, fn=0.5, backup_k=7, backup_m=4744,
        filter_bits=5000, filter_sha256="a" * 64, total_bits=9000,
        val_fp_model=40, val_fp_backup=58, test_fp_model=82, test_fp_backup=118,
        eps_hat=0.01, eps_boot_lo=0.008, eps_boot_hi=0.012, eps_cp_lo=0.0087, eps_cp_hi=0.0115,
        eps_lo=0.008, eps_hi=0.012, target_attained=True,
        fp_top1_share=0.02, fp_top5_share=0.08, fp_groups=150,
        rho=0.9, rho_plus=0.95, rho_minus=0.85, rho_target=0.9,
        total_bits_fuse=7500.0, rho_fuse=1.0, rho_fuse_plus=1.05, rho_fuse_minus=0.95,
        total_bits_info=7000.0, rho_info=1.05, rho_info_plus=1.1, rho_info_minus=1.0,
        backup_only=0.5, backup_only_plus=0.53, backup_only_minus=0.47,
        backup_bits_per_key=5.0, bloom_bits_per_key=10.0, n_star=800.0,
        cond_lhs=1.0, cond_rhs=2.0, cond_holds=True, seed_win=True, seed_lose=False,
        base_target_k=7, base_target_m=9586, base_target_bits=9848, base_target_fpr_analytic=0.01,
        base_target_fp_test=199, base_target_fpr_test=199 / 20000,
        base_target_test_cp_lo=0.0086, base_target_test_cp_hi=0.0114,
        base_target_fp_random=10012, base_target_fpr_random=10012 / 1000000,
        base_target_random_cp_lo=0.0098, base_target_random_cp_hi=0.0102, base_target_sha256="b" * 64,
        base_hat_k=7, base_hat_m=9586, base_hat_bits=10000, base_hat_fpr_analytic=0.01,
        base_hat_fp_test=204, base_hat_fpr_test=204 / 20000,
        base_hat_test_cp_lo=0.0088, base_hat_test_cp_hi=0.0117,
        base_hat_fp_random=9987, base_hat_fpr_random=9987 / 1000000,
        base_hat_random_cp_lo=0.0098, base_hat_random_cp_hi=0.0102, base_hat_sha256="c" * 64,
        n_random=1000000, selfcheck="pass", uninserted_n=4000, uninserted_present=2100,
        train_env="aaaaaaaaaaaa", eval_env="bbbbbbbbbbbb", chunk_invariant=True,
        aten_capability="AVX2", cpu_model="test cpu", config_hash="1" * 64, code_hash="2" * 64,
        code_commit="", data_sha256="3" * 64,
    )
    unknown = set(values) - set(report.COLUMNS)
    assert not unknown, unknown
    row.update(values)
    return row


def with_ratio(rho: float, spread: float = 0.05, **values):
    """A row whose three Bloom ratios are ``rho`` and ``rho -/+ spread``."""
    return make_row(
        rho=rho, rho_plus=rho + spread, rho_minus=rho - spread,
        seed_win=rho + spread < 1, seed_lose=rho - spread > 1, **values,
    )


def frame_of(tmp_path: Path, rows) -> "object":
    path = tmp_path / f"rows-{len(list(tmp_path.glob('rows-*')))}.csv"
    report.write_rows(path, rows)
    return report.read_rows(path)


def records(frame) -> list[dict]:
    return frame.to_dict("records")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def test_the_columns_are_the_four_groups_in_order():
    assert report.COLUMNS == (
        report.ID_COLUMNS + report.MODEL_COLUMNS + protocol.CELL_METRICS + report.PROVENANCE_COLUMNS
    )
    assert len(set(report.COLUMNS)) == len(report.COLUMNS)
    typed = set(report.TEXT_COLUMNS) | set(report.INT_COLUMNS) | set(report.BOOL_COLUMNS)
    assert typed <= set(report.COLUMNS) and set(report.KEY_COLUMNS) <= set(report.COLUMNS)
    assert len(report.TEXT_COLUMNS) + len(report.INT_COLUMNS) + len(report.BOOL_COLUMNS) == len(typed)
    # The documented per-row columns are there.
    for name in ("model_bits", "tau", "delta", "fn", "n_b", "backup_k", "backup_m", "filter_sha256", "total_bits",
                 "steps", "key_epochs", "budget_flag", "fp_val", "n_train", "n_val", "n_test", "eps_hat",
                 "eps_cp_lo", "fp_top1_share", "fp_top5_share", "fp_groups", "count_status", "cluster_status",
                 "rho", "rho_fuse", "base_target_bits", "base_hat_bits", "selfcheck", "uninserted_present",
                 "backup_only", "n_star", "seed_win", "train_seqs_per_s", "train_env", "eval_env",
                 "chunk_invariant", "aten_capability", "cpu_model", "config_hash", "code_hash", "code_commit",
                 "data_sha256",
                 "base_target_fpr_test", "base_target_test_cp_lo", "base_target_test_cp_hi",
                 "base_target_fpr_random", "base_target_random_cp_lo", "base_target_random_cp_hi",
                 "base_hat_fpr_test", "base_hat_test_cp_lo", "base_hat_test_cp_hi",
                 "base_hat_fpr_random", "base_hat_random_cp_lo", "base_hat_random_cp_hi"):
        assert name in report.COLUMNS, name


def test_field_formats():
    assert report.format_value(None) == ""
    assert report.format_value(True) == "1" and report.format_value(False) == "0"
    assert report.format_value(np.bool_(True)) == "1"
    assert report.format_value(12) == "12" and report.format_value(np.int64(-3)) == "-3"
    assert report.format_value(0.1) == "0.1" and report.format_value(np.float64(1e-5)) == "1e-05"
    assert report.format_value(float(np.float32(0.1))) == repr(float(np.float32(0.1)))
    assert report.format_value(float("inf")) == "inf" and report.format_value(float("nan")) == "nan"
    assert report.format_value("1/100") == "1/100"
    with pytest.raises(TypeError):
        report.format_value([1])
    with pytest.raises(ValueError):
        report.format_value("two\nlines")
    assert report.csv_text(["a", "b"], [[1, "x,y"], [None, 'say "hi"']]) == 'a,b\n1,"x,y"\n,"say ""hi"""\n'


def test_rows_round_trip_with_types(tmp_path):
    rows = [
        make_row(label="commas, and \"quotes\""),
        make_row(seed=102, status="infeasible", total_bits=None, rho=None, rho_plus=None, rho_minus=None,
                 target_attained=None, eps_hat=None, n_star=None, cluster_status=None),
        make_row(seed=103, rho=float("inf"), n_star=float("inf"), rho_minus=0.0, target_attained=False),
    ]
    path = tmp_path / "rows.csv"
    assert report.write_rows(path, rows) == 3
    text = path.read_text()
    assert text.count("\n") == 4 and "\r" not in text and not list(tmp_path.glob(".*"))
    with open(path, newline="") as handle:
        table = list(csv.reader(handle))
    assert tuple(table[0]) == report.COLUMNS and all(len(fields) == len(report.COLUMNS) for fields in table)

    frame = report.read_rows(path)
    assert list(frame.columns) == list(report.COLUMNS) and len(frame) == 3
    assert list(frame["seed"]) == [101, 102, 103]
    assert frame["label"][0] == 'commas, and "quotes"' and frame["cluster_status"][1] == ""
    assert str(frame["total_bits"].dtype) == "Int64" and frame["total_bits"].isna().tolist() == [False, True, False]
    assert str(frame["target_attained"].dtype) == "boolean"
    assert bool(frame["target_attained"][0]) is True and bool(frame["target_attained"][2]) is False
    assert frame["target_attained"].isna().tolist() == [False, True, False]
    assert frame["rho"].dtype == np.float64 and math.isnan(frame["rho"][1]) and math.isinf(frame["rho"][2])
    assert frame["tau"][0] == 0.5 and frame["eps_target"][0] == "1/100"
    # Written again, the typed rows give the same file.
    import pandas as pd

    back = []
    for record in records(frame):
        row = {}
        for name, value in record.items():
            if name in report.TEXT_COLUMNS:
                row[name] = value
            elif pd.isna(value):
                row[name] = None
            elif name in report.INT_COLUMNS:
                row[name] = int(value)
            elif name in report.BOOL_COLUMNS:
                row[name] = bool(value)
            else:
                row[name] = float(value)
        back.append(row)
    report.write_rows(tmp_path / "again.csv", back)
    assert (tmp_path / "again.csv").read_text() == text


def test_write_rows_rejects_wrong_keys_and_duplicates(tmp_path):
    row = make_row()
    missing = dict(row)
    del missing["rho"]
    with pytest.raises(ValueError, match="rho"):
        report.write_rows(tmp_path / "a.csv", [missing])
    with pytest.raises(ValueError, match="extra"):
        report.write_rows(tmp_path / "a.csv", [dict(row, extra=1)])
    with pytest.raises(ValueError, match="share the key"):
        report.write_rows(tmp_path / "a.csv", [row, make_row(rho=0.5)])
    assert not (tmp_path / "a.csv").exists()


def test_read_rows_rejects_other_headers_and_duplicate_cells(tmp_path):
    first, second, other = tmp_path / "1.csv", tmp_path / "2.csv", tmp_path / "3.csv"
    report.write_rows(first, [make_row()])
    report.write_rows(second, [make_row(seed=102)])
    report.write_rows(other, [make_row(rho=0.7)])
    assert list(report.read_rows([first, second])["seed"]) == [101, 102]
    with pytest.raises(report.AggregationError):
        report.read_rows([first, second, other])
    bad = tmp_path / "bad.csv"
    bad.write_text(first.read_text().replace("experiment,dataset", "dataset,experiment", 1))
    with pytest.raises(lbf.FormatError):
        report.read_rows(bad)
    bad.write_text(first.read_text().replace(",1000,101,", ",many,101,", 1))
    with pytest.raises(lbf.FormatError):
        report.read_rows(bad)


# ---------------------------------------------------------------------------
# What may be combined
# ---------------------------------------------------------------------------


def test_aggregation_refuses_rows_of_different_result_code_hashes(tmp_path):
    frame = frame_of(tmp_path, [make_row(), make_row(seed=102, code_hash="9" * 64)])
    with pytest.raises(report.AggregationError, match="result-code"):
        report.check_combinable(frame)
    with pytest.raises(report.AggregationError):
        report.check_combinable(frame, allow_mixed_eval_env=True)
    for table in (report.config_table, report.family_table, report.break_even_table):
        with pytest.raises(report.AggregationError):
            table(frame)
    with pytest.raises(report.AggregationError):
        report.figure_pareto(frame, tmp_path / "p.png", "ds", 1000)
    assert not (tmp_path / "p.png").exists()


def test_rows_of_different_evaluation_environments_need_the_flag(tmp_path):
    frame = frame_of(tmp_path, [
        make_row(), make_row(seed=102, eval_env="cccccccccccc"), make_row(seed=103, eval_env="cccccccccccc"),
    ])
    with pytest.raises(report.AggregationError, match="evaluation environments"):
        report.check_combinable(frame)
    report.check_combinable(frame, allow_mixed_eval_env=True)
    report.check_combinable(frame[frame["seed"] != 101])
    pairs = records(report.env_pair_counts(frame))
    assert pairs == [
        {"train_env": "aaaaaaaaaaaa", "eval_env": "bbbbbbbbbbbb", "rows": 1},
        {"train_env": "aaaaaaaaaaaa", "eval_env": "cccccccccccc", "rows": 2},
    ]


def _refused_everywhere(tmp_path, frame, match):
    """Every aggregate refuses the frame; there is no flag that lets it through."""
    for flag in (False, True):
        with pytest.raises(report.AggregationError, match=match):
            report.check_combinable(frame, allow_mixed_eval_env=flag)
    for baseline in report.BASELINES:
        for table in (report.config_table, report.family_table, report.break_even_table):
            with pytest.raises(report.AggregationError, match=match):
                table(frame, baseline)
        with pytest.raises(report.AggregationError, match=match):
            report.family_table(frame, baseline, common_configs_only=True)
        with pytest.raises(report.AggregationError, match=match):
            report.figure_ratio(frame, tmp_path / "r.png", "ds", "1/100", baseline)
    with pytest.raises(report.AggregationError, match=match):
        report.figure_pareto(frame, tmp_path / "p.png", "ds", 1000)
    assert not (tmp_path / "p.png").exists() and not (tmp_path / "r.png").exists()


def test_rows_of_two_configs_under_one_dataset_are_not_pooled(tmp_path):
    # Two experiments that write under the same dataset name with other
    # seeds: without the rule their rows would form one five-seed cell.
    first = [with_ratio(0.9, seed=seed) for seed in (101, 102, 103)]
    second = [with_ratio(0.8, seed=seed, experiment="pilot", config_hash="4" * 64) for seed in (104, 105)]
    frame = frame_of(tmp_path, first + second)
    _refused_everywhere(tmp_path, frame, "different configs")
    with pytest.raises(report.AggregationError, match="exp, pilot"):
        report.check_combinable(frame)

    # The same experiment name under two config hashes (an edited config).
    edited = [with_ratio(0.8, seed=seed, config_hash="4" * 64) for seed in (104, 105)]
    _refused_everywhere(tmp_path, frame_of(tmp_path, first + edited), "different configs")

    # One experiment at a time is fine, and so are two experiments on two
    # datasets or two variants of one dataset.
    for name, seeds in (("exp", "101 102 103"), ("pilot", "104 105")):
        part = report.select_experiment(frame, name)
        assert set(part["experiment"]) == {name}
        (record,) = records(report.config_table(part))
        assert record["seeds"] == seeds
    with pytest.raises(report.AggregationError, match="no row of experiment 'other'"):
        report.select_experiment(frame, "other")
    elsewhere = [with_ratio(0.8, seed=seed, experiment="pilot", config_hash="4" * 64, dataset="ds2",
                            data_sha256="5" * 64) for seed in (104, 105)]
    assert len(report.config_table(frame_of(tmp_path, first + elsewhere))) == 2
    varied = [with_ratio(0.8, seed=seed, experiment="pilot", config_hash="4" * 64, variant="other")
              for seed in (104, 105)]
    assert len(report.config_table(frame_of(tmp_path, first + varied))) == 2


def test_rows_of_two_versions_of_a_dataset_are_not_pooled(tmp_path):
    # The stored dataset was replaced between two seeds: same dataset name,
    # same config, another data digest.
    frame = frame_of(tmp_path, [with_ratio(0.9), with_ratio(0.9, seed=102, data_sha256="6" * 64)])
    _refused_everywhere(tmp_path, frame, "different data digests")
    # Not per variant: one dataset name is one version of the data.
    frame = frame_of(tmp_path, [
        with_ratio(0.9), with_ratio(0.9, seed=102, data_sha256="6" * 64, variant="other", config_hash="4" * 64),
    ])
    with pytest.raises(report.AggregationError, match="different data digests"):
        report.check_combinable(frame)


def test_a_dataset_generated_from_the_run_seed_has_one_digest_per_seed(tmp_path):
    # Three seeds of one experiment on a dataset that is drawn anew for every
    # seed: three data digests, one per seed.
    digests = {101: "6" * 64, 102: "7" * 64, 103: "8" * 64}
    rows = [with_ratio(0.9, seed=seed, data_sha256=digest) for seed, digest in digests.items()]
    frame = frame_of(tmp_path, rows)
    # Without the declaration the strict rule holds, everywhere.
    _refused_everywhere(tmp_path, frame, "different data digests")
    # Declared, the rows of the seeds form one cell.
    report.check_combinable(frame, per_seed_data=["ds"])
    for baseline in report.BASELINES:
        (record,) = records(report.config_table(frame, baseline, per_seed_data={"ds"}))
        assert record["seeds"] == "101 102 103" and record["n_seeds"] == 3
        strict = frame_of(tmp_path, [with_ratio(0.9, seed=seed) for seed in digests])
        (expected,) = records(report.config_table(strict, baseline))
        assert record == expected
        assert records(report.family_table(frame, baseline, per_seed_data=("ds",))) == \
            records(report.family_table(strict, baseline))
        assert records(report.family_table(frame, baseline, True, per_seed_data=("ds",))) == \
            records(report.family_table(strict, baseline, True))
        assert records(report.break_even_table(frame, baseline, per_seed_data=("ds",))) == \
            records(report.break_even_table(strict, baseline))
    counts = report.figure_pareto(frame, tmp_path / "p.png", "ds", 1000, per_seed_data=("ds",))
    assert counts["cells"] == 3 and (tmp_path / "p.png").exists()
    # The declaration is per dataset name: it does not cover another dataset.
    with pytest.raises(report.AggregationError, match="different data digests"):
        report.check_combinable(frame, per_seed_data=["other"])
    # Two digests under one seed are still refused, everywhere.
    doubled = frame_of(tmp_path, rows + [with_ratio(0.9, seed=103, model="gru_e8_h8", data_sha256="9" * 64)])
    with pytest.raises(report.AggregationError, match="seed 103: rows of 2 different data digests"):
        report.check_combinable(doubled, per_seed_data=["ds"])
    for table in (report.config_table, report.family_table, report.break_even_table):
        with pytest.raises(report.AggregationError, match="seed 103"):
            table(doubled, per_seed_data=["ds"])
    with pytest.raises(report.AggregationError, match="seed 103"):
        report.figure_pareto(doubled, tmp_path / "q.png", "ds", 1000, per_seed_data=["ds"])
    assert not (tmp_path / "q.png").exists()
    # The other rules are unchanged for a declared dataset.
    mixed = frame_of(tmp_path, rows + [with_ratio(0.9, seed=104, data_sha256="9" * 64, code_hash="9" * 64)])
    with pytest.raises(report.AggregationError, match="result-code"):
        report.check_combinable(mixed, per_seed_data=["ds"])


def test_rows_of_two_split_types_are_not_pooled(tmp_path):
    frame = frame_of(tmp_path, [with_ratio(0.9), with_ratio(0.9, seed=102, split_type="item")])
    _refused_everywhere(tmp_path, frame, "split types")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def test_configuration_table_applies_the_every_seed_rule(tmp_path):
    seeds = (101, 102, 103)
    rows = []
    rows += [with_ratio(0.9, n=1000, seed=s) for s in seeds]                                   # wins
    rows += [with_ratio(1.2, n=2000, seed=s) for s in seeds]                                   # loses
    rows += [with_ratio(r, n=3000, seed=s) for s, r in zip(seeds, (0.9, 0.9, 0.97))]           # inconclusive
    rows += [with_ratio(0.9, n=4000, seed=s, count_status="low precision" if s == 102 else "reportable")
             for s in seeds]                                                                   # not assessed
    rows += [with_ratio(0.9, n=5000, seed=s, cluster_status="cluster-limited" if s == 103 else "ok")
             for s in seeds]                                                                   # not assessed
    rows += [with_ratio(1.2, n=6000, seed=s, budget_flag="cap") for s in seeds]                # loses (budget)
    rows += [make_row(n=7000, seed=101), make_row(n=7000, seed=102),
             make_row(n=7000, seed=103, status="infeasible", total_bits=None, rho=None, rho_plus=None,
                      rho_minus=None, eps_hat=None, cluster_status=None, n_star=None)]         # not assessed
    table = report.config_table(frame_of(tmp_path, rows))
    assert list(table.columns) == list(report.CONFIG_TABLE_COLUMNS)
    by_n = {record["n"]: record for record in records(table)}
    assert {n: record["verdict"] for n, record in by_n.items()} == {
        1000: protocol.VERDICT_WINS, 2000: protocol.VERDICT_LOSES, 3000: protocol.VERDICT_INCONCLUSIVE,
        4000: protocol.VERDICT_NOT_ASSESSED, 5000: protocol.VERDICT_NOT_ASSESSED,
        6000: protocol.VERDICT_LOSES_BUDGET, 7000: protocol.VERDICT_NOT_ASSESSED,
    }
    first = by_n[1000]
    assert first["n_seeds"] == 3 and first["seeds"] == "101 102 103" and first["verdict_seeds"] == "3 seeds"
    assert first["baseline"] == "Bloom filter as built"
    assert first["rho_mean"] == pytest.approx(0.9) and first["rho_min"] == first["rho_max"] == 0.9
    assert first["rho_plus_max"] == pytest.approx(0.95) and first["rho_minus_min"] == pytest.approx(0.85)
    assert first["rho_geo_mean"] == pytest.approx(0.9)
    third = by_n[3000]
    logs = np.log([0.9, 0.9, 0.97])
    half = 4.302652729911275 * logs.std(ddof=1) / math.sqrt(3)       # t quantile, 2 degrees of freedom
    assert third["rho_geo_mean"] == pytest.approx(math.exp(logs.mean()))
    assert third["rho_log_lo"] == pytest.approx(math.exp(logs.mean() - half))
    assert third["rho_log_hi"] == pytest.approx(math.exp(logs.mean() + half))
    assert by_n[4000]["count_status"] == "low precision" and by_n[5000]["cluster_status"] == "cluster-limited"
    assert by_n[6000]["budget_limited"] is True and by_n[1000]["budget_limited"] is False
    assert by_n[7000]["status"] == "infeasible ok" and by_n[7000]["rho_mean"] == pytest.approx(0.9)
    assert by_n[7000]["rho_geo_mean"] is None

    # The other baseline reads its own ratio columns.
    fuse = {record["n"]: record for record in records(report.config_table(frame_of(tmp_path, rows), "fuse"))}
    assert fuse[1000]["verdict"] == protocol.VERDICT_INCONCLUSIVE and fuse[1000]["rho_mean"] == pytest.approx(1.0)
    assert fuse[1000]["baseline"] == "fuse-class line (idealised)"
    with pytest.raises(ValueError):
        report.config_table(frame_of(tmp_path, rows), "cuckoo")


def test_nothing_is_filtered_from_the_configuration_table(tmp_path):
    rows = [
        make_row(eps_target="1/1000", status="not run", count_status="not run", cluster_status=None,
                 total_bits=None, rho=None, rho_plus=None, rho_minus=None, eps_hat=None, n_star=None),
        make_row(model="charcount", model_type="charcount", family="", precision="int8"),
        make_row(eps_target="1/20"),
    ]
    table = records(report.config_table(frame_of(tmp_path, rows)))
    assert [(r["eps_target"], r["model"]) for r in table] == [
        ("1/20", "gru_a"), ("1/100", "charcount"), ("1/1000", "gru_a"),
    ]
    assert table[-1]["verdict"] == protocol.VERDICT_NOT_ASSESSED and table[-1]["status"] == "not run"
    # A model without a family has no family row.
    assert all(r["family"] == "GRU-f32" for r in records(report.family_table(frame_of(tmp_path, rows))))


def test_family_table_selects_per_seed_on_validation_side_size(tmp_path):
    rows = [
        # Seed 101: the larger configuration has the smaller total and is selected.
        with_ratio(0.97, seed=101, model="gru_a", model_bits=4000, total_bits=9500),
        with_ratio(0.90, seed=101, model="gru_b", model_bits=6000, total_bits=9000),
        # Seed 102: equal totals, the smaller model wins the tie.
        with_ratio(0.93, seed=102, model="gru_a", model_bits=4000, total_bits=9200),
        with_ratio(0.99, seed=102, model="gru_b", model_bits=6000, total_bits=9200),
        # Seed 103: the smaller total is infeasible, so the other is selected.
        make_row(seed=103, model="gru_a", status="infeasible", total_bits=None, rho=None, rho_plus=None,
                 rho_minus=None, eps_hat=None, cluster_status=None, n_star=None),
        with_ratio(0.91, seed=103, model="gru_b", model_bits=6000, total_bits=9100),
        # Another family at the same cell is selected separately.
        with_ratio(1.3, seed=101, model="gru_a", precision="int8", family="GRU-i8", model_bits=1000, total_bits=13000),
    ]
    frame = frame_of(tmp_path, rows)
    table = {record["family"]: record for record in records(report.family_table(frame))}
    assert list(report.family_table(frame).columns) == list(report.FAMILY_TABLE_COLUMNS)
    family = table["GRU-f32"]
    assert family["selected"] == "101:gru_b 102:gru_a 103:gru_b"
    assert family["config_set"] == report.CONFIGS_ALL
    assert family["rho_min"] == pytest.approx(0.90) and family["rho_max"] == pytest.approx(0.93)
    assert family["verdict"] == protocol.VERDICT_WINS and family["n_seeds"] == 3
    assert table["GRU-i8"]["selected"] == "101:gru_a" and table["GRU-i8"]["verdict"] == protocol.VERDICT_LOSES
    assert table["GRU-i8"]["verdict_seeds"] == "1 seeds"


def test_a_seed_without_a_usable_configuration_leaves_the_family_unassessed(tmp_path):
    lost = dict(status="infeasible", total_bits=None, rho=None, rho_plus=None, rho_minus=None,
                eps_hat=None, cluster_status=None, n_star=None)
    rows = [with_ratio(0.9, seed=101), with_ratio(0.9, seed=102), make_row(seed=103, **lost)]
    (family,) = records(report.family_table(frame_of(tmp_path, rows)))
    assert family["selected"] == "101:gru_a 102:gru_a 103:-"
    assert family["verdict"] == protocol.VERDICT_NOT_ASSESSED


def test_common_configurations_are_those_present_at_every_key_count(tmp_path):
    rows = []
    for n in (1000, 2000, 3000):
        rows.append(with_ratio(1.2, n=n, model="gru_a", total_bits=12000))
        if n != 2000:   # gru_b is not run at every key count, and would win where it is run
            rows.append(with_ratio(0.8, n=n, model="gru_b", total_bits=8000))
    frame = frame_of(tmp_path, rows)
    every = {r["n"]: r for r in records(report.family_table(frame))}
    common = {r["n"]: r for r in records(report.family_table(frame, common_configs_only=True))}
    assert [every[n]["selected"] for n in (1000, 2000, 3000)] == ["101:gru_b", "101:gru_a", "101:gru_b"]
    assert [common[n]["selected"] for n in (1000, 2000, 3000)] == ["101:gru_a"] * 3
    assert {r["config_set"] for r in common.values()} == {report.CONFIGS_COMMON}
    assert [common[n]["verdict"] for n in (1000, 2000, 3000)] == [protocol.VERDICT_LOSES] * 3
    (entry,) = records(report.break_even_table(frame))
    assert entry["pattern"] == "loses | loses | loses" and entry["lower"] == "3000" and entry["upper"] == "> 3000"


def sweep(ratios: dict[int, float], n_star: dict[int, tuple[float, float]] | None = None, **values):
    rows = []
    for n, rho in ratios.items():
        for i, seed in enumerate((101, 102)):
            star = None if n_star is None or n not in n_star else n_star[n][i]
            rows.append(with_ratio(rho, n=n, seed=seed, n_star=star if star is not None else 2500.0, **values))
    return rows


def test_break_even_table_brackets_and_structural_estimate(tmp_path):
    rows = sweep(
        {1000: 1.3, 2000: 1.2, 5000: 1.0, 10000: 0.9, 20000: 0.8},
        n_star={2000: (2400.0, 2600.0), 10000: (9000.0, 30000.0)},
    )
    # A family run at two key counts gets no entry.
    rows += sweep({1000: 1.3, 20000: 0.8}, model="lstm_a", model_type="lstm", family="LSTM-f32")
    table = report.break_even_table(frame_of(tmp_path, rows))
    assert list(table.columns) == list(report.BREAK_EVEN_COLUMNS)
    (entry,) = records(table)
    assert entry["family"] == "GRU-f32" and entry["eps_target"] == "1/100"
    assert entry["key_counts"] == "1000 2000 5000 10000 20000"
    assert entry["pattern"] == "loses | loses | inconclusive | wins | wins"
    assert entry["monotone"] is True and (entry["lower"], entry["upper"]) == ("2000", "10000")
    assert (entry["lower_n"], entry["upper_n"]) == (2000, 10000) and entry["unresolved"] == "5000"
    assert entry["baseline"] == "Bloom filter as built" and entry["verdict_seeds"] == "2 seeds"
    assert entry["config_set"] == report.CONFIGS_COMMON
    # n* at the two bracketing cells: median and range over seeds.
    assert (entry["n_star_at_lower_median"], entry["n_star_at_lower_min"], entry["n_star_at_lower_max"]) == (
        2500.0, 2400.0, 2600.0,
    )
    assert (entry["n_star_at_upper_median"], entry["n_star_at_upper_min"], entry["n_star_at_upper_max"]) == (
        19500.0, 9000.0, 30000.0,
    )
    assert entry["note"] == "n* range at n = 10000 extends beyond the bracket"


def test_break_even_notes_open_ends_and_patterns(tmp_path):
    # No cell loses and the smallest wins: the lower end is open, and the
    # estimate is given at the one cell that exists.
    rows = sweep({1000: 0.9, 2000: 0.8, 5000: 0.7}, n_star={1000: (5000.0, 6000.0)})
    (entry,) = records(report.break_even_table(frame_of(tmp_path, rows)))
    assert (entry["lower"], entry["upper"]) == ("< 1000", "1000") and entry["lower_n"] is None
    assert entry["n_star_at_lower_median"] is None and entry["n_star_at_upper_median"] == 5500.0
    assert entry["note"] == "n* range at n = 1000 lies outside the bracket"

    rows = sweep({1000: 0.9, 2000: 1.2, 5000: 0.9})
    (entry,) = records(report.break_even_table(frame_of(tmp_path, rows)))
    assert entry["monotone"] is False and entry["lower"] == "" and entry["upper"] == ""
    assert entry["pattern"] == "wins | loses | wins" and entry["n_star_at_upper_median"] is None

    # A budget-limited loss is set aside and listed as unresolved.
    rows = sweep({1000: 1.2, 2000: 0.9}) + sweep({5000: 1.2}, budget_flag="cap")
    (entry,) = records(report.break_even_table(frame_of(tmp_path, rows)))
    assert entry["pattern"] == "loses | wins | loses (budget-limited)"
    assert entry["monotone"] is True and (entry["lower"], entry["upper"]) == ("1000", "2000")
    assert entry["unresolved"] == "5000"

    # One row per target and per baseline's own verdicts.
    rows = sweep({1000: 1.2, 2000: 1.0, 5000: 0.9}) + sweep({1000: 1.2, 2000: 1.2, 5000: 1.2}, eps_target="1/20")
    table = records(report.break_even_table(frame_of(tmp_path, rows)))
    assert [(r["eps_target"], r["lower"], r["upper"]) for r in table] == [
        ("1/20", "5000", "> 5000"), ("1/100", "1000", "5000"),
    ]
    fuse = records(report.break_even_table(frame_of(tmp_path, rows), "fuse"))
    assert all(r["baseline"] == "fuse-class line (idealised)" and r["pattern"].count("inconclusive") == 3 for r in fuse)


def test_structural_break_even_against_the_fuse_line_uses_the_reference_costing(tmp_path):
    # M = 4,000; T_c = 7,500; n = 1,000; eps_hat = 1%: b = 1.125 log2(100),
    # g = 3.5, n* = M / (b - g).
    (record,) = records(report.config_table(frame_of(tmp_path, [make_row()]), "fuse"))
    expected = 4000 / (1.125 * math.log2(100) - 3.5)
    assert record["n_star_median"] == pytest.approx(expected)
    (record,) = records(report.config_table(frame_of(tmp_path, [make_row()]), "bloom"))
    assert record["n_star_median"] == 800.0
    # With a backup that already costs more per key than the line, "none".
    (record,) = records(report.config_table(frame_of(tmp_path, [make_row(total_bits_fuse=12000.0)]), "fuse"))
    assert record["n_star_median"] == math.inf


def test_table_text_follows_the_csv_conventions(tmp_path):
    table = report.config_table(frame_of(tmp_path, [make_row(), make_row(seed=102, rho=None)]))
    text = report.frame_csv(table)
    lines = text.splitlines()
    assert lines[0].split(",") == list(report.CONFIG_TABLE_COLUMNS) and len(lines) == 2
    with open(tmp_path / "t.csv", "w", newline="") as handle:
        handle.write(text)
    with open(tmp_path / "t.csv", newline="") as handle:
        (record,) = list(csv.DictReader(handle))
    assert record["budget_limited"] == "0" and record["rho_geo_mean"] == "" and record["n"] == "1000"
    assert record["rho_mean"] == "0.9" and record["seeds"] == "101 102"


# ---------------------------------------------------------------------------
# A synthetic run: files and figures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(one_worker_run, tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    outputs = report.build(one_worker_run.out / "runs", root / "results", root / "figures")
    return root, outputs


def test_the_metrics_table_has_one_row_per_grid_cell(one_worker_run, built):
    root, outputs = built
    config = one_worker_run.config
    frame = report.read_rows(outputs["metrics.csv"])
    assert len(frame) == report.expected_cells(config) == 18
    cells = set(zip(frame["n"], frame["seed"], frame["model"], frame["precision"], frame["eps_target"]))
    expected = {
        (n, 1, model["name"], precision, target)
        for n in (200, 600) for model in config["models"] for precision in model["precisions"]
        for target in config["targets"]
    }
    assert cells == expected
    # Cells below the count rule have their row and their status; nothing is dropped.
    assert sorted(set(frame["status"])) == ["not run", "ok"]
    assert (frame["status"][frame["eps_target"] == "1/100"] == "not run").all()
    assert len(set(frame["code_hash"])) == 1 and set(frame["code_hash"]) == {run.result_code_hash()}
    # The combined file is the run files, line for line.
    lines = outputs["metrics.csv"].read_text().splitlines()
    run_lines = [
        line for directory in one_worker_run.run_dirs()
        for line in (directory / "rows.csv").read_text().splitlines()[1:]
    ]
    assert lines[1:] == run_lines and lines[0].split(",") == list(report.COLUMNS)
    assert report.expected_cells(config, n_keys_total=600) == 18
    with pytest.raises(ValueError):
        report.expected_cells(config, n_keys_total=150)


def test_build_writes_tables_and_figures(one_worker_run, built):
    root, outputs = built
    names = sorted(outputs)
    assert names == sorted([
        "metrics.csv", "env_pairs.csv",
        "config_table.bloom.csv", "config_table.fuse.csv", "family_table.bloom.csv", "family_table.fuse.csv",
        "family_table.bloom.common.csv", "family_table.fuse.common.csv",
        "break_even.bloom.csv", "break_even.fuse.csv",
        "pareto.syn.n200.png", "pareto.syn.n600.png",
        "ratio.syn.1-10.bloom.png", "ratio.syn.1-10.fuse.png", "ratio.syn.1-20.bloom.png",
        "ratio.syn.1-20.fuse.png", "ratio.syn.1-100.bloom.png", "ratio.syn.1-100.fuse.png",
        "roc.syn.n200.seed1.png", "roc.syn.n600.seed1.png",
    ])
    for name, path in outputs.items():
        assert path.is_file() and path.stat().st_size > 0
        assert path.parent == root / ("figures" if name.endswith(".png") else "results")
        if name.endswith(".png"):
            assert path.read_bytes().startswith(PNG_MAGIC)
    with open(outputs["config_table.bloom.csv"], newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 18 and {row["verdict_seeds"] for row in table} == {"1 seeds"}
    with open(outputs["env_pairs.csv"], newline="") as handle:
        assert list(csv.DictReader(handle)) == [{
            "train_env": one_worker_run.probes["train"]["env_id"],
            "eval_env": one_worker_run.probes["eval"]["env_id"], "rows": "18",
        }]
    with open(outputs["break_even.bloom.csv"], newline="") as handle:
        assert list(csv.reader(handle)) == [list(report.BREAK_EVEN_COLUMNS)]   # two key counts: no entry


def test_a_figure_is_rebuilt_from_the_csv_alone(built, tmp_path):
    root, outputs = built
    # Only the metrics file is carried over; no run directory, cache or
    # model file is within reach.
    alone = tmp_path / "alone"
    alone.mkdir()
    shutil.copy(outputs["metrics.csv"], alone / "metrics.csv")
    frame = report.read_rows(alone / "metrics.csv")
    for n in (200, 600):
        report.figure_pareto(frame, alone / f"pareto.{n}.png", "syn", n)
        assert (alone / f"pareto.{n}.png").read_bytes() == outputs[f"pareto.syn.n{n}.png"].read_bytes()
    for baseline in report.BASELINES:
        report.figure_ratio(frame, alone / f"ratio.{baseline}.png", "syn", "1/10", baseline)
        assert (alone / f"ratio.{baseline}.png").read_bytes() == outputs[f"ratio.syn.1-10.{baseline}.png"].read_bytes()
    assert sorted(path.name for path in alone.iterdir()) == [
        "metrics.csv", "pareto.200.png", "pareto.600.png", "ratio.bloom.png", "ratio.fuse.png",
    ]
    with pytest.raises(ValueError):
        report.figure_pareto(frame, alone / "none.png", "syn", 12345)
    with pytest.raises(ValueError):
        report.figure_ratio(frame, alone / "none.png", "other", "1/10")


def test_no_row_is_left_out_of_the_ratio_figure_uncounted(tmp_path):
    def cell_rows(n, seeds=(101, 102, 103), **special):
        rows = []
        for seed in seeds:
            rows.append(special[f"s{seed}"](n=n, seed=seed) if f"s{seed}" in special else with_ratio(0.9, n=n, seed=seed))
        return rows

    plain = cell_rows(1000) + cell_rows(3000) + cell_rows(9000)
    counts = report.figure_ratio(frame_of(tmp_path, plain), tmp_path / "plain.png", "ds", "1/100")
    assert counts == {"rows": 9, "points": 9, "to_zero": 0, "no_point": 0, "off_scale": 0, "not_built": 0}

    rows = (
        cell_rows(
            1000,
            # Optimistic ratio 0: the lower end of the FPR interval is 0.
            s101=lambda **k: make_row(rho=0.8, rho_plus=0.85, rho_minus=0.0, eps_lo=0.0, seed_lose=False, **k),
            # No false positive on the test pool: no point ratio.
            s102=lambda **k: make_row(rho=None, rho_plus=1.3, rho_minus=0.0, eps_hat=0.0, eps_lo=0.0,
                                      test_fp_model=0, test_fp_backup=0, seed_win=False, **k),
        )
        + cell_rows(
            3000,
            # Measured FPR 1: no filter can be sized.
            s101=lambda **k: make_row(rho=float("inf"), rho_plus=float("inf"), rho_minus=1.2,
                                      seed_win=False, seed_lose=True, **k),
            # A point ratio whose conservative version is infinite.
            s102=lambda **k: make_row(rho=1.1, rho_plus=float("inf"), rho_minus=1.05, seed_win=False,
                                      seed_lose=True, **k),
            # No filter built.
            s103=lambda **k: make_row(status="infeasible", rho=None, rho_plus=None, rho_minus=None,
                                      seed_win=None, seed_lose=None, **k),
        )
        + cell_rows(9000)
    )
    frame = frame_of(tmp_path, rows)
    for baseline in report.BASELINES:
        point, plus, minus = report.RATIO_COLUMNS[baseline]
        changed = frame.copy()
        if baseline == report.BASELINE_FUSE:
            for ours, theirs in zip((point, plus, minus), report.RATIO_COLUMNS[report.BASELINE_BLOOM]):
                changed[ours] = changed[theirs]
        counts = report.figure_ratio(changed, tmp_path / f"{baseline}.png", "ds", "1/100", baseline)
        assert counts == {"rows": 9, "points": 6, "to_zero": 2, "no_point": 1, "off_scale": 2, "not_built": 1}
        # Every selected seed row is drawn in exactly one way or counted as not
        # built (one of the two off-scale marks belongs to a row with a point).
        assert counts["points"] + counts["no_point"] + (counts["off_scale"] - 1) + counts["not_built"] == counts["rows"]
        assert (tmp_path / f"{baseline}.png").read_bytes().startswith(PNG_MAGIC)
    caption = report._ratio_caption(counts)
    for text in ("9 seed rows: 6 with a point ratio", "2 bars end in a caret at the lower edge",
                 "1 of them from an open marker", "2 carets at the upper edge", "1 rows without a built filter"):
        assert text in caption, text
    # The bars and carets are in the picture: it differs from the picture of
    # the same rows with ordinary intervals in their place.
    ordinary = frame.copy()
    ordinary.loc[ordinary["rho_minus"] == 0, "rho_minus"] = 0.75
    ordinary.loc[ordinary["rho"].isna() & (ordinary["status"] == "ok"), "rho"] = 1.0
    assert report.figure_ratio(ordinary, tmp_path / "ordinary.png", "ds", "1/100")["to_zero"] == 0
    assert (tmp_path / "ordinary.png").read_bytes() != (tmp_path / "bloom.png").read_bytes()

    # A sweep with no finite ratio at all is still drawn.
    nothing = [make_row(rho=None, rho_plus=None, rho_minus=None, status="infeasible", seed_win=None,
                        seed_lose=None, n=n, seed=seed) for n in (1000, 3000) for seed in (101, 102)]
    counts = report.figure_ratio(frame_of(tmp_path, nothing), tmp_path / "nothing.png", "ds", "1/100")
    assert counts == {"rows": 4, "points": 0, "to_zero": 0, "no_point": 0, "off_scale": 0, "not_built": 4}


def test_baselines_without_a_marker_are_counted_in_the_pareto_figure(tmp_path):
    rows = [
        make_row(),
        # The baseline built at the measured rate passes no test non-key.
        make_row(seed=102, base_hat_fp_test=0, base_hat_fpr_test=0.0, base_hat_sha256="d" * 64),
        # A cell without a false positive: no marker for the learned filter
        # and no baseline at the measured rate; its target baseline has none.
        make_row(seed=103, eps_hat=0.0, rho=None, test_fp_model=0, test_fp_backup=0,
                 base_target_fp_test=0, base_target_fpr_test=0.0, base_target_sha256="e" * 64,
                 base_hat_k=None, base_hat_m=None, base_hat_bits=None, base_hat_fp_test=None,
                 base_hat_fp_random=None, base_hat_sha256=""),
    ]
    counts = report.figure_pareto(frame_of(tmp_path, rows), tmp_path / "p.png", "ds", 1000)
    # Distinct filters: b and c (first row; b again in the second), d, e.
    assert counts == {"cells": 3, "cells_without_marker": 1, "baselines": 4, "baselines_without_marker": 2}
    caption = report._pareto_caption(counts, [101, 102, 103])
    assert "3 cells, 1 without a marker" in caption and "4 built Bloom filters, 2 without a marker" in caption
    assert caption.endswith("seeds: 101 102 103")
    counts = report.figure_pareto(frame_of(tmp_path, [make_row()]), tmp_path / "q.png", "ds", 1000)
    assert counts == {"cells": 1, "cells_without_marker": 0, "baselines": 2, "baselines_without_marker": 0}


def test_close_labels_are_moved_apart_in_order():
    assert report._spread([], 1.0) == []
    assert report._spread([1.0, 5.0, 9.0], 2.0) == [1.0, 5.0, 9.0]
    moved = report._spread([1.0, 1.5, 1.6, 9.0], 1.0)
    assert moved == sorted(moved) and all(b - a >= 1.0 - 1e-12 for a, b in zip(moved, moved[1:]))
    assert sum(moved) == pytest.approx(1.0 + 1.5 + 1.6 + 9.0)


def test_the_roc_figure_is_drawn_from_the_threshold_tables(one_worker_run, built, tmp_path):
    root, outputs = built
    directory = one_worker_run.out / "runs" / "syn" / "600" / "1"
    tables = {
        ("gru_e4_h4", "float32"): directory / "gru_e4_h4" / "tau_table.f32.csv",
        ("gru_e4_h4", "int8"): directory / "gru_e4_h4" / "tau_table.i8.csv",
        ("ngram_d8", "int8"): directory / "ngram_d8" / "tau_table.i8.csv",
    }
    fp, fn = report.read_roc(tables[("ngram_d8", "int8")])
    assert len(fp) == len(fn) >= 50 and min(fp) == 0.0 and max(fn) == 1.0
    report.figure_roc(tables, tmp_path / "roc.png", title="Model operating points over the threshold: syn, n = 600 keys, seed 1")
    assert (tmp_path / "roc.png").read_bytes() == outputs["roc.syn.n600.seed1.png"].read_bytes()
    with pytest.raises(ValueError):
        report.figure_roc({}, tmp_path / "empty.png")
    with pytest.raises(lbf.FormatError):
        report.read_roc(outputs["metrics.csv"])


def test_a_report_is_built_for_one_experiment_and_checked_against_its_config(one_worker_run, built, tmp_path):
    root, outputs = built
    config = one_worker_run.config
    name, cfg_hash = config["name"], run.config_hash(config)
    runs = tmp_path / "runs"
    shutil.copytree(one_worker_run.out / "runs", runs)

    def build(tag, **selection):
        return report.build(runs, tmp_path / f"r-{tag}", tmp_path / f"f-{tag}", **selection)

    def command(tag, *selection):
        return subprocess.run(
            [sys.executable, "-m", "lbf.report", "--runs", str(runs), "--results", str(tmp_path / f"r-{tag}"),
             "--figures", str(tmp_path / f"f-{tag}"), *selection], cwd=REPO_ROOT, capture_output=True, text=True,
        )

    # One experiment in the tree: the selections change nothing.
    whole = outputs["metrics.csv"].read_bytes()
    for tag, selection in (("a", {"experiment": name}), ("b", {"config": config}),
                           ("c", {"experiment": name, "config": config})):
        assert build(tag, **selection)["metrics.csv"].read_bytes() == whole
    assert len(report.expected_cell_keys(config, 600)) == report.expected_cells(config) == 18
    with pytest.raises(report.AggregationError, match="no rows of experiment 'other'"):
        build("d", experiment="other")
    with pytest.raises(report.AggregationError, match="asks for 'other'"):
        build("d", experiment="other", config=config)
    assert not (tmp_path / "r-d").exists()

    # A second experiment that wrote under the same dataset name: another
    # config, another seed, the same model and key count.
    source = runs / "syn" / "200" / "1" / "ngram_d8" / "rows.csv"
    other = runs / "syn" / "200" / "2" / "ngram_d8"
    other.mkdir(parents=True)
    lines = source.read_text().splitlines(keepends=True)
    assert all(line.startswith(f"{name},syn,standard,grouped,200,1,") for line in lines[1:])
    (other / "rows.csv").write_text(lines[0] + "".join(
        line.replace(f"{name},syn,standard,grouped,200,1,", "pilot,syn,standard,grouped,200,2,", 1)
            .replace(cfg_hash, "4" * 64)
        for line in lines[1:]
    ))
    assert len(report.collect(runs)) == 21
    with pytest.raises(report.AggregationError, match="different configs"):
        build("e")
    done = command("e")
    assert done.returncode == 2 and "different configs" in done.stderr and "pilot" in done.stderr
    assert not (tmp_path / "r-e").exists() and not (tmp_path / "f-e").exists()
    # Each experiment on its own.
    assert build("f", experiment=name)["metrics.csv"].read_bytes() == whole
    assert build("g", config=config)["metrics.csv"].read_bytes() == whole
    pilot = report.read_rows(build("h", experiment="pilot")["metrics.csv"])
    assert len(pilot) == 3 and set(pilot["experiment"]) == {"pilot"} and set(pilot["seed"]) == {2}
    done = command("i", "--experiment", name)
    assert done.returncode == 0 and (tmp_path / "r-i" / "metrics.csv").read_bytes() == whole
    done = command("j", "--config", str(one_worker_run.config_path))
    assert done.returncode == 0 and (tmp_path / "r-j" / "metrics.csv").read_bytes() == whole
    done = command("k", "--config", str(one_worker_run.config_path), "--experiment", name)
    assert done.returncode == 2 and "not allowed with" in done.stderr
    done = command("k", "--config", str(tmp_path / "no-such-config.json"))
    assert done.returncode == 2 and "FileNotFoundError" in done.stderr
    shutil.rmtree(other.parent.parent / "2")

    # With a config, the rows must be exactly its grid under its hash.
    frame = report.read_rows(outputs["metrics.csv"])
    report.check_against_config(frame, config)
    original = source.read_text()
    for tag, text, message in (
        ("l", lines[0] + "".join(lines[1:-1]), "1 cells without a row"),
        ("m", original.replace(cfg_hash, "4" * 64), "config_hash"),
        ("n", original.replace(",1/10,", ",1/7,"), "1 cells without a row, 1 rows outside the grid"),
    ):
        source.write_text(text)
        with pytest.raises(report.AggregationError, match=message):
            build(tag, config=config)
        assert not (tmp_path / f"r-{tag}").exists()
    source.write_text(original)
    # A config that differs from the one that was run, in any key.
    edited = {**config, "label": "edited"}
    with pytest.raises(report.AggregationError, match="config_hash"):
        build("o", config=edited)
    for column, value in (("dataset", "elsewhere"), ("variant", "other"), ("experiment", "renamed")):
        changed = frame.copy()
        changed[column] = value
        with pytest.raises(report.AggregationError, match=column):
            report.check_against_config(changed, config)
    doubled = frame.copy()
    doubled.loc[0, "n_keys_total"] = 601
    with pytest.raises(report.AggregationError, match="key-population sizes"):
        report.check_against_config(doubled, config)


def test_build_refuses_mixed_rows_and_public_output_directories(one_worker_run, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(one_worker_run.out / "runs", runs)
    rows = runs / "syn" / "200" / "1" / "ngram_d8" / "rows.csv"
    original = rows.read_text()

    # Another evaluation environment in one run: refused without the flag.
    eval_env = one_worker_run.probes["eval"]["env_id"]
    rows.write_text(original.replace(f",{eval_env},", ",0123456789ab,"))
    with pytest.raises(report.AggregationError):
        report.build(runs, tmp_path / "r1", tmp_path / "f1")
    assert not (tmp_path / "r1").exists()
    outputs = report.build(runs, tmp_path / "r1", tmp_path / "f1", allow_mixed_eval_env=True)
    with open(outputs["env_pairs.csv"], newline="") as handle:
        assert sorted(int(record["rows"]) for record in csv.DictReader(handle)) == [3, 15]
    done = subprocess.run(
        [sys.executable, "-m", "lbf.report", "--runs", str(runs), "--results", str(tmp_path / "r2"),
         "--figures", str(tmp_path / "f2")], cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert done.returncode == 2 and "AggregationError" in done.stderr
    done = subprocess.run(
        [sys.executable, "-m", "lbf.report", "--runs", str(runs), "--results", str(tmp_path / "r2"),
         "--figures", str(tmp_path / "f2"), "--allow-mixed-eval-env"], cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert done.returncode == 0 and str(tmp_path / "r2" / "metrics.csv") in done.stdout.splitlines()

    # Another result-code hash: refused with or without the flag.
    code_hash = run.result_code_hash()
    rows.write_text(original.replace(code_hash, "f" * 64))
    for flag in (False, True):
        with pytest.raises(report.AggregationError, match="result-code"):
            report.build(runs, tmp_path / "r3", tmp_path / "f3", allow_mixed_eval_env=flag)
    rows.write_text(original)

    # Rows made on another version of the dataset, or under another split type.
    data_digest = next(iter(set(report.collect(runs)["data_sha256"])))
    rows.write_text(original.replace(data_digest, "d" * 64))
    for flag in (False, True):
        with pytest.raises(report.AggregationError, match="different data digests"):
            report.build(runs, tmp_path / "r3", tmp_path / "f3", allow_mixed_eval_env=flag)
    rows.write_text(original.replace(",standard,grouped,", ",standard,item,"))
    with pytest.raises(report.AggregationError, match="split types"):
        report.build(runs, tmp_path / "r3", tmp_path / "f3")
    assert not (tmp_path / "r3").exists()
    rows.write_text(original)

    # Superseded rows are not read; an empty tree is an error.
    old = runs / "superseded" / "tag" / "syn" / "200" / "1" / "ngram_d8"
    old.mkdir(parents=True)
    (old / "rows.csv").write_text(original.replace(code_hash, "e" * 64))
    assert len(report.collect(runs)) == 18
    with pytest.raises(report.AggregationError):
        report.build(tmp_path / "no-runs", tmp_path / "r4", tmp_path / "f4")

    # Results and figures are never written inside this checkout.
    with pytest.raises(lbf.PathPolicyError):
        report.build(runs, REPO_ROOT / "results", tmp_path / "f5")
    with pytest.raises(lbf.PathPolicyError):
        report.build(runs, tmp_path / "r5", REPO_ROOT / "figures")
    assert not (REPO_ROOT / "results").exists() and not (REPO_ROOT / "figures").exists()
