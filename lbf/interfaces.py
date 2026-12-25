"""# lbf: interfaces

What crosses module boundaries in `lbf/`: objects, array conventions, file
formats, the config and manifest schemas, the metrics columns, and which
module owns which file format. The signatures and docstrings in each module
are the specification; this module holds only this text (it defines nothing).

Rules for changes:

1. Call other modules only through their documented signatures. Do not
   re-implement another module's rule (canonical forms, hashing, sizing,
   quantisation, the guard band) locally, even in a test helper that feeds
   expected values.
2. Tests use synthetic inputs only, and analytic constants only. No test,
   docstring, comment or config in this repository carries a count, digest or
   measured value derived from a real dataset.
3. `import lbf` must stay free of numpy and torch; `lbf.envcheck`, `lbf.run`
   and `lbf.models` must be importable without importing torch.
4. Files are written to a temporary name in the destination directory and
   renamed. Nothing in `lbf/` calls git, starts a process or opens a network
   connection.
5. A change to a file of the result-code hash (section 8) changes the hash
   and makes every finished run stale; `report.py`, `run.py` and `envcheck.py`
   are outside it.

## 1. Modules

| Module | Content |
|---|---|
| `lbf/__init__.py` | names of string kinds and precisions, exception classes |
| `lbf/data.py` | seeds, `StrTable`, canonical forms, groups, `Dataset`, `Split`, per-cell data assertions |
| `lbf/synth_timestamps.py` | timestamp toy generator and its oracle |
| `lbf/bloom.py` | sizing `S`, charged bits `F`, hashing, `BloomFilter`, filter file |
| `lbf/serialize.py` | model file, int8 quantisation, model bits |
| `lbf/encode.py` | alphabets, windows, symbol ids |
| `lbf/models/__init__.py` | `ModelSpec`, `Scorer`, `TrainableModel`, families, plug-ins |
| `lbf/models/char_rnn.py` | per-character GRU/LSTM and its chunked scorer |
| `lbf/models/ngram_lr.py` | hashed n-gram model, character-count control, exact scorer |
| `lbf/train.py` | the training loop, step count, budget flags |
| `lbf/protocol.py` | tau selection, backup, public query path, cell evaluation, ratios, verdicts, break-even |
| `lbf/stats.py` | Clopper-Pearson, cluster bootstrap, reported interval |
| `lbf/report.py` | metrics CSV, aggregation, tables, figures |
| `lbf/run.py` | config, hashes, path policy, manifest, locks, the two stages |
| `lbf/envcheck.py` | thread helper, stage environment, fingerprint, canary probes |
| `lbf/interfaces.py` | this text |
| `scripts/build_d1.py`, `scripts/fetch_d3.py` | dataset builders (the second is the only code that uses the network) |
| `scripts/drive.py` | driver: claims model runs, launches stage processes |

`lbf/train.py` gives "the training loop" of the result-code hash a file of
its own; `lbf/envcheck.py` holds the thread helper and the canary.

## 2. Ownership of formats and call dependencies

Which module calls which:

- `lbf.data` and `lbf.bloom` call no other module of the package;
  `lbf.serialize` likewise.
- `lbf.models` calls `lbf.serialize` (`write_model`, `read_model`,
  `read_model_raw`) and `lbf.encode`.
- `lbf.protocol` calls `lbf.bloom` and, for the public query path only,
  `lbf.data.canonicalize` and a `Scorer`.
- `lbf.report` needs only the rule functions of `lbf.protocol` and
  `lbf.stats`, and `lbf.run.check_output_dir` for its output directories.
- `lbf.run` calls everything; `scripts/drive.py` calls `lbf.run` and
  `lbf.envcheck` and is the only code that starts processes.
- The dataset builders call `lbf.data` and `lbf.run.check_dirs`.

Ownership of on-disk formats:

| File | Written and read by | Format |
|---|---|---|
| model file `model.<f32|i8>.lbfm` | `lbf.serialize` (through `TrainableModel.export`, `lbf.models.load_scorer`) | section 5 |
| filter file `*.lbff` | `lbf.bloom` | section 5 |
| dataset directory | `lbf.data.save_dataset` / `load_dataset` | section 4.2 |
| split directory | `lbf.data.save_split` / `load_split` | section 4.3 |
| `rows.csv`, aggregate CSVs, figures | `lbf.report` (`write_rows` is called by `lbf.run`) | section 9 |
| `manifest.json`, `rescore.json`, `train_curve.csv`, `tau_table.*.csv`, locks, cache files | `lbf.run` | section 8 |
| experiment manifest, stage logs | `scripts/drive.py` | section 8 |
| `configs/canary.json` | digests entered once at the calibration step; read by `lbf.envcheck` | section 10 |

## 3. Conventions

- **Strings** are `bytes` (UTF-8). A list of strings is any `Sequence[bytes]`;
  `lbf.data.StrTable` is one. Raw (not yet canonical) inputs may be `str` or
  `bytes` and exist only at two places: dataset builders and
  `LearnedFilter.query`.
- **Scores** are 1-D `numpy.float32` logits computed from a reloaded model
  file. `tau` and `delta` are float32 values.
- **Digests** (hash values for filters) are `numpy.uint64[N, 2]` with columns
  `(h1, h2)` from `lbf.bloom.hash_digests(strings, seed)`; `h2` is already odd.
  A digest array is valid only for the seed it was computed with.
- **Sizes** are bits (Python `int`) unless the name ends in `_bytes`.
- **Targets** are `fractions.Fraction`; in configs and CSV they are written
  `"a/b"` (`protocol.parse_target`, `format_target`).
- **Seeds.** A run seed fixes everything. Sub-seeds come only from
  `lbf.data.derive_seed(run_seed, purpose)` with the purposes of
  `lbf.data.SEED_PURPOSES`. The Bloom hash seed is the run seed itself.
  Functions below the runner take explicit integer sub-seeds and build
  `numpy.random.Generator(numpy.random.PCG64(seed))`; none uses global random
  state except `lbf.models.build_model` (`torch.manual_seed(init_seed)`).
- **Errors** raised on purpose derive from `lbf.LBFError` (see
  `lbf/__init__.py`). Argument errors are `ValueError` / `TypeError`.
- **Dtypes** in signatures are exact: an implementation rejects another dtype
  instead of converting silently where the docstring lists `ValueError`.

## 4. Objects passed between modules

### 4.1 `StrTable` (`lbf.data`)

`blob: uint8[total bytes]`, `offsets: int64[N + 1]`; a `Sequence[bytes]`.
On disk: `<stem>.bin` (blob) and `<stem>.off.npy`. `digest()` is the SHA-256
over, for each string, an 8-byte little-endian length and the bytes.

### 4.2 `Dataset` (`lbf.data`)

Fields: `name`, `kind`, `keys`, `nonkeys` (each distinct, canonical, ascending
byte order, mutually disjoint), `key_group`, `nonkey_group` (`int64`, ids into
`group_names`), `group_names`, `extras` (name -> `StrTable`, query-only
lists), `meta`.

Dataset directory (under `LBF_DATA` for stored datasets, under the cache for
generated ones):

```
meta.json                 schema, name, kind, counts, sources, grouping, digests
keys.bin  keys.off.npy
nonkeys.bin  nonkeys.off.npy
groups.bin  groups.off.npy          (absent when the dataset has no groups)
key_group.npy  nonkey_group.npy     int64
extra_<name>.bin  extra_<name>.off.npy
```

`meta.json` keys: `schema` (2), `name`, `kind`, `n_keys`, `n_nonkeys`,
`n_groups`, `extras` (name -> count), `counts` (entries read, duplicates
removed, overlap removed, non-ASCII strings, strings with a byte outside the
kind's alphabet; per list), `sources` (list of `{path or url, sha256}`),
`grouping` (`tldextract` version, `include_psl_private_domains`,
`suffix_snapshot_sha256`), `digests` (`keys`, `nonkeys`, each extra:
`StrTable.digest`; for a dataset with groups also `groups` (the digest of the
group-name table), `key_group`, `nonkey_group` (SHA-256 of the int64
little-endian bytes) and `grouping` (SHA-256 of the grouping record as sorted
compact JSON)). The `data_sha256` column of a metrics row is the SHA-256 of
`lbf.run.canonical_json(meta["digests"])`, so it identifies the strings and
their grouping. `load_dataset` verifies every digest and refuses a dataset
grouped with another suffix snapshot than the installed one.

### 4.3 `Split` (`lbf.data`)

`train_idx`, `val_idx`, `test_idx`: sorted `int64` index arrays into
`dataset.nonkeys`; `key_perm`: `int64` permutation of the keys, the key set of
size n being `keys.take(key_perm[:n])`; `stats` (pool sizes, groups per pool,
largest-group shares, `groups_disjoint`, `labels_disjoint`). Split types:
`"grouped"` and `"item"`. When a grouped split is built, the group ids of the
non-keys are recomputed from the strings and must equal the stored ids
(`lbf.data.recomputed_group_ids`); the pools must be disjoint by stored id
and by recomputed registrable domain. On disk: `train_idx.npy`, `val_idx.npy`, `test_idx.npy`,
`key_perm.npy`, `split.json`.

### 4.4 Features and the window table (`lbf.encode`, `lbf.models`)

A model sees strings as *features*: a tuple of numpy arrays with first
dimension N, produced by `featurize(strings)` and identified by `feature_id`.
All built-in models use the window table `(raw, length)` of
`lbf.encode.windows`:

- `raw: uint8[N, L]`: the kept bytes of each string right-aligned, zeros
  before them (left padding);
- `length: int32[N]`: number of real bytes, `min(len(string), L)`.

Recurrent models map it to symbol ids with `encode.to_symbols` (0 padding,
1 unknown, `2 + i` for `alphabet[i]`); linear models read the raw bytes. The
feature id is `"win-<kind>-<L>"`. Hosts keep the last 64 bytes, URLs the first
128, timestamps 19.

### 4.5 `Scorer` and `TrainableModel` (`lbf.models`)

`TrainableModel`: a `torch.nn.Module` with `feature_id`, `featurize`,
`forward(*feature_tensors) -> float32[B]` and `export(path, precision)`.
`Scorer`: built from a model file by `lbf.models.load_scorer(path)`, with
`header`, `model_bits`, `kind_name`, `feature_id`, `featurize`,
`score_features(*features) -> float32[N]` and `score(strings)`. Every score
the protocol uses comes from a `Scorer`. Recurrent scorers run chunks of
exactly 256 rows, a short chunk padded by repeating its last row.

A plug-in model is a `lbf.models.ModelPlugin` registered by a module's
`register()` (runner argument `--plugin MODULE`); it brings its own model-type
id (128..255), tensor layout, trainable model, scorer and featurisation.

### 4.6 Protocol objects (`lbf.protocol`)

- `Candidate`, `Selection`: threshold candidates and the chosen tau with B,
  n_b, m, k and T. Computed from key scores and validation scores only.
- `PoolScores(scores, digests)`; `TestPool` adds `group_local: int32[N]`,
  `group_sizes: int64[G]`, `boot_counts: uint8[R, G]`,
  `boot_denominators: int64[R]` (from `lbf.stats`).
- `CellInputs` -> `evaluate_cell` -> `CellResult(status, selection, backup,
  baseline_target, baseline_hat, metrics)`; `metrics` has exactly the keys of
  `protocol.CELL_METRICS`.
- `LearnedFilter(scorer, backup)`: the public query path
  (`query(raw strings) -> bool[N]`), loadable from a model file and a filter
  file; `check_zero_false_negatives` runs through it.
- `BreakEven`: result of `break_even(ns, verdicts)`.

### 4.7 Statistics arrays (`lbf.stats`)

Local group indices come from `index_pool_groups(group_ids_of_pool)`.
`bootstrap_counts(G, seed) -> uint8[2000, G]` is drawn once per (dataset,
seed, pool) and cached; `bootstrap_denominators` once per pool; a cell calls
`cluster_interval(fp_groups, fp_counts, counts, denominators)` and touches
only the groups that hold a false positive.

## 5. File formats

All integers little-endian.

Model file: 16-byte header, then the tensors.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `u32`, the bytes `LBFM` |
| 4 | 1 | version `u8` = 1 |
| 5 | 1 | model type `u8`: 1 GRU, 2 LSTM, 3 n-gram, 4 character-count, 128..255 plug-in |
| 6 | 1 | precision `u8`: 0 float32, 1 int8 |
| 7 | 1 | alphabet id `u8`: 1 host, 2 URL, 3 timestamp, 128..255 plug-in |
| 8 | 2 | embedding size `u16` (log2 D for the n-gram model, 0 for character-count) |
| 10 | 2 | hidden size `u16` (0 for the linear models) |
| 12 | 2 | window length `u16` |
| 14 | 2 | reserved `u16` = 0 |

Tensors, row-major, in this order. Recurrent: `embedding (A, E)`,
`weight_ih (gH, E)`, `weight_hh (gH, H)`, `bias_ih (gH)`, `bias_hh (gH)`,
`out_weight (1, H)`, `out_bias (1)`; g = 3 (GRU) or 4 (LSTM), PyTorch gate
order. N-gram: `weight (2^log2D)`, `bias (1)`. Character-count: `weight (A)`
with index 0 the coefficient of the window length and index s the coefficient
of the count of symbol id s; `bias (1)`. A is the number of symbol ids of the
alphabet (41, 61, 15).

float32 file: 32 bits per parameter. int8 file: a tensor with more than one
element is one float32 scale followed by its int8 values; a tensor with one
element is a float32 value, as in a float32 file. Quantiser:
`scale = float32(max|w|) / float32(127)`, `q = clip(rint(w / scale), -127,
127)` (float32 division, ties to even), all-zero tensor -> scale 0 and zeros;
dequantised weight `float32(q) * scale`. Model bits M = 8 x file bytes. A file
whose length disagrees with its header is rejected.

Filter file (baseline and backup alike): 32-byte header, then `ceil(m / 8)`
bytes.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `u32`, the bytes `LBFF` |
| 4 | 2 | version `u16` = 1 |
| 6 | 2 | k `u16` (0 iff m = 0) |
| 8 | 8 | m `u64` |
| 16 | 8 | hash seed `u64` |
| 24 | 4 | tau `f32` (NaN for a plain filter) |
| 28 | 4 | delta `f32` (0.0 for a plain filter) |

Hashing: `d = xxh3_128(string, seed)`, `h1` = low 64 bits, `h2` = high 64 bits
with the lowest bit set, probe i = `((h1 + i*h2) mod 2^64) mod m`; bit j is
mask `1 << (j & 7)` of byte `j >> 3`; bits at positions m and above are zero.
Charged bits = 8 x file bytes = `256 + 8 * ceil(m / 8)`. The number of
inserted keys is not in the file; it is in the row (`n_b`, or `n` for a
baseline) and the manifest.

## 6. Protocol arithmetic that must not vary between implementations

- `S(n, B)`: `m_k = ceil(-k n / log1p(-B^(1/k)))` in float64 for k = 1..32,
  smallest m, ties to the smaller k; `S(0, B) = (m, k) = (0, 0)`; B outside
  (0, 1) raises.
- Candidates: `c = floor(j a N_val / (50 b))` in integers, j = 1..49;
  `tau_q` = the (c+1)-th largest validation score; `Fp_val` counted strictly
  above tau.
- `B = (a N - b c_fp) / (b (N - c_fp))` as an exact rational, converted to
  float64 once; feasible iff `c_fp * b < a * N`.
- Model part of a query: float32 `score > tau`. Backup set: float64
  `score <= tau + delta` with tau and delta the float32 values.
- `T = M + F(n_b, B)`; tau* = argmin T over feasible, de-duplicated
  candidates, ties to the larger tau.
- Baseline self-check: `|fp/N - a| <= 4 sqrt(a (1 - a) / N) + r a` with `a`
  the analytic FPR and r = 6% at n >= 20,000 keys, 20% below.

## 7. Config (JSON, schema 1)

Every key is required; unknown keys are rejected. The config hash is the
SHA-256 of the canonical JSON of the whole object (`lbf.run.config_hash`).

| Key | Type | Meaning |
|---|---|---|
| `schema` | int | 1 |
| `name` | str | experiment name (`[a-z0-9_]+`); the `experiment` column and the name of the experiment manifest |
| `reporting` | bool | a reporting config does not start without a code commit id; a config that is not one does not start at a seed of `lbf.run.REPORTING_SEEDS` (`lbf.run.check_startable`). Validation accepts both, so a draft of a reporting config can be checked |
| `variant` | str | `"standard"`, or `"unseen"`: the filter is built for K_n as usual, the model is trained on all other keys (`lbf.run.key_sets`); steps, key epochs and budget flag follow the number of keys trained on; `"all"` is not a key count; the runs live under `runs/<dataset>.unseen/` (`lbf.run.run_tree`); the sample of key-source strings outside the filter then consists of keys the model was trained on, and the scores of all training keys are cached as the set `trained_keys` |
| `label` | str | free text on one line, copied to the `label` column |
| `dataset` | object | see below |
| `split` | object | `{"type": "grouped" | "item"}` |
| `seeds` | list[int] | run seeds, distinct, each in `[0, 2**64)` |
| `key_counts` | list[int or `"all"`] | key grid, distinct entries; `"all"` is the whole key list. A count above the key list is a data-assertion halt, not a config error (the config is validated without reading data) |
| `targets` | list[str] | target FPRs as `"a/b"` |
| `delta` | number | guard band (rounded to float32 once) |
| `models` | list[object] | model entries, see below |
| `training` | object | `epochs`, `min_steps`, `max_steps`, `batch_keys`, `batch_nonkeys`, `lr`, `flag_epochs_below` (int or null), `flag_floor` (bool), `log_every` |
| `runtime` | object | exactly `threads` (must be 1), `score_chunk` (must be 256), `train_vars`, `eval_vars` (the frozen watched variables of each stage: objects of strings whose names start with a watched prefix), `throughput_reference` (model name of this config -> positive sequences/s; a model without an entry has no guard) |
| `keep_filters` | `"all"`, `"none"` or list | which filter files stay on disk; a list holds selectors `{"n", "seed", "model"}`. Header fields and SHA-256 of every filter are recorded regardless |

`dataset` kinds:

| `kind` | Other keys | Result |
|---|---|---|
| `"stored"` | `name`, `path` (relative to `LBF_DATA`) | `data.load_dataset` |
| `"random_half"` | `name`, `path` (a `StrTable` stem under `LBF_DATA`), `string_kind`, `data_seed` | nothing-learnable control |
| `"timestamps"` | `name`, `data_seed`, `n_keys`, `n_nonkeys`, `n_w` | the timestamp toy, ungrouped, extra list `"w"` |
| `"synthetic_hosts"` | `name`, `data_seed`, `n_keys`, `n_nonkeys`, `learnable` | synthetic hostnames (tests) |

`data_seed` is an integer, or `"run"` for `derive_seed(run_seed, "data")`.
The block is validated by `lbf.data.check_dataset_spec` (kind, fields, a
relative `path`); the dataset name `superseded` is reserved (section 8).

Model entry: `name` (`[a-z0-9_]+`, unique), `type` (`gru`, `lstm`, `ngram`,
`charcount`, `plugin`), the sizes the type needs (`embedding` and `hidden`;
`log2_d`; none), `precisions` (non-empty sub-list of `["float32", "int8"]`),
and optionally `window`, `key_counts`, `plugin`, `options`.

`configs/smoke.json` is the config of the end-to-end smoke run (one
development seed, all keys, one recurrent and one n-gram model; not a
reporting config, so it names no reporting seed). Its dataset is read from
`LBF_DATA`.

## 8. Run outputs, manifest, cache, locks

A model run is one model at one (dataset, n, seed). It is two processes, the
training stage and the evaluation stage (`lbf.run.train_stage`,
`eval_stage`), each started with the frozen variables of its stage.

Run directory: `$LBF_OUT/runs/<dataset name>/<n>/<seed>/<model name>/`, with
`n` the resolved key count (never `"all"`). For a variant other than the
standard one the first component is `<dataset name>.<variant>`
(`lbf.run.run_tree`); lock names and the cached score directories carry the
variant in the same way, so two variants never share a run directory.

```
manifest.json
model.f32.lbfm   model.i8.lbfm        one per precision of the model
train_curve.csv                       step, loss, accuracy, lr
tau_table.<f32|i8>.csv                lbf.report.TAU_TABLE_COLUMNS: target, j, tau, fp_count, fp_val, n_b, fn,
                                      feasible, backup_fpr, m, k, total_bits (every candidate of every target
                                      that was run, then the ROC grid with an empty target)
rows.csv                              lbf.report.COLUMNS; one row per precision and target
rescore.json                          outcome of the last --rescore (not listed in the manifest)
filters/<f32|i8>_<a>-<b>.lbff             backup filter of a kept cell
filters/base_<a>-<b>_target.lbff          baseline sized at the target (the same file for both precisions)
filters/<f32|i8>_<a>-<b>_base_hat.lbff    baseline sized at the cell's measured rate
```

The key set of a cell is `key_perm[:n]` of the seed's split, so key sets are
nested along the key grid.

Per-run `manifest.json` (schema 1): `schema`, `status` (`"trained"` or
`"complete"`), `experiment`, `config_hash`, `code_hash`, `code_commit` (or
null), `reporting`, `run` (`dataset`, `n`, `n_config`, `seed`, `model`),
`model` (the spec and its `feature_id`), `dataset` (`name`, `kind`,
`n_keys_total`, `digests`, `data_sha256`), `split` (`type`, `stats`),
`training` (`steps`, `key_epochs`, `budget_flag`, `init_seed`, `batch_seed`,
`wall_s`, `seqs_per_s`, `stage_wall_s`), `files` (name -> `{bytes, sha256}`
for every file kept in the directory except the manifest and
`rescore.json`), `filters` (list of `{precision, target, role, m, k, seed,
tau, delta, n_inserted, bytes, sha256, kept}` with role `backup`,
`baseline_target` or `baseline_hat`), `checks` (`data`, `sizes`, and
`zero_fn`: per precision and target the `ZeroFNReport` fields),
`evaluation` (`wall_s`, `rows`, `filters_kept`), `train_fingerprint`,
`eval_fingerprint` (section 10, each with `probe_source`), `started_utc`,
`trained_utc`, `finished_utc`. A run is finished iff its manifest says
`complete` with the current config hash and result-code hash and every listed
file is present with the recorded size (`lbf.run.run_status`). A run whose
manifest says `trained` resumes at the evaluation stage.

`data_sha256` identifies the data a row was computed from: the SHA-256 of the
canonical JSON of the dataset's digests (string lists and grouping, 4.2).

A stage that finds a run directory of another config hash or result-code
hash starts the run again. If that directory holds rows it is first moved to
`$LBF_OUT/runs/superseded/<code hash[:12]>-<config hash[:12]>/<dataset>/<n>/<seed>/<model>/`,
so superseded rows are kept; `lbf.report.collect` does not read that
directory. A run directory that holds the rows of another experiment (another
config `name`) is not replaced: the stage refuses to start, because two
experiments on the same (dataset name, n, seed, model) would overwrite each
other. Such experiments need different dataset names.

Zero false negatives: every cell that is built is queried through the public
path (`LearnedFilter.load` on the files just written, then
`check_zero_false_negatives`), on all keys of the cell.

Assertions of a stage, each a halt condition: the per-cell data assertions
(`data.check_cell`) in both stages; the charged size of a cell equals
8 x (model-file bytes + filter-file bytes) on disk
(`lbf.run.assert_charged_bits`); the baseline self-check; zero false
negatives; the throughput guard (training slower than 50% of the model's
`runtime.throughput_reference`).

Rescore (`eval --rescore`) regenerates the evaluation of a complete
run in a scratch directory inside the run directory and overwrites nothing.
If the evaluation environment measured now equals the one recorded in the
rows (and does not differ from the canary file when one is given), every
filter digest and every row, timings excepted (`lbf.run.TIMING_COLUMNS`),
must be equal; a difference is a halt condition. Otherwise each cell is
rebuilt from its recorded header fields (tau, delta, m, k, seed): it must
pass the zero-false-negative check, and its `n_b` and false-positive counts
must agree with the recorded ones within max(3, 0.1%). The outcome is written
to `rescore.json` (`mode`, `eval_env`, `recorded_eval_env`, `canary`, and the
compared cells).

Experiment manifest `$LBF_OUT/runs/<dataset name>/experiment.<name>.json`
(under `<dataset name>.<variant>` for a variant other than the standard one)
(driver): the config verbatim, `config_hash`, `code_hash`, `code_commit`,
`reporting`, `model_runs`, `model_runs_complete`, `expected_rows`,
`complete`, and one record per driver invocation: start and end time,
workers, both probe fingerprints with their comparison against the canary
file, the model runs it finished and those that failed, its exit status.

Local to a machine, under `$LBF_OUT` but outside `runs/`:

- Locks: `locks/<dataset>__<n>__<seed>__<model>.lock`, JSON
  `{"pid", "start_time", "proc_start"}` (`proc_start`: the owner's start time
  in clock ticks from `/proc`, or null). A lock is reclaimed when its pid is
  dead, when it is older than 3 h, when it cannot be read, or when the pid is
  alive but started at another time than recorded. Claims are serialised by
  an advisory lock on `locks/.guard`; a lock is released only by its owner.
- Stage logs: `logs/<dataset>__<n>__<seed>__<model>.<stage>.log`.
- Pause flag: `PAUSE` or `PAUSE.<worker>`; a paused worker finishes its model
  run and claims no other.

Cache (`$LBF_CACHE`, never inside a git work tree; everything in it can be
regenerated):

```
generated/<dataset name>-<key>.json            pointer to the cache root of a generated dataset
<dataset name>-<data_sha256[:12]>-<code_hash[:12]>/
    dataset/                                   generated kinds only (dataset directory)
    features/<feature_id>/<list>.<i>.npy       list = keys, nonkeys, extra_<name>; and <list>.json
    seed<seed>/split-<type>/                   split directory
    seed<seed>/digests_<list>.npy              uint64[N, 2]
    seed<seed>/random_digests.npy
    seed<seed>/boot_test-<type>.npy            uint8[R, G]   and  .den.npy  int64[R]
    seed<seed>/scores/<n>/<model>/<f32|i8>/<set>.npy    float32; set = keys, val, test, uninserted, extra_<name>
```

The cache root carries the result-code hash, so a code change never reads an
array computed by other code. Bootstrap units are the groups of a grouped
split and the items of an item split. The evaluation stage always computes
scores from the model file; the score arrays in the cache are a record
(`meta.json` beside them names the run), not an input. Cache entries are
created under a temporary name and renamed, so concurrent workers can share
the cache; stage processes memory-map them. A cached split is verified
against its recorded digests and then against the per-cell assertions.

Result-code hash: SHA-256 over `data.py`, `encode.py`, every `models/*.py` in
path order, `serialize.py`, `bloom.py`, `protocol.py`, `stats.py`, `train.py`;
per file: relative POSIX path, a zero byte, 8-byte little-endian length,
content.

Path policy (`lbf.run.check_dirs`): `LBF_OUT` and `LBF_DATA` must not lie in
the work tree of the running code nor in any work tree that is a copy of the
public repository (`lbf.run.is_public_tree`): a tree whose origin is the
public repository, a tree whose origin is a path on this file system that
leads to such a tree (a clone of a clone, followed for at most
`PUBLIC_ORIGIN_DEPTH` steps; a longer chain is refused), or any checkout of
this code whatever remote it names (`lbf.run.holds_this_package`).
`LBF_CACHE` must not lie in any git work tree. Work trees and their origin
are found by reading files (`.git`, a `gitdir:` file, its `commondir`, the
`config`), never by calling git; repository names are compared as exact
normalised `owner/repo` strings.
`lbf.run.check_output_dir(path)` applies the output rule to one directory;
`lbf.report.build` uses it for the results and figures directories.

Exit status of `python -m lbf.run`, `python -m lbf.report` and
`scripts/drive.py`: 0 success; 2 config, environment or path-policy error
(also: aggregation refused); 3 halt condition (false negative, baseline
self-check, size assertion, data assertion, rescore difference, throughput
guard, a re-query score that differs although chunk invariance was
reported); 1 anything else. A driver stopped by a signal ends its stage
processes, releases its locks and exits with 128 + the signal number. A
stage that ends with status 2 or 3 stops the driver, which claims no further
model run and exits with that status. A stage that fails otherwise is not
retried in the invocation; the other model runs go on and the driver exits
with status 1.

## 9. Metrics row

One row per (dataset, n, seed, model, precision, target); the header is
`lbf.report.COLUMNS` = `ID_COLUMNS + MODEL_COLUMNS + protocol.CELL_METRICS +
PROVENANCE_COLUMNS`. Empty field = undefined. Booleans 0/1. Floats in `repr`
form. A cell that was not run (count rule) or has no feasible threshold still
has a row, with its `status`.

Identity:

| Column | Type | Meaning |
|---|---|---|
| `experiment`, `dataset`, `variant`, `split_type` | str | from the config |
| `n` | int | number of keys of the cell |
| `seed` | int | run seed |
| `model`, `model_type`, `precision` | str | model name, type, `float32` or `int8` |
| `family` | str | `lbf.models.family_of`; empty for no family |
| `eps_target` | str | target FPR `a/b` |
| `label` | str | free text |

Model, training and pools:

| Column | Type | Meaning |
|---|---|---|
| `model_bits` | int | M = 8 x model file bytes |
| `steps`, `key_epochs`, `budget_flag` | int, float, str | training budget; flag is `""` or a `+`-joined subset of `cap`, `epochs`, `floor` |
| `n_keys_total` | int | size of the key population |
| `n_train`, `n_val`, `n_test` | int | realised pool sizes |
| `val_top_group_share`, `test_top_group_share` | float | largest group's share of the pool |
| `train_seqs_per_s` | float | training throughput of the model run |
| `train_wall_s`, `eval_wall_s` | float | wall time of each stage process |

Cell (`protocol.CELL_METRICS`):

| Column | Type | Meaning |
|---|---|---|
| `status` | str | `ok`, `infeasible`, `not run` |
| `count_status` | str | `reportable`, `low precision`, `not run` |
| `cluster_status` | str | `ok`, `cluster-limited` |
| `tau`, `delta` | float | chosen threshold and guard band (float32 values) |
| `fp_val` | float | model FPR on validation non-keys at tau |
| `backup_fpr` | float | B(tau) |
| `n_b`, `fn` | int, float | keys in the backup filter (with the guard band), and `n_b / n` |
| `backup_k`, `backup_m` | int | backup filter probes and bits |
| `filter_bits` | int | 8 x filter file bytes |
| `filter_sha256` | str | SHA-256 of the filter file |
| `total_bits` | int | T = `model_bits + filter_bits` |
| `val_fp_model`, `val_fp_backup` | int | validation non-keys accepted by the model; rejected by the model but accepted by the backup filter |
| `test_fp_model`, `test_fp_backup` | int | the same on the test non-keys |
| `eps_hat` | float | `(test_fp_model + test_fp_backup) / n_test` |
| `eps_boot_lo`, `eps_boot_hi` | float | cluster-bootstrap 95% interval |
| `eps_cp_lo`, `eps_cp_hi` | float | Clopper-Pearson 95% interval |
| `eps_lo`, `eps_hi` | float | reported interval (the wider at each end) |
| `target_attained` | bool | target inside `[eps_lo, eps_hi]` |
| `fp_top1_share`, `fp_top5_share`, `fp_groups` | float, float, int | concentration of test false positives over groups |
| `rho` | float | T / file bits of the baseline built at `S(n, eps_hat)`; empty if `eps_hat = 0` |
| `rho_plus`, `rho_minus` | float | T / F(n, eps_hi); T / F(n, eps_lo), 0 when `eps_lo = 0` |
| `rho_target` | float | T / file bits of the baseline built at `S(n, target)`. Secondary: the selected threshold realises more than the target on average (see `protocol.select_threshold`), so this ratio is optimistic for the learned filter; it enters no verdict |
| `total_bits_fuse`, `rho_fuse`, `rho_fuse_plus`, `rho_fuse_minus` | float | the same against the idealised fuse-class line (c = 1.125), backup costed with c |
| `total_bits_info`, `rho_info`, `rho_info_plus`, `rho_info_minus` | float | the same against the information bound (c = 1) |
| `backup_only`, `backup_only_plus`, `backup_only_minus` | float | `(T - M)` over F(n, eps_hat), F(n, eps_hi), F(n, eps_lo) |
| `backup_bits_per_key`, `bloom_bits_per_key`, `n_star` | float | g, b and the structural break-even `M / (b - g)`; `inf` means none |
| `cond_lhs`, `cond_rhs`, `cond_holds` | float, float, bool | the per-cell size condition with the test model FPR, `fn` and `backup_m / n_b` |
| `seed_win`, `seed_lose` | bool | `rho_plus < 1`; `rho_minus > 1` |
| `base_target_k`, `_m`, `_bits`, `_fpr_analytic`, `_sha256` | | baseline built at `S(n, target)`: size, analytic FPR, file digest |
| `base_target_fp_test`, `_fpr_test`, `_test_cp_lo`, `_test_cp_hi` | int, float, float, float | its false positives among the test non-keys, the measured rate `fp / n_test` and the Clopper-Pearson 95% interval of that rate |
| `base_target_fp_random`, `_fpr_random`, `_random_cp_lo`, `_random_cp_hi` | int, float, float, float | the same among the `n_random` random strings |
| `base_hat_*` | | the same for the baseline built at `S(n, eps_hat)` |
| `n_random` | int | number of random strings queried |
| `selfcheck` | str | `pass` (a failing baseline halts before any row is written) |
| `uninserted_n`, `uninserted_present` | int | sample of key-source strings outside the cell's key set, and how many are answered present |
| `w_n`, `w_present` | int | in-window non-keys of the timestamp toy, and how many are answered present |

Environment and provenance:

| Column | Type | Meaning |
|---|---|---|
| `train_env`, `eval_env` | str | first 12 hex digits of the canary digests of each stage |
| `chunk_invariant` | bool | probe 2 in the evaluation stage |
| `aten_capability`, `cpu_model` | str | from the evaluation fingerprint |
| `config_hash`, `code_hash` | str | config hash and result-code hash |
| `code_commit` | str | commit the run checkout was pinned to; empty outside reporting runs |
| `data_sha256` | str | digest of the dataset's list digests |

Variant-specific measurements (the unseen-keys experiment, shift sets) get
their own CSV files when their step is implemented; they do not add columns
here.

## 10. Environment and threads

- `lbf.envcheck.set_single_thread(strict_env=False)`: the one thread helper.
  Sets `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`,
  `torch.set_num_interop_threads(1)` (skipped when already 1), verifies.
  `tests/conftest.py` calls it; every entry point calls it with
  `strict_env=True` before any tensor work. Calling it twice is fine.
- Watched variables: every variable starting with `OMP_`, `MKL_` or `ATEN_`.
  A stage process must have exactly the frozen set
  (`envcheck.assert_stage_environment`): by default training
  `{"OMP_NUM_THREADS": "1"}`, evaluation `{"OMP_NUM_THREADS": "1",
  "MKL_CBWR": "COMPATIBLE"}`; a config's `runtime.train_vars` and
  `runtime.eval_vars` replace the defaults. The driver builds the child
  environment with `envcheck.stage_environment`.
- Fingerprint (`envcheck.fingerprint(stage)`), written to the manifest by each
  stage: `stage`, `cpu_model`, `avx2`, `avx512f`, `mkl` (the lines of the
  torch build description that mention MKL; of its build-settings line only
  the MKL settings), `aten_capability`, `env`, `torch_threads`,
  `interop_threads`, `python`, `torch`, `numpy` (these twelve are
  `envcheck.STATIC_FINGERPRINT_FIELDS`), and the probe results `digest`,
  `env_id`, `chunk_invariant`.
- Canary: `canary_model()` (fixed-seed GRU, E = 32, H = 16, host alphabet) and
  `canary_strings()` (10,000 fixed-seed strings generated in code). Probe 1:
  logits digest (evaluation), weights digest after 300 steps (training).
  Probe 2: chunk invariance (in order, permuted, first 200 singly).
  `envcheck.eval_probes()` runs both evaluation probes on one scorer.
- Who runs the probes. The driver runs each stage's probes once per
  invocation, in a process started with that stage's variables, and passes
  the two fingerprints to its stage processes (`--probes FILE`). A stage
  process accepts them only if its own static fingerprint equals the recorded
  one field for field (`envcheck.same_static_environment`); otherwise the
  stage refuses to start. A stage started without `--probes` runs the probes
  itself. The manifest records which (`probe_source`).
- `configs/canary.json`: `{"schema": 1, "train_env": <12 hex or null>,
  "eval_env": <12 hex or null>}`. The file holds nulls until the environment
  is frozen at the calibration step; a comparison against a null reports
  `unfrozen`. New runs may be made on a host whose digests differ from the
  canary (the driver prints and records the comparison); rows of different
  `eval_env` are combined only with the report's flag.
- Bit-identity assertions (model tests, the zero-false-negative re-query,
  run determinism) are gated on probe 2 in the running process, never on the
  lock file; a skipped assertion is reported.

## 11. Command lines

```
python -m lbf.envcheck --stage {train,eval} [--config PATH] [--canary PATH] [--no-probes]
python -m lbf.run list  --config PATH
python -m lbf.run train --config PATH --n N --seed S --model NAME [--commit ID] [--plugin MODULE]... [--probes FILE]
python -m lbf.run eval  --config PATH --n N --seed S --model NAME [--commit ID] [--plugin MODULE]... [--probes FILE] [--rescore] [--canary PATH]
python -m lbf.report --runs DIR --results DIR --figures DIR [--allow-mixed-eval-env]
python scripts/build_d1.py [--input DIR] [--name d1]
python scripts/fetch_d3.py {fetch,build,verify} [--only NAME]...
python scripts/drive.py --config PATH [--workers N] [--max-minutes M] [--commit ID] [--plugin MODULE]... [--canary PATH] [--rescore] [--report]
```

`--n` is a key count of the config (an integer or `all`). A stage process
must be started with the frozen variables of its stage (section 10); the
driver does this, and `python -m lbf.envcheck --stage S --config PATH` checks
a shell. `LBF_OUT`, `LBF_DATA` and `LBF_CACHE` are required by the runner and
the driver; the builders need `LBF_DATA`.

The package is not installed into the environment: code is imported from the
checkout it runs in (`python -m ...` from the repository root; the scripts add
the repository root to `sys.path`; pytest uses `pythonpath = ["."]`).

`scripts/drive.py --report` builds the report of the config's experiment
from its rows under `$LBF_OUT/runs` into `$LBF_OUT/results/<experiment>` and
`$LBF_OUT/figures/<experiment>` when its invocation leaves every model run of
the config complete, so one command takes a config to a metrics table and
figures. It calls `python -m lbf.report --config`, which takes the rows of
that experiment only and requires them to be exactly the config's grid under
its config hash; the driver compares the row count with the experiment
manifest as well.

What `lbf.report` combines (`check_combinable`): one result-code hash; one
`data_sha256` per dataset name; one config hash and one split type per
(dataset, variant); one `eval_env` unless `--allow-mixed-eval-env`. The
tables and figures form their cells from (dataset, variant, n, target, ...)
and never from the experiment, so without these rules the rows of two
experiments, or of two stored versions of a dataset, would be pooled as seeds
of one cell. A run tree that holds several experiments on one dataset name
is reported one experiment at a time (`--experiment NAME` or `--config
FILE`).

Resume (`lbf.run.run_status`): a run directory counts as trained or complete
only under the same config hash, result-code hash and `data_sha256` as the
dataset has now (`lbf.run.current_data_digest`, taken by the driver once per
invocation). A stored dataset replaced under the same name therefore makes
its runs "not done": they are run again and their rows move to
`runs/superseded/`.

Every stage process the driver starts is given `--driver-pid` and ties itself
to that process (`lbf.run.tie_to_parent`): when the driver ends, however it
ends, its stage processes end too. A lock left by a killed driver therefore
has no writer behind it when another driver reclaims it.

`lbf.report.build` writes, into the results directory: `metrics.csv` (the run
files' rows, line for line), `env_pairs.csv`, and per baseline (`bloom`,
`fuse`) `config_table.<baseline>.csv`, `family_table.<baseline>.csv`,
`family_table.<baseline>.common.csv`, `break_even.<baseline>.csv`; into the
figures directory: `pareto.<dataset>.n<n>.png`,
`ratio.<dataset>.<a>-<b>.<baseline>.png` (datasets with at least two key
counts) and `roc.<dataset>.n<n>.seed<seed>.png`. Tables and the Pareto and
ratio figures are functions of `metrics.csv` alone; the ROC figure reads the
per-run threshold tables.

## 12. Design decisions made here

Choices that are fixed here.

1. Canonical forms work on bytes: ASCII-only lower-casing (`bytes.lower`),
   ASCII whitespace stripping (`bytes.strip`); bytes of 0x80 and above are
   never changed. `str` input is encoded as UTF-8 first.
2. Canonical lists are stored in ascending byte order, so a list is a function
   of its set of strings. List digest: SHA-256 over length-prefixed strings.
3. Host of a canonical string for grouping: `data.url_host` (cut at the first
   `/`, `?`, `#`; user-info and port removed). A host with no registrable
   domain is its own group, labelled by the host itself. If such a label ever
   coincided with a registrable domain the two groups would merge, which can
   only make the split more conservative.
4. Group dealing: groups of a stratum in ascending id order, permuted by the
   seeded generator; fill ratios compared exactly by cross-multiplication with
   integer weights (2, 1, 2); a tie is broken by one draw among the tied pools
   in the order train, validation, test. An item split is the same algorithm
   with every item its own group.
5. Sub-seeds: `derive_seed(run_seed, purpose)` = first 8 bytes (little-endian)
   of SHA-256 of `"lbf:<run_seed>:<purpose>"`.
6. Timestamp toy: the range is half-open (the end date is excluded); time is
   naive; keys and W are one draw of distinct in-window seconds, split at
   random. Whether a generated dataset is redrawn per run seed
   (`"data_seed": "run"`) or fixed (an integer) is a config choice.
7. `S(0, B)` is `(m, k) = (0, 0)`; `B` is validated even when n = 0. The
   sizing formula is evaluated in float64 exactly as written in section 6.
8. Filter file: magic `LBFF`, version 1; a plain filter stores delta 0.0;
   bits at positions m and above must be zero and are checked on read.
9. Model file: magic `LBFM`, version 1; type, precision and alphabet ids as in
   section 5; ids 128..255 reserved for plug-ins.
10. Symbol ids: 0 padding, 1 unknown, then the alphabet in the order of the
    constants in `lbf/encode.py`. The padding symbol has an ordinary learned
    embedding row (no `padding_idx`).
11. The logit is the linear layer applied to the hidden state after the last
    window position (the last real character, because padding is on the left).
12. Models see strings only through `featurize` / features with a
    `feature_id`, so a plug-in may use its own featurisation and the runner
    can cache features generically.
13. Training: Adam with PyTorch defaults; `CosineAnnealingLR(T_max=steps,
    eta_min=0)` stepped after every optimiser step; per step the key indices
    are drawn before the non-key indices; curve record every 100 steps.
14. Budget-limited flags are computed from two config fields
    (`flag_epochs_below`, `flag_floor`) that record the outcome of the budget
    test, plus the cap rule.
15. tau and delta are float32; the guard-band comparison is done in float64;
    B is an exact rational converted once (section 6).
16. Every grid cell has a row: `status` distinguishes `ok`, `infeasible` and
    `not run`.
17. Ratio conventions: an interval end of 1 or more gives an
    infinite ratio (never a win); `n_star = inf` encodes "none".
18. Cluster rule read literally: a cell with no test false positive has fewer
    than 30 contributing groups and is cluster-limited.
19. Bootstrap counts: per resample `bincount(rng.integers(0, G, G))`; interval
    ends by `numpy.quantile` with linear interpolation.
20. Random query strings for the baseline self-check: consecutive 16-byte
    slices of the seeded generator's byte stream.
21. Zero-false-negative check: all keys in a seeded permutation in one call,
    then a seeded sample of 200 one at a time. A re-query score that differs
    from its build score while chunk invariance is reported raises
    `lbf.EnvironmentMismatch`.
22. Baseline self-check is two-sided, with the binomial standard deviation
    taken at the analytic FPR.
23. Break-even text forms are fixed in `protocol.BreakEven`; a sweep with
    neither a "loses" nor a "wins" cell has both ends `"unresolved"`.
24. Config: every key required, unknown keys rejected, hash over the whole
    object. Schema 1 knows the variants `standard` and `unseen`.
25. Locks and the pause flag live outside `runs/`. The throughput guard is
    applied when training ends, against `runtime.throughput_reference`.
26. The reference-line constant for the classical Bloom filter is the literal
    1.4427.
27. A synthetic hostname dataset kind (`synthetic_hosts`) exists so that the
    grouped path can be tested end to end without any data file.
28. CSV conventions of section 9 (empty field for undefined, 0/1 booleans,
    `repr` floats).
29. The fixed sample of un-inserted key-source strings is the tail of the
    seed's key permutation: `key_perm[max(n, K - 50000):]`. It is the same
    strings for every n up to `K - 50000` and needs no extra seed.
30. `lbf.data.sample_indices` is the only general sampler without replacement
    and raises when asked for more items than exist; nothing is padded.
31. Filters and files: the filter header
    accepts a NaN, finite or infinite tau and a finite delta of at least 0; a
    file whose header does not re-serialise to the same bytes is refused;
    `BloomFilter` equality compares file bytes; `hash_digests` raises
    `TypeError` for a non-bytes element. Model-file readers refuse non-finite
    values or scales, a negative scale, the int8 value -128 and a zero scale
    with non-zero values. A one-element tensor is stored as float32 in an
    int8 file. `build_filter` does not look for duplicate digests:
    distinctness of the keys is the per-cell data assertion.
32. k of the sizing rule is not always the floor or ceiling of log2(1/B):
    at very small n, ties on the integer m go to a smaller k. The code
    implements the definition of section 6.
33. Scorers are built only from a model file (`from_file`); constructing one
    directly raises `TypeError`. `lbf.encode.resolve_window` and
    `check_window_table` are public helpers shared by the model modules. The
    int8 n-gram score accumulates in integers and refuses a sum beyond 2^24.
34. Undefined cell metrics are empty fields, not zeros: at a measured rate of
    0 the point ratios; the size condition when the backup filter is empty;
    the group shares when there is no test false positive. An infeasible
    cell fills only its status, the target-sized baseline and the self-check.
    In the standard selection no candidate is infeasible (the counted
    validation rate is below the target by construction).
35. The driver, not the stage, decides what runs next: model runs are claimed
    in the order of `enumerate_model_runs` (seed, key count, model); a
    reporting config needs `--commit`, and a stage refuses to evaluate a
    model trained at another commit id.
36. `--rescore` applies to complete runs only and skips a run whose
    `rescore.json` already names the evaluation environment of the
    invocation.
37. Tables (`lbf.report`): the verdict of a configuration needs every seed
    assessable; a family row selects one configuration per seed on the
    validation-side total size (ties to the smaller model, then the name),
    and a seed without a usable configuration leaves the family cell
    "not assessed"; the break-even table uses the configurations present at
    every key count of the sweep and needs three key counts; its structural
    estimate is given at the bracketing cells as median and range over
    seeds, with a note when that range leaves the bracket. Text columns of
    `read_rows` keep the empty string; other empty fields are missing values.
38. Figures: the Pareto figure shows every family and both reference lines
    (the fuse-class line labelled idealised); filled markers and solid lines
    are float32, open markers and dashed lines int8; PNG files carry no
    software or time metadata, so a figure rebuilt from the same CSV is the
    same file. The axes are logarithmic, so some rows cannot be drawn as a
    point with a two-sided bar; none is left out without a count. Ratio
    figure: an optimistic ratio of 0 is a bar to the lower edge ending in a
    caret; a row with no point ratio is an open marker at its conservative
    ratio with such a bar; an infinite or undefined ratio is a caret at the
    upper edge; the numbers of each, and of rows without a built filter,
    are printed under the panels. Pareto figure: the caption counts the
    cells and the built baseline filters that have no marker.
39. A test may be skipped only because of the host (no chunk invariance in
    the evaluation environment; no process start times). Every other skip
    or expected failure fails the run.
40. Group ids are bound to the strings: the dataset digests cover the group
    names, both id arrays and the grouping parameters (private-suffix
    setting, suffix-list snapshot hash), `load_dataset` verifies them and
    compares the snapshot hash with the installed one, and a grouped split
    recomputes every non-key's group from its string before it deals the
    groups, and asserts pool disjointness on the recomputed labels too
    (`stats["labels_disjoint"]`, required by `check_cell`).

## 13. Names beyond the first skeleton

Public names that were added while the modules were implemented, so that no
caller needs a private one:

- `lbf.data`: `DATASET_SCHEMA`, `check_dataset_spec`, `recomputed_group_ids`.
- `lbf.synth_timestamps`: `class_sizes`.
- `lbf.encode`: `resolve_window`, `check_window_table`.
- `lbf.envcheck`: `eval_probes`, `STATIC_FINGERPRINT_FIELDS`,
  `same_static_environment`, `CANARY_SCHEMA`, the `--config` option.
- `lbf.run`: `check_output_dir`, `assert_charged_bits`, `data_sha256`,
  `cache_root`, `key_count_total`, `load_run_dataset`, `find_model_run`,
  `HaltCondition`, `ThroughputError`, `exit_status_of`, the `--probes`
  option, and the constants `RESERVED_DATASET_NAMES`, `TIMING_COLUMNS`,
  `RESCORE_ABS`, `RESCORE_REL`, `RESCORE_SAME`, `RESCORE_OTHER`,
  `PRECISION_SHORT`, `EXIT_OK`, `EXIT_ERROR`, `EXIT_CONFIG`, `EXIT_HALT`;
  `current_data_digest`, `check_startable`, `REPORTING_SEEDS`,
  `tie_to_parent` and the `--driver-pid` option, `origin_url`,
  `is_public_tree`, `holds_this_package`, `PACKAGE_MARKERS`,
  `PUBLIC_ORIGIN_DEPTH`. `run_status` takes the dataset's current
  `data_sha256` as its fourth argument.
- `lbf.report`: `csv_text`, `frame_csv`, `read_roc`, `TAU_TABLE_COLUMNS`,
  `TEXT_COLUMNS`, `INT_COLUMNS`, `BOOL_COLUMNS`, the table column tuples;
  `select_experiment`, `expected_cell_keys`, `check_against_config`, the
  `experiment` and `config` arguments of `build` and the `--experiment` and
  `--config` options. `figure_roc` takes a mapping from (model name,
  precision) to a threshold table; `figure_pareto` and `figure_ratio` take
  the variant and return the counts they state in the figure (rows drawn as
  a point, bars that leave the panel, rows and baselines without a mark).
- `scripts/drive.py`: `report_dirs`.

## 14. Public acceptance checks and where they go

Each is a pytest test on synthetic inputs.

- `tests/test_data.py`: canonical forms and idempotence (including `a.com//`,
  `www.www.a.com`, `http://http://a`); duplicates removed; class-overlap rule;
  IP literals and suffix-less hosts form their own groups; no group in two
  pools; each pool within 1 point of 40/20/40; no network access by the suffix
  lookup; identical output under three values of `PYTHONHASHSEED`
  (subprocesses); `check_cell` rejects each planted violation; sampling more
  items than a pool holds raises.
- `tests/test_synth_timestamps.py`: every key in window, every non-key out,
  every element of W in window and not a key; per-weekday key counts
  proportional to window length within a 99.9% binomial tolerance; same seed,
  same digest; oracle has no false negative on keys, no false positive on
  non-keys and accepts all of W; oversampling raises.
- `tests/test_bloom.py`: the two sizing examples; `S(0, B) = 0`; B outside
  (0, 1) raises; monotonicity of S on a grid; empirical FPR on 10^6 random
  strings within 4 binomial standard deviations plus 6% at n in {20,000;
  100,000} x B in {5%, 1%, 0.1%}; zero false negatives; inserting a number of
  keys different from the sized number raises; the zero-key filter builds,
  round-trips and answers "absent"; file round trip bit-exact.
- `tests/test_serialize.py`: file bits for arbitrary GRU/LSTM sizes in both
  precisions; float32 reload bit-exact and logits reproduced bit for bit;
  header fields and tensor order; wrong length rejected; quantiser rule
  including ties and the all-zero tensor.
- `tests/test_encode.py`, `tests/test_char_rnn.py`: encoding rules; a key's
  logit alone and in any batch (stated tolerances; bit-identical when
  probe 2 reports chunk invariance, otherwise the skip is reported); raw
  batch-of-one forward within 8e-6 x max(1, |logit|); parameter count 2,417
  plus 32 per symbol for E = 32, H = 16; training runs more than one batch.
- `tests/test_train.py`: the step count as a clamped ceiling in integer
  arithmetic; each budget flag at its boundary; the first step redone by
  hand from the documented draws; cosine decay; same seeds, same weights.
- `tests/test_ngram_lr.py`: int8 file bits `8 D + 32 + 32 + 128`; vectorised
  indices equal the pure-Python reference on 1,000 strings; int8 score
  bit-identical under any order of the n-grams.
- `tests/test_protocol.py`, `tests/test_stats.py`: measured FPR equals
  `Fp + (1 - Fp) B` within the interval; a cell with `n_b = 0`; Fn
  non-decreasing and Fp non-increasing in tau; zero false negatives, also with
  query logits perturbed by 1e-5 and with a scheme, `www.` or trailing slashes
  added to a key; random-score model `T / F(n, target) >= 0.99` at every
  candidate; cluster interval wider than Clopper-Pearson on clustered false
  positives with at least 90% coverage in 200 simulations; candidate counts in
  integer arithmetic.
- `tests/test_report.py`: row count equals the number of grid cells; figure
  rebuilt from the CSV alone, byte for byte; aggregation refuses mixed
  result-code hashes, mixed `eval_env` without its flag, and rows of two
  configs, two data digests or two split types under one dataset; a report
  for one experiment is checked against its config; the tables on hand-made
  rows; superseded rows are not read; the ratio and Pareto figures account
  for every row they cannot draw as a point.
- `tests/test_run.py`, `tests/test_envcheck.py`: two runs of every cell give
  identical model files, filter files, threshold tables, rows (timings
  excepted), `train_env` and `eval_env`, with one worker or three; an
  evaluation process without the frozen variables aborts; `--rescore`
  reproduces every row and filter in the same environment, and a planted
  canary digest sends it down the fallback path without overwriting a row; a
  tampered row or filter digest is a halt condition; resume skips finished
  runs and continues a trained one at its evaluation, and does neither for a
  run made on a stored dataset that has been replaced; `LBF_OUT` inside the
  public clone, a local clone of it or the running checkout aborts;
  `LBF_CACHE` inside a git work tree aborts; a reporting config without a
  commit id aborts, and so does a config that is not one at a reporting
  seed; a stage process ends when its driver is killed; each planted
  data violation aborts; a charged T different from the on-disk bytes aborts;
  a dead-pid lock and a lock older than 3 h are reclaimed; an interrupted
  driver releases its locks; the thread helper can be called twice.
- `tests/conftest.py`: a test is skipped only for one of two documented
  reasons that describe the host; any other skip or expected failure fails
  the run (`tests/test_skeleton.py` checks this on planted tests).
"""
