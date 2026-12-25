#!/usr/bin/env python3
"""Fetch the pinned host-list snapshots and build the stored host datasets.

Usage::

    python scripts/fetch_d3.py fetch  [--only NAME]...
    python scripts/fetch_d3.py build  [--only NAME]...
    python scripts/fetch_d3.py verify

``fetch`` downloads every file of :data:`PINNED` that is not already present
under ``$LBF_DATA`` with the right SHA-256, from its commit-pinned or dated
URL, and verifies the checksum (a mismatch deletes the download and fails).
``build`` canonicalises the snapshots (``lbf.data.build_dataset``, string kind
``"host"``, grouped) into the dataset directories named in :data:`DATASETS`:
the key list against the non-key list, and the same two source lists with the
roles exchanged. The second dataset is built from the source lists, not by
exchanging the lists of the first, so that a host found in both sources is a
key in each dataset (the class-overlap rule). ``build`` also
writes the host tables of :data:`TABLES`: the distinct canonical hosts of one
snapshot as a string table, with the best (lowest) rank value of each host
beside it. ``verify`` re-checks every checksum.

Names accepted by ``--only``: for ``fetch`` the names of :data:`PINNED`; for
``build`` the names of :data:`DATASETS` and :data:`TABLES`.

Nothing is written inside the repository, and no item count appears in this
file: counts are printed and stored in each dataset's ``meta.json`` (for a
host table, in ``<stem>.meta.json``).

This is the only place in the harness that opens a network connection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class PinnedFile:
    """One upstream file.

    Attributes:
        name: short name used on the command line.
        url: commit-pinned or dated URL.
        sha256: expected SHA-256 of the downloaded bytes (64 hex digits).
        dest: destination relative to ``LBF_DATA``.
        licence: licence status of the upstream source, as text.
    """

    name: str
    url: str
    sha256: str
    dest: str
    licence: str


_KEYS_REPO = "Phishing-Database/Phishing.Database"
_KEYS_COMMIT = "6484b680259448b8b85aaeb165e571166f6ba805"
_KEYS_URL = f"https://raw.githubusercontent.com/{_KEYS_REPO}/{_KEYS_COMMIT}/phishing-domains-ACTIVE/"
_KEYS_LICENCE = "MIT (LICENSE file of the upstream repository)"
_ORIGINS_REPO = "zakird/crux-top-lists"
_ORIGINS_COMMIT = "a0a59c5ec8d35e19975f04c456719b14769698d7"

#: The pinned upstream files (URLs with full commit ids or a dated archive
#: name, and the SHA-256 of the file's bytes).
PINNED: tuple[PinnedFile, ...] = (
    PinnedFile(
        name="keys1",
        url=_KEYS_URL + "phishing-domains-ACTIVE1.txt",
        sha256="82b265c9fb94b75e7b6d8c9f77695db7119fb09c8c3a38f7f7777317725251c4",
        dest="snapshots/phishing-domains-ACTIVE1.txt",
        licence=_KEYS_LICENCE,
    ),
    PinnedFile(
        name="keys2",
        url=_KEYS_URL + "phishing-domains-ACTIVE2.txt",
        sha256="5a2b9baa3e679740fcdd08c023701f3842d97d8efca8eb8e95f7c2d331193d51",
        dest="snapshots/phishing-domains-ACTIVE2.txt",
        licence=_KEYS_LICENCE,
    ),
    PinnedFile(
        name="origins",
        url=f"https://raw.githubusercontent.com/{_ORIGINS_REPO}/{_ORIGINS_COMMIT}/data/global/202611.csv.gz",
        sha256="68ea8076febd92a87c13e7d9f66c00d66e35c8c8359b5ab7dfe3d56cd5f82d66",
        dest="third_party/crux/202611.csv.gz",
        licence="not verified: no licence file in the upstream repository; licence of the underlying data not read",
    ),
    PinnedFile(
        name="top1m",
        url="https://s3-us-west-1.amazonaws.com/umbrella-static/top-1m-2026-12-20.csv.zip",
        sha256="8ec8666567ac4ed3a1fb2d89ce0752bc6ae36fd52bd2c875f28adcb3f75512ed",
        dest="third_party/umbrella/top-1m-2026-12-20.csv.zip",
        licence="not verified",
    ),
)

#: Dataset name -> directory relative to ``LBF_DATA``.
DATASETS: dict[str, str] = {
    "d3a": "third_party/d3a",   # keys: the two key files; non-keys: hosts of the origins file
    "d3b": "third_party/d3b",   # the same sources with the roles exchanged
}

#: Host table name -> string-table stem relative to ``LBF_DATA`` (the distinct
#: canonical hosts of one snapshot; ``<stem>.rank.npy`` and
#: ``<stem>.meta.json`` are written beside it).
TABLES: dict[str, str] = {
    "crux_hosts": "third_party/crux_hosts",          # from "origins"
    "umbrella_hosts": "third_party/umbrella_hosts",  # from "top1m"
}

#: Pinned files each build target reads.
_NEEDS: dict[str, tuple[str, ...]] = {
    "d3a": ("keys1", "keys2", "origins"),
    "d3b": ("keys1", "keys2", "origins"),
    "crux_hosts": ("origins",),
    "umbrella_hosts": ("top1m",),
}

_ALLOWED_SCHEMES = ("https://", "file://")
_TIMEOUT_S = 300


def check_data_dir(data_dir: Path) -> None:
    """Apply the path policy of ``lbf.run.check_dirs`` to a data directory.

    The policy function takes the three directories of a run. A builder has
    only the data directory, so it is passed as both the output and the data
    directory (the two are subject to the same rule), and the filesystem root
    stands in for the cache directory, whose rule is about another matter.

    Raises:
        lbf.PathPolicyError: ``data_dir`` violates the path policy.
    """
    from lbf import run

    data_dir = Path(data_dir).resolve()
    run.check_dirs(run.Dirs(out=data_dir, data=data_dir, cache=Path(data_dir.anchor)), code_dir=REPO_ROOT)


def _pinned(name: str) -> PinnedFile:
    for item in PINNED:
        if item.name == name:
            return item
    raise ValueError(f"unknown pinned file {name!r}; known: {[item.name for item in PINNED]}")


def _select(only: Sequence[str], known: Sequence[str], what: str) -> list[str]:
    unknown = [name for name in only if name not in known]
    if unknown:
        raise ValueError(f"unknown {what} {unknown}; known: {list(known)}")
    return [name for name in known if not only or name in only]


def _download(url: str, destination: Path) -> None:
    """Stream ``url`` into ``destination`` (which must not exist)."""
    import urllib.request

    if not url.startswith(_ALLOWED_SCHEMES):
        raise RuntimeError(f"refusing to fetch {url!r}: scheme not allowed")
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response, open(destination, "xb") as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
    except OSError as error:  # URLError and HTTPError derive from OSError
        if destination.exists():
            destination.unlink()
        raise RuntimeError(f"download of {url} failed: {error}") from error


def fetch(data_dir: Path, only: Sequence[str] = ()) -> list[Path]:
    """Download and verify the pinned files; returns their local paths.

    A file already present with the right SHA-256 is not downloaded again. A
    download goes to a temporary name beside its destination and is renamed
    only after its checksum has been verified.

    Raises:
        RuntimeError: a download fails or a checksum does not match.
        lbf.PathPolicyError: ``data_dir`` violates the path policy.
    """
    from lbf import data

    data_dir = Path(data_dir)
    check_data_dir(data_dir)
    paths = []
    for name in _select(only, [item.name for item in PINNED], "pinned file"):
        item = _pinned(name)
        destination = data_dir / item.dest
        if destination.is_file() and data.sha256_file(destination) == item.sha256:
            print(f"{item.name}: present, checksum ok")
            paths.append(destination)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
        if temporary.exists():
            temporary.unlink()
        try:
            _download(item.url, temporary)
            found = data.sha256_file(temporary)
            if found != item.sha256:
                raise RuntimeError(f"{item.name}: SHA-256 of the download is {found}, expected {item.sha256}")
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(f"{item.name}: downloaded, checksum ok")
        paths.append(destination)
    return paths


def verify(data_dir: Path) -> None:
    """Re-check the SHA-256 of every pinned file present under ``data_dir``.

    Raises:
        FileNotFoundError: a pinned file is missing.
        RuntimeError: a checksum does not match.
    """
    from lbf import data

    data_dir = Path(data_dir)
    missing = []
    for item in PINNED:
        path = data_dir / item.dest
        if not path.is_file():
            missing.append(str(path))
            continue
        found = data.sha256_file(path)
        if found != item.sha256:
            raise RuntimeError(f"{item.name}: SHA-256 of {path} is {found}, expected {item.sha256}")
        print(f"{item.name}: checksum ok")
    if missing:
        raise FileNotFoundError("pinned files missing (run fetch): " + ", ".join(missing))


def _verified(data_dir: Path, name: str) -> Path:
    """Path of a pinned snapshot, after checking that it is present and has
    the pinned SHA-256."""
    from lbf import data

    item = _pinned(name)
    path = data_dir / item.dest
    if not path.is_file():
        raise FileNotFoundError(f"{path} (run fetch first)")
    found = data.sha256_file(path)
    if found != item.sha256:
        raise RuntimeError(f"{item.name}: SHA-256 of {path} is {found}, expected {item.sha256}")
    return path


def _source(name: str, role: str) -> dict[str, str]:
    item = _pinned(name)
    return {"url": item.url, "sha256": item.sha256, "path": item.dest, "licence": item.licence, "role": role}


def _read_csv_ints(path: Path, column: str) -> list[int]:
    """The integer values of one column of a (possibly gzip-compressed) CSV
    with a header row, one per data row, in file order."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        index = next(reader).index(column)
        return [int(row[index]) for row in reader if row]


def _read_ranked_zip(path: Path) -> tuple[list[bytes], list[int]]:
    """Read a zip archive holding one CSV of ``rank,name`` lines without a
    header; returns the names (bytes, surrounding whitespace stripped) and
    their ranks, in file order."""
    names: list[bytes] = []
    ranks: list[int] = []
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != 1:
            raise ValueError(f"{path}: expected one member, found {len(members)}")
        with archive.open(members[0]) as handle:
            for line in io.BufferedReader(handle):
                line = line.strip()
                if not line:
                    continue
                rank, separator, name = line.partition(b",")
                if not separator or not rank.isdigit():
                    raise ValueError(f"{path}: line is not of the form rank,name")
                names.append(name)
                ranks.append(int(rank))
    return names, ranks


def _write_table(stem: Path, raw_hosts: Sequence[bytes], ranks: Sequence[int], source: dict[str, str]) -> None:
    """Write the distinct canonical hosts of ``raw_hosts`` as a string table,
    the lowest rank value of each beside it, and a small description."""
    import numpy as np

    import lbf
    from lbf import data

    bin_path = stem.with_name(stem.name + ".bin")
    if bin_path.exists() or stem.with_name(stem.name + ".off.npy").exists():
        raise FileExistsError(f"{stem}: the table already exists")
    canonical = data.canonicalize_many(raw_hosts, lbf.KIND_HOST)
    table = data.dedup_sorted(canonical)
    position = {host: index for index, host in enumerate(table)}
    best = np.full(len(table), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(
        best,
        np.fromiter((position[host] for host in canonical), dtype=np.int64, count=len(canonical)),
        np.asarray(ranks, dtype=np.int64),
    )
    stem.parent.mkdir(parents=True, exist_ok=True)
    table.save(stem)
    rank_path = stem.with_name(stem.name + ".rank.npy")
    temporary = rank_path.with_name(f"{rank_path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, best, allow_pickle=False)
    os.replace(temporary, rank_path)
    meta = {
        "schema": 1,
        "kind": lbf.KIND_HOST,
        "source": source,
        "read": len(canonical),
        "n": len(table),
        "empty": int(np.count_nonzero(table.lengths() == 0)),
        "non_ascii": data.count_non_ascii(table),
        "digest": table.digest(),
    }
    meta_path = stem.with_name(stem.name + ".meta.json")
    temporary = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="ascii")
    os.replace(temporary, meta_path)
    print(json.dumps({stem.name: {key: meta[key] for key in ("read", "n", "empty", "non_ascii", "digest")}},
                     sort_keys=True))


def build(data_dir: Path, only: Sequence[str] = ()) -> list[Path]:
    """Build the stored host datasets from the verified snapshots; returns the
    dataset directories (and, for a host table, its stem).

    Raises:
        FileNotFoundError: a snapshot is missing (run ``fetch`` first).
        FileExistsError: a dataset directory exists and is not empty.
    """
    import lbf
    from lbf import data

    data_dir = Path(data_dir)
    check_data_dir(data_dir)
    targets = _select(only, list(DATASETS) + list(TABLES), "build target")
    snapshots = {}
    for target in targets:
        for name in _NEEDS[target]:
            if name not in snapshots:
                snapshots[name] = _verified(data_dir, name)
    for target in targets:
        if target in DATASETS:
            directory = data_dir / DATASETS[target]
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                raise FileExistsError(f"{directory} exists and is not an empty directory")

    written: list[Path] = []
    key_entries: list[bytes] | None = None
    origin_hosts: list[bytes] | None = None
    for target in targets:
        if "origins" in _NEEDS[target] and origin_hosts is None:
            origin_hosts = data.read_origin_hosts(snapshots["origins"])
        if "keys1" in _NEEDS[target] and key_entries is None:
            key_entries = data.read_lines(snapshots["keys1"]) + data.read_lines(snapshots["keys2"])
        if target in DATASETS:
            key_role, origin_role = ("keys", "nonkeys") if target == "d3a" else ("nonkeys", "keys")
            sources = [_source("keys1", key_role), _source("keys2", key_role), _source("origins", origin_role)]
            raw_keys, raw_nonkeys = (key_entries, origin_hosts) if target == "d3a" else (origin_hosts, key_entries)
            dataset = data.build_dataset(target, lbf.KIND_HOST, raw_keys, raw_nonkeys, grouped=True, sources=sources)
            directory = data_dir / DATASETS[target]
            data.save_dataset(dataset, directory)
            print(json.dumps({target: {key: dataset.meta[key] for key in ("n_keys", "n_nonkeys", "n_groups", "counts")}},
                             sort_keys=True))
            written.append(directory)
        elif target == "crux_hosts":
            ranks = _read_csv_ints(snapshots["origins"], "rank")
            if len(ranks) != len(origin_hosts):
                raise ValueError("the origins file has rows without a rank")
            _write_table(data_dir / TABLES[target], origin_hosts, ranks, _source("origins", "hosts"))
            written.append(data_dir / TABLES[target])
        else:
            names, ranks = _read_ranked_zip(snapshots["top1m"])
            _write_table(data_dir / TABLES[target], names, ranks, _source("top1m", "hosts"))
            written.append(data_dir / TABLES[target])
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    import lbf

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fetch", "build"):
        sub = commands.add_parser(command)
        sub.add_argument("--only", action="append", default=[], metavar="NAME")
    commands.add_parser("verify")
    args = parser.parse_args(argv)
    data_root = os.environ.get("LBF_DATA", "")
    if not data_root:
        print("error: LBF_DATA is not set", file=sys.stderr)
        return 2
    try:
        if args.command == "fetch":
            fetch(Path(data_root), args.only)
        elif args.command == "build":
            for path in build(Path(data_root), args.only):
                print(f"wrote {path}")
        else:
            verify(Path(data_root))
    except (lbf.PathPolicyError, FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
