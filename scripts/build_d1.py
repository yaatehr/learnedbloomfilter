#!/usr/bin/env python3
"""Build the stored URL dataset from the two JSON files committed under
``input/``.

Usage::

    python scripts/build_d1.py [--input DIR] [--name d1]

Reads ``<input>/data_phishing_37175.json`` (keys) and
``<input>/data_legitimate_36400.json`` (non-keys), passes them through
``lbf.data.build_dataset`` (string kind ``"url"``, grouped) and writes the
dataset directory ``$LBF_DATA/<name>`` with ``lbf.data.save_dataset``. The
SHA-256 of both source files goes into the dataset's ``meta.json``. Counts are
printed and stored in ``meta.json`` only; nothing is written inside the
repository (``lbf.run.check_dirs`` is applied to ``LBF_DATA``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

KEYS_FILE = "data_phishing_37175.json"
NONKEYS_FILE = "data_legitimate_36400.json"
DEFAULT_NAME = "d1"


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


def build(input_dir: Path, data_dir: Path, name: str = DEFAULT_NAME) -> Path:
    """Build and save the dataset.

    Args:
        input_dir: directory holding the two JSON files.
        data_dir: the ``LBF_DATA`` directory.
        name: dataset name and sub-directory.

    Returns:
        The dataset directory ``data_dir / name``.

    Raises:
        FileNotFoundError: a source file is missing.
        FileExistsError: the dataset directory exists and is not empty.
        lbf.PathPolicyError: ``data_dir`` violates the path policy.
    """
    import lbf
    from lbf import data

    input_dir, data_dir = Path(input_dir), Path(data_dir)
    check_data_dir(data_dir)
    keys_path, nonkeys_path = input_dir / KEYS_FILE, input_dir / NONKEYS_FILE
    for path in (keys_path, nonkeys_path):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    directory = data_dir / name
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"{directory} exists and is not an empty directory")
    sources = [
        {"path": f"input/{KEYS_FILE}", "sha256": data.sha256_file(keys_path), "role": "keys"},
        {"path": f"input/{NONKEYS_FILE}", "sha256": data.sha256_file(nonkeys_path), "role": "nonkeys"},
    ]
    dataset = data.build_dataset(
        name,
        lbf.KIND_URL,
        data.read_json_list(keys_path),
        data.read_json_list(nonkeys_path),
        grouped=True,
        sources=sources,
    )
    data.save_dataset(dataset, directory)
    return directory


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    import lbf

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "input", help="directory with the two JSON files")
    parser.add_argument("--name", default=DEFAULT_NAME, help="dataset name and sub-directory of LBF_DATA")
    args = parser.parse_args(argv)
    data_root = os.environ.get("LBF_DATA", "")
    if not data_root:
        print("error: LBF_DATA is not set", file=sys.stderr)
        return 2
    try:
        directory = build(args.input, Path(data_root), args.name)
    except (lbf.PathPolicyError, FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    meta = json.loads((directory / "meta.json").read_text(encoding="ascii"))
    print(f"wrote {directory}")
    print(json.dumps({key: meta[key] for key in ("n_keys", "n_nonkeys", "n_groups", "counts", "digests")},
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
