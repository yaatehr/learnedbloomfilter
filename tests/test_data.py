"""Tests of ``lbf.data`` and of the two dataset builder scripts.

Every input is synthetic: written out in the test or produced by the
package's own generators. No data file of the repository is read, no network
connection is opened and no expected value derives from a real dataset.
"""

import gzip
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import lbf
from lbf import data

REPO = Path(__file__).resolve().parent.parent


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def random_strings(seed, count, max_len=12, alphabet=bytes(range(256))):
    r = rng(seed)
    letters = np.frombuffer(alphabet, dtype=np.uint8)
    out = []
    for length in r.integers(0, max_len + 1, count).tolist():
        out.append(letters[r.integers(0, len(letters), length)].tobytes())
    return out


def synthetic_dataset(seed=3, n_keys=600, n_nonkeys=3000, learnable=True, name="syn"):
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(seed, n_keys, n_nonkeys, learnable=learnable)
    return data.build_dataset(name, lbf.KIND_HOST, raw_keys, raw_nonkeys)


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def test_derive_seed_follows_its_definition():
    for run_seed in (0, 101, 2**64 - 1):
        for purpose in data.SEED_PURPOSES:
            expected = int.from_bytes(
                hashlib.sha256(f"lbf:{run_seed}:{purpose}".encode("ascii")).digest()[:8], "little"
            )
            assert data.derive_seed(run_seed, purpose) == expected
            assert 0 <= expected < 2**64


def test_derive_seed_separates_purposes_and_seeds():
    values = {data.derive_seed(seed, purpose) for seed in (101, 102, 103) for purpose in data.SEED_PURPOSES}
    assert len(values) == 3 * len(data.SEED_PURPOSES)


def test_derive_seed_rejects_bad_arguments():
    with pytest.raises(ValueError):
        data.derive_seed(101, "no-such-purpose")
    with pytest.raises(ValueError):
        data.derive_seed(-1, "split")
    with pytest.raises(ValueError):
        data.derive_seed(2**64, "split")


# ---------------------------------------------------------------------------
# String tables
# ---------------------------------------------------------------------------

AWKWARD = [b"", b"a", b"\n", b"\x00", b"a\x00b\n", b"", b"\xff\xfe", b"zz" * 40, b" lead", b"trail "]


def reference_digest(strings):
    hasher = hashlib.sha256()
    for item in strings:
        hasher.update(len(item).to_bytes(8, "little"))
        hasher.update(item)
    return hasher.hexdigest()


def test_strtable_is_a_sequence_of_bytes():
    table = data.StrTable.from_list(AWKWARD)
    assert len(table) == len(AWKWARD)
    assert table.to_list() == AWKWARD
    assert list(table) == AWKWARD
    assert [table[i] for i in range(len(AWKWARD))] == AWKWARD
    assert table[-1] == AWKWARD[-1] and table[-len(AWKWARD)] == AWKWARD[0]
    assert table.lengths().tolist() == [len(item) for item in AWKWARD]
    assert table.lengths().dtype == np.int64
    assert table.blob.dtype == np.uint8 and table.offsets.dtype == np.int64
    assert b"\x00" in table and b"absent" not in table
    for bad in (len(AWKWARD), -len(AWKWARD) - 1):
        with pytest.raises(IndexError):
            table[bad]


def test_strtable_slices_and_take():
    table = data.StrTable.from_list(AWKWARD)
    for piece in (slice(2, 7), slice(0, 0), slice(None), slice(5, 2), slice(1, 9, 3), slice(None, None, -1)):
        got = table[piece]
        assert isinstance(got, data.StrTable)
        assert got.to_list() == AWKWARD[piece]
    index = np.array([9, 0, 0, 5, 3], dtype=np.int64)
    assert table.take(index).to_list() == [AWKWARD[i] for i in index]
    assert table.take(np.zeros(0, dtype=np.int64)).to_list() == []
    for bad in (np.array([len(AWKWARD)]), np.array([-1])):
        with pytest.raises(IndexError):
            table.take(bad)


def test_strtable_digest_is_the_length_prefixed_sha256():
    table = data.StrTable.from_list(AWKWARD)
    assert table.digest() == reference_digest(AWKWARD)
    assert data.StrTable.from_list([]).digest() == hashlib.sha256(b"").hexdigest()
    # order-sensitive, and the length prefix separates ["ab", "c"] from ["a", "bc"]
    assert data.StrTable.from_list([b"ab", b"c"]).digest() != data.StrTable.from_list([b"a", b"bc"]).digest()
    assert data.StrTable.from_list([b"x", b"y"]).digest() != data.StrTable.from_list([b"y", b"x"]).digest()


def test_strtable_block_boundaries():
    # more strings than one vectorised block, so every block path is exercised
    strings = random_strings(11, 70_000, max_len=6)
    table = data.StrTable.from_list(strings)
    assert table.digest() == reference_digest(strings)
    assert list(table) == strings
    index = rng(12).permutation(len(strings))[:67_000]
    assert table.take(index).to_list() == [strings[i] for i in index.tolist()]


def test_strtable_rejects_inconsistent_arrays():
    blob = np.frombuffer(b"abc", dtype=np.uint8)
    good = np.array([0, 1, 3], dtype=np.int64)
    data.StrTable(blob, good)
    for offsets in (
        np.array([0, 1, 3], dtype=np.int32),
        np.array([1, 2, 3], dtype=np.int64),
        np.array([0, 2, 1, 3], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([[0, 3]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            data.StrTable(blob, offsets)
    with pytest.raises(ValueError):
        data.StrTable(blob.astype(np.int8), good)
    with pytest.raises(TypeError):
        data.StrTable.from_list([b"a", "b"])


@pytest.mark.parametrize("mmap", [True, False])
def test_strtable_file_round_trip(tmp_path, mmap):
    for number, strings in enumerate((AWKWARD, [], [b""], [b"", b""])):
        stem = tmp_path / f"table{number}"
        table = data.StrTable.from_list(strings)
        table.save(stem)
        assert sorted(p.name for p in tmp_path.glob(f"table{number}*")) == [f"table{number}.bin", f"table{number}.off.npy"]
        loaded = data.StrTable.load(stem, mmap=mmap)
        assert loaded.to_list() == strings
        assert loaded.digest() == table.digest()
        assert (tmp_path / f"table{number}.bin").read_bytes() == b"".join(strings)


def test_strtable_load_reports_missing_and_inconsistent_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.StrTable.load(tmp_path / "absent")
    data.StrTable.from_list([b"abc", b"de"]).save(tmp_path / "t")
    (tmp_path / "t.bin").write_bytes(b"abcd")
    with pytest.raises(lbf.FormatError):
        data.StrTable.load(tmp_path / "t")
    (tmp_path / "t.off.npy").unlink()
    with pytest.raises(FileNotFoundError):
        data.StrTable.load(tmp_path / "t")


# ---------------------------------------------------------------------------
# Canonical forms
# ---------------------------------------------------------------------------

URL_CASES = [
    ("a.com//", b"a.com"),
    ("www.www.a.com", b"a.com"),
    ("http://http://a", b"a"),
    ("  HTTP://WWW.Example.COM/Path/  ", b"example.com/path"),
    ("https://www.a.com/x?y=1", b"a.com/x?y=1"),
    ("http://www.http://www.a/", b"a"),
    ("https://http://www.www.a.com///", b"a.com"),
    ("a.com/ /", b"a.com"),          # one pass leaves "a.com/ ", which a second pass changes
    ("ftp://a.com/", b"ftp://a.com"),
    ("wwwa.com", b"wwwa.com"),
    ("http:/a.com", b"http:/a.com"),
    ("http://", b""),
    ("/", b""),
    ("www.", b""),
    ("\t\nwww.a.com/\r\n", b"a.com"),
    ("a.com/WWW./", b"a.com/www."),
]

HOST_CASES = [
    ("Example.COM.", b"example.com"),
    ("www.www.a.com", b"a.com"),
    ("a.com...", b"a.com"),
    ("www.a.com.", b"a.com"),
    (" www.a.com \n", b"a.com"),
    ("www..", b"www"),
    ("www.www.", b"www"),
    ("www.", b"www"),
    ("192.0.2.7", b"192.0.2.7"),
    ("http://www.a.com/x/", b"http://www.a.com/x/"),
    ("a.com/", b"a.com/"),
    (".", b""),
]


@pytest.mark.parametrize("raw,expected", URL_CASES)
def test_canonical_url_examples(raw, expected):
    assert data.canonical_url(raw) == expected
    assert data.canonical_url(raw.encode("utf-8")) == expected
    assert data.canonicalize(raw, lbf.KIND_URL) == expected


@pytest.mark.parametrize("raw,expected", HOST_CASES)
def test_canonical_host_examples(raw, expected):
    assert data.canonical_host(raw) == expected
    assert data.canonical_host(raw.encode("utf-8")) == expected
    assert data.canonicalize(raw, lbf.KIND_HOST) == expected


def test_canonical_timestamp_only_strips_whitespace():
    assert data.canonical_timestamp(" 2015-06-01 11:00:00\n") == b"2015-06-01 11:00:00"
    assert data.canonical_timestamp("2015-06-01 11:00:00") == b"2015-06-01 11:00:00"
    assert data.canonical_timestamp("WWW.A/") == b"WWW.A/"
    assert data.canonicalize(" x ", lbf.KIND_TIMESTAMP) == b"x"


def fuzz_inputs(seed, count):
    """Strings assembled from the fragments the rules act on."""
    fragments = [b"http://", b"https://", b"www.", b"/", b".", b" ", b"\t", b"a", b"B", b"c.com", b"WWW.",
                 b"HTTP://", b"\xc3\xa9", b"\xff", b"?", b":", b"-", b"0"]
    r = rng(seed)
    out = []
    for parts in r.integers(0, 9, count).tolist():
        out.append(b"".join(fragments[i] for i in r.integers(0, len(fragments), parts).tolist()))
    return out


@pytest.mark.parametrize("kind", lbf.STRING_KINDS)
def test_canonical_forms_are_idempotent(kind):
    inputs = [raw.encode("utf-8") for raw, _ in URL_CASES + HOST_CASES] + fuzz_inputs(5, 5000)
    for raw in inputs:
        once = data.canonicalize(raw, kind)
        assert data.canonicalize(once, kind) == once, raw


def test_canonical_forms_reach_a_fixed_point_of_the_single_pass_rules():
    for raw in fuzz_inputs(6, 5000):
        url = data.canonical_url(raw)
        assert url == url.strip() == url.lower()
        assert not url.startswith((b"http://", b"https://", b"www.")) and not url.endswith(b"/")
        host = data.canonical_host(raw)
        assert host == host.strip() == host.lower()
        assert not host.startswith(b"www.") and not host.endswith(b".")


def test_canonical_forms_leave_non_ascii_bytes_alone():
    raw = "HTTP://WWW.Exämple.COM/É/".encode("utf-8")
    assert data.canonical_url(raw) == "exämple.com/É".encode("utf-8")
    assert data.canonical_url("HTTP://WWW.Exämple.COM/É/") == "exämple.com/É".encode("utf-8")
    latin = b"WWW.caf\xe9.COM."
    assert data.canonical_host(latin) == b"caf\xe9.com"
    # the non-breaking space (0xA0) is not ASCII whitespace and is kept
    assert data.canonical_url(b"\xa0a.com\xa0") == b"\xa0a.com\xa0"


def test_canonicalize_rejects_unknown_kind_and_wrong_types():
    with pytest.raises(ValueError):
        data.canonicalize("a", "hostname")
    with pytest.raises(ValueError):
        data.canonicalize_many(["a"], "hostname")
    with pytest.raises(TypeError):
        data.to_bytes(3)
    with pytest.raises(UnicodeEncodeError):
        data.to_bytes("\ud800")
    assert data.to_bytes(b"\xff") == b"\xff"
    assert data.canonicalize_many(["B/", b"a/"], lbf.KIND_URL) == [b"b", b"a"]


@pytest.mark.parametrize("canonical,host", [
    (b"a.com", b"a.com"),
    (b"a.com/x/y?z#f", b"a.com"),
    (b"a.com?x=/y", b"a.com"),
    (b"a.com#frag", b"a.com"),
    (b"user:pw@a.com:8080/x", b"a.com"),
    (b"a.com:443", b"a.com"),
    (b"a.com:", b"a.com:"),
    (b"a.com:8a", b"a.com:8a"),
    (b"http://b.org/path", b"b.org"),
    (b"https://b.org:8443", b"b.org"),
    (b"[2001:db8::1]:8080/x", b"[2001:db8::1]"),
    (b"[2001:db8::1]", b"[2001:db8::1]"),
    (b"192.0.2.7:80/a", b"192.0.2.7"),
    (b"", b""),
    (b"/only/path", b""),
])
def test_url_host(canonical, host):
    assert data.url_host(canonical) == host


def test_url_host_is_the_identity_on_plain_hostnames():
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(4, 200, 200)
    for host in raw_keys + raw_nonkeys:
        assert data.url_host(host) == host


# ---------------------------------------------------------------------------
# De-duplication, the class-overlap rule, counts
# ---------------------------------------------------------------------------


def test_dedup_sorted_is_a_function_of_the_set():
    strings = [b"b", b"a", b"b", b"", b"\xff", b"a", b"B"]
    table = data.dedup_sorted(strings)
    assert table.to_list() == [b"", b"B", b"a", b"b", b"\xff"]
    assert data.dedup_sorted(reversed(strings)).digest() == table.digest()
    assert data.count_non_ascii(table) == 1
    assert data.count_non_ascii(table.to_list()) == 1


def test_build_dataset_removes_duplicates_after_canonicalisation():
    raw_keys = ["http://www.a.com/x/", "A.com/x", "a.com/x//", "https://b.org", "b.org/", " c.net/p ", "c.net/q"]
    raw_nonkeys = ["http://d.com", "d.com/", "WWW.D.COM", "e.io/1", "e.io/2", "e.io/2"]
    dataset = data.build_dataset("t", lbf.KIND_URL, raw_keys, raw_nonkeys)
    assert dataset.keys.to_list() == [b"a.com/x", b"b.org", b"c.net/p", b"c.net/q"]
    assert dataset.nonkeys.to_list() == [b"d.com", b"e.io/1", b"e.io/2"]
    counts = dataset.meta["counts"]
    assert counts["keys"]["read"] == 7 and counts["keys"]["duplicates_removed"] == 3
    assert counts["nonkeys"]["read"] == 6 and counts["nonkeys"]["duplicates_removed"] == 3
    assert counts["keys"]["overlap_removed"] == counts["nonkeys"]["overlap_removed"] == 0
    assert dataset.meta["n_keys"] == 4 and dataset.meta["n_nonkeys"] == 3
    assert dataset.meta["digests"] == {
        "keys": dataset.keys.digest(), "nonkeys": dataset.nonkeys.digest(),
        "groups": dataset.group_names.digest(),
        "key_group": hashlib.sha256(dataset.key_group.astype("<i8").tobytes()).hexdigest(),
        "nonkey_group": hashlib.sha256(dataset.nonkey_group.astype("<i8").tobytes()).hexdigest(),
        "grouping": hashlib.sha256(json.dumps(
            dataset.meta["grouping"], sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest(),
    }
    assert dataset.meta["schema"] == data.DATASET_SCHEMA == 2 and dataset.meta["name"] == "t" and dataset.meta["kind"] == lbf.KIND_URL


def test_class_overlap_rule_a_string_in_both_classes_is_a_key():
    raw_keys = ["shared.com", "www.both.org/", "k.com"]
    raw_nonkeys = ["HTTP://shared.com/", "both.org", "n1.com", "n2.com", "n2.com"]
    extras = {"q": ["k.com/", "x.com", "shared.com", "x.com"]}
    dataset = data.build_dataset("t", lbf.KIND_URL, raw_keys, raw_nonkeys, extras=extras)
    assert dataset.keys.to_list() == [b"both.org", b"k.com", b"shared.com"]
    assert dataset.nonkeys.to_list() == [b"n1.com", b"n2.com"]
    assert dataset.extras["q"].to_list() == [b"x.com"]
    assert not set(dataset.keys) & set(dataset.nonkeys)
    counts = dataset.meta["counts"]
    assert counts["nonkeys"] == {
        "read": 5, "duplicates_removed": 1, "overlap_removed": 2, "non_ascii": 0, "outside_alphabet": 0, "empty": 0,
    }
    assert counts["extra_q"]["read"] == 4
    assert counts["extra_q"]["duplicates_removed"] == 1 and counts["extra_q"]["overlap_removed"] == 2
    assert dataset.meta["extras"] == {"q": 1}
    assert dataset.meta["digests"]["extra_q"] == dataset.extras["q"].digest()


def test_build_dataset_logs_unusual_strings_and_keeps_them():
    raw_keys = ["a.com", "http://b.com/x y", "caf\u00e9.fr", "http://", "UPPER.com"]
    dataset = data.build_dataset("t", lbf.KIND_HOST, raw_keys, ["n.com", "m_1.com"])
    # canonical host forms: the URL entries are kept verbatim apart from the host rules
    assert dataset.keys.to_list() == sorted([b"a.com", b"http://b.com/x y", "caf\u00e9.fr".encode(), b"http://", b"upper.com"])
    counts = dataset.meta["counts"]["keys"]
    assert counts["non_ascii"] == 1
    # "/", ":" and " " are outside the hostname alphabet; so are the bytes of the accented letter
    assert counts["outside_alphabet"] == 3
    assert counts["empty"] == 0
    assert dataset.meta["counts"]["nonkeys"]["outside_alphabet"] == 0
    empty = data.build_dataset("t", lbf.KIND_URL, ["http://", "a.com"], ["n.com"])
    assert empty.keys.to_list() == [b"", b"a.com"] and empty.meta["counts"]["keys"]["empty"] == 1


def test_build_dataset_lists_are_sorted_whatever_the_input_order():
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(8, 300, 900)
    first = data.build_dataset("t", lbf.KIND_HOST, raw_keys, raw_nonkeys)
    order_k, order_n = rng(1).permutation(len(raw_keys)), rng(2).permutation(len(raw_nonkeys))
    second = data.build_dataset(
        "t", lbf.KIND_HOST, [raw_keys[i] for i in order_k] + raw_keys[:50], [raw_nonkeys[i] for i in order_n]
    )
    for dataset in (first, second):
        assert dataset.keys.to_list() == sorted(set(dataset.keys))
        assert dataset.nonkeys.to_list() == sorted(set(dataset.nonkeys))
    assert first.meta["digests"] == second.meta["digests"]
    assert np.array_equal(first.nonkey_group, second.nonkey_group)
    assert np.array_equal(first.key_group, second.key_group)
    assert first.group_names.to_list() == second.group_names.to_list()


def test_build_dataset_rejects_empty_lists_and_unknown_kinds():
    with pytest.raises(ValueError):
        data.build_dataset("t", lbf.KIND_URL, [], ["a"])
    with pytest.raises(ValueError):
        data.build_dataset("t", lbf.KIND_URL, ["a"], [])
    with pytest.raises(ValueError):
        data.build_dataset("t", lbf.KIND_URL, ["a"], ["A/"])  # the only non-key is a key
    with pytest.raises(ValueError):
        data.build_dataset("t", "hostname", ["a"], ["b"])


def test_ungrouped_dataset_has_one_group_per_item():
    dataset = data.build_dataset("t", lbf.KIND_TIMESTAMP, ["k1", "k2"], ["n1", "n2", "n3"], grouped=False)
    assert dataset.group_names is None and dataset.key_group is None
    assert dataset.nonkey_group.tolist() == [0, 1, 2] and dataset.nonkey_group.dtype == np.int64
    assert dataset.meta["n_groups"] == 0 and dataset.meta["grouping"] is None


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def test_group_labels_are_registrable_domains():
    hosts = [b"a.example.com", b"b.c.example.com", b"example.com", b"x.co.uk", b"deep.x.co.uk", b"other.org"]
    assert data.group_labels(hosts) == [
        b"example.com", b"example.com", b"example.com", b"x.co.uk", b"x.co.uk", b"other.org",
    ]


def test_ip_literals_and_suffixless_hosts_form_their_own_groups():
    hosts = [b"192.0.2.7", b"192.0.2.8", b"[2001:db8::1]", b"localhost", b"printer.lan", b"scanner.lan",
             b"intranet", b"", b"co.uk", b"com"]
    labels = data.group_labels(hosts)
    assert labels == hosts                      # each is labelled by the host itself
    assert len(set(labels)) == len(hosts)       # and shares its group with nothing else
    dataset = data.build_dataset("t", lbf.KIND_HOST, [b"k.example.org"], hosts + [b"a.example.com", b"b.example.com"])
    groups = dict(zip(dataset.nonkeys.to_list(), dataset.nonkey_group.tolist()))
    own = [groups[host] for host in hosts]
    assert len(set(own)) == len(hosts)
    assert groups[b"a.example.com"] == groups[b"b.example.com"]
    assert groups[b"a.example.com"] not in own
    assert [dataset.group_names[g] for g in own] == hosts


def test_private_suffixes_separate_parties_unless_icann_only():
    hosts = [b"alice.blogspot.com", b"bob.blogspot.com", b"x.alice.blogspot.com", b"one.duckdns.org", b"two.duckdns.org"]
    assert data.group_labels(hosts) == [
        b"alice.blogspot.com", b"bob.blogspot.com", b"alice.blogspot.com", b"one.duckdns.org", b"two.duckdns.org",
    ]
    assert data.group_labels(hosts, icann_only=True) == [
        b"blogspot.com", b"blogspot.com", b"blogspot.com", b"duckdns.org", b"duckdns.org",
    ]


def test_group_labels_use_the_host_part_of_a_url():
    urls = [b"a.example.com/login?x=1", b"example.com:8080/a", b"user@b.example.com/x", b"192.0.2.7/admin",
            b"192.0.2.7:8080", b"http://c.example.com/full/url", b"example.com"]
    assert data.group_labels(urls) == [
        b"example.com", b"example.com", b"example.com", b"192.0.2.7", b"192.0.2.7", b"example.com", b"example.com",
    ]


def test_group_labels_accept_any_bytes():
    hosts = [b"caf\xc3\xa9.example.com", b"\xff\xfe.example.com", b"\xff\xfe", b"a b.example.com"]
    labels = data.group_labels(hosts)
    assert labels[0] == b"example.com" and labels[1] == b"example.com" and labels[3] == b"example.com"
    assert labels[2] == b"\xff\xfe"


def test_index_groups_gives_dense_sorted_ids_shared_by_all_lists():
    names, (first, second) = data.index_groups([b"b", b"a", b"b"], [b"c", b"a"])
    assert names.to_list() == [b"a", b"b", b"c"]
    assert first.tolist() == [1, 0, 1] and second.tolist() == [2, 0]
    assert first.dtype == np.int64 and second.dtype == np.int64
    names, ids = data.index_groups()
    assert len(names) == 0 and ids == []


def test_suffix_lookup_opens_no_network_connection(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    import requests

    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setattr(data, "_EXTRACTORS", {})   # force fresh extractors
    hosts = [b"a.example.co.uk", b"x.blogspot.com", b"192.0.2.1", b"nosuffix"]
    assert data.group_labels(hosts) == [b"example.co.uk", b"x.blogspot.com", b"192.0.2.1", b"nosuffix"]
    assert data.group_labels(hosts, icann_only=True)[1] == b"blogspot.com"
    for icann_only, extractor in data._EXTRACTORS.items():
        assert extractor.suffix_list_urls == ()
        assert extractor.fallback_to_snapshot is True
        assert extractor.include_psl_private_domains is (not icann_only)
    assert len(data._EXTRACTORS) == 2


def test_suffix_snapshot_digest_is_that_of_the_bundled_file():
    import tldextract

    snapshot = Path(tldextract.__file__).parent / ".tld_set_snapshot"
    assert data.suffix_snapshot_sha256() == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    dataset = synthetic_dataset(n_keys=20, n_nonkeys=300)
    assert dataset.meta["grouping"] == {
        "tldextract": tldextract.__version__,
        "include_psl_private_domains": True,
        "suffix_snapshot_sha256": data.suffix_snapshot_sha256(),
    }


# ---------------------------------------------------------------------------
# The synthetic hostname generator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("learnable", [True, False])
def test_synthetic_hosts_meet_their_contract(learnable):
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(21, 3000, 9000, learnable=learnable)
    assert len(raw_keys) == 3000 and len(raw_nonkeys) == 9000
    again = data.make_synthetic_hosts(21, 3000, 9000, learnable=learnable)
    assert again == (raw_keys, raw_nonkeys)
    assert data.make_synthetic_hosts(22, 3000, 9000, learnable=learnable) != (raw_keys, raw_nonkeys)
    everything = raw_keys + raw_nonkeys
    assert all(isinstance(host, bytes) for host in everything)
    canonical = data.canonicalize_many(everything, lbf.KIND_HOST)
    assert len(set(canonical)) == len(everything)            # distinct and disjoint after canonicalisation
    labels = data.group_labels(canonical)
    icann = data.group_labels(canonical, icann_only=True)
    own_group = [host for host, label in zip(canonical, labels) if host == label and b"." not in host or label == host and host.replace(b".", b"").isdigit()]
    assert any(host.replace(b".", b"").isdigit() for host in own_group)       # IP literals
    assert any(not host.replace(b".", b"").isdigit() for host in own_group)   # suffix-less names
    assert sum(a != b for a, b in zip(labels, icann)) > 100                    # hosts under private suffixes
    _, (ids,) = data.index_groups(data.group_labels(data.canonicalize_many(raw_nonkeys, lbf.KIND_HOST)))
    sizes = np.bincount(ids)
    assert sizes.max() >= 50 and np.count_nonzero(sizes == 1) >= 500           # skewed sizes, many singletons


def digit_share(hosts):
    blob = np.frombuffer(b"".join(hosts), dtype=np.uint8)
    return float(np.mean((blob >= 0x30) & (blob <= 0x39)))


def test_synthetic_classes_differ_only_when_learnable():
    keys, nonkeys = data.make_synthetic_hosts(5, 4000, 4000, learnable=True)
    assert digit_share(keys) > 2 * digit_share(nonkeys)
    keys, nonkeys = data.make_synthetic_hosts(5, 4000, 4000, learnable=False)
    assert abs(digit_share(keys) - digit_share(nonkeys)) < 0.02


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def reference_deal(group_of_item, seed, weights=(2, 1, 2)):
    """The dealing rule written out with exact fractions, group by group."""
    generator = rng(seed)
    ids, sizes = np.unique(group_of_item, return_counts=True)
    pool_of = {}
    items = [0, 0, 0]
    for low, high in data.GROUP_STRATA:
        members = [i for i in range(len(ids)) if sizes[i] >= low and (high is None or sizes[i] <= high)]
        order = generator.permutation(len(members))
        for j in order.tolist():
            group = members[j]
            ratios = [Fraction(items[p], weights[p]) for p in range(3)]
            tied = [p for p in range(3) if ratios[p] == min(ratios)]
            pool = tied[0] if len(tied) == 1 else tied[int(generator.integers(len(tied)))]
            pool_of[int(ids[group])] = pool
            items[pool] += int(sizes[group])
    assignment = np.array([pool_of[int(g)] for g in group_of_item])
    return tuple(np.flatnonzero(assignment == p) for p in range(3))


def skewed_groups(seed, n_items):
    """Group ids with a few large groups and many small ones, as arbitrary integers."""
    r = rng(seed)
    n_groups = max(3, n_items // 3)
    weights = 1.0 / (np.arange(n_groups) + 20.0)
    ids = r.choice(n_groups, size=n_items, p=weights / weights.sum())
    return (ids * 7 - 1000).astype(np.int64)   # not dense, not starting at 0


@pytest.mark.parametrize("seed,n_items", [(1, 1000), (2, 5000), (3, 20_000), (4, 400)])
def test_deal_groups_follows_the_stated_algorithm(seed, n_items):
    groups = skewed_groups(seed, n_items)
    pools = data.deal_groups(groups, 100 + seed)
    for got, expected in zip(pools, reference_deal(groups, 100 + seed)):
        assert got.dtype == np.int64
        assert np.array_equal(got, expected)


def test_deal_groups_with_other_weights_follows_the_algorithm_too():
    groups = skewed_groups(9, 3000)
    pools = data.deal_groups(groups, 5, weights=(1, 1, 3), tolerance=1.0)
    for got, expected in zip(pools, reference_deal(groups, 5, weights=(1, 1, 3))):
        assert np.array_equal(got, expected)


@pytest.mark.parametrize("n_nonkeys", [300, 1000, 5000, 20_000])
@pytest.mark.parametrize("seed", [101, 102, 103])
def test_grouped_split_no_group_in_two_pools_and_pools_on_target(seed, n_nonkeys):
    dataset = synthetic_dataset(seed=seed, n_keys=200, n_nonkeys=n_nonkeys)
    split = data.make_split(dataset, seed)
    pools = (split.train_idx, split.val_idx, split.test_idx)
    total = len(dataset.nonkeys)
    # a partition of the non-keys, each pool sorted
    assert np.array_equal(np.sort(np.concatenate(pools)), np.arange(total))
    for pool in pools:
        assert pool.dtype == np.int64 and np.all(np.diff(pool) > 0)
    # no registrable domain in two pools: by id and by recomputed label
    group_sets = [set(dataset.nonkey_group[pool].tolist()) for pool in pools]
    labels = data.group_labels(dataset.nonkeys)
    label_sets = [{labels[i] for i in pool.tolist()} for pool in pools]
    for a in range(3):
        for b in range(a + 1, 3):
            assert not group_sets[a] & group_sets[b]
            assert not label_sets[a] & label_sets[b]
    # each pool within 1 percentage point of 40 / 20 / 40
    for pool, target in zip(pools, (0.4, 0.2, 0.4)):
        assert abs(len(pool) / total - target) <= 0.01
    stats = split.stats
    assert (stats["n_train"], stats["n_val"], stats["n_test"]) == tuple(len(pool) for pool in pools)
    assert (stats["groups_train"], stats["groups_val"], stats["groups_test"]) == tuple(len(s) for s in group_sets)
    for name, pool in (("val", split.val_idx), ("test", split.test_idx)):
        largest = np.bincount(dataset.nonkey_group[pool]).max() / len(pool)
        assert stats[f"{name}_top_group_share"] == pytest.approx(largest)
    assert stats["groups_disjoint"] is True
    assert split.seed == seed and split.split_type == data.SPLIT_GROUPED
    json.dumps(stats)
    data.check_cell(dataset, split, len(dataset.keys))


def test_split_is_a_function_of_the_seed():
    dataset = synthetic_dataset(seed=7, n_keys=300, n_nonkeys=4000)
    first, again, other = data.make_split(dataset, 101), data.make_split(dataset, 101), data.make_split(dataset, 102)
    for name in ("train_idx", "val_idx", "test_idx", "key_perm"):
        assert np.array_equal(getattr(first, name), getattr(again, name))
    assert not np.array_equal(first.test_idx, other.test_idx)
    assert not np.array_equal(first.key_perm, other.key_perm)
    assert np.array_equal(first.key_perm, data.key_permutation(len(dataset.keys), data.derive_seed(101, "keys")))
    expected = data.deal_groups(dataset.nonkey_group, data.derive_seed(101, "split"))
    assert np.array_equal(first.val_idx, expected[1])


def test_item_split_ignores_groups_and_is_exactly_on_target():
    dataset = synthetic_dataset(seed=7, n_keys=300, n_nonkeys=4000)
    split = data.make_split(dataset, 101, data.SPLIT_ITEM)
    assert (len(split.train_idx), len(split.val_idx), len(split.test_idx)) == (1600, 800, 1600)
    assert split.stats["groups_disjoint"] is None and split.split_type == data.SPLIT_ITEM
    # a random item split puts registrable domains on both sides
    assert set(dataset.nonkey_group[split.train_idx].tolist()) & set(dataset.nonkey_group[split.test_idx].tolist())
    data.check_cell(dataset, split, 10)
    ungrouped = data.build_dataset("t", lbf.KIND_TIMESTAMP, [b"k%d" % i for i in range(10)],
                                   [b"n%d" % i for i in range(500)], grouped=False)
    item = data.make_split(ungrouped, 101, data.SPLIT_ITEM)
    assert (len(item.train_idx), len(item.val_idx), len(item.test_idx)) == (200, 100, 200)
    assert item.stats["groups_test"] == 200 and item.stats["test_top_group_share"] == pytest.approx(1 / 200)
    with pytest.raises(ValueError):
        data.make_split(ungrouped, 101, data.SPLIT_GROUPED)
    with pytest.raises(ValueError):
        data.make_split(dataset, 101, "random")


def test_deal_groups_refuses_a_split_off_target():
    one_giant = np.concatenate([np.zeros(600, dtype=np.int64), np.arange(1, 401, dtype=np.int64)])
    with pytest.raises(lbf.DataAssertionError):
        data.deal_groups(one_giant, 1)
    assert sum(len(pool) for pool in data.deal_groups(one_giant, 1, tolerance=1.0)) == 1000
    with pytest.raises(lbf.DataAssertionError):
        data.deal_groups(np.zeros(50, dtype=np.int64), 1)        # a single group cannot be split
    with pytest.raises(ValueError):
        data.deal_groups(np.zeros(0, dtype=np.int64), 1)
    for weights in ((2, 0, 2), (2, -1, 2)):
        with pytest.raises(ValueError):
            data.deal_groups(np.arange(100, dtype=np.int64), 1, weights=weights)
    with pytest.raises(TypeError):
        data.deal_groups(np.arange(100, dtype=np.float64), 1)


def test_larger_strata_are_dealt_before_smaller_ones():
    # three groups of 1000 and many singletons: with largest-first dealing each
    # pool receives exactly one large group whatever the seed
    groups = np.concatenate([np.repeat(np.array([5, 6, 7]), 1000), np.arange(100, 4600)]).astype(np.int64)
    for seed in range(20):
        pools = data.deal_groups(groups, seed)
        large = [set(groups[pool].tolist()) & {5, 6, 7} for pool in pools]
        assert sorted(len(s) for s in large) == [1, 1, 1]
        assert [len(pool) for pool in pools] == [3000, 1500, 3000]


# ---------------------------------------------------------------------------
# Key subsets and samples
# ---------------------------------------------------------------------------


def test_key_subsets_are_nested_and_resolved():
    dataset = synthetic_dataset(seed=2, n_keys=500, n_nonkeys=1000)
    split = data.make_split(dataset, 101)
    total = len(dataset.keys)
    assert sorted(split.key_perm.tolist()) == list(range(total)) and split.key_perm.dtype == np.int64
    previous = np.zeros(0, dtype=np.int64)
    for n in (1, 10, 137, total):
        subset = data.key_subset(split, n)
        assert subset.dtype == np.int64 and subset.shape == (n,)
        assert np.array_equal(subset[:len(previous)], previous)     # nested, in permutation order
        previous = subset
    assert data.resolve_key_count("all", dataset) == total
    assert data.resolve_key_count(17, dataset) == 17
    for bad in (0, -3, total + 1):
        with pytest.raises(lbf.DataAssertionError):
            data.resolve_key_count(bad, dataset)
        with pytest.raises(lbf.DataAssertionError):
            data.key_subset(split, bad)
    with pytest.raises(ValueError):
        data.resolve_key_count("ALL", dataset)
    with pytest.raises(TypeError):
        data.resolve_key_count(2.0, dataset)


def test_uninserted_sample_is_fixed_across_key_counts():
    dataset = synthetic_dataset(seed=2, n_keys=500, n_nonkeys=1000)
    split = data.make_split(dataset, 101)
    total = len(dataset.keys)
    fixed = data.uninserted_indices(split, 1, 100)
    assert fixed.shape == (100,) and np.array_equal(fixed, split.key_perm[total - 100:])
    for n in (1, 50, total - 100):
        sample = data.uninserted_indices(split, n, 100)
        assert np.array_equal(sample, fixed)
        assert not set(sample.tolist()) & set(data.key_subset(split, n).tolist())
    late = data.uninserted_indices(split, total - 30, 100)
    assert np.array_equal(late, split.key_perm[total - 30:])
    assert data.uninserted_indices(split, total, 100).shape == (0,)
    for n, size in ((0, 10), (total + 1, 10), (5, 0)):
        with pytest.raises(ValueError):
            data.uninserted_indices(split, n, size)


def test_sampling_more_items_than_a_pool_holds_raises():
    sample = data.sample_indices(1000, 100, 7)
    assert sample.dtype == np.int64 and sample.shape == (100,)
    assert np.all(np.diff(sample) > 0) and sample.min() >= 0 and sample.max() < 1000
    assert np.array_equal(sample, data.sample_indices(1000, 100, 7))
    assert not np.array_equal(sample, data.sample_indices(1000, 100, 8))
    assert np.array_equal(sample, np.sort(rng(7).choice(1000, 100, replace=False)))
    assert np.array_equal(data.sample_indices(50, 50, 1), np.arange(50))
    assert data.sample_indices(50, 0, 1).shape == (0,)
    dataset = synthetic_dataset(seed=2, n_keys=50, n_nonkeys=500)
    split = data.make_split(dataset, 101)
    for population, size in ((len(split.val_idx), len(split.val_idx) + 1), (10, 11), (0, 1)):
        with pytest.raises(lbf.DataAssertionError):
            data.sample_indices(population, size, 3)
    with pytest.raises(ValueError):
        data.sample_indices(-1, 0, 3)
    with pytest.raises(ValueError):
        data.sample_indices(10, -1, 3)


# ---------------------------------------------------------------------------
# Per-cell assertions
# ---------------------------------------------------------------------------


def replace(obj, **changes):
    fields = {name: getattr(obj, name) for name in obj.__dataclass_fields__}
    fields.update(changes)
    return type(obj)(**fields)


def cell():
    dataset = synthetic_dataset(seed=5, n_keys=400, n_nonkeys=2000)
    return dataset, data.make_split(dataset, 101)


def test_check_cell_accepts_a_sound_cell():
    dataset, split = cell()
    for n in (1, 100, len(dataset.keys)):
        data.check_cell(dataset, split, n)


def test_check_cell_rejects_more_keys_than_exist():
    dataset, split = cell()
    with pytest.raises(lbf.DataAssertionError, match=r"n <= \|K\|"):
        data.check_cell(dataset, split, len(dataset.keys) + 1)
    with pytest.raises(lbf.DataAssertionError):
        data.check_cell(dataset, split, 0)


def test_check_cell_rejects_a_repeated_key():
    dataset, split = cell()
    perm = split.key_perm.copy()
    perm[7] = perm[3]                                   # the same key index twice
    with pytest.raises(lbf.DataAssertionError, match="set"):
        data.check_cell(dataset, replace(split, key_perm=perm), 50)
    data.check_cell(dataset, replace(split, key_perm=perm), 5)   # the repeat lies outside K_5
    keys = dataset.keys.to_list()
    keys[int(split.key_perm[1])] = keys[int(split.key_perm[0])]   # two key rows holding one string
    with pytest.raises(lbf.DataAssertionError, match="set"):
        data.check_cell(replace(dataset, keys=data.StrTable.from_list(keys)), split, 50)


@pytest.mark.parametrize("pool", ["train", "val", "test"])
def test_check_cell_rejects_a_key_among_the_non_keys(pool):
    dataset, split = cell()
    nonkeys = dataset.nonkeys.to_list()
    position = int(getattr(split, f"{pool}_idx")[3])
    nonkeys[position] = dataset.keys[int(split.key_perm[0])]
    planted = replace(dataset, nonkeys=data.StrTable.from_list(nonkeys))
    with pytest.raises(lbf.DataAssertionError, match=pool):
        data.check_cell(planted, split, 10)


def test_check_cell_rejects_pools_that_share_an_item():
    dataset, split = cell()
    shared = replace(split, val_idx=np.sort(np.append(split.val_idx, split.test_idx[0])))
    with pytest.raises(lbf.DataAssertionError, match="index"):
        data.check_cell(dataset, shared, 10)
    repeated = replace(split, train_idx=np.sort(np.append(split.train_idx, split.train_idx[0])))
    with pytest.raises(lbf.DataAssertionError, match="index"):
        data.check_cell(dataset, repeated, 10)
    nonkeys = dataset.nonkeys.to_list()
    nonkeys[int(split.test_idx[0])] = nonkeys[int(split.train_idx[0])]   # one string at two indices
    with pytest.raises(lbf.DataAssertionError, match="string"):
        data.check_cell(replace(dataset, nonkeys=data.StrTable.from_list(nonkeys)), split, 10)
    outside = replace(split, test_idx=np.append(split.test_idx, len(dataset.nonkeys)))
    with pytest.raises(lbf.DataAssertionError):
        data.check_cell(dataset, outside, 10)


def test_check_cell_rejects_a_group_in_two_pools():
    dataset, split = cell()
    groups = dataset.nonkey_group.copy()
    groups[int(split.val_idx[0])] = groups[int(split.test_idx[0])]
    planted = replace(dataset, nonkey_group=groups)
    with pytest.raises(lbf.DataAssertionError, match="group"):
        data.check_cell(planted, split, 10)
    # the item split does not make this assertion
    data.check_cell(planted, replace(split, split_type=data.SPLIT_ITEM), 10)


# ---------------------------------------------------------------------------
# Dataset and split directories
# ---------------------------------------------------------------------------


def assert_same_dataset(a, b):
    assert (a.name, a.kind) == (b.name, b.kind)
    assert a.keys.to_list() == b.keys.to_list() and a.nonkeys.to_list() == b.nonkeys.to_list()
    assert np.array_equal(a.nonkey_group, b.nonkey_group)
    assert (a.key_group is None) == (b.key_group is None)
    if a.key_group is not None:
        assert np.array_equal(a.key_group, b.key_group)
        assert a.group_names.to_list() == b.group_names.to_list()
    else:
        assert a.group_names is None and b.group_names is None
    assert sorted(a.extras) == sorted(b.extras)
    for name in a.extras:
        assert a.extras[name].to_list() == b.extras[name].to_list()
    assert json.loads(json.dumps(dict(a.meta))) == json.loads(json.dumps(dict(b.meta)))


@pytest.mark.parametrize("mmap", [True, False])
def test_dataset_directory_round_trip(tmp_path, mmap):
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(3, 200, 900)
    dataset = data.build_dataset("syn", lbf.KIND_HOST, raw_keys, raw_nonkeys,
                                 extras={"probe": [b"q1.example.com", b"q2.example.com"]},
                                 sources=[{"path": "nowhere", "sha256": "00"}])
    directory = tmp_path / "ds"
    data.save_dataset(dataset, directory)
    assert sorted(p.name for p in directory.iterdir()) == sorted([
        "meta.json", "keys.bin", "keys.off.npy", "nonkeys.bin", "nonkeys.off.npy", "groups.bin", "groups.off.npy",
        "key_group.npy", "nonkey_group.npy", "extra_probe.bin", "extra_probe.off.npy",
    ])
    loaded = data.load_dataset(directory, mmap=mmap)
    assert_same_dataset(dataset, loaded)
    meta = json.loads((directory / "meta.json").read_text())
    assert meta["sources"] == [{"path": "nowhere", "sha256": "00"}]
    assert set(meta) >= {"schema", "name", "kind", "n_keys", "n_nonkeys", "n_groups", "extras", "counts",
                         "sources", "grouping", "digests"}
    with pytest.raises(FileExistsError):
        data.save_dataset(dataset, directory)


def test_ungrouped_dataset_directory_round_trip(tmp_path):
    dataset = data.build_dataset("toy", lbf.KIND_TIMESTAMP, [b"k1", b"k2"], [b"n1", b"n2", b"n3"],
                                 grouped=False, extras={"w": [b"w1"]})
    data.save_dataset(dataset, tmp_path / "toy")
    assert not (tmp_path / "toy" / "groups.bin").exists()
    assert_same_dataset(dataset, data.load_dataset(tmp_path / "toy"))


def test_load_dataset_detects_changed_or_missing_files(tmp_path):
    dataset = synthetic_dataset(n_keys=100, n_nonkeys=600)
    with pytest.raises(FileNotFoundError):
        data.load_dataset(tmp_path / "absent")

    def fresh(name):
        data.save_dataset(dataset, tmp_path / name)
        return tmp_path / name

    directory = fresh("a")
    blob = bytearray((directory / "nonkeys.bin").read_bytes())
    blob[10] ^= 1
    (directory / "nonkeys.bin").write_bytes(bytes(blob))
    with pytest.raises(lbf.FormatError, match="digest"):
        data.load_dataset(directory)

    directory = fresh("b")
    np.save(directory / "nonkey_group.npy", np.asarray(dataset.nonkey_group)[:-1])
    with pytest.raises(lbf.FormatError):
        data.load_dataset(directory)

    directory = fresh("c")
    (directory / "keys.off.npy").unlink()
    with pytest.raises(FileNotFoundError):
        data.load_dataset(directory)

    directory = fresh("d")
    meta = json.loads((directory / "meta.json").read_text())
    meta["schema"] = data.DATASET_SCHEMA + 1
    (directory / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(lbf.FormatError):
        data.load_dataset(directory)

    # A dataset directory of the earlier schema, whose digests did not cover
    # the grouping, is refused.
    directory = fresh("e")
    meta = json.loads((directory / "meta.json").read_text())
    meta["schema"] = 1
    for label in ("groups", "key_group", "nonkey_group", "grouping"):
        del meta["digests"][label]
    (directory / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(lbf.FormatError, match="schema"):
        data.load_dataset(directory)


def _rewrite_meta(directory, change):
    meta = json.loads((directory / "meta.json").read_text())
    change(meta)
    (directory / "meta.json").write_text(json.dumps(meta))


def test_load_dataset_binds_the_grouping_to_the_recorded_digests(tmp_path):
    dataset = synthetic_dataset(n_keys=300, n_nonkeys=1500)

    def fresh(name):
        data.save_dataset(dataset, tmp_path / name)
        return tmp_path / name

    data.load_dataset(fresh("ok"))

    # Group ids of the non-keys permuted on disk: same shape, same range.
    directory = fresh("permuted")
    ids = np.load(directory / "nonkey_group.npy")
    permuted = np.random.default_rng(0).permutation(ids)
    assert not np.array_equal(permuted, ids)
    np.save(directory / "nonkey_group.npy", permuted)
    with pytest.raises(lbf.FormatError, match="digest of nonkey_group"):
        data.load_dataset(directory)

    directory = fresh("keys-permuted")
    ids = np.load(directory / "key_group.npy")
    np.save(directory / "key_group.npy", ids[::-1].copy())
    with pytest.raises(lbf.FormatError, match="digest of key_group"):
        data.load_dataset(directory)

    # One group name changed, same length: offsets and counts still agree.
    directory = fresh("names")
    blob = bytearray((directory / "groups.bin").read_bytes())
    blob[0] = ord("z") if blob[0] != ord("z") else ord("y")
    (directory / "groups.bin").write_bytes(bytes(blob))
    with pytest.raises(lbf.FormatError, match="digest of groups"):
        data.load_dataset(directory)

    # The grouping record edited without its digest.
    directory = fresh("record")
    _rewrite_meta(directory, lambda meta: meta["grouping"].update(include_psl_private_domains=False))
    with pytest.raises(lbf.FormatError, match="digest of grouping"):
        data.load_dataset(directory)

    # A missing digest or a missing record is refused as well.
    directory = fresh("no-digest")
    _rewrite_meta(directory, lambda meta: meta["digests"].pop("nonkey_group"))
    with pytest.raises(lbf.FormatError, match="digest of nonkey_group"):
        data.load_dataset(directory)
    directory = fresh("no-record")
    _rewrite_meta(directory, lambda meta: meta.pop("grouping"))
    with pytest.raises(lbf.FormatError, match="grouping record"):
        data.load_dataset(directory)


def test_a_dataset_grouped_with_another_suffix_snapshot_is_refused(tmp_path):
    dataset = synthetic_dataset(n_keys=100, n_nonkeys=600)
    other = dict(dataset.meta["grouping"], suffix_snapshot_sha256="0" * 64)
    assert other["suffix_snapshot_sha256"] != data.suffix_snapshot_sha256()
    stale = replace(dataset, meta=dict(dataset.meta, grouping=other))
    # Saved consistently (the digests cover the record), so only the
    # comparison with the installed snapshot can catch it.
    data.save_dataset(stale, tmp_path / "stale")
    with pytest.raises(lbf.EnvironmentMismatch, match="suffix snapshot"):
        data.load_dataset(tmp_path / "stale")
    with pytest.raises(lbf.EnvironmentMismatch, match="suffix snapshot"):
        data.make_split(stale, 101)
    data.make_split(stale, 101, data.SPLIT_ITEM)        # an item split uses no grouping


def test_the_data_identity_covers_the_grouping():
    from lbf import run

    raw_keys, raw_nonkeys = data.make_synthetic_hosts(3, 200, 900)
    dataset = data.build_dataset("syn", lbf.KIND_HOST, raw_keys, raw_nonkeys)
    base = run.data_sha256(dataset.meta)
    assert base == run.data_sha256(data.build_dataset("syn", lbf.KIND_HOST, raw_keys, raw_nonkeys).meta)

    def variant(**changes):
        changed = replace(dataset, **changes)
        return run.data_sha256(data._with_meta(changed, {"grouping": dataset.meta["grouping"]}).meta)

    assert variant() == base
    # Same strings, another assignment of group ids, other names, or another
    # grouping record: another data identity each time.
    permuted = np.random.default_rng(1).permutation(dataset.nonkey_group)
    assert not np.array_equal(permuted, dataset.nonkey_group)
    assert variant(nonkey_group=permuted) != base
    assert variant(key_group=dataset.key_group[::-1].copy()) != base
    names = dataset.group_names.to_list()
    names[0] = names[0] + b"x"
    assert variant(group_names=data.StrTable.from_list(names)) != base
    icann = dict(dataset.meta["grouping"], include_psl_private_domains=False)
    assert run.data_sha256(data._with_meta(dataset, {"grouping": icann}).meta) != base
    snapshot = dict(dataset.meta["grouping"], suffix_snapshot_sha256="0" * 64)
    assert run.data_sha256(data._with_meta(dataset, {"grouping": snapshot}).meta) != base


def test_a_grouped_split_recomputes_the_groups_from_the_strings():
    dataset = synthetic_dataset(seed=4, n_keys=300, n_nonkeys=6000)
    recomputed = data.recomputed_group_ids(dataset, "nonkeys")
    assert np.array_equal(recomputed, dataset.nonkey_group)
    assert np.array_equal(data.recomputed_group_ids(dataset, "keys"), dataset.key_group)
    split = data.make_split(dataset, 101)
    assert split.stats["groups_disjoint"] is True and split.stats["labels_disjoint"] is True
    assert data.make_split(dataset, 101, data.SPLIT_ITEM).stats["labels_disjoint"] is None

    # Group ids that are valid, in range and stored consistently, but do not
    # belong to the strings they label. Dealing such ids gives pools that are
    # disjoint by id while registrable domains straddle the pools.
    permuted = np.random.default_rng(2).permutation(dataset.nonkey_group)
    mislabelled = data._with_meta(replace(dataset, nonkey_group=permuted), {"grouping": dataset.meta["grouping"]})
    pools = data.deal_groups(permuted, data.derive_seed(101, "split"))
    assert not data._pools_share_a_value([np.unique(permuted[index]) for index in pools])
    labels = data.group_labels(dataset.nonkeys)
    label_sets = [{labels[i] for i in pool.tolist()} for pool in pools]
    assert (label_sets[0] & label_sets[1]) or (label_sets[0] & label_sets[2]) or (label_sets[1] & label_sets[2])
    with pytest.raises(lbf.DataAssertionError, match="registrable domain"):
        data.make_split(mislabelled, 101)
    with pytest.raises(lbf.DataAssertionError, match="registrable domain"):
        data.recomputed_group_ids(mislabelled, "nonkeys")

    # Group names that are not the domains of the strings.
    names = dataset.group_names.to_list()
    renamed = data._with_meta(
        replace(dataset, group_names=data.StrTable.from_list([b"g%06d" % i for i in range(len(names))])),
        {"grouping": dataset.meta["grouping"]})
    with pytest.raises(lbf.DataAssertionError, match="not among the group names"):
        data.make_split(renamed, 101)
    # Duplicate group names would let one domain carry two ids.
    doubled = replace(dataset, group_names=data.StrTable.from_list([names[0]] + names[:-1]))
    with pytest.raises(lbf.DataAssertionError, match="distinct"):
        data.recomputed_group_ids(doubled, "nonkeys")
    # No grouping record.
    with pytest.raises(lbf.DataAssertionError, match="grouping record"):
        data.make_split(replace(dataset, meta={}), 101)

    # A grouping with ICANN suffixes only is recomputed with that setting.
    labels_icann = [data.group_labels(t, icann_only=True) for t in (dataset.keys, dataset.nonkeys)]
    names_icann, (kg, ng) = data.index_groups(*labels_icann)
    assert len(names_icann) < len(names)       # private suffixes merged into their parent domains
    icann = data._with_meta(
        replace(dataset, group_names=names_icann, key_group=kg, nonkey_group=ng),
        {"grouping": dict(dataset.meta["grouping"], include_psl_private_domains=False)})
    assert data.make_split(icann, 101).stats["labels_disjoint"] is True
    with pytest.raises(lbf.DataAssertionError):
        data.make_split(replace(icann, meta=dataset.meta), 101)      # recorded as private-suffix grouping


def test_check_cell_requires_a_grouped_split_that_recomputed_its_groups():
    dataset, split = cell()
    stats = dict(split.stats)
    del stats["labels_disjoint"]
    with pytest.raises(lbf.DataAssertionError, match="recomputed"):
        data.check_cell(dataset, replace(split, stats=stats), 10)
    with pytest.raises(lbf.DataAssertionError, match="recomputed"):
        data.check_cell(dataset, replace(split, stats=dict(split.stats, labels_disjoint=None)), 10)


def test_split_directory_round_trip(tmp_path):
    dataset = synthetic_dataset(n_keys=100, n_nonkeys=600)
    split = data.make_split(dataset, 101)
    data.save_split(split, tmp_path / "split")
    assert sorted(p.name for p in (tmp_path / "split").iterdir()) == [
        "key_perm.npy", "split.json", "test_idx.npy", "train_idx.npy", "val_idx.npy",
    ]
    for mmap in (True, False):
        loaded = data.load_split(tmp_path / "split", mmap=mmap)
        assert (loaded.seed, loaded.split_type) == (split.seed, split.split_type)
        assert dict(loaded.stats) == dict(split.stats)
        for name in ("train_idx", "val_idx", "test_idx", "key_perm"):
            assert np.array_equal(getattr(loaded, name), getattr(split, name))
            assert getattr(loaded, name).dtype == np.int64
        data.check_cell(dataset, loaded, 50)
    with pytest.raises(FileNotFoundError):
        data.load_split(tmp_path / "absent")
    np.save(tmp_path / "split" / "val_idx.npy", split.val_idx[:-1])
    with pytest.raises(lbf.FormatError):
        data.load_split(tmp_path / "split")


# ---------------------------------------------------------------------------
# Derived datasets and the config block
# ---------------------------------------------------------------------------


def test_swap_roles_exchanges_the_lists():
    dataset = data.build_dataset("syn", lbf.KIND_HOST, *data.make_synthetic_hosts(3, 200, 900),
                                 extras={"probe": [b"q.example.com"]})
    swapped = data.swap_roles(dataset, "swapped")
    assert swapped.name == "swapped" and swapped.kind == dataset.kind and not swapped.extras
    assert swapped.keys.to_list() == dataset.nonkeys.to_list()
    assert swapped.nonkeys.to_list() == dataset.keys.to_list()
    assert np.array_equal(swapped.key_group, dataset.nonkey_group)
    assert np.array_equal(swapped.nonkey_group, dataset.key_group)
    assert swapped.meta["n_keys"] == len(dataset.nonkeys) and swapped.meta["n_nonkeys"] == len(dataset.keys)
    assert swapped.meta["digests"] == {
        "keys": dataset.meta["digests"]["nonkeys"], "nonkeys": dataset.meta["digests"]["keys"],
        "key_group": dataset.meta["digests"]["nonkey_group"], "nonkey_group": dataset.meta["digests"]["key_group"],
        "groups": dataset.meta["digests"]["groups"], "grouping": dataset.meta["digests"]["grouping"],
    }
    data.check_cell(swapped, data.make_split(swapped, 101), 100)


def test_random_half_is_a_seeded_partition():
    hosts = data.dedup_sorted(sum(data.make_synthetic_hosts(3, 500, 1501), []))
    dataset = data.random_half(hosts, 9, "c0", lbf.KIND_HOST)
    assert len(dataset.keys) == len(hosts) // 2 and len(dataset.nonkeys) == len(hosts) - len(hosts) // 2
    assert sorted(dataset.keys.to_list() + dataset.nonkeys.to_list()) == hosts.to_list()
    assert dataset.keys.to_list() == sorted(dataset.keys) and dataset.nonkeys.to_list() == sorted(dataset.nonkeys)
    permutation = rng(9).permutation(len(hosts))
    assert dataset.keys.to_list() == sorted(hosts[int(i)] for i in permutation[:len(hosts) // 2])
    labels = data.group_labels(dataset.nonkeys)
    assert [dataset.group_names[int(g)] for g in dataset.nonkey_group] == labels
    assert data.random_half(hosts, 9, "c0", lbf.KIND_HOST).meta["digests"] == dataset.meta["digests"]
    assert data.random_half(hosts, 10, "c0", lbf.KIND_HOST).meta["digests"] != dataset.meta["digests"]
    data.check_cell(dataset, data.make_split(dataset, 101), 100)
    with pytest.raises(ValueError):
        data.random_half(data.StrTable.from_list([b"b", b"a"]), 1, "c0", lbf.KIND_HOST)
    with pytest.raises(ValueError):
        data.random_half(data.StrTable.from_list([b"a", b"a"]), 1, "c0", lbf.KIND_HOST)
    with pytest.raises(ValueError):
        data.random_half(data.StrTable.from_list([b"a"]), 1, "c0", lbf.KIND_HOST)


def test_get_dataset_generated_kinds(tmp_path):
    spec = {"kind": "synthetic_hosts", "name": "syn", "data_seed": 4, "n_keys": 150, "n_nonkeys": 600, "learnable": True}
    dataset = data.get_dataset(spec, 101, tmp_path)
    assert (dataset.name, dataset.kind) == ("syn", lbf.KIND_HOST)
    assert (len(dataset.keys), len(dataset.nonkeys)) == (150, 600)
    assert data.get_dataset(spec, 999, tmp_path).meta["digests"] == dataset.meta["digests"]
    assert not data.dataset_is_seed_dependent(spec)
    per_run = dict(spec, data_seed="run")
    assert data.dataset_is_seed_dependent(per_run)
    first, second = data.get_dataset(per_run, 101, tmp_path), data.get_dataset(per_run, 102, tmp_path)
    assert first.meta["digests"] != second.meta["digests"]
    fixed = dict(spec, data_seed=data.derive_seed(101, "data"))
    assert data.get_dataset(fixed, 5, tmp_path).meta["digests"] == first.meta["digests"]

    toy = {"kind": "timestamps", "name": "toy", "data_seed": "run", "n_keys": 300, "n_nonkeys": 2000, "n_w": 200}
    dataset = data.get_dataset(toy, 101, tmp_path)
    assert dataset.kind == lbf.KIND_TIMESTAMP and dataset.group_names is None
    assert (len(dataset.keys), len(dataset.nonkeys), len(dataset.extras["w"])) == (300, 2000, 200)
    assert all(len(s) == 19 for s in dataset.keys)
    assert not set(dataset.extras["w"]) & set(dataset.keys)
    split = data.make_split(dataset, 101, data.SPLIT_ITEM)
    data.check_cell(dataset, split, 300)
    assert data.dataset_is_seed_dependent(toy)


def test_get_dataset_stored_kinds(tmp_path):
    dataset = synthetic_dataset(n_keys=100, n_nonkeys=600, name="kept")
    data.save_dataset(dataset, tmp_path / "sub" / "kept")
    spec = {"kind": "stored", "name": "kept", "path": "sub/kept"}
    assert_same_dataset(dataset, data.get_dataset(spec, 101, tmp_path))
    assert not data.dataset_is_seed_dependent(spec)
    with pytest.raises(lbf.FormatError):
        data.get_dataset(dict(spec, name="other"), 101, tmp_path)
    with pytest.raises(lbf.FormatError):
        data.get_dataset(dict(spec, path="../kept"), 101, tmp_path)

    hosts = data.dedup_sorted(dataset.keys.to_list() + dataset.nonkeys.to_list())
    hosts.save(tmp_path / "hosts")
    half = {"kind": "random_half", "name": "c0", "path": "hosts", "string_kind": lbf.KIND_HOST, "data_seed": 3}
    got = data.get_dataset(half, 101, tmp_path)
    assert got.meta["digests"] == data.random_half(hosts, 3, "c0", lbf.KIND_HOST).meta["digests"]
    assert not data.dataset_is_seed_dependent(half)
    assert data.dataset_is_seed_dependent(dict(half, data_seed="run"))
    seeded = data.get_dataset(dict(half, data_seed="run"), 101, tmp_path)
    assert seeded.meta["digests"] == data.random_half(hosts, data.derive_seed(101, "data"), "c0", lbf.KIND_HOST).meta["digests"]


@pytest.mark.parametrize("spec", [
    {},
    {"kind": "nothing", "name": "x"},
    {"kind": "stored", "name": "x"},
    {"kind": "stored", "name": "x", "path": "p", "extra": 1},
    {"kind": "synthetic_hosts", "name": "x", "data_seed": 1, "n_keys": 5, "n_nonkeys": 5},
    {"kind": "synthetic_hosts", "name": "x", "data_seed": "each", "n_keys": 5, "n_nonkeys": 5, "learnable": True},
    {"kind": "synthetic_hosts", "name": "x", "data_seed": 1, "n_keys": -5, "n_nonkeys": 5, "learnable": True},
    {"kind": "timestamps", "name": "x", "data_seed": 1, "n_keys": 5, "n_nonkeys": 5},
    {"kind": "random_half", "name": "x", "path": "p", "string_kind": "hostname", "data_seed": 1},
])
def test_get_dataset_rejects_malformed_blocks(tmp_path, spec):
    with pytest.raises(lbf.FormatError):
        data.get_dataset(spec, 101, tmp_path)


# ---------------------------------------------------------------------------
# Raw-source readers
# ---------------------------------------------------------------------------


def test_readers(tmp_path):
    path = tmp_path / "list.json"
    path.write_text(json.dumps(["http://a.com/", "b.org", "caf\u00e9.fr"]), encoding="utf-8")
    assert data.read_json_list(path) == ["http://a.com/", "b.org", "caf\u00e9.fr"]
    assert data.sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    for bad in ('{"a": 1}', '["a", 2]', "not json"):
        path.write_text(bad)
        with pytest.raises(lbf.FormatError):
            data.read_json_list(path)

    text = b"a.com\n\n  b.org \r\nhttp://c.net/x y\n\xff.com\n\n"
    (tmp_path / "lines.txt").write_bytes(text)
    with gzip.open(tmp_path / "lines.txt.gz", "wb") as handle:
        handle.write(text)
    expected = [b"a.com", b"b.org", b"http://c.net/x y", b"\xff.com"]
    assert data.read_lines(tmp_path / "lines.txt") == expected
    assert data.read_lines(tmp_path / "lines.txt.gz") == expected

    table = "origin,rank\nhttps://www.a.com,1000\nhttp://b.org:8080,5000\nhttps://[2001:db8::1]:8443,5000\nc.net,10000\n"
    (tmp_path / "origins.csv").write_text(table)
    with gzip.open(tmp_path / "origins.csv.gz", "wt") as handle:
        handle.write(table)
    hosts = [b"www.a.com", b"b.org", b"[2001:db8::1]", b"c.net"]
    assert data.read_origin_hosts(tmp_path / "origins.csv") == hosts
    assert data.read_origin_hosts(tmp_path / "origins.csv.gz") == hosts
    assert data.read_origin_hosts(tmp_path / "origins.csv", column="rank") == [b"1000", b"5000", b"5000", b"10000"]
    with pytest.raises(lbf.FormatError):
        data.read_origin_hosts(tmp_path / "origins.csv", column="host")


# ---------------------------------------------------------------------------
# Independence from the string hash seed
# ---------------------------------------------------------------------------

HASHSEED_PROGRAM = r"""
import hashlib, json, sys
import numpy as np
import lbf
from lbf import data

raw_keys, raw_nonkeys = data.make_synthetic_hosts(31, 800, 4000)
# duplicates in other spellings, a shared string, URL-shaped and suffix-less entries, all in a scrambled order
raw_keys = raw_keys + [k.upper() + b"." for k in raw_keys[:200]] + [b"192.0.2.9", b"shared.example.com"]
raw_nonkeys = raw_nonkeys + [b"www." + n for n in raw_nonkeys[:300]] + [b"SHARED.example.com.", b"printer.lan"]
order = np.random.Generator(np.random.PCG64(1)).permutation(len(raw_nonkeys))
raw_nonkeys = [raw_nonkeys[i] for i in order]
dataset = data.build_dataset("syn", lbf.KIND_HOST, set(raw_keys), set(raw_nonkeys), extras={"q": set(raw_nonkeys[:50])})
split = data.make_split(dataset, 101)
half = data.random_half(dataset.nonkeys, 5, "half", lbf.KIND_HOST)
new_idx, train_idx = data.split_keys_by_domain(dataset.key_group, 7, 200)

def h(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int64).tobytes()).hexdigest()

print(hash(b"probe"))          # differs between hash seeds; shows that the seed took effect
print(json.dumps({
    "digests": dataset.meta["digests"],
    "counts": dataset.meta["counts"],
    "groups": dataset.group_names.digest(),
    "key_group": h(dataset.key_group), "nonkey_group": h(dataset.nonkey_group),
    "train": h(split.train_idx), "val": h(split.val_idx), "test": h(split.test_idx), "perm": h(split.key_perm),
    "stats": split.stats,
    "half": half.meta["digests"], "half_groups": h(half.nonkey_group),
    "domain_split": [h(new_idx), h(train_idx)],
    "synthetic": hashlib.sha256(b"\n".join(raw_keys)).hexdigest(),
}, sort_keys=True))
"""


def test_output_is_identical_under_three_hash_seeds():
    outputs, probes = [], []
    for hash_seed in ("0", "1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed, OMP_NUM_THREADS="1")
        result = subprocess.run(
            [sys.executable, "-c", HASHSEED_PROGRAM], cwd=REPO, env=env, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        probe, _, rest = result.stdout.partition("\n")
        probes.append(probe)
        outputs.append(rest)
    assert len(set(probes)) == 3            # the three processes really hashed strings differently
    assert outputs[0] == outputs[1] == outputs[2]
    record = json.loads(outputs[0])
    assert record["stats"]["groups_disjoint"] is True
    assert record["counts"]["keys"]["duplicates_removed"] == 200
    assert record["counts"]["nonkeys"]["overlap_removed"] == 1


# ---------------------------------------------------------------------------
# Key split by domain (unseen-keys sensitivity run)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_split_keys_by_domain_keeps_every_group_on_one_side(seed):
    dataset = synthetic_dataset(seed=seed, n_keys=6000, n_nonkeys=300)
    groups = dataset.key_group
    new_idx, train_idx = data.split_keys_by_domain(groups, seed, 2000)
    assert new_idx.dtype == np.int64 and train_idx.dtype == np.int64
    assert np.array_equal(np.sort(np.concatenate([new_idx, train_idx])), np.arange(len(groups)))
    assert np.all(np.diff(new_idx) > 0) and np.all(np.diff(train_idx) > 0)
    assert not set(groups[new_idx].tolist()) & set(groups[train_idx].tolist())
    assert abs(len(new_idx) - 2000) <= 0.01 * 2000
    again = data.split_keys_by_domain(groups, seed, 2000)
    assert np.array_equal(again[0], new_idx)
    assert not np.array_equal(data.split_keys_by_domain(groups, seed + 10, 2000)[0], new_idx)


def test_split_keys_by_domain_skips_groups_that_overshoot_and_reports_failure():
    # one group of 150, then groups of 60: a target of 100 can only be met by skipping the large group
    groups = np.concatenate([np.zeros(150), np.repeat(np.arange(1, 6), 60)]).astype(np.int64)
    new_idx, train_idx = data.split_keys_by_domain(groups, 1, 100, tolerance=0.4)
    assert len(new_idx) == 120 and 0 not in set(groups[new_idx].tolist())
    with pytest.raises(lbf.DataAssertionError):
        data.split_keys_by_domain(groups, 1, 100, tolerance=0.01)
    with pytest.raises(lbf.DataAssertionError):
        data.split_keys_by_domain(groups, 1, 10_000)


# ---------------------------------------------------------------------------
# The builder scripts, on synthetic files
# ---------------------------------------------------------------------------


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"lbf_script_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def policy(monkeypatch):
    """Replace the path-policy function by a recorder, so that these tests
    check that the builders apply it without depending on its rules."""
    from lbf import run

    calls = []
    monkeypatch.setattr(run, "check_dirs", lambda dirs, code_dir=None: calls.append((dirs, code_dir)))
    return calls


def test_build_script_for_the_url_dataset(tmp_path, policy):
    script = load_script("build_d1")
    source = tmp_path / "input"
    source.mkdir()
    keys = ["http://www.k1.example.com/a/", "k1.example.com/a", "https://k2.example.org/login", "both.example.net/x"]
    nonkeys = ["http://n1.example.com/", "n2.example.com/page", "n2.example.com/page/", "BOTH.example.net/x/"]
    (source / script.KEYS_FILE).write_text(json.dumps(keys))
    (source / script.NONKEYS_FILE).write_text(json.dumps(nonkeys))
    out = tmp_path / "data"
    directory = script.build(source, out)
    assert directory == out / "d1"
    assert len(policy) == 1 and policy[0][0].data == out.resolve() and policy[0][0].out == out.resolve()
    dataset = data.load_dataset(directory)
    assert (dataset.name, dataset.kind) == ("d1", lbf.KIND_URL)
    assert dataset.keys.to_list() == [b"both.example.net/x", b"k1.example.com/a", b"k2.example.org/login"]
    assert dataset.nonkeys.to_list() == [b"n1.example.com", b"n2.example.com/page"]
    assert dataset.meta["counts"]["nonkeys"]["overlap_removed"] == 1
    assert [source_record["sha256"] for source_record in dataset.meta["sources"]] == [
        data.sha256_file(source / script.KEYS_FILE), data.sha256_file(source / script.NONKEYS_FILE),
    ]
    assert dataset.group_names is not None
    with pytest.raises(FileExistsError):
        script.build(source, out)
    with pytest.raises(FileNotFoundError):
        script.build(tmp_path / "nowhere", out, name="other")


def test_build_script_stops_when_the_policy_refuses(tmp_path, monkeypatch):
    from lbf import run

    def refuse(dirs, code_dir=None):
        raise lbf.PathPolicyError("refused")

    monkeypatch.setattr(run, "check_dirs", refuse)
    url_script, host_script = load_script("build_d1"), load_script("fetch_d3")
    with pytest.raises(lbf.PathPolicyError):
        url_script.build(tmp_path, tmp_path / "data")
    with pytest.raises(lbf.PathPolicyError):
        host_script.build(tmp_path / "data")
    with pytest.raises(lbf.PathPolicyError):
        host_script.fetch(tmp_path / "data")
    assert not (tmp_path / "data").exists()


@pytest.fixture
def host_sources(tmp_path, monkeypatch, policy):
    """Synthetic upstream files, served from ``file://`` URLs, in place of the
    pinned ones."""
    script = load_script("fetch_d3")
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    raw_keys, raw_nonkeys = data.make_synthetic_hosts(13, 400, 1200)
    shared = raw_nonkeys[:7]
    (upstream / "k1.txt").write_bytes(b"\n".join(raw_keys[:250] + [b"http://full.example.com/path?q"]) + b"\n")
    (upstream / "k2.txt").write_bytes(b"\n".join(raw_keys[250:] + shared + [raw_keys[0].upper() + b"."]) + b"\n\n")
    with gzip.open(upstream / "origins.csv.gz", "wt") as handle:
        handle.write("origin,rank\n")
        for position, host in enumerate(raw_nonkeys):
            handle.write(f"https://{'www.' if position % 3 == 0 else ''}{host.decode()},{1000 * (1 + position % 4)}\n")
        handle.write(f"http://{raw_nonkeys[1].decode()}:8080,1\n")        # a second origin of one host
    with zipfile.ZipFile(upstream / "top.csv.zip", "w") as archive:
        archive.writestr("top.csv", "".join(f"{i + 1},{host.decode()}\n" for i, host in enumerate(raw_nonkeys[1000:] + raw_keys[:5])))
    files = {"keys1": "k1.txt", "keys2": "k2.txt", "origins": "origins.csv.gz", "top1m": "top.csv.zip"}
    pinned = tuple(
        script.PinnedFile(
            name=item.name,
            url=(upstream / files[item.name]).as_uri(),
            sha256=data.sha256_file(upstream / files[item.name]),
            dest=item.dest,
            licence="synthetic",
        )
        for item in script.PINNED
    )
    monkeypatch.setattr(script, "PINNED", pinned)
    return script, tmp_path / "data", raw_keys, raw_nonkeys, shared


def test_pinned_files_are_well_formed():
    script = load_script("fetch_d3")
    names = [item.name for item in script.PINNED]
    assert len(set(names)) == len(names) and len({item.dest for item in script.PINNED}) == len(names)
    for item in script.PINNED:
        assert item.url.startswith("https://")
        assert len(item.sha256) == 64 and set(item.sha256) <= set("0123456789abcdef")
        assert not Path(item.dest).is_absolute() and ".." not in Path(item.dest).parts
        assert item.licence
    assert set(script._NEEDS) == set(script.DATASETS) | set(script.TABLES)
    assert all(set(needs) <= set(names) for needs in script._NEEDS.values())


def test_fetch_verifies_checksums(host_sources, monkeypatch):
    script, out, *_ = host_sources
    with pytest.raises(FileNotFoundError):
        script.verify(out)
    with pytest.raises(FileNotFoundError):
        script.build(out)
    paths = script.fetch(out)
    assert [p.relative_to(out).as_posix() for p in paths] == [item.dest for item in script.PINNED]
    script.verify(out)
    stamps = [p.stat().st_mtime_ns for p in paths]
    script.fetch(out)                                           # present with the right checksum: kept
    assert [p.stat().st_mtime_ns for p in paths] == stamps
    paths[0].write_bytes(b"tampered\n")
    with pytest.raises(RuntimeError):
        script.verify(out)
    with pytest.raises(RuntimeError):
        script.build(out, only=["d3a"])
    script.fetch(out, only=["keys1"])                           # a wrong file is replaced
    script.verify(out)
    # an upstream file that no longer matches its pin is not kept
    wrong = tuple(
        script.PinnedFile(item.name, item.url, "0" * 64, item.dest, item.licence) if item.name == "keys2" else item
        for item in script.PINNED
    )
    monkeypatch.setattr(script, "PINNED", wrong)
    paths[1].unlink()
    with pytest.raises(RuntimeError):
        script.fetch(out, only=["keys2"])
    assert not paths[1].exists() and not list(paths[1].parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        script.fetch(out, only=["no-such-file"])


def test_host_datasets_are_built_from_the_snapshots(host_sources):
    script, out, raw_keys, raw_nonkeys, shared = host_sources
    script.fetch(out)
    written = script.build(out)
    assert [p.relative_to(out).as_posix() for p in written] == list(script.DATASETS.values()) + list(script.TABLES.values())
    d3a = data.load_dataset(out / script.DATASETS["d3a"])
    d3b = data.load_dataset(out / script.DATASETS["d3b"])
    key_side = sorted(set(raw_keys) | set(shared) | {b"http://full.example.com/path?q"})
    origin_side = sorted(set(raw_nonkeys))
    assert (d3a.name, d3a.kind, d3b.name) == ("d3a", lbf.KIND_HOST, "d3b")
    # a host in both sources is a key in each dataset
    assert d3a.keys.to_list() == key_side
    assert d3a.nonkeys.to_list() == sorted(set(origin_side) - set(shared))
    assert d3b.keys.to_list() == origin_side
    assert d3b.nonkeys.to_list() == sorted(set(key_side) - set(shared))
    assert d3a.meta["counts"]["nonkeys"]["overlap_removed"] == len(shared)
    assert d3b.meta["counts"]["nonkeys"]["overlap_removed"] == len(shared)
    assert d3a.meta["counts"]["keys"]["outside_alphabet"] == 1          # the URL-shaped entry, kept verbatim
    assert d3a.meta["counts"]["keys"]["duplicates_removed"] == 1        # the upper-case spelling with a dot
    assert [s["sha256"] for s in d3a.meta["sources"]] == [item.sha256 for item in script.PINNED[:3]]
    assert [s["role"] for s in d3b.meta["sources"]] == ["nonkeys", "nonkeys", "keys"]
    data.check_cell(d3a, data.make_split(d3a, 101), len(d3a.keys))

    hosts = data.StrTable.load(out / script.TABLES["crux_hosts"])
    assert hosts.to_list() == origin_side
    ranks = np.load(out / (script.TABLES["crux_hosts"] + ".rank.npy"))
    by_host = dict(zip(hosts.to_list(), ranks.tolist()))
    assert by_host[raw_nonkeys[1]] == 1 and by_host[raw_nonkeys[0]] == 1000 and by_host[raw_nonkeys[3]] == 4000
    meta = json.loads((out / (script.TABLES["crux_hosts"] + ".meta.json")).read_text())
    assert meta["n"] == len(origin_side) and meta["read"] == len(raw_nonkeys) + 1 and meta["digest"] == hosts.digest()
    top = data.StrTable.load(out / script.TABLES["umbrella_hosts"])
    assert top.to_list() == sorted(raw_nonkeys[1000:] + raw_keys[:5])
    with pytest.raises(FileExistsError):
        script.build(out, only=["d3a"])
    with pytest.raises(FileExistsError):
        script.build(out, only=["crux_hosts"])
    with pytest.raises(ValueError):
        script.build(out, only=["d3c"])


def test_script_entry_points_need_the_data_directory(monkeypatch, capsys):
    monkeypatch.delenv("LBF_DATA", raising=False)
    assert load_script("build_d1").main([]) == 2
    assert load_script("fetch_d3").main(["verify"]) == 2
    assert "LBF_DATA" in capsys.readouterr().err
