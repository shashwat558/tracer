import json
import re
from pathlib import Path

import pytest

from benchmark.harness.paths import DATA_DIR, QUERIES_FILE
from benchmark.harness.queries import EXPECTED_QUERIES, EXPECTED_TYPE_COUNTS
from benchmark.make_splits import (
    DEV_FILE,
    DEV_SIZE,
    HOLDOUT_FILE,
    SEED,
    SPLITS_DIR,
    allocate,
    split_ids,
    write_splits,
)

ID_RE = re.compile(r"^q\d{4}-[0-9a-f]{8}$")


def _committed(name: str) -> dict:  # type: ignore[type-arg]
    doc: dict = json.loads((SPLITS_DIR / name).read_text(encoding="utf-8"))  # type: ignore[type-arg]
    return doc


def _synthetic() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for qtype, count in EXPECTED_TYPE_COUNTS.items():
        items += [(f"{qtype}-{i:04d}", qtype) for i in range(count)]
    return items


def test_committed_splits_are_well_formed() -> None:
    dev, holdout = _committed(DEV_FILE), _committed(HOLDOUT_FILE)
    dev_ids, holdout_ids = set(dev["ids"]), set(holdout["ids"])
    assert (len(dev["ids"]), len(holdout["ids"])) == (DEV_SIZE, EXPECTED_QUERIES - DEV_SIZE)
    assert (len(dev_ids), len(holdout_ids)) == (DEV_SIZE, EXPECTED_QUERIES - DEV_SIZE)
    assert dev_ids.isdisjoint(holdout_ids)
    assert dev["seed"] == holdout["seed"] == SEED
    assert dev["source"] == holdout["source"] and len(dev["source"]["sha256"]) == 64
    assert all(ID_RE.match(qid) for qid in dev_ids | holdout_ids)
    assert dev["ids"] == sorted(dev["ids"]) and holdout["ids"] == sorted(holdout["ids"])
    for qtype, total in EXPECTED_TYPE_COUNTS.items():
        assert dev["type_counts"][qtype] + holdout["type_counts"][qtype] == total
        assert abs(dev["type_counts"][qtype] - total * DEV_SIZE / EXPECTED_QUERIES) <= 1
    assert sum(dev["type_counts"].values()) == dev["size"] == DEV_SIZE
    # only ids: no query text or answers
    assert set(dev) == set(holdout) == {"name", "seed", "source", "size", "type_counts", "ids"}


def test_allocate_largest_remainder() -> None:
    quotas = allocate(EXPECTED_TYPE_COUNTS, DEV_SIZE)
    assert quotas == {"comparison": 33, "inference": 32, "null": 12, "temporal": 23}
    assert allocate({"a": 1, "b": 1, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}
    assert sum(allocate({"a": 7, "b": 5, "c": 3}, 10).values()) == 10


def test_allocate_too_many_fails() -> None:
    with pytest.raises(ValueError, match="cannot allocate"):
        allocate({"a": 2, "b": 1}, 4)


def test_split_ids_duplicate_fails() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        split_ids([("x", "a"), ("x", "b"), ("y", "a")], n=1)


def test_split_ids_deterministic_and_order_independent() -> None:
    items = _synthetic()
    dev, holdout = split_ids(items)
    assert split_ids(list(reversed(items))) == (dev, holdout)
    assert split_ids(items, seed=SEED + 1)[0] != dev
    dev_ids = {q for ids in dev.values() for q in ids}
    holdout_ids = {q for ids in holdout.values() for q in ids}
    assert len(dev_ids) == DEV_SIZE and dev_ids.isdisjoint(holdout_ids)
    assert dev_ids | holdout_ids == {qid for qid, _ in items}


@pytest.mark.skipif(not (DATA_DIR / QUERIES_FILE).exists(), reason="dataset absent; run `make data`")
def test_regenerated_splits_match_committed(tmp_path: Path) -> None:
    from benchmark.harness.queries import load_queries

    dev_path, holdout_path = write_splits(out_dir=tmp_path)
    assert dev_path.read_bytes() == (SPLITS_DIR / DEV_FILE).read_bytes()
    assert holdout_path.read_bytes() == (SPLITS_DIR / HOLDOUT_FILE).read_bytes()
    all_ids = {q.id for q in load_queries()}
    dev_ids, holdout_ids = set(_committed(DEV_FILE)["ids"]), set(_committed(HOLDOUT_FILE)["ids"])
    assert dev_ids | holdout_ids == all_ids
