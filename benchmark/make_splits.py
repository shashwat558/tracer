"""Seeded, stratified dev100 + holdout split of the MultiHop-RAG queries.

Run with `make splits`. Writes benchmark/splits/dev100.json (100 ids) and benchmark/splits/holdout.json
(the other 2,456). Only query ids are written, never query text or answers. Per-type dev counts use
largest-remainder allocation, so they are proportional to the full set and sum to exactly 100. Ids are
sorted before sampling with a local ``random.Random(SEED)``, so the output does not depend on file
order or the global RNG. Running it again gives byte-identical files.

The committed split files are the source of truth; tests check that they match a fresh run.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path

from benchmark.download_data import sha256_file
from benchmark.harness.paths import DATA_DIR, QUERIES_FILE
from benchmark.harness.queries import load_queries

SEED = 20231226
DEV_SIZE = 100
SPLITS_DIR = Path(__file__).resolve().parent / "splits"
DEV_FILE = "dev100.json"
HOLDOUT_FILE = "holdout.json"


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder allocation of n across types, proportional to counts.

    Ties on the remainder go to the larger type, then to the type name, so the result is deterministic.
    """
    total = sum(counts.values())
    if n < 0 or n > total:
        raise ValueError(f"cannot allocate {n} from {total} items")
    if total == 0:
        return {}
    floors = {t: c * n // total for t, c in counts.items()}
    remainders = {t: c * n % total for t, c in counts.items()}
    left = n - sum(floors.values())
    for t in sorted(counts, key=lambda t: (-remainders[t], -counts[t], t))[:left]:
        floors[t] += 1
    return dict(sorted(floors.items()))


def split_ids(
    items: Iterable[tuple[str, str]], n: int = DEV_SIZE, seed: int = SEED
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split (id, question_type) pairs into (dev, holdout), each as sorted ids per type."""
    by_type: dict[str, list[str]] = {}
    for qid, qtype in items:
        by_type.setdefault(qtype, []).append(qid)
    all_ids = [qid for ids in by_type.values() for qid in ids]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("duplicate query ids")
    quotas = allocate({t: len(ids) for t, ids in by_type.items()}, n)
    rng = random.Random(seed)
    dev: dict[str, list[str]] = {}
    holdout: dict[str, list[str]] = {}
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        picked = set(rng.sample(ids, quotas[qtype]))
        dev[qtype] = sorted(picked)
        holdout[qtype] = [qid for qid in ids if qid not in picked]
    return dev, holdout


def split_document(name: str, by_type: dict[str, list[str]], seed: int, source_sha256: str) -> str:
    ids = sorted(qid for ids in by_type.values() for qid in ids)
    doc = {
        "name": name,
        "seed": seed,
        "source": {"file": QUERIES_FILE, "sha256": source_sha256},
        "size": len(ids),
        "type_counts": {t: len(by_type[t]) for t in sorted(by_type)},
        "ids": ids,
    }
    return json.dumps(doc, indent=2) + "\n"


def write_splits(
    queries_path: Path = DATA_DIR / QUERIES_FILE, out_dir: Path = SPLITS_DIR, seed: int = SEED
) -> tuple[Path, Path]:
    queries = load_queries(queries_path)
    source_sha256 = sha256_file(queries_path)
    dev, holdout = split_ids(((q.id, q.question_type) for q in queries), DEV_SIZE, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path, holdout_path = out_dir / DEV_FILE, out_dir / HOLDOUT_FILE
    dev_path.write_text(split_document("dev100", dev, seed, source_sha256), encoding="utf-8")
    holdout_path.write_text(split_document("holdout", holdout, seed, source_sha256), encoding="utf-8")
    return dev_path, holdout_path


def main() -> int:
    if not (DATA_DIR / QUERIES_FILE).exists():
        print(f"missing {DATA_DIR / QUERIES_FILE}; run `make data` first", file=sys.stderr)
        return 1
    for path in write_splits():
        doc = json.loads(path.read_text(encoding="utf-8"))
        print(f"{path.name}: {doc['size']} ids {doc['type_counts']} (seed {doc['seed']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
