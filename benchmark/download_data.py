"""Download MultiHop-RAG from the official repo, pinned to a commit, and verify sha256 hashes.

Run with `make data`. Files land in data/multihop_rag/ (gitignored). The download goes into a fresh
temporary directory first; files are only parsed as JSON, never executed, and only moved into place
after every hash and count check passes.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import httpx

from benchmark.harness.corpus import load_corpus
from benchmark.harness.paths import CORPUS_FILE, DATA_DIR, QUERIES_FILE
from benchmark.harness.queries import load_queries, type_counts

HASHES_FILE = Path(__file__).resolve().parent / "data_hashes.json"


class HashMismatch(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path: Path = HASHES_FILE) -> dict[str, dict[str, str]]:
    files: dict[str, dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))["files"]
    return files


def verify(directory: Path, manifest: dict[str, dict[str, str]]) -> None:
    """Raise HashMismatch if any file is missing or its sha256 differs from the manifest."""
    for name, spec in manifest.items():
        path = directory / name
        if not path.is_file():
            raise HashMismatch(f"{name}: missing in {directory}")
        actual = sha256_file(path)
        if actual != spec["sha256"]:
            raise HashMismatch(f"{name}: sha256 {actual} != expected {spec['sha256']}")


def validate(directory: Path) -> str:
    """Parse the files with the typed loaders (asserts counts). Returns a short summary."""
    articles = load_corpus(directory / CORPUS_FILE)
    queries = load_queries(directory / QUERIES_FILE)
    dates = sorted(a.published_at for a in articles)
    return (
        f"{len(articles)} articles ({dates[0].isoformat()} .. {dates[-1].isoformat()}), "
        f"{len(queries)} queries {type_counts(queries)}"
    )


def download(manifest: dict[str, dict[str, str]], target: Path, client: httpx.Client) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".multihop_rag-", dir=target.parent) as tmp:
        staging = Path(tmp) / "files"
        staging.mkdir()
        for name, spec in manifest.items():
            print(f"downloading {name}", file=sys.stderr)
            with client.stream("GET", spec["url"]) as resp:
                resp.raise_for_status()
                with (staging / name).open("wb") as fh:
                    for chunk in resp.iter_bytes():
                        fh.write(chunk)
        verify(staging, manifest)
        validate(staging)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)


def main() -> int:
    manifest = load_manifest()
    try:
        verify(DATA_DIR, manifest)
        print("data/multihop_rag already present, hashes ok", file=sys.stderr)
    except HashMismatch as exc:
        print(f"(re)downloading: {exc}", file=sys.stderr)
        try:
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                download(manifest, DATA_DIR, client)
            verify(DATA_DIR, manifest)
        except (HashMismatch, ValueError, httpx.HTTPError) as err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1
    print(validate(DATA_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main())
