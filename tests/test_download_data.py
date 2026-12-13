import hashlib
import shutil
from pathlib import Path

import httpx
import pytest

from benchmark import download_data
from benchmark.download_data import HashMismatch, load_manifest, verify

FIXTURES = Path(__file__).parent / "fixtures" / "multihop_tiny"


def _manifest(sha_override: str | None = None) -> dict[str, dict[str, str]]:
    return {
        name: {
            "url": f"https://example.test/{name}",
            "sha256": sha_override or hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest(),
        }
        for name in ("corpus.json", "MultiHopRAG.json")
    }


def _client() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=(FIXTURES / request.url.path.lstrip("/")).read_bytes())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_manifest_is_pinned() -> None:
    manifest = load_manifest()
    assert set(manifest) == {"corpus.json", "MultiHopRAG.json"}
    for spec in manifest.values():
        assert "/3dd4d4e79fc9843008b8f832da99086a82f1a805/" in spec["url"]
        assert len(spec["sha256"]) == 64


def test_verify_ok(tmp_path: Path) -> None:
    for name in ("corpus.json", "MultiHopRAG.json"):
        shutil.copy(FIXTURES / name, tmp_path / name)
    verify(tmp_path, _manifest())


def test_verify_hash_mismatch_fails(tmp_path: Path) -> None:
    for name in ("corpus.json", "MultiHopRAG.json"):
        shutil.copy(FIXTURES / name, tmp_path / name)
    with pytest.raises(HashMismatch, match="sha256"):
        verify(tmp_path, _manifest("0" * 64))


def test_verify_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(HashMismatch, match="missing"):
        verify(tmp_path, _manifest())


def test_download_hash_mismatch_leaves_no_files(tmp_path: Path) -> None:
    target = tmp_path / "multihop_rag"
    with _client() as client, pytest.raises(HashMismatch):
        download_data.download(_manifest("0" * 64), target, client)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_download_count_mismatch_fails(tmp_path: Path) -> None:
    # tiny fixture has 2 articles, not 609: validation must refuse to install it
    target = tmp_path / "multihop_rag"
    with _client() as client, pytest.raises(ValueError, match="expected 609 articles"):
        download_data.download(_manifest(), target, client)
    assert not target.exists()
