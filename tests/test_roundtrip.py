import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.integration
def test_selfgraph_hydradb_roundtrip() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "roundtrip.py")],
        capture_output=True, text=True, timeout=300, cwd=ROOT,
    )
    assert "ROUNDTRIP OK" in out.stdout, out.stdout + out.stderr
