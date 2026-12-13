"""Where the MultiHop-RAG files live after `make data`."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "multihop_rag"
CORPUS_FILE = "corpus.json"
QUERIES_FILE = "MultiHopRAG.json"
