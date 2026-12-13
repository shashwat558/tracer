"""Env-driven settings. Every model name, key and endpoint comes from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None or value == "":
        raise RuntimeError(f"missing required setting {name} (see .env.example)")
    return value


@dataclass(frozen=True)
class Settings:
    extract_model: str
    plan_model: str
    answer_model: str
    run_spend_cap_usd: float
    daily_spend_cap_usd: float
    hydradb_bolt_uri: str
    hydradb_http_url: str
    hydradb_token: str
    hydradb_graph: str
    hydradb_cell: str
    namespace: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            extract_model=_env("EXTRACT_MODEL"),
            plan_model=_env("PLAN_MODEL"),
            answer_model=_env("ANSWER_MODEL"),
            run_spend_cap_usd=float(_env("RUN_SPEND_CAP_USD", "5")),
            daily_spend_cap_usd=float(_env("DAILY_SPEND_CAP_USD", "3")),
            hydradb_bolt_uri=_env("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687"),
            hydradb_http_url=_env("HYDRADB_HTTP_URL", "http://127.0.0.1:8443"),
            hydradb_token=_env("HYDRADB_TOKEN"),
            hydradb_graph=_env("HYDRADB_GRAPH", "default"),
            hydradb_cell=_env("HYDRADB_CELL", "cell-0"),
            namespace=_env("SELFGRAPH_NAMESPACE", "tracer"),
        )
