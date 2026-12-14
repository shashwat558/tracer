# PROGRESS

## Decisions (2026-12-13)
| Question | Decision |
|---|---|
| License | MIT |
| LLM provider | **Google Gemini API free tier** via litellm (no budget for a paid key). `EXTRACT_MODEL`, `PLAN_MODEL` and `ANSWER_MODEL` are all `gemini/gemini-3.5-flash-lite`; env-switchable. Groq is the fallback for extraction if the free quota runs out. See CHALLENGES #5 |
| Cloud VM | Hetzner (≈4 vCPU / 8 GB) |
| Live news | Google News RSS per watchlist entity (no key) |
| Public domain | `<vm-ip>.sslip.io` with Caddy HTTPS until a real domain is chosen |
| Object store | RustFS (S3-compatible), since MinIO's image is no longer on Docker Hub; see CHALLENGES #1 |
| SelfGraph version | git `ab2c77bb` (main), since PyPI 0.3.0 lacks snapshot export/import; see CHALLENGES #2 |

## Phase 0: setup ✅ (approved 2026-12-13)
- [x] Repo skeleton per spec §3, `uv` project, Makefiles (top-level + `benchmark/` stubs), `.gitignore`, `.env.example`, MIT LICENSE
- [x] HydraDB 0.5.0 + RustFS in Docker Compose (`make db-up`), loopback-only ports, token via init container, telemetry off
- [x] `vendor/hydradb`, `vendor/selfgraph` cloned (gitignored); `NOTES_APIS.md` written
- [x] Round trip (`make roundtrip`): SelfGraph `insert.text` with facts → read back over Bolt, the HTTP API, and `algo.MSpaths`; supersede + `as_of` checked
- [x] Data persists across a container recreate (graph lives in the S3 bucket: 135 objects after the smoke test)

## Measurements
| What | Value | When |
|---|---|---|
| Round trip (3 entities, 2 sources, supersede) | passes; ~2 s end to end | 2026-12-13 |
| Host | 4 cores, 19 GB RAM, Docker 29.8 (dev laptop); HydraDB from the published image, no Rust build needed | 2026-12-13 |
| Gemini free-tier probe: `gemini-3.5-flash-lite` | OK, 0.6 s for a 1-word reply, no thinking tokens; JSON mode via litellm 0.98 s | 2026-12-13 |
| Gemini free-tier probe: `gemini-3.8-flash` (and the `3.7-flash` / `flash-latest` aliases, which resolve to 3.8) | OK but slow, 7–49 s for a 1-word reply (~80 thinking tokens) | 2026-12-13 |
| MultiHop-RAG data (`make data`, pinned upstream `3dd4d4e`) | 609 articles (2023-09-26 → 2023-12-25 UTC); 2,556 queries: inference 816, comparison 856, temporal 583, null 301 | 2026-12-13, `07f6934` |
| Splits (seed 20231226) | dev100: inference 32, comparison 33, temporal 23, null 12; holdout 2,456: 784 / 823 / 560 / 289 | 2026-12-13, `2e0debf` |
| Chunker (max 300 est. tokens, min 50) | 16,045 chunks (26.3/article); est. tokens mean 97.8, median 86, max 300; cl100k mean 86.8, max 374 (5 chunks > 300) | 2026-12-13, `39d04e9` |
| Gemini free-tier probe: others | `3.1-flash-lite` OK 1.8 s; `3.5-flash` and `gemma-4-31b-it` returned 503 (high demand); `2.5-*` returned 404 (not offered to new users); `gemini-embedding-2` OK, 3072-dim | 2026-12-13 |

## Linear plan (created and approved 2026-12-13)
Project **Tracer** (team Tracenews, TRA): https://linear.app/tracenews/project/tracer-0dd28e9d9d1a
- M1: F1 TRA-2, F2 TRA-3, F3 TRA-4 (←F2), F4 TRA-5 (←F2)
- M2: E1 TRA-6 (←F1,F4), E2 TRA-9 (←E1), E3 TRA-10 (←E2), E4 TRA-7 (←F1,F4), E5 TRA-8 (←F1), E6 TRA-11 (←E2,E5), E7 TRA-12 (←E4,E6)
- M3: V1 TRA-13 (←F3), V2 TRA-14 (←V1,E7), V3 TRA-15 (←V2), V4 TRA-16 (←V3, human gate)
- M4: L1 TRA-17 (←E2), L2 TRA-19 (←L1), P1 TRA-18 (←E7), P2 TRA-20 (←P1), P3 TRA-22 (←E7,L2), D1 TRA-21 (←P1)
- M5: S1 TRA-23 (←V4,D1), S2 TRA-24 (←S1), S3 TRA-25 (←S1)

`.captain/config.md` and `AGENTS.md` (worker rules §6.4 + review checks §6.5) are written.

## M1 Foundation ✅ merged to main (`fdc222c`, 2026-12-13)
- [x] F1 TRA-2 `tracer/llm.py`: disk cache, JSONL cost/latency log, pricing (unpriced = error), spend cap, 429/503 backoff, `LLM_MAX_RPM`, JSON-mode pydantic helper, SelfGraph adapter (`a00d1d1`, PR #2)
- [x] F2 TRA-3 `make data` + loaders: article id `a_`+sha256(url)[:16], query id `q{index:04d}-{sha256(query)[:8]}`, evidence linked by url (`07f6934`, PR #1)
- [x] F3 TRA-4 dev100/holdout splits, byte-identical on regeneration (`2e0debf`, PR #3)
- [x] F4 TRA-5 paragraph chunker, `body[start:end] == text` verified on all 609 articles (`39d04e9`, PR #4)

## M2 Engine ✅ on `staging/m2-engine` (awaiting human merge into main)
- [x] E5 TRA-8 question planner (`8ba40e1`, PR #6)
- [x] E1 TRA-6 SelfGraph extraction into HydraDB: per-article cache, ledger, `QuotaExhausted` (`927af6a`, PR #7)
- [x] E4 TRA-7 vector baseline: BM25 + bge-small (fastembed, CPU) + RRF k=60, same chunks (`9f1be25`, PR #9)
- [x] E2 TRA-9 entity resolution: normaliser, alias/abbreviation rules, cached LLM pair judge, plan stamps (`cb59c5a`, PR #8)
- [x] E3 TRA-10 `make graph` from cache, `reports/graph_stats`, snapshot/restore (`8bf6550`, PR #11)
- [x] E6 TRA-11 seeding + 1-hop/multi-hop traversal with superseded marking (`18bfe13`, PR #10)
- [x] E7 TRA-12 shared answer module + `tracer.pipeline.ask` (3 modes) + BM25 fallback logging (`27e29e9`, PR #12)

| What (M2, 20-article dev graph unless noted) | Value | When |
|---|---|---|
| Gemini free tier (AI Studio) | flash-lite: 15 RPM / 250K TPM / 500 RPD; Gemma 4 31B: 30 RPM / 16K TPM / 14.4K RPD (44 s per short JSON answer, frequent 503s) | 2026-12-13/15 |
| Extraction, 20 articles | 189 calls, 182K in / 101K out tokens, 10.5 min, $0; projection for 609: ~6,800 calls, ~6.3 h of calls, ~14 days at 500 RPD | 2026-12-13 |
| Entity resolution | 1,023 → 935 entities; 84 EntityMerge; judge 62 pairs (27 same), 6 calls total | 2026-12-14 |
| Graph (from cache, 0 LLM calls, ~2 min) | 20 articles, 963 entity nodes, 1,088 current + 10 retired relations, 416 MENTIONS, avg degree 2.26; snapshot 3,706 nodes / 1,210 edges round-trips | 2026-12-14 |
| Vector index | 16,045 chunks × 384 (bge-small ONNX), ~52 min one-off CPU build, cached; +150 MB venv | 2026-12-13 |
| Graph retrieval latency (warm) | multi p50 65–118 ms; hops=1 p50 106–243 ms | 2026-12-15 |
| `ask` live examples (flash-lite) | 3–16 s end to end; ~3.1K tokens in per graph answer, ~2K per vector answer | 2026-12-15 |

## Next
1. Human gate: merge the M2 staging PR into main.
2. Human decision: answer/extraction model for the full build and evaluation (free tier is 500 requests/day; Gemma 4 31B too slow; options: Groq free tier, or Gemini billing after a cost estimate).
3. `/captain M3` (Evaluation).
