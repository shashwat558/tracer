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

## M1 Foundation ✅ on `staging/m1-foundation` (awaiting human merge into main)
- [x] F1 TRA-2 `tracer/llm.py`: disk cache, JSONL cost/latency log, pricing (unpriced = error), spend cap, 429/503 backoff, `LLM_MAX_RPM`, JSON-mode pydantic helper, SelfGraph adapter (`a00d1d1`, PR #2)
- [x] F2 TRA-3 `make data` + loaders: article id `a_`+sha256(url)[:16], query id `q{index:04d}-{sha256(query)[:8]}`, evidence linked by url (`07f6934`, PR #1)
- [x] F3 TRA-4 dev100/holdout splits, byte-identical on regeneration (`2e0debf`, PR #3)
- [x] F4 TRA-5 paragraph chunker, `body[start:end] == text` verified on all 609 articles (`39d04e9`, PR #4)

## Next
1. Human gate: merge the M1 staging PR into main.
2. `/captain M2` (Engine). E1 includes the `QuotaExhausted` fix from the TRA-2 review.
3. Read your free-tier limits at https://aistudio.google.com/rate-limit (they are not in Google's public docs) so F1's throttle and the extraction-time estimate use real numbers.
