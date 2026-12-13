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
| Gemini free-tier probe: others | `3.1-flash-lite` OK 1.8 s; `3.5-flash` and `gemma-4-31b-it` returned 503 (high demand); `2.5-*` returned 404 (not offered to new users); `gemini-embedding-2` OK, 3072-dim | 2026-12-13 |

## Linear plan (created 2026-12-13, awaiting approval)
Project **Tracer** (team Tracenews, TRA): https://linear.app/tracenews/project/tracer-0dd28e9d9d1a
- M1: F1 TRA-2, F2 TRA-3, F3 TRA-4 (←F2), F4 TRA-5 (←F2)
- M2: E1 TRA-6 (←F1,F4), E2 TRA-9 (←E1), E3 TRA-10 (←E2), E4 TRA-7 (←F1,F4), E5 TRA-8 (←F1), E6 TRA-11 (←E2,E5), E7 TRA-12 (←E4,E6)
- M3: V1 TRA-13 (←F3), V2 TRA-14 (←V1,E7), V3 TRA-15 (←V2), V4 TRA-16 (←V3, human gate)
- M4: L1 TRA-17 (←E2), L2 TRA-19 (←L1), P1 TRA-18 (←E7), P2 TRA-20 (←P1), P3 TRA-22 (←E7,L2), D1 TRA-21 (←P1)
- M5: S1 TRA-23 (←V4,D1), S2 TRA-24 (←S1), S3 TRA-25 (←S1)

`.captain/config.md` and `AGENTS.md` (worker rules §6.4 + review checks §6.5) are written.

## Next
1. Human gate: approve the Linear plan.
2. Private GitHub repo + push (captain needs a remote for PRs), then `/captain M1`.
3. Read your free-tier limits at https://aistudio.google.com/rate-limit (they are not in Google's public docs) so F1's throttle and the extraction-time estimate use real numbers.
