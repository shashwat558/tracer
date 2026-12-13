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

## Next
1. Create the Linear project "Tracer" (M1–M5 tickets with blocked-by), show it (human gate).
2. Write `.captain/config.md`, then `/captain M1`.
3. Read your free-tier limits at https://aistudio.google.com/rate-limit (they are not in Google's public docs) so F1's throttle and the extraction-time estimate use real numbers.
