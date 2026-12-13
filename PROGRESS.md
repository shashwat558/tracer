# PROGRESS

## Decisions (2026-12-13)
| Question | Decision |
|---|---|
| License | MIT |
| LLM provider | OpenRouter via litellm. Defaults: `EXTRACT_MODEL`, `PLAN_MODEL` and `ANSWER_MODEL` are all `openrouter/anthropic/claude-haiku-5.5` ($0.10 / $0.50 per 1M tokens); env-switchable |
| Cloud VM | Hetzner (≈4 vCPU / 8 GB) |
| Live news | Google News RSS per watchlist entity (no key) |
| Public domain | `<vm-ip>.sslip.io` with Caddy HTTPS until a real domain is chosen |
| Object store | RustFS (S3-compatible), since MinIO's image is no longer on Docker Hub; see CHALLENGES #1 |
| SelfGraph version | git `ab2c77bb` (main), since PyPI 0.3.0 lacks snapshot export/import; see CHALLENGES #2 |

## Phase 0: setup ✅ (awaiting approval)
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

## Next
1. Human gate: approve Phase 0.
2. Create the Linear project "Tracer" (M1–M5 tickets with blocked-by), show it.
3. Write `.captain/config.md`, then `/captain M1`.
4. Needs from you: `OPENROUTER_API_KEY` in `.env` before any LLM ticket (F1 can be built and tested with mocks before that).
