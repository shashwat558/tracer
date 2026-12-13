# Captain config for Tracer

base_branch: main
install_cmd: uv sync
test_cmd: uv run pytest -q -m "not integration"
lint_cmd: uv run ruff check .
typecheck_cmd: uv run mypy tracer
deploy_staging_cmd: none
staging_url: none
max_parallel: 3
max_review_rounds: 3

## Notes
- Until D1 (TRA-21) exists there is no staging URL. `/proovit` instead runs `make test` and
  `make eval` (dev100, cached) on the staging branch and reports those results. D1 sets
  `deploy_staging_cmd` and `staging_url`.
- Integration tests (`-m integration`) need `make db-up` (HydraDB + RustFS in Docker). Workers
  that touch graph code run them locally; `test_cmd` excludes them so it works without Docker.
- Worker rules and extra review checks are in `AGENTS.md`. Paste them into every worker and
  reviewer prompt.
- Linear: team "Tracenews" (TRA), project "Tracer", milestones "M1 Foundation" … "M5 Submission".
