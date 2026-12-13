# AGENTS.md: rules for every agent working in this repo

Tracer is a news copilot on HydraDB + SelfGraph, benchmarked on MultiHop-RAG. Read `NOTES_APIS.md`
before touching graph code, and `PROGRESS.md` for status.

## Worker rules (captain pastes these into every worker prompt)

- **Shared log files.** Do not edit `PROGRESS.md`, `CHALLENGES.md` or `benchmark/tuning_log.md`
  directly; parallel edits would conflict. Put your entries in the PR body under the headings
  `## Progress`, `## Challenges` and `## Tuning log`. After merging each slice, captain appends them
  to those files on the staging branch with the merge commit hash.
- **Money and quota.** All LLM calls go through `tracer/llm.py` (so F1/TRA-2 must be merged before
  any LLM ticket runs). Work on dev100 only, with caches. Never run `make eval-full`. We run on the
  **Gemini API free tier**, so daily request caps are the real budget: keep LLM-heavy runs small
  (for example 20 articles), report projections, and resume from caches. If a step would cost more
  than ~$5, or would burn a large share of a day's free quota, reply
  `BLOCKED=needs spend approval: <estimate>`.
- **Anti-gaming (disqualification risk).** Never import gold answers or evidence outside
  `benchmark/harness/` scoring. Never add prompts, regexes or rules keyed to MultiHop-RAG question
  phrasings or templates. The benchmark imports the engine from `tracer/` and never copies it.
  `tracer/` never imports from `benchmark/`. The site and the benchmark call the same
  `tracer.pipeline.ask`.
- **APIs.** Use only HydraDB/SelfGraph features documented in `NOTES_APIS.md`. If you need something
  that is not listed there, read `vendor/` (clone with `git clone https://github.com/hydra-db/hydradb
  vendor/hydradb` and `.../selfgraph vendor/selfgraph` if it is missing in your worktree) and add it
  to `NOTES_APIS.md` in your PR with a file reference.
- **Ask-first list.** Deleting data, changing the benchmark protocol, and spending over ~$5 are
  `BLOCKED` replies, never silent actions.
- **Commits.** No AI co-author or attribution lines in commits or PR bodies.

## Extra checks for `/pr-review` (fail the PR if any is true)

- anything under `tracer/` reads gold answers/evidence or matches benchmark question templates
- a new LLM call bypasses `tracer/llm.py`
- the baseline and graph system stop sharing `ANSWER_MODEL`, chunks or the answer prompt skeleton
- `vendor/`, dataset files, caches, `.env` or HydraDB source code are committed
- a fix that took real debugging has no `## Challenges` entry in the PR body

## Commands

```
make dev            # uv sync
make db-up          # HydraDB 0.5.0 + RustFS on 127.0.0.1 (needs .env, see .env.example)
make roundtrip      # SelfGraph -> Cypher proof
make test           # unit tests (no Docker)
make test-integration
make lint typecheck
```
