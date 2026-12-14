# CHALLENGES

Real problems we hit, what we tried, and how we fixed them. Written for the technical walkthrough.

---

### 1. MinIO's Docker image is gone (2026-12-13, Phase 0)
**Problem.** HydraDB keeps the whole graph in S3-compatible object storage, so for local work we planned to run MinIO next to it. `docker pull minio/minio` failed with "repository does not exist", and the `quay.io/minio/minio` mirror refused unauthenticated pulls. MinIO stopped publishing its free community images.
**What we tried.** Both registries, then checked what HydraDB itself tests with.
**Fix.** HydraDB's Helm chart guide says its dev setup uses **RustFS**, an S3-compatible server written in Rust. We run `rustfs/rustfs` with a one-shot `amazon/aws-cli` container that creates the bucket. HydraDB connects with `CLOUD_PROVIDER=aws`, `AWS_ENDPOINT=http://objectstore:9000` and `AWS_ALLOW_HTTP=true`. We proved durability by deleting the HydraDB container and recreating it: the data was still there, read back from the bucket.
**Commit:** `ec3e57a`.

### 2. The SelfGraph release on PyPI is behind its docs (2026-12-13, Phase 0)
**Problem.** We read SelfGraph's docs from the GitHub `main` branch. `pip install selfgraph` gave 0.3.0, which has no `export_snapshot` / `import_snapshot`. We need those to ship the built graph to the server without paying for LLM extraction again.
**Fix (`ec3e57a`).** We pinned the dependency to the exact git commit whose docs we read (`ab2c77bb`), so the code and `NOTES_APIS.md` describe the same version. The commit pin also keeps the install reproducible.

### 3. HydraDB token file vs. container user (2026-12-13, Phase 0)
**Problem.** HydraDB reads its auth token only from a file (`GRAPH_AUTH_TOKEN_FILE`; there is no env-var option). It runs as uid 10001 and wants the file readable only by itself. On Linux, a bind-mounted file is owned by your own user, so the node exits with "Permission denied" unless you `sudo chown` it.
**Fix (`ec3e57a`).** A tiny `busybox` init container writes the token from `.env` into a named Docker volume, `chown`s it to 10001 and sets `chmod 600`. HydraDB mounts that volume read-only. No sudo, and the token stays out of the repo.

### 4. Path procedures see history, not just the present (2026-12-13, Phase 0)
**Problem.** SelfGraph keeps every version of a fact as its own edge: when Jane is replaced as CEO by John, the old edge stays, marked retired. HydraDB's fast native path search (`algo.MSpaths`) walks raw edges, so it still found a path through the retired "Jane is CEO" edge, and returned the same path twice, once per edge version. SelfGraph's own `find_path` correctly refused that path, because it walks only current facts.
**Fix (design).** We still use `algo.MSpaths` for speed, but every path it returns is checked hop by hop against `is_current` / `invalidated_at` (or validity at an `as_of` date), and duplicates are removed. Retired hops are not silently dropped: they become the "superseded" flags in the answer.

### 5. No budget for a paid LLM: running on the Gemini free tier (2026-12-13, Phase 0)
**Problem.** We had no money for an LLM API key, but the project needs thousands of calls: about 5,000 to extract the graph once, about 600 per dev100 eval, and about 13,000 for the full benchmark.
**What we tried.** We compared free options: Gemini API free tier, Groq, GitHub Models, OpenRouter `:free` models (only a small daily allowance without credits), and local Ollama (far too slow on an old laptop). We probed each Gemini model with a one-word request. `gemini-3.5-flash-lite` answered in 0.6 s, `gemini-3.8-flash` "thinks" first and took 7–49 s, the 2.5 models are no longer offered to new users, and two others returned 503 (overloaded).
**Fix.** All three roles use `gemini/gemini-3.5-flash-lite`. Two consequences shaped the design:
- **Rate limits, not price, are the constraint.** Google does not publish free-tier limits for these models (they are per project, visible only in AI Studio). So `tracer/llm.py` backs off on 429s using the server's retry delay instead of a hardcoded rate. Every response is cached on disk, so a run that hits the daily cap resumes for free the next day.
- **No `temperature` on Gemini.** litellm rejects `temperature` for these models, so answers are not fully deterministic. `make eval` is reproducible because it replays the response cache, keyed by (model, prompt, params). A cache-less rerun may differ slightly, and we report that as run-to-run variance.
We still log token counts for every call, so cost per question can be shown at both the free price ($0) and the paid list price.

### 6. The benchmark dataset vanished from its official repo (2026-12-13, M1/F2)
**Problem.** `make data` is meant to download MultiHop-RAG from its official GitHub repo. The repo's latest commit no longer has the `dataset/` folder; it was removed upstream in `33d3ad09`. Older commits do have it, but stored with Git LFS, so a normal "raw" download returns a 132-byte pointer file instead of the data.
**Fix (`07f6934`, PR #1).** We pin the download to `3dd4d4e`, the last commit that still contains the dataset, and fetch the real files from GitHub's LFS media host. Each file is checked against the SHA-256 recorded in its LFS pointer, and validated (609 articles, 2,556 queries, four question types) in a temporary folder before it replaces anything. So anyone who clones the repo gets byte-for-byte the same data we benchmarked on, even if upstream changes again.

### 7. The free tier is far smaller than the plan (2026-12-13, M2/E1)
**Problem.** Extracting 20 articles took 189 LLM calls. All 609 would take about 6,800, and the Gemini free tier allows 500 requests a day for our model, so the full build would take about two weeks. Gemma 4 31B has a bigger daily quota but took 44 seconds per answer.
**Status.** The build stops cleanly when the quota runs out and resumes from its cache, and we throttle below 15 requests a minute. Choosing a faster or paid route is an open human decision (see PROGRESS "Next").

### 8. Resuming a build could leave a broken graph (2026-12-13/14, M2/E1–E2, `927af6a`, `cb59c5a`)
**Problem.** HydraDB writes are auto-commit, so a crash halfway through an article leaves part of it behind. Reviewers found four ways a resumed build could quietly differ from a clean build: an article whose insert failed was skipped forever; stale "done" markers survived a dropped namespace; and entity merges were planned from only part of the data when the quota ran out during extraction or during the merge judge.
**Fix.** A "done" ledger written only after an insert finishes, pruned against what is really in the graph. Every namespace is stamped with the exact merge plan it was built with. A build writes nothing unless its plan is complete, and refuses to touch a namespace built under a different plan. Each case was reproduced on real HydraDB and then shown to match a one-pass build exactly.

### 9. SelfGraph's built-in entity resolution made wrong merges (2026-12-14, M2/E2, `cb59c5a`)
**Problem.** Noisy aliases from the extractor ("league", "Baltimore", "World Series") made it fold MLB into the NFL and the Orioles into the city. Chained merges through a bare surname joined two different people.
**Fix.** Our own resolver: generic name normalisation, aliases dropped when two unrelated names claim them, a guard against chaining different people, and a cheap cached LLM judge for close pairs. Every merge is a reversible `EntityMerge` record, and 50 samples are in `reports/entity_audit.md` for spot checks.

### 10. HydraDB query quirks on the read side (2026-12-14/15, M2/E3–E6, `8bf6550`, `18bfe13`)
**Problem.** HydraDB 0.5.0 rejects `count(...)`, list lookups (`UNWIND` before `MATCH`, `IN $list`), and is slow when a query is anchored only on the namespace. `algo.MSpaths` and `algo.degree` also return rows from other namespaces and older versions. A "retired" relation is often a restatement of the same fact, not a superseded one.
**Fix.** Count on the client, use `UNION ALL` lookups anchored on ids, filter every path hop by namespace and version, and mark a hop superseded only when its relation was really invalidated.

### 11. A cache keyed by Python's `id()` returned the wrong graph (2026-12-15, M2/E6, `18bfe13`)
**Problem.** The graph index cache used `id(graph)`. Python reuses ids after objects are freed, so tests failed at random (2 runs in 10), and a long-running server could have served one graph's index for another.
**Fix.** A weak-reference cache keyed on the graph object itself, with a 5-minute expiry and an explicit invalidation hook for the live loop.
