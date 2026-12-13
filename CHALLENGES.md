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
