# NOTES_APIS: what we use from HydraDB and SelfGraph

Verified against code and docs in `vendor/` and a running node (see `scripts/roundtrip.py`).
Versions: **HydraDB 0.5.0** (`ghcr.io/hydra-db/hydradb:0.5.0`, commit `58390740`) and
**SelfGraph `0.3.1.dev0` pinned to git `ab2c77bb`** (`main`, 2026-12-11). PyPI's 0.3.0
lacks `export_snapshot`/`import_snapshot`, which deploy needs, so we pin the commit whose docs we read.

Workers: if you need a feature that is not listed here, read `vendor/`, then add it here with a file reference in your PR.

---

## 1. HydraDB (graph database)

### Running it
| Fact | Ref |
|---|---|
| Published image; entrypoint `graph-node`; runs as uid 10001; use version 0.5.0 or later (0.4.x stack overflow) | `vendor/hydradb/README.md` "Run with Docker" |
| Ports: Bolt 7687, HTTP query 8443 (`/healthz` is here), admin 9090 (`/readyz`, `/metrics`) | `USING-HYDRADB.md` "Connecting" |
| Auth: bearer token **from a file only** (`GRAPH_AUTH_TOKEN_FILE`). Over Bolt: any user, token as password | `USING-HYDRADB.md`; grep `GRAPH_AUTH_TOKEN_FILE` in `src/` |
| TLS is on by default; `GRAPH_ALLOW_PLAINTEXT=true` turns it off (we do this only on the private network/loopback) | README "Run a local node" |
| S3 store: `CLOUD_PROVIDER=aws`, `AWS_BUCKET_NAME`, `AWS_ENDPOINT`, `AWS_ALLOW_HTTP`, `AWS_DEFAULT_REGION`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`. `CLOUD_PROVIDER=local` + `LOCAL_PATH` for a directory | `charts/hydradb/templates/configmap.yaml`; `src/engine.rs` `object_store_from_env` |
| `GRAPH_WAL_FLUSH_INTERVAL_MS=1` cuts write latency; `GRAPH_USAGE_REPORT_ENABLED=false` turns off the anonymous telemetry that is on by default | SelfGraph `docs/backends.md` "Store options"; node startup log |
| Auto-commit only: `BEGIN`/`COMMIT` are rejected | `USING-HYDRADB.md` "Transactions" |

Our setup is `deploy/docker-compose.yml`: RustFS (S3-compatible; MinIO's image is no longer on Docker Hub) + a bucket-init job + a token-init job + `graph-node`.

### Cypher subset we rely on (`cypher-compat.md`, `USING-HYDRADB.md` "The dialect")
- Every `MATCH` needs an anchor (label, id or property). Every relationship pattern is **directed and has exactly one type**.
- `RETURN` takes only `alias.prop`, aliases and aggregates (`count`, `sum`, `avg`, `collect`). No arithmetic, no `RETURN n`, no `RETURN *`, no `count(DISTINCT …)`.
- Supported: `WHERE` (comparisons, boolean logic), `ORDER BY` (several keys), `SKIP`/`LIMIT`, `DISTINCT` rows, `OPTIONAL MATCH`, `UNION [ALL]`, bounded variable-length paths `*1..3` (these revisit nodes), comma-joined patterns, grouped aggregation.
- `WITH` only passes bindings through. No reshaping.
- Writes: `MERGE` is idempotent. A plain single-statement `CREATE` **duplicates edges**. `UNWIND $rows … CREATE (a {id: row.src})-[:R]->(b {id: row.dst})` is an idempotent batch upsert. The node batch is `UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Label, n.p = row.p` (exactly one label). Batches are capped at **1024 items**.
- `id` is an integer upsert key. List **parameters are rejected** except as `UNWIND` input, so a list for a procedure must be an inlined, escaped literal.
- Typed cells come back as `{"type", "value"}`. A null has **no `value` key**; read with `.get("value")`.

### Path procedures (`USING-HYDRADB.md` "Path queries")
- `algo.SPpaths({sourceNode, targetNode, relTypes, relDirection, maxLen, pathCount})`: by numeric vertex id.
- `algo.SSpaths`: from one source.
- `algo.MSpaths({sourceLabel, sourceProperty, sourceValues:[…], targetValues:[…], relTypes, relDirection, maxLen, pathCount, pairwise, resultLimit})`: many sources and targets in one request. Values must be **string lists**. `relTypes` can hold several types (`MATCH` cannot).
- `algo.degree({label, relTypes, relDirection, minDegree, limit})`.
- **Verified on SelfGraph's layout:** `sourceLabel: 'Entity', sourceProperty: 'sid', relTypes: ['RELATES'], relDirection: 'both'` returns `jane-doe -> acme -> john-roe`.
- **Caveat (verified):** the procedures walk the raw topology, so they **include retired relation versions** and can return duplicate paths (one per edge version). Our traversal must re-check each hop's `is_current` / `invalidated_at` (or `as_of` validity), and dedupe paths, before using them.
- `maxLen` counts edges. A pair with no path is simply absent from the results. A value matching no node fails silently.
- `pathCount` is **per node pair**, `resultLimit` caps the whole response (`USING-HYDRADB.md` "Selector semantics"). Scalar `$params` work inside the argument map (`maxLen: $max_len`); only the value lists must be inlined.
- **`MSpaths` is not namespace-scoped (verified, E6).** `sourceProperty: 'sid'` matches the same id in every namespace built from the same articles (`tracer-dev-e1` and `tracer-dev-e2` both answer for `person:matt-huang`), and each returns its own paths. Since `pathCount` is per node pair, other namespaces never crowd a pair out, but they share `resultLimit`: over-ask and keep paths whose nodes all have our `ns` (`tracer/retrieve/graph_reader.py` `paths`).
- Over Bolt (`run_cypher`) a path cell is a dict `{"nodes": [...], "relationships": [...]}`; nodes carry plain properties (`sid`, `ns`, `name`, `type`, `doc`), and each relationship carries the relation's properties: `sid` (relation id, **shared by all versions**), `etype`, `fa` (from sid), `tb` (to sid), `is_current`, `revision`, `event_time`, `source_count`, `ns`, `doc`, plus `invalidated_at` when set (verified on HydraDB 0.5.0).

### Reading patterns verified for E6 (`tracer/retrieve/graph_reader.py`)
- **Namespace filter without the index walk:** `WHERE NOT x.ns <> $ns` is applied as a filter, while `x.ns = $ns` seeks the very broad `ns` index (SelfGraph's own store does this: `selfgraph/stores/hydradb.py` `_same`). Anchored on `{sid: $id}` or `{target_id: $id}`, a lookup takes ~5-10 ms; the same query anchored only by `ns = $ns` takes ~2 s on our database. Use `ns = $ns` only for deliberate whole-namespace scans.
- **No read-side `UNWIND`:** `UNWIND $rows AS x MATCH ...` fails with "row execution currently supports MATCH/WITH clauses followed by RETURN". Look up several ids with a `UNION ALL` of anchored matches, one scalar parameter each (`$i0`, `$i1`, ...), batched (40 per query, ~50 ms).
- **Relation versions:** a re-statement with a new valid time writes a new revision under the **same** relation `sid` and sets the old one `is_current = false` with `invalidated_at` null; a contradiction retires the relation (no current version left). E6 collapses versions by `sid`: a relation with any current, un-invalidated version is current; one without is superseded. `MATCH (a:Entity {sid: $src})-[r:RELATES {sid: $rid}]->(b:Entity)` reads every version of one relation.
- **Evidence:** `(e:Evidence)` has scalar `target_id` (relation or entity id; indexed lookups are fast), `source_id` (article id), `chunk_id`, `quote`, `start_offset`, `end_offset` (article offsets), `confidence`. **Chunks:** `(c:Chunk {sid: chunk_id})` has `text`, `start_offset`, `end_offset`, so `text[e.start_offset - c.start_offset:]` starts at the quote.
- **Entity merges delete the absorbed node** (`person:huang` is gone after merging into `person:matt-huang`), so traversal never meets absorbed entities. Entity aliases are only in the `n.doc` JSON (`aliases`); Article properties (`published_at`, `source`, ...) are in `n.doc` → `properties_json`.

---

## 2. SelfGraph (text to graph SDK)

### Store
```python
from selfgraph import HydraDBStore, SelfGraph
store = HydraDBStore("bolt://127.0.0.1:7687", auth=("neo4j", TOKEN))   # docs/backends.md
async with SelfGraph(store, namespace="tracer", schema=..., llm=..., contradiction=..., resolver=...) as g: ...
```
- One write at a time **per database**: a lease on a `_SgWriteLock` node, shared across namespaces (`docs/backends.md` "Concurrency"). Ingest must batch its writes, not fan them out.
- A failed batch can leave partial writes (auto-commit). Inserts are idempotent upserts, so re-run them.
- Each row in one Bolt message must be under 2 MiB.

### Physical layout on HydraDB (`docs/backends.md` "Raw Cypher", table)
| Thing | How to match it |
|---|---|
| Entity | `(n:Entity)`, with the type as a second label when it is a valid label; **SelfGraph id is `n.sid`** (`n.id` is an internal integer); also `n.ns`, `n.type`, `n.name`, full record JSON in `n.doc` |
| Relation | `[r:RELATES]`, type in `r.etype`, `r.ns`, `r.is_current`, `r.event_time`, `r.invalidated_at` (verified in the round trip) |
| Other node kinds | `Source`, `SourceVersion`, `Chunk`, `Evidence`, `EntityMerge`, `Tombstone`, `_SgEntityKey` (name/alias index) |
| Raw Cypher from SelfGraph | `await g.run_cypher(q, params)`: **not namespace-scoped** (filter `ns` yourself), 30 s / 10k-row cap |

### Writing (`docs/inserting.md`)
- `await g.insert.text(text, source_id=, event_time=, metadata=, facts=None, replace_source=False, chunking="tokens")`
  - With `source_id`, the text is stored as `Source` → `SourceVersion` → `Chunk`s, and each relation gets `Evidence` naming its `chunk_id`. **This is our Article node.** `source_id` = article id, `event_time` = `published_at` (the default valid time for its facts), `metadata` = title, publisher, url, category.
  - `facts=` passes facts we extracted ourselves, with the text (no SelfGraph extraction call). Evidence `{"quote": …}` cites the call's source.
  - Chunking: 512 tokens with 64 overlap by default. `chunk_text(text, max_tokens=, overlap_tokens=)` lives in `selfgraph.extraction`.
- `await g.insert.facts({"entities": [...], "relations": [...]}, placeholders=False)`.
  - Entity ids derive from `type` + `name` (`person:jane-doe`). Two names that normalise the same collapse into one id (e.g. "Acme Inc"/"Acme Corp" → `company:acme`).
  - Relation item: `from_entity`, `type`, `to_entity`, `properties`, `event_time`, `evidence`.
- **LLM client injection (key for cost logging):** `llm=` accepts any object with `async generate(*, system, user, output) -> output-model`. SelfGraph calls it once per pass (entities, relations, preferences, decisions) per chunk. **Plan:** pass a thin adapter over `tracer/llm.py`, so every extraction call is cached and logged. `prompts=` and `instructions=` override the per-pass prompts. Output models: `EntitiesOut`, `RelationsOut`, `PreferencesOut`, `DecisionsOut`, all importable from `selfgraph`.
- `insert.sync({source_id: text})` re-extracts only changed sources. Useful for live mode.

### Extraction we drive ourselves (E1, `tracer/graph/extract.py`)
- `LLMExtractor(llm, instructions=, llm_tasks=, source_id=)` and `.extract(ParsedDocument(text=, media_type="text/plain", metadata={}))` → `Extraction` (public, `docs/inserting.md` "Your own client or extractor"). We run it ourselves so its output can be cached per article, then pass it as `insert.text(..., facts=)`.
- **Switching passes off:** `llm_tasks={"preferences": {"enabled": False}, "decisions": {"enabled": False}}` makes `extraction_models` return `None` for those passes, so no call is made (`selfgraph/llm/tasks.py` `extraction_models`, `extraction/extractor.py` `extract`). Only entities + relations run: 2 calls per chunk.
- **The extractor swallows client errors:** any exception from `generate` except `ExtractionError`/`SetupError` becomes an `extraction_partial_failure` warning (`extractor.py` `run`). Our wrapper remembers a `QuotaExhausted` and re-raises it after `extract` returns; any partial failure means the article is not cached.
- `LLMExtractor.settings()` returns each pass's rendered prompts (used to version the extract cache). `pop_warnings()` returns the run's warnings.
- **Chunk ids:** with `source_id`, each extracted item's evidence is `{source_id, chunk_id}` where `chunk_id = ids.chunk_id(ids.source_version_id(source_id, ids.content_hash(text_bytes)), index)` over `extraction.chunk_text(text)` (`selfgraph/ids.py`). `insert.text` hashes the text after `ids.normalize_source_text` (CRLF/CR → LF, no BOM) and **after redaction**, so we normalise first and pass `redact=False` (public news text; masking would change the hash and every chunk id). `count_tokens` uses tiktoken when its encoding loads, else an estimate, so chunking can differ between machines: the cache stores chunk spans and `facts.py` re-points evidence by offset.
- `selfgraph.ids.entity_id(type, name)` / `relation_id(from, type, to)`: the id rules, used when we retype entities.
- Entity `aliases`, explicit entity `id` and `properties` in `facts=`; relation `evidence` items take `quote`, `start_offset`, `end_offset` (character offsets into the source text) (`selfgraph/models.py` `EvidenceInput`).
- **Batched writes:** the HydraDB store writes each `insert.text` as `UNWIND $rows` upserts grouped by column set, at most 1,000 rows and ~2 MiB per batch (`selfgraph/stores/hydradb.py` `_WRITE_BATCH`, `_MAX_WRITE_BYTES`). E1 issues no raw Cypher writes; the build makes one `insert.text` per article from one loop, in corpus order.
- `run_cypher("MATCH (s:Source) WHERE s.ns = $ns RETURN s.sid AS sid", ...)` lists the sources in a namespace (`s.sid` = `source:<source_id>`), Verified on HydraDB 0.5.0. **A Source alone does not mean the article was fully written:** `HydraDBStore` writes in auto-commit waves with the source record first, so a failed insert can leave a Source with no facts. The build skips an article only if it has a Source *and* a completion marker in `data/graph_ledger/<namespace>.jsonl`, written after `insert.text` returns; otherwise it inserts again (same facts reconcile). Each build first prunes the ledger to the Sources that exist (atomic rewrite), so markers left over from a dropped namespace never vouch for a Source written later. **Re-inserting is not free in history:** a full re-insert of the same 20 articles left current facts unchanged but added retired relation versions (all `RELATES` edges 1,117 → 1,122), so don't re-insert routinely; filter `is_current` when reading.

### Entity resolution (`docs/resolution.md`)
- Modes: `exact` | `default` (id, external id, name or alias match) | `fuzzy` (adds lexical similarity ≥ 0.92, same type) | `llm` (adds LLM confirmation of pairs in a similarity band).
- Merges are recorded and reversible (`EntityMerge`). A `Thing`-typed candidate can fold into a typed entity.
- **What id derivation already folds** (`selfgraph/ids.py` `entity_id` → `_canonical_name`): NFKC + casefold, trademark marks, punctuation to `-`; for org-like types only (`_ORG_TYPES`: `org`, `company`, `organization`, ... so our `Org` qualifies) a leading `the` and trailing `_ENTITY_SUFFIXES` (`inc, incorporated, corp, corporation, co, company, ltd, limited, llc, llp, lp, plc, group, holdings, gmbh, ag, sa, nv`), plus dotted suffixes (`S.A.`). It does **not** fold possessives (`Google's` → `org:google-s`), dotted initials (`U.S.` → `u-s`, `US` → `us`) or variants (`United States`).
- `selfgraph.resolution.name_similarity(a, b)` (in `__all__`) and `distinct_names(a, b, threshold=0.92)` (public name, documented in `docs/resolution.md` "Names that never merge by similarity"): the lexical score and the veto (digits, single letters, Jr/II, `+`/`#`, a word with no counterpart) the built-in resolvers use. Pure functions, no I/O.
- `await g.entities.merge(survivor_id, absorbed_id)` → `InsertResult` with `.merges[0]` a `MergeRecord` (reason `manual`, confidence 1.0); `entities.get(id)` → `Entity | None`; `entities.merges(id)` lists records; `entities.unmerge(merge_id)` reverses one (`docs/resolution.md` "Merging stored entities by hand", `selfgraph/resources/entities.py`). Types must match; a certified relation refuses.
- `insert.text(..., resolver="exact")` makes no merges beyond derived ids (`docs/resolution.md` "Modes").
- Raw Cypher on `EntityMerge` nodes: `m.ns`, `m.survivor_id`, `m.absorbed_id`, `m.reason` (verified on HydraDB 0.5.0). `RETURN count(n)` over `(n:Entity)` failed on HydraDB 0.5.0 ("property values support integer, float, boolean, and string literals"); return ids and count client-side.
- **E3 (TRA-10) stats reads, verified on HydraDB 0.5.0 (`tracer/graph/stats.py`).** `count(...)` is rejected in every form we tried (`count(r)` over `RELATES`, `count(n)` grouped by `n.type`, with or without a `WHERE`), so stats return ids and count client-side. `ORDER BY <all returned aliases> SKIP n LIMIT m` pages past the 10k-row cap. A relation id can have several `RELATES` rows: a fact seen again (another article, a merge) leaves the older version with `is_current = false` and **no** `invalidated_at`; a contradiction also sets `invalidated_at`. So "current" = one row per `r.sid` with `is_current = true`, "retired" = the other rows. `algo.degree` (`USING-HYDRADB.md` "Degree") has no namespace filter and counts every version (its rows mix `tracer-dev-e1` and `-e2`), so degree is computed from the current rows instead.
- **Snapshots (E3, `tracer/graph/snapshot.py`).** `import_snapshot` itself refuses a namespace that holds data (`selfgraph/_snapshot.py` `restore_rows` → `holds_rows`); we check first for a clearer message. A 20-article namespace exports as 3,706 node rows and 1,210 edge rows and restores in ~15 s; stats of the copy equal the original's.
- **E2 (TRA-9, `tracer/graph/resolve.py`).** Our normaliser (`normalize_name`) and alias, abbreviation and judge rules run over all cached extractions **before** insert. Inserts use the plan's renames (same key → one canonical name, so one SelfGraph id) with `resolver="exact"`; the plan's alias/abbreviation/LLM merges are then applied with `entities.merge`, so each has a reversible `EntityMerge`. We use our own batched judge (25 pairs per call through `tracer/llm.py`, cached) instead of `resolver="llm"`, which asks one pair per call (`LLMResolver(max_questions=3)` per candidate) and runs inside each insert. Why not `default`: on the 20-article E1 graph it merged `org:mlb` into `org:nfl` (both had the alias "league"), `org:orioles` into `org:baltimore` and `event:1988-world-series` into `event:world-series`.

### Time, versions, contradictions (`docs/schema.md` "Contradictions", `docs/retrieval.md` "As of")
- Bitemporal: each relation version has `event_time` (valid time) and `created_at` (known time); retirement sets `invalidated_at` / `invalidated_by`.
- `retrieve(..., as_of=T)` gives valid time; `known_at=T` gives what the graph knew then.
- Schema `max_count` on `from`/`to`, plus `contradiction="supersede"`, makes the newest fact retire older ones (verified: Jane → John CEO).
- `contradiction="llm"` needs no schema: for each new relation, an LLM judges whether rivals (same source entity, same type with another target, or same target with another type) can still hold, and retires them. **This is the engine for Phase 6 change detection.** The superseded flag is `invalidated_at IS NOT NULL`.
- `await g.diff(since, until=None, entity=None)` lists relations added, revised and retired between known times, and `.timeline()` gives them in time order. **Backs `what_changed(entity, since)` and the alerts.**

### Reading (`docs/retrieval.md`)
- `retrieve(query | entity_ids=[...], strategy="bfs"|"dfs"|"ppr", depth=3, k=20, max_nodes=200, budget_tokens=3000, as_of=, known_at=, seeds="bm25"|"synonyms"|"embeddings", numbered=True)`
  - Returns `seeds`, `subgraph.entities/relations`, `context`, `context_records`, `evidence` (with `numbered`), `conflicts`, `reason` (`no_seeds_matched` → our fallback trigger).
- `neighbors(entity_id, depth=1..4, direction=, types=, limit=, as_of=)`; `find_path(a, b, max_depth=1..4, direction="both", as_of=)`. Both walk **current relations only**, as of now or `as_of`.
- `search(...)` ranks entities and passages.
- `entities.find(...)`, `entities.get(id)`.
- `export_snapshot()` / `import_snapshot(rows)`: full-fidelity backup and restore of a namespace (every version and passage). CLI: `selfgraph export snapshot FILE`. **Deploy restores the graph from this, so extraction is never paid twice.**
- `drop_namespace()` → `{"nodes": N}`.

### MCP (`docs/mcp.md`)
- `selfgraph mcp` serves the SDK as MCP tools (`retrieve`, `neighbors`, `find_path`, `insert_text`, `run_cypher` (read-only), and more), with tool profiles and a read-only mode.
- Our five product tools (`ask`, `what_changed`, `timeline`, `connections`, `add_to_watchlist`) need our planner and answerer. P3 builds a thin MCP server on `tracer/`; SelfGraph's own server can sit beside it for raw graph access.

---

## 3. Things we design around

1. **Article → publisher edge. Settled in E1 (TRA-6).** Each article is a SelfGraph source
   (`source_id` = article id, `metadata` = title, source (publisher), url, category) **and** an `Article`
   entity with explicit id `article:<article_id>`, name = title, properties `article_id, title, source,
   url, category, published_at`. The publisher is an `Org` entity (`org:<publisher>`, so an article that
   names its own publisher links to the same node) and `article:<id> -[PUBLISHED_BY]-> org:<publisher>`
   with source-level evidence. `Source` cannot be an entity type: it is one of SelfGraph's reserved node
   labels (`selfgraph/_serde.py` `LABELS`, checked by `_ops._validate_entity_identity`).
2. **`Article -[:MENTIONS]-> Entity`. Settled in E1.** Verified on HydraDB: every entity in `facts=` gets
   a source-level `Evidence` node (`target_id` = entity id, no chunk), but no edge, so an entity with no
   relation is unreachable by traversal. Safety net: for each extracted entity with **no relation in that
   article**, add `article:<id> -[MENTIONS]-> <entity>`, with evidence quoting the first passage that names
   it (exact `quote`, `start_offset`/`end_offset`, `chunk_id`). Entities that have relations get no
   MENTIONS edge (no hub). Code: `tracer/graph/facts.py` `scaffold`.

   Final E1 schema (HydraDB layout as in section 2):
   | Kind | Shape |
   |---|---|
   | Source | one per article: `Source` → `SourceVersion` → `Chunk`s (SelfGraph's 512-token chunks); `event_time` = `published_at`; metadata `title, source, url, category` |
   | Entity types | `Person`, `Org`, `Product`, `Event`, `Location`, `Other` (extracted), plus `Article` (ours) |
   | Relations | extracted `SCREAMING_SNAKE_CASE` verbs (e.g. `CEO_OF`, `ACQUIRED`), plus `PUBLISHED_BY` (Article → Org) and `MENTIONS` (Article → orphan entity) |
   | Valid time | relation `event_time` = the date the text gives, else the insert's `event_time` (`published_at`) |
   | Evidence | per relation: `{source_id, chunk_id, quote, start_offset, end_offset}`; `text[start:end] == quote` |
3. **MSpaths sees retired versions.** Filter on the client (see above).
4. **One writer per database.** Graph build runs extraction concurrently, with writes in one SelfGraph process.
5. **No list parameters in procedures.** Inline escaped string literals using the escaping recipe in `USING-HYDRADB.md` (escape backslashes first), applied only to graph-derived ids, never to raw user text.
