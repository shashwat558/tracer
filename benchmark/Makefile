# Benchmark harness. Every number in benchmark/results/ is produced from here.
# Run from the repo root as `make <target>` or here as `make -C benchmark <target>`.

.PHONY: data splits graph graph-snapshot graph-restore eval eval-full report

data:       ## F2: download MultiHop-RAG from the official repo and verify hashes
	cd .. && uv run python -m benchmark.download_data

splits:     ## F3: write splits/dev100.json + splits/holdout.json (seeded, stratified; needs `make data`)
	cd .. && uv run python -m benchmark.make_splits

# E3: rebuild the graph from data/extract_cache with zero LLM calls (articles with no cached extraction are
# listed and skipped; ALLOW_EXTRACT=1 extracts them, spending quota). NS defaults to SELFGRAPH_NAMESPACE;
# FRESH=1 drops that namespace first (deletes its data). LIMIT=N targets the first N corpus articles.
# ALLOW_JUDGE=1 lets the E2 judge ask the LLM for uncached pairs. Writes reports/graph_stats.{md,json}.
graph:      ## E3: from-cache graph rebuild + stats. [NS=] [FRESH=1] [LIMIT=N] [ALLOW_EXTRACT=1] [ALLOW_JUDGE=1]
	cd .. && uv run python -m tracer.graph.build $(if $(LIMIT),--limit $(LIMIT)) $(if $(NS),--namespace $(NS)) \
		$(if $(filter 1,$(FRESH)),--fresh) $(if $(filter 1,$(ALLOW_EXTRACT)),--allow-extract) \
		$(if $(filter 1,$(ALLOW_JUDGE)),--allow-judge) --stats-out $(or $(STATS),reports/graph_stats)

graph-snapshot: ## E3: export the namespace to data/snapshots/graph-<date>.jsonl (+ .meta.json). [NS=] [OUT=]
	cd .. && uv run python -m tracer.graph.snapshot export $(if $(NS),--namespace $(NS)) $(if $(OUT),--out $(OUT))

graph-restore:  ## E3: restore FILE= (path from the repo root) into an empty namespace; refuses a non-empty one. [NS=]
	@if [ -z "$(FILE)" ]; then echo "set FILE=data/snapshots/graph-<date>.jsonl"; exit 2; fi
	cd .. && uv run python -m tracer.graph.snapshot restore $(FILE) $(if $(NS),--namespace $(NS))

eval:       ## V2: dev100, all systems (cached)
	@echo "not implemented yet (V2)"; exit 1

eval-full:  ## V4: holdout (2,456) + all (2,556); refuses unless the eval-freeze tag matches the config
	@echo "not implemented yet (V4)"; exit 1

report:     ## V2: regenerate results.md / results.json from runs/
	@echo "not implemented yet (V2)"; exit 1
