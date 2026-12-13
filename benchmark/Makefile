# Benchmark harness. Every number in benchmark/results/ is produced from here.
# Run from the repo root as `make <target>` or here as `make -C benchmark <target>`.

.PHONY: data splits graph eval eval-full report

data:       ## F2: download MultiHop-RAG from the official repo and verify hashes
	cd .. && uv run python -m benchmark.download_data

splits:     ## F3: write splits/dev100.json + splits/holdout.json (seeded, stratified; needs `make data`)
	cd .. && uv run python -m benchmark.make_splits

graph:      ## E3: rebuild the graph from data/extract_cache (no LLM spend when cached)
	@echo "not implemented yet (E3)"; exit 1

eval:       ## V2: dev100, all systems (cached)
	@echo "not implemented yet (V2)"; exit 1

eval-full:  ## V4: holdout (2,456) + all (2,556); refuses unless the eval-freeze tag matches the config
	@echo "not implemented yet (V4)"; exit 1

report:     ## V2: regenerate results.md / results.json from runs/
	@echo "not implemented yet (V2)"; exit 1
