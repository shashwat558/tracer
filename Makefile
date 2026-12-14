# Top-level Makefile. Benchmark targets delegate to benchmark/Makefile.
COMPOSE := docker compose -f deploy/docker-compose.yml --env-file .env

.PHONY: dev db-up db-down db-logs db-ps roundtrip test test-integration lint typecheck \
        data splits graph graph-snapshot graph-restore eval eval-full report live deploy

dev:            ## install Python deps
	uv sync

db-up:          ## start RustFS (S3) + HydraDB locally (loopback only)
	$(COMPOSE) up -d objectstore objectstore-init hydradb-token hydradb
	@for i in $$(seq 1 60); do curl -sf -o /dev/null http://127.0.0.1:9090/readyz && echo "hydradb ready" && exit 0; sleep 1; done; echo "hydradb not ready" >&2; exit 1

db-down:        ## stop the stack (data is kept in the objectstore volume)
	$(COMPOSE) down

db-logs:
	$(COMPOSE) logs -f --tail=100 hydradb

db-ps:
	$(COMPOSE) ps -a

roundtrip:      ## Phase 0 proof: SelfGraph write -> Cypher read (Bolt + HTTP + algo.MSpaths)
	uv run python scripts/roundtrip.py

test:
	uv run pytest -q -m "not integration"

test-integration:
	uv run pytest -q -m integration

lint:
	uv run ruff check .

typecheck:
	uv run mypy tracer

data splits graph graph-snapshot graph-restore eval eval-full report:
	$(MAKE) -C benchmark $@

live:           ## Phase 6: watchlist ingestion loop (not built yet)
	@echo "not implemented yet (Phase 6 / L1)"; exit 1

deploy:         ## Phase 7: see deploy/README.md (not built yet)
	@echo "not implemented yet (D1)"; exit 1
