# Tracer

> A news copilot that answers questions across many articles with a verifiable graph path, a timeline, citations, and flags on facts that later news superseded.

**Status:** Phase 0 (setup). Live site URL, results and full docs will appear here.

Built on [HydraDB](https://github.com/hydra-db/hydradb) (graph database, ELv2, used as a container, none of its code is copied here) and [SelfGraph](https://github.com/hydra-db/selfgraph) (text-to-graph SDK, Apache-2.0).

## Quick start (dev)
```bash
cp .env.example .env    # fill in HYDRADB_TOKEN, OBJECT_STORE_SECRET_KEY, OPENROUTER_API_KEY
make dev                # uv sync
make db-up              # RustFS (S3) + HydraDB 0.5.0 on 127.0.0.1
make roundtrip          # SelfGraph write -> Cypher read proof
make test
```

See `NOTES_APIS.md` for the exact HydraDB and SelfGraph features we use, and `PROGRESS.md` for status.

## License
MIT
