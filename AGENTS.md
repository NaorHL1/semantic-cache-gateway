# Semantic Cache Gateway

OpenAI-compatible proxy with an exact and a semantic cache layer. The design is in `docs/adr/0001` to `0005`. Most of the gateway is not implemented yet.

## Verify

- Install: `uv sync`
- Tests: `uv run pytest`
- Redis for integration work: `docker compose up -d redis`
- Run the app: `uv run fastapi dev src/semantic_cache_gateway/main.py`

## Gotchas

- Fail closed: a request parameter the gateway does not recognize must cause a cache miss, never a hit (ADR-0004).
- `tests/test_canonical.py` was written before the code. It needs `src/semantic_cache_gateway/canonical.py`. CI skips it until that file exists.
- Latency and hit-rate figures in the README are design goals. Do not quote them as results.
- Requires Python 3.13.

## How we work here

- The repo owner writes the core logic: canonicalization, cache lookup, routing, streaming and failure handling. The agent guides in small steps and reviews.
- The agent writes tests, boilerplate, CI, configuration and docs.
- Every real design choice: give 2 or 3 options with trade-offs, recommend one, wait for the owner's pick, then record it as an ADR in `docs/adr/` (start from `docs/adr/TEMPLATE.md`).
- Core files are write-protected for the agent in `.claude/settings.json`; only the owner lifts that.
- Do not merge pull requests or push to `main`.
- If the `fde-mentor` skill is available, load it before design or implementation work.
