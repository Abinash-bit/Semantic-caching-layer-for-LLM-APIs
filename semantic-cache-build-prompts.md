# Semantic Caching Layer for LLM APIs — Day-by-Day Claude Code Build Prompts

This document breaks the 14-day plan into **14 discrete Claude Code sessions**. Each day has:

1. **Prompt for Claude Code** — paste this directly into a fresh Claude Code session.
2. **Acceptance criteria** — what "done" looks like.
3. **How to test** — split into *Claude Code runs this* (automated) and *You verify this* (manual).

Give **one day per session**. At the start of each new day, tell Claude Code: *"Continue the semantic-cache project in this repo. Read the existing code first, then do the following."* so it picks up prior context.

---

## Read Me First — Shared Context (prepend on Day 1, skim on later days)

**What we're building:** A middleware caching proxy that sits between an app and any LLM provider. It embeds incoming prompts, finds semantically similar past requests in a vector store, and serves cached responses on a hit — cutting latency and API cost.

**Locked tech decisions (don't let Claude Code substitute these without asking you):**

| Concern | Decision |
|---|---|
| Language | Python 3.11+ |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims, normalized for cosine) |
| Vector store | Redis Stack + RedisVL |
| Proxy framework | FastAPI + Uvicorn |
| HTTP client | `httpx` (async) |
| Config | `pydantic-settings` reading from `.env` |
| Providers | OpenAI, Anthropic, Ollama |
| Metrics | `prometheus-client` → Prometheus → Grafana |
| Packaging | Docker + docker-compose |

**Target project structure** (Claude Code should build toward this):

```
semantic-cache/
├── app/
│   ├── main.py            # FastAPI app + routes
│   ├── config.py          # pydantic settings
│   ├── models.py          # request/response schemas
│   ├── embeddings.py      # embedding client
│   ├── cache/
│   │   ├── store.py       # RedisVL storage + vector search
│   │   ├── keys.py        # partition + cache-key strategy
│   │   └── policy.py      # TTL classifier, thresholds
│   ├── providers/
│   │   ├── base.py
│   │   ├── openai.py
│   │   ├── anthropic.py
│   │   └── ollama.py
│   ├── proxy.py           # cache-check → serve-or-forward logic
│   └── metrics.py         # prometheus instrumentation
├── tests/
├── scripts/loadtest.py
├── monitoring/{prometheus.yml, grafana/}
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

**Prerequisites you need before Day 1:** an OpenAI API key (embeddings + optionally chat), optionally an Anthropic key, Docker Desktop installed, Python 3.11+. You will paste keys into `.env` yourself — never commit them.

**A rule for every day:** the core partition invariant is that a cached response may only be served to a request with the **same** `(provider+model, system-prompt hash, temperature, max_tokens)` signature. Vector similarity is checked *within* a partition, never across. Keep reminding Claude Code of this if it drifts.

---

## Day 1 — Project scaffolding, config, and the embedding client

### Prompt for Claude Code

> Start a new Python 3.11 project called `semantic-cache` for an LLM semantic caching proxy. Do only the scaffolding and embedding layer today — no Redis, no FastAPI routes yet.
>
> 1. Create the directory structure shown here: `app/`, `app/cache/`, `app/providers/`, `tests/`, `scripts/`, `monitoring/`. Add `__init__.py` where needed.
> 2. Create `requirements.txt` with: `fastapi`, `uvicorn[standard]`, `httpx`, `openai`, `anthropic`, `pydantic`, `pydantic-settings`, `redisvl`, `redis`, `numpy`, `prometheus-client`, `pytest`, `pytest-asyncio`, `python-dotenv`. Pin reasonable recent versions.
> 3. Create `app/config.py` using `pydantic-settings`. Settings must include: `openai_api_key`, `anthropic_api_key` (optional), `redis_url` (default `redis://localhost:6379`), `embedding_model` (default `text-embedding-3-small`), `default_similarity_threshold` (default `0.95`), `default_ttl_seconds` (default `86400`), `ollama_base_url` (default `http://localhost:11434`). Load from `.env`.
> 4. Create `.env.example` documenting every setting, and a `.gitignore` that excludes `.env`, `__pycache__`, `.venv`.
> 5. Create `app/embeddings.py` with an async `EmbeddingClient` class. Method `async def embed(text: str) -> list[float]` calls OpenAI `text-embedding-3-small` and returns an L2-normalized vector (normalize with numpy so cosine similarity == dot product). Add `async def embed_batch(texts: list[str])`.
> 6. Write `tests/test_embeddings.py` that mocks the OpenAI client (no real API calls) and asserts the returned vector is normalized (norm ≈ 1.0) and has length 1536.
> 7. Set up a `.venv`, install requirements, and make sure `pytest` passes.

### Acceptance criteria
- Repo structure exists, `pip install -r requirements.txt` succeeds, `pytest` is green.
- `EmbeddingClient.embed()` returns a normalized 1536-dim vector; no secrets are hardcoded.

### How to test
**Claude Code runs this:** `pytest -q` (with mocked OpenAI) must pass; `python -c "import app.config"` must load settings without error.

**You verify this:** Put your real `OPENAI_API_KEY` in `.env`, then run a quick throwaway script (`python -c "import asyncio; from app.embeddings import EmbeddingClient; ..."`) to embed `"hello world"` and confirm you get a 1536-length vector with norm ≈ 1.0. Confirm `.env` is git-ignored (`git status` should not show it).

---

## Day 2 — Redis vector store + storage layer

### Prompt for Claude Code

> Add the vector storage layer using RedisVL. Assume Redis Stack is running locally at `redis://localhost:6379` (I'll start it via Docker; you can `docker run -d -p 6379:6379 redis/redis-stack:latest` to test).
>
> 1. Create `app/cache/keys.py` with a function `partition_tag(provider, model, system_prompt, temperature, max_tokens) -> str` that returns a stable hash string. It must SHA-256 a canonical string of those fields so different system prompts / params produce different tags. Also add `entry_key(tag, uuid) -> str` returning a Redis key like `cache:{tag}:{uuid}`.
> 2. Create `app/cache/store.py` with a `CacheStore` class wrapping RedisVL. On init, define and create (if absent) a RedisVL `SearchIndex` with fields: a `vector` field (1536 dims, FLAT or HNSW, cosine distance), a `tag` TAG field, plus TEXT/NUMERIC fields for `prompt_text`, `response_json`, `created_at`, `hit_count`. Prefix `cache:`.
> 3. Methods:
>    - `async def store(embedding, tag, prompt_text, response_json, ttl_seconds) -> str`: writes a hash entry, sets Redis TTL on the key, returns the entry id.
>    - `async def search(embedding, tag, threshold) -> Optional[dict]`: runs a KNN=1 vector query **filtered by `tag`**, converts RedisVL's `vector_distance` to cosine similarity (`similarity = 1 - distance`), and returns the entry only if `similarity >= threshold`. Include the similarity in the returned dict.
>    - `async def increment_hit(entry_id)`, `async def delete_by_tag(tag)`, `async def stats()` (count, index info).
> 4. Emphasize the invariant: search MUST filter by `tag` so cross-partition matches are impossible.
> 5. Write `tests/test_store.py` using a real local Redis Stack (skip the test with a clear message if Redis isn't reachable). Test: store two entries under different tags; a search with tag A never returns tag B's entry; an above-threshold match returns; a below-threshold match returns `None`; TTL is actually set on the key.

### Acceptance criteria
- Index is created idempotently; store/search/delete work; tag filtering is enforced; similarity math is correct (distance→similarity conversion verified).

### How to test
**Claude Code runs this:** Start `redis/redis-stack`, run `pytest tests/test_store.py -q`. All pass.

**You verify this:** In `redis-cli`, run `FT._LIST` to see the index, and `KEYS cache:*` after storing an entry. Confirm `TTL <key>` returns a positive number. Store "What is Python?" and search with the embedding of "Explain Python to me" — with threshold 0.95 you should see whether it's a hit or near-miss (note the similarity score; you'll tune this later).

---

## Day 3 — Similarity engine wired end-to-end (library-level)

### Prompt for Claude Code

> Wire embeddings + store into a single cache engine, still library-level (no HTTP yet). This is the "brain" the proxy will call tomorrow.
>
> 1. Create `app/cache/engine.py` with a `CacheEngine` class holding an `EmbeddingClient` and `CacheStore`.
> 2. Method `async def lookup(request) -> Optional[CacheResult]`: build the partition tag from the request's provider/model/system-prompt/temperature/max_tokens, embed the **user-facing prompt** (concatenate the user turns — decide and document a clear rule), then call `store.search(...)` with that tag and the applicable threshold. On hit, increment hit_count and return the stored response + similarity + entry_id.
> 3. Method `async def save(request, response, ttl_seconds)`: embed the prompt, store the response JSON + metadata (timestamp, ttl, hit_count=0, original prompt text).
> 4. Add `app/models.py`: pydantic models mirroring the OpenAI chat completions **request** (`model`, `messages`, `temperature`, `max_tokens`, `stream`, etc.) and a normalized internal representation. Add a helper to extract the system prompt and the user prompt text from `messages`.
> 5. Write `tests/test_engine.py` (mock embeddings, real or fakeredis store): a save then an identical lookup = hit; a semantically-different prompt under the same tag = miss; the same prompt under a different temperature = miss (different tag).

### Acceptance criteria
- `CacheEngine.lookup/save` round-trip works; partition tag correctly separates by system prompt and params; prompt-extraction rule is documented in code.

### How to test
**Claude Code runs this:** `pytest tests/test_engine.py -q` passes.

**You verify this:** Write a tiny script that saves a canned response for "What is Python?" then looks up "Explain Python to me" — confirm hit/miss behavior and that changing `temperature` turns a hit into a miss.

---

## Day 4 — FastAPI drop-in proxy (non-streaming path)

### Prompt for Claude Code

> Build the FastAPI proxy that mirrors the OpenAI chat completions contract, non-streaming only for now. Any app should be able to point its base URL at us with zero code changes.
>
> 1. Create `app/providers/base.py` with an abstract async `Provider` (method `async def complete(request) -> response_dict`) and `app/providers/openai.py` implementing it via `httpx` against the real OpenAI `/v1/chat/completions`. Capture full response including `usage` token counts, `model`, and `finish_reason`.
> 2. Create `app/proxy.py` with `async def handle_chat_completion(request)`: call `engine.lookup()`. On hit → return the stored response immediately. On miss → forward via the provider, then `engine.save()` the successful response, then return it.
> 3. Create `app/main.py`: FastAPI app exposing `POST /v1/chat/completions`. Response must be byte-compatible with OpenAI's schema, plus an extra HTTP header `X-Cache: HIT` or `MISS`, and `X-Cache-Similarity` on hits. Add `GET /health`.
> 4. Only cache complete, successful (HTTP 200, valid `finish_reason`) responses. Never cache errors.
> 5. Write `tests/test_proxy.py` using FastAPI `TestClient` with the provider + embeddings mocked: first request = MISS and forwards; identical second request = HIT and does NOT call the provider.

### Acceptance criteria
- `/v1/chat/completions` returns OpenAI-shaped JSON with correct `X-Cache` header; second identical call is a HIT served without hitting the provider.

### How to test
**Claude Code runs this:** `pytest tests/test_proxy.py -q` passes; `uvicorn app.main:app` boots and `/health` returns 200.

**You verify this:** Run the server, then:
```bash
curl -i http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"What is Python?"}]}'
```
First call → `X-Cache: MISS`. Run it again → `X-Cache: HIT` and noticeably faster. Point the official OpenAI Python SDK at `base_url="http://localhost:8000/v1"` and confirm it works unchanged.

---

## Day 5 — Provider routing + streaming support

### Prompt for Claude Code

> Add multi-provider routing and streaming. This is the trickiest day.
>
> 1. Implement `app/providers/anthropic.py` and `app/providers/ollama.py` behind the same `Provider` interface. Add a router in `app/providers/__init__.py` that picks the provider from the request's `model` field (e.g. `gpt-*`→OpenAI, `claude-*`→Anthropic, else Ollama). Translate our OpenAI-shaped request into each provider's native format and translate their response **back** into OpenAI shape so the client always sees one contract. Cache stays provider-agnostic but the partition tag already includes provider+model, so no cross-provider serving.
> 2. Add streaming: when the request has `"stream": true` and it's a **miss**, stream Server-Sent Events from the provider to the client while buffering the full text; only after a clean, complete stream, assemble the final response and `engine.save()` it. If the stream errors or is cut off, do NOT cache.
> 3. On a **hit** with `stream: true`, replay the cached response as a single (or chunked) SSE stream so the client still gets streaming semantics instantly.
> 4. Write `tests/test_streaming.py` (mock provider streams): a streamed miss caches the assembled result; a subsequent streamed request for the same prompt is a hit; an interrupted stream is NOT cached.

### Acceptance criteria
- Requests route to the right provider and always return OpenAI-shaped output; streaming misses buffer-then-cache; partial streams are never cached; streamed hits replay instantly.

### How to test
**Claude Code runs this:** `pytest tests/test_streaming.py -q` plus the full suite passes.

**You verify this:** With `curl -N ... "stream":true` confirm tokens stream on a miss and the same prompt streams instantly on a hit. If you have Ollama running, send a `llama3` model request and confirm it routes there and returns OpenAI-shaped JSON. Send a `claude-*` model and confirm Anthropic routing (or a clean error if no key).

---

## Day 6 — TTL-based expiration + TTL classifier

### Prompt for Claude Code

> Add tunable TTLs and an automatic TTL classifier.
>
> 1. In `app/cache/policy.py`, implement `classify_ttl(prompt_text) -> int`. Rules: prompts referencing current events / time-sensitivity ("today", "latest", "current", "now", "2025/2026", "news", "price of") → short TTL (e.g. 3600s) or `NO_CACHE`; stable factual/definitional prompts → long TTL (24h+). Make the tiers and keyword lists config-driven, not hardcoded magic numbers.
> 2. Support a per-request TTL override (custom header `X-Cache-TTL` or request extension field), falling back to classifier, falling back to `default_ttl_seconds`.
> 3. Support `NO_CACHE` so certain prompts always forward and never store.
> 4. Ensure the TTL actually maps to Redis key expiry (verify entries disappear from the index after expiry).
> 5. Write `tests/test_policy.py` covering: a time-sensitive prompt → short/NO_CACHE; a definitional prompt → long TTL; header override wins over classifier.

### Acceptance criteria
- TTLs are assigned automatically, overridable, and enforced by Redis expiry; `NO_CACHE` prompts never get stored.

### How to test
**Claude Code runs this:** `pytest tests/test_policy.py -q` passes.

**You verify this:** Store an entry with a 5-second TTL, wait, and confirm `redis-cli TTL <key>` counts down and the key disappears — after which the same prompt is a MISS again. Send a "What's the news today?" prompt and confirm it's classified short/NO_CACHE.

---

## Day 7 — Cache invalidation triggers + endpoints

### Prompt for Claude Code

> Add invalidation controls.
>
> 1. Add admin endpoints under `/admin` (guarded by a simple bearer token from config — I'll set it in `.env`):
>    - `POST /admin/invalidate/tag/{tag}` — delete all entries in a partition.
>    - `POST /admin/invalidate/model/{model}` — delete all entries for a model (across system prompts).
>    - `POST /admin/invalidate/system` (body: system prompt or its hash) — delete all entries for a system-prompt hash.
>    - `POST /admin/invalidate/prefix` (body: key prefix) — delete by key prefix.
> 2. Implement the deletes in `CacheStore` using tag/prefix scans; return the count deleted.
> 3. Document the intended triggers in code comments: invalidate a system-prompt hash when that feature's prompt changes; invalidate a model when it's upgraded.
> 4. Write `tests/test_invalidation.py`: store entries under two models/system prompts; invalidate one and confirm only that partition is cleared.

### Acceptance criteria
- All four invalidation endpoints work, are auth-guarded, and report accurate deletion counts without touching unrelated partitions.

### How to test
**Claude Code runs this:** `pytest tests/test_invalidation.py -q` passes; endpoints reject requests missing the bearer token (401).

**You verify this:** Populate a few entries, `curl -X POST -H "Authorization: Bearer <token>" .../admin/invalidate/model/gpt-4o-mini`, confirm those keys are gone in `redis-cli` while other models remain.

---

## Day 8 — Similarity threshold tuner + adaptive thresholds

### Prompt for Claude Code

> Build the threshold tuning tools — this is a key interview talking point, so make the output clear.
>
> 1. Log every lookup's outcome (prompt, tag, best-neighbor similarity, hit/miss, entry id) to a Redis list or stream `cache:events` for replay analysis. Keep it lightweight and capped in size.
> 2. Add `POST /admin/tune` that takes a candidate threshold (or a range/step) and replays recorded lookup events, reporting for each threshold: projected hit rate, number of hits that would flip, and the similarity distribution of those flipped hits. Return JSON suitable for charting.
> 3. Add `app/cache/policy.py` adaptive thresholds: allow per-request-type thresholds (e.g. `classification`→0.90, `creative`→0.98 or NO_CACHE, default→0.95). Classify request type from prompt/params (config-driven) and use the matching threshold in `engine.lookup()`.
> 4. Write `tests/test_tuner.py`: feed synthetic events with known similarities and assert the tuner's projected hit rate is arithmetically correct at several thresholds.

### Acceptance criteria
- Tuner replays real recorded events and returns correct projected hit rates per threshold; adaptive per-type thresholds are applied at lookup time.

### How to test
**Claude Code runs this:** `pytest tests/test_tuner.py -q` passes.

**You verify this:** Send ~30 varied prompts through the proxy, then `curl -X POST .../admin/tune -d '{"min":0.90,"max":0.99,"step":0.01}'` and confirm hit rate rises as threshold drops, with the flipped-hit similarities shown. Sanity-check that a "write me a poem" creative prompt uses the higher/NO_CACHE threshold.

---

## Day 9 — Prometheus metrics instrumentation

### Prompt for Claude Code

> Instrument everything with Prometheus metrics.
>
> 1. Create `app/metrics.py` using `prometheus-client`. Define: `cache_requests_total{result,model}` (hit/miss counter), `cache_latency_seconds{result}` (histogram for hit vs miss), `cache_cost_savings_usd_total` (counter — estimate from cached tokens × per-model price table in config), `cache_size` (gauge), `cache_evictions_total`, and `similarity_score` (histogram of best-neighbor similarity for hits and near-misses).
> 2. Wire these into `proxy.py`/`engine.py` at the right points. Add `GET /metrics` exposing the Prometheus text format.
> 3. Put the per-model price table in config so cost-savings math is transparent and adjustable.
> 4. Write `tests/test_metrics.py`: after a mocked miss then hit, `/metrics` shows one hit and one miss, latency samples in both buckets, and non-zero cost savings on the hit.

### Acceptance criteria
- `/metrics` exposes all listed series with correct labels; a hit increments savings using the config price table; latency is recorded separately for hits vs misses.

### How to test
**Claude Code runs this:** `pytest tests/test_metrics.py -q` passes; `curl /metrics` returns valid Prometheus format.

**You verify this:** Run traffic, then `curl localhost:8000/metrics | grep cache_` and eyeball that hit/miss counts, latency histograms, and cost savings look sane.

---

## Day 10 — Grafana dashboards + near-miss analyzer

### Prompt for Claude Code

> Add dashboards and near-miss analysis.
>
> 1. Create `monitoring/prometheus.yml` scraping the proxy's `/metrics` (target will be the compose service name `proxy:8000`).
> 2. Create `monitoring/grafana/` with a provisioned datasource (Prometheus) and a pre-built dashboard JSON containing panels: real-time hit rate, cumulative cost savings (headline panel), latency P50/P95/P99 cached vs uncached, cache capacity/size, and a 7-day time series of hit rate vs threshold. Provision it so it loads automatically.
> 3. Add `GET /admin/near-misses`: from the `cache:events` log, list lookups that fell just below threshold (e.g. within 0.03), with prompt text and similarity — these are tuning/normalization opportunities. Add a note in the README about stripping filler words before embedding as a follow-up.
> 4. No new unit test required beyond a smoke test that `/admin/near-misses` returns well-formed JSON.

### Acceptance criteria
- Prometheus config + auto-provisioned Grafana dashboard files exist; near-miss endpoint returns the just-below-threshold queries with scores.

### How to test
**Claude Code runs this:** Validate the dashboard JSON parses; `pytest` still green.

**You verify this:** (Full check happens Day 11 once compose is up.) For now, confirm the JSON files exist and `/admin/near-misses` returns entries after you've sent some borderline-similar prompts.

---

## Day 11 — docker-compose the full stack

### Prompt for Claude Code

> Containerize everything into one `docker-compose up`.
>
> 1. Write a `Dockerfile` for the FastAPI proxy (slim Python 3.11 base, install requirements, run uvicorn).
> 2. Write `docker-compose.yml` with services: `proxy` (build from Dockerfile, reads `.env`, exposes 8000), `redis` (`redis/redis-stack`), `prometheus` (mounts `monitoring/prometheus.yml`), `grafana` (mounts `monitoring/grafana/` provisioning, exposes 3000), and an optional `ollama` service behind a compose profile so it's opt-in.
> 3. Ensure service networking uses names (`redis`, `proxy`) not localhost; update defaults/config accordingly. Grafana should load the dashboard with zero manual setup.
> 4. Add a `README` quickstart snippet: copy `.env.example`→`.env`, add keys, `docker-compose up`.

### Acceptance criteria
- `docker-compose up` brings up proxy + redis + prometheus + grafana; the proxy reaches Redis by service name; Grafana shows the provisioned dashboard.

### How to test
**Claude Code runs this:** `docker-compose config` validates; build succeeds.

**You verify this:** `docker-compose up`, then hit `http://localhost:8000/health`, `http://localhost:9090` (Prometheus targets = UP), and `http://localhost:3000` (Grafana → your dashboard loads). Send a few requests and watch the hit-rate panel move.

---

## Day 12 — Load test harness + run

### Prompt for Claude Code

> Build a realistic load test and produce headline numbers.
>
> 1. Create `scripts/loadtest.py` that sends 2,000+ requests through the proxy using a mix: ~40% exact repeats, ~30% paraphrases of earlier prompts (to exercise semantic hits), ~30% unique. Use a fixed prompt bank so runs are reproducible. Async with bounded concurrency via `httpx`.
> 2. Measure and print: hit-rate convergence over time (bucketed), latency P50/P95/P99 for hits vs misses, total requests, estimated cost saved (pull from `/metrics`), and cache size at end.
> 3. Output a machine-readable `loadtest_results.json` plus a human summary, so the README can cite exact numbers.
> 4. Make the target URL, request count, and concurrency CLI args.

### Acceptance criteria
- `python scripts/loadtest.py --n 2000` runs against the live stack and emits latency percentiles, hit-rate curve, and cost-savings figures to console + JSON.

### How to test
**Claude Code runs this:** A dry-run with `--n 50` against the running proxy completes and writes valid JSON.

**You verify this:** With the full stack up, run the 2,000-request test. Confirm hit rate climbs and stabilizes, cached latency is far below uncached, and the JSON has your headline numbers. Watch the Grafana cost-savings panel accumulate during the run.

---

## Day 13 — README as a business case + demo script

### Prompt for Claude Code

> Write the README as an internal deployment proposal, not a tutorial.
>
> 1. `README.md` structure: one-line headline with the real load-test numbers ("reduced LLM API cost by X% and P95 latency by Y% on a 2,000-request test"); the problem/ROI framing; architecture diagram (ASCII or mermaid); quickstart; how the partition invariant and thresholds work; the tuning tradeoff (hit rate vs correctness) with real numbers from the tuner; invalidation strategy; and a "what this would save us in production" projection using the price table.
> 2. Insert the actual figures from `loadtest_results.json` — no placeholders.
> 3. Create `scripts/demo.md` (a runbook for recording the demo): fresh query hitting the LLM (show latency) → same query hitting cache (instant) → a paraphrased query also hitting cache → Grafana cost-savings ticking up.
> 4. Add a short "limitations & next steps" section (query normalization, near-miss-driven tuning, per-tenant caching).

### Acceptance criteria
- README reads as a business case with real numbers, architecture, and tradeoff analysis; demo runbook is step-by-step.

### How to test
**You verify this:** Read the README top-to-bottom as if you were a hiring manager — is the ROI obvious in the first 3 lines? Do the numbers match the JSON? Follow `demo.md` once end-to-end and confirm every step works as written.

---

## Day 14 — Polish, headline, and final review

### Prompt for Claude Code

> Final pass for portfolio quality.
>
> 1. Run the full test suite and fix anything red. Add any missing tests for uncovered critical paths (streaming cache save, invalidation auth, tuner math).
> 2. Add a `Makefile` or `justfile` with `up`, `down`, `test`, `loadtest`, `lint`. Add `ruff` and run it; fix lint issues.
> 3. Ensure `.env.example` documents every variable and there are zero secrets in the repo (grep the tree). Add a LICENSE if none.
> 4. Verify a clean-clone path: fresh `git clone` → copy `.env` → `docker-compose up` → `make loadtest` works with no manual fixes. List any manual steps in the README if unavoidable.
> 5. Produce a final `SUMMARY.md`: the headline metric, what each phase demonstrates, and the top 3 talking points for interviews.

### Acceptance criteria
- Green tests, clean lint, no secrets, reproducible from a clean clone, and a crisp headline metric front-and-center.

### How to test
**Claude Code runs this:** `make test` and `make lint` both clean; `make up` + `make loadtest` succeed.

**You verify this:** In a fresh directory, clone, add `.env`, run the quickstart, and confirm you reach a working dashboard and load-test numbers without editing code. Then record the demo using `scripts/demo.md`.

---

## Tips for driving Claude Code across sessions

- **One day per session.** Longer scopes cause it to lose track of the partition invariant and streaming edge cases.
- **Make it read before writing.** Start each day with "read the current repo, summarize what exists, then implement Day N."
- **Guard the invariant.** If a diff ever lets a lookup match across models/system-prompts/params, reject it.
- **Keep secrets out of code.** You paste keys into `.env`; Claude Code should never hardcode or print them.
- **Demand tests each day.** "Show me the failing test first, then make it pass" keeps it honest on the tricky streaming/invalidation logic.
