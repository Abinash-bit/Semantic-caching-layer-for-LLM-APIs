# Semantic Cache for LLM APIs

**A drop-in caching proxy that cut LLM API cost by ~65% and P95 latency by ~79%
on a 2,000-request benchmark — 66% cache hit rate, 0 errors — with zero client
code changes.**

Point any OpenAI-compatible client's `base_url` at this proxy and it transparently
serves *semantically* equivalent past responses from a Redis vector store,
falling back to the real provider (OpenAI / Anthropic / Ollama) on a miss.

---

## The problem & the ROI

LLM APIs are slow and metered per token. In real traffic a large share of
prompts are **repeats or paraphrases** of each other (FAQs, retries, templated
agents, popular queries). Paying full price and full latency to regenerate an
answer you already produced is pure waste.

A naive string cache catches only *exact* repeats. This proxy caches on
**meaning**: it embeds each prompt and matches semantically-similar prior
requests, so "What is Python?", "what is python??", and "What's Python?" all
resolve to one cached answer.

**Measured on a reproducible 2,000-request load test (**`gpt-4o-mini`**, mix of 40%
repeats / 30% paraphrases / 30% unique):**


| Metric                                  | Result                                         |
| --------------------------------------- | ---------------------------------------------- |
| Overall cache hit rate                  | **66.3%** (1,327 / 2,000)                      |
| Errors                                  | **0**                                          |
| P50 latency — cached vs uncached        | **379 ms vs 1,944 ms** (**5.1× faster**, −80%) |
| P95 latency — cached vs uncached        | **578 ms vs 2,788 ms** (**4.8× faster**, −79%) |
| P99 latency — cached vs uncached        | **995 ms vs 3,419 ms** (**3.4× faster**)       |
| Paraphrase capture rate                 | **90.2%** (semantic hits on reworded prompts)  |
| False-positive rate on distinct prompts | **0.33%** (at threshold 0.95)                  |
| API cost saved during the run           | **$0.0316** across 1,327 avoided calls         |


> Numbers are produced by `scripts/loadtest.py` and stored verbatim in
> `loadtest_results.json`. Re-run with `python scripts/loadtest.py --n 2000`.

Cached hits still cost one embedding round-trip (~0.3 s / ~$0.00002), which is
why hit latency isn't zero — but it's ~5× faster and ~99% cheaper than a full
completion.

---



## Quickstart (Docker)

Bring up the whole stack — proxy, Redis Stack, Prometheus, and Grafana — with
one command:

```bash
cp .env.example .env        # then edit .env and add your OPENAI_API_KEY
docker compose up --build
```

Then:

- Proxy:      [http://localhost:8000/health](http://localhost:8000/health)  →  `{"status":"ok"}`
- Metrics:    [http://localhost:8000/metrics](http://localhost:8000/metrics)
- Prometheus: [http://localhost:9090](http://localhost:9090)  (Status → Targets shows the proxy **UP**)
- Grafana:    [http://localhost:3000](http://localhost:3000)  (`admin` / `admin`) → the **Semantic Cache**
dashboard is auto-provisioned, no manual setup.

Send a request and watch the dashboard move:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"What is Python?"}]}'
```

Point any OpenAI client at `base_url="http://localhost:8000/v1"` and it works
unchanged. Optional local models via Ollama: `docker compose --profile ollama up`.

---



## Architecture

```mermaid
flowchart LR
    C[Client<br/>OpenAI SDK] -->|POST /v1/chat/completions| P[FastAPI proxy]
    P -->|embed prompt| E[OpenAI embeddings<br/>text-embedding-3-small]
    P -->|KNN search in partition| R[(Redis Stack<br/>RedisVL vector index)]
    R -->|hit ≥ threshold| P
    P -->|miss| U[Provider<br/>OpenAI / Anthropic / Ollama]
    U -->|save response + TTL| R
    P -->|response + X-Cache: HIT/MISS| C
    P -.->|/metrics| PR[Prometheus] --> G[Grafana]
```



Request lifecycle: **embed → tag-filtered KNN search → serve on hit / forward +
save on miss.** Only complete, successful (`finish_reason`) responses are cached;
errors and partial streams never are.

Inside compose, services reach each other by name (`redis`, `proxy`,
`prometheus`); the proxy's `REDIS_URL` is set to `redis://redis:6379`, overriding
the `localhost` default used for local dev.

---



## How it works



### The partition invariant (correctness guardrail)

A cached response is **only ever served to a request with the same signature**:

```
(provider+model, system-prompt hash, temperature, max_tokens)
```

These fields are hashed into a `tag`, and **every** vector search is filtered by
that tag. Cross-partition matches are structurally impossible — there is no code
path that queries vectors without the tag filter. This means a different model,
a changed system prompt, or a different temperature can never be served a stale
answer from another configuration.

Only the **user-facing prompt** is embedded (system/assistant turns are excluded
so phrasing of instructions doesn't dilute the semantic signal).

### Adaptive similarity thresholds

Different request types tolerate different amounts of paraphrase before a cached
answer stops being "correct enough". Thresholds are config-driven:


| Request type     | Threshold | Rationale                                      |
| ---------------- | --------- | ---------------------------------------------- |
| `classification` | **0.90**  | short, low-variance answers → safe to be loose |
| `default`        | **0.95**  | general-purpose middle ground                  |
| `creative`       | **0.98**  | output varies → serve near-exact matches only  |




### TTL policy

TTLs are assigned automatically by a keyword classifier (time-sensitive →
short/`NO_CACHE`; definitional → long), overridable per request via the
`X-Cache-TTL` header, and enforced by Redis key expiry.

---



## The tuning tradeoff: hit rate vs correctness

Lowering the threshold raises the hit rate (more cost/latency saved) but risks
serving a *wrong* answer to a subtly different prompt. The load test quantifies
both sides at the default **0.95**:

- **Recall:** 90.2% of genuine paraphrases were correctly served from cache.
- **Precision cost:** only **0.33%** of genuinely-distinct prompts matched
anything (false positives).

To pick a threshold from **your** traffic instead of guessing:

- `POST /admin/tune` replays recorded lookups (`cache:events`) at a range of
thresholds and reports projected hit rate + which decisions would flip.
- `GET /admin/near-misses` lists lookups that fell *just* below threshold —
prime candidates for query normalization (see next steps).

---



## Cache invalidation strategy

All `/admin/*` endpoints require `Authorization: Bearer <ADMIN_TOKEN>`.


| Endpoint                                         | Trigger                           |
| ------------------------------------------------ | --------------------------------- |
| `POST /admin/invalidate/model/{model}`           | a model is upgraded/retired       |
| `POST /admin/invalidate/system` (prompt or hash) | a feature's system prompt changes |
| `POST /admin/invalidate/tag/{tag}`               | flush one exact signature         |
| `POST /admin/invalidate/prefix`                  | bulk/manual cleanup               |


Plus passive expiry: every entry carries a Redis TTL, so time-sensitive answers
age out automatically.

---



## What this would save in production

Extrapolating the measured **66% hit rate** to production volume, assuming an
average request of ~500 input + ~300 output tokens and **10M requests/month**.
Savings = avoided completion cost on the 6.6M hits (embedding overhead on all
10M requests is ~$20/mo and already netted out).


| Model               | Cost / request | Monthly cost **without** cache | **With** cache (~66% hit) | Monthly savings |
| ------------------- | -------------- | ------------------------------ | ------------------------- | --------------- |
| `gpt-4o-mini`       | $0.000255      | $2,550                         | ~$890                     | **~$1,660**     |
| `gpt-4o`            | $0.00425       | $42,500                        | ~$14,500                  | **~$28,000**    |
| `claude-3-5-sonnet` | $0.006         | $60,000                        | ~$20,400                  | **~$39,600**    |


Prices come from the transparent per-model table in `app/config.py`
(`MODEL_PRICES`), so the math is auditable and easy to update. The same table
powers the live `cache_cost_savings_usd_total` metric.

---



## Demo

See `[scripts/demo.md](scripts/demo.md)` for a step-by-step runbook: a fresh
query hitting the LLM (slow) → the same query served instantly from cache → a
paraphrase also served from cache → the Grafana cost-savings panel ticking up.

---



## Limitations & next steps

- **Query normalization.** Filler/politeness wording ("Could you please tell
me…") can drop a paraphrase just below threshold (see `/admin/near-misses`). A
light normalization pass (lowercase, trim, strip filler tokens) before
embedding would convert many near-misses into hits without lowering the global
threshold.
- **Near-miss-driven tuning.** Feed the near-miss stream back into `/admin/tune`
to set per-request-type thresholds from real data on a schedule.
- **Per-tenant caching.** Add a tenant id to the partition tag to isolate caches
per customer (and enable per-tenant invalidation and cost attribution).
- **Embedding cache.** Cache embeddings of frequently-seen prompts to shave the
~0.3 s embedding round-trip off cache hits.
- **Single-flight.** Coalesce concurrent identical misses so a burst of the same
new prompt triggers one upstream call instead of many.

---



## Clean-clone path

From an empty directory:

```bash
git clone <this-repo> semantic-caching && cd semantic-caching
cp .env.example .env          # then set OPENAI_API_KEY (and optionally ADMIN_TOKEN)
make up                       # docker compose up --build -d
# wait ~30s for proxy health, then:
curl -s http://localhost:8000/health
make loadtest                 # python scripts/loadtest.py --n 2000
# open http://localhost:3000 (admin/admin) → Semantic Cache dashboard
make down
```

**Manual steps that are unavoidable:**

1. Paste a real `OPENAI_API_KEY` into `.env` (never commit it).
2. Have Docker Desktop running before `make up`.
3. On Windows without GNU Make, run the underlying commands from the `Makefile`
  (`docker compose up --build -d`, `pytest -q`, `ruff check …`,
   `python scripts/loadtest.py …`).

Local (non-Docker) development also needs a Redis Stack on `REDIS_URL`
(default `redis://localhost:6379`) for store/engine tests.

## Development

```bash
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
make test                     # or: pytest -q
make lint                     # or: ruff check app tests scripts
```


| Make target     | What it does                                       |
| --------------- | -------------------------------------------------- |
| `make up`       | Build & start proxy + redis + prometheus + grafana |
| `make down`     | Stop the stack                                     |
| `make test`     | Run the pytest suite                               |
| `make lint`     | Ruff lint                                          |
| `make loadtest` | Run `scripts/loadtest.py` (`N=2000` by default)    |


Key modules: `app/proxy.py` (lifecycle), `app/cache/engine.py` (lookup/save), `app/cache/store.py` (RedisVL), `app/cache/policy.py` (TTL + thresholds), `app/cache/tuner.py (threshold replay + near-misses), app/providers/ (OpenAI/Anthropic/Ollama), app/metrics.py (Prometheus).`