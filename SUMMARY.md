# Project Summary — Semantic Cache for LLM APIs

## Headline

**A drop-in caching proxy that cut LLM API cost by ~65% and P95 latency by ~79%
on a 2,000-request benchmark — 66% semantic hit rate, 0 errors — with zero
client code changes.**

Measured (`gpt-4o-mini`, 40% repeats / 30% paraphrases / 30% unique):

| Metric | Cached | Uncached | Delta |
|---|---|---|---|
| P50 latency | 379 ms | 1,944 ms | **5.1× faster** |
| P95 latency | 578 ms | 2,788 ms | **4.8× faster** |
| Hit rate | 66.3% overall | — | 90% on paraphrases, 0.33% false positives |

Full numbers in `loadtest_results.json`.

## What each phase demonstrates

**Phase 1 — Core engine (Days 1–3).** Embedding client (OpenAI
`text-embedding-3-small`, L2-normalized for cosine == dot product), a RedisVL
vector store with an idempotent search index, and a cache engine that ties them
together. *Demonstrates:* vector search fundamentals and the partition invariant
— matches are confined to one `(provider+model, system-prompt, temperature,
max_tokens)` signature, so a lookup can never cross configurations.

**Phase 2 — The proxy (Days 4–5).** An OpenAI-compatible FastAPI proxy
(`/v1/chat/completions`) with `X-Cache` headers, provider routing
(OpenAI/Anthropic/Ollama translated to one contract), and full streaming: misses
buffer-then-cache only on a clean finish; hits replay instantly as SSE.
*Demonstrates:* real drop-in integration and the hard streaming edge cases
(never cache a partial stream).

**Phase 3 — Cache policy (Days 6–8).** TTL classifier (time-sensitive → short /
`NO_CACHE`, definitional → long), admin invalidation by
model/system/tag/prefix, adaptive per-request-type thresholds, and a threshold
**tuner** that replays recorded lookups to project hit rate vs correctness.
*Demonstrates:* production cache hygiene and data-driven tuning.

**Phase 4 — Observability (Days 9–11).** Prometheus metrics (hit/miss, latency
by result, cost savings from a transparent price table, similarity histogram),
an auto-provisioned Grafana dashboard, and a one-command `docker compose` stack
(proxy + redis + prometheus + grafana + optional ollama). *Demonstrates:*
operability and a compelling live cost-savings view.

**Phase 5 — Proof & polish (Days 12–14).** A reproducible async load-test
harness producing the headline numbers, a business-case README with a
production savings projection, near-miss analysis for tuning, and final polish
(ruff-clean, MIT-licensed, no secrets, clean-clone reproducible). *Demonstrates:*
the ability to prove impact with real numbers and ship a portfolio-grade repo.

## Top 3 interview talking points

1. **Semantic, not string, caching — with a correctness guardrail.** It matches
   paraphrases (90% capture) via embeddings, but the partition invariant makes
   cross-config matches structurally impossible, and the measured false-positive
   rate on genuinely-distinct prompts was just 0.33% at threshold 0.95.

2. **The hit-rate vs correctness tradeoff is measured, not guessed.** Adaptive
   thresholds per request type, a `/admin/tune` endpoint that replays real
   traffic to project hit rate at each threshold, and a near-miss analyzer that
   pinpoints where query normalization would recover more hits.

3. **End-to-end proof of ROI.** A 2,000-request benchmark shows ~5× faster P50
   and ~65% cost reduction, wired to live Prometheus/Grafana cost-savings, and
   projected to **tens of thousands of dollars/month** at production volume on
   frontier models — all from an auditable per-model price table.

## Known limitations / next steps

Query normalization (strip filler before embedding), near-miss-driven auto
tuning, per-tenant partitions, an embedding cache to speed hits, and
single-flight coalescing of concurrent identical misses.
