# Semantic Cache — Demo Runbook

A ~5-minute live demo showing cost + latency savings. Each step is copy-paste.
The story: **fresh query is slow (hits the LLM) → same query is instant (cache)
→ a paraphrase is also instant (semantic match) → Grafana shows money saved.**

## 0. Start the stack

```bash
cp .env.example .env          # add your OPENAI_API_KEY
docker compose up --build -d
```

Wait until healthy, then confirm:

```bash
curl -s http://localhost:8000/health          # {"status":"ok"}
```

Open in a browser (keep these visible during the demo):
- Grafana dashboard: http://localhost:3000  (`admin` / `admin`) → **Semantic Cache**
- Prometheus targets: http://localhost:9090/targets  (proxy should be **UP**)

> Tip: a timing helper. On macOS/Linux `curl` supports `-w`; on Windows use
> `curl.exe` and substitute `/dev/null` → `NUL`, `/tmp/q.json` → `%TEMP%\q.json`,
> and create the body file with a text editor instead of the heredoc below.
> We print the total time and the `X-Cache` header for each call.

```bash
# reusable body
cat > /tmp/q.json <<'EOF'
{"model":"gpt-4o-mini","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":40}
EOF
```

## 1. Fresh query — hits the real LLM (slow)

```bash
curl -s -o /dev/null -w "cache=%{header_json}\n total=%{time_total}s\n" \
  -D - http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" --data @/tmp/q.json | grep -i -E "x-cache|time_total"
```

Expect **`X-Cache: MISS`** and a total time on the order of **1–2 s** (a real
provider round-trip). Point out: this is what every request costs today.

## 2. Same query again — served from cache (instant)

Run the *exact same command* again:

```bash
curl -s -D - -o /dev/null http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" --data @/tmp/q.json | grep -i "x-cache"
```

Expect **`X-Cache: HIT`**, `X-Cache-Similarity: 1.0000`, and a total time around
**0.3–0.5 s** — roughly **5× faster**, and no tokens billed to the provider.

## 3. A *paraphrase* — also served from cache (the wow moment)

Different wording, same meaning — a plain string cache would miss this:

```bash
curl -s -D - -o /dev/null http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"whats the capital of france"}],"temperature":0,"max_tokens":40}' \
  | grep -i "x-cache"
```

Expect **`X-Cache: HIT`** with a high (but < 1.0) similarity — the cache matched
on *meaning*, not exact text.

## 4. Watch cost savings accumulate (Grafana)

Generate a burst of realistic traffic and watch the dashboard move:

```bash
python scripts/loadtest.py --n 300 --concurrency 12
```

On the **Semantic Cache** dashboard, point out:
- **Cumulative Cost Savings** (headline stat) ticking up in real time.
- **Cache Hit Rate** gauge climbing as the cache warms.
- **Latency P50/P95/P99 — Cached vs Uncached** showing the cached line far below
  the uncached line.
- **Cache Size** growing as new (miss) prompts are stored.

## 5. Talking points while it runs

- **Correctness guardrail:** matches are confined to one partition
  `(model, system-prompt, temperature, max_tokens)` — never across configs.
- **Tunable:** `POST /admin/tune` replays real traffic to pick a threshold;
  `GET /admin/near-misses` shows what a small tweak would recover.
- **Operable:** `/admin/invalidate/*` clears a model/system-prompt/tag on demand
  (e.g. after a model upgrade). TTLs expire time-sensitive answers automatically.

## 6. Tear down

```bash
docker compose down
```
