"""Load test harness for the semantic cache proxy.

Sends a reproducible mix of requests through the proxy and reports the headline
numbers: hit-rate convergence over time, latency percentiles (cached vs
uncached), estimated cost saved, and cache size.

Request mix (configurable ratios, default):
  * ~40% exact repeats   — same canonical question, hit after first occurrence
  * ~30% paraphrases     — surface variants of a canonical (semantic hits)
  * ~30% unique          — distinct one-off prompts (always miss)

Runs are isolated from each other by embedding a run id into the system prompt,
so the partition tag is unique per run — repeatable numbers without wiping the
cache between runs. Use a fixed --run-id (and --seed) for byte-reproducible runs.

Usage:
    python scripts/loadtest.py --n 2000 --concurrency 16
    python scripts/loadtest.py --n 50            # quick dry run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import uuid
from typing import Any

import httpx

TOPICS = [
    "Python", "photosynthesis", "gravity", "the internet", "machine learning",
    "the water cycle", "inflation", "DNA", "black holes", "the stock market",
    "electricity", "vaccines", "climate change", "quantum computing", "the brain",
    "evolution", "the French Revolution", "recursion", "TCP/IP", "compound interest",
    "the immune system", "blockchain", "photosensitivity", "supply and demand",
    "the speed of light",
]


def canonical(topic: str) -> str:
    return f"What is {topic}?"


# Surface-level paraphrases that stay semantically identical to the canonical
# (casing / punctuation / contraction / mild rewording). These exercise the
# cache's ability to match non-identical strings via embeddings.
PARAPHRASE_TRANSFORMS = [
    lambda q: q.lower(),
    lambda q: q.rstrip("?") + "??",
    lambda q: q.replace("What is", "What's"),
    lambda q: q.replace("What is ", "What exactly is "),
    lambda q: q.rstrip("?") + " exactly?",
]

# Distinct nouns used to build genuinely different "unique" prompts. Random
# noun *pairs* embed far apart, so uniques reliably miss (unlike a numbered
# template, whose embedding barely moves between items).
NOUN_BANK = [
    "gravity", "music", "the ocean", "coffee", "volcanoes", "democracy", "jazz",
    "the moon", "bacteria", "origami", "chess", "glaciers", "poetry", "railways",
    "spiders", "the desert", "encryption", "vinegar", "telescopes", "honeybees",
    "avalanches", "calligraphy", "the tundra", "sonar", "wildfires", "ceramics",
    "monsoons", "typography", "coral reefs", "the aurora", "fermentation",
    "lighthouses", "tectonics", "harmonicas", "mangroves", "cartography",
    "thunderstorms", "acupuncture", "windmills", "the savanna", "meteorites",
    "beekeeping", "submarines", "hieroglyphs", "the rainforest", "geysers",
    "falconry", "quicksand", "auroras", "blacksmithing", "the stratosphere",
    "kimonos", "permafrost", "sundials", "the cosmos", "botany", "espresso",
    "marble", "kites", "the equator", "seismology", "puppetry", "moss",
    "the arctic", "trombones", "eclipses", "papyrus", "whirlpools", "lanterns",
    "the prairie", "obsidian", "hummingbirds", "sailboats", "cinnamon",
    "the fjords", "mosaics", "comets", "bamboo", "the delta", "waterfalls",
]


def build_plan(n: int, ratios: tuple[float, float, float], rng: random.Random) -> list[dict[str, str]]:
    """Build the request plan: a shuffled list of {type, prompt} dicts."""
    n_repeat = round(n * ratios[0])
    n_para = round(n * ratios[1])
    n_unique = n - n_repeat - n_para

    # A subset of "hot" topics so repeats/paraphrases collide and warm the cache.
    hot = TOPICS[: max(8, len(TOPICS) // 2)]

    plan: list[dict[str, str]] = []
    for _ in range(n_repeat):
        topic = rng.choice(hot)
        plan.append({"type": "repeat", "prompt": canonical(topic)})
    for _ in range(n_para):
        topic = rng.choice(hot)
        transform = rng.choice(PARAPHRASE_TRANSFORMS)
        plan.append({"type": "paraphrase", "prompt": transform(canonical(topic))})

    used_pairs: set[tuple[str, str]] = set()
    for _ in range(n_unique):
        plan.append({"type": "unique", "prompt": _unique_prompt(rng, used_pairs)})

    rng.shuffle(plan)
    return plan


def _unique_prompt(rng: random.Random, used: set[tuple[str, str]]) -> str:
    """A semantically-distinct one-off prompt built from a random noun pair."""
    for _ in range(100):
        a, b = rng.sample(NOUN_BANK, 2)
        key = tuple(sorted((a, b)))
        if key not in used:
            used.add(key)
            return f"Explain the relationship between {a} and {b}."
    # Exhausted distinct pairs (huge n); fall back to a nonce-tagged prompt.
    return f"Explain the relationship between {rng.choice(NOUN_BANK)} and {uuid.uuid4().hex[:6]}."


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_latency(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "p50_ms": round((pct(values, 0.50) or 0) * 1000, 2),
        "p95_ms": round((pct(values, 0.95) or 0) * 1000, 2),
        "p99_ms": round((pct(values, 0.99) or 0) * 1000, 2),
        "min_ms": round((min(values) if values else 0) * 1000, 2),
        "max_ms": round((max(values) if values else 0) * 1000, 2),
    }


def parse_metric(text: str, name: str) -> float:
    """Read a label-less Prometheus gauge/counter value by name."""
    prefix = name + " "
    for line in text.splitlines():
        if line.startswith(prefix):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                return 0.0
    return 0.0


async def read_metrics(client: httpx.AsyncClient, base: str) -> dict[str, float]:
    try:
        r = await client.get(f"{base}/metrics")
        text = r.text
        return {
            "cost_savings_usd": parse_metric(text, "cache_cost_savings_usd_total"),
            "cache_size": parse_metric(text, "cache_size"),
        }
    except Exception:
        return {"cost_savings_usd": 0.0, "cache_size": 0.0}


async def worker(
    idx: int,
    item: dict[str, str],
    client: httpx.AsyncClient,
    base: str,
    sem: asyncio.Semaphore,
    model: str,
    system: str,
    max_tokens: int,
    results: list[dict[str, Any]],
) -> None:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": item["prompt"]},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    async with sem:
        start = time.perf_counter()
        cache = "ERROR"
        status = 0
        try:
            r = await client.post(f"{base}/v1/chat/completions", json=body)
            status = r.status_code
            if status == 200:
                cache = r.headers.get("X-Cache", "?")
        except Exception:
            cache = "ERROR"
        latency = time.perf_counter() - start
    results.append(
        {"order": idx, "type": item["type"], "cache": cache, "status": status, "latency": latency}
    )


def convergence_curve(results: list[dict[str, Any]], buckets: int = 20) -> list[dict[str, Any]]:
    """Cumulative + per-bucket hit rate over submission order."""
    ordered = sorted(results, key=lambda r: r["order"])
    n = len(ordered)
    size = max(1, n // buckets)
    curve = []
    cum_hits = cum_total = 0
    for b in range(0, n, size):
        chunk = ordered[b : b + size]
        hits = sum(1 for r in chunk if r["cache"] == "HIT")
        total = sum(1 for r in chunk if r["cache"] in ("HIT", "MISS"))
        cum_hits += hits
        cum_total += total
        curve.append(
            {
                "through_request": min(b + size, n),
                "bucket_hit_rate": round(hits / total, 4) if total else 0.0,
                "cumulative_hit_rate": round(cum_hits / cum_total, 4) if cum_total else 0.0,
            }
        )
    return curve


async def run(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    run_id = args.run_id or uuid.uuid4().hex[:8]
    system = f"You are a concise assistant. [loadtest run:{run_id}]"
    plan = build_plan(args.n, (args.repeat, args.paraphrase, args.unique), rng)

    results: list[dict[str, Any]] = []
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency)

    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        before = await read_metrics(client, args.url)
        wall_start = time.perf_counter()
        tasks = [
            worker(i, item, client, args.url, sem, args.model, system, args.max_tokens, results)
            for i, item in enumerate(plan)
        ]
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - wall_start
        after = await read_metrics(client, args.url)

    hits = [r for r in results if r["cache"] == "HIT"]
    misses = [r for r in results if r["cache"] == "MISS"]
    errors = [r for r in results if r["cache"] == "ERROR" or r["status"] != 200]
    decided = len(hits) + len(misses)

    report = {
        "config": {
            "url": args.url,
            "n": args.n,
            "concurrency": args.concurrency,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "ratios": {"repeat": args.repeat, "paraphrase": args.paraphrase, "unique": args.unique},
            "seed": args.seed,
            "run_id": run_id,
        },
        "totals": {
            "requests": len(results),
            "hits": len(hits),
            "misses": len(misses),
            "errors": len(errors),
            "hit_rate": round(len(hits) / decided, 4) if decided else 0.0,
            "wall_seconds": round(wall, 2),
            "throughput_rps": round(len(results) / wall, 1) if wall else 0.0,
        },
        "hit_rate_by_type": {
            t: _rate_for_type(results, t) for t in ("repeat", "paraphrase", "unique")
        },
        "latency": {
            "cached_hit": summarize_latency([r["latency"] for r in hits]),
            "uncached_miss": summarize_latency([r["latency"] for r in misses]),
        },
        "cost": {
            "savings_usd_this_run": round(after["cost_savings_usd"] - before["cost_savings_usd"], 6),
            "savings_usd_total": round(after["cost_savings_usd"], 6),
        },
        "cache_size": {
            "before": int(before["cache_size"]),
            "after": int(after["cache_size"]),
            "added_this_run": int(after["cache_size"] - before["cache_size"]),
        },
        "hit_rate_convergence": convergence_curve(results),
    }
    return report


def _rate_for_type(results: list[dict[str, Any]], t: str) -> dict[str, Any]:
    subset = [r for r in results if r["type"] == t]
    decided = [r for r in subset if r["cache"] in ("HIT", "MISS")]
    hits = [r for r in decided if r["cache"] == "HIT"]
    return {
        "requests": len(subset),
        "hit_rate": round(len(hits) / len(decided), 4) if decided else 0.0,
    }


def print_summary(report: dict[str, Any]) -> None:
    t = report["totals"]
    lat = report["latency"]
    print("\n================ Load Test Summary ================")
    print(f"  requests={t['requests']}  hits={t['hits']}  misses={t['misses']}  errors={t['errors']}")
    print(f"  overall hit rate : {t['hit_rate'] * 100:.1f}%")
    print(f"  wall time        : {t['wall_seconds']}s  ({t['throughput_rps']} req/s)")
    print("  hit rate by type :", {k: f"{v['hit_rate']*100:.0f}%" for k, v in report["hit_rate_by_type"].items()})
    print("  --- latency (cached HIT vs uncached MISS) ---")
    print(f"    cached  p50/p95/p99 ms: {lat['cached_hit']['p50_ms']} / {lat['cached_hit']['p95_ms']} / {lat['cached_hit']['p99_ms']}")
    print(f"    uncached p50/p95/p99 ms: {lat['uncached_miss']['p50_ms']} / {lat['uncached_miss']['p95_ms']} / {lat['uncached_miss']['p99_ms']}")
    ch, um = lat["cached_hit"]["p95_ms"], lat["uncached_miss"]["p95_ms"]
    if ch and um:
        print(f"    p95 speedup         : {um / ch:.1f}x faster on cache hits")
    print("  --- cost & size ---")
    print(f"    cost saved this run : ${report['cost']['savings_usd_this_run']:.6f}")
    print(f"    cache size (end)    : {report['cache_size']['after']} entries (+{report['cache_size']['added_this_run']})")
    conv = report["hit_rate_convergence"]
    if conv:
        print(f"    hit rate converged  : {conv[0]['cumulative_hit_rate']*100:.0f}% -> {conv[-1]['cumulative_hit_rate']*100:.0f}% (cumulative)")
    print("===================================================\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic cache load test")
    p.add_argument("--url", default="http://localhost:8000", help="proxy base URL")
    p.add_argument("--n", type=int, default=2000, help="number of requests")
    p.add_argument("--concurrency", type=int, default=16, help="max in-flight requests")
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--max-tokens", type=int, default=32, dest="max_tokens")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--run-id", default=None, help="fixed run id (isolates the run's partition)")
    p.add_argument("--repeat", type=float, default=0.40)
    p.add_argument("--paraphrase", type=float, default=0.30)
    p.add_argument("--unique", type=float, default=0.30)
    p.add_argument("--out", default="loadtest_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = asyncio.run(run(args))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print_summary(report)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
