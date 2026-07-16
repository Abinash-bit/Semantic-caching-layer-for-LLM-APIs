"""Threshold tuner: replay recorded lookup events at candidate thresholds.

Pure functions over a list of lookup events (each with a best-neighbour
``similarity`` and the ``hit`` decision actually taken). For each candidate
threshold we project what the hit rate *would* have been and which decisions
would flip — the core evidence for choosing a similarity threshold.
"""

from __future__ import annotations

from typing import Any


def threshold_range(min_t: float, max_t: float, step: float) -> list[float]:
    """Inclusive range of thresholds from ``min_t`` to ``max_t`` by ``step``.

    Uses integer scaling to avoid floating-point drift (e.g. 0.90, 0.91, ...).
    """
    if step <= 0:
        raise ValueError("step must be positive")
    if max_t < min_t:
        raise ValueError("max must be >= min")

    scale = 1_000_000
    lo = round(min_t * scale)
    hi = round(max_t * scale)
    st = round(step * scale)
    values: list[float] = []
    v = lo
    while v <= hi:
        values.append(round(v / scale, 6))
        v += st
    return values


def near_misses(
    events: list[dict[str, Any]],
    margin: float = 0.03,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Lookups that missed but fell *just* below their threshold.

    A near-miss is a recorded miss whose best-neighbour similarity is within
    ``margin`` of the threshold used (i.e. ``0 < threshold - similarity <=
    margin``). These are the highest-value tuning/normalization opportunities:
    a small threshold drop, or stripping filler words before embedding, would
    likely convert them into hits. Sorted closest-first.
    """
    out: list[dict[str, Any]] = []
    for e in events:
        if e.get("hit"):
            continue
        sim = e.get("similarity")
        thr = e.get("threshold")
        if sim is None or thr is None:
            continue
        gap = round(float(thr) - float(sim), 9)
        if 0 < gap <= margin:
            out.append(
                {
                    "prompt": e.get("prompt"),
                    "similarity": round(float(sim), 6),
                    "threshold": round(float(thr), 6),
                    "gap": round(gap, 6),
                    "model": e.get("model"),
                    "request_type": e.get("request_type"),
                    "tag": e.get("tag"),
                    "ts": e.get("ts"),
                }
            )
    out.sort(key=lambda r: r["gap"])
    if limit is not None:
        out = out[:limit]
    return out


def project(events: list[dict[str, Any]], thresholds: list[float]) -> dict[str, Any]:
    """Project hit rate + flips for each candidate threshold.

    For each threshold ``t`` an event is a *projected hit* when its recorded
    best-neighbour ``similarity`` is not ``None`` and ``>= t``. We compare that
    to the ``hit`` decision recorded at lookup time to count flips.
    """
    total = len(events)
    results: list[dict[str, Any]] = []

    for t in thresholds:
        projected_hits = 0
        flipped_to_hit_sims: list[float] = []
        flipped_to_miss = 0

        for e in events:
            sim = e.get("similarity")
            recorded_hit = bool(e.get("hit"))
            projected_hit = sim is not None and sim >= t

            if projected_hit:
                projected_hits += 1
            if projected_hit and not recorded_hit:
                flipped_to_hit_sims.append(round(float(sim), 6))
            elif recorded_hit and not projected_hit:
                flipped_to_miss += 1

        results.append(
            {
                "threshold": round(t, 6),
                "projected_hits": projected_hits,
                "projected_hit_rate": (projected_hits / total) if total else 0.0,
                "flipped_to_hit": len(flipped_to_hit_sims),
                "flipped_to_miss": flipped_to_miss,
                "flipped_hit_similarities": sorted(flipped_to_hit_sims),
            }
        )

    return {"total_events": total, "results": results}
