"""FastAPI application: an OpenAI-compatible caching proxy.

Exposes ``POST /v1/chat/completions`` (byte-compatible with OpenAI, plus
``X-Cache``/``X-Cache-Similarity`` headers) and ``GET /health``. Point any
OpenAI client's ``base_url`` at this server and it works unchanged.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app import metrics
from app.cache.engine import CacheEngine
from app.cache.keys import system_hash as compute_system_hash
from app.cache.policy import parse_ttl_value, resolve_ttl
from app.cache.tuner import near_misses, project, threshold_range
from app.config import settings
from app.models import ChatCompletionRequest
from app.providers import close_all, get_provider
from app.providers.base import ProviderError
from app.proxy import handle_chat_completion, handle_chat_completion_streaming

logger = logging.getLogger("semantic_cache.proxy")

# Set during startup; retrieved via the get_engine dependency (overridable in tests).
_engine: CacheEngine | None = None


def get_engine() -> CacheEngine:
    if _engine is None:  # pragma: no cover - guarded by lifespan
        raise RuntimeError("cache engine not initialized")
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    _engine = CacheEngine()
    try:
        await _engine.connect()
        logger.info("cache engine connected")
    except Exception as exc:  # keep the proxy bootable even if Redis is down
        logger.warning("cache engine failed to connect at startup: %s", exc)
    try:
        yield
    finally:
        try:
            await _engine.close()
        except Exception:
            pass
        await close_all()


app = FastAPI(title="Semantic Cache Proxy", version="0.9.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics_endpoint(engine: CacheEngine = Depends(get_engine)):
    """Expose Prometheus metrics; refresh store-derived gauges on scrape."""
    await metrics.refresh_store_gauges(engine.store)
    return Response(content=metrics.render(), media_type=metrics.CONTENT_TYPE)


def _resolve_request_ttl(req: ChatCompletionRequest, http_request: Request) -> int:
    """Resolve TTL: X-Cache-TTL header > cache_ttl body field > classifier.

    Returns a positive int TTL or ``policy.NO_CACHE``.
    """
    header_override = parse_ttl_value(http_request.headers.get("X-Cache-TTL"))
    body_override = parse_ttl_value((req.model_extra or {}).get("cache_ttl"))
    override = header_override if header_override is not None else body_override
    return resolve_ttl(req.user_prompt(), override)


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    http_request: Request,
    engine: CacheEngine = Depends(get_engine),
):
    try:
        provider = get_provider(req.model)
    except ProviderError as exc:
        content = exc.detail if isinstance(exc.detail, dict) else {"error": exc.detail}
        return JSONResponse(status_code=exc.status_code, content=content)

    ttl = _resolve_request_ttl(req, http_request)

    # Streaming path (SSE). Hit/miss is decided before streaming so we can set
    # the X-Cache header up front.
    if req.stream:
        try:
            status, similarity, generator = await handle_chat_completion_streaming(
                req, engine, provider, ttl_seconds=ttl
            )
        except ProviderError as exc:
            content = exc.detail if isinstance(exc.detail, dict) else {"error": exc.detail}
            return JSONResponse(status_code=exc.status_code, content=content)

        headers = {"X-Cache": status, "Cache-Control": "no-cache"}
        if similarity is not None:
            headers["X-Cache-Similarity"] = f"{similarity:.4f}"
        return StreamingResponse(
            generator, media_type="text/event-stream", headers=headers
        )

    # Non-streaming path.
    try:
        result = await handle_chat_completion(req, engine, provider, ttl_seconds=ttl)
    except ProviderError as exc:
        # Relay the upstream error faithfully; never cached.
        content = exc.detail if isinstance(exc.detail, dict) else {"error": exc.detail}
        return JSONResponse(status_code=exc.status_code, content=content)

    headers = {"X-Cache": result.cache_status}
    if result.similarity is not None:
        headers["X-Cache-Similarity"] = f"{result.similarity:.4f}"
    return JSONResponse(content=result.response, headers=headers)


# --- Admin: cache invalidation (Day 7) ---------------------------------------
#
# All /admin endpoints are guarded by a bearer token (settings.admin_token).
# Intended triggers:
#   * invalidate a system-prompt hash when that feature's prompt changes;
#   * invalidate a model when it is upgraded/retired;
#   * invalidate a tag for a targeted flush of one exact signature;
#   * invalidate a prefix for bulk/manual cleanup.

def require_admin(authorization: str | None = Header(default=None)) -> None:
    """Reject requests lacking a valid ``Authorization: Bearer <admin_token>``."""
    if not settings.admin_token:
        raise HTTPException(status_code=401, detail="admin token not configured")
    expected = f"Bearer {settings.admin_token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="invalid or missing admin token")


class SystemInvalidateBody(BaseModel):
    system: str | None = None
    system_hash: str | None = None


class PrefixInvalidateBody(BaseModel):
    prefix: str


@app.post("/admin/invalidate/tag/{tag}")
async def invalidate_tag(
    tag: str,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    deleted = await engine.store.delete_by_tag(tag)
    return {"scope": "tag", "tag": tag, "deleted": deleted}


@app.delete("/admin/invalidate/model/{model}")
async def invalidate_model(
    model: str,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    deleted = await engine.store.delete_by_model(model)
    return {"scope": "model", "model": model, "deleted": deleted}


@app.post("/admin/invalidate/system")
async def invalidate_system(
    body: SystemInvalidateBody,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    if body.system_hash:
        target = body.system_hash
    elif body.system is not None:
        target = compute_system_hash(body.system)
    else:
        raise HTTPException(
            status_code=422, detail="provide either 'system' or 'system_hash'"
        )
    deleted = await engine.store.delete_by_system(target)
    return {"scope": "system", "system_hash": target, "deleted": deleted}


@app.post("/admin/invalidate/prefix")
async def invalidate_prefix(
    body: PrefixInvalidateBody,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    deleted = await engine.store.delete_by_prefix(body.prefix)
    return {"scope": "prefix", "prefix": body.prefix, "deleted": deleted}


class TuneBody(BaseModel):
    # Provide either an explicit list of thresholds, or a min/max/step range.
    thresholds: list[float] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    # How many recent events to replay (defaults to all retained).
    limit: int | None = None


@app.post("/admin/tune")
async def tune(
    body: TuneBody,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    """Replay recorded lookup events at candidate thresholds (charting-ready)."""
    if body.thresholds:
        candidates = sorted(body.thresholds)
    elif body.min is not None and body.max is not None:
        try:
            candidates = threshold_range(body.min, body.max, body.step or 0.01)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        # Sensible default sweep.
        candidates = threshold_range(0.90, 0.99, 0.01)

    events = await engine.store.get_events(body.limit)
    report = project(events, candidates)
    return report


@app.get("/admin/near-misses")
async def near_misses_endpoint(
    margin: float = 0.03,
    limit: int = 50,
    engine: CacheEngine = Depends(get_engine),
    _: None = Depends(require_admin),
):
    """List lookups that fell just below their threshold (tuning opportunities).

    These near-misses are prime candidates for query normalization (e.g.
    stripping filler words before embedding) — see the README follow-up note.
    """
    events = await engine.store.get_events()
    results = near_misses(events, margin=margin, limit=limit)
    return {"margin": margin, "count": len(results), "near_misses": results}
