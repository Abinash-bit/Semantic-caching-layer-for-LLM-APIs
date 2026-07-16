"""Application configuration loaded from environment / .env via pydantic-settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings for the semantic cache proxy.

    All values can be overridden via environment variables or a local .env file.
    Secrets must only ever come from the environment/.env, never be committed.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Provider credentials ---
    openai_api_key: str = ""
    anthropic_api_key: str | None = None

    # --- Infrastructure ---
    redis_url: str = "redis://localhost:6379"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_base_url: str = "https://api.anthropic.com"

    # --- Proxy behavior ---
    request_timeout_seconds: float = 60.0

    # --- Admin (Day 7) ---
    # Bearer token guarding /admin endpoints. Empty => all admin calls are 401.
    admin_token: str = ""

    # --- Adaptive thresholds (Day 8) ---
    # Per-request-type similarity thresholds. Higher = stricter (fewer hits).
    threshold_default: float = 0.95
    threshold_classification: float = 0.90  # short, low-variance answers
    threshold_creative: float = 0.98  # near-exact only; creative output varies
    classification_keywords: list[str] = [
        "classify",
        "categorize",
        "category",
        "sentiment",
        "label",
        "is this",
        "yes or no",
        "true or false",
        "spam or not",
        "which of the following",
    ]
    creative_keywords: list[str] = [
        "write a poem",
        "poem",
        "haiku",
        "write a story",
        "story about",
        "write a song",
        "lyrics",
        "brainstorm",
        "imagine",
        "come up with",
        "generate ideas",
        "be creative",
    ]

    # --- Lookup events / tuner (Day 8) ---
    # Max number of recent lookup events retained for replay-based tuning.
    events_max: int = 5000

    # --- Cost model (Day 9) ---
    # Per-1M-token USD prices used to estimate the savings from serving a cache
    # hit instead of calling the provider. Kept in config so the cost math is
    # transparent and adjustable. Matched by longest model-name prefix.
    model_prices: dict[str, dict[str, float]] = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-4": {"input": 30.00, "output": 60.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
        "claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
        "claude-3-5-haiku": {"input": 0.80, "output": 4.00},
        "claude-3-opus": {"input": 15.00, "output": 75.00},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
    }
    # Fallback price for any model not in the table above.
    default_model_price: dict[str, float] = {"input": 0.50, "output": 1.50}

    # --- Embeddings ---
    embedding_model: str = "text-embedding-3-small"

    # --- Cache behavior ---
    cache_index_name: str = "semantic_cache"
    default_similarity_threshold: float = 0.95
    default_ttl_seconds: int = 86400

    # --- TTL policy (Day 6) ---
    # Tiers used by the TTL classifier. Config-driven so they're easy to tune.
    ttl_short_seconds: int = 3600  # 1 hour  — time-sensitive prompts
    ttl_long_seconds: int = 604800  # 7 days — stable, definitional prompts
    # Prompts matching these are never cached (always forwarded fresh).
    no_cache_keywords: list[str] = [
        "real-time",
        "real time",
        "breaking news",
        "live score",
        "current time",
        "time is it",
        "as of now",
    ]
    # Time-sensitive prompts -> short TTL.
    short_ttl_keywords: list[str] = [
        "today",
        "tonight",
        "tomorrow",
        "yesterday",
        "latest",
        "current",
        "currently",
        "right now",
        "this week",
        "this month",
        "this year",
        "news",
        "price of",
        "stock price",
        "weather",
        "score",
        "recent",
        "recently",
        "update",
    ]
    # Stable factual/definitional prompts -> long TTL.
    long_ttl_keywords: list[str] = [
        "what is",
        "what are",
        "who is",
        "who was",
        "define",
        "definition of",
        "explain",
        "how does",
        "how do",
        "history of",
        "difference between",
        "meaning of",
    ]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed only once."""
    return Settings()


# Module-level convenience handle.
settings = get_settings()
