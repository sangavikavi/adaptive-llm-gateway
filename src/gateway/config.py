"""Application configuration loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # Google Gemini (Frontier + Fast Fallback Tier)
    gemini_api_key: str = Field(default="")

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _clean_gemini_key(cls, value: str) -> str:
        cleaned = (value or "").strip().strip('"').strip("'")
        if cleaned == "your_gemini_api_key_here":
            return ""
        return cleaned
    gemini_frontier_model: str = Field(default="gemini-3.5-flash")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite")

    # vLLM OpenAI-compatible specialist serving endpoint (Phase 3-4)
    vllm_enabled: bool = Field(default=False)
    vllm_base_url: str = Field(default="http://localhost:8001/v1")
    vllm_model_name: str = Field(default="Qwen/Qwen2.5-3B-Instruct")
    vllm_api_key: str = Field(default="EMPTY")
    vllm_timeout_seconds: float = Field(default=30.0)

    # Router settings
    router_mode: str = Field(default="auto")  # auto | learned | heuristic
    router_model_path: str = Field(default="artifacts/router_model.joblib")
    router_complexity_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # Cache settings
    cache_enabled: bool = Field(default=True)
    redis_url: str = Field(default="redis://localhost:6379/0")
    cache_ttl_seconds: int = Field(default=3600)
    semantic_cache_enabled: bool = Field(default=True)
    semantic_cache_model: str = Field(default="BAAI/bge-small-en-v1.5")
    semantic_cache_threshold: float = Field(default=0.90, ge=0.0, le=1.0)
    semantic_cache_numeric_guard: bool = Field(default=True)

    # Phase 5: Shadow Evaluation & Quality Circuit Breaker
    shadow_eval_enabled: bool = Field(default=False)
    shadow_eval_sample_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    shadow_judge_model: str = Field(default="gemini-3.5-flash-lite")
    cb_window_size: int = Field(default=20, ge=3)
    cb_min_samples: int = Field(default=5, ge=1)
    cb_min_win_rate: float = Field(default=0.80, ge=0.0, le=1.0)
    cb_cooldown_seconds: float = Field(default=120.0, ge=1.0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
