from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RG_", extra="ignore")

    # Postgres in docker-compose; tests override with SQLite.
    database_url: str = "postgresql+psycopg://refundguard:refundguard@localhost:5432/refundguard"

    # Payment provider: "simulated" (default, no account needed) or "stripe" (stub, not implemented).
    payment_provider: str = "simulated"
    stripe_api_key: str | None = None

    # Failure injection for the simulated provider. All off by default.
    sim_timeout_rate: float = 0.0
    sim_timeout_after_commit_rate: float = 0.0
    sim_server_error_rate: float = 0.0
    sim_decline_rate: float = 0.0
    sim_latency_ms_max: int = 0
    sim_seed: int | None = None

    # Agent LLM: a local model served by Ollama. Swap models with RG_LLM_MODEL.
    llm_model: str = "qwen3:8b"
    ollama_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    llm_num_ctx: int = 8192
    llm_reasoning: bool | None = None  # thinking mode for models that have one; None = model default

    # Agent caps
    agent_max_steps_per_turn: int = 8
    agent_max_tool_errors_per_turn: int = 3
    agent_max_turns_per_conversation: int = 20

    # JSONL conversation traces (one file per conversation)
    traces_dir: str = "traces"


settings = Settings()
