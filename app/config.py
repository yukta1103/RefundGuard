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


settings = Settings()
