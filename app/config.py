from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RG_", extra="ignore")

    # Postgres in docker-compose; tests override with SQLite.
    database_url: str = "postgresql+psycopg://refundguard:refundguard@localhost:5432/refundguard"


settings = Settings()
