import os

# Must be set before app modules import settings / build the global engine.
os.environ.setdefault("RG_DATABASE_URL", "sqlite://")

from datetime import UTC, datetime  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base, get_session
from app.main import create_app
from app.seed import seed

FIXED_NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


@pytest.fixture
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    TestSession = sessionmaker(bind=engine, expire_on_commit=False)
    with TestSession() as s:
        seed(s, now=FIXED_NOW)

    app = create_app()
    app.state.clock = lambda: FIXED_NOW

    def override():
        with TestSession() as s:
            yield s

    app.dependency_overrides[get_session] = override
    # Don't use the lifespan (it would touch the real DATABASE_URL).
    yield TestClient(app)
