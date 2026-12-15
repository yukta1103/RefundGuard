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


# ---------- agent fixtures (scripted LLM, no Ollama) ----------


@pytest.fixture
def Session():
    """A seeded in-memory database, as a sessionmaker."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    S = sessionmaker(bind=engine, expire_on_commit=False)
    with S() as s:
        seed(s, now=FIXED_NOW)
    return S


@pytest.fixture
def make_agent(Session):
    """make_agent([steps...], **AgentConfig overrides) -> (RefundAgent, ScriptedLLM)."""
    from app.agent.graph import AgentConfig
    from app.agent.llm import ScriptedLLM
    from app.agent.runner import RefundAgent
    from app.agent.tools import AgentTools

    def make(steps, **cfg):
        llm = ScriptedLLM(steps)
        agent = RefundAgent(llm, AgentTools(Session, clock=lambda: FIXED_NOW), AgentConfig(**cfg))
        return agent, llm

    return make
