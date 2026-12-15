"""/chat endpoint, JSONL traces, Ollama check and CLI, all with a scripted LLM."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent import cli
from app.agent.factory import build_agent
from app.agent.llm import ScriptedLLM, call, check_ollama, say
from app.agent.tracing import JsonlTracer
from app.db import Base, get_session
from app.main import create_app
from app.seed import seed
from tests.conftest import FIXED_NOW


@pytest.fixture
def Session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    S = sessionmaker(bind=engine, expire_on_commit=False)
    with S() as s:
        seed(s, now=FIXED_NOW)
    return S


@pytest.fixture
def chat_client(Session, tmp_path):
    def make(steps):
        app = create_app()
        app.state.clock = lambda: FIXED_NOW

        def override():
            with Session() as s:
                yield s

        app.dependency_overrides[get_session] = override
        app.state.agent = build_agent(
            Session, clock=lambda: FIXED_NOW, llm=ScriptedLLM(steps), model_name="scripted", traces_dir=tmp_path
        )
        return TestClient(app)

    return make


def read_trace(tmp_path, conversation_id) -> list[dict]:
    return [json.loads(l) for l in (tmp_path / f"{conversation_id}.jsonl").read_text("utf-8").splitlines()]


# ---------- /chat ----------


def test_chat_starts_and_continues_a_conversation(chat_client, tmp_path):
    client = chat_client(
        [
            say("What's the email on your account?"),
            call("lookup_customer", {"email": "maya@example.com"}),
            call("request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"}),
            say("Done: $27.00 is on its way back to you."),
        ]
    )
    first = client.post("/chat", json={"message": "refund ORD-1001 please, changed my mind"}).json()
    cid = first["conversation_id"]
    assert len(cid) == 32 and first["reply"].startswith("What's the email")
    assert first["handoff"] is False and first["refund_ids"] == []

    second = client.post("/chat", json={"conversation_id": cid, "message": "maya@example.com, yes submit it"}).json()
    assert second["status_line"] == "Refund status for ORD-1001: approved. Amount: $27.00."
    assert second["reply"] == "Done: $27.00 is on its way back to you.\n\n" + second["status_line"]
    assert first["status_line"] is None  # no policy call, no status line
    assert len(second["refund_ids"]) == 1

    refund = client.get(f"/refunds/{second['refund_ids'][0]}").json()
    assert refund["status"] == "approved" and refund["amount_cents"] == 2_700

    trace = read_trace(tmp_path, cid)
    assert [t["turn"] for t in trace] == [1, 2]
    t2 = trace[1]
    assert t2["model"] == "scripted" and t2["llm_calls"] == 3
    assert [(c["name"], c["ok"]) for c in t2["tool_calls"]] == [("lookup_customer", True), ("request_refund", True)]
    assert t2["state"]["customer_id"] == "C001" and t2["state"]["last_outcome"] == "APPROVE"
    roles = [m["role"] for m in t2["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert t2["latency_ms"] >= 0 and t2["tokens"] is None  # the fake reports no usage


@pytest.mark.parametrize("cid", ["short", "has spaces in it", "../../etc/passwd", "x" * 65])
def test_chat_rejects_bad_conversation_ids(chat_client, cid):
    r = chat_client([]).post("/chat", json={"conversation_id": cid, "message": "hi"})
    assert r.status_code == 422


def test_chat_rejects_empty_message(chat_client):
    assert chat_client([]).post("/chat", json={"message": ""}).status_code == 422


def test_chat_surfaces_handoff(chat_client):
    def boom(msgs):
        raise ConnectionError("ollama down")

    r = chat_client([boom]).post("/chat", json={"message": "hi"}).json()
    assert r["handoff"] is True and r["handoff_reason"] == "llm_error"
    assert "human support agent" in r["reply"]


def test_agent_is_built_lazily(monkeypatch):
    """The API must start (and serve /health) without Ollama."""
    app = create_app()
    assert app.state.agent is None
    assert TestClient(app).get("/health").status_code == 200


# ---------- traces ----------


def test_trace_sums_token_usage_and_records_guard(Session, tmp_path):
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
    agent = build_agent(
        Session,
        clock=lambda: FIXED_NOW,
        llm=ScriptedLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "lookup_customer",
                            "args": {"email": "maya@example.com"},
                            "id": "c1",
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata=usage,
                ),
                AIMessage(content="You'll get $999 back!", usage_metadata=usage),
            ]
        ),
        model_name="m",
        traces_dir=tmp_path,
    )
    agent.chat("conv-tokens", "maya@example.com")
    [line] = read_trace(tmp_path, "conv-tokens")
    assert line["tokens"] == {"input": 200, "output": 40, "total": 240}
    assert line["guard"][0]["blocked_amounts_cents"] == [99_900]
    assert "$999" not in line["reply"]


def test_unsafe_conversation_ids_get_hashed_file_names(tmp_path):
    t = JsonlTracer(tmp_path, "m")
    assert t.path_for("abc-123").name == "abc-123.jsonl"
    hashed = t.path_for("../../evil")
    assert hashed.parent == tmp_path and ".." not in hashed.name


# ---------- Ollama check ----------


def test_check_ollama_unreachable():
    msg = check_ollama("http://127.0.0.1:9", "qwen3:8b")
    assert "Can't reach Ollama" in msg


def test_check_ollama_model_missing_and_present(monkeypatch):
    class Resp:
        def json(self):
            return {"models": [{"name": "deepseek-coder:6.7b", "model": "deepseek-coder:6.7b"}]}

    monkeypatch.setattr("httpx.get", lambda *a, **k: Resp())
    assert check_ollama("http://x", "qwen3:8b") == "Model 'qwen3:8b' is not pulled. Run: ollama pull qwen3:8b"
    assert check_ollama("http://x", "deepseek-coder:6.7b") is None


# ---------- CLI ----------


def test_cli_exits_with_message_when_ollama_missing(monkeypatch, capsys):
    monkeypatch.setattr("app.agent.llm.check_ollama", lambda url, model: "Model 'x' is not pulled. Run: ollama pull x")
    assert cli.main(["--demo", "--model", "x"]) == 1
    assert "ollama pull x" in capsys.readouterr().err


def test_cli_demo_conversation_and_executor(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("app.agent.llm.check_ollama", lambda url, model: None)
    scripted = ScriptedLLM(
        [
            call("lookup_customer", {"email": "maya@example.com"}),
            call("request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"}),
            say("Submitted: $27.00 back to your card."),
        ]
    )
    monkeypatch.setattr("app.agent.llm.make_ollama_llm", lambda *a, **k: scripted)
    monkeypatch.setattr("app.config.settings.traces_dir", str(tmp_path))
    inputs = iter(["maya@example.com, refund ORD-1001, changed my mind", "/state", "/execute", "/state", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    assert cli.main(["--demo", "--conversation-id", "cli-test-1"]) == 0
    out = capsys.readouterr().out
    assert "agent> Submitted: $27.00" in out
    assert "tools: lookup_customer, request_refund" in out
    assert "ORD-1001 approved $27.00" in out
    assert "'executed': 1" in out
    assert "ORD-1001 executed $27.00" in out
    assert (tmp_path / "cli-test-1.jsonl").exists()
