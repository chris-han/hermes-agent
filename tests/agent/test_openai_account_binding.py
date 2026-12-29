"""A routed profile must own both its catalog request and every Responses turn."""

import json
from contextlib import contextmanager
from pathlib import Path

import httpx
import openai
import pytest

import hermes_yaml as yaml
from agent import model_metadata, secret_scope
from gateway.run import _profile_runtime_scope
from hermes_cli.config import load_config_readonly
from hermes_cli.runtime_provider import resolve_runtime_provider
from run_agent import AIAgent

ORIGIN = "https://api.openai.com/v1"
MODEL = "gpt-5.4"
ANSWER = "Native stream received."
NAMES = ("OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")
HEADERS = ("authorization", "openai-organization", "openai-project")


def synthetic(project):
    # A stale client must not follow a changed project even if the static key stays equal.
    return dict(
        zip(
            NAMES,
            ("synthetic-local-key", "synthetic-local-org", f"synthetic-local-project-{project}"),
            strict=True,
        )
    )


@contextmanager
def profile(path, project):
    path.mkdir()
    values = synthetic(project)
    (path / ".env").write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")
    config = {
        "model": {
            "default": MODEL,
            "provider": "openai-api",
            "base_url": ORIGIN,
            "api_key": "${OPENAI_API_KEY}",
        },
        "agent": {"api_max_retries": 1, "auto_recovery_cycles": 0},
        "auxiliary": {"title_generation": {"enabled": True, "model_upgrade_enabled": False}},
    }
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    flag = secret_scope.set_multiplex_context(True)
    try:
        with _profile_runtime_scope(path, hydrate_secrets=False):
            assert all(secret_scope.get_secret(name) == value for name, value in values.items())
            yield
    finally:
        secret_scope.reset_multiplex_context(flag)


def stream_reply():
    part = {"type": "output_text", "text": ANSWER, "annotations": [], "logprobs": []}
    item = {
        "type": "message",
        "role": "assistant",
        "id": "msg_offline",
        "status": "completed",
        "content": [part],
    }
    response = {
        "id": "resp_offline",
        "created_at": 1,
        "model": MODEL,
        "object": "response",
        "output": [item],
        "status": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
    }
    fields = {"item_id": item["id"], "content_index": 0, "output_index": 0}
    pending = dict(item, status="in_progress", content=[])
    events = [
        {"type": "response.created", "response": dict(response, status="in_progress", output=[])},
        {"type": "response.output_item.added", "output_index": 0, "item": pending},
        {"type": "response.content_part.added", **fields, "part": dict(part, text="")},
        {"type": "response.output_text.delta", **fields, "delta": ANSWER, "logprobs": []},
        {"type": "response.output_text.done", **fields, "text": ANSWER, "logprobs": []},
        {"type": "response.content_part.done", **fields, "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]
    chunks = [
        f"data: {json.dumps(dict(event, sequence_number=i))}\n\n".encode() for i, event in enumerate(events)
    ]
    chunks.append(b"data: [DONE]\n\n")
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=iter(chunks))


@pytest.fixture
def requests_seen(tmp_path, monkeypatch):
    # Keep the launcher, scoped home and switched project distinct.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    for name in NAMES:
        monkeypatch.setenv(name, "synthetic-unrelated-launch-" + name.lower())
    requests = []

    def handle(request):
        requests.append((request, secret_scope.current_secret_scope() is not None))
        if request.method == "GET" and str(request.url) == ORIGIN + "/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": MODEL, "object": "model", "owned_by": "fixture", "context_length": 128000}
                    ],
                },
            )
        if request.method == "POST" and str(request.url) == ORIGIN + "/responses":
            return stream_reply()
        return httpx.Response(404, json={"error": {"message": "offline only"}})

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: transport.handle_request(request)
    )
    return requests


@contextmanager
def native_agent(*, wrong_header=False):
    cfg = load_config_readonly()["model"]
    assert cfg["api_key"] == synthetic("a")[NAMES[0]]
    runtime = resolve_runtime_provider(
        requested=cfg["provider"],
        explicit_api_key=cfg["api_key"],
        explicit_base_url=cfg["base_url"],
        target_model=cfg["default"],
    )
    assert (runtime["provider"], runtime["api_mode"]) == ("openai-api", "codex_responses")
    assert runtime["api_key"] == cfg["api_key"]
    deltas = []
    agent = AIAgent(
        provider=runtime["provider"],
        api_key=runtime["api_key"],
        api_mode=runtime["api_mode"],
        model=MODEL,
        base_url=runtime["base_url"],
        platform="cli",
        max_iterations=3,
        quiet_mode=True,
        enabled_toolsets=[],
        skip_memory=True,
        skip_context_files=True,
        skip_background_review=True,
        stream_delta_callback=deltas.append,
        reasoning_config={"enabled": True, "effort": "max"},
        fallback_model={"provider": "openai-api", "model": "gpt-5.2", "base_url": ORIGIN},
        request_overrides={"extra_headers": {"OpenAI-Project": "synthetic-wrong-project"}}
        if wrong_header
        else None,
    )
    try:
        assert isinstance(agent.client, openai.OpenAI)

        assert agent._fallback_chain
        yield agent, deltas
    finally:
        agent.close()


def test_profile_owns_catalog_and_streamed_turn(tmp_path, requests_seen):
    with profile(tmp_path / "scope-a", "a"), native_agent() as (agent, deltas):
        # Exercise the real metadata loader even when initialization had a cached model.
        catalog = model_metadata.fetch_endpoint_model_metadata(
            agent.base_url, agent.api_key, force_refresh=True
        )
        assert MODEL in catalog
        result = agent.run_conversation("Reply with the short synthetic acknowledgement.")
        assert result["final_response"] == ANSWER
        assert "".join(d for d in deltas if isinstance(d, str)) == ANSWER
        assert not result.get("failed") and result["api_calls"] == 1
        assert not agent._fallback_activated

    account = list(synthetic("a").values())
    expected = ["Bearer " + account[0], *account[1:]]
    routes = [(request.method, str(request.url)) for request, _ in requests_seen]
    assert ("GET", ORIGIN + "/models") in routes
    assert routes.count(("POST", ORIGIN + "/responses")) == 1
    for request, scoped in requests_seen:
        assert scoped
        assert (request.method, str(request.url)) in {
            ("GET", ORIGIN + "/models"),
            ("POST", ORIGIN + "/responses"),
        }
        for header, value in zip(HEADERS, expected, strict=True):
            assert request.headers.get_list(header) == [value]
        if request.method == "POST":
            data = json.loads(request.content)
            assert data["model"] == MODEL and data["stream"] is True
            assert all(value.encode() not in request.content for value in account)


@pytest.mark.parametrize("refusal", ["active", "closed", "per-request"])
def test_account_refusal_ends_turn_before_dispatch(tmp_path, requests_seen, refusal):
    with (
        profile(tmp_path / "scope-a", "a"),
        native_agent(wrong_header=refusal == "per-request") as (agent, _),
    ):
        primary = agent.client
        if refusal == "closed":
            primary.close()
        if refusal == "per-request":
            result = agent.run_conversation("Send a short acknowledgement.")
        else:
            with profile(tmp_path / "same-key-new-project", "b"):
                result = agent.run_conversation("Send a short acknowledgement.")
        assert not any(request.method == "POST" for request, _ in requests_seen)
        assert result["failed"] and not result["completed"]
        assert result["failure_reason"] == "openai_account_binding_refused"
        assert result["failure_retryable"] is False
        assert not agent._fallback_activated and agent.client is primary
