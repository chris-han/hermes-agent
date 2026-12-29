"""Managed Cloud's serialized prompt limit can be reached well before the token estimate."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
import yaml

SESSION = "local-voice"
NOTE = "本轮来自双工语音，请简短回复。"
ASK = "请接着说。"


@pytest.fixture
def cloud(tmp_path, monkeypatch, request):
    """Native agent, durable history and HTTP transport. Only the remote service is a fixture."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    sent = []
    options = getattr(request, "param", {})
    profile = {
        "id": options.get("model", "voice-model"), "revision": "voice-r1", "context_window": 128000,
        "max_output_tokens": 128, "protocol": "chat",
        "capabilities": {"tools": True, "stream": options.get("stream", False), "reasoning": True},
        "request_parameters": {"output": "max_tokens", "reasoning_controls": options.get("controls", [])},
    }

    class Service(BaseHTTPRequestHandler):
        reads = []
        status = 200
        failure_detail = {"code": "cloud_supplier_execution_unavailable"}
        first_tools = None
        tool_rounds = None

        def log_message(self, *args):
            pass

        def reply(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reads.append(self.path)
            self.reply(200, {"object": "list", "data": [profile]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sent.append((self.headers, body))
            if self.status != 200:
                self.reply(self.status, {"detail": {**self.failure_detail,
                                                    "message": "private diagnostic"}})
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for delta in ({"role": "assistant", "reasoning_content": "private thought"},
                              {"content": "好"}, {"content": "。"}, {}):
                    chunk = {"id": "local", "object": "chat.completion.chunk", "created": 1, "model": body["model"],
                             "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "好。"}
            if self.tool_rounds and len(sent) <= len(self.tool_rounds):
                message = {"role": "assistant", "content": None, "tool_calls": self.tool_rounds[len(sent) - 1],
                           "reasoning_content": f"private-{len(sent)}"}
            if self.first_tools and len(sent) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": self.first_tools}
            self.reply(200, {
                "id": "local", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                             "message": message}],
                "usage": {"prompt_tokens": 26000, "completion_tokens": 2, "total_tokens": 26002},
            })

    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "billing": {"backend": "semantier"},
        "semantier_gateway": {"enabled": True, "base_url": endpoint, "api_key_env": "TEST_GATEWAY_TOKEN"},
        "compression": {"enabled": True, "in_place": True},
        "model": {"context_length": 128000},
    }), encoding="utf-8")
    (tmp_path / ".env").write_text("TEST_GATEWAY_TOKEN=local-token\n", encoding="utf-8")
    from hermes_state import SessionDB
    from run_agent import AIAgent

    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session(SESSION, "desktop", model=profile["id"])
    db.set_session_title(SESSION, "Duplex conversation")
    agent = None
    try:
        if options.get("list_first"):
            from hermes_cli.inventory import ConfigContext, build_model_options_payload
            build_model_options_payload(ConfigContext("semantier-cloud", profile["id"], endpoint, {}, []))
            assert Service.reads == ["/api/cloud-provider/catalog"]
        agent = AIAgent(model=profile["id"], provider="custom", base_url=endpoint, api_key="local-token",
                        session_id=SESSION, session_db=db, platform="desktop", enabled_toolsets=["file"],
                        skip_context_files=True, skip_memory=True, skip_background_review=True,
                        quiet_mode=True, cwd=str(tmp_path), max_iterations=options.get("iterations", 1), max_tokens=128)
        agent._disable_streaming = True
        # Freeze the seeded desktop snapshots. Rebuilding the test's empty toolset
        # would hide the overflow and falsely credit compaction.
        agent._retain_seeded_system_prompt = True
        agent._cached_system_prompt = "system " + "s" * 48000
        agent.tools = [{"type": "function", "function": {"name": "web_search", "description": "t" * 40000,
                       "parameters": {"type": "object", "properties": {}}}}]
        agent._gateway_turn_context_notes = NOTE
        yield agent, db, sent, Service
    finally:
        if agent:
            agent.close()
        db.close()
        server.shutdown()
        thread.join()
        server.server_close()


def _history(db, count=24):
    for n in range(count):
        db.append_message(SESSION, "user", f"问题 {n}", api_content=f"问题 {n} {NOTE}")
        db.append_message(SESSION, "assistant", f"回复 {n} " + "内容" * 290)
    return db.get_messages_as_conversation(SESSION)


def _bound(request):
    prompt = {k: request[k] for k in ("messages", "tools", "response_format") if k in request}
    return len(json.dumps(prompt, ensure_ascii=False).encode()) + 64 * len(request["messages"])


def test_duplex_history_compacts_before_first_dispatch_and_keeps_voice_note(cloud):
    agent, db, sent, _ = cloud
    history = _history(db)
    result = agent.run_conversation(ASK, conversation_history=history, task_id="duplex-1")
    assert not result.get("failed"), result.get("error")
    assert result["api_calls"] == 1
    assert len(sent) == 1
    headers, request = sent[0]
    assert headers["X-Semantier-Purpose"] == "chat"
    assert headers["X-Semantier-Session-Id"] == SESSION
    assert headers["X-Semantier-Capability-Revision"] == "voice-r1"
    assert _bound(request) + request["max_tokens"] <= 128000
    assert request["max_tokens"] == 128
    assert request["tools"] == agent.tools
    last = request["messages"][-1]
    assert last["role"] == "user" and ASK in last["content"]
    assert last["content"].count(NOTE) == 1
    assert agent.session_id == SESSION
    assert agent.context_compressor._fallback_compression_streak == 0
    stored = db.get_messages_as_conversation(SESSION)
    assert len(stored) < len(history)
    assert [row["content"] for row in stored if row["role"] == "user"].count(ASK) == 1
    assert stored[-1]["content"] == "好。"
    archived = db._conn.execute("SELECT count(*) FROM messages WHERE session_id=? AND active=0 AND compacted=1",
                                (SESSION,)).fetchone()[0]
    assert archived >= len(history) - len(stored)
    agent._gateway_turn_context_notes = "第二轮双工语音。"
    followup = agent.run_conversation("继续。", conversation_history=stored, task_id="duplex-next")
    assert not followup.get("failed") and len(sent) == 2
    assert sent[1][0]["Idempotency-Key"] != headers["Idempotency-Key"]
    assert sent[1][1]["messages"][-1]["content"].count("第二轮双工语音。") == 1
    assert NOTE not in sent[1][1]["messages"][-1]["content"]


def test_user_heavy_voice_history_keeps_bounded_quotes_and_archived_originals(cloud):
    agent, db, sent, _ = cloud
    for i in range(9):
        db.append_message(SESSION, "user", f"第{i}轮 " + "内容" * 870)
        db.append_message(SESSION, "assistant", f"收到 {i}")
    history = db.get_messages_as_conversation(SESSION)
    result = agent.run_conversation(ASK, conversation_history=history, task_id="duplex-user-heavy")
    assert not result.get("failed"), result.get("error")
    assert len(sent) == 1 and _bound(sent[0][1]) + 128 <= 128000
    assert sent[0][1]["messages"][-1]["content"].count(NOTE) == 1
    archive = db._conn.execute("SELECT content FROM messages WHERE session_id=? AND active=0 AND compacted=1",
                               (SESSION,)).fetchall()
    assert any(row[0] == history[6]["content"] for row in archive)


@pytest.mark.parametrize("cloud", [{"iterations": 2}], indirect=True)
def test_budget_crossed_by_two_tool_results_rebuilds_without_replaying_tools(cloud, tmp_path):
    agent, db, sent, service = cloud
    agent.tools[0]["function"]["name"] = "read_file"
    service.first_tools = []
    for i in range(2):
        path = tmp_path / f"evidence-{i}.txt"
        path.write_text((f"evidence-{i} " + "x" * 85 + "\n") * 42, encoding="utf-8")
        service.first_tools.append({
            "type": "function", "id": f"read-{i}",
            "function": {"name": "read_file", "arguments": json.dumps({"path": str(path)})},
        })
    history = _history(db, count=18)
    result = agent.run_conversation(ASK, conversation_history=history, task_id="duplex-tools")
    assert not result.get("failed"), result.get("error")
    assert result["api_calls"] == len(sent) == 2
    (first_headers, first), (last_headers, last) = sent
    assert first_headers["Idempotency-Key"] != last_headers["Idempotency-Key"]
    assert all(h["X-Semantier-Purpose"] == "chat" for h, _ in sent)
    assert first["tools"] == last["tools"] == agent.tools
    assert first["messages"][0] == last["messages"][0]
    assert [m["role"] for m in last["messages"][-4:]] == ["user", "assistant", "tool", "tool"]
    assert last["messages"][-4]["content"] == first["messages"][-1]["content"]
    assert last["messages"][-4]["content"].count(NOTE) == 1
    assert [m["id"] for m in last["messages"][-3]["tool_calls"]] == ["read-0", "read-1"]
    for i, message in enumerate(last["messages"][-2:]):
        assert message["tool_call_id"] == f"read-{i}"
        assert f"evidence-{i}" in message["content"] and len(message["content"]) > 4000
    # Appending the fresh results to the initial request really does cross the limit.
    uncompressed = dict(first, messages=first["messages"] + last["messages"][-3:])
    assert _bound(first) + first["max_tokens"] <= 128000 <= _bound(uncompressed)
    assert _bound(last) + last["max_tokens"] <= 128000
    stored = db.get_messages_as_conversation(SESSION)
    assert [m["tool_call_id"] for m in stored if m["role"] == "tool"] == ["read-0", "read-1"]
    assert [m["content"] for m in stored if m["role"] == "user"].count(ASK) == 1


@pytest.mark.parametrize("budget", ["input", "context"])
def test_ordered_prompt_limits_include_utf8_tools_and_output_space(budget):
    from agent.semantier_gateway import CloudPromptTooLarge, configure_cloud_model_request

    request = {"messages": [{"role": "user", "content": ASK}],
               "tools": [{"type": "function", "function": {"name": "web_search"}}]}
    reserve = _bound(request)
    profile = {"revision": "current", "context_window": reserve + 1, "max_output_tokens": 128,
               "capabilities": {"tools": True}, "max_input_tokens": reserve,
               "request_parameters": {"output": "max_tokens", "reasoning_controls": []}}
    assert configure_cloud_model_request(request, profile=profile)["max_tokens"] == 1
    if budget == "context":
        profile["context_window"] -= 1
    else:
        profile["max_input_tokens"] -= 1
    with pytest.raises(CloudPromptTooLarge) as refusal:
        configure_cloud_model_request(request, profile=profile)
    assert refusal.value.budget == budget and refusal.value.reserve == reserve
    assert ASK not in str(refusal.value)
    with pytest.raises(ValueError, match="selection changed") as stale:
        configure_cloud_model_request(request, profile=profile, expected_revision="stale")
    assert not isinstance(stale.value, CloudPromptTooLarge)


def test_single_oversized_voice_input_is_preserved_without_sending(cloud):
    agent, db, sent, _ = cloud
    utterance = "问题" * 8000
    history = _history(db, count=16)
    result = agent.run_conversation(utterance, conversation_history=history, task_id="duplex-oversized")
    assert result["failure_reason"] == "context_overflow" and not result.get("compression_exhausted")
    assert not sent and result["api_calls"] == 0
    stored = db.get_messages_as_conversation(SESSION)
    assert [m["content"] for m in stored if m["role"] == "user"] == [
        *(m["content"] for m in history if m["role"] == "user"), utterance,
    ]
    assert not agent._last_compression_attempt_recorded


def test_unsent_overflow_never_resets_or_blames_an_uncertain_dispatch(cloud):
    agent, db, sent, _ = cloud
    agent.compression_enabled = False
    history = _history(db)
    result = agent.run_conversation(ASK, conversation_history=history, task_id="duplex-2")
    assert not sent
    assert result["failure_reason"] == "context_overflow"
    assert result["failure_retryable"] is False and result["api_calls"] == 0
    assert not result.get("compression_exhausted")
    assert "not sent" in result["error"].lower() and "compact" in result["error"].lower()
    assert len(db.get_messages_as_conversation(SESSION)) >= len(history)


def test_required_checkpoint_cannot_be_bypassed_by_local_recovery(cloud):
    agent, db, sent, _ = cloud
    agent.compression_checkpoint_required = True
    history = _history(db)
    result = agent.run_conversation(ASK, conversation_history=history, task_id="duplex-checkpoint")
    assert not sent and result["api_calls"] == 0
    assert result["failure_reason"] == "context_overflow" and not result.get("compression_exhausted")
    assert len(db.get_messages_as_conversation(SESSION)) >= len(history)


@pytest.mark.parametrize("supplier_auth", [False, True])
def test_dispatched_cloud_failure_never_compacts_or_replays(cloud, supplier_auth):
    agent, db, sent, service = cloud
    service.status = 502
    if supplier_auth:
        service.failure_detail = {"code": "cloud_supplier_auth_rejected", "supplier_http_status": 401}
    history = _history(db)
    result = agent.run_conversation(ASK, task_id="duplex-3", conversation_history=history)
    assert len(sent) == 1
    assert result["failure_retryable"] is False and result["api_calls"] == 1
    assert "private diagnostic" not in result["error"]
    assert "usage" in result["error"].lower() and "refresh" not in result["error"].lower()
    assert result["failure_reason"] == "cloud_request_stopped"
    assert result["cloud_evidence"]["http_status"] == 502
    assert result["cloud_evidence"]["gateway_code"] == service.failure_detail["code"]
    if supplier_auth:
        assert "supplier HTTP 401" in result["error"]
    assert "private diagnostic" not in str(result["cloud_evidence"])


def test_local_summary_scope_is_per_compressor_and_unwinds_after_failure(cloud, monkeypatch):
    """Another conversation and the next manual compression must keep their configured route."""
    import copy
    from agent.context_compressor import ContextCompressor

    agent, db, sent, _ = cloud
    history = _history(db)
    owner = agent.context_compressor
    other = ContextCompressor(agent.model, base_url=agent.base_url, api_key=agent.api_key, quiet_mode=True)
    calls = []

    def summarize(compressor, *args, **kwargs):
        calls.append(compressor)
        return "Summary of the earlier exchanges."

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", summarize)
    with pytest.raises(RuntimeError, match="cancelled"):
        with owner.local_summary_only():
            result = owner.compress(copy.deepcopy(history), force=True)
            assert any(m.get("_compressed_summary") for m in result) and not calls
            other.compress(copy.deepcopy(history), force=True)
            assert calls == [other]
            raise RuntimeError("cancelled")
    owner.compress(copy.deepcopy(history), force=True)
    assert calls == [other, owner]
    assert not sent


@pytest.mark.parametrize("cloud", [
    {"iterations": 4, "model": model} for model in ("deepseek-v4.1-flash-1017", "qwen3.5-plus", "another-thinking-model")
], indirect=True)
def test_current_turn_can_finish_with_reasoning_and_large_tool_results(cloud, tmp_path):
    """A first turn can exceed the byte limit even with no earlier history to compact."""
    agent, db, sent, service = cloud
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    agent.tools[0]["function"]["name"] = "read_file"
    service.tool_rounds = []
    for i in range(3):
        path = tmp_path / f"report-{i}.txt"
        path.write_text((f"report-{i} " + "文" * 50 + "\n") * 100, encoding="utf-8")
        service.tool_rounds.append([{
            "type": "function", "id": f"result-{i}",
            "function": {"name": "read_file", "arguments": json.dumps({"path": str(path)}, separators=(",", ":"))},
        }])

    result = agent.run_conversation(ASK, task_id="voice-reasoning")
    assert not result.get("failed"), result.get("error")
    assert result["final_response"] == "好。"
    assert result["api_calls"] == len(sent) == 4
    assert len({headers["Idempotency-Key"] for headers, _ in sent}) == 4
    assert {headers["X-Semantier-Purpose"] for headers, _ in sent} == {"chat"}
    first, *_, last = [request for _, request in sent]
    for _, body in sent:
        assert body["model"] == agent.model
        assert body["tools"] == agent.tools
        assert body["messages"][:2] == first["messages"][:2]
        assert _bound(body) + body["max_tokens"] <= 128000
    assert first["messages"][-1]["content"].count(NOTE) == 1
    prior = [m for m in last["messages"] if m["role"] == "assistant"]
    assert [m["tool_calls"] for m in prior] == service.tool_rounds
    assert [m["reasoning_content"] for m in prior] == ["private-1", "private-2", "private-3"]
    results = [m for m in last["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == [f"result-{i}" for i in range(3)]
    stored = db.get_messages_as_conversation(SESSION)
    original = [m["content"] for m in stored if m["role"] == "tool"]
    assert len(original) == 3 and all(len(text) > 5000 for text in original)
    assert results[-1]["content"] == original[-1]
    assert sum(m["content"] != text for m, text in zip(results, original)) == 1
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}


@pytest.mark.parametrize("cloud,expected", [
    (dict(model="deepseek-v4.1-flash-1017", controls=["enable_thinking"], stream=True), {"enable_thinking": True}),
    (dict(model="qwen3.5-plus", controls=["enable_thinking"]), {"enable_thinking": True}),
    (dict(model="effort-model", controls=["reasoning_effort"]), {"reasoning_effort": "high"}),
    (dict(model="always-thinking", stream=True), {}),
], indirect=["cloud"])
@pytest.mark.parametrize("chained", [False, True])
def test_voice_uses_chat_model_and_its_declared_reasoning_controls(cloud, expected, chained):
    from gateway.session_surface import arm_surface_turn, surface_turn_scope

    agent, db, sent, _ = cloud
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    with surface_turn_scope({"voice_turn": True} if chained else {}):
        arm_surface_turn(agent, [NOTE])
        result = agent.run_conversation(ASK, task_id="voice-chat-route")
    assert result["final_response"] == "好。" and not result.get("failed")
    (headers, body), = sent
    assert headers["X-Semantier-Purpose"] == "chat"
    assert body["model"] == agent.model == db.get_session(SESSION)["model"]
    assert body["messages"][-1]["content"].count(NOTE) == 1
    assert {k: body[k] for k in ("enable_thinking", "reasoning_effort") if k in body} == expected
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert not getattr(agent, "_turn_route_task", None)
    if body.get("stream"):
        assert db.get_messages_as_conversation(SESSION)[-1]["reasoning_content"] == "private thought"


@pytest.mark.parametrize("cloud", [dict(model="unlisted-route", controls=["enable_thinking"], list_first=True)], indirect=True)
def test_first_voice_request_skips_local_server_probes_on_managed_endpoints(cloud):
    agent, _, sent, service = cloud
    agent._voice_turn_pending = True
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    result = agent.run_conversation(ASK, task_id="voice-first-request")
    assert result["final_response"] == "好。" and not result.get("failed")
    (_, request), = sent
    assert request["enable_thinking"] is True
    assert agent.session_api_calls == 1 and agent.session_total_tokens == 26002
    assert service.reads == ["/api/cloud-provider/catalog"]


@pytest.mark.parametrize("cloud", [dict(model="switch-model", controls=["enable_thinking"])], indirect=True)
def test_managed_voice_honors_explicit_thinking_off(cloud):
    agent, _, sent, _ = cloud
    agent._voice_turn_pending = True
    agent.reasoning_config = {"enabled": False}
    assert agent.run_conversation(ASK, task_id="voice-off")["final_response"] == "好。"
    (_, body), = sent
    assert body["enable_thinking"] is False and "reasoning_effort" not in body
    assert agent.reasoning_config == {"enabled": False}


@pytest.mark.parametrize("budget", ["context", "input"])
def test_only_consumed_results_can_shrink_and_the_unread_batch_stays_whole(monkeypatch, budget):
    from agent import semantier_gateway as gateway

    def request(*ids):
        return {"role": "assistant", "reasoning_content": "prior thought",
                "tool_calls": [{"id": key, "type": "function",
                                "function": {"name": "read_file", "arguments": "{}"}} for key in ids]}

    def result(key):
        return {"role": "tool", "tool_call_id": key, "content": key + "文" * 300}

    settings = gateway.GatewaySettings("https://fixture.invalid/v1", "fixture-key")
    rows = [{"role": "user", "content": ASK}, request("old"), result("old"),
            request("new", "parallel"), result("new"), result("parallel")]
    body = {"model": "voice-model", "messages": rows}
    profile = {"revision": "v1", "context_window": 10000, "max_output_tokens": 100,
               "capabilities": {"reasoning": True},
               "request_parameters": {"output": "max_tokens", "reasoning_controls": []}}
    limit = "context_window" if budget == "context" else "max_input_tokens"
    profile[limit] = _bound(body) - 250
    monkeypatch.setattr(gateway, "cloud_model_profile", lambda *args, **kwargs: profile)
    options = dict(settings=settings, base_url=settings.base_url)
    with pytest.raises(gateway.CloudPromptTooLarge):
        gateway.configure_cloud_request(body, **options)
    projected = gateway.configure_cloud_request(body, allow_tool_compaction=True, **options)
    assert _bound(projected) <= profile[limit] and projected["max_tokens"] == 100
    assert projected["messages"][3:] == rows[3:]
    assert projected["messages"][2]["content"] != rows[2]["content"]
    assert rows[2] == result("old")
    for changed in ({"role": "assistant", "content": "no request"}, request("foreign")):
        malformed = {**body, "messages": rows[:3] + [changed] + rows[4:]}
        profile[limit] = _bound(malformed) - 250
        with pytest.raises(gateway.CloudPromptTooLarge):
            gateway.configure_cloud_request(malformed, allow_tool_compaction=True, **options)
    profile[limit] = 1800
    with pytest.raises(gateway.CloudPromptTooLarge):
        gateway.configure_cloud_request(body, allow_tool_compaction=True, **options)
