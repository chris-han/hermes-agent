"""Bounded managed native pin transport; no model, browser or external effect."""

import json
import threading
from types import SimpleNamespace

from agent.managed_social_preview import wire_managed_social_draft
from agent.managed_worker import WorkerControls

SCOPE = dict(session_id="ws:chat", execution_id="cloud:run", epoch=3, generation=2)
BINDING = dict(
    session_id="chat",
    profile_id="dev",
    window_id=1,
    tab_id="tab",
    guest_id=10,
    page_epoch=1,
)
SOURCE = dict(
    accountName="Synthetic Owner",
    artifactSha256="sha256:" + "1" * 64,
    byteLength=20,
    relativePath="draft.docx",
)
PIN = {"action": "pin_word", "word_source": SOURCE}


def test_managed_readonly_pin_uses_actual_context_and_fenced_live_read_then_existing_pin():
    calls = []

    def preview(method, params):
        calls.append((method, params))
        if method == "preview.context":
            return json.dumps({"success": True, "binding": BINDING})
        assert params.get("expected_binding") == {**BINDING, "user_selection": 0}
        if method == "preview.read":
            return json.dumps(
                {
                    "success": True,
                    "binding": BINDING,
                    "url": "https://mp.weixin.qq.com/cgi-bin/appmsg",
                }
            )
        assert method == "preview.act" and set(params) == {
            "action",
            "word_source",
            "expected_binding",
        }
        return json.dumps({"success": True, "word_input": {"synthetic": True}})

    controls = SimpleNamespace(stopped=threading.Event(), social_preview=preview)
    agent = SimpleNamespace()
    wire_managed_social_draft(agent, controls, SCOPE, None)
    assert json.loads(agent.drive_preview_callback(PIN))["success"] is True
    assert [method for method, _ in calls] == [
        "preview.context",
        "preview.read",
        "preview.act",
    ]
    for action in ["import_word", "save_word_draft", "publish", "click"]:
        assert not json.loads(agent.drive_preview_callback({"action": action}))[
            "success"
        ]
    assert len(calls) == 3


def test_managed_pin_refuses_other_session_or_changed_live_guest():
    for mismatch in ("session_id", "guest_id"):
        calls = []

        def preview(method, params):
            calls.append(method)
            binding = dict(BINDING)
            if mismatch == "session_id" or method == "preview.read":
                binding[mismatch] = "foreign"
            return json.dumps({"success": True, "binding": binding})

        agent = SimpleNamespace()
        wire_managed_social_draft(
            agent,
            SimpleNamespace(stopped=threading.Event(), social_preview=preview),
            SCOPE,
            None,
        )
        assert not json.loads(agent.drive_preview_callback(PIN))["success"]
        assert "preview.act" not in calls


def test_worker_social_request_uses_exact_scope_and_correlation_and_cannot_mutate():
    controls = WorkerControls.__new__(WorkerControls)
    calls = []
    controls.cloud_sessiondb = True
    controls.social_scope = SCOPE
    controls.social_waiter = None
    controls.stopped, controls.lock, controls.pipe_closed = (
        threading.Event(),
        threading.Lock(),
        False,
    )

    def send(kind, **fields):
        calls.append((kind, fields))
        assert fields["id"] == controls.social_waiter["id"]
        controls.social_waiter["answer"] = "owned observation"
        controls.social_waiter["event"].set()

    controls.channel = SimpleNamespace(send=send)
    assert controls.social_preview("preview.context", {}) == "owned observation"
    assert {k: v for k, v in calls[0][1].items() if k in SCOPE} == SCOPE
    assert controls.social_waiter is None
    for method, params in [
        ("preview.act", {"action": "save_word_draft"}),
        ("preview.act", {"action": "import_word"}),
        ("window.read", {}),
        ("approval", {}),
    ]:
        assert controls.social_preview(method, params) == ""
    assert len(calls) == 1
