"""Hermes-native terminal provider for tools in the shared execution host."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx

from agent.terminal_env_provider import TerminalEnvironmentProvider
from agent.terminal_env_registry import register_provider
from gateway.execution_boundary import bind_execution_boundary, current_execution_boundary, execution_tool_denial
from tools.environments.base import BaseEnvironment
from services.filex_mount_control import workspace_mount

from .hermes_public_connector import run_bounded_process
from .task_process_boundary import isolated_command


HOSTED_TERMINAL = "semantier_hosted"
_turn_cancel = ContextVar("hosted_terminal_turn_cancel", default=None)
_filex_session = ContextVar("hosted_terminal_filex_session", default=None)


class HostedTerminalEnvironment(BaseEnvironment):
    def __init__(self, boundary, root, timeout, *, cancelled=None, filex_session=None):
        super().__init__(cwd=str(root), timeout=timeout, persist_env=False)
        self.boundary = boundary
        self.root = root
        self.stopping = threading.Event()
        self.cancelled = cancelled
        self.filex_session = filex_session

    def is_set(self):
        return self.stopping.is_set() or (self.cancelled is not None and self.cancelled.is_set())

    def execute(self, command, cwd="", *, timeout=None, stdin_data=None,
                rewrite_compound_background=True, bounded_capture=False, yield_handler=None):
        if self.is_set():
            return {"output": "Hosted terminal command cancelled", "returncode": 130}
        if (current_execution_boundary() != self.boundary
                or execution_tool_denial("terminal") is not None):
            return {"output": "Current hosted execution scope required", "returncode": 126}
        if (not isinstance(command, str) or not command or len(command.encode()) > 32768
                or stdin_data is not None or yield_handler is not None):
            return {"output": "Hosted terminal requires a bounded foreground command", "returncode": 126}
        shared_path = self.boundary.paths.hermes_home / "synced-files"
        needs_files = "SEMANTIER_WORKSPACE_FILES_DIR" in command or str(shared_path) in command
        try:
            path = self.root / (cwd or self.cwd)
            workdir = path.resolve(strict=True)
            if not workdir.is_relative_to(self.root) or self.root.resolve(strict=True) != self.root:
                raise PermissionError("invalid hosted command working directory")
            # Scratch commands retain the normal terminal boundary. Access to the
            # published shared-files path is requested through its native tool env.
            lease = workspace_mount(self.boundary, self.filex_session) if needs_files else nullcontext()
            with lease as synced_files:
                if needs_files and synced_files is None:
                    return {"output": "Hosted Workspace files are unavailable", "returncode": 126}
                confined = isolated_command(
                    ["/bin/bash", "--noprofile", "--norc", "-c", command],
                    writable=(self.root,), readonly=(), cwd=workdir, network="private",
                    **({"synced_files": synced_files} if synced_files else {}),
                )
                result = run_bounded_process(
                    confined, cwd=workdir, env={"PATH": os.defpath},
                    run_id=uuid4().hex, timeout=min(self.timeout, timeout or self.timeout, 60),
                    cancel=self, output_limit=64 * 1024,
                )
        except (OSError, RuntimeError, ValueError):
            return {"output": "Hosted Workspace files are unavailable" if needs_files
                    else "Hosted terminal confinement unavailable", "returncode": 126}
        if result.status == "timeout":
            return {"output": "Hosted terminal command timed out", "returncode": 124, "hermes_timed_out": True}
        if result.status != "completed":
            return {"output": "Hosted terminal command cancelled", "returncode": 130}
        return {
            "output": (result.stdout + result.stderr).decode("utf-8", errors="replace"),
            "returncode": result.returncode,
        }

    def cleanup(self):
        self.stopping.set()


class HostedTerminalProvider(TerminalEnvironmentProvider):
    name = HOSTED_TERMINAL
    is_remote = False
    is_container = False

    def is_available(self):
        return shutil.which("bwrap") is not None

    def create_environment(self, *, cwd, timeout, **kwargs):
        boundary = current_execution_boundary()
        if (boundary is None or not boundary.policy.require_boundary
                or not all((boundary.user_id, boundary.workspace_id, boundary.session_id))
                or boundary.audit_metadata.get("authority_source") != "semantier_authenticated_context"
                or execution_tool_denial("terminal") is not None
                or boundary.paths.runs_root not in boundary.policy.allowed_write_roots
                or not boundary.paths.hermes_home or not boundary.paths.runs_root):
            raise PermissionError("current hosted execution scope required")
        workspace = boundary.paths.hermes_home.resolve(strict=True)
        root = boundary.paths.runs_root.resolve(strict=True)
        sessions = workspace / "sessions"
        if root != boundary.paths.runs_root or root.name != "runs" or root.parent.parent != sessions:
            raise PermissionError("hosted run directory is outside its workspace session")
        return HostedTerminalEnvironment(boundary, root, timeout, cancelled=_turn_cancel.get(),
                                         filex_session=_filex_session.get())


@contextmanager
def bind_hosted_terminal(boundary, *, cancelled=None, filex_session=None):
    """Pin the native terminal policy to the authority admitted for this turn."""
    from tools.approval_context import reset_current_session_key, set_current_session_key
    from tools.terminal_scope import default_terminal_scope, reset_terminal_scope, set_terminal_scope
    from tools.terminal_tool import _resolve_container_task_id
    from tools.terminal_tool_lifecycle import cleanup_vm

    policy = default_terminal_scope()
    policy.update(TERMINAL_ENV=HOSTED_TERMINAL, TERMINAL_CWD=str(boundary.paths.runs_root),
                  TERMINAL_PERSIST_ENV="false")
    token = set_terminal_scope(policy)
    session_token = set_current_session_key(f"semantier-hosted-{uuid4().hex}")
    cancellation_token = _turn_cancel.set(cancelled)
    filex_context = _filex_session.set(filex_session)
    try:
        cache_key = _resolve_container_task_id(None)
        try:
            with bind_execution_boundary(boundary):
                yield
        finally:
            cleanup_vm(cache_key)
    finally:
        _filex_session.reset(filex_context)
        _turn_cancel.reset(cancellation_token)
        reset_current_session_key(session_token)
        reset_terminal_scope(token)


def register_hosted_terminal():
    register_provider(HostedTerminalProvider())


def _bind_hosted_model(boundary, route, task_context):
    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1":
        return nullcontext()

    from agents.model_gateway.selection import protected_workspace_inference_url
    from gateway.session_host_runtime import bind_host_runtime

    if (route["base_url"] != protected_workspace_inference_url() + "/v1"
            or not route["api_key"].startswith("smg_")
            or not all(isinstance(route.get(key), str) and route[key]
                       for key in ("account_id", "capability_revision"))
            or not isinstance(task_context, dict)
            or not all(isinstance(task_context.get(key), str) and task_context[key]
                       for key in ("task_id", "root_run_id", "run_id"))):
        raise PermissionError("admitted protected hosted model required")
    return bind_host_runtime(
        None, boundary.source, boundary.session_id, route["model"], route,
        boundary=boundary, cloud_bound=True, cloud_revision=route["capability_revision"],
        task_context=task_context,
    )


class HostedPresendStopped(Exception):
    """The admitted request reached the zero-request fence."""

    def __init__(self, receipt):
        super().__init__("hosted pre-send stopped")
        self.receipt = receipt


def selected_text_response(data):
    """Extract only a terminal, tool-free assistant answer from the admitted gateway."""
    if not isinstance(data, dict) or data.get("error"):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    message = choice.get("message")
    if (choice.get("finish_reason") != "stop" or not isinstance(message, dict)
            or message.get("role") != "assistant" or message.get("tool_calls")
            or message.get("function_call") or message.get("refusal")):
        return None
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        return None
    raw = data.get("usage")
    usage = {}
    if isinstance(raw, dict):
        for key, name in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"),
                          ("total_tokens", "total_tokens")):
            if type(raw.get(key)) is int and raw[key] >= 0:
                usage[name] = raw[key]
    return text, usage


class HostedModelSendFence:
    """Share send admission across every client Hermes builds for one turn."""

    def __init__(self, route, cancelled, *, max_requests=None, capture_presend=False, expected_user=None, on_text_response=None):
        if capture_presend and max_requests != 0:
            raise ValueError("pre-send capture requires a zero-request fence")
        self.endpoint = httpx.URL(route["base_url"] + "/chat/completions")
        self.account_id = route["account_id"]
        self.model = route["model"]
        self.revision = route["capability_revision"]
        self.thinking_disabled = route.get("enable_thinking") is False
        self.cancelled = cancelled
        self.max_requests = max_requests
        self.expected_user = expected_user
        if on_text_response and (not expected_user or max_requests != 1 or capture_presend):
            raise ValueError("Capture requires single-request selected text")
        self.on_text_response = on_text_response
        self.capture_presend = capture_presend
        self.presend_receipt = None
        self.sent = set()
        self.lock = threading.Lock()
        self.refused = False

    def admit(self, request):
        try:
            body = json.loads(request.read())
        except (UnicodeError, ValueError) as exc:
            self.stop()
            raise httpx.RequestError("hosted model send refused", request=request) from exc
        key = request.headers.get("Idempotency-Key")
        with self.lock:
            if (self.cancelled.is_set() or self.refused or not key or key in self.sent
                    or request.method != "POST" or request.url != self.endpoint
                    or not isinstance(body, dict) or body.get("model") != self.model
                    or request.headers.get("X-Semantier-Account-Id") != self.account_id
                    or request.headers.get("X-Semantier-Capability-Revision") != self.revision):
                self.refused = True
                raise httpx.RequestError("hosted model send refused", request=request)
            if self.max_requests is not None and len(self.sent) >= self.max_requests:
                self.refused = True
                if self.capture_presend:
                    self.presend_receipt = self._capture_presend(request, body)
                raise httpx.RequestError("hosted model send refused", request=request)
            if self.expected_user is not None and self._capture_presend(request, body) is None:
                self.refused = True
                raise httpx.RequestError("hosted model send refused", request=request)
            self.sent.add(key)
        return body

    def _capture_presend(self, request, body):
        from agents.protected_tender_turn import TOOL
        from eos.artifact_hashing import content_hash

        tools = body.get("tools")
        messages = body.get("messages")
        if self.expected_user is not None:
            if (tools not in (None, []) or body.get("functions") or not isinstance(messages, list)
                    or not messages or messages[-1] != {"role": "user", "content": self.expected_user}
                    or any(not isinstance(m, dict) or m.get("role") != "system" for m in messages[:-1])):
                return None
            return {
                "model": self.model, "account_id": self.account_id, "capability_revision": self.revision,
                "request_body_sha256": hashlib.sha256(request.content).hexdigest(),
                "messages_hash": content_hash(messages), "tools_hash": content_hash([]),
                "user_hash": hashlib.sha256(self.expected_user.encode()).hexdigest(),
                "tool_names": [], "provider_requests": 0,
            }
        if not isinstance(messages, list) or not isinstance(tools, list) or len(tools) != 1:
            return None
        tool = tools[0]
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict) or function.get("name") != TOOL:
            return None
        return {
            "model": self.model,
            "account_id": self.account_id,
            "capability_revision": self.revision,
            "request_body_sha256": hashlib.sha256(request.content).hexdigest(),
            "messages_hash": content_hash(messages),
            "tools_hash": content_hash(tools),
            "tool_names": [TOOL],
            "provider_requests": 0,
        }

    def stop(self):
        with self.lock:
            self.refused = True

    def client(self):
        fence = self

        class ResponseStream(httpx.SyncByteStream):
            def __init__(self, stream):
                self.stream = stream

            def __iter__(self):
                try:
                    yield from self.stream
                except httpx.RequestError:
                    fence.stop()
                    raise

            def close(self):
                self.stream.close()

        class Transport(httpx.HTTPTransport):
            def handle_request(self, request):
                body = fence.admit(request)
                try:
                    if fence.thinking_disabled:
                        # The selected Gateway profile owns the thinking control.
                        body.pop("reasoning_effort", None)
                        body["enable_thinking"] = False
                        headers = request.headers.copy()
                        headers.pop("Content-Length", None)
                        request = httpx.Request(
                            request.method, request.url, headers=headers, json=body,
                            extensions=request.extensions,
                        )
                    response = super().handle_request(request)
                except httpx.RequestError:
                    fence.stop()
                    raise
                if not response.is_success:
                    fence.stop()
                elif fence.on_text_response and not body.get("stream"):
                    # Capture before the SDK parses, transforms or discards a completed response.
                    response.read()
                    try:
                        completed = selected_text_response(response.json())
                    except ValueError:
                        completed = None
                    if completed:
                        fence.on_text_response(*completed)
                response.stream = ResponseStream(response.stream)
                return response

        return httpx.Client(
            transport=Transport(retries=0, trust_env=False),
            follow_redirects=False, trust_env=False,
        )


def call_hosted_goal_judge(boundary, route, cancelled, *, task_context, request_id,
                           task, messages, temperature, max_tokens, timeout):
    """Send the native goal judge's text through the protected Main chat grant."""
    from agent.semantier_gateway import GatewaySettings, attribute_request
    from openai import OpenAI

    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1" or task != "goal_judge":
        raise PermissionError("protected hosted goal judge required")
    if cancelled.is_set():
        raise InterruptedError("hosted goal cancelled")
    with _bind_hosted_model(boundary, route, task_context):
        base_url = route["base_url"]
        request = attribute_request(
            {}, base_url=base_url, settings=GatewaySettings(base_url, route["api_key"]),
            purpose="chat", session_id=boundary.session_id, request_id=f"goal-judge:{request_id}",
            **task_context,
        )
        headers = request["extra_headers"]
        headers["X-Semantier-Account-Id"] = route["account_id"]
        headers["X-Semantier-Capability-Revision"] = route["capability_revision"]
        fence = HostedModelSendFence(route, cancelled, max_requests=1)
        with OpenAI(
            base_url=base_url, api_key=route["api_key"], http_client=fence.client(),
            max_retries=0, timeout=min(timeout or 30, 30),
        ) as client:
            response = client.chat.completions.create(
                model=route["model"], messages=messages, temperature=temperature,
                max_tokens=max_tokens, extra_headers=headers,
            )
        if cancelled.is_set():
            raise InterruptedError("hosted goal cancelled")
        return response


def _notify_hosted_phase(callback, phase):
    if callback is not None:
        callback(phase)


def _release_ephemeral_hosted_agent(agent):
    """Release request clients; surrounding hosted scopes own tool and process cleanup."""
    agent.release_clients()


def _release_ephemeral_profile_logs(home):
    """Release Windows file handles without stopping Linux's shared log listener."""
    if os.name != "nt":
        return 0
    from hermes_logging import release_profile_log_handlers

    return release_profile_log_handlers(home)


def _project_main_approval_mode(mode):
    """Carry the admitted profile's effective mode into the temporary turn home."""
    from hermes_cli.approval_mode import run_approval_mode_command
    from hermes_cli.config import save_config

    if mode not in ("manual", "smart", "off"):
        raise PermissionError("invalid hosted Main approval mode")
    save_config({"approvals": {"mode": mode}}, strip_defaults=False)
    if run_approval_mode_command(None).mode != mode:
        raise PermissionError("hosted Main approval mode could not be bound")


def run_hosted_agent_turn(boundary, *, route, message, history, cancelled, task_context=None,
                          on_delta=None, filex_session=None, profile_instructions=None,
                          max_model_requests=None, on_phase=None, main_approval_mode=None, decision_advice=False,
                          selected_tender_action=None, capture_presend=False, selected_text=False, on_text_response=None):
    """Run the pinned Hermes tool loop inside an already admitted turn scope."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from run_agent import AIAgent

    from agents.protected_tender_turn import TOOL, bind_tool

    expected_boundary = (TOOL,) if selected_tender_action is not None else ("terminal",)
    if (not boundary.policy.require_boundary
            or boundary.audit_metadata.get("authority_source") != "semantier_authenticated_context"
            or boundary.policy.allowed_tool_names != expected_boundary
            or (selected_tender_action is not None and decision_advice)
            or (capture_presend and selected_tender_action is None and not selected_text)
            or (selected_text and (not decision_advice or history or max_model_requests not in (0, 1)))):
        raise PermissionError("admitted hosted turn capability required")
    if cancelled.is_set():
        raise InterruptedError("hosted turn cancelled")
    _notify_hosted_phase(on_phase, "agent_initializing")
    agent_type = AIAgent
    fence = None
    if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
        fence = HostedModelSendFence(
            route, cancelled, max_requests=max_model_requests, capture_presend=capture_presend,
            expected_user=message if selected_text else None, on_text_response=on_text_response,
        )

        class ProtectedHostedAgent(AIAgent):
            def _create_openai_client(self, client_kwargs, *, reason, shared):
                client = fence.client()
                try:
                    return super()._create_openai_client(
                        {**client_kwargs, "http_client": client, "max_retries": 0},
                        reason=reason, shared=shared,
                    )
                except BaseException:
                    client.close()
                    raise

        agent_type = ProtectedHostedAgent
    elif max_model_requests is not None:
        raise PermissionError("bounded model requests require protected hosted inference")
    # The execution boundary owns workspace I/O. Native diagnostics and cache
    # files belong to this private temporary home, not the Workspace profile.
    terminal_prompt = {}
    if selected_text:
        from prompts.loader import load_repo_prompt
        terminal_prompt["ephemeral_system_prompt"] = load_repo_prompt(
            "hosted_workspace/decision_support.md", allowed_namespace="hosted_workspace",
        ).text
    if filex_session and os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") == "1":
        from prompts.loader import load_repo_prompt
        terminal_prompt["ephemeral_system_prompt"] = load_repo_prompt(
            "hosted_workspace/shared_files.md", allowed_namespace="hosted_workspace",
        ).text
    if profile_instructions:
        terminal_prompt["ephemeral_system_prompt"] = "\n\n".join(filter(None, (
            terminal_prompt.get("ephemeral_system_prompt"), profile_instructions,
        )))
    with TemporaryDirectory(prefix="semantier-native-turn-") as home:
        home_token = set_hermes_home_override(home)
        secrets = set_secret_scope({})
        try:
            with (suppress_plugin_discovery(),
                  bind_execution_boundary(boundary) if selected_tender_action is not None else
                  bind_hosted_terminal(boundary, cancelled=cancelled, filex_session=filex_session),
                  bind_tool(selected_tender_action) if selected_tender_action is not None else nullcontext(),
                  _bind_hosted_model(boundary, route, task_context)):
                if main_approval_mode is not None:
                    _project_main_approval_mode(main_approval_mode)
                agent = agent_type(
                    base_url=route["base_url"], api_key=route["api_key"], model=route["model"],
                    provider="custom", api_mode="chat_completions",
                    enabled_toolsets=[] if decision_advice else list(expected_boundary),
                    session_id=boundary.session_id, cwd=str(boundary.paths.runs_root),
                    max_iterations=8, run_budget_seconds=180 if max_model_requests is not None else 90,
                    skip_context_files=True,
                    skip_memory=True, skip_background_review=True, session_db=None, quiet_mode=True,
                    stream_delta_callback=on_delta,
                    **terminal_prompt,
                )
                _notify_hosted_phase(on_phase, "agent_ready")
                try:
                    agent._persist_disabled = True
                    agent._skip_mcp_refresh = True
                    if fence is not None:
                        agent._api_max_retries = 1
                        agent._auto_recovery_cycles = 0
                        agent._semantier_auxiliary_snapshot = {}
                    tools = {tool["function"]["name"] for tool in agent.tools}
                    expected_tools = set() if decision_advice else set(expected_boundary)
                    if tools != expected_tools or agent._session_db is not None:
                        raise PermissionError("unexpected hosted agent capabilities")
                    if cancelled.is_set():
                        raise InterruptedError("hosted turn cancelled")
                    _notify_hosted_phase(on_phase, "conversation_start")
                    result = agent.run_conversation(message, conversation_history=history)
                    _notify_hosted_phase(on_phase, "conversation_done")
                    if cancelled.is_set() or result.get("interrupted"):
                        raise InterruptedError("hosted turn cancelled")
                    if capture_presend and fence.presend_receipt is not None:
                        raise HostedPresendStopped(fence.presend_receipt)
                    text = result.get("final_response")
                    if (result.get("error") or (fence is not None and fence.refused)
                            or not isinstance(text, str) or not text.strip()):
                        raise RuntimeError("hosted agent turn did not complete")
                    return text, {
                        "input_tokens": agent.session_prompt_tokens or 0,
                        "output_tokens": agent.session_completion_tokens or 0,
                        "total_tokens": agent.session_total_tokens or 0,
                    }
                finally:
                    _notify_hosted_phase(on_phase, "agent_releasing")
                    _release_ephemeral_hosted_agent(agent)
                    _notify_hosted_phase(on_phase, "agent_released")
        finally:
            try:
                _release_ephemeral_profile_logs(home)
            finally:
                reset_secret_scope(secrets)
                reset_hermes_home_override(home_token)
