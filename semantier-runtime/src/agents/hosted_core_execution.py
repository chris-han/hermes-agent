"""Core Chat admission and control over the private agent-execution socket."""

import asyncio
import base64
import json
import logging
import os
import re

from fastapi import HTTPException

from agents.auth_session import (
    VT_SESSION_COOKIE,
    _context_from_identity_payload,
    decode_vt_session_token,
)


KIND = "core-chat-v1"
_MAX_WEIXIN_QR = 64 * 1024
_logger = logging.getLogger(__name__)


class HostedCoreExecution:
    """Application-side proxy bound to the authenticated request session."""

    def __init__(self, request):
        self.token = request.cookies.get(VT_SESSION_COOKIE)

    def _call(self, operation, context, work_id, *, approval=None):
        from agents.wingman_inference_service import dispatch

        if not self.token:
            raise PermissionError("Current hosted execution session required")
        packet = json.dumps({
            "kind": KIND, "operation": operation, "token": self.token,
            "user": context.user_id, "organization": context.organization_id,
            "workspace": context.workspace_id, "work": work_id,
            **({"approval": approval} if operation in {"weixin_approve_text", "weixin_approve_file"} else {}),
        }, ensure_ascii=False, separators=(",", ":")).encode()
        try:
            result = json.loads(asyncio.run(dispatch(packet)))
        except (OSError, RuntimeError, ValueError):
            raise HTTPException(503, "Hosted Core Chat execution unavailable") from None
        if result == {"status": "denied"}:
            raise PermissionError("Hosted Core Chat execution refused")
        if result == {"status": "conflict"}:
            raise ValueError("Hosted Core Chat work is unavailable")
        if result == {"status": "unavailable"}:
            raise HTTPException(503, "Hosted Core Chat execution unavailable")
        if result == {"status": "accepted"} and operation == "submit":
            return None
        if (operation == "stop" and isinstance(result, dict) and set(result) == {"stopped"}
                and type(result["stopped"]) is bool):
            return result["stopped"]
        if (operation in {"weixin_approve_text", "weixin_approve_file"} and isinstance(result, dict)
                and set(result) == {"effect_ref"} and isinstance(result["effect_ref"], str)
                and re.fullmatch(r"effect_[0-9a-f]{32}", result["effect_ref"])):
            return result
        if operation == "weixin_qr" and isinstance(result, dict) and set(result) == {"qr_png"}:
            encoded = result["qr_png"]
            if encoded is None:
                return None
            if isinstance(encoded, str) and len(encoded) <= 4 * ((_MAX_WEIXIN_QR + 2) // 3):
                try:
                    image = base64.b64decode(encoded, validate=True)
                except ValueError:
                    image = b""
                if len(image) <= _MAX_WEIXIN_QR and image.startswith(b"\x89PNG\r\n\x1a\n"):
                    return image
        raise HTTPException(503, "Invalid hosted Core Chat execution response")

    def submit(self, context, work_id, *, resolve_context):
        self._call("submit", context, work_id)

    def stop(self, context, work_id):
        return self._call("stop", context, work_id)

    def weixin_qr(self, context, work_id):
        return self._call("weixin_qr", context, work_id)

    def approve_weixin(self, context, work_id, kind, approval):
        if kind not in {"text", "file"}:
            raise ValueError("Unsupported Weixin delivery kind")
        return self._call("weixin_approve_" + kind, context, work_id, approval=approval)


def handle_core_work(packet, execution):
    """Revalidate the signed session in the host before admitting native work."""
    fields = {"kind", "operation", "token", "user", "organization", "workspace", "work"}
    if packet.get("operation") in {"weixin_approve_text", "weixin_approve_file"}:
        fields.add("approval")
    if (set(packet) != fields
            or packet["kind"] != KIND or packet["operation"] not in (
                "submit", "stop", "weixin_qr", "weixin_approve_text", "weixin_approve_file",
            )
            or any(not isinstance(packet[key], str) or not packet[key] for key in
                   ("token", "user", "organization", "workspace", "work"))
            or len(packet["token"]) > 8192 or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", packet["work"])):
        return {"status": "denied"}

    from agents.corework_execution import scheduler_storage
    from agents.task_api import validate_task_context

    def resolve_context():
        payload = decode_vt_session_token(packet["token"])
        if payload is None:
            raise PermissionError("Current signed execution session required")
        context = validate_task_context(_context_from_identity_payload(payload, check_session=True), hosted=True)
        if (context.user_id, context.organization_id, context.workspace_id) != (
            packet["user"], packet["organization"], packet["workspace"],
        ):
            raise PermissionError("Hosted execution scope changed")
        return context

    try:
        context = resolve_context()
        with scheduler_storage(context, workspace=True):
            if packet["operation"] == "stop":
                return {"stopped": execution.stop(context, packet["work"])}
            if packet["operation"] == "weixin_qr":
                read = getattr(execution, "weixin_qr", None)
                if read is None:
                    return {"status": "unavailable"}
                image = read(context, packet["work"], resolve_context=resolve_context)
                if image is not None and (
                    len(image) > _MAX_WEIXIN_QR or not image.startswith(b"\x89PNG\r\n\x1a\n")
                ):
                    return {"status": "unavailable"}
                return {"qr_png": None if image is None else base64.b64encode(image).decode("ascii")}
            if packet["operation"] in {"weixin_approve_text", "weixin_approve_file"}:
                return execution.approve_weixin(
                    context, packet["work"], kind=packet["operation"].rsplit("_", 1)[-1],
                    approval=packet["approval"], resolve_context=resolve_context,
                )
            execution.submit(context, packet["work"], resolve_context=resolve_context)
        return {"status": "accepted"}
    except PermissionError:
        return {"status": "denied"}
    except HTTPException as exc:
        return {"status": "unavailable" if exc.status_code >= 500 else "denied"}
    except (KeyError, ValueError):
        return {"status": "conflict"}


MAIN_CHAT_KIND = "main-chat-v1"
KNOWLEDGE_FORMATION_MODEL = "deepseek-v4.1-flash-1017-wingman-document"
KNOWLEDGE_FORMATION_STREAM_TIMEOUT = 240


def main_chat_timeout(packet):
    from agents.hosted_main_goal import HOSTED_GOAL_TIMEOUT, goal_arguments

    message = packet.get("message")
    if isinstance(message, str) and goal_arguments(message) is not None:
        return HOSTED_GOAL_TIMEOUT
    grant = packet.get("grant")
    if (packet.get("stream") is True and isinstance(grant, dict)
            and grant.get("model") == KNOWLEDGE_FORMATION_MODEL):
        return KNOWLEDGE_FORMATION_STREAM_TIMEOUT
    return 90


def _main_session_grant(context, session_id, expected_model):
    from agent.secret_scope import build_profile_secret_scope
    from agents.chat_execution_transport import protected_workspace_session_grant
    from agents.sessiondb_dev_selector import open_workspace_session_db

    with open_workspace_session_db(context, read_only=True) as db:
        session = db.get_session(session_id)
        if (not session or session.get("user_id") != context.user_id
                or session.get("source") != "api_server" or session.get("ended_at") is not None
                or db.development_session_creation_pending(session_id)):
            raise PermissionError("current hosted Main session required")
        route, pointer = protected_workspace_session_grant(
            session, context.organization_id, build_profile_secret_scope(db.home),
            expected_model=expected_model,
        )
        approval_mode = None
        if not session.get("profile_name"):
            from hermes_cli.approval_mode import run_approval_mode_command
            from hermes_cli.config import require_readable_config_before_write
            from hermes_constants import reset_hermes_home_override, set_hermes_home_override

            token = set_hermes_home_override(str(db.home))
            try:
                # The Runtime owns the profile file. Its private worker grant carries only
                # the effective value, since the worker uses a separate least-privilege UID.
                require_readable_config_before_write()
                approval_mode = run_approval_mode_command(None).mode
            except RuntimeError as exc:
                raise PermissionError("hosted Main approval configuration unavailable") from exc
            finally:
                reset_hermes_home_override(token)
        return {
            **route, "approval_mode": approval_mode,
            **{key: pointer[key] for key in ("key_env", "account_id", "capability_revision")},
        }


async def dispatch_main_chat(request, context, session_id, request_id, message, *, expected_model, on_delta=None):
    """Forward authenticated intent and its selected grant over the private peer socket."""
    from agents.wingman_inference_service import dispatch

    token = request.cookies.get(VT_SESSION_COOKIE)
    if not token:
        raise HTTPException(401, "Current hosted execution session required")
    try:
        grant = await asyncio.to_thread(_main_session_grant, context, session_id, expected_model)
    except PermissionError:
        raise HTTPException(403, "Hosted Workspace model grant unavailable") from None
    payload = {
        "grant": grant, "kind": MAIN_CHAT_KIND, "token": token, "user": context.user_id,
        "organization": context.organization_id, "workspace": context.workspace_id,
        "session": session_id, "request": request_id, "message": message, "model": expected_model,
        "stream": on_delta is not None,
    }
    packet = json.dumps(payload, ensure_ascii=False).encode()
    if len(packet) >= 65536:
        raise HTTPException(413, "Hosted Workspace turn is too large")
    try:
        reply = json.loads(await dispatch(packet, on_delta=on_delta, timeout=main_chat_timeout(payload) + 2))
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(503, "Hosted Workspace execution unavailable") from None
    if reply == {"status": "denied"}:
        raise HTTPException(403, "Hosted Workspace execution refused")
    if reply == {"status": "conflict"}:
        raise HTTPException(409, "Hosted Workspace turn conflicts with current state")
    if (isinstance(reply, dict) and set(reply) == {"status", "result"}
            and reply["status"] == "completed" and isinstance(reply["result"], dict)):
        return reply["result"]
    raise HTTPException(503, "Hosted Workspace execution unavailable")


async def handle_main_chat(packet, *, on_delta=None):
    """Admit a Main turn with the original signed request session on the worker."""
    from agents.chat_execution_transport import is_release_smoke_request, run_scoped_workspace_turn

    required = {"kind", "token", "user", "organization", "workspace", "session", "request", "message", "model", "stream", "grant"}
    grant = packet.get("grant")
    grant_fields = {"api_key", "model", "account_id", "capability_revision", "key_env"}
    from hermes_cli.approval_mode import VALID_APPROVAL_MODES

    if (set(packet) != required or packet["kind"] != MAIN_CHAT_KIND
            or any(not isinstance(packet[key], str) or not packet[key] for key in required - {"model", "stream", "grant"})
            or type(packet["stream"]) is not bool
            or not isinstance(grant, dict)
            or set(grant) != grant_fields | {"approval_mode"}
            or any(not isinstance(grant[key], str) or not 0 < len(grant[key]) <= 4096 for key in grant_fields)
            or grant["approval_mode"] not in (*VALID_APPROVAL_MODES, None)
            or not grant["api_key"].startswith("smg_")
            or len(packet["token"]) > 8192 or len(packet["message"].encode()) > 32768
            or len(packet["request"]) > 200 or len(packet["session"]) > 240
            or not packet["session"].startswith(packet["workspace"] + ":")
            or is_release_smoke_request(packet["request"])
            or packet["message"].split()[:1] == ["/followup"]
            or (packet["model"] is not None and (
                not isinstance(packet["model"], str) or not 0 < len(packet["model"]) <= 200))):
        return {"status": "denied"}

    def current_context():
        payload = decode_vt_session_token(packet["token"])
        if payload is None:
            raise PermissionError("current hosted Main session required")
        context = _context_from_identity_payload(payload, check_session=True)
        if (not context.authenticated or context.membership_status != "active"
                or (context.user_id, context.organization_id, context.workspace_id) != (
                    packet["user"], packet["organization"], packet["workspace"],
                )):
            raise PermissionError("hosted Main scope changed")
        return context

    try:
        context = await asyncio.to_thread(current_context)
        result = await run_scoped_workspace_turn(
            context, packet["session"], packet["message"], packet["request"],
            expected_model=packet["model"], hosted_grant=grant,
            **({"filex_session": packet["token"]} if os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") == "1" else {}),
            **({"on_delta": on_delta} if on_delta is not None else {}),
        )
        return {"status": "completed", "result": result}
    except PermissionError:
        return {"status": "denied"}
    except HTTPException as exc:
        return {"status": "unavailable" if exc.status_code >= 500 else "conflict"}
    except (KeyError, ValueError):
        return {"status": "conflict"}


WINGMAN_TOOL_KIND = "winman-hosted-tool-v1"


def _wingman_tool_failure(phase, error):
    """Return the controlled Cloud failure contract without request or credential data."""
    import traceback

    code = getattr(error, "code", type(error).__name__)
    status = getattr(error, "status", None)
    retryable = getattr(error, "retryable", False)
    diagnostics = getattr(error, "diagnostics", {})
    frames = traceback.extract_tb(error.__traceback__)
    origin = "unknown"
    if frames:
        frame = frames[-1]
        origin = f"{os.path.basename(frame.filename)}:{frame.name}"
    chain = []
    seen = {id(error)}
    cause = error.__cause__ or error.__context__
    while cause is not None and id(cause) not in seen and len(chain) < 4:
        seen.add(id(cause))
        chain.append(type(cause).__name__)
        cause = cause.__cause__ or cause.__context__
    _logger.warning(
        "Wingman tool execution failed phase=%s code=%s status=%s retryable=%s operation=%s cause=%s",
        phase, code, status, retryable,
        diagnostics.get("operation", "unknown"), diagnostics.get("cause", "unknown"),
    )
    return {
        "status": "denied", "phase": phase, "category": type(error).__name__, "code": code,
        "operation": diagnostics.get("operation", "unknown"),
        "cause": diagnostics.get("cause", "unknown"),
        "origin": origin, "exception_chain": chain,
    }


async def handle_wingman_tool_turn(packet):
    """Recheck a live native Wingman admission before entering the shared tool loop."""
    import threading
    from dataclasses import replace

    from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
    from agents.hosted_terminal import run_hosted_agent_turn
    from agents.model_gateway.selection import protected_workspace_inference_url
    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_delegation import (
        read_delegation_model_pointer, read_scoped_wingman_admission,
        require_wingman_enabled, resolve_delegation_origin,
    )
    from gateway.execution_boundary import ExecutionBoundaryRequest

    fields = {"kind", "token", "session", "admission", "grant", "history"}
    grant = packet.get("grant")
    if (set(packet) != fields or packet["kind"] != WINGMAN_TOOL_KIND
            or any(not isinstance(packet[key], str) or not packet[key] for key in ("token", "session", "admission"))
            or len(packet["token"]) > 8192 or len(packet["session"]) > 240
            or not re.fullmatch(r"[a-f0-9]{32}", packet["admission"])
            or not isinstance(grant, dict) or set(grant) != {"model", "api_key", "account_id", "capability_revision"}
            or any(not isinstance(value, str) or not 0 < len(value) <= 4096 for value in grant.values())
            or not grant["api_key"].startswith("smg_")
            or not isinstance(packet["history"], list)
            or any(not isinstance(item, dict) or set(item) != {"role", "content"}
                   or item["role"] not in {"user", "assistant"} or not isinstance(item["content"], str)
                   for item in packet["history"])):
        return {"status": "denied"}

    cancelled = threading.Event()
    phase = "session"

    def execute():
        nonlocal phase
        import time

        execution_started = time.monotonic()

        def report_execution_phase(name):
            nonlocal phase
            phase = "execution_" + name
            os.write(2, (
                f"Wingman tool phase={phase} elapsed_seconds="
                f"{time.monotonic() - execution_started:.3f}\n"
            ).encode())

        payload = decode_vt_session_token(packet["token"])
        if payload is None:
            raise PermissionError("current signed Wingman request required")
        context = _context_from_identity_payload(payload, check_session=True)
        if not context.authenticated or context.membership_status != "active":
            raise PermissionError("current signed Wingman owner required")
        phase = "admission"
        require_wingman_enabled(context, initialized=True)
        with open_wingman_session_db(context) as db:
            envelope, _ = read_scoped_wingman_admission(
                context, db, packet["admission"], session_id=packet["session"], require_started=True,
            )
        if envelope["kind"] != "winman-chat.v1":
            raise PermissionError("ordinary native Wingman tool admission required")
        phase = "assignment_origin"
        origin = resolve_delegation_origin(context, envelope["original_conversation"]["session_key"])
        if origin != envelope["original_conversation"]:
            raise PermissionError("native Wingman origin changed")
        phase = "assignment_pointer"
        pointer = read_delegation_model_pointer(context, origin)
        cloud = pointer["semantier_cloud"]
        if pointer != envelope["model_pointer"]:
            raise PermissionError("native Wingman model pointer changed")
        phase = "assignment_grant"
        if (pointer["model"] != grant["model"]
                or any(cloud[key] != grant[key] for key in ("account_id", "capability_revision"))):
            raise PermissionError("native Wingman tool assignment changed")
        phase = "boundary"
        boundary = SemantierExecutionBoundaryProvider().resolve(ExecutionBoundaryRequest(
            source="gateway_runner", session_id=packet["session"],
            user_id=context.user_id, workspace_id=context.workspace_id,
            metadata={"transport": "embedded_winman"},
        ))
        if (boundary is None or boundary.paths.hermes_home is None
                or boundary.paths.hermes_home.resolve() != context.hermes_home.resolve()):
            raise PermissionError("native Wingman execution boundary unavailable")
        boundary = replace(boundary, policy=replace(
            boundary.policy, allowed_tool_names=("terminal",), provider_fallback_enabled=False,
        ))
        runs = boundary.paths.runs_root
        if runs not in boundary.policy.allowed_write_roots or runs.resolve() != runs:
            raise PermissionError("invalid native Wingman run root")
        runs.mkdir(parents=True, exist_ok=True)
        route = {**grant, "base_url": protected_workspace_inference_url() + "/v1"}
        admission = packet["admission"]
        phase = "execution"
        message, usage = run_hosted_agent_turn(
            boundary, route=route, message=envelope["instruction"],
            history=packet["history"], cancelled=cancelled,
            task_context={"task_id": admission, "run_id": admission, "root_run_id": origin["session_id"]},
            filex_session=packet["token"], on_phase=report_execution_phase,
        )
        return {"status": "completed", "response": message, "usage": usage}

    try:
        return await asyncio.to_thread(execute)
    except (PermissionError, ValueError, KeyError, HTTPException) as error:
        if isinstance(error, PermissionError):
            _logger.warning("Wingman tool admission refused phase=%s reason=%s", phase, str(error))
        elif getattr(error, "code", None):
            return _wingman_tool_failure(phase, error)
        return {"status": "denied", "phase": phase, "category": type(error).__name__}
    finally:
        cancelled.set()
