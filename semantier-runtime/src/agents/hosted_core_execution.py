"""Core Chat admission and control over the private agent-execution socket."""

import asyncio
import hashlib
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
    from agents.model_gateway.task_authority import split_inference
    from agents.task_api import validate_task_context, validate_task_identity

    split_submit = packet['operation'] == 'submit' and split_inference()

    def resolve_context():
        payload = decode_vt_session_token(packet["token"])
        if payload is None:
            raise PermissionError("Current signed execution session required")
        context = _context_from_identity_payload(payload, check_session=True)
        if split_submit:
            validate_task_identity(context)
        else:
            context = validate_task_context(context, hosted=True)
        if (context.user_id, context.organization_id, context.workspace_id) != (
            packet["user"], packet["organization"], packet["workspace"],
        ):
            raise PermissionError("Hosted execution scope changed")
        if split_submit:
            from agents.managed_model_grant import ordinary_core_chat_work
            from services.core_work_service import CoreWorkService

            with scheduler_storage(context, workspace=True):
                work = CoreWorkService()._load(context, packet["work"])["input"]
            if ordinary_core_chat_work(work):
                from agents.auth_db_postgres import connection
                from agents.sessiondb_dev_selector import _registered_active_workspace_scope

                home = context.hermes_home.resolve()
                if context.workspace_root.resolve() != home:
                    raise PermissionError("Hosted execution workspace binding changed")
                with connection() as identity:
                    _registered_active_workspace_scope(
                        identity, user_id=context.user_id, workspace_id=context.workspace_id,
                        organization_id=context.organization_id, home=home,
                    )
                # The Application grant binds this exact turn and payer before reservation.
                return context
            return validate_task_context(context, hosted=True)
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


MAIN_INFERENCE_KIND = "main-inference-v1"
KNOWLEDGE_FORMATION_MODEL = "deepseek-v4.1-flash-1017-wingman-document"
KNOWLEDGE_FORMATION_STREAM_TIMEOUT = 240
# Reserve time for startup, serialization and durable completion outside the stream.
TEXT_DECISION_WORKER_TIMEOUT = 210
TEXT_DECISION_LEASE = TEXT_DECISION_WORKER_TIMEOUT + 30


def main_chat_timeout(packet):
    from agents.hosted_main_goal import HOSTED_GOAL_TIMEOUT, goal_arguments

    message = packet.get("message")
    if isinstance(message, str) and goal_arguments(message) is not None:
        return HOSTED_GOAL_TIMEOUT
    options = packet.get("options")
    if (isinstance(options, dict) and options.get("selected_text") is True
            and options.get("decision_advice") is True and options.get("max_model_requests") == 1):
        return TEXT_DECISION_WORKER_TIMEOUT
    grant = packet.get("grant") or packet.get("route")
    if (packet.get("stream") is True and isinstance(grant, dict)
            and grant.get("model") == KNOWLEDGE_FORMATION_MODEL):
        return KNOWLEDGE_FORMATION_STREAM_TIMEOUT
    return 90


def _main_session_grant(context, session_id, expected_model, *, include_history=False, require_default=False):
    from agent.secret_scope import build_profile_secret_scope
    from agents.chat_execution_transport import protected_workspace_session_grant
    from agents.sessiondb_dev_selector import open_workspace_session_db

    with open_workspace_session_db(context, read_only=True) as db:
        session = db.get_session(session_id)
        if (not session or (require_default and session.get("profile_name")) or session.get("user_id") != context.user_id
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
            **({"history": db.get_messages_as_conversation(session_id),
                "profile_name": session.get("profile_name")} if include_history else {}),
        }


async def hosted_main_profile_options(profile_name, route, approval_mode):
    if bool(profile_name) != (approval_mode is None):
        raise PermissionError("hosted Workspace approval scope changed")
    options = {"main_approval_mode": approval_mode}
    if profile_name == "knowledge-formation":
        from agents.webapi.agent_profile_market import published_profile_instructions

        instructions = await asyncio.to_thread(published_profile_instructions, profile_name)
        if instructions:
            options["profile_instructions"] = instructions
        if route["model"] == KNOWLEDGE_FORMATION_MODEL:
            # Eight native iterations and one final summary share one send limit.
            options["max_model_requests"] = 9
            route = {**route, "enable_thinking": False}
    return route, options


def _signed_main_context(packet):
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


async def dispatch_main_chat(request, context, session_id, request_id, message, *, expected_model, on_delta=None,
                             decision_context=None, workbench_context=None, branch_selection=None,
                             workbench_suggestions=False, tender_journey_selection=None, tender_presend_revision=None,
                             text_presend_context=None):
    """Own SessionDB on Runtime and dispatch only admitted computation to the worker."""
    from agents.chat_execution_transport import run_scoped_workspace_turn
    from agents.sessiondb_dev_inference import _PACKET_LIMIT
    from agents.wingman_inference_service import dispatch

    token = request.cookies.get(VT_SESSION_COOKIE)
    if not token:
        raise HTTPException(401, "Current hosted execution session required")
    inspecting_text = text_presend_context is not None
    text_binding = None
    if isinstance(decision_context, dict) and "text_binding" in decision_context:
        from services.workspace_text_evidence import TextBinding
        decision_context = dict(decision_context)
        text_binding = TextBinding.model_validate(decision_context.pop("text_binding"))
        if (set(decision_context) != {"context_graph", "bounds"} or inspecting_text
                or expected_model is not None or workbench_context is not None or workbench_suggestions
                or tender_journey_selection is not None or on_delta is not None or branch_selection is not None
                or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
                or os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1"):
            raise HTTPException(400, "Invalid text decision turn")
        expected_model = text_binding.model
    if inspecting_text and (tender_presend_revision is not None or tender_journey_selection is not None
            or on_delta is not None or decision_context is not None or workbench_context is not None
            or branch_selection is not None or workbench_suggestions or message.lstrip().startswith("/")
            or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
            or os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1"):
        raise HTTPException(400, "Invalid text inspection")
    presend = inspecting_text or tender_presend_revision is not None
    if not inspecting_text and presend and (tender_journey_selection is None or not expected_model or on_delta is not None
                    or decision_context is not None or workbench_context is not None or branch_selection is not None
                    or workbench_suggestions or message.lstrip().startswith("/")
                    or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"):
        raise HTTPException(400, "Tender pre-send requires a selected DEVELOPMENT turn")
    try:
        grant = await asyncio.to_thread(
            _main_session_grant, context, session_id, expected_model,
            **({"require_default": True} if inspecting_text or text_binding else {"include_history": True} if presend else {}),
        )
    except PermissionError:
        raise HTTPException(403, "Hosted Workspace model grant unavailable") from None

    from contracts.decision_trajectory_projection import TenderSameSessionContinuationV1

    focused_continuation = isinstance(decision_context, TenderSameSessionContinuationV1)
    if focused_continuation:
        from agents.hosted_main_goal import goal_arguments

        if grant["model"] != KNOWLEDGE_FORMATION_MODEL:
            raise HTTPException(409, "Tender continuation model changed")
        if (on_delta is not None or workbench_suggestions or branch_selection is not None
                or goal_arguments(message) is not None or message.split()[:1] == ["/followup"]):
            raise HTTPException(400, "Tender continuation requires an ordinary text question")
    resolved_context = None
    source_context = text_presend_context if inspecting_text else workbench_context
    if decision_context is not None:
        from agents.core_decision_context import resolve_core_decision_context

        resolved_context = await asyncio.to_thread(
            resolve_core_decision_context, context, decision_context, message,
            session_id=session_id, request_id=request_id,
        )
        from services.workspace_text_context import VERSION
        if (resolved_context.graph.world.reasoning_version == VERSION) != (text_binding is not None):
            raise HTTPException(409, "Decision source binding required")
        if text_binding:
            from agents.workspace_text_history import verify_text_turn
            if any(grant[key] != getattr(text_binding, key) for key in ("model", "account_id", "capability_revision")):
                raise HTTPException(409, "Decision model assignment changed")
            try:
                await asyncio.to_thread(verify_text_turn, context, session_id, request_id, message,
                                        text_binding, resolved_context)
            except (ValueError, PermissionError):
                raise HTTPException(409, "Decision sources changed") from None
        source_context = resolved_context.payload

    tender_turn = None
    if tender_journey_selection is not None:
        if resolved_context is not None or workbench_context is not None or branch_selection is not None:
            raise HTTPException(400, "Tender correction requires its own protected hosted turn")
        from agents.protected_tender_turn import SelectedTenderTurn
        from agents.tender_journey_tool_api import TenderJourneyToolAPI
        from services.runtime_errors import RuntimeContextError

        api = TenderJourneyToolAPI(context=context, session_ref=session_id)
        try:
            selected_head = await api.read_selected(
                journey_id=tender_journey_selection.journey_id,
                **({"expected_revision": tender_presend_revision} if presend else {}),
            )
        except (KeyError, PermissionError, RuntimeContextError):
            raise HTTPException(403, "Tender journey is not selected in this signed session") from None
        except ValueError:
            raise HTTPException(409, "Selected Tender journey revision changed") from None
        tender_turn = SelectedTenderTurn(api, journey_id=selected_head.journey_id,
                                         revision=selected_head.revision, request_id=request_id)
        source_context = json.dumps({"selected_tender_journey": selected_head.journey_id,
                                     "revision": selected_head.revision}, separators=(",", ":"))

    suggestion_prompt = None
    if workbench_suggestions:
        from prompts.loader import load_repo_prompt

        suggestion_prompt = load_repo_prompt("chat/workbench-suggestions.md", allowed_namespace="chat").text

    async def refuse_presend_action(_arguments):
        return {"error": "TENDER_PRESEND_ACTION_REFUSED"}

    async def infer(selected, prompt, history, task_context, options, delta):
        answer_stream = None
        if suggestion_prompt is not None:
            from agents.workbench_suggestions import AnswerStream

            instructions = "\n\n".join(filter(None, (options.get("profile_instructions"), suggestion_prompt)))
            options = {**options, "profile_instructions": instructions}
            if delta is not None:
                answer_stream = AnswerStream(delta)
                delta = answer_stream.push
        if tender_turn is not None:
            try:
                await tender_turn.api.read_selected(journey_id=tender_turn.journey_id, expected_revision=tender_turn.revision)
            except (KeyError, PermissionError, ValueError, RuntimeContextError):
                raise HTTPException(409, "Selected Tender journey changed before dispatch") from None
            prompt = f"{prompt}\n\n{source_context}"
            options = {**options, "selected_tender": True}
            if presend:
                options["max_model_requests"] = 0
        elif source_context is not None:
            prompt = f"{prompt}\n\n{source_context}"
            options = {**options, "decision_advice": True}
            if inspecting_text:
                options.update(max_model_requests=0, selected_text=True)
            elif text_binding:
                history = []
                options.update(max_model_requests=1, selected_text=True)
            elif focused_continuation:
                options["max_model_requests"] = 1
            elif resolved_context is not None and isinstance(decision_context, dict):
                graph = resolved_context.graph
                if (
                    graph.world.reasoning_version == "tender-document-source-context.v1"
                    and graph.world.source_graph.artifact_kind == "workspace_artifact_preparation"
                    and len(graph.assertions) == 1
                    and decision_context.get("assertion_ids") == [graph.assertions[0].assertion_id]
                ):
                    options["max_model_requests"] = 1
        payload = {
            "kind": MAIN_INFERENCE_KIND, "token": token, "user": context.user_id,
            "organization": context.organization_id, "workspace": context.workspace_id,
            "session": session_id, "message": prompt, "history": history, "route": selected,
            "task_context": task_context, "options": options, "stream": delta is not None,
        }
        packet = json.dumps(payload, ensure_ascii=False).encode()
        if len(packet) >= _PACKET_LIMIT:
            raise HTTPException(413, "Hosted Workspace history is too large")
        tender_action = None
        if tender_turn is not None:
            tender_action = refuse_presend_action if presend else tender_turn.invoke
        try:
            timeout = main_chat_timeout({"message": message, "grant": grant,
                                         "stream": delta is not None, "options": options})
            reply = json.loads(await dispatch(
                packet, on_delta=delta, timeout=timeout + (10 if text_binding else 2),
                **({"on_tender_action": tender_action} if tender_action is not None else {}),
            ))
        except (OSError, RuntimeError, ValueError) as exc:
            if text_binding:
                _logger.warning("Decision worker handoff failed category=%s", type(exc).__name__)
            raise HTTPException(503, "Hosted Workspace execution unavailable") from None
        if presend:
            from agents.protected_tender_turn import TOOL

            receipt = reply.get("receipt") if isinstance(reply, dict) else None
            if (not isinstance(receipt, dict) or reply.get("status") != "presend"
                    or reply.get("session") != session_id
                    or receipt.get("tool_names") != ([] if inspecting_text else [TOOL])
                    or (inspecting_text and receipt.get("user_hash") != hashlib.sha256(prompt.encode()).hexdigest())
                    or type(receipt.get("provider_requests")) is not int or receipt["provider_requests"] != 0
                    or any(not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get(field)))
                           for field in ("request_body_sha256", "messages_hash", "tools_hash"))
                    or any(receipt.get(field) != selected[field]
                           for field in ("model", "account_id", "capability_revision"))):
                raise HTTPException(503, "Hosted pre-send receipt unavailable")
            if inspecting_text:
                return reply
            return {**reply, "journey_id": tender_turn.journey_id, "revision": tender_turn.revision}
        if (not isinstance(reply, dict) or reply.get("status") != "completed"
                or not isinstance(reply.get("response"), str) or not isinstance(reply.get("usage"), dict)):
            raise HTTPException(503, "Hosted Workspace execution unavailable")
        if answer_stream is not None:
            answer_stream.finish()
        return reply["response"], reply["usage"]

    if presend:
        from agents.model_gateway.selection import protected_workspace_inference_url

        route = {**{key: grant[key] for key in ("model", "api_key", "account_id", "capability_revision")},
                 "base_url": protected_workspace_inference_url() + "/v1"}
        route, options = await hosted_main_profile_options(None if inspecting_text else grant["profile_name"], route, grant["approval_mode"])
        task_context = {"task_id": request_id, "root_run_id": request_id, "run_id": request_id}
        return await infer(route, message, [] if inspecting_text else grant["history"], task_context, options, None)

    result = await run_scoped_workspace_turn(
        context, session_id, message, request_id, expected_model=expected_model, on_delta=on_delta,
        hosted_grant={**grant, "selected_text": True} if text_binding else grant,
        hosted_inference=infer,
        **({"source_history_message_ids": resolved_context.source_history_message_ids} if focused_continuation else {}),
        **({"source_context": source_context} if source_context is not None else {}),
        **({"assistant_workbench_context": workbench_context} if workbench_context is not None else {}),
        **({"branch_selection": branch_selection} if branch_selection is not None else {}),
        **({"workbench_suggestions": True} if suggestion_prompt is not None else {}),
    )
    # Optional advisory producer runs only at the actual signed native completion.
    # A plugin error cannot alter the committed chat or its retry semantics.
    try:
        from agents.context_aware_next_prompt import after_hosted_completion
        await after_hosted_completion(context, request, session_id, request_id, message, result, grant, resolved_context)
    except Exception as error:
        _logger.info("Next-Prompt unavailable category=%s", type(error).__name__)
    if resolved_context is None or not isinstance(result, dict) or not result.get("choices"):
        return result

    # The native effect receipt and SessionDB row are already committed. This
    # derived projection is idempotent and cannot change chat retry semantics.
    from agents.chat_request_effect import ChatRequestEffect
    from agents.hermes_boundary_provider import durable_request_metadata

    metadata = durable_request_metadata(request_id, message)
    guard = None
    try:
        guard = await asyncio.to_thread(ChatRequestEffect, {
            "user_id": context.user_id, "workspace_id": context.workspace_id,
            "hermes_home": context.hermes_home, "session_id": session_id,
            "request_metadata": metadata, "expected_model": expected_model,
            "source_context": source_context,
        }, request_context=context)
        from agents.core_decision_context import publish_core_decision_context_basis

        row = await asyncio.to_thread(guard.completed_native_row)
        basis = await asyncio.to_thread(
            publish_core_decision_context_basis, context, session_id, row["id"],
            resolved_context.working_context, message,
        )
        result["continuation_basis"] = basis.pin().model_dump(mode="json")
        if text_binding:
            _logger.info("Decision basis published request=%s", request_id)
        if resolved_context.formation_pin is not None:
            result["decision_context_formation"] = resolved_context.formation_pin.model_dump(mode="json")
    except Exception as error:
        _logger.warning("Core continuation checkpoint unavailable category=%s", type(error).__name__)
    finally:
        if guard is not None:
            await asyncio.to_thread(guard.close)
    return result


async def handle_main_inference(packet, *, on_delta=None, on_tender_action=None, on_text_response=None):
    """Execute an admitted Main turn without opening a session store."""
    from dataclasses import replace
    from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
    from agents.hosted_terminal import HostedPresendStopped, run_hosted_agent_turn
    from gateway.execution_boundary import ExecutionBoundaryRequest

    try:
        if (set(packet) != {"kind", "token", "user", "organization", "workspace", "session",
                            "message", "history", "route", "task_context", "options", "stream"}
                or packet["kind"] != MAIN_INFERENCE_KIND
                or not isinstance(packet["history"], list)
                or not isinstance(packet["message"], str)
                or not packet["session"].startswith(packet["workspace"] + ":")):
            return {"status": "denied"}
        context = await asyncio.to_thread(_signed_main_context, packet)
        boundary = await asyncio.to_thread(SemantierExecutionBoundaryProvider().resolve, ExecutionBoundaryRequest(
            source="api_server", session_id=packet["session"], user_id=context.user_id,
            workspace_id=context.workspace_id, metadata={"transport": "scoped_workspace"},
        ), admitted_main=True)
        if (boundary is None or boundary.user_id != context.user_id
                or boundary.workspace_id != context.workspace_id or boundary.session_id != packet["session"]
                or boundary.paths.hermes_home is None
                or boundary.paths.hermes_home.resolve() != context.hermes_home.resolve()):
            raise PermissionError("scoped Workspace execution boundary mismatch")
        from agents.protected_tender_turn import TOOL

        selected_tender = type(packet["options"]) is dict and packet["options"].get("selected_tender") is True
        if selected_tender != (on_tender_action is not None):
            raise PermissionError("Selected Tender tool transport was not admitted")
        boundary = replace(boundary, policy=replace(
            boundary.policy, allowed_tool_names=(TOOL,) if selected_tender else ("terminal",),
            provider_fallback_enabled=False,
        ))
        runs = boundary.paths.runs_root
        if runs not in boundary.policy.allowed_write_roots or runs.resolve() != runs:
            raise PermissionError("invalid hosted Workspace run root")
        runs.mkdir(parents=True, exist_ok=True)
        allowed = {"main_approval_mode", "max_model_requests", "profile_instructions", "decision_advice", "selected_tender", "selected_text"}
        options = dict(packet["options"]) if isinstance(packet["options"], dict) else packet["options"]
        if (not isinstance(options, dict) or set(options) - allowed
                or ("decision_advice" in options and options["decision_advice"] is not True)
                or ("selected_tender" in options and not selected_tender)
                or (selected_tender and options.get("decision_advice"))):
            return {"status": "denied"}
        options.pop("selected_tender", None)
        max_requests = options.get("max_model_requests")
        selected_text = options.pop("selected_text", False)
        if type(selected_text) is not bool or (selected_text and (
                not options.get("decision_advice") or type(max_requests) is not int
                or max_requests not in (0, 1) or packet["history"] or packet["stream"] is not False
                or options.get("profile_instructions"))):
            return {"status": "denied"}
        presend = (selected_tender or selected_text) and type(max_requests) is int and max_requests == 0
        if presend and not selected_tender and packet["history"]:
            return {"status": "denied"}
        if presend and packet["stream"] is not False:
            return {"status": "denied"}
        cancelled = asyncio.Event()
        loop = asyncio.get_running_loop()

        def delta(text):
            if text and not cancelled.is_set():
                loop.call_soon_threadsafe(on_delta, text)

        route = packet["route"]
        if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
            from agents.model_gateway.selection import protected_workspace_inference_url

            # Runtime and the worker can reach protected Inference at different addresses.
            route = {**route, "base_url": protected_workspace_inference_url() + "/v1"}
        def call_selected(arguments):
            if presend:
                raise PermissionError("pre-send cannot execute a Tender action")
            if cancelled.is_set():
                raise InterruptedError("Selected Tender turn cancelled")
            return asyncio.run_coroutine_threadsafe(on_tender_action(arguments), loop).result()

        owner = asyncio.create_task(asyncio.to_thread(
            run_hosted_agent_turn, boundary, route=route, message=packet["message"],
            history=packet["history"], cancelled=cancelled, task_context=packet["task_context"],
            on_delta=delta if on_delta else None,
            filex_session=packet["token"] if not selected_text and not selected_tender and os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") == "1" else None,
            **({"selected_tender_action": call_selected} if selected_tender else {}),
            **({"capture_presend": True} if presend else {}),
            **({"selected_text": True} if selected_text else {}),
            **({"on_text_response": on_text_response}
               if selected_text and not presend and on_text_response else {}),
            **options,
        ))
        try:
            response, usage = await asyncio.shield(owner)
        except HostedPresendStopped as stop:
            if not presend:
                return {"status": "denied"}
            return {"status": "presend", "session": packet["session"], "receipt": stop.receipt}
        except asyncio.CancelledError:
            cancelled.set()
            await asyncio.gather(owner, return_exceptions=True)
            raise
        if presend:
            return {"status": "denied"}
        return {"status": "completed", "response": response, "usage": usage}
    except (PermissionError, ValueError, KeyError, TypeError, HTTPException):
        return {"status": "denied"}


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
