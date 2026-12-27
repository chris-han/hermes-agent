"""Own a worker lease through response completion, disconnect or deadline."""
import asyncio
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import os
import re
from fastapi import HTTPException
from starlette.background import BackgroundTasks
from agents.chat_execution_pool import ChatQueueFull
from starlette.responses import StreamingResponse


class TutorProfileRejectedBeforePost(HTTPException):
    """The scoped transport rejected the capability profile before opening a chat request."""


def is_release_smoke_request(request_id):
    return isinstance(request_id, str) and request_id.startswith('ecs-release-smoke-')


def require_qualified_chat_transport():
    """Reject shared chat before any DEVELOPMENT PostgreSQL turn preparation."""
    from agents.sessiondb_dev_selector import development_postgres_sessiondb

    if development_postgres_sessiondb():
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")


def isolated_chat_turn(function=None, *, stream=False):
    if function is None:
        return lambda actual: isolated_chat_turn(actual, stream=stream)

    async def execute_once(**kwargs):
        # Explicit rollout switch; protocol-only tests can exercise the old transport.
        if os.environ.get('SEMANTIER_CHAT_PROCESS_ISOLATION','false').lower() not in {'1','true','yes'}:
            return await function(**kwargs)
        from agents.hermes_embedded_api import get_embedded_hermes_api_service
        owner = get_embedded_hermes_api_service()
        await owner.ensure_started()
        pool = owner.chat_execution_pool()
        try:
            lease = await pool.acquire(kwargs.get('workspace_id'),kwargs['session_id'])
        except (TimeoutError, ChatQueueFull) as exc:
            raise HTTPException(503,str(exc) if isinstance(exc,ChatQueueFull) else 'CHAT_EXECUTION_QUEUE_TIMEOUT') from exc
        try:
            async with asyncio.timeout(lease.remaining):
                response = await function(**kwargs,_execution_service=lease)
        except BaseException as exc:
            await asyncio.shield(lease.close())
            if isinstance(exc,TimeoutError):
                raise HTTPException(504,'CHAT_TURN_TIMEOUT') from exc
            raise
        if not isinstance(response,StreamingResponse):
            await lease.close()
            return response
        original = response.body_iterator
        async def stream():
            try:
                async with asyncio.timeout(lease.remaining):
                    async for chunk in original:
                        yield chunk
            except TimeoutError:
                payload=json.dumps({'error':{'code':'CHAT_TURN_TIMEOUT','message':'Chat execution exceeded its deadline.'},'choices':[{'index':0,'delta':{},'finish_reason':'error'}]})
                yield f'event: error\ndata: {payload}\n\n'.encode()
            finally:
                try:
                    if hasattr(original,'aclose'):
                        await original.aclose()
                finally:
                    await asyncio.shield(lease.close())
        response.body_iterator = stream()
        background = BackgroundTasks()
        background.add_task(lease.close)
        if response.background is not None:
            background.add_task(response.background)
        response.background = background
        return response
    @wraps(function)
    async def execute(**kwargs):
        require_qualified_chat_transport()
        metadata = kwargs.get('request_metadata') or {}
        if not metadata.get('durable_request_id'):
            return await execute_once(**kwargs)
        from agents.chat_request_effect import ChatRequestEffect
        guard = await asyncio.to_thread(ChatRequestEffect, kwargs)
        try:
            replay = await asyncio.to_thread(guard.claim_or_replay)
            if replay is not None:
                if not stream:
                    guard.close()
                    return replay, guard.session_id
                chunk = {**replay, 'object':'chat.completion.chunk', 'choices':[
                    {'index':0,'delta':replay['choices'][0]['message'],'finish_reason':'stop'}]}
                guard.close()
                return StreamingResponse(iter(['data: '+json.dumps(chunk)+'\n\ndata: [DONE]\n\n']),
                                         media_type='text/event-stream')
            response = await execute_once(**kwargs)
        except BaseException:
            await asyncio.to_thread(guard.uncertain)
            guard.close()
            raise
        if not isinstance(response, StreamingResponse):
            try:
                data, _ = response
                if (data.get('hermes') or {}).get('completed') is False:
                    raise HTTPException(409, {
                        'code': 'CHAT_EXECUTION_INCOMPLETE',
                        'message': 'Chat execution did not complete',
                        'session_id': guard.session_id,
                        'request_id': metadata['durable_request_id'],
                        'retry_safe': False,
                        'response': data,
                    })
                await asyncio.to_thread(guard.complete, data['choices'][0]['message']['content'],
                                        completion_id=data.get('id'), usage=data.get('usage'))
                return response
            finally:
                await asyncio.to_thread(guard.uncertain)
                guard.close()
        original = response.body_iterator
        async def durable_stream():
            import codecs
            decoder = codecs.getincrementaldecoder('utf-8')()
            buffer, text, stopped, failed, finished = '', '', False, False, False
            completion_id, usage = None, None
            try:
                async for chunk in original:
                    buffer += chunk if isinstance(chunk, str) else decoder.decode(chunk)
                    blocks = buffer.split('\n\n'); buffer = blocks.pop()
                    for block in blocks:
                        for line in block.splitlines():
                            if not line.startswith('data:'):
                                continue
                            data = line[5:].strip()
                            if data == '[DONE]':
                                if stopped and not failed:
                                    await asyncio.to_thread(guard.complete, text,
                                        completion_id=completion_id, usage=usage)
                                    finished = True
                                continue
                            try:
                                event = json.loads(data)
                            except ValueError:
                                continue
                            failed = failed or bool(event.get('error')) or (event.get('hermes') or {}).get('completed') is False
                            completion_id = event.get('id') or completion_id
                            usage = event.get('usage') or usage
                            for choice in event.get('choices', []):
                                text += (choice.get('delta') or {}).get('content') or ''
                                stopped = stopped or choice.get('finish_reason') == 'stop'
                                failed = failed or choice.get('finish_reason') == 'error'
                    yield chunk
            finally:
                if not finished:
                    await asyncio.to_thread(guard.uncertain)
                guard.close()
                if hasattr(original, 'aclose'):
                    await original.aclose()
        response.body_iterator = durable_stream()
        return response
    return execute


async def run_tutor_teaching_turn(context, session_id, messages, request_id):
    """Send only the installed teaching instructions and the selected source passages."""
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if (os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1"
            or not scoped_runtime_credentials_protected()):
        raise HTTPException(503, "Tutor protected inference unavailable")
    if ([item.get("role") for item in messages] != ["system", "user"]
            or any(not isinstance(item.get("content"), str) or not item["content"] for item in messages)):
        raise ValueError("Invalid Tutor teaching messages")
    message = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if len(message.encode()) > 64000:
        raise HTTPException(413, "Tutor teaching context too large")
    return await run_scoped_workspace_turn(context, session_id, message, request_id, tutor_turn=True)


async def run_scoped_workspace_turn(context, session_id, message, request_id, *, expected_model=None, on_delta=None,
                                    arming_issuer=None, tutor_turn=False, hosted_grant=None, hosted_inference=None,
                                    source_context=None, assistant_workbench_context=None, branch_selection=None,
                                    workbench_suggestions=False, source_history_message_ids=None):
    """Keep an admitted turn and all its off-loop work owned through cleanup."""
    cancelled = asyncio.Event()
    owner = asyncio.create_task(_run_scoped_workspace_turn(
        context, session_id, message, request_id, cancelled, expected_model, on_delta,
        **({"arming_issuer": arming_issuer} if arming_issuer is not None else {}),
        **({"tutor_turn": True} if tutor_turn else {}),
        **({"hosted_grant": hosted_grant} if hosted_grant is not None else {}),
        **({"hosted_inference": hosted_inference} if hosted_inference is not None else {}),
        **({"source_context": source_context} if source_context is not None else {}),
        **({"source_history_message_ids": source_history_message_ids} if source_history_message_ids is not None else {}),
        **({"assistant_workbench_context": assistant_workbench_context} if assistant_workbench_context is not None else {}),
        **({"branch_selection": branch_selection} if branch_selection is not None else {}),
        **({"workbench_suggestions": True} if workbench_suggestions else {}),
    ))
    try:
        return await asyncio.shield(owner)
    except asyncio.CancelledError:
        cancelled.set()
        while not owner.done():
            try:
                await asyncio.shield(owner)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not owner.cancelled():
            owner.exception()
        raise


def protected_workspace_session_grant(session, organization_id, secrets, *, expected_model=None):
    """Resolve the confirmed browser assignment using only its scoped profile grant."""
    from gateway.platforms.api_server import APIServerAdapter

    config = APIServerAdapter._parse_session_model_config((session or {}).get("model_config"))
    lock = config.get("browser_model_lock")
    options = lock.get("model_options") if isinstance(lock, dict) else None
    pointer = options.get("semantier_cloud") if isinstance(options, dict) else None
    if (not isinstance(pointer, dict) or lock.get("confirmed") is not True
            or lock.get("provider") != "semantier-cloud"
            or pointer.get("organization_id") != organization_id):
        raise PermissionError("scoped Workspace Cloud model unavailable")
    model, key_env = lock.get("model"), pointer.get("key_env")
    if (not isinstance(model, str) or not model
            or not isinstance(key_env, str) or not key_env.startswith("HERMES_CUSTOM_SEMANTIER_CLOUD_")
            or not all(isinstance(pointer.get(field), str) and pointer[field]
                       for field in ("account_id", "capability_revision"))):
        raise PermissionError("scoped Workspace Cloud model unavailable")
    if expected_model is not None and model != expected_model:
        raise HTTPException(409, "Composer model selection changed")
    token = (secrets or {}).get(key_env)
    if not isinstance(token, str) or not token.startswith("smg_"):
        raise PermissionError("scoped Workspace Cloud credential unavailable")
    return {"model": model, "api_key": token}, pointer


@contextmanager
def _workspace_profile_scope(home, *, hosted):
    """Bind a turn without running the Gateway CLI installer in the application process."""
    from pathlib import Path
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.terminal_scope import install_and_reset_profile_terminal_scope

    with ExitStack() as stack:
        stack.callback(reset_hermes_home_override, set_hermes_home_override(str(home)))
        secrets = {} if hosted else build_profile_secret_scope(Path(home))
        stack.callback(reset_secret_scope, set_secret_scope(secrets, profile_home=str(home)))
        stack.enter_context(install_and_reset_profile_terminal_scope(Path(home)))
        yield


async def _run_scoped_workspace_turn(context, session_id, message, request_id, cancelled, expected_model=None,
                                     on_delta=None, arming_issuer=None, tutor_turn=False, hosted_grant=None,
                                     hosted_inference=None, source_context=None, assistant_workbench_context=None, branch_selection=None,
                                     workbench_suggestions=False, source_history_message_ids=None):
    from dataclasses import replace
    from uuid import uuid4

    from agents.chat_request_effect import ChatRequestEffect
    from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider, durable_request_metadata
    from agents.persistent_work_command import ARM_COMMAND, is_arm_command
    from gateway.config import PlatformConfig
    from gateway.execution_boundary import ExecutionBoundaryRequest
    from gateway.platforms.api_server import APIServerAdapter

    from agents.hosted_main_goal import HOSTED_GOAL_TIMEOUT, goal_arguments, run_hosted_main_goal

    goal_command = goal_arguments(message)
    if goal_command is not None and hosted_grant is None:
        raise HTTPException(503, "Native goals require protected hosted Main")
    if hosted_grant is not None and os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") != "1":
        raise HTTPException(503, "Protected hosted Inference unavailable")
    if is_arm_command(message) and (os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1"
                                    or arming_issuer is None):
        raise HTTPException(403, "Signed scheduled Wingman work unavailable")
    metadata = durable_request_metadata(request_id, message)
    if not metadata:
        raise ValueError("scoped Workspace request identity required")
    guard = await asyncio.to_thread(ChatRequestEffect, {
        "user_id": context.user_id, "workspace_id": context.workspace_id,
        "hermes_home": context.hermes_home, "session_id": session_id,
        "request_metadata": metadata, "expected_model": expected_model,
        **({"source_context": source_context} if source_context is not None else {}),
        **({"assistant_workbench_context": assistant_workbench_context} if assistant_workbench_context is not None else {}),
        **({"branch_selection": branch_selection, "branch_text": message} if branch_selection is not None else {}),
    }, request_context=context)
    try:
        if cancelled.is_set():
            return None
        replay = await asyncio.to_thread(guard.claim_or_replay)
        if replay is not None or cancelled.is_set():
            return replay
        writer = guard.db
        boundary = SemantierExecutionBoundaryProvider().resolve(ExecutionBoundaryRequest(
            source="api_server", session_id=session_id, user_id=context.user_id,
            workspace_id=context.workspace_id, metadata={"transport": "scoped_workspace"},
        ))
        if (boundary is None or boundary.user_id != context.user_id
                or boundary.workspace_id != context.workspace_id or boundary.session_id != session_id
                or boundary.paths.hermes_home is None
                or boundary.paths.hermes_home.resolve() != writer.home.resolve()):
            raise PermissionError("scoped Workspace execution boundary mismatch")
        if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") == "1" and message.split()[:1] == ["/followup"]:
            from agents.persistent_work_command import READ, dispatch_main_command, parse_command

            try:
                command = parse_command(message)
                holder = "persistent-work:" + guard.attempt_id

                def complete_command():
                    if not writer.try_acquire_session_turn_lease(session_id, holder, ttl_seconds=120):
                        raise HTTPException(409, "Main conversation already has an active turn")
                    try:
                        if command[0] == ARM_COMMAND:
                            from agents.persistent_work_selection import admit_confirmed_selection

                            def issue(arming):
                                if expected_model is not None and expected_model != arming.model:
                                    raise HTTPException(409, "Composer model selection changed")
                                return arming_issuer(arming)

                            result = admit_confirmed_selection(
                                context, session_id, issuer=issue, **command[1],
                            )
                        else:
                            result = dispatch_main_command(context, boundary, request_id, *command)
                        if result.get("error"):
                            raise HTTPException(409, "Persistent work action could not complete")
                        work = result.get("work", result)
                        schedule = work["schedule"]
                        payload = {
                            "id": work["id"], "title": work["title"], "version": schedule["version"],
                            "scheduled_at": schedule["scheduled_at"], "phase": schedule["phase"],
                        }
                        if command[0] == ARM_COMMAND:
                            payload["scheduled_winman"] = {"supplier_ceiling_cny": "0.01"}
                        elif command[0] == READ:
                            from agents.persistent_work_readback import scheduled_continuation_readback

                            continuation = scheduled_continuation_readback(context, work)
                            if continuation is not None:
                                payload["scheduled_winman"] = continuation
                        response = json.dumps(payload, ensure_ascii=False)
                        writer.append_messages_batch(session_id, [
                            {"role": "user", "content": message, "display_metadata": guard.metadata},
                            {"role": "assistant", "content": response},
                        ], turn_lease_holder=holder)
                        guard.complete(response, completion_id="chatcmpl-" + uuid4().hex)
                    finally:
                        writer.release_session_turn_lease(session_id, holder)

                await asyncio.to_thread(complete_command)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            except PermissionError as exc:
                raise HTTPException(403, str(exc)) from exc
            return await asyncio.to_thread(guard.claim_or_replay)
        from agents.persistent_work_plugin import bind_main_request, protected_tools
        isolated_inference = os.environ.get("SEMANTIER_SESSIONDB_DEV_WORKSPACE_ISOLATED_INFERENCE") == "1"
        tools = () if isolated_inference else protected_tools(wingman=False)
        boundary = replace(boundary, policy=replace(
            boundary.policy, allowed_tool_names=tools, provider_fallback_enabled=False,
        ), audit_metadata={
            **boundary.audit_metadata, **metadata,
            "authority_source": "semantier_authenticated_context",
        })
        from hermes_cli.plugins_discovery import suppress_plugin_discovery

        with suppress_plugin_discovery(), _workspace_profile_scope(
                writer.home, hosted=hosted_grant is not None):
            adapter = APIServerAdapter(PlatformConfig(enabled=True), session_db=writer)
            try:
                session = await asyncio.to_thread(writer.get_session, session_id)
                if os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1":
                    from agent.secret_scope import current_secret_scope

                    secrets = current_secret_scope()
                    if hosted_grant is not None:
                        secrets = {hosted_grant["key_env"]: hosted_grant["api_key"]}
                    route, pointer = protected_workspace_session_grant(
                        session, context.organization_id, secrets, expected_model=expected_model,
                    )
                    if cancelled.is_set():
                        return None

                    if hosted_grant is not None:
                        if (route["model"] != hosted_grant["model"]
                                or any(pointer[key] != hosted_grant[key]
                                       for key in ("account_id", "capability_revision", "key_env"))):
                            raise PermissionError("hosted Workspace model grant changed")
                        if hosted_inference is None:
                            raise HTTPException(503, "Hosted Main computation transport unavailable")
                        from agents.model_gateway.selection import protected_workspace_inference_url

                        hosted_boundary = replace(boundary, policy=replace(
                            boundary.policy, allowed_tool_names=("terminal",),
                        ))
                        runs_root = hosted_boundary.paths.runs_root
                        if runs_root not in hosted_boundary.policy.allowed_write_roots or runs_root.resolve() != runs_root:
                            raise PermissionError("invalid hosted Workspace run root")
                        runs_root.mkdir(parents=True, exist_ok=True)
                        hosted_route = {
                            **route, "base_url": protected_workspace_inference_url() + "/v1",
                            "capability_revision": pointer["capability_revision"],
                            "account_id": pointer["account_id"],
                        }

                        from agents.hosted_core_execution import (
                            KNOWLEDGE_FORMATION_STREAM_TIMEOUT, TEXT_DECISION_LEASE, hosted_main_profile_options,
                        )

                        hosted_route, hosted_options = await hosted_main_profile_options(
                            session.get("profile_name"), hosted_route, hosted_grant["approval_mode"],
                        )
                        lease_seconds = TEXT_DECISION_LEASE if hosted_grant.get("selected_text") else 120
                        if "max_model_requests" in hosted_options and on_delta is not None:
                            lease_seconds = KNOWLEDGE_FORMATION_STREAM_TIMEOUT + 30

                        if goal_command is not None:
                            if session.get("profile_name"):
                                raise HTTPException(409, "Native goals require the default Main profile")
                            lease_seconds = HOSTED_GOAL_TIMEOUT + 30

                        async def call_hosted(selected, _session_id, prompt, history):
                            return await hosted_inference(selected, prompt, history, {
                                "task_id": guard.effect_id, "root_run_id": guard.effect_id,
                                "run_id": guard.attempt_id,
                            }, hosted_options, on_delta if goal_command is None else None)

                        async def call_goal(selected, _session_id, _message, history):
                            return await run_hosted_main_goal(
                                guard, hosted_boundary, selected, goal_command, history,
                                cancelled, call_hosted, on_delta,
                            )

                        return await _run_isolated_workspace_inference(
                            guard, hosted_route, message, cancelled,
                            call_hosted if goal_command is None else call_goal,
                            lease_seconds=lease_seconds,
                            **({"selected_text": True} if hosted_grant.get("selected_text") else {}),
                            source_history_message_ids=source_history_message_ids,
                            **({"workbench_suggestions": True} if workbench_suggestions else {}),
                        )

                    async def call_gateway(selected, scoped_session_id, prompt, history):
                        release_request = request_id if is_release_smoke_request(request_id) else None
                        return await _call_scoped_workspace_gateway(
                            selected, pointer, guard.effect_id, scoped_session_id, prompt, history,
                            on_delta=on_delta, release_request=release_request,
                            **({"tutor_turn": True} if tutor_turn else {}))

                    return await _run_isolated_workspace_inference(
                        guard, route, message, cancelled, call_gateway)
                lock = adapter._parse_session_model_config((session or {}).get("model_config")).get(
                    "browser_model_lock") or {}
                pointer = (lock.get("model_options") or {}).get("semantier_cloud") or {}
                if lock.get("confirmed") is not True or pointer.get("organization_id") != context.organization_id:
                    raise PermissionError("scoped Workspace Cloud model unavailable")
                runtime = adapter._runtime_request_from_persisted_session_lock(session, {})
                route = (runtime or {}).get("route") or {}
                if (route.get("_semantier_cloud_bound") is not True or route.get("provider") != "custom"
                        or not all(route.get(key) for key in ("model", "api_key", "base_url"))):
                    raise PermissionError("scoped Workspace Cloud model unavailable")
                if isolated_inference:
                    if cancelled.is_set():
                        return None
                    from agents.sessiondb_dev_inference import run_scoped_inference

                    return await _run_isolated_workspace_inference(
                        guard, route, message, cancelled, run_scoped_inference)
                history = await asyncio.to_thread(writer.get_messages_as_conversation, session_id)
                if cancelled.is_set():
                    return None
                with bind_main_request(boundary, context):
                    output, usage = await adapter._run_agent(
                        message, history, session_id=session_id, request_id=request_id,
                        requested_model=route["model"], requested_provider=route["provider"],
                        model_options=runtime["model_options"], route=route, confirmed_runtime_lock=True,
                        execution_boundary=boundary,
                    )
                response = output.get("final_response")
                if (output.get("session_id", session_id) != session_id or output.get("interrupted")
                        or output.get("error") or not isinstance(response, str) or not response):
                    raise RuntimeError("scoped Workspace turn did not complete")
                await asyncio.to_thread(guard.complete, response, completion_id="chatcmpl-" + uuid4().hex,
                                        usage=usage)
                return await asyncio.to_thread(guard.claim_or_replay)
            finally:
                await adapter.disconnect()
    except TutorProfileRejectedBeforePost:
        await asyncio.to_thread(guard.uncertain, 'tutor_profile_rejected_before_post')
        raise
    finally:
        try:
            await asyncio.to_thread(guard.uncertain)
        finally:
            guard.close()


async def _run_isolated_workspace_inference(
    guard, route, message, cancelled, invoke, *, lease_seconds=120, workbench_suggestions=False,
    source_history_message_ids=None, selected_text=False,
):
    await asyncio.to_thread(guard.acquire_isolated_turn, lease_seconds=lease_seconds)
    try:
        if cancelled.is_set():
            return None
        history = await asyncio.to_thread(
            guard.prepare_isolated_user_message, message,
            **({"source_history_message_ids": source_history_message_ids} if source_history_message_ids is not None else {}),
        )
        response, usage = await invoke(route, guard.session_id, message, history)
        if workbench_suggestions:
            from agents.workbench_suggestions import split_answer

            response, questions = split_answer(response, guard.metadata["durable_request_id"])
            if questions:
                guard.assistant_metadata = {
                    **(guard.assistant_metadata or {}), "interaction_workbench_branches": questions,
                }
        return await asyncio.to_thread(guard.finish_isolated_turn, response, usage,
                                       **({"selected_text": True} if selected_text else {}))
    finally:
        await asyncio.to_thread(guard.release_isolated_turn)


def resolve_core_release_grant(context, run_id, proof, *, recovery_proof=None, conversation=None):
    """Resolve a signed operator release against the current Workspace model."""
    import hmac

    from contracts.release_smoke import release_capability_revision, release_dispatch_signature, release_recovery_signature
    from agent.secret_scope import build_profile_secret_scope
    from hermes_cli.config import read_user_config_raw
    from runtime_paths import bind_workspace_env

    secret = os.environ.get('SEMANTIER_CORE_RELEASE_SMOKE_KEY', '')
    if (os.environ.get('SEMANTIER_TRUSTED_INFERENCE_SPLIT') != '1'
            or not re.fullmatch(r'[a-f0-9]{64}', secret)
            or not isinstance(proof, str) or not re.fullmatch(r'[a-f0-9]{64}', proof)):
        raise PermissionError('signed Core Chat release authorization required')
    revision = release_capability_revision(run_id)
    with bind_workspace_env(context.hermes_home):
        model = read_user_config_raw().get('model')
        if (not isinstance(model, dict) or model.get('provider') != 'semantier-cloud'
                or model.get('default') != 'qwen3.5-plus'
                or model.get('organization_id') != context.organization_id
                or model.get('capability_revision') != revision):
            raise PermissionError('confirmed release model assignment required')
        payer, key_env = model.get('account_id'), model.get('key_env')
        if (not isinstance(payer, str) or not payer
                or not isinstance(key_env, str) or not key_env.startswith('HERMES_CUSTOM_SEMANTIER_CLOUD_')):
            raise PermissionError('confirmed release payer and grant required')
        expected = release_dispatch_signature(bytes.fromhex(secret), run_id, user_id=context.user_id,
                    organization_id=context.organization_id, workspace_id=context.workspace_id, payer=payer)
        if not hmac.compare_digest(expected, proof):
            raise PermissionError('release authorization scope changed')
        if recovery_proof is not None:
            if not isinstance(recovery_proof, str) or not re.fullmatch(r'[a-f0-9]{64}', recovery_proof):
                raise PermissionError('signed release recovery authorization required')
            try:
                recovery = release_recovery_signature(bytes.fromhex(secret), run_id, conversation=conversation,
                    user_id=context.user_id, organization_id=context.organization_id, workspace_id=context.workspace_id, payer=payer)
            except ValueError as exc:
                raise PermissionError('release recovery scope changed') from exc
            if not hmac.compare_digest(recovery, recovery_proof):
                raise PermissionError('release recovery scope changed')
        token = build_profile_secret_scope(context.hermes_home).get(key_env)
        if not isinstance(token, str) or not token.startswith('smg_'):
            raise PermissionError('scoped release gateway credential unavailable')
    return {'model': model['default'], 'api_key': token}, {'account_id': payer, 'capability_revision': revision}


def _workspace_gateway_request(model, pointer, message, history, release_request=None):
    if release_request is not None:
        from contracts.release_smoke import release_capability_revision

        try:
            revision = release_capability_revision(release_request)
        except ValueError as exc:
            raise HTTPException(409, 'Invalid release smoke run identity') from exc
        if (revision != pointer['capability_revision'] or model != 'qwen3.5-plus'
                or history or len(message.encode()) > 128):
            raise HTTPException(409, 'Release smoke requires the pinned model and a new bounded text turn')
        return {'model': model, 'messages': [{'role': 'user', 'content': message}],
                'max_tokens': 16, 'enable_thinking': False}

    messages = []
    for item in history:
        if item.get('role') not in {'user', 'assistant'} or not isinstance(item.get('content'), str):
            raise HTTPException(409, 'Scoped Workspace inference requires a text-only conversation')
        messages.append({'role': item['role'], 'content': item['content']})
    messages.append({'role': 'user', 'content': message})
    return {'model': model, 'messages': messages, 'max_tokens': 256}


async def _call_scoped_workspace_gateway(
    route, pointer, request_id, session_id, message, history, *, on_delta=None, release_request=None, tutor_turn=False,
):
    """Invoke the protected native gateway using the session's invocation grant."""
    import httpx

    from agents.model_gateway.selection import protected_workspace_inference_url

    if tutor_turn and release_request is not None:
        raise HTTPException(409, 'Release smoke requires the bounded Workspace text turn')
    if tutor_turn:
        request = {"model": route["model"], "messages": json.loads(message)}
    else:
        request = _workspace_gateway_request(route['model'], pointer, message, history, release_request)
    stream_upstream = on_delta is not None and release_request is None
    if stream_upstream:
        request.update(stream=True, stream_options={'include_usage': True})
    headers = {
        'Authorization': f"Bearer {route['api_key']}",
        'Idempotency-Key': request_id,
        'X-Semantier-Session-Id': session_id,
        'X-Semantier-Account-Id': pointer['account_id'],
        'X-Semantier-Capability-Revision': pointer['capability_revision'],
        'Content-Type': 'application/json',
    }
    if release_request is not None:
        headers['X-Semantier-Run-Id'] = release_request
        headers['X-Semantier-Root-Run-Id'] = release_request
        headers['X-Semantier-Purpose'] = 'ecs-release-smoke'
    try:
        async with httpx.AsyncClient(
            base_url=protected_workspace_inference_url(), headers=headers,
            transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
            follow_redirects=False, trust_env=False, timeout=90.0,
        ) as client:
            async with asyncio.timeout(90):
                if tutor_turn:
                    catalog = await client.get('/api/cloud-provider/catalog', params={'account_id': pointer['account_id']})
                    if catalog.status_code != 200:
                        raise HTTPException(503, 'Tutor model profile unavailable')
                    profile = next((row for row in catalog.json()['data']
                                    if row.get('id') == route['model'] and row.get('account_id') == pointer['account_id']
                                    and row.get('revision') == pointer['capability_revision']), None)
                    if not profile or type(profile.get('max_output_tokens')) is not int or profile['max_output_tokens'] < 1:
                        raise TutorProfileRejectedBeforePost(409, 'Tutor model profile changed or unavailable')
                    request['max_tokens'] = min(1024, profile['max_output_tokens'])
                    if (profile.get('capabilities', {}).get('reasoning') is True
                            and 'enable_thinking' in profile.get('request_parameters', {}).get('reasoning_controls', [])):
                        request['enable_thinking'] = False
                payload = json.dumps(request, ensure_ascii=False).encode()
                if len(payload) > 1048576:
                    raise HTTPException(413, 'Scoped Workspace inference context is too large')
                async with client.stream('POST', '/v1/chat/completions', content=payload) as result:
                    if result.status_code in {401, 402, 403, 409, 413, 422, 429}:
                        raise HTTPException(result.status_code, f'Scoped Workspace Gateway declined the request (HTTP {result.status_code})')
                    if result.status_code != 200:
                        raise ValueError('Gateway transport failed')
                    if stream_upstream:
                        body = await _read_scoped_workspace_gateway_stream(result, on_delta)
                    else:
                        await result.aread()
                        body = result.json()
        choice = body['choices'][0]
        text = choice['message']['content']
        native = body['usage']
        usage = {'input_tokens': native['prompt_tokens'], 'output_tokens': native['completion_tokens'],
                 'total_tokens': native['total_tokens']}
        if (choice['finish_reason'] not in {'stop', 'length'} or not isinstance(text, str) or not text.strip()
                or any(type(count) is not int or count < 0 for count in usage.values())):
            raise ValueError('Invalid Gateway completion')
        if release_request is not None and usage['output_tokens'] > request['max_tokens']:
            raise ValueError('Gateway completion exceeded the release smoke output cap')
        if on_delta is not None and not stream_upstream:
            on_delta(text)
        return text, usage
    except (httpx.RequestError, TimeoutError, KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(503, 'Scoped Workspace inference unavailable') from None



async def _read_scoped_workspace_gateway_stream(result, on_delta):
    parts, size = [], 0
    reason = usage = None
    done = False
    async for line in result.aiter_lines():
        if not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if done:
            raise ValueError('Unexpected content after Gateway completion')
        if payload == '[DONE]':
            done = True
            continue
        frame = json.loads(payload)
        if frame.get('error'):
            raise ValueError('Gateway stream failed')
        if frame.get('usage') is not None:
            usage = frame['usage']
        for choice in frame.get('choices', []):
            delta = (choice.get('delta') or {}).get('content')
            if choice.get('finish_reason'):
                reason = choice['finish_reason']
            if not delta:
                continue
            if not isinstance(delta, str):
                raise ValueError('Expected text delta')
            size += len(delta)
            if size > 16384:
                raise ValueError('Gateway stream exceeds scoped text limit')
            parts.append(delta)
            on_delta(delta)
    if not done:
        raise ValueError('Gateway stream ended without completion')
    return {'choices': [{'message': {'content': ''.join(parts)}, 'finish_reason': reason}], 'usage': usage}
