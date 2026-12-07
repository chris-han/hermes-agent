"""Owner-scoped read adapter for the existing persistent Native Wingman."""
import logging
import os
import traceback

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from agents.hermes_embedded_gateway import get_embedded_hermes_gateway_service
from agents.webapi.deps import require_authenticated_context
from agents.wingman_delegation import read_native_wingman_profile, read_native_wingman_history, ensure_native_wingman_chat

from agents.wingman_chat_context import native_wingman_main_context, submit_native_wingman_chat, cancel_native_wingman_chat

router = APIRouter(tags=['webapi-gateway'])
_logger = logging.getLogger(__name__)


def _expect_desktop_scope(request, context):
    captured = tuple(request.headers.get(f'x-semantier-{name}-id') for name in ('user', 'workspace', 'organization'))
    if any(value is not None for value in captured) and captured != (
        context.user_id, context.workspace_id, context.organization_id,
    ):
        raise HTTPException(409, 'Current account or workspace changed')


async def _capability_response(request, context, desired):
    import asyncio
    from agents.persistent_work_readback import execution_state

    state = await asyncio.to_thread(execution_state, request.app, context, desired)
    return JSONResponse({'desired': desired, 'execution': state}, headers={'Cache-Control': 'no-store'})


@router.get('/api/winman/persistent-work')
async def persistent_work_read(request: Request):
    import asyncio
    from agents.persistent_work_readback import list_followups

    if os.environ.get('SEMANTIER_DEV_PERSISTENT_WORK') != '1':
        raise HTTPException(404)
    context = require_authenticated_context(request)
    _expect_desktop_scope(request, context)
    try:
        result = await asyncio.to_thread(list_followups, context)
    except PermissionError as exc:
        raise HTTPException(403, 'Current follow-up owner required') from exc
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})


@router.get('/api/winman/persistent-work/{session_id}/{work_id}')
async def winman_persistent_work_read(session_id: str, work_id: str, request: Request):
    if os.environ.get('SEMANTIER_DEV_PERSISTENT_WORK') != '1' or not _isolated_wingman_history_enabled():
        raise HTTPException(404)
    context = require_authenticated_context(request)
    _expect_desktop_scope(request, context)
    from agents.gateway_identity import read_wingman_desired_state
    if not read_wingman_desired_state(context)["enabled"]:
        raise HTTPException(403, 'Wingman follow-up is disabled')
    from agents.persistent_work_command import dispatch_wingman_read

    result = await _use_isolated_wingman(context, dispatch_wingman_read, session_id, work_id, write=True)
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})


@router.get('/api/winman/capability')
async def winman_capability_read(request: Request):
    from agents.gateway_identity import read_wingman_desired_state
    context = require_authenticated_context(request)
    _expect_desktop_scope(request, context)
    if request.query_params:
        raise HTTPException(400, 'Wingman account is resolved from the authenticated workspace')
    try:
        desired = read_wingman_desired_state(context)
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except Exception as exc:
        raise HTTPException(503, 'Wingman capability is unavailable') from exc
    return await _capability_response(request, context, desired)


@router.put('/api/winman/capability')
async def winman_capability_write(request: Request):
    from agents.gateway_identity import set_wingman_desired_state
    from agents.model_gateway.task_authority import split_inference
    context = require_authenticated_context(request)
    _expect_desktop_scope(request, context)
    if request.query_params:
        raise HTTPException(400, 'Wingman account is resolved from the authenticated workspace')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'JSON required')
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, 'Explicit Wingman desired state required') from exc
    if not isinstance(payload, dict) or set(payload) != {'enabled'} or type(payload['enabled']) is not bool:
        raise HTTPException(400, 'Explicit Wingman desired state required')
    try:
        if split_inference():
            from agents.webapi.wingman_identity import write_split_desired_state

            desired = await write_split_desired_state(request, context, payload['enabled'])
        else:
            desired = set_wingman_desired_state(context, payload['enabled'])
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except Exception as exc:
        raise HTTPException(503, 'Wingman capability is unavailable') from exc
    return await _capability_response(request, context, desired)


def _require_qualified_wingman_sessiondb():
    from hermes_state_backend import postgres_enabled
    if postgres_enabled():
        raise HTTPException(503, 'cloud_sessiondb_isolation_unqualified')


def _isolated_wingman_history_enabled():
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured

    return (
        any(os.environ.get(name) == "1" for name in (
            "SEMANTIER_SESSIONDB_DEV_DIRECT_HISTORY", "SEMANTIER_SESSIONDB_DEV_ISOLATED_HISTORY",
        ))
        and scoped_development_sessiondb_configured()
    )


def _wingman_history_reader(*, roster=False):
    if os.environ.get("SEMANTIER_SESSIONDB_DEV_DIRECT_HISTORY") == "1":
        from agents.sessiondb_wingman_history import read_wingman_history

        reader = read_wingman_history
    else:
        from agents.sessiondb_dev_history_dispatch import read_wingman_history, read_wingman_profile

        reader = read_wingman_profile if roster else read_wingman_history
    if not roster:
        return reader

    async def read_roster(context, selected):
        from agents.wingman_profile_lifecycle import read_wingman_profile_labels

        result = await reader(context, selected)
        if result is not None:
            display_name, title = read_wingman_profile_labels(selected.home)
            profile = result["profile"]
            profile["display_name"] = display_name or title or "Wingman"
            if title:
                profile["ui_meta"] = {"hermes-bots": {"title": title}}
        return result

    return read_roster


async def _use_isolated_wingman(context, operation, *args, write=False, tool_session=None):
    import asyncio

    from starlette.concurrency import run_in_threadpool
    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_delegation import bind_wingman_tool_request_session

    def read():
        with (bind_wingman_tool_request_session(tool_session),
              open_wingman_session_db(context, write=write) as selected):
            return asyncio.run(operation(context, selected, *args))

    try:
        return await run_in_threadpool(read)
    except Exception as error:
        if write:
            reason = str(error) if isinstance(error, PermissionError) else "unavailable"
            _logger.warning("Scoped Wingman write failed operation=%s category=%s reason=%s",
                            operation.__name__, type(error).__name__, reason)
        raise HTTPException(503, "cloud_sessiondb_isolation_unqualified") from None


def _present_wingman_profile(result):
    """Rename the original managed Bot label in the owner-scoped roster."""
    from agents.wingman_profile_lifecycle import is_original_wingman_title

    profile = result["profile"]
    bot_meta = profile.get("ui_meta", {}).get("hermes-bots", {})
    revision = profile.get("ui_meta_revisions", {}).get("hermes-bots")
    if not isinstance(bot_meta, dict) or not is_original_wingman_title(bot_meta.get("title"), revision):
        return result

    # Revision one is the initial Bot metadata written at managed provisioning.
    profile = {**profile, "ui_meta": {
        **profile["ui_meta"], "hermes-bots": {**bot_meta, "title": "Wingman"},
    }}
    if profile.get("display_name") == "Winman":
        profile["display_name"] = "Wingman"
    return {**result, "profile": profile}


@router.get('/api/winman')
async def winman_profile(request: Request):
    context = require_authenticated_context(request)
    isolated = _isolated_wingman_history_enabled()
    if not isolated:
        _require_qualified_wingman_sessiondb()
    if request.query_params:
        raise HTTPException(400, 'Wingman is resolved from the authenticated workspace')
    if isolated:

        result = await _use_isolated_wingman(context, _wingman_history_reader(roster=True))
        if result is None:
            raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")
        return JSONResponse(_present_wingman_profile(result), headers={"Cache-Control": "no-store"})
    try:
        result = await read_native_wingman_profile(get_embedded_hermes_gateway_service(), context)
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except Exception as exc:
        raise HTTPException(503, 'Native Wingman is unavailable') from exc
    return JSONResponse(_present_wingman_profile(result), headers={'Cache-Control': 'no-store'})


@router.get('/api/winman/history/{session_id}')
async def winman_history(session_id: str, request: Request):
    context = require_authenticated_context(request)
    isolated = _isolated_wingman_history_enabled()
    if not isolated:
        _require_qualified_wingman_sessiondb()
    import re
    admission_id = request.query_params.get('admission_id')
    if request.query_params and (len(list(request.query_params.multi_items())) != 1
            or admission_id is None or not re.fullmatch(r'[a-f0-9]{32}', admission_id)):
        raise HTTPException(400, 'One bounded Native admission identity is required')
    if isolated:
        if admission_id is not None:
            raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")
        result = await _use_isolated_wingman(context, _wingman_history_reader(), session_id)
        if result is None:
            raise HTTPException(404, "Canonical Bot Chat not found")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    try:
        args = () if admission_id is None else (admission_id,)
        result = await read_native_wingman_history(get_embedded_hermes_gateway_service(), context, session_id, *args)
    except KeyError as exc:
        raise HTTPException(404, 'Canonical Bot Chat not found') from exc
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except Exception as exc:
        raise HTTPException(503, 'Native Bot Chat history is unavailable') from exc
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})


@router.post('/api/winman')
async def winman_chat_create(request: Request):
    context = require_authenticated_context(request)
    isolated = _isolated_wingman_history_enabled()
    if not isolated:
        _require_qualified_wingman_sessiondb()
    if request.query_params:
        raise HTTPException(400, 'Wingman is resolved from the authenticated workspace')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'JSON required')
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, 'Empty JSON object required') from exc
    if payload != {}:
        raise HTTPException(400, 'Canonical Bot Chat is resolved by the server')
    if isolated:
        from agents.model_gateway.task_authority import split_inference
        if split_inference():
            from agents.webapi.wingman_identity import materialize_split_wingman_profile

            await materialize_split_wingman_profile(request, context)
        from agents.wingman_delegation import ensure_scoped_wingman_chat

        await _use_isolated_wingman(context, ensure_scoped_wingman_chat, write=True)
        result = await _use_isolated_wingman(context, _wingman_history_reader(roster=True))
        if result is None or not result["profile"]["canonical_session"]:
            raise HTTPException(503, "Native Bot Chat is unavailable")
        return JSONResponse(_present_wingman_profile(result), headers={"Cache-Control": "no-store"})
    try:
        result = await ensure_native_wingman_chat(get_embedded_hermes_gateway_service(), context)
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except Exception as exc:
        _logger.error('Canonical Wingman creation failed: type=%s reason=%s frames=%s',
                      type(exc).__name__, getattr(exc, 'reason', None), traceback.format_tb(exc.__traceback__))
        raise HTTPException(503, 'Native Bot Chat is unavailable') from exc
    return JSONResponse(_present_wingman_profile(result), headers={'Cache-Control': 'no-store'})


@router.api_route('/api/winman/context/{session_id}', methods=['GET', 'POST'])
async def winman_main_context(session_id: str, request: Request):
    context = require_authenticated_context(request)
    isolated = _isolated_wingman_history_enabled()
    if not isolated:
        _require_qualified_wingman_sessiondb()
    if request.query_params:
        raise HTTPException(400, 'Canonical context is resolved by the server')
    original = None
    if request.method == 'POST':
        if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
            raise HTTPException(415, 'JSON required')
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(400, 'Original Main conversation required') from exc
        if (not isinstance(payload, dict) or set(payload) != {'original_session_key'}
                or not isinstance(payload['original_session_key'], str)
                or not payload['original_session_key'].strip() or len(payload['original_session_key']) > 256):
            raise HTTPException(400, 'Original Main conversation required')
        original = payload['original_session_key']
    if isolated:
        from agents.wingman_chat_context import scoped_wingman_main_context

        result = await _use_isolated_wingman(context, scoped_wingman_main_context, session_id, original,
                                            write=original is not None)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    try:
        result = await native_wingman_main_context(get_embedded_hermes_gateway_service(), context, session_id, original)
    except KeyError as exc:
        raise HTTPException(404, 'Canonical Bot Chat not found') from exc
    except PermissionError as exc:
        raise HTTPException(403, 'Current original Main conversation owner required') from exc
    except Exception as exc:
        raise HTTPException(503, 'Native original-chat context is unavailable') from exc
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})


@router.post('/api/winman/messages/{session_id}')
async def winman_message_submit(session_id: str, request: Request):
    import asyncio
    import re
    from hermes_state_runtime import RuntimeStoreError
    context = require_authenticated_context(request)
    scoped_turn = (_isolated_wingman_history_enabled()
                   and os.environ.get("SEMANTIER_SESSIONDB_DEV_WINMAN_TURN") == "1")
    if not scoped_turn:
        _require_qualified_wingman_sessiondb()
    if request.query_params:
        raise HTTPException(400, 'Canonical target is resolved by the server')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'JSON required')
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, 'Bounded native message required') from exc
    if (not isinstance(payload, dict) or set(payload) not in ({'text', 'request_id', 'binding_id'},
                                  {'text', 'request_id', 'binding_id', 'personal_capability'},
                                  {'text', 'request_id', 'binding_id', 'continuation'},
                                  {'text', 'request_id', 'binding_id', 'publish_filex'},
                                  {'text', 'request_id', 'binding_id', 'publish_filex', 'deliver_filehelper'})
            or not isinstance(payload['text'], str) or not payload['text'].strip() or len(payload['text']) > 12000
            or not isinstance(payload['request_id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', payload['request_id'])
            or not isinstance(payload['binding_id'], str) or not payload['binding_id'] or len(payload['binding_id']) > 128):
        raise HTTPException(400, 'Bounded text, retained request identity and original-chat binding required')
    publication = "publish_filex" in payload
    filehelper = None
    if publication:
        from agents.model_gateway.auth import csrf
        from services.filex_service import configured_service

        csrf(request)
        if not scoped_turn or payload.pop("publish_filex") is not True:
            raise HTTPException(400, "Explicit protected Wingman FileX publication required")
        if payload["text"].split(maxsplit=2)[:2] == ["/followup", "continue"]:
            raise HTTPException(400, "FileX publication requires an ordinary Wingman turn")
        if "deliver_filehelper" in payload:
            from agents.weixin_filehelper_hosted import preflight_delivery

            if payload.pop("deliver_filehelper") is not True:
                raise HTTPException(400, "Explicit File Transfer delivery required")
            filehelper = await asyncio.to_thread(preflight_delivery, context)
        filex = configured_service(request)
        await asyncio.to_thread(filex.binding, context)
    command = payload["text"].split(maxsplit=5)
    composer_continuation = command[:2] == ["/followup", "continue"]
    if composer_continuation or "continuation" in payload:
        from agents.wingman_continuation import validate_grant

        if not scoped_turn:
            raise HTTPException(403, "Protected DEVELOPMENT continuation required")
        try:
            if composer_continuation:
                if len(command) != 6 or "continuation" in payload or "personal_capability" in payload:
                    raise ValueError("exact continuation command required")
                _, _, work_id, checkpoint, comment_version, event = command
                payload = {**payload, "text": event, "continuation": {
                    "work_id": work_id, "checkpoint": int(checkpoint),
                    "comment_version": int(comment_version),
                }}
            validate_grant(payload["continuation"])
        except ValueError as exc:
            raise HTTPException(400, "Use /followup continue WORK CHECKPOINT COMMENT_VERSION EVENT"
                                if composer_continuation else "Exact work and expected versions required") from exc
    if scoped_turn:
        from agents.task_process_boundary import scoped_runtime_credentials_protected
        from agents.wingman_chat_context import submit_scoped_wingman_chat

        if not scoped_runtime_credentials_protected():
            raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")

        if "personal_capability" in payload:
            raise HTTPException(400, "Scoped DEVELOPMENT Wingman turns do not load personal capabilities")
        if publication:
            from agents.wingman_filex_publication import submit_and_publish

            result = await _use_isolated_wingman(
                context, submit_and_publish, session_id, payload, filex, filehelper, write=True,
            )
        else:
            tool_session = None
            if os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1" and "continuation" not in payload:
                from agents.auth_session import VT_SESSION_COOKIE

                tool_session = request.cookies.get(VT_SESSION_COOKIE)
                if not tool_session:
                    raise HTTPException(401, "Current Wingman tool session required")
            result = await _use_isolated_wingman(
                context, submit_scoped_wingman_chat, session_id, payload, write=True, tool_session=tool_session,
            )
        return JSONResponse(result, status_code=202, headers={"Cache-Control": "no-store"})
    try:
        result = await submit_native_wingman_chat(get_embedded_hermes_gateway_service(), context, session_id, **payload)
    except KeyError as exc:
        raise HTTPException(404, 'Canonical Bot Chat not found') from exc
    except PermissionError as exc:
        raise HTTPException(403, 'Current original Main conversation owner required') from exc
    except ValueError as exc:
        raise HTTPException(400, 'Exact admitted personal Skill selection required') from exc
    except RuntimeStoreError as exc:
        if exc.reason in {'original_context_changed', 'admission_conflict', 'queue_full', 'runtime_draining', 'stale_epoch'}:
            raise HTTPException(409, exc.reason) from exc
        raise HTTPException(503, 'Native message admission is unavailable') from exc
    except Exception as exc:
        raise HTTPException(503, 'Native message admission is unavailable') from exc
    return JSONResponse(result, status_code=202, headers={'Cache-Control':'no-store'})


@router.post('/api/winman/messages/{session_id}/cancel')
async def winman_message_cancel(session_id: str, request: Request):
    import re
    from hermes_state_runtime import RuntimeStoreError
    context = require_authenticated_context(request)
    if request.query_params:
        raise HTTPException(400, 'Canonical target is resolved by the server')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'JSON required')
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(400, 'Exact Native admission required') from exc
    if (not isinstance(payload, dict) or set(payload) != {'admission_id'}
            or not isinstance(payload['admission_id'], str) or not re.fullmatch(r'[a-f0-9]{32}', payload['admission_id'])):
        raise HTTPException(400, 'Exact Native admission required')
    try:
        result = await cancel_native_wingman_chat(get_embedded_hermes_gateway_service(), context, session_id, payload['admission_id'])
    except KeyError as exc:
        raise HTTPException(404, 'Canonical admission not found') from exc
    except PermissionError as exc:
        raise HTTPException(403, 'Current Wingman owner required') from exc
    except RuntimeStoreError as exc:
        status = {'not_found':404, 'permission_denied':403, 'stale_generation':409,
                  'uncertain_effect':409, 'original_context_changed':409}.get(exc.reason, 503)
        raise HTTPException(status, 'Native cancellation unavailable; recover the exact admission') from exc
    except Exception as exc:
        raise HTTPException(503, 'Native cancellation is unavailable') from exc
    return JSONResponse(result, headers={'Cache-Control':'no-store'})
