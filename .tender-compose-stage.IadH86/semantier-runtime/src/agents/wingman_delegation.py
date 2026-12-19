"""Authenticated original-chat access through the existing Workspace owner."""

from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
import os


_request_wingman_authority = ContextVar("request_wingman_authority", default=None)


_wingman_tool_request_session = ContextVar("wingman_tool_request_session", default=None)


@contextmanager
def bind_wingman_tool_request_session(signed_session):
    """Carry the live signed request to the worker without persisting the token."""
    token = _wingman_tool_request_session.set(signed_session)
    try:
        yield
    finally:
        _wingman_tool_request_session.reset(token)


def require_scoped_wingman_request_owner(authority, context):
    owner = _request_wingman_authority.get()
    if owner is None or owner[0] is not authority or owner[1] is not context or authority.retired:
        raise PermissionError("current scoped Wingman execution owner required")


def require_wingman_enabled(context, *, initialized=False):
    """The canonical desired preference restricts execution without granting it."""
    if os.environ.get("SEMANTIER_WINGMAN_EXECUTION_ENABLED", "1") != "1":
        raise PermissionError("Wingman execution is disabled by product configuration")
    if initialized:
        from agents.auth_db import load_users
        from agents.gateway_identity import _wingman_preference, _wingman_preference_owner

        desired = _wingman_preference(_wingman_preference_owner(load_users(), context), context)
    else:
        from agents.gateway_identity import read_wingman_desired_state

        desired = read_wingman_desired_state(context)
    if not desired["enabled"]:
        raise PermissionError("Wingman execution is disabled")


def original_conversation_db(context):
    from agents.wingman_profile_scope import _require_current_profile_owner
    from agents.sessiondb_dev_selector import open_workspace_session_db, scoped_development_sessiondb_configured
    from agents.webapi.session_routes import _workspace_session_db
    _require_current_profile_owner(context)
    if scoped_development_sessiondb_configured():
        return open_workspace_session_db(context, history_worker=True)
    return _workspace_session_db(context)


def resolve_delegation_origin(context, session_key):
    """Resolve the authoritative Workspace session; never adopt another store."""
    from agents.webapi.session_routes import (
        _resolve_workspace_runtime_session_id, _session_belongs_to_workspace, _external_session_id,
        _scoped_pg_session_id)
    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    if not isinstance(session_key, str) or not session_key.strip():
        raise ValueError("original conversation required")
    db = original_conversation_db(context)
    try:
        scoped = scoped_development_sessiondb_configured()
        sid = (_scoped_pg_session_id(context, session_key) if scoped
               else _resolve_workspace_runtime_session_id(context, session_key))
        with db.workspace_read_batch() if scoped else nullcontext():
            row = db.get_session(sid) if sid else None
            if (not sid or not _session_belongs_to_workspace(sid, context)
                    or not row or row.get('source') != 'api_server' or row.get('ended_at') is not None):
                raise PermissionError('current authenticated original conversation required')
            origin = dict(owner='workspace_session.v1', user_id=context.user_id,
                organization_id=context.organization_id, workspace_id=context.workspace_id,
                session_id=sid, session_key=_external_session_id(sid, context), source=row['source'])
            if scoped:
                if row.get('user_id') != context.user_id or db.development_session_creation_pending(sid):
                    raise PermissionError('current authenticated original conversation required')
                origin.update(owner='workspace_session.v2', sessiondb_scope=list(db.scope.identity))
            return origin
    finally:
        db.close()


async def admit_delegation(service, context, *, session_key, request_id, instruction):
    """Host-owned handoff to the native FIFO; no second execution queue."""
    import asyncio
    import hashlib
    import json
    import re
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_bot import deliver
    from agents.wingman_profile_scope import authorize_wingman_author

    if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
        raise ValueError("stable delegation request identity required")
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 12000:
        raise ValueError("bounded delegation instruction required")
    origin = await asyncio.to_thread(resolve_delegation_origin, context, session_key)
    model_pointer = await asyncio.to_thread(read_delegation_model_pointer, context, origin)
    authority = await service.ensure_wingman_authority(context)
    # Revalidate after profile startup; only the host chooses the target and subject.
    current = await asyncio.to_thread(resolve_delegation_origin, context, session_key)
    if current != origin:
        raise PermissionError("original conversation changed")
    if await asyncio.to_thread(read_delegation_model_pointer, context, current) != model_pointer:
        raise PermissionError("original cloud model changed during handoff")
    from agents.wingman_profile_lifecycle import materialize_wingman_profile
    scope = await asyncio.to_thread(materialize_wingman_profile, context)
    await asyncio.to_thread(authorize_wingman_author, context, scope.bot_id)
    if authority.profile_id != str(scope.profile_home):
        raise PermissionError("Wingman authority owner mismatch")
    identity = json.dumps([context.user_id, context.workspace_id, origin['session_id'], request_id],
                          separators=(',', ':'))
    key = hashlib.sha256(identity.encode()).hexdigest()[:32]
    payload = json.dumps({'original_conversation': origin, 'model_pointer': model_pointer, 'request_id': request_id,
                          'instruction': instruction}, sort_keys=True, separators=(',', ':'))
    with owner_scope(authority):
        connection = AuthorityConnection(authority, object(), {
            'provider': 'semantier', 'user_id': context.user_id,
            'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
            'capabilities': ['session:create', 'session:read', 'session:submit']})
        try:
            from gateway.session_bot import _bot_chat_creation_id
            from gateway.session_contract import SessionRef
            await connection.create(SessionRef(authority.profile_id, ''), {
                'request_id': _bot_chat_creation_id(authority, connection.actor),
                'title': 'Bot Chat', 'source': 'cli', 'hidden': True,
                'cwd': str(context.workspace_root), 'model': model_pointer['model'],
                'provider': 'semantier-cloud', 'base_url': model_pointer['semantier_cloud']['base_url']})
            receipt = await deliver(connection, {'id': key, 'profile': scope.profile_home.name,
                                                  'message': payload})
            return {'bot_id': scope.bot_id, 'original_conversation': origin, 'receipt': receipt}
        finally:
            await connection.close()


def read_delegation_model_pointer(context, origin):
    """Read a confirmed connection pointer; this does not grant model invocation."""
    import json
    current = resolve_delegation_origin(context, origin.get('session_key'))
    if current != origin:
        raise PermissionError('original conversation changed')
    db = original_conversation_db(context)
    try:
        row = db.get_session(origin['session_id'])
        config = row.get('model_config') if row else None
        if isinstance(config, str):
            config = json.loads(config)
        lock = config.get('browser_model_lock') if isinstance(config, dict) else None
        if (not isinstance(lock, dict) or lock.get('confirmed') is not True
                or lock.get('provider') != 'semantier-cloud'
                or not isinstance(lock.get('model'), str) or not lock['model'].strip()):
            raise PermissionError('confirmed governed cloud model required')
        options = lock.get('model_options')
        pointer = options.get('semantier_cloud') if isinstance(options, dict) else None
        fields = {'key_env', 'base_url', 'account_id', 'organization_id', 'capability_revision'}
        if (not isinstance(pointer, dict) or set(pointer) != fields
                or not all(isinstance(pointer[k], str) and pointer[k].strip() for k in fields)
                or pointer['organization_id'] != context.organization_id
                or not pointer['key_env'].startswith('HERMES_CUSTOM_SEMANTIER_CLOUD_')):
            raise PermissionError('current organization cloud connection pointer required')
        return dict(provider=lock['provider'], model=lock['model'], semantier_cloud=dict(pointer))
    finally:
        db.close()


def resolve_delegation_runtime(context, origin, expected_pointer=None):
    """Resolve the current Cloud grant and verify any retained selection supplied by the caller."""
    pointer = read_delegation_model_pointer(context, origin)
    if expected_pointer is not None and pointer != expected_pointer:
        raise PermissionError('original cloud selection changed')
    cloud = pointer['semantier_cloud']
    if os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") == "1":
        from fastapi import HTTPException
        from agents.auth_db_postgres import connection
        from agents.model_gateway.account_sync_store import resolve_workspace_self_account
        from agents.model_gateway.task_authority import split_inference, task_invocation_scope

        # Derive the payer from the authenticated owner before resolving the
        # conversation credential. The binding only asserts the derived scope.
        try:
            with connection() as conn:
                if split_inference():
                    from agents.model_gateway.auth import current_membership

                    if (not current_membership(context.user_id, context.organization_id, context.workspace_id)
                            or task_invocation_scope(conn, context, account_id=cloud["account_id"]) is None):
                        raise PermissionError("current canonical Billing Account required for Wingman")
                else:
                    resolve_workspace_self_account(
                        conn, user_id=context.user_id, workspace_id=context.workspace_id,
                        organization_id=context.organization_id, account_id=cloud["account_id"],
                        billing_schema=os.environ.get("SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA", "semantier_billing"),
                    )
        except HTTPException as exc:
            raise PermissionError("current canonical Billing Account required for Wingman") from exc
    if os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1":
        from agent.secret_scope import build_profile_secret_scope
        from agents.chat_execution_transport import protected_workspace_session_grant
        from agents.model_gateway.device_connections import origin as cloud_origin
        from agents.model_gateway.selection import protected_workspace_inference_url

        db = original_conversation_db(context)
        try:
            grant, current = protected_workspace_session_grant(
                db.get_session(origin['session_id']), context.organization_id,
                build_profile_secret_scope(context.hermes_home), expected_model=pointer['model'],
            )
        finally:
            db.close()
        base_url = cloud['base_url'].rstrip('/')
        admitted_base_url = cloud_origin(os.environ.get('SEMANTIER_CLOUD_PUBLIC_ORIGIN', '')) + '/v1'
        if current != cloud or base_url != admitted_base_url:
            raise PermissionError('governed Wingman assignment changed')
        return grant['model'], dict(provider='custom', requested_provider='custom',
            api_key=grant['api_key'], base_url=protected_workspace_inference_url() + '/v1',
            account_id=cloud['account_id'], capability_revision=cloud['capability_revision'],
            credential_pool=None, capabilities={})
    from gateway.run import _profile_runtime_scope
    from agent.semantier_gateway import session_cloud_route
    with _profile_runtime_scope(context.hermes_home):
        route = session_cloud_route({'semantier_cloud': cloud}, pointer['model'])
    if (not isinstance(route, dict) or route.get('_semantier_cloud_bound') is not True
            or route.get('model') != pointer['model'] or route.get('provider') != 'custom'
            or not route.get('api_key') or not route.get('base_url')):
        raise PermissionError('governed cloud runtime unavailable')
    return pointer['model'], dict(provider=route['provider'], requested_provider=route['provider'],
        api_key=route['api_key'], base_url=route['base_url'], credential_pool=None,
        account_id=cloud['account_id'], capability_revision=cloud['capability_revision'],
        capabilities={})


def read_scoped_wingman_admission(context, db, admission_id, *, session_id=None, require_started=False):
    """Read the native admission through the selected, current Wingman scope."""
    from agents.wingman_chat_context import read_admitted_context
    from gateway.session_identity import authenticated_subject
    from hermes_state_runtime import get_session_admission

    row = get_session_admission(db, admission_id=admission_id)
    statuses = ('started',) if require_started else ('queued', 'started')
    if (not row or row['status'] not in statuses or not row['request_id'].startswith('winman-chat:')
            or row['principal_id'] != authenticated_subject({'provider': 'semantier', 'user_id': context.user_id})
            or (session_id is not None and row['target_session_id'] != session_id)):
        raise PermissionError('current authenticated native Wingman admission required')
    return read_admitted_context(row, profile_id=str(db.home)), row['status']


async def read_handoff_admission(authority, context, bot_id, admission_id):
    """Resolve Wingman work from its exact Native admission and authenticated origin."""
    import asyncio
    import json

    from agents.sessiondb_dev_selector import scoped_development_sessiondb_configured
    from gateway.session_identity import authenticated_subject
    from gateway.session_bot_mailbox import read_receipt
    from hermes_state_runtime import get_session_admission

    scoped = scoped_development_sessiondb_configured()
    if scoped:
        from agents.sessiondb_dev_selector import open_wingman_session_db
        from agents.sessiondb_principal import VerifiedPostgreSQLSessionDB

        def verify_profile():
            writer = authority.db
            with open_wingman_session_db(context) as selected:
                if (not isinstance(writer, VerifiedPostgreSQLSessionDB) or writer.read_only
                        or writer._revalidate is None or writer._bound_user != context.user_id
                        or writer._bound_organization != context.organization_id
                        or authority.profile_id != str(selected.home)
                        or writer.storage_identity != selected.storage_identity
                        or writer._expected_database != selected._expected_database
                        or writer._expected_role != selected._history_role_pair[0]
                        or bot_id != "bot_" + selected.home.name.removeprefix("winman-")):
                    raise PermissionError("native handoff Profile mismatch")

        await asyncio.to_thread(verify_profile)
    else:
        from agents.wingman_profile_scope import authorize_wingman_author

        scope = authorize_wingman_author(context, bot_id)
        if authority.profile_id != str(scope.profile_home):
            raise PermissionError('native handoff Profile mismatch')
    if scoped:
        envelope, status = await asyncio.to_thread(
            read_scoped_wingman_admission, context, authority.db, admission_id,
        )
    else:
        row = get_session_admission(authority.db, admission_id=admission_id)
        if not row or row['status'] not in ('queued', 'started'):
            raise PermissionError('live native Wingman admission required')
        subject = authenticated_subject({'provider':'semantier','user_id':context.user_id})
        if row['request_id'].startswith('winman-chat:'):
            if row['principal_id'] != subject:
                raise PermissionError('authenticated native chat admission required')
            from agents.wingman_chat_context import read_admitted_context
            envelope = read_admitted_context(row)
        elif row['request_id'].startswith('bot:'):
            key = row['request_id'][4:]
            from tools.bot_live_delivery import _delivery_id
            _delivery_id(key)
            _, receipt = await read_receipt(scope.profile_home, key)
            if (not receipt or receipt.get('admission_id') != admission_id
                    or receipt.get('principal_id') != subject
                    or receipt.get('session_id') != row['target_session_id']
                    or row['payload'].get('text') != receipt.get('message')):
                raise PermissionError('authenticated native handoff receipt required')
            envelope = json.loads(receipt['message'])
        else:
            raise PermissionError('live native Wingman admission required')
        status = row['status']
    origin = await asyncio.to_thread(resolve_delegation_origin, context, envelope['original_conversation']['session_key'])
    if origin != envelope['original_conversation']:
        raise PermissionError('native handoff original conversation changed')
    pointer = await asyncio.to_thread(read_delegation_model_pointer, context, origin)
    if pointer != envelope['model_pointer']:
        raise PermissionError('native handoff cloud selection changed')
    return dict(origin=origin, model_pointer=envelope['model_pointer'], admission_id=admission_id,
                bot_id=bot_id, status=status, continuation=envelope.get('continuation'),
                instruction=envelope.get('instruction'), request_id=envelope.get('request_id'),
                binding_id=envelope.get('binding_id'), context_policy=envelope.get('context_policy'))


async def native_execution_scope(runner, source, session_id, session_key):
    """Bind only an executing, receipt-backed Wingman admission to a cloud route."""
    import asyncio
    from contextlib import nullcontext
    from storage import hosted_postgres
    if not hosted_postgres.enabled():
        return nullcontext()
    from agents.sessiondb_dev_selector import (
        development_postgres_sessiondb, scoped_development_sessiondb_configured,
    )
    from gateway.session_authorities import active_authority

    scoped = scoped_development_sessiondb_configured()
    if development_postgres_sessiondb() and not scoped:
        raise PermissionError("cloud_sessiondb_isolation_unqualified")
    authority = active_authority(runner)
    if scoped:
        request_owner = _request_wingman_authority.get()
        if authority is None or request_owner is None or request_owner[0] is not authority or authority.retired:
            raise PermissionError("current scoped Wingman execution owner required")
    elif authority is None:
        return nullcontext()
    from agents.auth_db_postgres import connection
    def owner_binding():
        with connection() as conn:
            return conn.execute('''SELECT user_id,workspace_id,organization_id,bot_id
                FROM semantier_identity.winman_profile_bindings WHERE hermes_home=%s AND materialized''',
                (authority.profile_id,)).fetchone()
    binding = await asyncio.to_thread(owner_binding)
    if scoped:
        ctx = request_owner[1]
        if binding is None or (binding["user_id"], binding["workspace_id"], binding["organization_id"]) != (
            ctx.user_id, ctx.workspace_id, ctx.organization_id,
        ):
            raise PermissionError("current scoped Wingman execution owner required")
    else:
        if binding is None:
            return nullcontext()
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record

        user = await asyncio.to_thread(get_user_record, binding['user_id']) or {}
        ctx = await asyncio.to_thread(background_identity_context, user_id=binding['user_id'],
            workspace_id=binding['workspace_id'], workspace_slug=user.get('workspace_slug'),
            organization_id=binding['organization_id'])
    from gateway.session_results import execution_result
    captured = execution_result.get() or {}
    admission_id = captured.get('admission_id')
    if not admission_id:
        raise PermissionError('executing Wingman handoff required')
    bound = await read_handoff_admission(authority, ctx, binding['bot_id'], admission_id)
    from hermes_state_runtime import get_session_admission
    row = get_session_admission(authority.db, admission_id=admission_id)
    if scoped or session_id is None:
        from agents.wingman_chat_context import executing_chat_target

        target, route = executing_chat_target(authority, row, source)
        if scoped and (
            session_id not in (None, target) or session_key not in (None, route)
            or row["owner_epoch"] != authority.epoch
            or authority.executing.get(target) != row["generation"]
        ):
            raise PermissionError("exact executing Wingman admission required")
        session_id, session_key = target, route
    if bound['status'] != 'started' or row['target_session_id'] != session_id:
        raise PermissionError('exact executing Wingman admission required')
    from agents.hermes_boundary_provider import SemantierExecutionBoundaryProvider
    from gateway.execution_boundary import ExecutionBoundaryRequest
    boundary = SemantierExecutionBoundaryProvider().resolve(ExecutionBoundaryRequest(
        source='gateway_runner', session_id=session_id, user_id=ctx.user_id, workspace_id=ctx.workspace_id,
        metadata={'transport':'embedded_winman'}))
    if boundary is None:
        raise PermissionError('governed Wingman execution boundary required')
    from dataclasses import replace
    if scoped:
        if (boundary.user_id != ctx.user_id or boundary.workspace_id != ctx.workspace_id
                or boundary.session_id != session_id or boundary.paths.hermes_home is None
                or boundary.paths.hermes_home.resolve() != ctx.hermes_home.resolve()):
            raise PermissionError("scoped Wingman execution boundary mismatch")
        from agents.persistent_work_plugin import protected_tools
        tools = () if getattr(runner, "_host_run_detached_inference", None) else protected_tools(wingman=True)
        boundary = replace(boundary, policy=replace(
            boundary.policy, allowed_tool_names=tools, provider_fallback_enabled=False,
        ))
    model, runtime = await asyncio.to_thread(resolve_delegation_runtime, ctx, bound['origin'], bound['model_pointer'])
    if scoped:
        await asyncio.to_thread(require_wingman_enabled, ctx)
    boundary = replace(boundary, audit_metadata={**boundary.audit_metadata,
        'winman_bot_id':binding['bot_id'], 'native_admission_id':admission_id,
        'original_conversation_id':bound['origin']['session_id'],
        'winman_account_id':bound['model_pointer']['semantier_cloud']['account_id']})
    if bound["context_policy"] == "ISOLATED_REVIEW":
        if not scoped or not getattr(runner, "_host_run_detached_inference", None):
            raise PermissionError("protected isolated Wingman execution required")
        boundary = replace(boundary, audit_metadata={
            **boundary.audit_metadata, "winman_isolated_review": bound["instruction"],
        })
    if bound.get("continuation") is not None:
        if not scoped or not getattr(runner, "_host_run_detached_inference", None):
            raise PermissionError("protected continuation execution required")
        boundary = replace(boundary, audit_metadata={
            **boundary.audit_metadata, "winman_continuation": bound["continuation"],
            "winman_continuation_event": bound["instruction"],
        })

    from gateway.session_host_runtime import bind_host_runtime
    from agents.scheduled_wingman_dispatch import BUSINESS_PREFIX, REQUEST_PREFIX, require_native_arming

    origin_id = bound['origin']['session_id']
    business_ref = 'winman:'+binding['bot_id']+':'+origin_id
    request_id = bound.get("request_id") or ""
    if request_id.startswith(REQUEST_PREFIX):
        if not scoped or bound["continuation"] is None:
            raise PermissionError("current scheduled Wingman execution required")
        await asyncio.to_thread(require_native_arming, ctx, bound["continuation"], request_id,
                                bound["instruction"], binding["bot_id"], session_id,
                                bound["binding_id"], origin_id, bound["model_pointer"])
        business_ref = BUSINESS_PREFIX + bound["continuation"]["work_id"]
    return bind_host_runtime(runner, source, session_key, model, runtime, boundary=boundary, cloud_bound=True,
        cloud_revision=bound['model_pointer']['semantier_cloud']['capability_revision'],
        task_context={'task_id':admission_id, 'root_run_id':origin_id,
            'business_object_ref':business_ref})


def delegate_from_current_turn(args):
    """Bridge an authenticated synchronous Main tool to the live native FIFO."""
    import asyncio
    from gateway.execution_boundary import current_execution_boundary
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.hermes_embedded_gateway import get_embedded_hermes_gateway_service

    if not isinstance(args, dict) or set(args) != {'instruction'}:
        raise ValueError('only a bounded delegation instruction is accepted')
    boundary = current_execution_boundary()
    if (boundary is None or boundary.audit_metadata.get('authority_source') != 'semantier_authenticated_context'
            or boundary.audit_metadata.get('winman_bot_id') or not boundary.user_id
            or not boundary.workspace_id or not boundary.session_id
            or not boundary.audit_metadata.get('durable_request_id')):
        raise PermissionError('authenticated original Main turn with durable request identity required')
    user = get_user_record(boundary.user_id) or {}
    organization = get_user_organization_context(boundary.user_id) or {}
    context = background_identity_context(user_id=boundary.user_id, workspace_id=boundary.workspace_id,
        workspace_slug=user.get('workspace_slug'), organization_id=organization.get('organization_id'))
    if boundary.paths.hermes_home is None or boundary.paths.hermes_home.resolve() != context.hermes_home.resolve():
        raise PermissionError('original Main workspace boundary mismatch')
    # Resolve the original owner before crossing threads; arguments cannot retarget it.
    origin = resolve_delegation_origin(context, boundary.session_id)
    service = get_embedded_hermes_gateway_service()
    runtime = service._shared_runtime
    watch = runtime.watch_task if runtime is not None else None
    if watch is None or watch.done() or not runtime.native_owned or runtime.host_context is None:
        raise RuntimeError('embedded native authority is unavailable')
    loop = watch.get_loop()
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if current is loop or loop.is_closed() or not loop.is_running():
        raise RuntimeError('delegation requires a native tool worker and live host loop')
    # Use the application's captured host owner, never the caller's tool context.
    # Profile provisioning retains its explicit rejection of agent boundaries.
    future = runtime.host_context.copy().run(asyncio.run_coroutine_threadsafe,
        admit_delegation(service, context, session_key=origin['session_key'],
            request_id=boundary.audit_metadata['durable_request_id'], instruction=args['instruction']), loop)
    # Timeout leaves the same durable request identity recoverable; never cancel or resubmit here.
    return future.result(timeout=30)


async def read_native_wingman_profile(service, context):
    """Project the owner's Native roster row without creating a chat or turn."""
    import asyncio
    from agents.wingman_profile_lifecycle import materialize_wingman_profile
    from agents.wingman_profile_scope import authorize_wingman_author
    from gateway.session_controls import AuthorityConnection

    authority = await service.ensure_wingman_authority(context)
    scope = await asyncio.to_thread(materialize_wingman_profile, context)
    await asyncio.to_thread(authorize_wingman_author, context, scope.bot_id)
    if authority.profile_id != str(scope.profile_home):
        raise PermissionError('Wingman authority owner mismatch')
    connection = AuthorityConnection(authority, object(), {
        'provider': 'semantier', 'user_id': context.user_id,
        'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
        'capabilities': ['session:read']})
    try:
        response = await connection.dispatch({'jsonrpc': '2.0', 'id': 'workspace-roster',
            'method': 'profiles.list', 'params': {'include_sessions': True}})
        if 'error' in response:
            raise RuntimeError('Native Wingman roster unavailable')
        profiles = [row for row in response.get('result', {}).get('profiles', [])
                    if row.get('path') == authority.profile_id]
        if len(profiles) != 1:
            raise PermissionError('Wingman roster owner mismatch')
        await asyncio.to_thread(authorize_wingman_author, context, scope.bot_id)
        return {'bot_id': scope.bot_id, 'native_profile_id': authority.profile_id,
                'profile': profiles[0],
                'bot_mode_protocol': response['result'].get('bot_mode_protocol', False)}
    finally:
        await connection.close()


async def read_native_wingman_history(service, context, session_id, admission_id=None):
    """Read the current title registry through Native resume; never submit a turn."""
    import asyncio
    from agents.wingman_profile_scope import authorize_wingman_author
    from gateway.session_controls import AuthorityConnection

    profile = await read_native_wingman_profile(service, context)
    canonical = profile['profile'].get('canonical_session')
    if not canonical or session_id not in {canonical.get('id'), canonical.get('resolved_id')}:
        raise KeyError('canonical Bot Chat required')
    authority = await service.ensure_wingman_authority(context)
    if authority.profile_id != profile['native_profile_id']:
        raise PermissionError('Wingman authority owner mismatch')
    connection = AuthorityConnection(authority, object(), {
        'provider': 'semantier', 'user_id': context.user_id,
        'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
        'capabilities': ['session:read', *(['session:submit'] if admission_id is not None else [])]})
    try:
        response = await connection.dispatch({'jsonrpc': '2.0', 'id': 'workspace-bot-history',
            'method': 'session.resume', 'params': {'title': 'Bot Chat', 'display_projection': True}})
        if 'error' in response:
            raise RuntimeError('Native Bot Chat history unavailable')
        await asyncio.to_thread(authorize_wingman_author, context, profile['bot_id'])
        result = response['result']
        if result.get('session_id') not in {canonical.get('id'), canonical.get('resolved_id')}:
            raise RuntimeError('Native Bot Chat changed during recovery; refresh its registry')
        if admission_id is not None:
            from gateway.session_contract import SessionRef
            from hermes_state_runtime import RuntimeStoreError
            try:
                result['admission_receipt'] = await connection.receipt(
                    SessionRef(authority.profile_id, result['session_id']), {'admission_id':admission_id})
            except RuntimeStoreError as exc:
                if exc.reason == 'not_found':
                    raise KeyError('Native admission not found') from exc
                if exc.reason == 'permission_denied':
                    raise PermissionError('Native admission owner required') from exc
                raise
        return {**result, 'bot_id': profile['bot_id'], 'native_profile_id': authority.profile_id,
                'canonical_session': canonical}
    finally:
        await connection.close()


def read_wingman_chat_model(context):
    """Read the tenant's existing selection, never the platform launch profile."""
    from agents.auth_db import get_workspace_config
    from agents.wingman_profile_scope import _require_current_profile_owner
    _require_current_profile_owner(context)
    model = get_workspace_config(context.workspace_id).get('model')
    if not isinstance(model, dict) or model.get('organization_id') != context.organization_id:
        raise PermissionError('current organization cloud selection required')
    selected = model.get('default') or model.get('model')
    base_url = model.get('base_url')
    if (model.get('provider') != 'semantier-cloud' or not isinstance(selected, str) or not selected.strip()
            or not isinstance(base_url, str) or not base_url.strip()):
        raise PermissionError('configured governed cloud model required')
    return {'model': selected, 'provider': 'semantier-cloud', 'base_url': base_url}


async def _create_native_bot_chat(authority, context, model):
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef
    from gateway.session_bot import _bot_chat_creation_id

    with owner_scope(authority):
        connection = AuthorityConnection(authority, object(), {
            'provider': 'semantier', 'user_id': context.user_id,
            'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
            'capabilities': ['session:create', 'session:read']})
        try:
            await connection.create(SessionRef(authority.profile_id, ''), {
                'request_id': _bot_chat_creation_id(authority, connection.actor),
                'title': 'Bot Chat', 'source': 'cli', 'hidden': True,
                'follow_profile_config': True, 'cwd': str(context.workspace_root), **model})
        finally:
            await connection.close()


def _bind_detached_wingman_inference(runner, context):
    """Let the native Gateway persist a protected detached turn."""
    import asyncio
    import json

    from agents.sessiondb_dev_inference import run_scoped_inference
    from gateway.session_host_runtime import host_boundary_for, host_cloud_metadata

    def run(agent, message, history):
        boundary = host_boundary_for(runner)
        origin = host_cloud_metadata(agent.base_url, agent.api_key)
        if (boundary is None or origin is None or boundary.session_id != agent.session_id
                or not boundary.audit_metadata.get("native_admission_id")
                or boundary.policy.allowed_tool_names != () or not isinstance(message, str)):
            raise PermissionError("scoped Wingman inference requires the exact admitted Cloud turn")
        gateway = agent.base_url
        if os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1":
            from agents.model_gateway.device_connections import origin as cloud_origin
            from agents.model_gateway.selection import protected_workspace_inference_url

            if gateway != protected_workspace_inference_url() + "/v1":
                raise PermissionError("canonical Wingman requires protected Inference")
            # The worker validates the original public assignment alias before
            # routing its actual send to the pinned private listener.
            gateway = cloud_origin(os.environ.get("SEMANTIER_CLOUD_PUBLIC_ORIGIN", "")) + "/v1"
        route = {
            "model": agent.model, "base_url": gateway, "api_key": agent.api_key,
            "_semantier_cloud_revision": origin["revision"],
        }
        review_wire = None
        grant = boundary.audit_metadata.get("winman_continuation")
        signed_session = _wingman_tool_request_session.get()
        review = boundary.audit_metadata.get("winman_isolated_review")
        if review is not None:
            if signed_session is not None or grant is not None or message != review:
                raise PermissionError("exact admitted Wingman review input required")
            history = ()
        if grant is None and signed_session is not None:
            from agents.hosted_core_execution import WINGMAN_TOOL_KIND
            from agents.wingman_inference_service import WINGMAN_TOOL_DISPATCH_TIMEOUT, dispatch

            packet = json.dumps({
                "kind": WINGMAN_TOOL_KIND, "token": signed_session, "session": agent.session_id,
                "admission": boundary.audit_metadata["native_admission_id"],
                "grant": {"model": agent.model, "api_key": agent.api_key,
                          "account_id": boundary.audit_metadata["winman_account_id"],
                          "capability_revision": origin["revision"]},
                "history": [{"role": item["role"], "content": item["content"]} for item in history
                            if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str)],
            }).encode()
            if len(packet) > 65536:
                raise ValueError("hosted Wingman tool request is too large")
            result = json.loads(asyncio.run(dispatch(packet, timeout=WINGMAN_TOOL_DISPATCH_TIMEOUT)))
            if result.get("status") != "completed":
                import logging
                logging.getLogger(__name__).warning(
                    "Hosted Wingman tool execution refused phase=%s category=%s code=%s operation=%s cause=%s origin=%s exception_chain=%s",
                    result.get("phase", "worker"), result.get("category", "unavailable"),
                    result.get("code", "unknown"), result.get("operation", "unknown"),
                    result.get("cause", "unknown"),
                    result.get("origin", "unknown"), result.get("exception_chain", []),
                )
                raise PermissionError("hosted Wingman tool execution refused")
            response, usage = result["response"], result["usage"]
            if (not isinstance(response, str) or not response.strip()
                    or set(usage) != {"input_tokens", "output_tokens", "total_tokens"}
                    or any(type(value) is not int or value < 0 for value in usage.values())):
                raise ValueError("invalid hosted Wingman tool result")
        elif grant is None:
            response, usage = asyncio.run(run_scoped_inference(
                route, agent.session_id, message, history, task_context=origin["task_context"],
                through_wingman_worker=True, **({"isolated_review": True} if review is not None else {}),
            ))
            if review is not None:
                review_wire = {key: response[key] for key in ("billing", "messages_hash", "model")}
                if "response_format_hash" in response:
                    review_wire["response_format_hash"] = response["response_format_hash"]
                if "max_output_tokens" in response:
                    review_wire["max_output_tokens"] = response["max_output_tokens"]
                response = response["text"]
        else:
            from agents.wingman_continuation import authorize, execute

            metadata = boundary.audit_metadata
            event = metadata["winman_continuation_event"]
            bot_id, original = metadata["winman_bot_id"], metadata["original_conversation_id"]
            recovered = authorize(context, grant, bot_id, original,
                                  event=event, admission_id=metadata["native_admission_id"])
            if recovered is not None:
                return {"final_response": json.dumps({"continuation_receipt": recovered}, ensure_ascii=False),
                        "agent_persisted": False, "completed": True, "api_calls": 0}
            prompt = (
                f"Current event for the admitted source-linked responsibility:\n{event}\n\n"
                "Use the continuation tool to record an internal proposal or a wait. "
                "Explain uncertainty, and leave the work open."
            )
            decision, usage = asyncio.run(run_scoped_inference(
                route, agent.session_id, prompt, history, task_context=origin["task_context"],
                continuation=True,
            ))
            if host_boundary_for(runner) is not boundary:
                raise PermissionError("native continuation authority changed")
            receipt = execute(context, grant, bot_id=bot_id, origin=original,
                              admission_id=metadata["native_admission_id"], selection=decision["selection"],
                              billing=decision["billing"],
                              model=agent.model, revision=origin["revision"], event=event)
            response = json.dumps({"continuation_receipt": receipt}, ensure_ascii=False)

        agent.session_prompt_tokens += usage["input_tokens"]
        agent.session_completion_tokens += usage["output_tokens"]
        agent.session_total_tokens += usage["total_tokens"]
        return {"final_response": response, "agent_persisted": False, "completed": True, "api_calls": 1,
                **({"winman_review_wire": review_wire} if review_wire is not None else {})}

    runner._host_run_detached_inference = run


async def run_scoped_wingman_continuation(runner, message, history, source, session_id, session_key):
    """Run a finite admitted continuation before constructing a general-purpose agent."""
    from types import SimpleNamespace
    from gateway.session_host_runtime import host_boundary_for, host_runtime_for
    from gateway.session_results import execution_result

    boundary = host_boundary_for(runner)
    if boundary is None:
        return None
    hosted = host_runtime_for(runner, source, session_key)
    captured = execution_result.get()
    detached = getattr(runner, "_host_run_detached_inference", None)
    if (hosted is None or detached is None or captured is None
            or captured.get("admission_id") != boundary.audit_metadata["native_admission_id"]):
        raise PermissionError("native detached Wingman execution owner required")
    model, route = hosted
    turn = SimpleNamespace(session_id=session_id, model=model, base_url=route["base_url"],
                           api_key=route["api_key"], session_prompt_tokens=0,
                           session_completion_tokens=0, session_total_tokens=0)
    history = [entry for entry in history if entry.get("role") != "session_meta"]
    result = await runner._run_in_executor_with_context(detached, turn, message, history)
    captured["result"] = result
    captured["usage"] = {"input_tokens": turn.session_prompt_tokens,
                         "output_tokens": turn.session_completion_tokens,
                         "total_tokens": turn.session_total_tokens}
    return result


@asynccontextmanager
async def scoped_wingman_authority(context, selected):
    """Hold an exclusive, non-serving native profile authority for this request."""
    import asyncio
    from contextlib import ExitStack
    from uuid import uuid4

    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner, _profile_runtime_scope
    from gateway.run_runtime import _build_profile_authority, _retire_profile_authority
    from gateway.runtime_ownership import ProfileOwnership
    from gateway.session_authorities import SessionAuthorities
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from agents.hermes_embedded_gateway import _patch_gateway_runner_governed_context

    home = selected.home

    class RequestWingmanRunner(GatewayRunner):
        # Only native ingress runs the request-owned Wingman boundary hook.
        _require_in_process_admission = True

    _patch_gateway_runner_governed_context(RequestWingmanRunner)
    with suppress_plugin_discovery(), ExitStack() as scope:
        # Synchronous maintenance is reentrant by thread, while independent
        # requests can yield and resume on the same thread.
        ownership = ProfileOwnership()
        ownership.reserve([home])
        scope.callback(ownership.close)
        scope.enter_context(_profile_runtime_scope(home, hydrate_secrets=False))
        runner = RequestWingmanRunner(GatewayConfig(sessions_dir=home / "sessions"), session_db=selected)
        if os.environ.get("SEMANTIER_SESSIONDB_DEV_WINMAN_ISOLATED_INFERENCE") == "1":
            _bind_detached_wingman_inference(runner, context)
        authority = None
        token = None

        async def retire():
            try:
                if authority is not None:
                    await _retire_profile_authority(authority, timeout=float("inf"))
            finally:
                await asyncio.to_thread(runner._shutdown_executor, drain_timeout=None)
            if authority is not None:
                runner.session_authorities.remove(home)

        try:
            runner.session_authorities = SessionAuthorities(context.hermes_home)
            runner.session_runtime_descriptor = {"instance_id": uuid4().hex}
            authority = await _build_profile_authority(
                runner, home.name, home, register=False, session_db=selected, recover=False,
            )
            token = _request_wingman_authority.set((authority, context))
            yield authority
        finally:
            # The profile lock and borrowed writer must outlive physical workers,
            # including when the pending request is cancelled during shutdown.
            shutdown = asyncio.create_task(retire())
            cancelled = False
            try:
                while not shutdown.done():
                    try:
                        await asyncio.shield(shutdown)
                    except asyncio.CancelledError:
                        cancelled = True
                shutdown.result()
                if cancelled:
                    raise asyncio.CancelledError
            finally:
                if token is not None:
                    _request_wingman_authority.reset(token)


async def ensure_scoped_wingman_chat(context, selected):
    model = read_wingman_chat_model(context)
    async with scoped_wingman_authority(context, selected) as authority:
        await _create_native_bot_chat(authority, context, model)


async def ensure_native_wingman_chat(service, context):
    """First explicit open uses Native's title-locked, durable creation identity."""
    import asyncio
    from agents.wingman_profile_lifecycle import materialize_wingman_profile
    from agents.wingman_profile_scope import authorize_wingman_author

    model = await asyncio.to_thread(read_wingman_chat_model, context)
    authority = await service.ensure_wingman_authority(context)
    scope = await asyncio.to_thread(materialize_wingman_profile, context)
    await asyncio.to_thread(authorize_wingman_author, context, scope.bot_id)
    if authority.profile_id != str(scope.profile_home):
        raise PermissionError('Wingman authority owner mismatch')
    await _create_native_bot_chat(authority, context, model)
    result = await read_native_wingman_profile(service, context)
    if not result['profile'].get('canonical_session'):
        raise RuntimeError('Native Bot Chat creation unavailable')
    return result
