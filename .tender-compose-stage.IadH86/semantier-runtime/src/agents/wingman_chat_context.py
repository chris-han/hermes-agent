"""Original Main association in the existing Native profile store.

The caller resolves the canonical Bot Chat and current tenant profile first.
This record contains references only; Native's title registry and the Workspace
session store remain the respective conversation authorities.
"""
import json
import re
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone

_PREFIX = 'semantier.winman.main_context.v1.'
WINGMAN_REVIEW_MAX_CHARS = 12000


def _owner(value, authority, context):
    if (value.get('user_id') != context.user_id
            or value.get('workspace_id') != context.workspace_id
            or value.get('organization_id') != context.organization_id
            or value.get('native_profile_id') != authority.profile_id):
        raise PermissionError('current original-chat owner required')


def _validated(value, authority, context):
    from agents.wingman_delegation import resolve_delegation_origin
    _owner(value, authority, context)
    origin = value['original_conversation']
    if resolve_delegation_origin(context, origin['session_key']) != origin:
        raise PermissionError('original Main conversation changed')
    return value


def read_original(authority, context, canonical_id):
    raw = authority.db.get_meta(_PREFIX + canonical_id)
    return _validated(json.loads(raw), authority, context) if raw is not None else None


def _bind_original(db, profile_id, context, canonical_id, original_session_key, *, epoch=None):
    from types import SimpleNamespace
    from agents.wingman_delegation import resolve_delegation_origin
    from hermes_state_runtime import _epoch
    from hermes_state_sql import statement
    origin = resolve_delegation_origin(context, original_session_key)
    key = _PREFIX + canonical_id
    def write(conn):
        if epoch is not None:
            _epoch(conn, epoch)
        # PostgreSQL serializes concurrent opens of this one context. SQLite's
        # existing write transaction already serializes the same operation.
        from hermes_state_sql import is_postgres
        if is_postgres(conn):
            conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (key,))
        row = conn.execute(statement(sqlite='SELECT value FROM state_meta WHERE key=?',
            postgresql='SELECT value FROM state_meta WHERE key=%s', connection=conn), (key,)).fetchone()
        if row is not None:
            prior = json.loads(row[0])
            _owner(prior, SimpleNamespace(profile_id=profile_id), context)
            if prior['original_conversation'] == origin:
                return prior
        bound = dict(user_id=context.user_id, workspace_id=context.workspace_id,
            organization_id=context.organization_id, native_profile_id=profile_id,
            original_conversation=origin, binding_id=uuid.uuid4().hex,
            bound_at=datetime.now(timezone.utc).isoformat())
        db.set_meta(key, json.dumps(bound, sort_keys=True, separators=(',', ':')), cursor=conn)
        return bound
    return db._execute_write(write)


def bind_original(authority, context, canonical_id, original_session_key):
    """Explicit Gateway-owned open, fenced by the live authority epoch."""
    from hermes_state_runtime import RuntimeStoreError
    if getattr(authority, 'retired', False) or getattr(authority, 'retiring', False):
        raise RuntimeStoreError('runtime_draining')
    return _bind_original(authority.db, authority.profile_id, context, canonical_id,
                          original_session_key, epoch=authority.epoch)


def bind_scoped_original(selected, context, canonical_id, original_session_key):
    """Update association metadata through the authenticated scoped writer."""
    return _bind_original(selected, str(selected.home), context, canonical_id, original_session_key)


def _scoped_canonical_chat(context, selected, session_id):
    """Resolve the current root and compression tip in the selected Wingman store."""
    from gateway.session_group_controls import readable_canonical_bot_chat
    from gateway.session_identity import authenticated_subject

    subject = authenticated_subject({"provider": "semantier", "user_id": context.user_id})
    canonical = readable_canonical_bot_chat(selected, subject)
    if canonical is None:
        raise KeyError("canonical Bot Chat required")
    root = canonical["id"]
    chain = selected.get_compression_chain(root)
    if session_id not in (root, chain[-1]):
        raise KeyError("canonical Bot Chat required")
    for item in chain:
        row = selected.get_session(item)
        if (row is None or row.get("user_id") != subject or row.get("archived")
                or not str(row.get("chat_id") or "").startswith("local-")
                or selected.development_session_creation_pending(item)):
            raise KeyError("canonical Bot Chat required")
    return {"id": root, "resolved_id": chain[-1]}


async def scoped_wingman_main_context(context, selected, session_id, original_session_key):
    """Bind an exact Workspace source to the current canonical Wingman chat."""
    from types import SimpleNamespace

    source = SimpleNamespace(db=selected, profile_id=str(selected.home))
    batch = selected.workspace_read_batch if getattr(selected, "read_only", True) else nullcontext
    with batch():
        canonical = _scoped_canonical_chat(context, selected, session_id)
        raw = selected.get_meta(_PREFIX + canonical["id"])
    existing = json.loads(raw) if raw is not None else None
    if original_session_key is None:
        return _validated(existing, source, context) if existing is not None else None
    if (existing is not None
            and existing["original_conversation"]["session_key"] == original_session_key):
        return _validated(existing, source, context)
    return bind_scoped_original(selected, context, canonical["id"], original_session_key)


async def native_wingman_main_context(service, context, session_id, original_session_key=None):
    """Resolve the real title registry before reading or binding its Main context."""
    import asyncio
    from agents.wingman_delegation import read_native_wingman_profile
    from agents.wingman_profile_scope import authorize_wingman_author
    profile = await read_native_wingman_profile(service, context)
    canonical = profile['profile'].get('canonical_session')
    if not canonical or session_id not in {canonical.get('id'), canonical.get('resolved_id')}:
        raise KeyError('canonical Bot Chat required')
    authority = await service.ensure_wingman_authority(context)
    if authority.profile_id != profile['native_profile_id']:
        raise PermissionError('current Wingman owner required')
    await asyncio.to_thread(authorize_wingman_author, context, profile['bot_id'])
    if original_session_key is None:
        return await asyncio.to_thread(read_original, authority, context, canonical['id'])
    authority._require_admission_open()
    return await asyncio.to_thread(bind_original, authority, context, canonical['id'], original_session_key)


def freeze_personal_context(context,selection):
    """Resolve caller-selected pins through current personal publication owners."""
    from contracts.ontology_building import ArtifactPinV1
    from services.personal_capability_sync_service import PersonalCapabilitySyncService
    from services.learned_skill_publication_service import LearnedSkillPublicationService
    from storage.ontology_build_store import OntologyBuildStore,ontology_build_store_path
    from storage.governance_store import GovernanceStore
    from storage.hosted_postgres import enabled
    if not enabled():
        raise PermissionError('managed personal context requires PostgreSQL')
    if not isinstance(selection,dict) or set(selection)!={'receipt','candidate'}:
        raise ValueError('exact personal source and publication selection required')
    receipt=ArtifactPinV1.model_validate(selection['receipt'])
    candidate=ArtifactPinV1.model_validate(selection['candidate'])
    store=OntologyBuildStore(ontology_build_store_path(context.workspace_root))
    governance=None
    try:
        governance=GovernanceStore()
        publication=LearnedSkillPublicationService(store=store,governance=governance)
        return PersonalCapabilitySyncService(store=store).wingman_context(
            context,receipt,candidate,publication=publication)
    finally:
        if governance is not None:
            governance.close()
        store.close()


def read_admitted_context(row, *, profile_id=None):
    """Decode committed per-turn context; mutable chat context cannot retarget it."""
    try:
        envelope = json.loads(row['payload']['cli_turn_v1']['api_text'])
        fields = {'kind', 'original_conversation', 'model_pointer', 'request_id', 'instruction', 'binding_id'}
        personal=isinstance(envelope,dict) and envelope.get('kind')=='winman-chat.v2'
        continuation = isinstance(envelope, dict) and envelope.get('kind') == 'winman-chat.continuation.v1'
        isolated = isinstance(envelope, dict) and envelope.get('kind') == 'winman-chat.isolated-review.v1'
        if isolated:
            from gateway.session_local_recovery import local_identity

            fields.add('context_policy')
            if (envelope.get('context_policy') != 'ISOLATED_REVIEW'
                    or profile_id is None
                    or row['target_session_id'] != local_identity(
                        profile_id, row['principal_id'], 'winman-review:' + envelope['request_id'])):
                raise ValueError('isolated review requires its own Native session')
        if personal:
            fields.add('personal_capability')
        if continuation:
            fields.add('continuation')
        if (not isinstance(envelope, dict) or set(envelope) != fields
                or envelope['kind'] not in {'winman-chat.v1', 'winman-chat.v2', 'winman-chat.continuation.v1',
                                            'winman-chat.isolated-review.v1'}
                or 'winman-chat:' + envelope['request_id'] != row['request_id']
                or envelope['instruction'] != row['payload']['text']
                or not isinstance(envelope['binding_id'], str) or not envelope['binding_id']
                or not isinstance(envelope['original_conversation'], dict)
                or not isinstance(envelope['original_conversation'].get('session_key'), str)
                or not isinstance(envelope['model_pointer'], dict)):
            raise ValueError('invalid native context')
        if personal:
            from eos.artifact_hashing import content_hash
            snapshot=envelope['personal_capability']
            if (not isinstance(snapshot,dict) or set(snapshot)!={'kind','package','skill_text','context_hash'}
                    or snapshot['kind']!='personal-capability-context.v1'
                    or not isinstance(snapshot['skill_text'],str)
                    or snapshot['context_hash']!=content_hash({'package':snapshot['package'],'skill_text':snapshot['skill_text']})):
                raise ValueError('invalid frozen personal context')
        if continuation:
            from agents.wingman_continuation import validate_grant
            validate_grant(envelope["continuation"])
        return envelope
    except (KeyError, TypeError, ValueError) as exc:
        raise PermissionError('committed original Main context required') from exc


def _retry_admission_row(authority, principal_id, session_id, request_id):
    from hermes_state_runtime import _row
    from hermes_state_sql import statement
    with authority.db._read_ctx() as conn:
        raw=conn.execute(statement(
            sqlite='SELECT * FROM session_admissions WHERE principal_id=? AND target_session_id=? AND request_id=?',
            postgresql='SELECT * FROM session_admissions WHERE principal_id=%s AND target_session_id=%s AND request_id=%s',
            connection=conn),(principal_id,session_id,'winman-chat:'+request_id)).fetchone()
    return _row(raw) if raw is not None else None


def personal_retry_admission(authority,principal_id,session_id,request_id,text,binding_id,selection):
    """Recover only the same admitted selection; never resolve mutable source here."""
    from hermes_state_runtime import RuntimeStoreError

    row = _retry_admission_row(authority, principal_id, session_id, request_id)
    if row is None:
        return None
    envelope=read_admitted_context(row)
    package=envelope.get('personal_capability',{}).get('package',{})
    expected={'receipt':package.get('source_import'),'candidate':package.get('candidate')}
    if (envelope['kind']!='winman-chat.v2' or envelope['instruction']!=text
            or envelope['binding_id']!=binding_id or selection!=expected):
        raise RuntimeStoreError('admission_conflict')
    return row['admission_id']


def continuation_retry_admission(authority, principal_id, session_id, request_id, text, binding_id, origin, grant):
    """Check retained provenance before reading a model pointer for a new turn."""
    from hermes_state_runtime import RuntimeStoreError

    row = _retry_admission_row(authority, principal_id, session_id, request_id)
    if row is None:
        return None
    envelope = read_admitted_context(row)
    if (envelope["kind"] != "winman-chat.continuation.v1" or envelope["instruction"] != text
            or envelope["binding_id"] != binding_id or envelope["original_conversation"] != origin
            or envelope["continuation"] != grant):
        raise RuntimeStoreError("admission_conflict")
    return row["admission_id"]


async def submit_native_wingman_chat(service, context, session_id, *, text, request_id, binding_id, personal_capability=None):
    """Submit a human turn through Native admission with a frozen Main association."""
    import asyncio
    from agents.wingman_delegation import read_native_wingman_profile
    from agents.wingman_profile_scope import authorize_wingman_author

    if (not isinstance(text, str) or not text.strip() or len(text) > 12000
            or not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', request_id)
            or not isinstance(binding_id, str) or not binding_id or len(binding_id) > 128):
        raise ValueError('bounded text, request identity and original-chat binding required')
    profile = await read_native_wingman_profile(service, context)
    canonical = profile['profile'].get('canonical_session')
    if not canonical or session_id not in {canonical.get('id'), canonical.get('resolved_id')}:
        raise KeyError('canonical Bot Chat required')
    authority = await service.ensure_wingman_authority(context)
    if authority.profile_id != profile['native_profile_id']:
        raise PermissionError('current Wingman owner required')
    await asyncio.to_thread(authorize_wingman_author, context, profile['bot_id'])
    return await submit_bound_wingman_turn(
        authority, context, canonical, profile['bot_id'], text=text, request_id=request_id,
        binding_id=binding_id, personal_capability=personal_capability,
    )


async def submit_scoped_wingman_chat(context, selected, session_id, payload):
    """Settle one authenticated DEVELOPMENT turn in the selected Wingman scope."""
    import asyncio
    from agents.wingman_delegation import require_wingman_enabled, scoped_wingman_authority

    await asyncio.to_thread(require_wingman_enabled, context, initialized=True)

    # The protected selector binds this directory name to the materialized bot.
    profile = re.fullmatch(r"winman-([a-f0-9]{32})", selected.home.name)
    if profile is None:
        raise PermissionError("current scoped Wingman profile required")
    from agents.hermes_embedded_gateway import get_embedded_hermes_gateway_service

    await get_embedded_hermes_gateway_service().release_hosted_wingman_authority(selected.home)
    async with scoped_wingman_authority(context, selected) as authority:
        return await submit_bound_wingman_turn(
            authority, context, {"id": session_id}, "bot_" + profile[1],
            **payload, settle=True,
        )


def read_completed_scoped_wingman_review(context, *, session_key, admission_id, request_id, text):
    """Recover an exact completed stage through the scoped execution owner."""
    from dataclasses import asdict

    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_delegation import require_wingman_enabled, resolve_delegation_origin
    from gateway.session_contract import AdmissionReceipt, SessionRef
    from gateway.session_identity import authenticated_subject
    from gateway.session_results import admission_result
    from hermes_state_runtime import get_session_admission

    require_wingman_enabled(context)
    origin = resolve_delegation_origin(context, session_key)
    subject = authenticated_subject({"provider": "semantier", "user_id": context.user_id})
    # The execution principal owns admissions. The transcript principal cannot read them.
    with open_wingman_session_db(context, write=True) as selected:
        row = get_session_admission(selected, admission_id=admission_id)
        if (row is None or row["principal_id"] != subject
                or row["status"] != "terminal" or row["outcome"] != "completed"):
            raise PermissionError("completed scoped Wingman review required")
        profile = str(selected.home)
        envelope = read_admitted_context(row, profile_id=profile)
        target = row["target_session_id"]
        if (envelope["kind"] != "winman-chat.isolated-review.v1"
                or envelope["original_conversation"] != origin
                or envelope["binding_id"] != target
                or envelope["request_id"] != request_id or envelope["instruction"] != text):
            raise PermissionError("exact scoped Wingman review instruction required")
        result = admission_result(selected, admission_id)
        if result is None:
            raise ValueError("committed Wingman review result required")
        pointer = envelope["model_pointer"]
        receipt = AdmissionReceipt(admission_id, SessionRef(profile, target), row["seq"],
                                   row["status"], row["outcome"], row["owner_epoch"], row["generation"])
        return {
            "bot_id": "bot_" + selected.home.name.removeprefix("winman-"),
            "context_policy": "ISOLATED_REVIEW", "receipt": asdict(receipt), "result": result,
            "model_pin": {
                "model": pointer["model"], "provider": "semantier-cloud",
                "capability_revision": pointer["semantier_cloud"]["capability_revision"],
            },
        }


async def submit_scoped_wingman_review(context, *, session_key, request_id, text):
    """Admit one isolated review stage under Wingman's existing scoped owner."""
    import asyncio
    from dataclasses import asdict

    from agents.sessiondb_dev_selector import open_wingman_session_db
    from agents.wingman_delegation import (
        read_delegation_model_pointer, require_wingman_enabled,
        resolve_delegation_origin, scoped_wingman_authority,
    )
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import SessionRef, Submission
    from gateway.session_controls import AuthorityConnection
    from gateway.session_results import admission_result

    if (not isinstance(request_id, str) or not re.fullmatch(r"review-[A-Za-z0-9_-]{1,100}", request_id)
            or not isinstance(text, str) or not text.strip() or len(text) > WINGMAN_REVIEW_MAX_CHARS):
        raise ValueError("stable review stage identity and bounded instruction required")
    await asyncio.to_thread(require_wingman_enabled, context)
    origin = await asyncio.to_thread(resolve_delegation_origin, context, session_key)
    pointer = await asyncio.to_thread(read_delegation_model_pointer, context, origin)
    with open_wingman_session_db(context, write=True) as selected:
        async with scoped_wingman_authority(context, selected) as authority:
            if not getattr(authority.runner, "_host_run_detached_inference", None):
                raise PermissionError("protected isolated Wingman execution required")
            with owner_scope(authority):
                connection = AuthorityConnection(authority, object(), {
                    "provider": "semantier", "user_id": context.user_id,
                    "profile_id": authority.profile_id, "instance_id": authority.instance_id,
                    "capabilities": ["session:create", "session:read", "session:submit"],
                })
                try:
                    snapshot = await connection.create(SessionRef(authority.profile_id, ""), {
                        "request_id": "winman-review:" + request_id, "source": "cli", "hidden": True,
                        "cwd": str(context.workspace_root), "model": pointer["model"],
                        "provider": "semantier-cloud", "base_url": pointer["semantier_cloud"]["base_url"],
                    })
                    target = snapshot["session_id"]
                    ref = SessionRef(authority.profile_id, target)
                    envelope = {
                        "kind": "winman-chat.isolated-review.v1", "context_policy": "ISOLATED_REVIEW",
                        "original_conversation": origin, "model_pointer": pointer, "request_id": request_id,
                        "instruction": text, "binding_id": target,
                    }
                    receipt = await authority.submit(connection.actor, Submission(
                        "winman-chat:" + request_id, ref,
                        {"text": text, "api_text": json.dumps(envelope, sort_keys=True, separators=(",", ":"))},
                        "queue",
                    ))
                    if receipt.status in {"queued", "started"}:
                        drain = authority.sessions[target].task
                        if drain is not None:
                            await asyncio.shield(drain)
                        receipt = await authority.receipt(connection.actor, ref, receipt.admission_id)
                    result = None
                    if receipt.status == "terminal" and receipt.outcome == "completed":
                        result = await asyncio.to_thread(admission_result, authority.db, receipt.admission_id)
                    return {
                        "bot_id": "bot_" + selected.home.name.removeprefix("winman-"),
                        "context_policy": "ISOLATED_REVIEW", "receipt": asdict(receipt), "result": result,
                        "model_pin": {
                            "model": pointer["model"], "provider": "semantier-cloud",
                            "capability_revision": pointer["semantier_cloud"]["capability_revision"],
                        },
                    }
                finally:
                    await connection.close()


async def submit_bound_wingman_turn(authority, context, canonical, bot_id, *, text, request_id,
                                   binding_id, personal_capability=None, settle=False, continuation=None,
                                   scheduled=False):
    """Use an already authorized Native owner to admit the bound turn."""
    import asyncio
    from dataclasses import asdict

    from agents.scheduled_wingman_dispatch import REQUEST_PREFIX, require_native_arming
    from agents.wingman_delegation import read_delegation_model_pointer
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef, Submission
    from hermes_state_runtime import RuntimeStoreError
    from hermes_state_sql import statement

    if request_id.startswith(REQUEST_PREFIX) != scheduled or (scheduled and continuation is None):
        raise PermissionError("reserved scheduled Wingman request identity")
    scheduled_session = canonical["id"] if scheduled else None
    if settle:
        from agents.wingman_delegation import require_scoped_wingman_request_owner

        require_scoped_wingman_request_owner(authority, context)
        canonical = await asyncio.to_thread(_scoped_canonical_chat, context, authority.db, canonical["id"])
    bound = await asyncio.to_thread(read_original, authority, context, canonical['id'])
    if bound is None or bound['binding_id'] != binding_id:
        raise RuntimeStoreError('original_context_changed')
    def still_current(conn):
        from hermes_state_sql import is_postgres
        if is_postgres(conn):
            conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (_PREFIX + canonical['id'],))
        row = conn.execute(statement(sqlite='SELECT value FROM state_meta WHERE key=?',
            postgresql='SELECT value FROM state_meta WHERE key=%s', connection=conn),
            (_PREFIX + canonical['id'],)).fetchone()
        if row is None or json.loads(row[0]) != bound:
            raise RuntimeStoreError('original_context_changed')
    with owner_scope(authority):
        connection = AuthorityConnection(authority, object(), {
            'provider':'semantier', 'user_id':context.user_id,
            'profile_id':authority.profile_id, 'instance_id':authority.instance_id,
            'capabilities':['session:read', 'session:submit']})
        try:
            if settle:
                from gateway.session_local_recovery import restore_local_session

                ref = await asyncio.to_thread(restore_local_session, authority, canonical['id'])
                target = ref.session_id
            else:
                snapshot = await connection.resume(SessionRef(authority.profile_id, ''), {'title':'Bot Chat'})
                target = snapshot['session_id']
                ref = SessionRef(authority.profile_id, target)
            if target not in {canonical.get('id'), canonical.get('resolved_id')}:
                raise RuntimeStoreError('original_context_changed')
            if scheduled and target != scheduled_session:
                raise PermissionError("scheduled Wingman Bot Chat changed")
            async def response(receipt):
                if settle and receipt.status != "terminal" and not (scheduled and receipt.status == "unknown"):
                    # A request-owned authority retires on exit. Join the native
                    # drain while its scoped writer and ownership are still live.
                    drain = authority.sessions[target].task
                    if drain is None:
                        # The tracked write commits before its loop-thread ``after``
                        # callback schedules the FIFO.  A fast request-owned settle
                        # can observe that narrow handoff; schedule the same durable
                        # head directly instead of retiring with it still queued.
                        authority._schedule(ref)
                        drain = authority.sessions[target].task
                    if drain is None:
                        raise RuntimeStoreError("storage_unavailable")
                    await asyncio.shield(drain)
                    receipt = await authority.receipt(connection.actor, ref, receipt.admission_id)
                    if receipt.status != "terminal":
                        raise RuntimeStoreError("storage_unavailable")
                return {'bot_id': bot_id, 'session_id': target, 'receipt': asdict(receipt)}

            if personal_capability is not None:
                admission_id=await asyncio.to_thread(personal_retry_admission,authority,
                    connection.actor.subject,target,request_id,text,binding_id,personal_capability)
                if admission_id is not None:
                    receipt=await authority.receipt(connection.actor,ref,admission_id)
                    return await response(receipt)
            if continuation is not None:
                import os
                from agents.wingman_continuation import authorize, validate_grant

                if (not settle or personal_capability is not None
                        or os.environ.get("SEMANTIER_SESSIONDB_DEV_WINMAN_ISOLATED_INFERENCE") != "1"
                        or os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") != "1"):
                    raise PermissionError("protected detached Wingman continuation required")
                validate_grant(continuation)
                admission_id = await asyncio.to_thread(
                    continuation_retry_admission, authority, connection.actor.subject, target,
                    request_id, text, binding_id, bound["original_conversation"], continuation,
                )
                if admission_id is not None:
                    receipt = await authority.receipt(connection.actor, ref, admission_id)
                    if not scheduled:
                        return await response(receipt)
                    if receipt.status == "started":
                        from hermes_state_runtime import recover_session_inputs

                        await asyncio.to_thread(recover_session_inputs, authority.db, epoch=authority.epoch)
                        receipt = await authority.receipt(connection.actor, ref, admission_id)
                    if receipt.status != "queued":
                        return await response(receipt)
                if scheduled:
                    from hermes_state_runtime import list_session_admissions

                    pending = await asyncio.to_thread(list_session_admissions, authority.db, session_id=target)
                    if any(row["request_id"] != 'winman-chat:'+request_id for row in pending):
                        raise PermissionError("scheduled Wingman cannot drain other native admissions")
                await asyncio.to_thread(authorize, context, continuation, bot_id,
                                        bound["original_conversation"]["session_id"], event=text)
            pointer = await asyncio.to_thread(read_delegation_model_pointer, context, bound["original_conversation"])
            if scheduled:
                await asyncio.to_thread(require_native_arming, context, continuation, request_id, text,
                                        bot_id, target, binding_id, bound["original_conversation"]["session_id"], pointer)
            envelope = dict(kind="winman-chat.v1", original_conversation=bound["original_conversation"],
                model_pointer=pointer, request_id=request_id, instruction=text, binding_id=binding_id)
            if continuation is not None:
                envelope.update(kind="winman-chat.continuation.v1", continuation=continuation)
            if personal_capability is not None:
                envelope['personal_capability']=await asyncio.to_thread(freeze_personal_context,context,personal_capability)
                envelope['kind']='winman-chat.v2'
            receipt = await authority.submit(connection.actor, Submission('winman-chat:'+request_id, ref,
                {'text':text, 'api_text':json.dumps(envelope, sort_keys=True, separators=(',', ':'))}, 'queue'),
                _authorize_write=still_current)
            return await response(receipt)
        finally:
            await connection.close()


def executing_chat_target(authority, row, source):
    """A direct CLI turn has no automation metadata; use the live owner's source."""
    from gateway.config import Platform
    live = authority.sessions.get(row['target_session_id'])
    if (not row['request_id'].startswith('winman-chat:') or row['status'] != 'started'
            or live is None or live.source is not source or source.platform != Platform.LOCAL):
        raise PermissionError('exact executing Native chat source required')
    return row['target_session_id'], live.route


async def cancel_native_wingman_chat(service, context, session_id, admission_id):
    """Stop only an owned Native admission, never its delegated durable responsibility."""
    import asyncio
    import re
    from dataclasses import asdict, replace
    from agents.wingman_delegation import read_native_wingman_profile
    from agents.wingman_profile_scope import authorize_wingman_author
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    from gateway.session_contract import SessionRef
    from hermes_state_runtime import RuntimeStoreError
    if not isinstance(admission_id, str) or not re.fullmatch(r'[a-f0-9]{32}', admission_id):
        raise ValueError('exact Native admission required')
    profile = await read_native_wingman_profile(service, context)
    canonical = profile['profile'].get('canonical_session')
    if not canonical or session_id not in {canonical.get('id'), canonical.get('resolved_id')}:
        raise KeyError('canonical Bot Chat required')
    authority = await service.ensure_wingman_authority(context)
    if authority.profile_id != profile['native_profile_id']:
        raise PermissionError('current Wingman owner required')
    await asyncio.to_thread(authorize_wingman_author, context, profile['bot_id'])
    with owner_scope(authority):
        connection = AuthorityConnection(authority, object(), {
            'provider': 'semantier', 'user_id': context.user_id,
            'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
            'capabilities': ['session:read', 'session:submit', 'session:control']})
        try:
            snapshot = await connection.resume(SessionRef(authority.profile_id, ''), {'title': 'Bot Chat'})
            if snapshot['session_id'] != session_id:
                raise RuntimeStoreError('original_context_changed')
            ref = SessionRef(authority.profile_id, session_id)
            # Attenuate control for the receipt check so it cannot bypass principal ownership.
            reader = replace(connection.actor, capabilities=connection.actor.capabilities - {'session:control'})
            receipt = await authority.receipt(reader, ref, admission_id)
            if receipt.status == 'unknown':
                raise RuntimeStoreError('uncertain_effect')
            await asyncio.to_thread(authorize_wingman_author, context, profile['bot_id'])
            requested = receipt.status != 'terminal'
            if receipt.status == 'queued':
                await connection.cancel(ref, {'admission_id': admission_id})
            elif receipt.status == 'started':
                await connection.interrupt(ref, {'execution_generation': receipt.execution_generation})
            return {'cancel_requested': requested, 'receipt': asdict(await authority.receipt(reader, ref, admission_id))}
        finally:
            await connection.close()
