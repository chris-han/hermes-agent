"""Native tool edge into the existing durable meeting admission owner."""


def _validated_args(args):
    import re
    from datetime import timedelta
    from contracts.meeting_delivery import slot, instant
    if not isinstance(args, dict) or set(args) != {'title', 'original_slot', 'alternative_slot', 'recipients'}:
        raise ValueError('exact bounded meeting input required')
    title = args['title']
    if not isinstance(title, str) or not title.strip() or len(title) > 240:
        raise ValueError('bounded meeting title required')
    proposed = slot(args['original_slot'])
    alternative = slot(args['alternative_slot'])
    if any(instant(value['end_time']) - instant(value['start_time']) != timedelta(minutes=30)
           for value in (proposed, alternative)):
        raise ValueError('MVL meeting requires thirty minutes')
    if proposed['start_time'] == alternative['start_time']:
        raise ValueError('two distinct offered slots required')
    recipients = args['recipients']
    if not isinstance(recipients, list) or len(recipients) != 2:
        raise ValueError('MVL meeting requires two other recipients')
    for recipient in recipients:
        if (not isinstance(recipient, dict) or set(recipient) != {'user_id', 'session_key'}
                or not all(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value)
                           for value in recipient.values())):
            raise ValueError('exact recipient conversation reference required')
    if len({recipient['user_id'] for recipient in recipients}) != 2:
        raise ValueError('distinct meeting recipients required')
    return dict(title=title.strip(), original_slot=proposed, alternative_slot=alternative,
                recipients=[dict(r) for r in recipients])


def admit_meeting_from_verified_handoff(context, handoff, args):
    """Host-only continuation after the native receipt has been verified live.

    Recipient IDs name destinations, never the actor or execution authority.
    The existing monitor retains the native admission and rejects changed retries.
    """
    import json
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.wingman_delegation import resolve_delegation_origin
    from agents.wingman_profile_scope import authorize_wingman_author
    from feishu_meeting_coordinator.store import MeetingCoordinatorStore
    from services.native_meeting_continuation_service import NativeMeetingContinuationService
    from contracts.meeting_delivery import digest
    from gateway.execution_boundary import current_execution_boundary
    if current_execution_boundary() is not None:
        raise PermissionError('meeting admission requires the verified native host context')
    args = _validated_args(args)
    authorize_wingman_author(context, handoff['bot_id'])
    origin = resolve_delegation_origin(context, handoff['origin']['session_key'])
    if origin != handoff['origin']:
        raise PermissionError('delegated original conversation changed')
    recipients = []
    for target in args['recipients']:
        if target['user_id'] == context.user_id:
            raise ValueError('meeting recipients must differ from the owner')
        user = get_user_record(target['user_id']) or {}
        organization = get_user_organization_context(target['user_id']) or {}
        recipient = background_identity_context(user_id=target['user_id'], workspace_id=user.get('workspace_id'),
            workspace_slug=user.get('workspace_slug'), organization_id=organization.get('organization_id'))
        resolve_delegation_origin(recipient, target['session_key'])
        recipients.append((recipient, target['session_key']))
    # One native admission owns one meeting identity, including changed retries.
    event_id = 'winman-native:' + handoff['admission_id']
    payload = dict(workspace_id=context.workspace_id, creator_user_id=context.user_id,
        platform='api_server', creator_delivery_binding=None, event_id=event_id,
        event_revision_id=handoff['admission_id'], calendar_id='hermes-native',
        meeting_title=args['title'], **args['original_slot'], alternative_slot=args['alternative_slot'],
        attendees=[dict(user_id=ctx.user_id, message_user_id=ctx.user_id) for ctx, _ in recipients],
        native_handoff=dict(admission_id=handoff['admission_id'], bot_id=handoff['bot_id'],
            original_conversation=origin),
        recipient_conversations=[dict(user_id=ctx.user_id, session_key=key) for ctx, key in recipients])
    store = MeetingCoordinatorStore(context.hermes_home / 'state.db')
    with store._connect() as lock:
        lock.execute('SELECT pg_advisory_lock(hashtextextended(%s,0))', (event_id,))
        monitor = store.start_monitor(payload)
        if digest(json.loads(monitor['payload_json'])) != digest(payload):
            raise PermissionError('delegated meeting identity conflict')
        owner = NativeMeetingContinuationService(store)
        return owner.admit_new_case(context, monitor_id=monitor['monitor_id'],
            event_revision_id=monitor['event_revision_id'], participant_id=recipients[0][0].user_id,
            original_session_key=origin['session_key'], recipient_conversations=recipients,
            reminder_offset_seconds=900)


async def _start_verified(service, boundary, args):
    import asyncio
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.wingman_profile_scope import authorize_wingman_author
    from agents.wingman_delegation import read_handoff_admission
    from hermes_state_runtime import get_session_admission
    user = await asyncio.to_thread(get_user_record, boundary.user_id) or {}
    organization = await asyncio.to_thread(get_user_organization_context, boundary.user_id) or {}
    context = await asyncio.to_thread(background_identity_context, user_id=boundary.user_id,
        workspace_id=boundary.workspace_id, workspace_slug=user.get('workspace_slug'),
        organization_id=organization.get('organization_id'))
    bot_id = boundary.audit_metadata['winman_bot_id']
    scope = await asyncio.to_thread(authorize_wingman_author, context, bot_id)
    authority = service._shared_runtime.runner.session_authorities.for_home(scope.profile_home)
    if authority is None:
        raise PermissionError('serving native Wingman authority required')
    handoff = await read_handoff_admission(authority, context, bot_id, boundary.audit_metadata['native_admission_id'])
    row = get_session_admission(authority.db, admission_id=handoff['admission_id'])
    if (handoff['status'] != 'started' or row['target_session_id'] != boundary.session_id
            or handoff['origin']['session_id'] != boundary.audit_metadata['original_conversation_id']):
        raise PermissionError('exact executing Wingman delegation required')
    association = await asyncio.to_thread(admit_meeting_from_verified_handoff, context, handoff, args)
    return dict(status='admitted', case_id=association['negotiation_id'],
        responsibility_id=association['responsibility_id'], native_admission_id=handoff['admission_id'],
        bot_id=bot_id, original_conversation=handoff['origin'])


def start_from_current_turn(args):
    import asyncio
    from gateway.execution_boundary import current_execution_boundary
    from agents.hermes_embedded_gateway import get_embedded_hermes_gateway_service
    args = _validated_args(args)
    boundary = current_execution_boundary()
    if (boundary is None or boundary.audit_metadata.get('authority_source') != 'semantier_authenticated_context'
            or not boundary.user_id or not boundary.workspace_id or not boundary.session_id
            or not all(boundary.audit_metadata.get(key) for key in
                       ('winman_bot_id', 'native_admission_id', 'original_conversation_id'))):
        raise PermissionError('receipt-backed native Wingman turn required')
    service = get_embedded_hermes_gateway_service()
    return _native_host_call(service, lambda: _start_verified(service, boundary, args))


def _validated_reply(args):
    import re
    from contracts.meeting_delivery import slot
    if not isinstance(args, dict) or set(args) - {'prompt_message_id', 'response'}:
        raise ValueError('only a prompt reference and meeting response are accepted')
    result = dict(args)
    if 'prompt_message_id' in result and (not isinstance(result['prompt_message_id'], str)
            or not re.fullmatch(r'[0-9]{1,20}', result['prompt_message_id'])):
        raise ValueError('native physical prompt message ID required')
    if 'response' in result:
        response = result['response']
        if not isinstance(response, dict):
            raise ValueError('structured meeting response required')
        if set(response) == {'slot'}:
            result['response'] = {'slot':slot(response['slot'])}
        elif set(response) == {'vote'} and response['vote'] in ('yes', 'no'):
            pass
        elif set(response) == {'availability'} and response['availability'] in ('available', 'unavailable'):
            pass
        else:
            raise ValueError('one exact proposal, availability or vote required')
    return result


def reply_from_verified_main(context, origin, request_id, args):
    """Resolve a delivered prompt in this original chat; metadata grants no rights."""
    import json
    from gateway.execution_boundary import current_execution_boundary
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.wingman_delegation import original_conversation_db, resolve_delegation_origin
    from feishu_meeting_coordinator.store import MeetingCoordinatorStore
    from services.native_meeting_continuation_service import NativeMeetingContinuationService
    if current_execution_boundary() is not None:
        raise PermissionError('meeting reply requires the verified native host context')
    args = _validated_reply(args)
    if resolve_delegation_origin(context, origin['session_key']) != origin:
        raise PermissionError('authenticated reply original conversation changed')
    db = original_conversation_db(context)
    try:
        messages = db.get_messages(origin['session_id'], limit=100, latest=True)
    finally:
        db.close()
    selected = args.get('prompt_message_id')
    candidates = []
    for row in messages:
        if selected is not None and str(row['id']) != selected:
            continue
        metadata = row.get('display_metadata') or {}
        reference = metadata.get('meeting_context')
        if row.get('role') != 'assistant' or not isinstance(reference, dict):
            continue
        try:
            user = get_user_record(reference['owner_user_id']) or {}
            organization = get_user_organization_context(reference['owner_user_id']) or {}
            owner_context = background_identity_context(user_id=reference['owner_user_id'],
                workspace_id=user.get('workspace_id'), workspace_slug=user.get('workspace_slug'),
                organization_id=organization.get('organization_id'))
            owner = NativeMeetingContinuationService(MeetingCoordinatorStore(owner_context.hermes_home / 'state.db'))
            case_id = reference['case_id']
            association = owner.binding(case_id)
            owner._authority(association)
            effect = owner.outbox.get(reference['effect_id'])
            if (association['recipient_conversations'].get(context.user_id) != origin
                    or association['responsibility_id'] != reference['responsibility_id']
                    or association['bot_id'] != metadata.get('author_bot_id')
                    or effect is None or effect.workflow_id != case_id or effect.state != 'COMPLETED'
                    or effect.effect_type.startswith('meeting-negotiation:reminder:')
                    or not effect.effect_type.startswith('meeting-negotiation:')
                    or str(row['id']) != effect.receipt_ref
                    or row.get('platform_message_id') != effect.effect_id
                    or metadata.get('internal_result_hash') != effect.request_hash):
                continue
            payload = json.loads(effect.canonical_payload)
            if payload['recipient_id'] != context.user_id or row.get('content') != payload['text']:
                continue
            live = any(w.source_ref == effect.effect_id for w in
                       owner.responsibilities.pending_waits(association['responsibility_id']))
            if selected is None and not live:
                continue
            candidates.append((row, owner, payload, case_id))
        except (PermissionError, KeyError):
            # An invalid display reference cannot widen the participant's authority.
            continue
    if selected is not None and not candidates:
        raise PermissionError('owned delivered meeting prompt required')
    if 'response' not in args or len(candidates) != 1:
        return dict(status='pending' if candidates else 'no_pending_prompt', prompts=[
            dict(prompt_message_id=str(row['id']), case_id=case_id, text=payload['text'])
            for row, _, payload, case_id in candidates])
    row, owner, payload, case_id = candidates[0]
    body = dict(correlation=payload['correlation'], round=payload['round'], **args['response'])
    if payload['slot_id'] is not None:
        body['slot_id'] = payload['slot_id']
    result = owner.accept_authenticated(context, case_id=case_id, message_id=request_id,
        parent_id=str(row['id']), text=json.dumps(body))
    case = owner.store.get_negotiation(case_id)
    return dict(**result, case_id=case_id, prompt_message_id=str(row['id']),
        meeting_status=case['status'], selected_slot=json.loads(case['selected_slot_json'])
            if case.get('selected_slot_json') else None)



async def _reply_verified(boundary, args):
    import asyncio
    from agents.auth_session import background_identity_context
    from agents.gateway_identity import get_user_record, get_user_organization_context
    from agents.wingman_delegation import resolve_delegation_origin
    user = await asyncio.to_thread(get_user_record, boundary.user_id) or {}
    organization = await asyncio.to_thread(get_user_organization_context, boundary.user_id) or {}
    context = await asyncio.to_thread(background_identity_context, user_id=boundary.user_id,
        workspace_id=boundary.workspace_id, workspace_slug=user.get('workspace_slug'),
        organization_id=organization.get('organization_id'))
    if boundary.paths.hermes_home is None or boundary.paths.hermes_home.resolve() != context.hermes_home.resolve():
        raise PermissionError('original Main workspace boundary mismatch')
    origin = await asyncio.to_thread(resolve_delegation_origin, context, boundary.session_id)
    return await asyncio.to_thread(reply_from_verified_main, context, origin,
        boundary.audit_metadata['durable_request_id'], args)


def reply_from_current_turn(args):
    from gateway.execution_boundary import current_execution_boundary
    from agents.hermes_embedded_gateway import get_embedded_hermes_gateway_service
    args = _validated_reply(args)
    boundary = current_execution_boundary()
    if (boundary is None or boundary.audit_metadata.get('authority_source') != 'semantier_authenticated_context'
            or boundary.audit_metadata.get('winman_bot_id') or not boundary.user_id
            or not boundary.workspace_id or not boundary.session_id
            or not boundary.audit_metadata.get('durable_request_id')):
        raise PermissionError('authenticated original Main turn required')
    return _native_host_call(get_embedded_hermes_gateway_service(), lambda: _reply_verified(boundary, args))


def _native_host_call(service, create_coroutine):
    import asyncio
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
        raise RuntimeError('meeting operation requires a native tool worker and live host loop')
    future = runtime.host_context.copy().run(asyncio.run_coroutine_threadsafe, create_coroutine(), loop)
    return future.result(timeout=30)
