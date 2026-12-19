"""Native Wingman binding for the existing meeting continuation owner."""
from dataclasses import dataclass
from contracts.meeting_delivery import digest
from services.core_meeting_continuation_service import CoreMeetingContinuationService

CONTRACT = 'meeting-native-negotiation.v1'
PURPOSE = 'meeting_negotiation'


@dataclass(frozen=True)
class _AuthenticatedReply:
    context: object
    case_id: str
    message_id: str
    parent_id: str
    text: str

    @property
    def sender(self):
        return self.context.user_id


class NativeMeetingContinuationService(CoreMeetingContinuationService):
    contract = CONTRACT
    purpose = PURPOSE

    def _authority_valid_until(self, association, case):
        deadline = super()._authority_valid_until(association, case)
        if (case['status'] != 'consented'
                or type(association.get('reminder_offset_seconds')) is not int
                or association['reminder_offset_seconds'] != 900):
            return deadline
        import json
        from contracts.meeting_delivery import instant, slot
        selected = json.loads(case['selected_slot_json'])
        confirmed = slot({key: selected[key] for key in ('start_time', 'end_time', 'timezone')})
        # Consent schedules the explicitly admitted reminder; coordination expiry
        # must not cancel it. All current identity and immutable binding checks
        # still run, and the persisted negotiation deadline stays unchanged.
        return max(instant(deadline), instant(confirmed['start_time'])).isoformat()

    def _intents(self, case, association):
        import json
        from pathlib import Path
        prompts = Path(__file__).parents[1] / 'prompts/meetings'
        presentation = json.loads(case['payload_json'])
        for participant, candidate, message in super()._intents(case, association):
            if case['status'] == 'pending_decliner_input':
                alternative = presentation.get('alternative_slot')
                alternative_offer = ((prompts / 'native_alternative_offer.txt').read_text().format(**alternative)
                                     if alternative else '')
                message = (prompts / 'native_initial_offer.txt').read_text().format(
                    title=presentation['meeting_title'], start_time=case['original_start_time'],
                    end_time=case['original_end_time'], timezone=case['timezone'],
                    alternative_offer=alternative_offer.strip())
            elif candidate and candidate['slot_id'] != 'original':
                message = (prompts / 'native_candidate_vote.txt').read_text().format(
                    title=presentation['meeting_title'], start_time=candidate['start_time'],
                    end_time=candidate['end_time'], timezone=candidate['timezone'])
            yield participant, candidate, message.strip()

    def _reply_instruction(self, example):
        import json
        from pathlib import Path
        instructions = json.loads((Path(__file__).parents[1] / 'prompts/meetings/native_reply_instructions.json').read_text())
        kind = 'proposal' if 'slot' in example else 'availability' if 'availability' in example else 'vote'
        return instructions[kind]

    def run(self, case_id):
        import json
        from datetime import timedelta
        from agents.timer_occurrence import TimerOccurrenceStore
        from agents.durable_responsibility import TIMER, WAIT_TIMER, TERMINAL, DETERMINISTIC_CONTINUE
        from services.core_one_shot_timer_service import CoreOneShotTimerProvider
        from contracts.meeting_delivery import instant
        with self._locked(case_id):
            association = self.binding(case_id)
            case, _ = self._authority(association)
            if case['status'] == 'consented' and association.get('reminder_offset_seconds') is not None:
                selected = json.loads(case['selected_slot_json'])
                from pathlib import Path
                text = (Path(__file__).parents[1] / 'prompts/meetings/confirmed_native_meeting.txt').read_text().format(
                    title=json.loads(case['payload_json'])['meeting_title'], **selected).strip()
                with self.store._connect() as conn:
                    for recipient in association['recipient_conversations']:
                        self.enqueue_original_result(conn, case_id, text=text, semantic_round=1,
                                                     recipient_id=recipient)
                due = (instant(selected['start_time']) - timedelta(seconds=association['reminder_offset_seconds'])).isoformat()
                timers = TimerOccurrenceStore(self.store.path)
                record = self.responsibilities.get(association['responsibility_id'])
                if record.lifecycle_state == TERMINAL:
                    return record
                with self.store._connect() as conn:
                    timer = timers.schedule(conn, workflow_type=self.contract, workflow_id=case_id,
                        purpose='confirmed_meeting_reminder', semantic_round=1, scheduled_at=due)
                if timer.state == 'ACCEPTED':
                    return self._continue_reminder(association, case, timer, record)
                waits = [w for w in self.responsibilities.pending_waits(record.responsibility_id)
                         if w.kind == TIMER and w.source_ref == timer.timer_id]
                if not waits:
                    claim = self.responsibilities.claim(responsibility_id=record.responsibility_id,
                                                       owner_id='native-meeting-reminder-registration')
                    wait = self.responsibilities.register_wait(claim, kind=TIMER, source_ref=timer.timer_id,
                        correlation_key=case_id, lifecycle_state=WAIT_TIMER,
                        continuation_disposition=DETERMINISTIC_CONTINUE, deadline_at=due,
                        session_ref=association['original_conversation']['session_id'])
                else:
                    if len(waits) != 1 or record.lifecycle_state != WAIT_TIMER:
                        raise PermissionError('exact native reminder wait required')
                    wait = waits[0]
                binding = json.dumps(dict(association_hash=digest(association), selected_slot=selected),
                                     sort_keys=True, separators=(',', ':'))
                import hashlib
                with self.store._connect() as conn:
                    conn.execute("""UPDATE semantier_timer_occurrences SET core_binding_json=%s,
                        core_binding_hash=%s,responsibility_id=%s,expected_checkpoint_version=%s
                        WHERE timer_id=%s AND (core_binding_json IS NULL OR core_binding_json=%s)""",
                        (binding, hashlib.sha256(binding.encode()).hexdigest(), record.responsibility_id,
                         wait.expected_checkpoint_version, timer.timer_id, binding))
                timers.arm(timer_id=timer.timer_id,
                    provider=CoreOneShotTimerProvider(timers, self._validate_reminder_timer))
                return self.responsibilities.get(record.responsibility_id)
            return super()._run_locked(case_id)

    def accept_reminder_timer(self, timer_id, *, now=None):
        from agents.timer_occurrence import TimerOccurrenceStore
        from agents.durable_responsibility import TIMER
        from contracts.meeting_delivery import instant, utc
        timers = TimerOccurrenceStore(self.store.path)
        timer = timers.get(timer_id)
        if timer is None or timer.workflow_type != self.contract:
            raise PermissionError('native meeting timer required')
        with self._locked(timer.workflow_id):
            association = self.binding(timer.workflow_id)
            self._authority(association)
            if timer.state != 'SCHEDULED' or instant(now or utc()) < instant(timer.scheduled_at):
                return False
            with self.store._connect() as conn:
                wake = conn.execute('SELECT accepted FROM semantier_responsibility_wakes WHERE dedupe_key=%s',
                                    (timer.dedupe_key,)).fetchone()
                persisted = conn.execute('SELECT expected_checkpoint_version FROM semantier_timer_occurrences WHERE timer_id=%s',
                                         (timer_id,)).fetchone()
            if not wake or not wake['accepted']:
                self._validate_reminder_timer(timer_id, timer.scheduled_at)
                self.responsibilities.accept_wake(responsibility_id=association['responsibility_id'], kind=TIMER,
                    source_ref=timer_id, correlation_key=timer.workflow_id, dedupe_key=timer.dedupe_key,
                    expected_checkpoint_version=persisted['expected_checkpoint_version'], observed_at=now or utc())
            timers.mark_accepted(timer_id=timer_id)
        self.run(timer.workflow_id)
        return True

    def _continue_reminder(self, association, case, timer, record):
        import json
        from pathlib import Path
        from agents.durable_responsibility import EVENT, WAIT_EXTERNAL, TERMINAL, DETERMINISTIC_CONTINUE, WaitSpec
        from contracts.meeting_delivery import canonical
        prefix = 'meeting-negotiation:reminder:'
        effects = [e for e in self.effects(case['negotiation_id']) if e.effect_type.startswith(prefix)]
        if record.lifecycle_state == WAIT_EXTERNAL:
            if effects and all(e.state == 'COMPLETED' for e in effects):
                return self.responsibilities.terminate(responsibility_id=record.responsibility_id,
                    reason='native meeting reminders delivered', expected_lifecycle_state=WAIT_EXTERNAL,
                    expected_checkpoint_version=record.checkpoint_version)
            return record
        if record.lifecycle_state == TERMINAL:
            return record
        selected = json.loads(case['selected_slot_json'])
        text = (Path(__file__).parents[1] / 'prompts/meetings/confirmed_native_reminder.txt').read_text().format(**selected).strip()
        claim = self.responsibilities.claim(responsibility_id=record.responsibility_id, owner_id='native-meeting-reminder')
        waits = []
        with self.store._connect() as conn:
            self.responsibilities.assert_claim(claim, conn=conn)
            for participant in self.store.list_negotiation_participants(case['negotiation_id']):
                target = participant.get('message_user_id') or participant['attendee_user_id']
                if target not in association['recipient_conversations']:
                    raise PermissionError('native reminder recipient binding required')
                correlation = digest(dict(timer=timer.timer_id, recipient=target))
                payload = dict(case=case['negotiation_id'], participant_id=participant['attendee_user_id'],
                    recipient_id=target, round=int(case['current_round'])+1, slot_id=None,
                    state=case['status'], text=text, correlation=correlation,
                    association_hash=digest(association), contract=self.contract)
                effect = self.outbox.enqueue_ready(conn, workflow_id=case['negotiation_id'],
                    effect_type=prefix+correlation, semantic_round=1, canonical_payload=canonical(payload))
                waits.append(WaitSpec(kind=EVENT, source_ref=effect.effect_id, correlation_key=correlation))
        self.responsibilities.register_waits(claim, waits=tuple(waits), lifecycle_state=WAIT_EXTERNAL,
                                             continuation_disposition=DETERMINISTIC_CONTINUE)
        return self.responsibilities.get(record.responsibility_id)

    def _validate_reminder_timer(self, timer_id, scheduled_at):
        import json
        import hashlib
        with self.store._connect() as conn:
            timer = conn.execute('SELECT * FROM semantier_timer_occurrences WHERE timer_id=%s', (timer_id,)).fetchone()
        if not timer or timer['workflow_type'] != self.contract or timer['purpose'] != 'confirmed_meeting_reminder':
            raise PermissionError('native meeting timer required')
        association = self.binding(timer['workflow_id'])
        case, _ = self._authority(association)
        raw = timer['core_binding_json']
        if (not raw or hashlib.sha256(raw.encode()).hexdigest() != timer['core_binding_hash']
                or json.loads(raw)['association_hash'] != digest(association)
                or json.loads(raw)['selected_slot'] != json.loads(case['selected_slot_json'])
                or case['status'] != 'consented' or timer['scheduled_at'] != scheduled_at):
            raise PermissionError('native reminder timer binding changed')
        record = self.responsibilities.get(association['responsibility_id'])
        if not any(w.source_ref == timer_id and w.expected_checkpoint_version == record.checkpoint_version
                   for w in self.responsibilities.pending_waits(record.responsibility_id)):
            raise PermissionError('current native reminder wait required')

    def accept_authenticated(self, context, *, case_id, message_id, parent_id, text):
        import re
        if (not all(isinstance(v, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', v)
                    for v in (case_id, message_id, parent_id))
                or not isinstance(text, str) or len(text) > 16384):
            raise ValueError('bounded authenticated meeting reply required')
        return self._accept_reply(_AuthenticatedReply(context, case_id, message_id, parent_id, text))

    def _verify_reply_channel(self, association, event):
        from agents.wingman_profile_scope import _require_current_profile_owner
        if not isinstance(event, _AuthenticatedReply):
            raise PermissionError('authenticated native reply required')
        _require_current_profile_owner(event.context)
        participants = self.store.list_negotiation_participants(event.case_id)
        if not any((p.get('message_user_id') or p['attendee_user_id']) == event.sender for p in participants):
            raise PermissionError('admitted native participant required')

    @staticmethod
    def _input(event):
        return dict(sender=event.sender, workspace_id=event.context.workspace_id,
                    organization_id=event.context.organization_id, message_id=event.message_id,
                    parent_id=event.parent_id, text=event.text)

    def _authority(self, association, *, pending=False, **kwargs):
        case, binding = super()._authority(association, pending=pending)
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from agents.wingman_delegation import resolve_delegation_origin
        user = get_user_record(association['principal_id']) or {}
        context = background_identity_context(user_id=association['principal_id'],
            workspace_id=association['workspace_id'], workspace_slug=user.get('workspace_slug'),
            organization_id=association['organization_id'])
        origin = association.get('original_conversation')
        if (not isinstance(origin, dict) or resolve_delegation_origin(context, origin.get('session_key')) != origin):
            raise PermissionError('native meeting original conversation changed')
        return case, binding

    def _admission_lineage(self, context, session_key, recipient_conversations=None, reminder_offset_seconds=None):
        from agents.wingman_delegation import resolve_delegation_origin
        original = resolve_delegation_origin(context, session_key)
        recipients = {context.user_id: original}
        if recipient_conversations is not None:
            if not isinstance(recipient_conversations, (list, tuple)) or len(recipient_conversations) > 100:
                raise ValueError('bounded recipient conversations required')
            for recipient, key in recipient_conversations:
                origin = resolve_delegation_origin(recipient, key)
                if recipient.user_id in recipients and recipients[recipient.user_id] != origin:
                    raise PermissionError('recipient conversation conflict')
                recipients[recipient.user_id] = origin
        if reminder_offset_seconds is not None and (type(reminder_offset_seconds) is not int or reminder_offset_seconds != 900):
            raise ValueError('MVL reminder requires explicit fifteen-minute offset')
        return {'original_conversation': original, 'recipient_conversations': recipients,
                'reminder_offset_seconds': reminder_offset_seconds}

    def dispatch_pending(self, *, limit=32, transport_factory=None):
        if transport_factory is None:
            raise PermissionError("native meeting transport required")
        return super().dispatch_pending(limit=limit, transport_factory=transport_factory)

    def _admission_bot_binding(self, context):
        from agents.wingman_profile_lifecycle import materialize_wingman_profile, read_wingman_profile_labels
        from agents.wingman_profile_scope import authorize_wingman_author
        scope = materialize_wingman_profile(context)
        authorize_wingman_author(context, scope.bot_id)
        binding = dict(bot_id=scope.bot_id, profile_home=str(scope.profile_home),
                       user_id=context.user_id, workspace_id=context.workspace_id,
                       organization_id=context.organization_id)
        display_name, title = read_wingman_profile_labels(scope.profile_home)
        name = title or display_name or 'Wingman'
        return dict(native_profile=binding, bot_id=scope.bot_id, bot_generation=digest(binding),
                    author_display_name=name)

    def _bot_authority(self, association):
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from agents.wingman_profile_scope import authorize_wingman_author
        user = get_user_record(association['principal_id']) or {}
        context = background_identity_context(user_id=association['principal_id'],
            workspace_id=association['workspace_id'], workspace_slug=user.get('workspace_slug'),
            organization_id=association['organization_id'])
        scope = authorize_wingman_author(context, association['bot_id'])
        expected = dict(bot_id=scope.bot_id, profile_home=str(scope.profile_home),
                        user_id=context.user_id, workspace_id=context.workspace_id,
                        organization_id=context.organization_id)
        if association.get('native_profile') != expected or association.get('bot_generation') != digest(expected):
            raise PermissionError('native meeting Bot binding changed')
        return expected

    def enqueue_original_result(self, conn, case_id, *, text, semantic_round, recipient_id=None):
        """Caller couples business progress and this intent in its transaction."""
        from contracts.meeting_delivery import canonical
        association = self.binding(case_id)
        self._authority(association)
        if not isinstance(text, str) or not text.strip() or len(text) > 32768:
            raise ValueError('bounded meeting result required')
        target = recipient_id or association['principal_id']
        origin = association['recipient_conversations'].get(target)
        if not origin or origin.get('user_id') != target:
            raise PermissionError('admitted native result recipient required')
        effect_type = 'meeting-native-original-result'
        if target != association['principal_id']:
            effect_type += ':' + target
        payload = dict(contract=self.contract, association_hash=digest(association),
            responsibility_id=association['responsibility_id'], bot_id=association['bot_id'],
            original_conversation=origin, text=text)
        from agents.effect_outbox import derive_effect_identity
        from storage import hosted_postgres as pg
        if type(semantic_round) is not int or semantic_round < 1:
            raise ValueError('positive semantic round required')
        data = canonical(payload)
        identity = derive_effect_identity(workflow_id=case_id,
            effect_type=effect_type, semantic_round=semantic_round,
            canonical_payload=data)
        pg.begin_write(conn)
        conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))',
                     ('native-meeting-result:' + case_id + ':' + effect_type + ':' + str(semantic_round),))
        prior = conn.execute("""SELECT effect_id,request_hash FROM semantier_effect_outbox
            WHERE workflow_id=%s AND effect_type=%s
              AND semantic_round=%s""", (case_id, effect_type, semantic_round)).fetchall()
        if prior and (len(prior) != 1 or prior[0]['effect_id'] != identity.effect_id
                      or prior[0]['request_hash'] != identity.request_hash):
            raise PermissionError('meeting result identity conflict')
        return self.outbox.enqueue_ready(conn, workflow_id=case_id,
            effect_type=effect_type, semantic_round=semantic_round,
            canonical_payload=data)

    def project_original_result(self, case_id, effect_id):
        """Append once; uncertain effects reconcile only against an existing row."""
        import json
        from uuid import uuid4
        from hermes_state_backend import open_session_db
        with self._locked(case_id):
            association = self.binding(case_id)
            self._authority(association)
            effect = self.outbox.get(effect_id)
            if effect is None or effect.workflow_id != case_id or not (effect.effect_type == 'meeting-native-original-result' or
                    effect.effect_type.startswith('meeting-native-original-result:')):
                raise PermissionError('owned meeting result effect required')
            payload = json.loads(effect.canonical_payload)
            origin = payload.get('original_conversation') or {}
            target = origin.get('user_id')
            expected_type = 'meeting-native-original-result'
            if target != association['principal_id']:
                expected_type += ':' + str(target)
            if (effect.effect_type != expected_type
                    or origin != association['recipient_conversations'].get(target)
                    or payload.get('contract') != self.contract
                    or payload.get('association_hash') != digest(association)
                    or payload.get('responsibility_id') != association['responsibility_id']
                    or payload.get('bot_id') != association['bot_id']):
                raise PermissionError('meeting result effect authority changed')
            from agents.auth_session import background_identity_context
            from agents.gateway_identity import get_user_record
            from agents.wingman_delegation import original_conversation_db
            user = get_user_record(target) or {}
            ctx = background_identity_context(user_id=target,
                workspace_id=origin['workspace_id'], workspace_slug=user.get('workspace_slug'),
                organization_id=origin['organization_id'])
            from agents.wingman_delegation import resolve_delegation_origin
            if resolve_delegation_origin(ctx, origin['session_key']) != origin:
                raise PermissionError('native result recipient conversation changed')
            db = original_conversation_db(ctx)
            try:
                if effect.state in ('EFFECT_UNKNOWN', 'DISPATCHING', 'COMPLETED'):
                    rows = [row for row in db.get_messages(origin['session_id'])
                            if row.get('platform_message_id') == effect.effect_id]
                    if not rows:
                        return effect  # no evidence: never blindly resend
                    row = rows[0]
                    metadata = row.get('display_metadata') or {}
                    if (row.get('content') != payload['text']
                            or metadata.get('author_bot_id') != association['bot_id']
                            or metadata.get('internal_result_hash') != effect.request_hash):
                        raise PermissionError('native result receipt conflict')
                    if effect.state == 'DISPATCHING':
                        self.outbox.mark_effect_unknown(effect_id=effect_id,
                            attempt_id=effect.dispatch_attempt_id, failure_detail='recovered_dispatch')
                    if effect.state != 'COMPLETED':
                        self.outbox.reconcile_unknown_completed(effect_id=effect_id, receipt_ref=str(row['id']))
                    return self.outbox.get(effect_id)
                if effect.state != 'READY':
                    return effect
                attempt = uuid4().hex
                if not self.outbox.claim_dispatch(effect_id=effect_id, attempt_id=attempt):
                    return self.outbox.get(effect_id)
                try:
                    self._authority(self.binding(case_id))
                    mid = db.append_internal_result(origin['session_id'], payload['text'],
                        result_id=effect_id, result_hash=effect.request_hash, author_bot_id=association['bot_id'],
                        result_metadata=native_result_metadata(association, case_id, effect_id))
                    self._cut('after_native_result_append')
                    self.outbox.pin_provider_correlation(effect_id=effect_id, correlation_ref=str(mid))
                    self.outbox.mark_completed(effect_id=effect_id, attempt_id=attempt, receipt_ref=str(mid))
                except Exception as exc:
                    self.outbox.mark_effect_unknown(effect_id=effect_id, attempt_id=attempt,
                                                    failure_detail=type(exc).__name__)
                return self.outbox.get(effect_id)
            finally:
                db.close()


def native_result_metadata(association, case_id, effect_id):
    metadata = {'meeting_context':dict(owner_user_id=association['principal_id'],
        case_id=case_id, effect_id=effect_id, responsibility_id=association['responsibility_id'])}
    if association.get('author_display_name'):
        metadata['author_display_name'] = association['author_display_name']
    return metadata


class NativeMeetingTransport:
    """Existing meeting outbox transport into authenticated native conversations."""
    def __init__(self, owner, case_id):
        self.owner, self.case_id = owner, case_id
        association = owner.binding(case_id)
        owner._authority(association)
        self.generation = association['bot_generation']

    def send(self, payload, idempotency_key):
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from agents.wingman_delegation import resolve_delegation_origin
        from hermes_state_backend import open_session_db
        association = self.owner.binding(self.case_id)
        self.owner._authority(association)
        effects = [e for e in self.owner.effects(self.case_id) if e.idempotency_key == idempotency_key]
        if len(effects) != 1:
            raise PermissionError('exact native meeting effect required')
        import json
        effect = effects[0]
        if effect.state != 'DISPATCHING' or json.loads(effect.canonical_payload) != payload:
            raise PermissionError('current native meeting dispatch required')
        target = payload['recipient_id']
        origin = association.get('recipient_conversations', {}).get(target)
        if not origin or origin.get('user_id') != target:
            raise PermissionError('authenticated recipient conversation required')
        user = get_user_record(target) or {}
        ctx = background_identity_context(user_id=target, workspace_id=origin['workspace_id'],
            workspace_slug=user.get('workspace_slug'), organization_id=origin['organization_id'])
        if resolve_delegation_origin(ctx, origin['session_key']) != origin:
            raise PermissionError('recipient conversation changed')
        from agents.wingman_delegation import original_conversation_db
        db = original_conversation_db(ctx)
        try:
            mid = db.append_internal_result(origin['session_id'], payload['text'], result_id=effect.effect_id,
                result_hash=effect.request_hash, author_bot_id=association['bot_id'],
                result_metadata=native_result_metadata(association, self.case_id, effect.effect_id))
            return dict(delivered=[target], failed=[], message_ids={target: str(mid)})
        finally:
            db.close()


class NativeMeetingLifecycle:
    """Bounded application tick over existing tenant stores and timer driver."""
    def __init__(self, *, clock=None):
        from contracts.meeting_delivery import utc
        self.clock = clock or utc
        self._cursor = ''

    def tick(self):
        from agents.sessiondb_dev_selector import development_postgres_sessiondb

        if development_postgres_sessiondb():
            return 0

        import logging
        from agents.auth_db_postgres import connection
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from feishu_meeting_coordinator.store import MeetingCoordinatorStore
        from agents.timer_occurrence import TimerOccurrenceStore
        from services.core_one_shot_timer_service import CoreOneShotDueDriver
        with connection() as conn:
            rows = conn.execute("""SELECT user_id,workspace_id,organization_id
                FROM semantier_identity.winman_profile_bindings
                WHERE materialized AND user_id>%s ORDER BY user_id LIMIT 32""", (self._cursor,)).fetchall()
        if not rows:
            self._cursor = ''
            return 0
        for row in rows:
            self._cursor = row['user_id']
            try:
                user = get_user_record(row['user_id']) or {}
                ctx = background_identity_context(user_id=row['user_id'], workspace_id=row['workspace_id'],
                    workspace_slug=user.get('workspace_slug'), organization_id=row['organization_id'])
                owner = NativeMeetingContinuationService(MeetingCoordinatorStore(ctx.hermes_home / 'state.db'))
                with owner.store._connect() as conn:
                    cases = conn.execute("""SELECT b.negotiation_id FROM meeting_core_delivery_bindings b
                        JOIN semantier_responsibilities r
                        ON r.responsibility_id=b.association_json::jsonb->>'responsibility_id'
                        WHERE b.revoked_at IS NULL AND b.association_json::jsonb->>'contract'=%s
                          AND (r.lifecycle_state!='TERMINAL' OR EXISTS (
                            SELECT 1 FROM semantier_effect_outbox e
                            WHERE e.workflow_id=b.negotiation_id
                              AND e.effect_type LIKE 'meeting-native-original-result%%'
                              AND e.state!='COMPLETED'))
                        ORDER BY b.negotiation_id LIMIT 32""", (CONTRACT,)).fetchall()
                for case in cases:
                    try:
                        owner.recover(case['negotiation_id'])
                        owner.run(case['negotiation_id'])
                        with owner.store._connect() as conn:
                            results = conn.execute("""SELECT effect_id FROM semantier_effect_outbox
                                WHERE workflow_id=%s AND effect_type LIKE 'meeting-native-original-result%%'
                                  AND state!='COMPLETED' ORDER BY effect_id LIMIT 100""",
                                (case['negotiation_id'],)).fetchall()
                        for result in results:
                            owner.project_original_result(case['negotiation_id'], result['effect_id'])
                    except PermissionError:
                        continue  # A denied case cannot block this owner's other work.
                driver = CoreOneShotDueDriver(TimerOccurrenceStore(owner.store.path), owner.accept_reminder_timer,
                                               clock=self.clock, workflow_type=CONTRACT)
                driver.scan()
                for case in cases:
                    try:
                        ident = case['negotiation_id']
                        association = owner.binding(ident)
                        record = owner.responsibilities.get(association['responsibility_id'])
                        if record.lifecycle_state == 'WAIT_EXTERNAL':
                            owner.dispatch(ident, NativeMeetingTransport(owner, ident))
                            owner.run(ident)
                    except PermissionError:
                        continue
            except PermissionError:
                continue
            except Exception:
                logging.getLogger(__name__).exception('Native meeting continuation deferred')
        return len(rows)
