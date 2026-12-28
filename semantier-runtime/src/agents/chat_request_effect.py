"""Durable Main-turn admission using the existing execution outbox and native transcript."""
import hashlib
import logging
import json
from uuid import uuid4
from fastapi import HTTPException
from agents.effect_outbox import AtomicEffectOutbox, InvalidEffectTransition, derive_effect_identity
from storage import hosted_postgres as pg


_logger = logging.getLogger(__name__)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


class ChatRequestEffect:
    """A request may execute once; replay reads its pinned native message."""
    def __init__(self, kwargs, *, request_context=None, existing_only=False):
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record, get_user_organization_context
        from pathlib import Path
        self.metadata = kwargs['request_metadata']
        assistant_context = kwargs.get('assistant_workbench_context')
        self.assistant_metadata = (
            {'interaction_workbench_context': json.loads(assistant_context)}
            if assistant_context is not None else None
        )
        from agents.sessiondb_dev_selector import development_postgres_sessiondb

        scoped = request_context is not None
        if development_postgres_sessiondb() and not scoped:
            raise HTTPException(503, "cloud_sessiondb_isolation_unqualified")
        if scoped:
            self.context = request_context
            valid = (kwargs.get('user_id') == self.context.user_id
                     and kwargs.get('workspace_id') == self.context.workspace_id)
        else:
            user = get_user_record(kwargs.get('user_id')) or {}
            org = get_user_organization_context(user.get('user_id')) or {}
            self.context = background_identity_context(user_id=user.get('user_id'),
                workspace_id=kwargs.get('workspace_id'), workspace_slug=user.get('workspace_slug'),
                organization_id=org.get('organization_id'))
            valid = bool(user and user.get('workspace_id') == self.context.workspace_id)
        if not valid or not self.context.authenticated:
            raise HTTPException(403, 'Authenticated chat workspace required')
        if Path(kwargs['hermes_home']).resolve() != self.context.hermes_home.resolve():
            raise HTTPException(403, 'Chat execution workspace changed')
        self.session_id = kwargs['session_id']
        if not self.session_id.startswith(self.context.workspace_id + ':'):
            raise HTTPException(403, 'Chat execution conversation changed')
        self.scope_identity = None
        connect = None
        if scoped:
            from functools import partial
            from agents.sessiondb_dev_execution import scoped_chat_outbox_connection
            from agents.sessiondb_dev_selector import open_workspace_session_db
            from agents.task_process_boundary import scoped_runtime_credentials_protected

            self.db = open_workspace_session_db(self.context)
            self.scope_identity = list(self.db.scope.identity)
            connect = partial(
                scoped_chat_outbox_connection, self.db,
                sealed_workspace_ref=scoped_runtime_credentials_protected(),
            )
        else:
            from agents.webapi.session_routes import _workspace_session_db

            self.db = _workspace_session_db(self.context)
        try:
            session = self.db.get_session(self.session_id)
            if not session or session.get('ended_at') is not None:
                raise HTTPException(409, 'Current original conversation required')
            if scoped and (session.get('user_id') != self.context.user_id
                           or session.get('source') != 'api_server'
                           or self.db.development_session_creation_pending(self.session_id)):
                raise HTTPException(409, 'Current scoped conversation required')
            branch = kwargs.get('branch_selection')
            if branch is not None:
                rows = self.db.get_messages(self.session_id, limit=1, offset=branch['sequence'] - 1)
                row = rows[0] if rows else {}
                origin_metadata = row.get('display_metadata') or {}
                candidates = origin_metadata.get('interaction_workbench_branches')
                selection = (self.assistant_metadata or {}).get('interaction_workbench_context')
                if (
                    origin_metadata.get('interaction_workbench_context') != selection
                    or row.get('role') != 'assistant' or str(row.get('id')) != branch['messageId']
                    or not isinstance(candidates, list) or len(candidates) > 3
                    or sum(isinstance(item, dict) and item.get('id') == branch['branchId']
                           and item.get('text') == kwargs['branch_text'] for item in candidates) != 1
                ):
                    raise HTTPException(409, 'Workbench branch no longer matches its assistant origin')
                self.metadata = {**self.metadata, 'interaction_branch': branch}
            expected_model = kwargs.get('expected_model')
            if scoped and expected_model is not None:
                lock = self.db.get_session_model_config_value(self.session_id, 'browser_model_lock', {})
                if not isinstance(lock, dict) or lock.get('confirmed') is not True or lock.get('model') != expected_model:
                    raise HTTPException(409, 'Composer model selection changed')
            self.box = AtomicEffectOutbox(self.context.hermes_home / 'state.db', connect=connect)
            scope = dict(user_id=self.context.user_id, organization_id=self.context.organization_id,
                workspace_id=self.context.workspace_id, session_id=self.session_id,
                request_id=self.metadata['durable_request_id'])
            if scoped:
                scope['sessiondb_scope'] = self.scope_identity
            workflow = 'chat-request:' + hashlib.sha256(_canonical(scope)).hexdigest()
            payload_fields = {**scope, 'request_hash':self.metadata['durable_request_hash'],
                              'model':kwargs.get('model')}
            if kwargs.get('source_context') is not None:
                payload_fields['source_context_hash'] = hashlib.sha256(
                    kwargs['source_context'].encode('utf-8')).hexdigest()
            if branch is not None:
                payload_fields['interaction_branch'] = branch
            payload = _canonical(payload_fields)
            identity = derive_effect_identity(workflow_id=workflow, effect_type='native-main-turn',
                                              semantic_round=1, canonical_payload=payload)
            with self.box._connect() as conn:
                pg.begin_write(conn)
                if pg.is_postgres(conn):
                    conn.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))', (workflow,))
                prior = conn.execute(pg.sql_query(
                    'SELECT effect_id FROM semantier_effect_outbox WHERE workflow_id=?',
                    'SELECT effect_id FROM semantier_effect_outbox WHERE workflow_id=%s'), (workflow,)).fetchall()
                if prior and (len(prior) != 1 or prior[0]['effect_id'] != identity.effect_id):
                    raise HTTPException(409, 'Chat request identity conflict')
                if existing_only and not prior:
                    raise HTTPException(409, 'No committed request to recover')
                if not prior and any(self._request_row(row) for row in self.db.get_messages(self.session_id)):
                    raise HTTPException(409, 'Historical chat request already admitted; recover original history')
                if not existing_only:
                    self.box.enqueue_ready(conn, workflow_id=workflow, effect_type='native-main-turn',
                                       semantic_round=1, canonical_payload=payload)
            self.effect_id = identity.effect_id
            self.attempt_id = uuid4().hex
        except BaseException:
            self.db.close()
            raise

    def _request_row(self, row):
        metadata = row.get('display_metadata') or row.get('metadata') or {}
        return row.get('role') == 'user' and metadata.get('durable_request_id') == self.metadata['durable_request_id']

    def claim_or_replay(self):
        effect = self.box.get(self.effect_id)
        if effect.state == 'COMPLETED':
            return self._read_receipt(effect.receipt_ref)
        if effect.state in ('DISPATCHING', 'EFFECT_UNKNOWN') and effect.provider_correlation_ref:
            return self._recover_pinned(effect)
        self.reconciled_not_applied = effect.state == 'READY' and effect.failure_detail == 'g3_reconciled_not_applied'
        if effect.state != 'READY' or not self.box.claim_dispatch(effect_id=self.effect_id, attempt_id=self.attempt_id):
            raise HTTPException(409, 'Chat request pending or execution uncertain; recover original history')
        return None

    def _recover_pinned(self, effect):
        """Finish an acknowledged native write. This path can never claim a new dispatch."""
        receipt = effect.provider_correlation_ref
        pin = json.loads(receipt)
        if "text_capture" in pin:
            rows = self.db.get_messages(self.session_id)
            starts = [i for i, row in enumerate(rows) if self._request_row(row)]
            if len(starts) != 1 or starts[0] + 1 >= len(rows):
                raise HTTPException(409, "No captured native response")
            user, row = rows[starts[0]:starts[0]+2]
            metadata = row.get("display_metadata") or row.get("metadata") or {}
            original = user.get("display_metadata") or user.get("metadata") or {}
            if (pin["text_capture"] != effect.dispatch_attempt_id
                    or metadata.get("text_capture") != pin["text_capture"]
                    or original.get("durable_request_hash") != self.metadata["durable_request_hash"]
                    or row.get("tool_calls") or row.get("role") != "assistant"):
                raise HTTPException(409, "Native capture binding changed")
            pin.pop("text_capture")
            pin["message_id"] = str(row["id"])
            if self.scope_identity is not None:
                pin["message_uid"] = row.get("message_uid")
            receipt = _canonical(pin).decode()
        result = self._read_receipt(receipt)
        try:
            if effect.state == 'DISPATCHING':
                self.box.mark_effect_unknown(effect_id=self.effect_id, attempt_id=effect.dispatch_attempt_id,
                                             failure_detail='native_result_acknowledgement_lost')
            self.box.reconcile_unknown_completed(effect_id=self.effect_id, receipt_ref=receipt)
        except InvalidEffectTransition:
            current = self.box.get(self.effect_id)
            if current.state == "EFFECT_UNKNOWN" and effect.state == "DISPATCHING" and (
                    current.provider_correlation_ref == effect.provider_correlation_ref):
                return self._recover_pinned(current)
            if current.state != "COMPLETED" or current.receipt_ref != receipt:
                raise
        _logger.info("Native request receipt recovered effect=%s", self.effect_id)
        return result

    @property
    def _isolated_turn_holder(self):
        return "scoped-workspace:" + self.attempt_id

    def acquire_isolated_turn(self, *, lease_seconds):
        if not self.db.try_acquire_session_turn_lease(
            self.session_id, self._isolated_turn_holder, ttl_seconds=lease_seconds,
        ):
            raise HTTPException(409, "Scoped Workspace conversation already has an active turn")

    def release_isolated_turn(self):
        self.db.release_session_turn_lease(self.session_id, self._isolated_turn_holder)

    def finish_isolated_turn(self, text, usage, *, selected_text=False):
        completion_id = "chatcmpl-" + uuid4().hex
        if selected_text:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty decision response")
            current = self.box.get(self.effect_id)
            if current.state != "DISPATCHING" or current.dispatch_attempt_id != self.attempt_id:
                raise InvalidEffectTransition("Decision capture requires its admitted attempt")
            pin = dict(text_capture=self.attempt_id, session_id=self.session_id,
                       sessiondb_scope=self.scope_identity, content_hash=hashlib.sha256(text.encode()).hexdigest(),
                       completion_id=completion_id, usage=usage or {})
            self.box.pin_provider_correlation(effect_id=self.effect_id, correlation_ref=_canonical(pin).decode())
            self.assistant_metadata = {**(self.assistant_metadata or {}), "text_capture": self.attempt_id}
            _logger.info("Decision response received effect=%s", self.effect_id)
        self.db.append_message(
            self.session_id, "assistant", text, turn_lease_holder=self._isolated_turn_holder,
            **({"display_metadata": self.assistant_metadata} if self.assistant_metadata is not None else {}),
        )
        if selected_text:
            _logger.info("Decision response stored effect=%s", self.effect_id)
        self.complete(text, completion_id=completion_id, usage=usage, captured=selected_text)
        if selected_text:
            _logger.info("Decision receipt completed effect=%s", self.effect_id)
        return self.claim_or_replay()

    def prepare_isolated_user_message(self, message, *, source_history_message_ids=None):
        if source_history_message_ids is not None:
            rows = self.db.get_messages(self.session_id, latest=True, limit=2)
            if tuple(row.get("id") for row in rows) != source_history_message_ids:
                raise HTTPException(409, "Tender continuation history changed")
        history = self.db.get_messages_as_conversation(self.session_id)
        if self.reconciled_not_applied:
            rows = self.db.get_messages(self.session_id)
            matches = [row for row in rows if self._request_row(row)]
            if len(matches) != 1:
                raise HTTPException(409, 'Expected one original scoped request message')
            row = matches[0]
            metadata = row.get('display_metadata') or row.get('metadata') or {}
            if (row != rows[-1] or row.get('content') != message
                    or metadata.get('durable_request_hash') != self.metadata['durable_request_hash']
                    or not history or history[-1].get('role') != 'user'
                    or history[-1].get('content') != message):
                raise HTTPException(409, 'Original scoped request message changed')
            return history[:-1]
        self.db.append_message(self.session_id, 'user', message,
                               display_metadata=self.metadata, turn_lease_holder=self._isolated_turn_holder)
        return history

    def complete(self, text, *, completion_id=None, usage=None, captured=False):
        rows = self.db.get_messages(self.session_id)
        starts = [i for i, row in enumerate(rows) if self._request_row(row)]
        if len(starts) != 1:
            raise RuntimeError('exact native Main request row required')
        candidates = []
        for row in rows[starts[0]+1:]:
            if row.get('role') == 'user':
                break
            metadata = row.get('display_metadata') or row.get('metadata') or {}
            if (row.get('role') == 'assistant' and not row.get('tool_calls')
                    and not metadata.get('internal_result_hash') and not metadata.get('author_bot_id')
                    and isinstance(row.get('content'), str) and row['content'].strip() == text.strip()):
                candidates.append(row)
        if not candidates:
            raise RuntimeError('committed native Main result required')
        row = candidates[-1]
        fields = dict(session_id=self.session_id, message_id=str(row['id']),
            content_hash=hashlib.sha256(row['content'].encode()).hexdigest(),
            completion_id=completion_id or 'chatcmpl-'+self.effect_id, usage=usage or {})
        if self.scope_identity is not None:
            uid = row.get('message_uid')
            if not isinstance(uid, str) or not uid:
                raise RuntimeError('scoped native message UID required')
            fields.update(sessiondb_scope=self.scope_identity, message_uid=uid)
        receipt = _canonical(fields).decode()
        if not captured:
            self.box.pin_provider_correlation(effect_id=self.effect_id, correlation_ref=receipt)
        try:
            self.box.mark_completed(effect_id=self.effect_id, attempt_id=self.attempt_id, receipt_ref=receipt)
        except InvalidEffectTransition:
            # A concurrent retry may already have reconciled this exact native row.
            current = self.box.get(self.effect_id)
            if current.state != 'COMPLETED' or current.receipt_ref != receipt:
                raise

    def _read_receipt(self, receipt):
        pinned = json.loads(receipt)
        rows = [r for r in self.db.get_messages(self.session_id) if str(r['id']) == pinned['message_id']]
        if (pinned.get('sessiondb_scope') != self.scope_identity
                or pinned['session_id'] != self.session_id or len(rows) != 1
                or (self.scope_identity is not None and (
                    not pinned.get('message_uid') or pinned['message_uid'] != rows[0].get('message_uid')
                ))
                or rows[0].get('role') != 'assistant'
                or hashlib.sha256(rows[0]['content'].encode()).hexdigest() != pinned['content_hash']):
            raise HTTPException(409, 'Chat request native receipt changed')
        return dict(id=pinned['completion_id'], object='chat.completion',
            choices=[dict(index=0, message=dict(role='assistant',content=rows[0]['content']),finish_reason='stop')],
            usage=pinned['usage'])

    def completed_native_row(self):
        """Return only the assistant row bound by this request's completed receipt."""
        effect = self.box.get(self.effect_id)
        if effect.state in ("DISPATCHING", "EFFECT_UNKNOWN") and effect.provider_correlation_ref:
            self._recover_pinned(effect)
            effect = self.box.get(self.effect_id)
        if effect.state != 'COMPLETED' or not effect.receipt_ref:
            raise HTTPException(409, 'Completed native chat receipt required')
        self._read_receipt(effect.receipt_ref)
        pinned = json.loads(effect.receipt_ref)
        rows = [row for row in self.db.get_messages(self.session_id)
                if str(row['id']) == pinned['message_id']]
        if len(rows) != 1:
            raise HTTPException(409, 'Chat request native receipt changed')
        return rows[0]

    def uncertain(self, detail='native_chat_response_uncertain'):
        effect = self.box.get(self.effect_id)
        if effect.state == 'DISPATCHING' and effect.dispatch_attempt_id == self.attempt_id:
            try:
                self.box.mark_effect_unknown(effect_id=self.effect_id, attempt_id=self.attempt_id,
                                             failure_detail=detail)
            except InvalidEffectTransition:
                if self.box.get(self.effect_id).state not in ('COMPLETED', 'EFFECT_UNKNOWN'):
                    raise

    def close(self):
        self.db.close()
