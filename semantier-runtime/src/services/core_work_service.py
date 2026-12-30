"""Owner-scoped managed work, with durable responsibility as lifecycle owner."""
from contextlib import contextmanager
import hashlib
import json
import os
import re
import secrets
from datetime import UTC, datetime
from agents import job_store
from agents.durable_responsibility import (
    AGENT_CONTINUE,
    EVENT,
    READY,
    WAIT_EXTERNAL,
    DurableResponsibilityStore,
    ResponsibilityClaim,
    DurableResponsibilityError,
    StaleResponsibilityClaim,
    TERMINAL,
)
from contracts.operations_schedule import (
    ACCEPTED_RESULT_CHECK, OPERATIONS_DEV_RESULT_CHECK, is_operations_dev_schedule, operations_schedule_action,
    operations_result_check,
)
from storage import hosted_postgres as hosted

_KIND='managed_work.v1'
_ID = re.compile(r'^[A-Za-z0-9_.:-]{1,128}$')
_SEALED_CATALOG_LEASE_SECONDS = 12 * 60
_LAW_MAINTENANCE_SCHEMA = 'law_update_knowledge_admission.v1'
_SHA256 = re.compile(r'^(?:sha256:)?[a-f0-9]{64}$')


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


@contextmanager
def lock(context, work_id):
    """Session lock serializes recoverable handoffs; owner transactions remain separate."""
    c=job_store._connect()
    key='managed-work:'+context.organization_id+':'+context.workspace_id+':'+context.user_id+':'+work_id
    try:
        c.execute('SELECT pg_advisory_lock(hashtextextended(%s,0))',(key,))
        yield
    finally:
        c.close()  # Session closure releases the lock even after a process cut.


class CoreWorkService:
    def __init__(self):
        self._responsibilities = None

    @property
    def responsibilities(self):
        from agents.corework_execution import selected_execution_path

        path = selected_execution_path()
        if path is not None:
            return DurableResponsibilityStore(path)
        if self._responsibilities is None:
            self._responsibilities = DurableResponsibilityStore(job_store._db_path())
        return self._responsibilities

    def _cut(self, stage):
        pass  # Test-only process cut point; production performs no side effect.

    def _load(self, context, work_id):
        row=job_store.get_job(user_id=context.user_id,workspace_id=context.workspace_id,job_id=work_id)
        if row is None or row.get('kind')!=_KIND:
            raise KeyError(work_id)
        with job_store._connect() as c:
            scope=c.execute('SELECT organization_id FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND job_id=%s',(context.user_id,context.workspace_id,work_id)).fetchone()
        if scope is None or scope['organization_id']!=context.organization_id:
            raise KeyError(work_id)
        return row

    def _bind(self, context, row):
        expected=self.responsibilities.derive_id(responsibility_kind=_KIND,workspace_id=context.workspace_id,domain_ref=row['id'],workflow_id=_KIND,workflow_instance_id=context.organization_id+':'+context.user_id+':'+row['id'])
        if row.get('responsibility_id') not in (None,expected):
            raise RuntimeError('managed responsibility binding corrupted')
        if row.get('responsibility_id'):
            responsibility=self.responsibilities.get(expected)
            if responsibility is None:
                raise RuntimeError('bound managed responsibility missing')
            if (responsibility.responsibility_kind != _KIND or responsibility.workspace_id != context.workspace_id or responsibility.domain_ref != row['id'] or responsibility.workflow_id != _KIND or responsibility.workflow_instance_id != context.organization_id+':'+context.user_id+':'+row['id']):
                raise RuntimeError('managed responsibility scope mismatch')
        else:
            responsibility=self.responsibilities.ensure(responsibility_kind=_KIND,workspace_id=context.workspace_id,domain_ref=row['id'],workflow_id=_KIND,workflow_instance_id=context.organization_id+':'+context.user_id+':'+row['id'])
            self._cut('after_responsibility_ensure')
            row=job_store.bind_managed_work(context=context,work_id=row['id'],responsibility_id=responsibility.responsibility_id)
        return row,responsibility

    @staticmethod
    def _law_maintenance_input(value):
        """Validate the lineage envelope without claiming domain-owner authority."""
        if not isinstance(value, dict) or value.get('schema_ref') != _LAW_MAINTENANCE_SCHEMA:
            return None
        if set(value) != {'schema_ref', 'source', 'build', 'journey', 'completed_etl'}:
            raise ValueError('invalid law maintenance lineage')
        source, build, journey, etl = (
            value['source'], value['build'], value['journey'], value['completed_etl']
        )
        if not isinstance(source, dict) or set(source) != {
            'source_ref', 'version_ref', 'artifact_ref', 'artifact_sha256',
            'capture_sha256', 'authority_dependency_ref', 'evidence_refs',
        }:
            raise ValueError('invalid legal source lineage')
        if not isinstance(build, dict) or set(build) != {'build_ref', 'manifest_sha256'}:
            raise ValueError('invalid Law Pack build lineage')
        if not isinstance(journey, dict) or set(journey) != {'journey_ref', 'revision', 'phase'}:
            raise ValueError('invalid qualification journey lineage')
        if type(journey['revision']) is not int or journey['revision'] != 16 or not isinstance(journey['phase'], str):
            raise ValueError('invalid qualification journey revision')
        if not isinstance(etl, list) or len(etl) != 2:
            raise ValueError('both retained China-law ETL work receipts are required')

        def ref(raw):
            return isinstance(raw, str) and 1 <= len(raw) <= 512 and raw.strip() == raw

        def digest(raw):
            return isinstance(raw, str) and _SHA256.fullmatch(raw.removeprefix('sha256:')) is not None

        if not all(ref(source[k]) for k in ('source_ref', 'version_ref', 'artifact_ref', 'authority_dependency_ref')):
            raise ValueError('legal source references required')
        if not digest(source['artifact_sha256']) or not digest(source['capture_sha256']):
            raise ValueError('legal source digests required')
        evidence = source['evidence_refs']
        if not isinstance(evidence, list) or not evidence or not all(ref(item) for item in evidence) or len(set(evidence)) != len(evidence):
            raise ValueError('legal source evidence references required')
        if not ref(build['build_ref']) or not digest(build['manifest_sha256']):
            raise ValueError('Law Pack build pins required')
        if not ref(journey['journey_ref']) or journey['phase'] != 'CERTIFYING_CONTEXT':
            raise ValueError('qualification journey must be at CERTIFYING_CONTEXT')

        seen = set()
        for item in etl:
            if not isinstance(item, dict) or set(item) != {
                'work_ref', 'occurrence_ref', 'result_schema', 'checkpoint_version', 'evidence_refs'
            }:
                raise ValueError('invalid completed ETL work evidence')
            if (not ref(item['work_ref']) or not ref(item['occurrence_ref'])
                    or item['result_schema'] != 'china_law_etl_result.v1'
                    or type(item['checkpoint_version']) is not int or item['checkpoint_version'] != 2):
                raise ValueError('invalid completed ETL work pin')
            if item['occurrence_ref'] in seen:
                raise ValueError('duplicate completed ETL occurrence')
            seen.add(item['occurrence_ref'])
            pins = item['evidence_refs']
            if (not isinstance(pins, list) or not pins
                    or any(not isinstance(pin, dict) or set(pin) != {'kind', 'ref', 'sha256'}
                           or not ref(pin['kind']) or not ref(pin['ref']) or not digest(pin['sha256'])
                           for pin in pins)):
                raise ValueError('completed ETL evidence pins required')
        return journey

    def _ensure_law_maintenance_execution(self, row, responsibility, journey):
        """Bind the existing Work responsibility and park it on the native owner event."""
        context = self.responsibilities.bind_execution(responsibility.responsibility_id)
        correlation = f"{journey['journey_ref']}:revision:{journey['revision']}:{journey['phase']}"
        pending = self.responsibilities.pending_waits(responsibility.responsibility_id)
        if responsibility.lifecycle_state in {READY, 'RUNNING'} and not pending:
            claim = self.responsibilities.claim(
                responsibility_id=responsibility.responsibility_id,
                owner_id='law-knowledge-maintenance-registration',
                lease_seconds=5,
            )
            wait = self.responsibilities.register_wait(
                claim,
                kind=EVENT,
                source_ref=journey['journey_ref'],
                correlation_key=correlation,
                lifecycle_state=WAIT_EXTERNAL,
                continuation_disposition=AGENT_CONTINUE,
            )
            pending = [wait]
        if (len(pending) != 1 or pending[0].kind != EVENT
                or pending[0].source_ref != journey['journey_ref']
                or pending[0].correlation_key != correlation):
            raise DurableResponsibilityError('law maintenance wait lineage mismatch')
        current = self.responsibilities.get(responsibility.responsibility_id)
        if current is None or current.lifecycle_state != WAIT_EXTERNAL:
            raise DurableResponsibilityError('law maintenance responsibility is not waiting')
        return context, current, pending[0]

    def _law_execution_projection(self, row, responsibility):
        if self._law_maintenance_input(row.get('input')) is None:
            return None
        from agents.coordination_association import CoordinationAssociationStore, WorkRef

        with self.responsibilities._connect() as conn:
            basis = conn.execute(
                hosted.sql_query(
                    "SELECT checkpoint_hash FROM semantier_responsibility_checkpoints "
                    "WHERE responsibility_id=? AND checkpoint_version=0",
                    "SELECT checkpoint_hash FROM semantier_responsibility_checkpoints "
                    "WHERE responsibility_id=%s AND checkpoint_version=0",
                ),
                (responsibility.responsibility_id,),
            ).fetchone()
        if basis is None:
            return None
        work_ref = WorkRef('workflow_instance', responsibility.workflow_instance_id, responsibility.workflow_id)
        coordination_id = CoordinationAssociationStore.derive_context_id(
            workspace_id=responsibility.workspace_id,
            work_ref=work_ref,
            goal_ref=responsibility.domain_ref,
            goal_revision=str(basis['checkpoint_hash']),
        )
        context = CoordinationAssociationStore(self.responsibilities.db_path).get_context(coordination_id)
        if (context is None or context.work_ref != work_ref
                or context.goal_ref != row['id'] or context.workspace_id != responsibility.workspace_id):
            return None
        waits = self.responsibilities.pending_waits(responsibility.responsibility_id)
        return {
            'provider_id': 'core-work-knowledge-maintenance',
            'workflow_id': 'law-update-knowledge-admission',
            'workflow_version': 'v1',
            'coordination_id': context.coordination_id,
            'responsibility_id': responsibility.responsibility_id,
            'wait_ref': waits[0].wait_id if len(waits) == 1 else None,
        }

    def create(self, context, data):
        if not isinstance(data,dict) or set(data)!={'request_id','title','input'}:
            raise ValueError('expected request_id, title and input')
        ident=data['request_id']; title=data['title']
        if not isinstance(ident,str) or not _ID.fullmatch(ident) or not isinstance(title,str) or not title.strip() or len(title)>200 or not isinstance(data['input'],dict):
            raise ValueError('invalid work input')
        if data['input'].get('kind') == 'protected_native_operation.v1':
            from agents.native_protected_operation import current_native_receipt_contract, require_protected_native_work

            require_protected_native_work(context, ident, title, data['input'])
            if data['input'].get('receipt_namespace') != current_native_receipt_contract().namespace:
                raise PermissionError('NATIVE_EFFECT_OWNER_REQUIRED')
        text=canonical({'title':title,'input':data['input']})
        if len(text.encode())>32768: raise ValueError('work input too large')
        digest=hashlib.sha256(text.encode()).hexdigest()
        if 'project_case_binding' in data['input']:
            from contracts.project_case_work_binding import declared_case_binding

            declared_case_binding(data['input'], (context.organization_id, context.workspace_id, context.user_id))
        journey = self._law_maintenance_input(data['input'])
        with lock(context,ident):
            row,created=job_store.claim_managed_work(context=context,work_id=ident,request_hash=digest,title=title,work_input=data['input'])
            self._cut('after_identity_commit')
            row,r=self._bind(context,row)
            if journey is not None:
                _, r, _ = self._ensure_law_maintenance_execution(row, r, journey)
            return self.project(row,r),created

    @staticmethod
    def _project_weixin_drafts(reservation, execution):
        agreement_ready = any(
            reply.get("agreement") for reply in reservation.get("weixin_meeting_replies", {}).values()
        )
        if reservation.get("state") in {"reserved", "waiting"}:
            draft_kinds = ("text", "file")
        elif agreement_ready and reservation.get("state") == "completed":
            draft_kinds = ("file",)
        else:
            draft_kinds = ()
        if draft_kinds:
            for kind in draft_kinds:
                key = f"weixin_{kind}_drafts"
                drafts = reservation.get(key)
                if drafts:
                    approved = reservation.get(f"weixin_approved_{kind}_rounds", [])
                    projected = []
                    for draft in sorted(drafts.values(), key=lambda item: item["round"]):
                        item = {field: entry for field, entry in draft.items()
                                if field not in ("peer_scope", "counterproposal_effect_ref")}
                        item["approved"] = draft["round"] in approved
                        prior_ref = draft.get("counterproposal_effect_ref")
                        timed_proposal = draft.get("meeting_offer") or reservation.get("weixin_meeting_replies", {}).get(prior_ref)
                        if timed_proposal and not item["approved"]:
                            from contracts.meeting_delivery import instant

                            item["expired"] = instant(timed_proposal["slot"]["start_time"]) <= datetime.now(UTC)
                        projected.append(item)
                    execution[key] = projected
        if agreement_ready:
            execution["weixin_agreement_ready"] = True

    def project(self,row,r):
        status={'WAIT_TIMER':'scheduled','REQUIRE_USER':'waiting_for_owner','WAIT_EXTERNAL':'waiting_for_peer','READY':'ready','RUNNING':'running','TERMINAL':('completed' if 'result_hash' in row else 'cancelled')}.get(r.lifecycle_state)
        if status is None: raise RuntimeError('unsupported managed lifecycle')
        if status != 'completed' and 'result_hash' in row:
            raise RuntimeError('managed result without terminal responsibility')
        history=self.responsibilities.events(r.responsibility_id)
        reservation = row.get('execution_reservation')
        if reservation:
            for event in history:
                if event.get('event_type') == 'RESPONSIBILITY_CLAIMED' and event.get('payload', {}).get('lease_epoch') == reservation.get('lease_epoch'):
                    event['payload'].pop('owner_id', None)
        value={'kind':'managed', 'id':row['id'],'title':row['title'],'input':row['input'],'status':status,'checkpoint_version':r.checkpoint_version,'created_at':row['created_at'],'history':history, 'comments':row.get('comments', []), 'references':row.get('references', []), 'accountable_owner':row.get('accountable_owner'), 'responsible_executor':row.get('responsible_executor')}
        if workflow_execution := self._law_execution_projection(row, r):
            value['workflow_execution'] = workflow_execution
        if row.get('schedule'):
            value['schedule'] = {k:v for k,v in row['schedule'].items() if k not in {
                'scope','requests','pending_action','winman_arming','winman_continuation_claim',
            }}
            if status not in {'completed','cancelled'} and not reservation:
                value['status'] = 'paused' if row['schedule'].get('paused') else 'scheduled'
        if reservation:
            value['execution'] = {key: reservation[key] for key in ('run_id', 'lease_epoch', 'state') if key in reservation}
            if start := reservation.get('start'):
                value['execution']['start'] = start
            if reservation.get("state") == "reserved" and reservation.get("weixin_login_operation"):
                value["execution"]["weixin_login"] = (
                    "online" if reservation.get("weixin_login_online") else "pending"
                )
            self._project_weixin_drafts(reservation, value["execution"])
            if 'social_draft' in reservation:
                value['execution']['social_draft'] = reservation['social_draft']
            if 'monitoring' in reservation:
                value['execution']['monitoring'] = reservation['monitoring']
            if reservation.get('state') != 'completed':
                value['execution']['effects'] = 'uncertain'
        if status=='completed':
            if hashlib.sha256(canonical(row.get('result')).encode()).hexdigest()!=row['result_hash'] or not history or history[-1]['event_type']!='RESPONSIBILITY_CHECKPOINT_COMMITTED':
                raise RuntimeError('managed result integrity failure')
            value['result']=row['result']
        if status=='cancelled' and (not history or history[-1]['event_type']!='RESPONSIBILITY_TERMINATED' or history[-1]['payload'].get('reason')!='managed_work_cancelled'):
            raise RuntimeError('managed terminal reason missing')
        if operations_schedule_action(row.get('schedule')) == OPERATIONS_DEV_RESULT_CHECK:
            if run := row['schedule'].get('result_check_run'):
                value['status'] = status
                value['execution'] = {
                    'run_id': run['id'], 'lease_epoch': r.lease_epoch,
                    'state': {'running': 'started', 'waiting_for_peer': 'waiting'}.get(status, status),
                    'start': {'observed_at': run['started_at'], 'source': run['source']},
                }
            details = row['schedule']
            if (
                details.get('phase') == 'WAITING' and status == 'scheduled'
                and not reservation and not details.get('paused') and not details.get('pending_action')
            ):
                value['schedule']['operations_plan_editable'] = True
            blocked = details.get('temporal_blocked_by')
            if blocked and not details.get('result_check_run') and status not in ('completed', 'cancelled'):
                value['status'] = 'waiting_for_peer'
                value['waiting_for'] = {'kind': 'finish-to-start', 'work_id': blocked}
            elif status == 'waiting_for_peer':
                plan = operations_result_check(row['id'], row['input'])
                value['waiting_for'] = {'kind': 'work-result', 'work_id': plan.source_work}
            if status == 'completed' and value['result']['outcome'] != 'accepted':
                value['status'] = 'failed'
            if 'result' in value:
                value['result_ref'] = {'work_id': row['id'], 'revision': r.checkpoint_version}
            if assurance := self._accepted_dependency_assurance(row, r, value):
                value['operational_assurance'] = assurance
        return value

    @staticmethod
    def _accepted_dependency_assurance(row, responsibility, projected):
        """Read the bounded property's owner receipt; never infer live business health.

        The caller has already checked the Work result digest and commit history.
        This projection neither schedules a check nor emits a notice. Without an
        independently bound priority/urgency decision, those dimensions remain
        unknown even for a known acceptance-proof failure. A manual signed owner
        declaration may rank a verified exception as of its observation only.
        """
        try:
            plan = operations_result_check(row['id'], row['input'])
        except (KeyError, ValueError):
            return None
        if plan.operation != ACCEPTED_RESULT_CHECK:
            return None
        value = {
            'schema_version': 'operations_assurance.v1', 'scope': 'accepted_dependency',
            'health': 'unknown', 'reason': 'no_verified_acceptance_observation',
            'importance': 'unknown', 'urgency': 'unknown',
            'deadline': plan.deadline.isoformat(), 'observed_at': None, 'evidence': None,
        }
        run = row['schedule'].get('result_check_run')
        result = projected.get('result')
        evidence = projected.get('result_ref')
        history = projected['history']
        if (responsibility.lifecycle_state != TERMINAL or not isinstance(run, dict)
                or run.get('source') != 'core-work-result-checked' or not isinstance(run.get('id'), str)
                or row.get('result_attempt_hash') != run['id'] or not isinstance(result, dict)
                or result.get('kind') != 'operations_result_check.v1'
                or result.get('source_work') != plan.source_work
                or type(result.get('source_checkpoint')) is not int or result['source_checkpoint'] < 0
                or evidence != {'work_id': row['id'], 'revision': responsibility.checkpoint_version}
                or not history or history[-1]['event_type'] != 'RESPONSIBILITY_CHECKPOINT_COMMITTED'
                or history[-1]['payload'].get('checkpoint_version') != responsibility.checkpoint_version
                or history[-1]['payload'].get('lifecycle_state') != TERMINAL):
            return value

        reason = result.get('outcome')
        if reason == 'accepted':
            acceptance = result.get('source_acceptance')
            if (result['source_checkpoint'] < plan.minimum_checkpoint
                    or not isinstance(result.get('source_result_hash'), str)
                    or re.fullmatch(r'[a-f0-9]{64}', result['source_result_hash']) is None
                    or not isinstance(acceptance, dict)
                    or acceptance.get('kind') != 'operations_result_check.v1'
                    or acceptance.get('outcome') != 'accepted'
                    or not isinstance(acceptance.get('run_id'), str)
                    or not acceptance['run_id'] or projected.get('status') != 'completed'):
                return value
            value.update(health='normal', reason='accepted_dependency_verified')
        elif (reason in ('source_acceptance_unqualified', 'source_result_unavailable', 'deadline_before_receipt')
              and projected.get('status') == 'failed' and 'source_result_hash' not in result
              and 'source_acceptance' not in result):
            value['reason'] = reason
            # The receipt proves failure to qualify a property, not that a
            # human-critical exception or even the source's business failed.
            if reason == 'source_acceptance_unqualified' and result['source_checkpoint'] >= plan.minimum_checkpoint:
                value['health'] = 'risk'
        else:
            return value
        value['observed_at'] = history[-1]['created_at']
        value['evidence'] = {
            'work_ref': evidence, 'run_id': run['id'], 'result_hash': row['result_hash'],
            'source_work': plan.source_work, 'source_checkpoint': result['source_checkpoint'],
        }
        if value['health'] == 'risk' and plan.assurance is not None:
            triage = CoreWorkService._owner_exception_triage(row, responsibility, plan, value)
            if triage is not None:
                value.update(triage)

        return value

    @staticmethod
    def _owner_exception_triage(row, responsibility, plan, value):
        """Project a manual, retained owner declaration against the verified observation.

        A Work's positive/negative outcome alone cannot assign business impact.
        The admitted goal and latest safe resolution are caller-declared facts,
        not proof of actual business consequences or a grant to notify.
        """
        from contracts.meeting_delivery import instant

        basis = plan.assurance
        schedule = row.get('schedule')
        if not isinstance(schedule, dict) or operations_schedule_action(schedule) != OPERATIONS_DEV_RESULT_CHECK:
            return None
        admission = schedule.get('assurance_basis')
        scope = schedule.get('scope')
        accountable = row.get('accountable_owner')
        requests = schedule.get('requests')
        if (basis is None or not isinstance(admission, dict)
                or set(admission) != {'work_id', 'input_hash', 'checkpoint', 'request_id'}
                or admission['work_id'] != basis.goal_ref or basis.goal_ref != responsibility.domain_ref
                or type(admission['checkpoint']) is not int
                or not 0 <= admission['checkpoint'] < responsibility.checkpoint_version
                or not isinstance(scope, dict) or scope.get('workspace_id') != responsibility.workspace_id
                or not isinstance(accountable, dict) or not isinstance(scope.get('user_id'), str)
                or not isinstance(scope.get('organization_id'), str)
                or scope.get('user_id') != accountable.get('user_id')
                or responsibility.workflow_instance_id != f"{scope['organization_id']}:{scope['user_id']}:{basis.goal_ref}"
                or not isinstance(admission['request_id'], str) or not _ID.fullmatch(admission['request_id'])
                or not isinstance(requests, list) or not requests or not isinstance(requests[0], dict)
                or requests[0].get('action') != OPERATIONS_DEV_RESULT_CHECK
                or requests[0].get('request_id') != admission['request_id']):
            return None
        input_hash = hashlib.sha256(canonical({'title': row['title'], 'input': row['input']}).encode()).hexdigest()
        if row.get('request_hash') != input_hash or admission['input_hash'] != input_hash:
            return None
        intent = {
            'action': OPERATIONS_DEV_RESULT_CHECK, 'checkpoint': admission['checkpoint'],
            'scheduled_at': plan.not_before.isoformat(), 'handoff': 'running',
        }
        if requests[0].get('hash') != hashlib.sha256(canonical(intent).encode()).hexdigest():
            return None
        try:
            observed = instant(value['observed_at'])
        except (TypeError, ValueError, AttributeError):
            return None
        return {
            'importance': basis.importance,
            'urgency': 'urgent' if observed >= basis.latest_safe_resolution_at else 'nonurgent',
            'triage': {
                'basis': 'accepted_owner_goal_impact', 'goal_ref': basis.goal_ref,
                'impact_reason': basis.impact_reason,
                'latest_safe_resolution_at': basis.latest_safe_resolution_at.isoformat(),
                'observed_at': value['observed_at'],
                'work_ref': value['evidence']['work_ref'],
                'accepted_input_hash': input_hash, 'admission_request_id': admission['request_id'],
            },
        }

    def get(self,context,work_id):
        if not _ID.fullmatch(work_id): raise KeyError(work_id)
        with lock(context,work_id):
            row,r=self._bind(context,self._load(context,work_id))
            return self.project(row,r)

    def read_bound_work(self, context, work_id, *, verify_case_request=False):
        """Read an existing Work binding; never ensure or repair it."""
        if not _ID.fullmatch(work_id):
            raise KeyError(work_id)
        row = self._load(context, work_id)
        if not row.get("responsibility_id"):
            raise KeyError(work_id)
        if verify_case_request:
            from contracts.project_case_work_binding import verify_persisted_case_work_request

            request_hash = verify_persisted_case_work_request(row, work_id)
        row, responsibility = self._bind(context, row)
        projection = self.project(row, responsibility)
        if verify_case_request:
            projection["request_hash"] = request_hash
        return projection

    def agent_scopes(self, context):
        """Project actual delegation membership through this Work owner.

        Only existing exact Work rows are returned, using the same caller scope
        as get/list. Do not create/repair a binding through a read, and do not
        treat a scope reference as a permission to act.
        """
        from agents.coordination_association import CoordinationAssociationStore

        from agents.corework_execution import workflow_coordination_readable

        responsibilities = self.responsibilities
        bindings = ()
        if workflow_coordination_readable():
            associations = CoordinationAssociationStore(responsibilities.db_path)
            bindings = associations.list_agent_work_bindings(
                workspace_id=context.workspace_id, principal_ref=f"user:{context.user_id}",
                organization_id=context.organization_id, responsibilities=responsibilities,
            )
        scopes = {}
        scope_assurance = {}
        for binding in bindings:
            responsibility = responsibilities.get(binding.responsibility_id)
            if responsibility is None:
                continue
            try:
                row = self._load(context, responsibility.domain_ref)
            except KeyError:
                continue
            if row.get("responsibility_id") != binding.responsibility_id:
                continue
            d = binding.delegation_ref
            scope = scopes.setdefault(binding.scope_ref, {
                "scope_ref": binding.scope_ref,
                "kind": "native_delegation",
                "delegation_id": d.delegation_id,
                "subagent_id": d.subagent_id,
                "owner_session_ref": d.owner_session_ref,
                "work_ids": [],
            })
            if row["id"] not in scope["work_ids"]:
                scope["work_ids"].append(row["id"])
                # Project only current, typed member records already reached by
                # the same authority. No second inventory, repair or source
                # polling; unsupported and integrity-failed member status is
                # Unknown rather than Green.
                work_input = row.get("input")
                plan = work_input.get("plan") if isinstance(work_input, dict) else None
                if (isinstance(plan, dict) and plan.get("operation") == ACCEPTED_RESULT_CHECK
                        and operations_schedule_action(row.get("schedule")) == OPERATIONS_DEV_RESULT_CHECK):
                    try:
                        assurance = self.project(row, responsibility).get("operational_assurance")
                    except (KeyError, RuntimeError, DurableResponsibilityError):
                        assurance = None
                    if assurance and assurance.get("evidence") is not None:
                        scope_assurance.setdefault(binding.scope_ref, {})[row["id"]] = assurance["health"]
        # Protected Wingman already binds source-confirmed Work to a native
        # profile and its exact original conversation. Do not synthesize a
        # delegation admission or copy that assignment to a second store.
        from agents.corework_execution import persistent_work_workspace
        if persistent_work_workspace(context):
            from agents.wingman_continuation import profile_work_scopes
            for scope in profile_work_scopes(self, context):
                scopes[scope["scope_ref"]] = scope
        for ref, scope in scopes.items():
            observed = scope_assurance.get(ref)
            if observed:
                health = [observed.get(work_id, "unknown") for work_id in scope["work_ids"]]
                scope["assurance"] = {
                    "schema_version": "operations_assurance_summary.v1", "scope_ref": ref,
                    **{state: health.count(state) for state in ("normal", "risk", "unknown")},
                }
        return {"scopes": [
            {**scope, "work_ids": sorted(scope["work_ids"])} for scope in scopes.values()
        ]}

    def list(self,context,limit,cursor,*,origin_chat=None):
        if type(limit) is not int or not 1<=limit<=100 or not isinstance(cursor,str) or (cursor and not _ID.fullmatch(cursor)):
            raise ValueError('invalid pagination')
        if origin_chat is not None and not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', origin_chat):
            raise ValueError('invalid Chat reference')
        rows=job_store.list_managed_work(context=context,limit=limit,cursor=cursor,origin_chat=origin_chat)
        items=[self.get(context,row['id']) for row in rows[:limit]]
        return {'items':items,'next_cursor':rows[limit-1]['id'] if len(rows)>limit else None}

    def comment(self, context, work_id, data):
        if (not isinstance(data, dict) or set(data) != {'request_id', 'content', 'expected_version'}
            or not isinstance(data['request_id'], str) or not _ID.fullmatch(data['request_id'])
            or not isinstance(data['content'], str) or not data['content'].strip()
            or len(data['content'].encode()) > 8192 or type(data['expected_version']) is not int
            or data['expected_version'] < 0):
            raise ValueError('invalid comment')
        with lock(context, work_id):
            self._load(context, work_id)
            return job_store.append_managed_comment(context=context, work_id=work_id,
                request_id=data['request_id'], content=data['content'], expected_version=data['expected_version'])

    def reference(self, context, work_id, data):
        if (not isinstance(data, dict) or set(data) != {'request_id', 'kind', 'ref', 'expected_version'}
            or data['kind'] != 'work' or not isinstance(data['request_id'], str)
            or not _ID.fullmatch(data['request_id']) or not isinstance(data['ref'], str)
            or not _ID.fullmatch(data['ref']) or type(data['expected_version']) is not int
            or data['expected_version'] < 0):
            raise ValueError('invalid reference')
        with lock(context, work_id):
            self._load(context, work_id)
            return job_store.append_managed_reference(context=context, work_id=work_id,
                request_id=data['request_id'], ref=data['ref'], expected_version=data['expected_version'])

    def _validate_series(self, context, row, *, reserving=False):
        series_id=row.get('schedule',{}).get('series_id')
        if not series_id:return
        parent=job_store.get_job(user_id=context.user_id,workspace_id=context.workspace_id,job_id=series_id)
        s=(parent or {}).get('schedule',{})
        pending=s.get('pending_action') or {}
        if (not parent or parent.get('kind')!='managed_schedule.v1'
            or s.get('scope',{}).get('organization_id')!=context.organization_id
            or s.get('current_work_id')!=row['id'] or s.get('phase')!='SERIES_ACTIVE'
            or pending.get('data',{}).get('action')=='cancel'
            or (reserving and (s.get('paused') or pending))):
            raise DurableResponsibilityError('recurring schedule changed; refresh')
        return parent

    def reserve_execution(self, context, work_id, *, run_id, schedule_version=None, skill=None, model_binding=None):
        """Reserve at most one native dispatch; lost reservations never redispatch."""
        if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', run_id):
            raise ValueError('invalid execution identity')
        with lock(context, work_id):
            row = self._load(context, work_id)
            native_contract = None
            if row['input'].get('kind') == 'protected_native_operation.v1':
                from agents.native_protected_operation import current_native_receipt_contract, require_protected_native_work

                native = require_protected_native_work(context, work_id, row['title'], row['input'])
                native_contract = current_native_receipt_contract()
                if (skill != native.plugin_id or run_id != 'native-' + work_id or schedule_version is not None
                        or model_binding is not None or row.get('schedule')
                        or row['input'].get('receipt_namespace') != native_contract.namespace):
                    raise PermissionError('NATIVE_EFFECT_OWNER_REQUIRED')
            schedule = row.get('schedule')
            if row["input"].get("kind") == "platform_public_data_refresh.v1":
                raise DurableResponsibilityError("platform data Work requires its native deterministic owner")
            if row["input"].get("kind")=="social_media_draft.v1" and skill!="semantier--social-media-publishing":
                raise DurableResponsibilityError("social draft execution requires the native effect owner")
            if is_operations_dev_schedule(schedule):
                raise DurableResponsibilityError('Operations Development timer has no dispatch authority')
            if schedule and 'winman_reminder' in schedule:
                raise DurableResponsibilityError('protected reminder requires its retained effect')
            parent = self._validate_series(context,row,reserving=True)
            if schedule and (schedule_version != schedule['version'] or schedule['phase'] != 'WOKEN' or schedule.get('paused') or schedule.get('pending_action')):
                raise DurableResponsibilityError('use the current scheduled-work action')
            if 'execution_reservation' in row:
                return None
            row, responsibility = self._bind(context, row)
            owner = hashlib.sha256(secrets.token_bytes(32)).hexdigest()
            lease_seconds = 180
            if native_contract is not None:
                lease_seconds = native_contract.lease_seconds
            elif row["input"].get("kind")=="social_media_draft.v1" and skill=="semantier--social-media-publishing":
                lease_seconds=12*60
            elif row["input"].get("connector") == "weixin_pc":
                from agents.weixin_pc_connection import WEIXIN_CLAIM_SECONDS

                lease_seconds = WEIXIN_CLAIM_SECONDS
            elif (os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
                  and row["input"].get("kind") == "china_law_catalog_etl.v1"
                  and "historical" not in row["input"] and parent and parent["input"] == row["input"]
                  and parent["schedule"].get("catalog_session")):
                from agents.corework_execution import scheduler_owner

                if scheduler_owner():
                    # Bound the deterministic two-publisher acquisition and preparation as one native claim.
                    lease_seconds = _SEALED_CATALOG_LEASE_SECONDS
            claim = self.responsibilities.claim(
                responsibility_id=responsibility.responsibility_id, owner_id=owner, lease_seconds=lease_seconds,
            )
            self._cut('after_execution_claim')
            if not job_store.reserve_managed_execution(
                context=context, work_id=work_id, run_id=run_id, claim=claim, skill=skill,
                model_binding=model_binding,
            ):
                raise RuntimeError('execution reservation conflict')
            self._cut('after_execution_reservation')
            return claim

    def reserve_platform_occurrence(self, context, work_id, *, run_id, schedule_version, authorize):
        """Atomically reserve or recover only a replay-safe platform data Work.

        A new attempt after lease expiry is valid because the source scan is
        window-idempotent and publication is immutable + generation-fenced.
        No ordinary/native side-effect reservation is eligible for this path.
        """
        from contracts.platform_data_pipeline import validate_work

        with lock(context, work_id):
            row = self._load(context, work_id)
            validate_work(row["input"])
            schedule = row.get("schedule") or {}
            if (schedule.get("version") != schedule_version or schedule.get("phase") != "WOKEN"
                    or schedule.get("paused") or schedule.get("pending_action")):
                raise DurableResponsibilityError("current platform timer required")
            self._validate_series(context, row, reserving=True)
            authorize(row["input"], schedule["series_id"])
            row, responsibility = self._bind(context, row)
            if row.get("result_hash"):
                return None
            if (responsibility.lease_expires_at and
                    datetime.fromisoformat(responsibility.lease_expires_at)
                    > datetime.now(UTC)):
                return None
            prior = row.get("execution_reservation")
            if prior and prior.get("state") not in {"reserved", "stopped", "uncertain"}:
                raise DurableResponsibilityError("platform execution result requires reconciliation")
            # A fourth claim settles exhaustion with no external acquisition.
            # Recovery of that terminal-only write is safe; no fifth acquisition.
            attempt = min((prior or {}).get("platform_attempt", 0) + 1, 4)
            def retain(conn, claim):
                job_store.retain_platform_occurrence_reservation(conn, context=context, work_id=work_id,
                    expected_input=row["input"], prior=prior, claim=claim, run_id=run_id, attempt=attempt)
            claim = self.responsibilities.claim(
                responsibility_id=responsibility.responsibility_id,
                owner_id=hashlib.sha256(secrets.token_bytes(32)).hexdigest(),
                lease_seconds=360, transaction_hook=retain,
            )
            return claim, attempt

    def social_draft_effect(self,context,*,pin,session_ref,action,target,witness=None,draft_ref=None):
        """One existing durable Work claim for bounded native effects.

        The signed native business edge supplies the verified task/target and
        independently observed document witness. Lost claims never replay.
        """
        from contracts.social_draft_receipt import exact_pin,receipt_identity
        expected=exact_pin(pin,session_ref)
        work_id=receipt_identity(pin)
        run_id="native-"+work_id
        if action=="reserve_import":
            work,_=self.create(context,{"request_id":work_id,"title":"Prepare social media draft","input":expected})
            old=work.get("execution")
            if old is not None:
                receipt=old.get("social_draft")
                return {"status":(receipt or {}).get("status","IMPORT_UNKNOWN"),"dispatch":False,
                        "reconcile_only":True,"work_ref":work_id,"receipt":receipt}
            claim=self.reserve_execution(context,work_id,run_id=run_id,skill="semantier--social-media-publishing")
            if claim is None:
                return {"status":"IMPORT_UNKNOWN","dispatch":False,"reconcile_only":True,"work_ref":work_id}
        else:
            with lock(context,work_id):
                row,responsibility=self._bind(context,self._load(context,work_id))
                retained=row.get("execution_reservation") or {}
                if row.get("input")!=expected or retained.get("run_id")!=run_id:
                    raise DurableResponsibilityError("social draft work identity mismatch")
                if row.get("result_hash"):
                    receipt=retained.get("social_draft") or {}
                    if action in {"attest_listing","attest_readback"}:
                        from contracts.social_draft_receipt import transition
                        try:
                            transition(receipt,action,target,witness,draft_ref)
                        except (ValueError,KeyError) as exc:
                            raise DurableResponsibilityError("social draft verification conflict") from exc
                    return {"status":"DRAFT_SAVED_VERIFIED","dispatch":False,"reconcile_only":True,
                            "work_ref":work_id,"receipt":receipt}
                claim=ResponsibilityClaim(responsibility.responsibility_id,responsibility.lease_owner,
                    retained["lease_epoch"],responsibility.lease_expires_at,retained["checkpoint_version"])
        result=job_store.retain_managed_social_draft_effect(context=context,work_id=work_id,expected_input=expected,
            run_id=run_id,claim=claim,action=action,target=target,witness=witness,draft_ref=draft_ref)
        if action=="attest_readback" and result["status"]=="DRAFT_SAVED_VERIFIED":
            try:
                self.finish_execution(context,work_id,claim=claim,run_id=run_id,
                    result={"status":"DRAFT_SAVED_VERIFIED","draft_ref":draft_ref,"document_witness":witness})
            except StaleResponsibilityClaim:
                result["lifecycle_pending"]=True
        return result

    def validate_execution(self, context, work_id, *, claim, run_id):
        """Validate exact scoped reservation and live fence; caller holds work lock."""
        row, responsibility = self._bind(context, self._load(context, work_id))
        reservation = row.get('execution_reservation') or {}
        self._validate_series(context,row)
        if (reservation.get('state') != 'reserved' or reservation.get('run_id') != run_id or
            reservation.get('responsibility_id') != claim.responsibility_id or
            reservation.get('lease_epoch') != claim.lease_epoch or
            reservation.get('checkpoint_version') != claim.checkpoint_version or
            responsibility.responsibility_id != claim.responsibility_id or
            not responsibility.lease_expires_at or
            datetime.fromisoformat(responsibility.lease_expires_at) <= datetime.now(UTC)):
            raise StaleResponsibilityClaim('execution reservation is stale')
        self.responsibilities.assert_claim(claim)
        return row

    def bind_weixin_connection(self, context, work_id, *, claim, run_id, check_authority,
                              ensure_daemon, login, read_token, wait):
        """Build a connector for an already admitted Weixin task and account."""
        from agents.weixin_pc_connection import WeixinTaskConnectionDispatcher

        attempt_identity = canonical([
            context.organization_id, context.workspace_id, context.user_id,
            work_id, claim.responsibility_id, claim.checkpoint_version,
        ])
        attempt_key = "semantier-work-login:" + hashlib.sha256(attempt_identity.encode()).hexdigest()

        def validate():
            check_authority()
            try:
                with lock(context, work_id):
                    self.validate_execution(context, work_id, claim=claim, run_id=run_id)
            except (KeyError, StaleResponsibilityClaim):
                raise PermissionError("Current Weixin work claim required") from None

        def retain(operation_id):
            check_authority()
            try:
                self.retain_weixin_login_attempt(
                    context, work_id, claim=claim, run_id=run_id, operation_id=operation_id,
                )
            except (KeyError, StaleResponsibilityClaim):
                raise PermissionError("Current Weixin work claim required") from None

        validate()
        return WeixinTaskConnectionDispatcher(
            validate_claim=validate, ensure_daemon=ensure_daemon, login=login,
            read_token=read_token, retained_attempt_key=attempt_key, retain_attempt=retain, wait=wait,
        )

    def retain_weixin_login_attempt(self, context, work_id, *, claim, run_id, operation_id, online=False):
        """Retain the native reference under the live managed work claim."""
        if not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", operation_id):
            raise ValueError("Invalid Weixin login operation")
        with lock(context, work_id):
            self.validate_execution(context, work_id, claim=claim, run_id=run_id)
            job_store.retain_managed_weixin_login(
                context=context, work_id=work_id, claim=claim, run_id=run_id,
                operation_id=operation_id, online=online,
            )

    def read_weixin_login_qr(self, context, work_id, *, login, check_authority):
        """Read QR bytes for the signed owner and the current work reservation."""
        def retained_attempt():
            check_authority()
            with lock(context, work_id):
                row = self._load(context, work_id)
                self._validate_series(context, row)
                reservation = row.get("execution_reservation") or {}
                operation_id = reservation.get("weixin_login_operation")
                if (reservation.get("state") != "reserved" or operation_id is None
                        or reservation.get("weixin_login_online")):
                    return None
                responsibility = self.responsibilities.get(reservation.get("responsibility_id"))
                if (responsibility is None
                        or responsibility.lease_epoch != reservation.get("lease_epoch")
                        or responsibility.checkpoint_version != reservation.get("checkpoint_version")
                        or not responsibility.lease_expires_at
                        or datetime.fromisoformat(responsibility.lease_expires_at)
                        <= datetime.now(UTC)):
                    return None
                return (reservation["run_id"], reservation["lease_epoch"],
                        reservation["checkpoint_version"], operation_id)

        attempt = retained_attempt()
        if attempt is None:
            return None
        image = login.qr_for_owner(attempt[-1])
        return image if retained_attempt() == attempt else None

    def park_weixin_approval(self, context, work_id, *, claim, run_id):
        """Release the runner into an owner-addressed wait without losing the draft."""
        from agents.durable_responsibility import DETERMINISTIC_CONTINUE, REQUIRE_USER, USER

        with lock(context, work_id):
            row = self.validate_execution(context, work_id, claim=claim, run_id=run_id)
            reservation = row["execution_reservation"]
            pending = {}
            for kind in ("text", "file"):
                drafts = reservation.get(f"weixin_{kind}_drafts", {})
                approved = set(reservation.get(f"weixin_approved_{kind}_rounds", []))
                pending[kind] = sorted(draft["round"] for draft in drafts.values() if draft["round"] not in approved)
            if not any(pending.values()):
                return False

            def retain(connection, waits):
                job_store.retain_weixin_wait(
                    connection, context=context, work_id=work_id, claim=claim, run_id=run_id,
                    wait_id=waits[0].wait_id, proposal_rounds=pending["text"], file_rounds=pending["file"],
                )

            self.responsibilities.register_wait(
                claim, kind=USER, source_ref="user:" + context.user_id,
                correlation_key="weixin-proposal:" + work_id,
                lifecycle_state=REQUIRE_USER, continuation_disposition=DETERMINISTIC_CONTINUE,
                transaction_hook=retain,
            )
            return True

    def wake_weixin_approval(self, context, work_id):
        """Signal the original owner wait once every retained draft is approved."""
        from agents.durable_responsibility import READY, REQUIRE_USER, USER

        with lock(context, work_id):
            row = self._load(context, work_id)
            reservation = row.get("execution_reservation") or {}
            wait_id = reservation.get("weixin_approval_wait")
            if (reservation.get("state") != "waiting" or not wait_id
                    or not job_store.weixin_wait_is_approved(reservation)):
                return False
            record = self.responsibilities.get(reservation["responsibility_id"])
            if record is None or record.workspace_id != context.workspace_id or record.domain_ref != work_id:
                raise PermissionError("The retained Weixin wait is outside this work")
            if record.lifecycle_state == READY:
                return False
            if record.lifecycle_state != REQUIRE_USER or record.current_wait_ref != wait_id:
                raise PermissionError("The retained Weixin wait changed")
            owner_ref = "user:" + context.user_id
            waits = self.responsibilities.pending_waits(record.responsibility_id)
            if not any(wait.wait_id == wait_id and wait.kind == USER and wait.source_ref == owner_ref
                       and wait.correlation_key == "weixin-proposal:" + work_id for wait in waits):
                raise PermissionError("The retained Weixin wait does not belong to the owner")
            receipt = self.responsibilities.signal_user_wait(
                responsibility_id=record.responsibility_id, workspace_id=context.workspace_id,
                actor_ref=owner_ref, request_id="weixin-approval:" + wait_id, wait_id=wait_id,
                expected_checkpoint_version=record.checkpoint_version,
                expected_checkpoint_hash=record.checkpoint_hash,
            )
            if not receipt["accepted"]:
                raise PermissionError("The retained Weixin approval wake was refused")
            return True

    def _recoverable_weixin_reply(self, row, record):
        """Allow a fresh reply run only when the previous run left no new effects."""
        from agents.effect_outbox import AtomicEffectOutbox
        from agents.weixin_pc_effect import FILE_EFFECT, TEXT_EFFECT
        from contracts.meeting_delivery import instant

        reservation = row.get("execution_reservation") or {}
        if (not row["input"].get("native_origin")
                or not reservation.get("resumed_from_run_id")
                or not reservation.get("weixin_peer_wait")
                or reservation.get("weixin_pending_file_rounds")
                or set(reservation.get("weixin_pending_rounds", ())) - {1}
                or reservation.get("weixin_approved_text_rounds") != [1]
                or record.lifecycle_state != "RUNNING" or record.current_wait_ref is not None
                or record.responsibility_id != reservation.get("responsibility_id")
                or record.lease_epoch != reservation.get("lease_epoch")
                or record.checkpoint_version != reservation.get("checkpoint_version")
                or not record.lease_expires_at
                or instant(record.lease_expires_at) > datetime.now(UTC)):
            return False
        reply = job_store.matching_weixin_peer_reply(reservation)
        if not reply or reply.get("delivery_round") != 1:
            return False
        agreement = reservation.get("weixin_meeting_replies", {}).get(reply["delivery_effect_ref"], {}).get("agreement")
        if agreement:
            if (reservation.get("state") != "stopped" or reservation.get("process_status") != "timeout"
                    or reservation.get("weixin_file_drafts") or reservation.get("weixin_pack_recovered")):
                return False
        elif reservation.get("weixin_meeting_replies"):
            return False
        elif reservation.get("state") == "stopped":
            if (reservation.get("process_status") != "timeout"
                    or not reservation.get("weixin_reply_recovered")
                    or reservation.get("weixin_reply_format_recovered")):
                return False
            rejected = set()
            for event in reversed(row.get("progress_events", ())):
                if event.get("type") == "system":
                    break
                if event.get("name") != "weixin_pc_record_meeting_reply":
                    continue
                call = event.get("tool_call_id")
                if event.get("type") == "tool_result" and event.get("is_error") and call:
                    rejected.add(call)
                if (event.get("type") == "tool_use" and call in rejected
                        and event.get("input") == {
                            "effect_ref": reply["delivery_effect_ref"],
                            "message_id": reply["message_id"], "interpretation": "accept",
                        }):
                    break
            else:
                return False
            if event.get("type") != "tool_use":
                return False
        elif reservation.get("state") != "uncertain" or reservation.get("weixin_reply_recovered"):
            return False
        outbox = AtomicEffectOutbox(job_store._db_path())
        effect = outbox.get(reply["delivery_effect_ref"])
        if (not effect or effect.effect_type != TEXT_EFFECT or effect.state != "COMPLETED"
                or not effect.receipt_ref or effect.semantic_round != 1):
            return False
        return (outbox.list_effects(workflow_id=effect.workflow_id, effect_type=TEXT_EFFECT) == [effect]
                and not outbox.list_effects(workflow_id=effect.workflow_id, effect_type=FILE_EFFECT))

    def reserve_weixin_approval_resume(self, context, work_id, *, run_id, after_peer=False):
        """Reclaim a parked Weixin turn with a new fenced run identity."""
        from agents.durable_responsibility import READY

        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
            raise ValueError("Invalid execution identity")
        with lock(context, work_id):
            row = self._load(context, work_id)
            reservation = row.get("execution_reservation") or {}
            _, record = self._bind(context, row)
            recovering = after_peer and self._recoverable_weixin_reply(row, record)
            if after_peer:
                eligible = recovering or (reservation.get("state") == "waiting_peer" and reservation.get("weixin_peer_wait")
                            and job_store.matching_weixin_peer_reply(reservation))
            else:
                eligible = (reservation.get("state") == "waiting" and reservation.get("weixin_approval_wait")
                            and job_store.weixin_wait_is_approved(reservation))
            if row["input"].get("connector") != "weixin_pc" or not eligible:
                return None
            if ((not recovering and record.lifecycle_state != READY)
                    or record.responsibility_id != reservation.get("responsibility_id")
                    or record.current_wait_ref is not None):
                return None
            prior_run_id = reservation["run_id"]
            if run_id == prior_run_id:
                raise ValueError("Weixin resumption requires a fresh run identity")

            def retain(connection, claim):
                job_store.reserve_weixin_approval_resume(
                    connection, context=context, work_id=work_id, prior_run_id=prior_run_id,
                    run_id=run_id, claim=claim, after_peer=after_peer, recovering=recovering,
                )

            from agents.weixin_pc_connection import WEIXIN_CLAIM_SECONDS

            return self.responsibilities.claim(
                responsibility_id=record.responsibility_id, owner_id=secrets.token_hex(32),
                lease_seconds=WEIXIN_CLAIM_SECONDS, transaction_hook=retain,
            )

    def park_weixin_peer(self, context, work_id, *, claim, run_id, sent_effects):
        from agents.durable_responsibility import AGENT_CONTINUE, EVENT, WAIT_EXTERNAL

        if not sent_effects or len(set(sent_effects)) != len(sent_effects):
            raise ValueError("Distinct sent Weixin effects required")
        with lock(context, work_id):
            self.validate_execution(context, work_id, claim=claim, run_id=run_id)

            def retain(connection, waits):
                job_store.retain_weixin_wait(
                    connection, context=context, work_id=work_id, claim=claim, run_id=run_id,
                    wait_id=waits[0].wait_id, effects=sent_effects,
                )

            self.responsibilities.register_wait(
                claim, kind=EVENT, source_ref=sent_effects[-1],
                correlation_key="weixin-reply:" + work_id,
                lifecycle_state=WAIT_EXTERNAL, continuation_disposition=AGENT_CONTINUE,
                transaction_hook=retain,
            )

    def wake_weixin_peer(self, context, work_id):
        """Wake the exact parked proposal using a retained correlated native reply."""
        from agents.durable_responsibility import EVENT, WAIT_EXTERNAL

        with lock(context, work_id):
            row = self._load(context, work_id)
            reservation = row.get("execution_reservation") or {}
            sent = reservation.get("weixin_sent_effects", [])
            if reservation.get("state") != "waiting_peer" or not sent:
                return False
            _, record = self._bind(context, row)
            if record.lifecycle_state != WAIT_EXTERNAL:
                return False
            reply = job_store.matching_weixin_peer_reply(reservation)
            if reply is None:
                return False
            correlation = "weixin-reply:" + work_id
            if not any(wait.wait_id == reservation.get("weixin_peer_wait") == record.current_wait_ref
                       and wait.kind == EVENT and wait.source_ref == sent[-1]
                       and wait.correlation_key == correlation
                       for wait in self.responsibilities.pending_waits(record.responsibility_id)):
                raise PermissionError("The Weixin peer wait changed")
            event_key = hashlib.sha256(canonical([sent[-1], reply["message_id"]]).encode()).hexdigest()
            wake = self.responsibilities.accept_wake(
                responsibility_id=record.responsibility_id, kind=EVENT,
                source_ref=sent[-1], correlation_key=correlation,
                dedupe_key="weixin-reply:" + event_key,
                expected_checkpoint_version=record.checkpoint_version,
            )
            return wake.accepted

    def finish_execution(self, context, work_id, *, claim, run_id, result):
        """Atomically retain a native result and terminal checkpoint under its claim."""
        if not isinstance(result, dict):
            raise ValueError('execution result must be an object')
        text = canonical(result)
        if len(text.encode()) > 3000000:
            raise ValueError('execution result too large')
        digest = hashlib.sha256(text.encode()).hexdigest()
        with lock(context, work_id):
            row, responsibility = self._bind(context, self._load(context, work_id))
            if row['input'].get('kind') == 'protected_native_operation.v1':
                from agents.native_protected_operation import current_native_receipt_contract, native_work_receipt_only, require_protected_native_work

                require_protected_native_work(context, work_id, row['title'], row['input'])
                if native_work_receipt_only():
                    raise PermissionError('NATIVE_WORK_PHYSICAL_RECEIPT_REQUIRED')
                retained = (row.get('execution_reservation') or {}).get('protected_native_receipt') or {}
                state = retained.get('state')
                if (run_id != 'native-' + work_id or retained.get('namespace') != current_native_receipt_contract().namespace
                        or retained.get('terminal') is not True or type(state) is not dict
                        or result != {'status': state.get('status'), 'receipt': state}):
                    raise PermissionError('NATIVE_EFFECT_TERMINAL_RECEIPT_REQUIRED')
            self._validate_series(context,row)
            if responsibility.responsibility_id != claim.responsibility_id:
                raise StaleResponsibilityClaim('execution scope mismatch')
            def retain(conn):
                job_store.store_managed_execution_result(conn, context=context, work_id=work_id,
                    claim=claim, run_id=run_id, result=result, result_hash=digest)
                self._cut('after_execution_result_write')
            responsibility = self.responsibilities.commit(claim, continuation_disposition=TERMINAL,
                lifecycle_state=TERMINAL, transaction_hook=retain, require_unexpired=True)
            self._cut('after_execution_result_commit')
            return self.project(self._load(context, work_id), responsibility)

    def claim(self,context,work_id):
        with lock(context,work_id):
            row,r=self._bind(context,self._load(context,work_id))
            if row.get('schedule') or row['input'].get('conversation_id') or row['input'].get('kind') in {'social_media_draft.v1','protected_native_operation.v1'}: raise DurableResponsibilityError('use the owning schedule, conversation or native effect actions')
            token=secrets.token_urlsafe(32)
            owner=hashlib.sha256(token.encode()).hexdigest()
            claim=self.responsibilities.claim(responsibility_id=r.responsibility_id,owner_id=owner,lease_seconds=180)
            return {'id':row['id'],'attempt':token,'epoch':claim.lease_epoch,'checkpoint_version':claim.checkpoint_version,'lease_expires_at':claim.lease_expires_at}

    def complete(self,context,work_id,data):
        if not isinstance(data,dict) or set(data)!={'attempt','result'} or not isinstance(data['attempt'],str) or not data['attempt'] or not isinstance(data['result'],dict):
            raise ValueError('expected attempt and result')
        text=canonical(data['result'])
        if len(text.encode())>32768:raise ValueError('result too large')
        result_hash=hashlib.sha256(text.encode()).hexdigest()
        owner=hashlib.sha256(data['attempt'].encode()).hexdigest()
        with lock(context,work_id):
            row,r=self._bind(context,self._load(context,work_id))
            if row.get('schedule') or row['input'].get('conversation_id') or row['input'].get('kind') in {'social_media_draft.v1','protected_native_operation.v1'}: raise DurableResponsibilityError('work requires its native execution result owner')
            if r.lifecycle_state==TERMINAL:
                if row.get('result_hash')==result_hash and row.get('result_attempt_hash')==owner:
                    return self.project(row,r)
                raise DurableResponsibilityError('terminal work conflict')
            if r.lifecycle_state!='RUNNING' or r.lease_owner!=owner or not r.lease_expires_at or datetime.fromisoformat(r.lease_expires_at)<=datetime.now(UTC):
                raise StaleResponsibilityClaim('stale or foreign work attempt')
            claim=ResponsibilityClaim(r.responsibility_id,owner,r.lease_epoch,r.lease_expires_at,r.checkpoint_version)
            def record(conn):
                job_store.store_managed_result(conn,context=context,work_id=work_id,result=data['result'],result_hash=result_hash,attempt_hash=owner)
                self._cut('after_result_write')
            r=self.responsibilities.commit(claim,continuation_disposition=TERMINAL,lifecycle_state=TERMINAL,transaction_hook=record,require_unexpired=True)
            self._cut('after_result_commit')
            return self.project(self._load(context,work_id),r)

    def cancel(self,context,work_id):
        with lock(context,work_id):
            row,r=self._bind(context,self._load(context,work_id))
            if row.get('schedule'): raise DurableResponsibilityError('use scheduled-work cancellation')
            if r.lifecycle_state==TERMINAL:
                if 'result_hash' in row: raise DurableResponsibilityError('completed work cannot be cancelled')
                return self.project(row,r)
            r=self.responsibilities.terminate(responsibility_id=r.responsibility_id,reason='managed_work_cancelled',expected_lifecycle_state=r.lifecycle_state,expected_checkpoint_version=r.checkpoint_version,cancel_active_claim=True)
            return self.project(row,r)
