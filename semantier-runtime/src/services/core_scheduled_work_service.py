"""Once and finite recurrence scheduling over existing jobs, timers and work."""
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from datetime import timedelta
import os
from uuid import uuid5, NAMESPACE_URL
import hashlib
import json
from agents import job_store
from agents.corework_execution import scheduler_operation, scheduler_owner
from agents.durable_responsibility import (
    DETERMINISTIC_CONTINUE, DurableResponsibilityError, EVENT, READY, RUNNING, TERMINAL,
    TIMER, WAIT_EXTERNAL, WAIT_TIMER, WaitSpec,
)
from agents.timer_occurrence import TimerOccurrenceStore
from contracts.meeting_delivery import instant, utc
from contracts.platform_data_pipeline import (
    WORK_KIND as PLATFORM_WORK_KIND, validate_work as validate_platform_work,
    validate_series_recurrence, retain_occurrence,
)
from contracts.operations_schedule import (
    ACCEPTED_RESULT_CHECK, OPERATIONS_CHAT, OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK, is_operations_dev_schedule,
    operations_chat_task, operations_plan_edit, operations_result_check, operations_schedule_action,
)
from services.core_work_service import CoreWorkService, canonical, lock, _ID
from services.core_one_shot_timer_service import CoreOneShotTimerProvider, CoreOneShotDueDriver

KIND = 'managed_work.v1'
PURPOSE = 'managed_once_execute'



def _platform_work(work):
    return isinstance(work, dict) and work.get('kind') == PLATFORM_WORK_KIND


def _valid_work_input(work):
    if isinstance(work, dict) and set(work) == {"instruction"}:
        return (isinstance(work["instruction"], str) and bool(work["instruction"].strip())
                and len(work["instruction"].encode()) <= 32768)
    if _platform_work(work):
        validate_platform_work(work)
        return True
    if isinstance(work, dict) and work.get("kind") in ("china_law_etl.v1", "china_law_catalog_etl.v1"):
        from services.china_law_scheduled_work import validate_input
        validate_input(work)
        return True
    return False


def _operations_dev_owner(ctx=None):
    owner = scheduler_owner()
    return (bool(owner) and os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
            and os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK") == "1"
            and owner["workspace_id"] == os.environ.get("SEMANTIER_DEV_PERSISTENT_WORK_WORKSPACE")
            and (ctx is None or all(getattr(ctx, key, None) == value for key, value in owner.items())))


def live_context(scope, *, hosted=False):
    from agents.auth_session import background_identity_context
    from agents.task_api import validate_task_context
    return validate_task_context(background_identity_context(**scope), hosted=hosted)


class CoreScheduledWorkService:
    @scheduler_operation()
    def __init__(self, executor, *, clock=utc, resolve_context=live_context,
                 allows_protected_catalog=None, platform_pipelines=None):
        self.core = CoreWorkService()
        self.responsibilities = self.core.responsibilities
        self.timers = TimerOccurrenceStore(job_store._db_path())
        self.executor = executor
        self.clock = clock
        self.resolve_context = resolve_context
        self.allows_protected_catalog = allows_protected_catalog
        self.platform_pipelines = platform_pipelines
        self.provider = CoreOneShotTimerProvider(self.timers, self._validate_arm)
        self.driver = CoreOneShotDueDriver(
            self.timers, self.accept_timer, clock=clock, workflow_type=KIND,
            permits_operations_result_checks=_operations_dev_owner,
        )

    def _cut(self, stage):
        pass

    def _save(self, ctx, ident, s):
        job_store.update_managed_schedule(context=ctx, work_id=ident, schedule=s)

    def _catalog_allowed(self, ctx, ident, work):
        return self.allows_protected_catalog is not None and self.allows_protected_catalog(ctx, ident, work)

    def _platform_bound(self, ctx, series_id, work, *, active=False):
        if self.platform_pipelines is None:
            raise PermissionError("configured platform pipeline owner required")
        self.platform_pipelines.require_schedule_binding(ctx, series_id, work, active=active)

    @scheduler_operation(owned=True)
    def _load(self, ctx, ident):
        row = self.core._load(ctx, ident)
        schedule = row.get('schedule')
        if not schedule:
            raise KeyError(ident)
        if _platform_work(row['input']):
            series_id = schedule.get('series_id')
            self._platform_bound(ctx, series_id, row['input'])
            series, series_schedule = self._series_load(ctx, series_id)
            if (row['input'] != series['input'] or schedule['scope'] != series_schedule['scope']
                    or ident not in series_schedule['occurrences']):
                raise KeyError(ident)
        elif operations_action := operations_schedule_action(schedule):
            if (not _operations_dev_owner(ctx)
                    or not operations_chat_task(
                        ident, row['input'], planned=operations_action == OPERATIONS_DEV_RESULT_CHECK)
                    or schedule['scope'] != {key: getattr(ctx, key)
                        for key in ('user_id', 'workspace_id', 'workspace_slug', 'organization_id')}):
                raise KeyError(ident)
        elif scheduler_owner():
            if self.allows_protected_catalog is None:
                if not schedule.get('winman_reminder'):
                    raise KeyError(ident)
            else:
                series_id = schedule.get('series_id')
                if schedule.get('winman_reminder') or not self._catalog_allowed(ctx, series_id, row['input']):
                    raise KeyError(ident)
                series, series_schedule = self._series_load(ctx, series_id)
                if (ident not in series_schedule['occurrences'] or row['input'] != series['input']
                        or schedule['scope'] != series_schedule['scope']):
                    raise KeyError(ident)
        row, r = self.core._bind(ctx, row)
        return row, r, row['schedule']

    @scheduler_operation(owned=True)
    def create(self, ctx, data, *, catalog_session=None):
        is_series = isinstance(data, dict) and 'recurrence' in data
        if isinstance(data, dict) and _platform_work(data.get('input')):
            if not is_series or catalog_session is not None:
                raise PermissionError("platform input requires its exact recurring series")
            self._platform_bound(ctx, data.get('request_id'), data['input'], active=True)
        elif scheduler_owner() and not (catalog_session and is_series
                                      and self._catalog_allowed(ctx, data.get('request_id'), data.get('input'))):
            raise PermissionError("protected CoreWork requires a Main-delegated reminder")
        if is_series:
            return self._create_series(ctx, data, catalog_session=catalog_session)
        return self._create_once(ctx, data)

    @scheduler_operation(owned=True)
    def _create_once(self, ctx, data, *, series=None, reminder=None, scheduled_arming=None, authorize=nullcontext):
        if not isinstance(data, dict) or set(data) != {'request_id','title','input','scheduled_at'}:
            raise ValueError('once work requires request_id, title, input and scheduled_at')
        ident, title, work = data['request_id'], data['title'], data['input']
        if _platform_work(work):
            if reminder is not None or scheduled_arming is not None:
                raise PermissionError("platform pipeline cannot arm unrelated work")
            self._platform_bound(ctx, series, work, active=True)
            series_row, series_schedule = self._series_load(ctx, series)
            if ident != series_schedule['current_work_id'] or work != series_row['input']:
                raise PermissionError("exact platform occurrence required")
        elif reminder is None and (scheduler_owner() or scheduled_arming is not None):
            if scheduled_arming is not None or not self._catalog_allowed(ctx, series, work):
                raise PermissionError("protected CoreWork requires a Main-delegated reminder")
            series_row, series_schedule = self._series_load(ctx, series)
            if (ident != series_schedule['current_work_id'] or ident not in series_schedule['occurrences']
                    or work != series_row['input']):
                raise PermissionError("configured catalog occurrence required")
        due = instant(data['scheduled_at']).isoformat()
        if (not isinstance(ident,str) or not _ID.fullmatch(ident) or not isinstance(title,str)
            or not title.strip() or len(title)>200 or not _valid_work_input(work)): raise ValueError('invalid one-shot work')
        digest=hashlib.sha256(canonical({'title':title,'input':work,'scheduled_at':due}).encode()).hexdigest()
        if series is not None:
            digest=hashlib.sha256(canonical({'request':digest,'series':series}).encode()).hexdigest()
        scope={k:getattr(ctx,k) for k in ('user_id','workspace_id','workspace_slug','organization_id')}
        schedule={'kind':'once','version':1,'revision':1,'scheduled_at':due,'phase':'ARM_PENDING',
                  'checkpoint':0,'paused':False,'scope':scope,'requests':[]}
        if series is not None: schedule['series_id']=series
        if _platform_work(work):
            schedule['platform_occurrence_ordinal'] = series_schedule['occurrence_count']
        if reminder is not None:
            schedule['winman_reminder'] = reminder
            digest = hashlib.sha256(canonical({'request': digest, 'reminder': reminder}).encode()).hexdigest()
        if scheduled_arming is not None:
            schedule['winman_arming'] = scheduled_arming
            digest = hashlib.sha256(canonical({'request': digest, 'arming': scheduled_arming}).encode()).hexdigest()
        with lock(ctx, ident), authorize():
            prior=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=ident)
            if prior is None and series is None and instant(due)<=instant(self.clock()): raise ValueError('choose a future instant')
            row,created=job_store.claim_managed_work(context=ctx,work_id=ident,request_hash=digest,title=title,work_input=work,schedule=schedule)
            self._cut('after_schedule_identity')
            row,r=self.core._bind(ctx,row)
            self._repair(ctx,ident)
            row,r,s=self._load(ctx,ident)
            return self.core.project(row,r),created

    @scheduler_operation(owned=True)
    def attach_existing(self, ctx, work_id: str, data: dict):
        """Arm an already retained Ready Work through its original responsibility."""
        if scheduler_owner():
            raise PermissionError("protected CoreWork requires its existing delegation owner")
        return self._attach(ctx, work_id, data, action='attach')

    @scheduler_operation(owned=True)
    def attach_development_operations(self, ctx, work_id: str, data: dict):
        """Only the configured signed DEV Workspace may attach an inert Chat task."""
        if (not _operations_dev_owner(ctx) or not getattr(ctx, 'authenticated', False)
                or getattr(ctx, 'membership_status', None) != 'active'):
            raise PermissionError("current designated Development Workspace owner required")
        if isinstance(data, dict) and set(data) == {'request_id', 'expected_checkpoint_version', 'handoff'}:
            # Handoff identifies the entry gesture, never where the card belongs.
            handoff = data['handoff']
            if handoff not in ('running', 'smart'):
                raise ValueError('specific Operations handoff required')
            work = self.core._load(ctx, work_id)['input']
            plan = operations_result_check(work_id, work)
            if handoff == 'smart' and work['handoff_mode'] != 'smart':
                raise PermissionError('this task is reserved for a manual Running handoff')
            with lock(ctx, plan.source_work):
                source = self.core._load(ctx, plan.source_work)
                if not source.get('responsibility_id') or source['input'].get('conversation_id'):
                    raise PermissionError('an independent retained business Work is required')
                if plan.operation == ACCEPTED_RESULT_CHECK:
                    # Only an incumbent typed result-check schedule owns this
                    # bounded acceptance property. A generic Work's result
                    # text/hash cannot assert its own acceptance authority.
                    if self._typed_acceptance_source(source) is None:
                        raise PermissionError('an existing owner-bound acceptance source is required')
                elif source['input'].get('kind') == OPERATIONS_CHAT:
                    raise PermissionError('an independent retained business Work is required')
            return self._attach(ctx, work_id, {
                **{key: data[key] for key in ('request_id', 'expected_checkpoint_version')},
                'scheduled_at': plan.not_before.isoformat(),
            }, action=OPERATIONS_DEV_RESULT_CHECK, handoff=handoff)
        return self._attach(ctx, work_id, data, action=OPERATIONS_DEV_ATTACH)

    @staticmethod
    def _operations_predecessors(schedule):
        refs = schedule.get('finish_to_start', [])
        if (not isinstance(refs, list) or len(refs) > 64
                or any(not isinstance(ref, str) or not _ID.fullmatch(ref) for ref in refs)):
            raise DurableResponsibilityError('invalid retained temporal relationship')
        return refs

    def _operations_projection(self, ctx, work_id):
        row, record, schedule = self._load(ctx, work_id)
        if operations_schedule_action(schedule) != OPERATIONS_DEV_RESULT_CHECK:
            raise PermissionError('only an admitted Operations receipt-check schedule is editable')
        return row, record, schedule

    @staticmethod
    def _check_temporal_window(left, right):
        if (not left.get('planned_window') or not right.get('planned_window')
                or instant(left['planned_window']['end']) > instant(right['planned_window']['start'])):
            raise DurableResponsibilityError('Finish → Start requires ordered planned windows; no dates were moved')

    @scheduler_operation(owned=True)
    def edit_development_operations_plan(self, ctx, work_id, data):
        """Edit the actual one-shot timer/window or its typed temporal predecessors."""
        if (not _operations_dev_owner(ctx) or not getattr(ctx, 'authenticated', False)
                or getattr(ctx, 'membership_status', None) != 'active'):
            raise PermissionError('current designated Development Workspace owner required')
        edit = operations_plan_edit(work_id, data)
        digest = hashlib.sha256(canonical(data).encode()).hexdigest()
        touched = sorted(edit.expected)
        # The same graph lock covers date edits, edges and relinks. All affected
        # Work locks are ordered; the ordinary worker never takes the graph lock.
        with lock(ctx, ':operations-temporal-scope:'), ExitStack() as held:
            for ident in touched:
                held.enter_context(lock(ctx, ident))
            retained = {}
            for ident in touched:
                self._operations_projection(ctx, ident)
                self._repair(ctx, ident)
                retained[ident] = self._operations_projection(ctx, ident)
            current = retained[work_id][2]
            replay = next((req for req in current['requests'] if req['request_id'] == edit.request_id), None)
            if replay:
                if replay.get('action') not in {'window', 'finish-to-start'} or replay['hash'] != digest:
                    raise DurableResponsibilityError('Operations edit request conflict')
                return {'items': [self.core.project(*retained[ident][:2]) for ident in touched]}
            now = instant(self.clock())
            for ident, (row, record, schedule) in retained.items():
                if edit.expected[ident] != (record.checkpoint_version, schedule['version']):
                    raise DurableResponsibilityError('Work or schedule revision changed; refresh')
                if (record.lifecycle_state != WAIT_TIMER or record.current_wait_ref != schedule.get('wait_id')
                        or schedule['phase'] != 'WAITING' or schedule.get('paused')
                        or instant(schedule['scheduled_at']) <= now or row.get('execution_reservation')
                        or schedule.get('result_check_run')):
                    raise DurableResponsibilityError('only an unstarted armed Operations task can change its plan')
            if len(current['requests']) >= 100:
                raise ValueError('schedule action limit reached')

            change = edit.change
            if change['kind'] == 'window':
                row, _, schedule = retained[work_id]
                starts, ends = instant(change['starts_at']), instant(change['ends_at'])
                plan = operations_result_check(work_id, row['input'])
                if starts <= now or starts < plan.not_before or ends > plan.deadline:
                    raise ValueError('planned window must fit the authorized time and receipt deadline')
                window = {'start': starts.isoformat(), 'end': ends.isoformat()}
                next_version = {**schedule, 'planned_window': window}
                for ident in self._operations_predecessors(schedule):
                    self._check_temporal_window(self._operations_projection(ctx, ident)[2], next_version)
                successors = job_store.managed_finish_to_start_successors(context=ctx, predecessor=work_id)
                if len(successors) > 64:
                    raise DurableResponsibilityError('too many related Work items for a bounded edit')
                for ident in successors:
                    self._check_temporal_window(next_version, self._operations_projection(ctx, ident)[2])
                if starts != instant(schedule['scheduled_at']):
                    # Use the existing recoverable timer replacement intent, never
                    # accept an early wake or install a second execution owner.
                    schedule['pending_action'] = {
                        'hash': digest, 'data': {'action': 'window', 'request_id': edit.request_id,
                            'scheduled_at': window['start'], 'planned_window': window},
                    }
                    self._save(ctx, work_id, schedule)
                    self._repair(ctx, work_id)
                else:
                    schedule['planned_window'] = window
                    self._save_operations_plan_edit(ctx, {work_id: schedule}, work_id, edit, digest)
            else:
                schedules = {ident: triple[2] for ident, triple in retained.items()}
                predecessor, prior = change['predecessor'], change['prior_successor']
                incoming = set(self._operations_predecessors(current))
                if change['enabled']:
                    self._check_temporal_window(schedules[predecessor], current)
                    if predecessor in incoming or len(incoming) >= 64:
                        raise DurableResponsibilityError('relationship already exists or task has too many predecessors')
                    self._guard_temporal_cycle(ctx, work_id, predecessor)
                    incoming.add(predecessor)
                    if prior is not None:
                        old_links = set(self._operations_predecessors(schedules[prior]))
                        if predecessor not in old_links:
                            raise DurableResponsibilityError('the relationship being moved no longer exists')
                        schedules[prior]['finish_to_start'] = sorted(old_links - {predecessor})
                else:
                    if predecessor not in incoming:
                        raise DurableResponsibilityError('the relationship no longer exists')
                    incoming.remove(predecessor)
                current['finish_to_start'] = sorted(incoming)
                self._save_operations_plan_edit(ctx, schedules, work_id, edit, digest)
            return {'items': [self.core.project(*self._operations_projection(ctx, ident)[:2]) for ident in touched]}

    def _save_operations_plan_edit(self, ctx, schedules, work_id, edit, digest):
        for item in schedules.values():
            item['version'] += 1
        target = schedules[work_id]
        target['requests'].append({'request_id': edit.request_id, 'hash': digest,
                                  'action': edit.change['kind'], 'at': utc(), 'version': target['version']})
        job_store.update_managed_schedules(context=ctx, schedules=schedules)

    def _guard_temporal_cycle(self, ctx, successor, predecessor):
        frontier, seen = [predecessor], set()
        while frontier:
            ident = frontier.pop()
            if ident == successor:
                raise DurableResponsibilityError('Finish → Start would create a cycle')
            if ident in seen:
                continue
            if len(seen) >= 64:
                raise DurableResponsibilityError('temporal scope exceeds the bounded check')
            seen.add(ident)
            frontier.extend(self._operations_predecessors(self._operations_projection(ctx, ident)[2]))

    @scheduler_operation(owned=True)
    def record_development_operations_log(self, ctx, work_id, data):
        """Retain an observed Work checkpoint in the existing append-only Shared Log."""
        from dataclasses import asdict
        from agents.coordination_association import CoordinationAssociationStore, WorkRef

        if (not _operations_dev_owner(ctx) or not getattr(ctx, 'authenticated', False)
                or getattr(ctx, 'membership_status', None) != 'active'):
            raise PermissionError("current designated Development Workspace owner required")
        if (not isinstance(data, dict) or set(data) != {'expected_checkpoint_version'}
                or type(data['expected_checkpoint_version']) is not int
                or data['expected_checkpoint_version'] < 0):
            raise ValueError('exact Work checkpoint required')
        with lock(ctx, work_id):
            row, responsibility, schedule = self._load(ctx, work_id)
            if operations_schedule_action(schedule) != OPERATIONS_DEV_RESULT_CHECK:
                raise PermissionError('typed Operations receipt check required')
            if responsibility.checkpoint_version != data['expected_checkpoint_version']:
                raise DurableResponsibilityError('current Operations checkpoint changed')
            plan = operations_result_check(work_id, row['input'])
            version = responsibility.checkpoint_version
            rid = responsibility.responsibility_id
            basis = (f'responsibility-checkpoint:{rid}:{version}', f'work:{plan.source_work}')
            payload = {'source_work': plan.source_work, 'required_checkpoint': plan.minimum_checkpoint}
            if responsibility.lifecycle_state == WAIT_EXTERNAL:
                waits = self.responsibilities.pending_waits(rid)
                matching = next((item for item in waits if item.wait_id == responsibility.current_wait_ref
                                 and item.expected_checkpoint_version == version
                                 and item.source_ref == 'work:' + plan.source_work), None)
                if matching is None:
                    raise DurableResponsibilityError('exact upstream wait unavailable')
                event = 'WAIT_REGISTERED'
                payload['wait_ref'] = matching.wait_id
            elif responsibility.lifecycle_state == TERMINAL and row.get('result_hash'):
                outcome = self.core.project(row, responsibility)['result']
                event = 'RESULT_ACCEPTED' if outcome['outcome'] == 'accepted' else 'RESULT_REJECTED'
                payload['result_ref'] = f'work-result:{work_id}@{version}'
                payload['source_checkpoint'] = outcome['source_checkpoint']
                basis += (payload['result_ref'] + ':' + row['result_hash'],)
                if outcome.get('source_result_hash'):
                    basis += (f"work-result:{plan.source_work}@{outcome['source_checkpoint']}:{outcome['source_result_hash']}",)
            else:
                raise DurableResponsibilityError('no observed wait or terminal result at this checkpoint')

            # The admitted typed plan is immutable. The same goal context
            # carries the wait and its actual resolution, not two shadow tasks.
            revision = hashlib.sha256(canonical(row['input']['plan']).encode()).hexdigest()
            with job_store._connect() as connection:
                grants = connection.execute("""
                    SELECT bool_and(coalesce(has_table_privilege(current_user, relation, 'SELECT'), false)
                                AND coalesce(has_table_privilege(current_user, relation, 'INSERT'), false)) AS permitted
                    FROM (VALUES (to_regclass('semantier_coordination_contexts')),
                                 (to_regclass('semantier_coordination_receipts'))) AS tables(relation)
                """).fetchone()
            if not grants['permitted']:
                raise PermissionError('bound shared-log authority required')
            log = CoordinationAssociationStore(self.responsibilities.db_path)
            context = log.ensure_context(
                workspace_id=ctx.workspace_id, work_ref=WorkRef('task', work_id, revision),
                goal_ref='work-goal:' + work_id, goal_revision=revision,
                principal_ref='user:' + ctx.user_id, opened_at=row['created_at'],
            )
            receipt = log.append_receipt(
                coordination_id=context.coordination_id, workspace_id=ctx.workspace_id,
                event_type=event, event_ref=f'{work_id}:{version}:{event}',
                responsibility_ref=rid, produced_at=responsibility.updated_at,
                authority_ref=f'core-work:{rid}', basis_refs=basis, payload=payload,
            )
            return {'schema_version': 'operations_coordination_receipt.v1',
                    'coordination_id': context.coordination_id, 'receipt': asdict(receipt)}

    def _attach(self, ctx, work_id, data, *, action, handoff=None):
        if (not isinstance(work_id, str) or not _ID.fullmatch(work_id)
                or not isinstance(data, dict)
                or set(data) != {'request_id', 'expected_checkpoint_version', 'scheduled_at'}):
            raise ValueError('exact work, request, checkpoint and scheduled time required')
        ref, checkpoint = data['request_id'], data['expected_checkpoint_version']
        if (not isinstance(ref, str) or not _ID.fullmatch(ref)
                or type(checkpoint) is not int or checkpoint < 0
                or not isinstance(data['scheduled_at'], str)):
            raise ValueError('invalid schedule-attachment identity')
        due = instant(data['scheduled_at']).isoformat()
        intent = {'action': action, 'checkpoint': checkpoint, 'scheduled_at': due}
        if handoff:
            intent['handoff'] = handoff
        digest = hashlib.sha256(canonical(intent).encode()).hexdigest()
        scope = {key: getattr(ctx, key) for key in ('user_id', 'workspace_id', 'workspace_slug', 'organization_id')}

        with lock(ctx, work_id):
            row = self.core._load(ctx, work_id)
            work = row.get('input')
            plan = None
            if action == OPERATIONS_DEV_ATTACH:
                if not operations_chat_task(work_id, work):
                    raise PermissionError("exact inert Operations Chat Work required")
            elif action == OPERATIONS_DEV_RESULT_CHECK:
                # Revalidate under the exact Work lock; its retained plan is immutable.
                plan = operations_result_check(work_id, work)
                if plan.not_before != instant(due):
                    raise DurableResponsibilityError('retained typed scheduling window changed')
                if plan.assurance is not None and handoff != 'running':
                    raise PermissionError('assurance impact requires current manual owner admission')
            elif not isinstance(work, dict) or set(work) != {'instruction'} or not _valid_work_input(work):
                raise ValueError('existing schedulable Work input required')
            current = row.get('schedule')
            if current is not None:
                if not isinstance(current, dict):
                    raise DurableResponsibilityError('schedule attachment conflicts with retained Work')
                prior = next((entry for entry in current.get('requests', []) if entry.get('request_id') == ref), None)
                if not prior or prior.get('action') != action or prior.get('hash') != digest:
                    raise DurableResponsibilityError('schedule attachment conflicts with retained Work')
                self._repair(ctx, work_id)
                row, record, _ = self._load(ctx, work_id)
                return self.core.project(row, record), False
            if not row.get('responsibility_id'):
                raise DurableResponsibilityError('exact bound Work required')
            if instant(due) <= instant(self.clock()):
                raise ValueError('choose a future instant')
            row, record = self.core._bind(ctx, row)
            schedule = {
                'kind': 'once', 'version': 1, 'revision': 1, 'scheduled_at': due,
                'phase': 'ARM_PENDING', 'checkpoint': checkpoint, 'paused': False,
                'scope': scope, 'requests': [{
                    'request_id': ref, 'hash': digest, 'action': action, 'at': utc(), 'version': 1,
                }],
            }
            if plan is not None and plan.assurance is not None:
                input_hash = hashlib.sha256(canonical({'title': row['title'], 'input': work}).encode()).hexdigest()
                if input_hash != row.get('request_hash'):
                    raise DurableResponsibilityError('retained owner goal input changed')
                # Persist the exact accepted Work revision and input digest with
                # the existing owner-scoped schedule admission, not a new ledger.
                schedule['assurance_basis'] = {
                    'work_id': work_id, 'input_hash': input_hash,
                    'checkpoint': checkpoint, 'request_id': ref,
                }
            self.responsibilities.retain_at_ready(
                record.responsibility_id, expected_checkpoint_version=checkpoint,
                retain=lambda conn, basis: job_store.attach_managed_schedule(
                    conn, context=ctx, work_id=work_id,
                    responsibility_id=basis.responsibility_id, schedule=schedule,
                ),
            )
            self._cut('after_schedule_attachment')
            self._repair(ctx, work_id)
            row, record, _ = self._load(ctx, work_id)
            return self.core.project(row, record), True

    def _repair(self, ctx, ident):
        row,r,s=self._load(ctx,ident)
        if s.get('pending_action'):
            self._apply_action(ctx,ident,row,r,s)
            row,r,s=self._load(ctx,ident)
        if s['phase']=='CANCEL_PENDING':
            if r.lifecycle_state!='TERMINAL':
                self.responsibilities.terminate(responsibility_id=r.responsibility_id,reason='managed_work_cancelled',
                    expected_lifecycle_state=r.lifecycle_state,expected_checkpoint_version=r.checkpoint_version,cancel_active_claim=True)
            if s.get('timer_id'): self.timers.cancel(timer_id=s['timer_id'])
            s['phase']='CANCELLED';self._save(ctx,ident,s);return
        if s['phase']!='ARM_PENDING' or row.get('execution_reservation'): return
        with self.timers._connect() as c:
            timer=self.timers.schedule(c,workflow_type=KIND,workflow_id=r.responsibility_id,
                purpose=PURPOSE,semantic_round=s['revision'],scheduled_at=s['scheduled_at'])
            binding=canonical({'scope':s['scope'],'work_id':ident,'revision':s['revision']})
            c.execute("UPDATE semantier_timer_occurrences SET core_binding_json=%s,core_binding_hash=%s,responsibility_id=%s,expected_checkpoint_version=%s WHERE timer_id=%s AND core_binding_json IS NULL",
                (binding,hashlib.sha256(binding.encode()).hexdigest(),r.responsibility_id,s['checkpoint']+1,timer.timer_id))
        self._cut('after_timer_registration')
        s['timer_id'] = timer.timer_id
        if 'winman_reminder' in s:
            s['winman_reminder']['timer_id'] = timer.timer_id
        self._save(ctx, ident, s)
        waits=[w for w in self.responsibilities.pending_waits(r.responsibility_id) if w.kind==TIMER and w.source_ref==timer.timer_id and w.correlation_key==r.responsibility_id and w.expected_checkpoint_version==s['checkpoint']+1]
        if not waits:
            if r.checkpoint_version!=s['checkpoint']: raise DurableResponsibilityError('original schedule checkpoint changed')
            if previous_wait := s.get('replaces_wait_id'):
                wait, = self.responsibilities.register_waits(
                    None, waits=[WaitSpec(kind=TIMER, source_ref=timer.timer_id,
                                         correlation_key=r.responsibility_id, deadline_at=s['scheduled_at'])],
                    lifecycle_state=WAIT_TIMER, continuation_disposition=DETERMINISTIC_CONTINUE,
                    replace_timer_wait=(r.responsibility_id, s['checkpoint'], previous_wait),
                )
            else:
                claim=self.responsibilities.claim(responsibility_id=r.responsibility_id,owner_id='schedule-registration',lease_seconds=2)
                self._cut('after_schedule_claim')
                wait=self.responsibilities.register_wait(claim,kind=TIMER,source_ref=timer.timer_id,
                    correlation_key=r.responsibility_id,lifecycle_state=WAIT_TIMER,continuation_disposition=DETERMINISTIC_CONTINUE,deadline_at=s['scheduled_at'])
        else: wait=waits[0]
        self._cut('after_schedule_wait')
        s.pop('replaces_wait_id', None)
        s.update(wait_id=wait.wait_id,expected_checkpoint_version=wait.expected_checkpoint_version,phase='WAITING')
        self._save(ctx,ident,s)
        if not s['paused']:self.timers.arm(timer_id=timer.timer_id,provider=self.provider)

    @scheduler_operation()
    def _timer_row(self, ident):
        with self.timers._connect() as c:
            row=c.execute('SELECT * FROM semantier_timer_occurrences WHERE timer_id=%s',(ident,)).fetchone()
        if not row or row['workflow_type']!=KIND or row['purpose']!=PURPOSE: raise KeyError(ident)
        row=dict(row);raw=row['core_binding_json']
        if not raw or hashlib.sha256(raw.encode()).hexdigest()!=row['core_binding_hash']: raise PermissionError('timer binding corrupted')
        return row,json.loads(raw)

    def _validate_arm(self, timer_id, scheduled_at):
        t,b=self._timer_row(timer_id);ctx=SimpleNamespace(**b['scope'])
        row,r,s=self._load(ctx,b['work_id'])
        if s['timer_id']!=timer_id or s['revision']!=b['revision'] or s['scheduled_at']!=scheduled_at or s['phase']!='WAITING' or s['paused'] or s.get('pending_action'):
            raise DurableResponsibilityError('obsolete timer')

    def _wake(self, ctx, ident, s, *, now=None):
        t,b=self._timer_row(s['timer_id'])
        result=self.responsibilities.accept_wake(responsibility_id=t['responsibility_id'],kind=TIMER,
            source_ref=t['timer_id'],correlation_key=t['workflow_id'],dedupe_key=t['dedupe_key'],
            expected_checkpoint_version=t['expected_checkpoint_version'],observed_at=now or utc())
        self._cut('after_schedule_wake')
        # A duplicate returns its original accepted outcome through the persisted receipt.
        with self.timers._connect() as c:
            prior=c.execute('SELECT accepted FROM semantier_responsibility_wakes WHERE dedupe_key=%s',(t['dedupe_key'],)).fetchone()
        if not prior or not prior['accepted']: raise DurableResponsibilityError('schedule wait replaced')
        if 'winman_reminder' in s:
            # Keep the occurrence scannable until its WOKEN work state is durable.
            s['phase'] = 'WOKEN'
            self._save(ctx, ident, s)
            self._cut('after_reminder_woken')
            self.timers.mark_accepted(timer_id=t['timer_id'])
        else:
            self.timers.mark_accepted(timer_id=t['timer_id'])
            s['phase'] = 'WOKEN'
            self._save(ctx, ident, s)
        return result

    @scheduler_operation()
    def accept_timer(self,timer_id,*,now=None):
        t,b=self._timer_row(timer_id);ctx=SimpleNamespace(**b['scope']);ident=b['work_id']
        with lock(ctx,ident):
            try:
                row,r,s=self._load(ctx,ident)
            except KeyError:
                if scheduler_owner():
                    return False
                raise
            if (s.get('timer_id')!=timer_id or s['revision']!=b['revision'] or s['phase'] not in {'WAITING','WOKEN'} or s['paused'] or s.get('pending_action') or r.lifecycle_state=='TERMINAL' or row.get('execution_reservation')):return False
            observed = now or self.clock()
            if instant(observed) < instant(s['scheduled_at']):
                return False
            if 'winman_reminder' in s:
                from agents.wingman_reminder_projection import reminder_writer_authority

                with reminder_writer_authority(ctx, s['winman_reminder']):
                    self._wake(ctx, ident, s, now=observed)
            else:
                self._wake(ctx, ident, s, now=observed)
            return True

    @scheduler_operation(owned=True)
    def get(self,ctx,ident):
        row=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=ident)
        if row and row.get('kind')=='managed_schedule.v1':
            with lock(ctx,ident):
                row,s=self._series_load(ctx,ident)
                return self._series_project(ctx,row,s)
        with lock(ctx,ident):
            self._repair(ctx,ident);row,r,s=self._load(ctx,ident)
            return self.core.project(row,r)

    @scheduler_operation(owned=True)
    def list(self,ctx):
        rows=job_store.scheduled_work_rows(context=ctx,limit=100,operations_dev=_operations_dev_owner(ctx))
        rows=[row for row in rows if not json.loads(row['payload_json'])['schedule'].get('series_id')]
        rows+=job_store.scheduled_work_rows(context=ctx,limit=100,kind='managed_schedule.v1')
        return {'items':[self.get(ctx,row['job_id']) for row in rows]}

    @scheduler_operation(owned=True)
    def action(self,ctx,ident,data):
        row=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=ident)
        if row and row.get('kind')=='managed_schedule.v1': return self._series_action(ctx,ident,data)
        if row and row.get('schedule',{}).get('series_id'):
            raise DurableResponsibilityError('use the recurring schedule action')
        return self._action_once(ctx,ident,data)

    def _action_once(self,ctx,ident,data):
        required={'request_id','expected_version','action'}
        if (not isinstance(data,dict) or not required<=set(data) or set(data)-required-{'scheduled_at'}
            or not isinstance(data['request_id'],str) or not _ID.fullmatch(data['request_id'])
            or type(data['expected_version']) is not int):raise ValueError('invalid schedule action')
        action=data['action']
        if action not in {'pause','resume','reschedule','run_now','cancel'} or ('scheduled_at' in data)!=(action=='reschedule'):
            raise ValueError('unsupported one-shot action')
        digest=hashlib.sha256(canonical(data).encode()).hexdigest()
        with lock(ctx,ident):
            self._repair(ctx,ident);row,r,s=self._load(ctx,ident)
            if is_operations_dev_schedule(s):
                raise PermissionError('use the exact Operations plan edit owner')
            old=next((x for x in s['requests'] if x['request_id']==data['request_id']),None)
            if old:
                if old['hash']!=digest:raise DurableResponsibilityError('schedule request conflict')
                return self.core.project(row,r)
            if 'winman_reminder' in s:
                if action not in {'pause', 'cancel', 'reschedule'}:
                    raise DurableResponsibilityError('only an owner-authorized reminder reschedule is supported')
                if action == 'reschedule':
                    if s['phase'] != 'WAITING' or s.get('winman_receipt') or 'winman_arming' in s:
                        raise DurableResponsibilityError('delivered or due reminder cannot be rescheduled')
                    from agents.wingman_reminder_projection import reminder_writer_authority
                    with reminder_writer_authority(ctx, s['winman_reminder']):
                        pass
            if s['version']!=data['expected_version']:raise DurableResponsibilityError('schedule version changed; refresh')
            if r.lifecycle_state=='TERMINAL' or (row.get('execution_reservation') and action!='cancel'):
                raise DurableResponsibilityError('reserved or terminal work cannot be scheduled again')
            if len(s['requests'])>=100:raise ValueError('schedule action limit reached')
            if action=='reschedule' and instant(data['scheduled_at'])<=instant(utc()):raise ValueError('choose a future instant')
            s['pending_action']={'data':data,'hash':digest}
            self._save(ctx,ident,s);self._cut('after_schedule_action_intent')
            self._repair(ctx,ident);row,r,s=self._load(ctx,ident);result=self.core.project(row,r)
        if action=='cancel' and row.get('execution_reservation'):
            result['stop_confirmed']=self.executor.stop(ctx,ident)
        return result

    def _apply_action(self,ctx,ident,row,r,s):
        pending=s['pending_action'];data=pending['data'];action=data['action']
        if action in {'reschedule', 'window'}:
            due=instant(data['scheduled_at']).isoformat()
            if action == 'window':
                if (operations_schedule_action(s) != OPERATIONS_DEV_RESULT_CHECK
                        or r.lifecycle_state != WAIT_TIMER or r.current_wait_ref != s.get('wait_id')):
                    raise DurableResponsibilityError('the exact Operations timer is no longer replaceable')
                if self.timers.cancel(timer_id=s['timer_id']).state != 'CANCELLED':
                    raise DurableResponsibilityError('the Operations timer already fired')
                s['replaces_wait_id'] = s['wait_id']
                s['planned_window'] = data['planned_window']
            elif 'winman_reminder' in s:
                if r.lifecycle_state != WAIT_TIMER or r.current_wait_ref != s.get('wait_id'):
                    raise DurableResponsibilityError('current reminder wait changed')
                if self.timers.cancel(timer_id=s['timer_id']).state != 'CANCELLED':
                    raise DurableResponsibilityError('current reminder timer already accepted')
                s.setdefault('original_scheduled_at', s['scheduled_at'])
                s['replaces_wait_id'] = s['wait_id']
            else:
                if s['phase']=='WAITING':self._wake(ctx,ident,s)
                self.timers.cancel(timer_id=s['timer_id'])
                r=self.responsibilities.get(r.responsibility_id)
                if r.lifecycle_state!='READY':raise DurableResponsibilityError('schedule continuation already claimed')
            s.update(revision=s['revision']+1,scheduled_at=due,phase='ARM_PENDING',checkpoint=r.checkpoint_version)
            s.pop('timer_id',None);s.pop('wait_id',None)
        elif action=='pause':
            s['paused']=True
            with self.timers._connect() as c:
                c.execute("UPDATE semantier_timer_occurrences SET provider_ref=NULL WHERE timer_id=%s AND state='SCHEDULED'",(s['timer_id'],))
        elif action=='resume':s['paused']=False
        elif action=='run_now':
            s['paused']=False
            if s['phase']=='WAITING':self._wake(ctx,ident,s)
        else:s['phase']='CANCEL_PENDING'
        s['version']+=1;s['requests'].append({'request_id':data['request_id'],'hash':pending['hash'],'action':action,'at':utc(),'version':s['version']})
        del s['pending_action'];s.pop('dispatch_error',None)
        self._save(ctx,ident,s);self._cut('after_schedule_action')
        if s['phase']=='WAITING' and not s['paused']:
            self.timers.arm(timer_id=s['timer_id'],provider=self.provider)

    @scheduler_operation()
    def recover(self):
        for row in job_store.scheduled_work_rows(kind='managed_schedule.v1',phases=('SERIES_ACTIVE',),limit=32):
            data=json.loads(row['payload_json']);ctx=SimpleNamespace(**data['schedule']['scope'])
            try:
                with lock(ctx,row['job_id']): self._series_repair(ctx,row['job_id'])
            except DurableResponsibilityError: continue
        for row in job_store.scheduled_work_rows(phases=('ARM_PENDING','CANCEL_PENDING'),pending_actions=True,limit=32,
                                                 operations_dev=_operations_dev_owner()):
            s=json.loads(row['payload_json'])['schedule'];ctx=SimpleNamespace(**s['scope'])
            try:
                with lock(ctx,row['job_id']):self._repair(ctx,row['job_id'])
            except DurableResponsibilityError:continue  # registration lease can expire; no native reservation is adopted.
        # Recover a wait-committed/arm-not-yet-persisted cut through the same provider.
        for row in job_store.scheduled_work_rows(phases=('WAITING',),unarmed=True,limit=32,
                                                 operations_dev=_operations_dev_owner()):
            s=json.loads(row['payload_json'])['schedule']
            ctx=SimpleNamespace(**s['scope'])
            with lock(ctx,row['job_id']):
                current,r,s=self._load(ctx,row['job_id'])
                if s['phase']=='WAITING' and not s['paused'] and not s.get('pending_action'):
                    self.timers.arm(timer_id=s['timer_id'],provider=self.provider)

    @scheduler_operation()
    def dispatch_pending(self):
        self._scan_operations_result_checks()
        for row in job_store.scheduled_work_rows(phases=('WOKEN',), dispatchable=True, limit=32):
            payload = json.loads(row['payload_json'])
            s = payload['schedule']
            if self.executor is None and payload.get('input', {}).get('kind') in (
                'china_law_etl.v1', 'china_law_catalog_etl.v1',
            ):
                continue  # The configured China law schedule owns its deterministic worker.
            if s['paused'] or s.get('pending_action'):continue
            try:
                if 'winman_reminder' in s:
                    if 'winman_arming' in s:
                        self._dispatch_scheduled_wingman(row['job_id'], s['scope'])
                    elif not s.get('winman_receipt'):
                        self._dispatch_collection_reminder(row['job_id'], s['scope'])
                    continue
                ctx=self.resolve_context(s['scope'])
                if s.get('series_id'):
                    with lock(ctx,s['series_id']):
                        root,rs=self._series_load(ctx,s['series_id'])
                        if rs['phase']!='SERIES_ACTIVE' or rs['paused'] or rs.get('pending_action') or rs['current_work_id']!=row['job_id']:continue
                        self._submit_input(ctx, row['job_id'], s)
                else:
                    self._submit_input(ctx, row['job_id'], s)
            except Exception:
                # No invented authority or automatic replay of a reserved execution.
                # Retain the failure on the same schedule for truthful UI recovery.
                ctx=SimpleNamespace(**s['scope'])
                with lock(ctx,row['job_id']):
                    current,r,s=self._load(ctx,row['job_id'])
                    if not current.get('execution_reservation') and not (
                            s.get('winman_receipt') or s.get('winman_continuation_receipt')):
                        s['dispatch_error']='Current execution authority or service unavailable'
                        self._save(ctx,row['job_id'],s)

    def _scan_operations_result_checks(self):
        # Reuse the current persistent Work scheduler and its configured scope.
        if not _operations_dev_owner():
            return
        rows = job_store.scheduled_work_rows(
            phases=('WOKEN',), operations_result_checks=True, limit=32,
        )
        from agents.auth_session import background_identity_context

        for row in rows:
            scope = json.loads(row['payload_json'])['schedule']['scope']
            try:
                ctx = background_identity_context(**scope)
                if ctx.membership_status == 'active' and _operations_dev_owner(ctx):
                    self._check_operations_result(ctx, row['job_id'])
            except (DurableResponsibilityError, KeyError, PermissionError):
                continue

    def _check_operations_result(self, ctx, ident):
        with lock(ctx, ident):
            row, responsibility, schedule = self._load(ctx, ident)
            if (operations_schedule_action(schedule) != OPERATIONS_DEV_RESULT_CHECK
                    or schedule['phase'] != 'WOKEN' or schedule.get('paused')
                    or schedule.get('pending_action') or row.get('execution_reservation')
                    or responsibility.lifecycle_state == TERMINAL):
                return
            plan = operations_result_check(ident, row['input'])
            now = instant(self.clock())
            if now < instant(schedule['scheduled_at']):
                return
            for predecessor in self._operations_predecessors(schedule):
                before, checkpoint, rule = self._operations_projection(ctx, predecessor)
                if (checkpoint.lifecycle_state != TERMINAL or not before.get('result_hash')
                        or not rule.get('result_check_run')):
                    if schedule.get('temporal_blocked_by') != predecessor:
                        schedule['temporal_blocked_by'] = predecessor
                        self._save(ctx, ident, schedule)
                    return
            if schedule.pop('temporal_blocked_by', None):
                self._save(ctx, ident, schedule)
            source_ref = 'work:' + plan.source_work
            correlation = 'operations-result:' + ident
            run = schedule.get('result_check_run')

            if responsibility.lifecycle_state == WAIT_EXTERNAL:
                source, source_state = self._read_operations_source(ctx, plan.source_work)
                if source_state.lifecycle_state != TERMINAL and now < plan.deadline:
                    return
                basis = f"{responsibility.checkpoint_version}:{source_state.checkpoint_version}"
                reason = 'source-terminal' if source_state.lifecycle_state == TERMINAL else 'deadline'
                wake = self.responsibilities.accept_wake(
                    responsibility_id=responsibility.responsibility_id, kind=EVENT,
                    source_ref=source_ref, correlation_key=correlation,
                    dedupe_key=f"{correlation}:{reason}:{basis}",
                    expected_checkpoint_version=responsibility.checkpoint_version,
                )
                if not wake.accepted:
                    return
                responsibility = self.responsibilities.get(responsibility.responsibility_id)
            if responsibility.lifecycle_state not in (READY, RUNNING):
                return
            # The existing responsibility lease serializes a purely local,
            # read-only check. A recovered lease resumes the very same step.
            def validate_checkpoint(_conn, claimed):
                if claimed.checkpoint_version != responsibility.checkpoint_version:
                    raise DurableResponsibilityError('result-check checkpoint changed')
            claim = self.responsibilities.claim(
                responsibility_id=responsibility.responsibility_id, owner_id=correlation,
                transaction_hook=validate_checkpoint, lease_seconds=15,
            )
            source, source_state = self._read_operations_source(ctx, plan.source_work)
            if run is None:
                run = {
                    'id': 'operations-result-' + ident.removeprefix('chat-delegation-'),
                    'started_at': utc(), 'source': 'core-work-result-checked',
                }
                schedule['result_check_run'] = run
                self._save(ctx, ident, schedule)

            if source_state.lifecycle_state != TERMINAL and now < plan.deadline:
                self.responsibilities.register_wait(
                    claim, kind=EVENT, source_ref=source_ref, correlation_key=correlation,
                    lifecycle_state=WAIT_EXTERNAL, continuation_disposition=DETERMINISTIC_CONTINUE,
                )
                return

            acceptance = None
            if source_state.lifecycle_state != TERMINAL or instant(source_state.updated_at) > plan.deadline:
                disposition = 'deadline_before_receipt'
            elif source_state.checkpoint_version < plan.minimum_checkpoint or not source.get('result_hash'):
                disposition = 'source_result_unavailable'
            elif plan.operation == ACCEPTED_RESULT_CHECK:
                acceptance = self._verified_operations_acceptance(ctx, source, source_state)
                disposition = 'accepted' if acceptance is not None else 'source_acceptance_unqualified'
            else:
                disposition = 'accepted'
            result = {
                'kind': 'operations_result_check.v1', 'outcome': disposition,
                'source_work': plan.source_work, 'source_checkpoint': source_state.checkpoint_version,
            }
            if disposition == 'accepted':
                result['source_result_hash'] = source['result_hash']
                if acceptance is not None:
                    result['source_acceptance'] = acceptance
            digest = hashlib.sha256(canonical(result).encode()).hexdigest()
            self.responsibilities.commit(
                claim, continuation_disposition=TERMINAL, lifecycle_state=TERMINAL, require_unexpired=True,
                transaction_hook=lambda conn: job_store.store_managed_result(
                    conn, context=ctx, work_id=ident, result=result, result_hash=digest, attempt_hash=run['id'],
                ),
            )

    @staticmethod
    def _typed_acceptance_source(source):
        """An existing scheduled typed check, never a caller-supplied result claim."""
        if operations_schedule_action(source.get('schedule')) != OPERATIONS_DEV_RESULT_CHECK:
            return None
        try:
            return operations_result_check(source['id'], source['input'])
        except (KeyError, ValueError):
            return None

    def _verified_operations_acceptance(self, ctx, source, checkpoint):
        """Bind the source owner-run, exact current terminal receipt and accepted property."""
        plan = self._typed_acceptance_source(source)
        if plan is None or not source.get('responsibility_id'):
            return None
        # Reuse the Work owner's exact principal/workspace/identity binding
        # check. The existing non-null reference means this read cannot repair
        # or create a responsibility.
        source, current = self.core._bind(ctx, source)
        if current != checkpoint:
            return None
        run = source['schedule'].get('result_check_run')
        if (not isinstance(run, dict) or run.get('source') != 'core-work-result-checked'
                or not isinstance(run.get('id'), str) or source.get('result_attempt_hash') != run['id']):
            return None
        # Work projection verifies the existing stored result hash and
        # RESPONSIBILITY_CHECKPOINT_COMMITTED history. Do not repair a missing
        # binding or infer business acceptance merely because Work is terminal.
        projected = self.core.project(source, checkpoint)
        result = projected.get('result')
        if (projected['status'] != 'completed' or not isinstance(result, dict)
                or projected.get('result_ref') != {'work_id': source['id'], 'revision': checkpoint.checkpoint_version}
                or result.get('kind') != 'operations_result_check.v1' or result.get('outcome') != 'accepted'
                or result.get('source_work') != plan.source_work
                or type(result.get('source_checkpoint')) is not int
                or result['source_checkpoint'] < plan.minimum_checkpoint
                or not isinstance(result.get('source_result_hash'), str)
                or len(result['source_result_hash']) != 64):
            return None
        return {'kind': result['kind'], 'outcome': 'accepted', 'run_id': run['id']}

    def _read_operations_source(self, ctx, source_work):
        source = self.core._load(ctx, source_work)
        record = self.responsibilities.get(source['responsibility_id'])
        if record is None:
            raise DurableResponsibilityError('retained source responsibility unavailable')
        return source, record

    def _submit_input(self, ctx, ident, schedule):
        if is_operations_dev_schedule(schedule):
            raise PermissionError("Operations Development timer has no dispatch authority")
        work = self.core._load(ctx, ident)["input"]
        resolve_context = lambda: self.resolve_context(schedule["scope"])
        if _platform_work(work):
            self._platform_bound(ctx, schedule.get("series_id"), work, active=True)
            from services.platform_data_scheduler import submit
            return submit(self.executor, self.platform_pipelines, ctx, ident,
                          schedule=schedule, resolve_context=resolve_context)
        if work.get("kind") in ("china_law_etl.v1", "china_law_catalog_etl.v1"):
            from services.china_law_scheduled_work import submit

            catalog_session = None
            if scheduler_owner():
                row, _, _ = self._load(ctx, ident)
                root, series = self._series_load(ctx, schedule["series_id"])
                catalog_session = series.get("catalog_session")
                if not catalog_session or row["input"] != root["input"]:
                    raise PermissionError("signed scheduled Workbench binding required")
            return submit(
                self.executor, ctx, ident, resolve_context=resolve_context,
                schedule_version=schedule["version"], catalog_session=catalog_session,
            )
        return self.executor.submit(
            ctx, ident, resolve_context=resolve_context, schedule_version=schedule["version"],
        )

    @scheduler_operation()
    def _dispatch_scheduled_wingman(self, ident, scope):
        from agents.auth_session import background_identity_context
        from agents.scheduled_wingman_dispatch import accepted_arming, dispatch_scheduled_wingman, native_claim
        from agents.task_api import validate_task_context

        ctx = SimpleNamespace(**scope)
        with lock(ctx, ident):
            _, responsibility, schedule = self._load(ctx, ident)
            if schedule.get('winman_continuation_receipt') or schedule.get('paused') or schedule.get('pending_action'):
                return
            owner = validate_task_context(background_identity_context(**scope), hosted=True)
            binding = schedule['winman_reminder']
            permit, request_id, event = accepted_arming(self, owner, binding, responsibility, schedule)
            claim = native_claim(binding, responsibility, request_id)
            retained = schedule.get('winman_continuation_claim')
            if retained is not None and retained != claim:
                raise PermissionError("scheduled Wingman claim changed")
            if retained is None:
                schedule['winman_continuation_claim'] = claim
                self._save(ctx, ident, schedule)
        self._cut('after_wingman_native_claim')
        admitted = dispatch_scheduled_wingman(owner, permit, claim, event)
        if admitted["receipt"]["status"] not in {"terminal", "unknown"}:
            raise RuntimeError("scheduled Wingman native result is unresolved")
        self._cut('after_wingman_native_admission')
        with lock(ctx, ident):
            _, _, schedule = self._load(ctx, ident)
            if schedule.get('winman_continuation_claim') != claim:
                raise PermissionError("scheduled Wingman claim changed")
            schedule['winman_continuation_receipt'] = admitted
            schedule.pop('dispatch_error', None)
            self._save(ctx, ident, schedule)

    @scheduler_operation()
    def _dispatch_collection_reminder(self, ident, scope):
        from agents.effect_outbox import AtomicEffectOutbox, derive_effect_identity
        from agents.hermes_embedded_api import EmbeddedHermesAPIService
        from agents.wingman_reminder_projection import (
            _EFFECT_TYPE, _verify_due_binding, reminder_effect_outbox,
        )

        ctx = SimpleNamespace(**scope)
        with lock(ctx, ident):
            row, responsibility, schedule = self._load(ctx, ident)
            if schedule.get('winman_receipt') or schedule.get('paused') or schedule.get('pending_action'):
                return
            binding = schedule['winman_reminder']
            intent = dict(workflow_id=responsibility.responsibility_id, effect_type=_EFFECT_TYPE,
                          semantic_round=1, canonical_payload=canonical(binding).encode())
            effect = derive_effect_identity(**intent)
            _verify_due_binding(self, ctx, effect, binding, observed_at=self.clock())
            with reminder_effect_outbox(ctx, binding) as box, box._connect() as conn:
                AtomicEffectOutbox.enqueue_ready(conn, **intent)

        receipt = EmbeddedHermesAPIService.project_development_collection_reminder(
            effect.effect_id, owner=ctx, binding=binding,
        )
        with lock(ctx, ident):
            _, _, schedule = self._load(ctx, ident)
            schedule['winman_receipt'] = receipt
            schedule.pop('dispatch_error', None)
            self._save(ctx, ident, schedule)

    @scheduler_operation(owned=True)
    def _series_load(self,ctx,ident):
        row=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=ident)
        if not row or row.get('kind')!='managed_schedule.v1': raise KeyError(ident)
        s=row['schedule']
        if any(s['scope'][k]!=getattr(ctx,k) for k in ('user_id','workspace_id','organization_id')): raise KeyError(ident)
        if _platform_work(row['input']):
            self._platform_bound(ctx, ident, row['input'])
            if s['scope'].get('workspace_slug') != getattr(ctx, 'workspace_slug', None):
                raise KeyError(ident)
        elif scheduler_owner() and (not self._catalog_allowed(ctx, ident, row['input'])
                                  or s['scope'].get('workspace_slug') != getattr(ctx, 'workspace_slug', None)):
            raise KeyError(ident)
        return row,s

    def _create_series(self,ctx,data,*,catalog_session=None):
        if set(data)!={'request_id','title','input','scheduled_at','recurrence'}:
            raise ValueError('unsupported recurring work fields')
        recurrence=data['recurrence']
        platform = _platform_work(data['input'])
        if platform:
            self._platform_bound(ctx, data['request_id'], data['input'], active=True)
        validate_series_recurrence(recurrence, platform=platform)
        ident,title,work=data['request_id'],data['title'],data['input']
        due=instant(data['scheduled_at']).isoformat()
        if (not isinstance(ident,str) or not _ID.fullmatch(ident) or not isinstance(title,str)
            or not title.strip() or len(title)>200 or not _valid_work_input(work)): raise ValueError('invalid recurring work')
        basis={**data,'scheduled_at':due}
        if catalog_session is not None:
            basis['catalog_session']=catalog_session
        digest=hashlib.sha256(canonical(basis).encode()).hexdigest()
        scope={k:getattr(ctx,k) for k in ('user_id','workspace_id','workspace_slug','organization_id')}
        with lock(ctx,ident):
            prior=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=ident)
            if prior is None and instant(due)<=instant(utc()): raise ValueError('choose a future instant')
            child=self._occurrence_id(ctx,ident,1,1)
            s={'kind':'interval','version':1,'revision':1,'scheduled_at':due,'anchor':due,
               'timezone':'UTC','interval_seconds':recurrence['interval_seconds'],
               'repeat':{'times':recurrence['times'],'completed':0},'phase':'SERIES_ACTIVE',
               'paused':False,'scope':scope,'requests':[],'occurrences':[child],
               'current_work_id':child,'skipped_slots':0}
            if platform:
                s['occurrence_count'] = 1
            if catalog_session is not None:
                s['catalog_session']=catalog_session
            row,created=job_store.claim_managed_work(context=ctx,work_id=ident,request_hash=digest,
                title=title,work_input=work,schedule=s,kind='managed_schedule.v1')
            self._cut('after_series_identity')
            self._series_repair(ctx,ident)
            row,s=self._series_load(ctx,ident)
            return self._series_project(ctx,row,s),created

    @staticmethod
    def _occurrence_id(ctx,ident,revision,ordinal):
        return 'occ-'+uuid5(NAMESPACE_URL,canonical([ctx.organization_id,ctx.workspace_id,ctx.user_id,ident,revision,ordinal])).hex

    def _series_project(self,ctx,row,s):
        items=[]
        for child in s['occurrences']:
            value=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=child)
            if value:
                if scheduler_owner():
                    value,r,_=self._load(ctx,child)
                else:
                    value,r=self.core._bind(ctx,self.core._load(ctx,child))
                items.append(self.core.project(value,r))
        current=items[-1] if items and items[-1]['id']==s['current_work_id'] else None
        result=dict(current or {'title':row['title'],'status':'scheduled','history':[]})
        result.update(id=row['id'],kind='managed_schedule.v1',occurrences=items,
            schedule={k:v for k,v in s.items() if k not in {'scope','requests','pending_action','occurrences','catalog_session'}})
        if s['phase']=='SERIES_COMPLETE':result['status']='completed'
        elif s['phase']=='SERIES_CANCELLED':result['status']='cancelled'
        elif s['paused']:result['status']='paused'
        elif current and current['status']=='completed':result['status']='scheduled'
        if current and current.get('execution',{}).get('state') in {'stopped','uncertain'}:
            result['schedule']['continuation']='blocked_until_current_outcome_known'
        return result

    def _series_repair(self,ctx,ident):
        row,s=self._series_load(ctx,ident)
        if s.get('pending_action'):
            self._apply_series_action(ctx,ident,row,s)
            row,s=self._series_load(ctx,ident)
        if s['phase']!='SERIES_ACTIVE': return
        if _platform_work(row['input']):
            try:
                self._platform_bound(ctx, ident, row['input'], active=True)
            except PermissionError:
                return
        child=s['current_work_id']
        current=job_store.get_job(user_id=ctx.user_id,workspace_id=ctx.workspace_id,job_id=child)
        if current is None:
            self._cut('before_series_child')
            self._create_once(ctx,{'request_id':child,'title':row['title'],'input':row['input'],
                'scheduled_at':s['scheduled_at']},series=ident)
            self._cut('after_series_child')
            current=self.core._load(ctx,child)
        else:
            with lock(ctx,child):self._repair(ctx,child)
            current=self.core._load(ctx,child)
        if current.get('result_hash'):
            # Core projection verifies result hash and terminal history before a successor exists.
            current,r=self.core._bind(ctx,current);self.core.project(current,r)
            s['repeat']['completed']=s.get('occurrence_count', len(s['occurrences']))
            if s['repeat']['completed']==s['repeat']['times']:
                s['phase']='SERIES_COMPLETE';s['version']+=1;self._save(ctx,ident,s);return
            if s['paused']:
                self._save(ctx,ident,s);return
            interval=s['interval_seconds'];anchor=instant(s['anchor']);now=instant(utc())
            previous=instant(s['scheduled_at'])
            next_due=max(anchor,previous+timedelta(seconds=interval))
            if next_due<=now:
                skipped=int((now-next_due).total_seconds()//interval)+1
                s['skipped_slots']+=skipped;next_due+=timedelta(seconds=skipped*interval)
            ordinal=s.get('occurrence_count', len(s['occurrences']))+1
            child=self._occurrence_id(ctx,ident,s['revision'],ordinal)
            s.update(current_work_id=child,scheduled_at=next_due.isoformat(),version=s['version']+1)
            retain_occurrence(s, child)
            self._save(ctx,ident,s);self._cut('after_series_next_intent')
            self._series_repair(ctx,ident)

    def platform_history(self, ctx, series_id, *, after_ordinal=0, limit=50):
        root, _ = self._series_load(ctx, series_id)
        self._platform_bound(ctx, series_id, root["input"])
        rows = job_store.platform_series_history(context=ctx, series_id=series_id,
                                                 after_ordinal=after_ordinal, limit=limit)
        items = []
        for stored in rows:
            value = self.core._load(ctx, stored["job_id"])
            if value["input"] != root["input"] or value["schedule"]["series_id"] != series_id:
                raise PermissionError("platform occurrence history scope changed")
            row, responsibility = self.core._bind(ctx, value)
            item = self.core.project(row, responsibility)
            item["ordinal"] = value["schedule"]["platform_occurrence_ordinal"]
            items.append(item)
        return items

    def tick_registered_series(self, ctx, series_id, validate_input):
        """Drive one selected series through the existing persisted timer and Work owners."""
        from services.core_one_shot_timer_service import PREFIX

        with lock(ctx, series_id):
            try:
                root, _ = self._series_load(ctx, series_id)
            except KeyError:
                return
            validate_input(root["input"])
            self._series_repair(ctx, series_id)
            _, series = self._series_load(ctx, series_id)
            scope = {key: getattr(ctx, key) for key in (
                "user_id", "organization_id", "workspace_id", "workspace_slug")}
            if series["scope"] != scope:
                raise PermissionError("registered series scope changed")
            if series["phase"] != "SERIES_ACTIVE" or series["paused"]:
                return
            if _platform_work(root["input"]):
                self._platform_bound(ctx, series_id, root["input"], active=True)
            child = series["current_work_id"]
            row, _, schedule = self._load(ctx, child)
            if schedule.get("series_id") != series_id or row["input"] != root["input"]:
                raise PermissionError("registered occurrence scope changed")
            if schedule["phase"] == "WAITING":
                timer_id = schedule["timer_id"]
                timer, binding = self._timer_row(timer_id)
                if binding["scope"] != series["scope"] or binding["work_id"] != child:
                    raise PermissionError("registered timer scope changed")
                if timer["provider_ref"] is None:
                    self.timers.arm(timer_id=timer_id, provider=self.provider)
                elif timer["provider_ref"] != PREFIX + timer_id:
                    raise PermissionError("registered timer provider changed")
                self.accept_timer(timer_id)
                row, _, schedule = self._load(ctx, child)
            if schedule["phase"] == "WOKEN" and (not row.get("execution_reservation")
                    or _platform_work(row["input"])):
                self._submit_input(ctx, child, schedule)

    def _series_action(self,ctx,ident,data):
        required={'request_id','expected_version','action'}
        if (not isinstance(data,dict) or not required<=set(data) or set(data)-required-{'scheduled_at'}
            or not isinstance(data['request_id'],str) or not _ID.fullmatch(data['request_id'])
            or type(data['expected_version']) is not int):raise ValueError('invalid schedule action')
        action=data['action']
        if action not in {'pause','resume','reschedule','run_now','cancel'} or ('scheduled_at' in data)!=(action=='reschedule'):
            raise ValueError('unsupported recurring action')
        digest=hashlib.sha256(canonical(data).encode()).hexdigest()
        with lock(ctx,ident):
            self._series_repair(ctx,ident);row,s=self._series_load(ctx,ident)
            prior=next((x for x in s['requests'] if x['request_id']==data['request_id']),None)
            if prior:
                if prior['hash']!=digest:raise DurableResponsibilityError('schedule request conflict')
                return self._series_project(ctx,row,s)
            if data['expected_version']!=s['version']:raise DurableResponsibilityError('schedule version changed; refresh')
            if s['phase']!='SERIES_ACTIVE':raise DurableResponsibilityError('terminal series cannot run again')
            if len(s['requests'])>=100:raise ValueError('schedule action limit reached')
            child_id=s['current_work_id']
            child=self._load(ctx,child_id)[0] if scheduler_owner() else self.core._load(ctx,child_id)
            if action in {'reschedule','run_now'} and child.get('execution_reservation'):
                raise DurableResponsibilityError('reserved occurrence cannot be scheduled again')
            if action=='reschedule' and instant(data['scheduled_at'])<=instant(utc()):raise ValueError('choose a future instant')
            s['pending_action']={'data':data,'hash':digest,'child':s['current_work_id'],
                                 'child_version':child['schedule']['version']}
            self._save(ctx,ident,s);self._cut('after_series_action_intent')
            self._series_repair(ctx,ident);row,s=self._series_load(ctx,ident)
            return self._series_project(ctx,row,s)

    def _apply_series_action(self,ctx,ident,row,s):
        pending=s['pending_action'];data=pending['data'];action=data['action']
        child_id=pending['child']
        child=self._load(ctx,child_id)[0] if scheduler_owner() else self.core._load(ctx,child_id)
        # Pause/resume changes future eligibility while an already reserved occurrence may finish.
        should_apply=not child.get('execution_reservation') or action=='cancel'
        if child.get('result_hash'):should_apply=False
        if should_apply:
            child_data={'request_id':'series-action-'+hashlib.sha256(canonical([ident,data['request_id']]).encode()).hexdigest(),
                        'expected_version':pending['child_version'],'action':action}
            if action=='reschedule':child_data['scheduled_at']=data['scheduled_at']
            self._action_once(ctx,pending['child'],child_data)
        self._cut('after_series_child_action')
        if action=='cancel':s['phase']='SERIES_CANCELLED'
        elif action=='pause':s['paused']=True
        elif action in {'resume','run_now'}:s['paused']=False
        elif action=='reschedule':
            s['revision']+=1;s['anchor']=instant(data['scheduled_at']).isoformat();s['scheduled_at']=s['anchor']
        s['version']+=1
        s['requests'].append({'request_id':data['request_id'],'hash':pending['hash'],'action':action,'at':utc(),'version':s['version']})
        del s['pending_action'];self._save(ctx,ident,s)
        self._cut('after_series_action')
