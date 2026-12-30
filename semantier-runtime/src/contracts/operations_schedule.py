"""Typed Operations handoff and scope-neutral qualification for a local result check."""

from dataclasses import dataclass
from datetime import datetime
import re

from contracts.meeting_delivery import instant

OPERATIONS_DEV_ATTACH = 'attach-operations-development'
OPERATIONS_DEV_RESULT_CHECK = 'attach-operations-result-check'
OPERATIONS_CHAT = 'operations_chat_delegation.v1'
RESULT_CHECK = 'verify_retained_work_result.v1'
ACCEPTED_RESULT_CHECK = 'verify_accepted_work_result.v1'
_CHAT_WORK = re.compile(r'chat-delegation-[a-f0-9]{40}')
_SCOPE_REF = re.compile(r'[A-Za-z0-9_-]{1,128}')
_WORK_REF = re.compile(r'[A-Za-z0-9_.:-]{1,128}')


@dataclass(frozen=True)
class OwnerAssuranceBasis:
    """Declared goal consequences and latest safe resolution, never scheduling priority."""

    goal_ref: str
    importance: str
    impact_reason: str
    latest_safe_resolution_at: datetime


@dataclass(frozen=True)
class OperationsResultCheck:
    """Check one exact owner's Work result; never dispatch the source Work."""

    source_work: str
    minimum_checkpoint: int
    not_before: datetime
    deadline: datetime
    operation: str = RESULT_CHECK
    assurance: OwnerAssuranceBasis | None = None


def operations_chat_task(work_id, work, *, planned=False):
    expected = {'kind', 'origin_session_ref'} | ({'plan', 'handoff_mode'} if planned else set())
    return (isinstance(work_id, str) and _CHAT_WORK.fullmatch(work_id) is not None
            and isinstance(work, dict) and set(work) == expected
            and work['kind'] == OPERATIONS_CHAT
            and isinstance(work['origin_session_ref'], str)
            and _SCOPE_REF.fullmatch(work['origin_session_ref']) is not None)


def operations_result_check(work_id, work):
    """Validate explicit SMART facts; ownership and admission are checked separately."""
    if not operations_chat_task(work_id, work, planned=True) or work['handoff_mode'] not in ('manual', 'smart'):
        raise ValueError('exact Chat Work and explicit plan required')
    plan = work['plan']
    required = {'operation', 'source_work', 'minimum_checkpoint', 'not_before', 'deadline'}
    if (not isinstance(plan, dict)
            or set(plan) not in (required, required | {'assurance'})
            or plan['operation'] not in (RESULT_CHECK, ACCEPTED_RESULT_CHECK)):
        raise ValueError('supported typed result-check plan required')
    assurance = None
    if 'assurance' in plan:
        # Only a manually admitted exact dependent goal may declare impact.
        # No SMART inference, generic retained-result payload or unrelated goal.
        raw = plan['assurance']
        if (plan['operation'] != ACCEPTED_RESULT_CHECK or work['handoff_mode'] != 'manual'
                or not isinstance(raw, dict)
                or set(raw) != {'goal_ref', 'importance', 'impact_reason', 'latest_safe_resolution_at'}
                or raw['goal_ref'] != work_id or raw['importance'] not in ('high', 'low')
                or not isinstance(raw['impact_reason'], str)
                or not raw['impact_reason'].strip() or len(raw['impact_reason']) > 240
                or re.search(r'[\x00-\x1f\x7f]', raw['impact_reason'])
                or not isinstance(raw['latest_safe_resolution_at'], str)
                or len(raw['latest_safe_resolution_at']) > 40):
            raise ValueError('exact owner-declared goal impact and safe-resolution time required')
        assurance = OwnerAssuranceBasis(work_id, raw['importance'], raw['impact_reason'],
                                        instant(raw['latest_safe_resolution_at']))
    source, revision = plan['source_work'], plan['minimum_checkpoint']
    if (not isinstance(source, str) or _WORK_REF.fullmatch(source) is None or source == work_id
            or type(revision) is not int or not 0 <= revision <= 0x7fffffff):
        raise ValueError('an independent Work and measurable result revision are required')
    if not all(isinstance(plan[key], str) for key in ('not_before', 'deadline')):
        raise ValueError('a timezone-qualified scheduling window is required')
    due, deadline = instant(plan['not_before']), instant(plan['deadline'])
    if due >= deadline:
        raise ValueError('the task requires a real scheduling window')
    return OperationsResultCheck(source, revision, due, deadline, plan['operation'], assurance)



def operations_schedule_action(schedule):
    if not isinstance(schedule, dict) or schedule.get('kind') != 'once':
        return None
    entries = schedule.get('requests')
    if isinstance(entries, list) and entries and isinstance(entries[0], dict):
        action = entries[0].get('action')
        if action in (OPERATIONS_DEV_ATTACH, OPERATIONS_DEV_RESULT_CHECK):
            return action
    return None


def is_operations_dev_schedule(schedule) -> bool:
    return operations_schedule_action(schedule) is not None


@dataclass(frozen=True)
class OperationsPlanEdit:
    request_id: str
    expected: dict[str, tuple[int, int]]
    change: dict


def operations_plan_edit(work_id, data):
    """Only a typed planned window or a directed temporal relationship."""
    if (not isinstance(work_id, str) or _CHAT_WORK.fullmatch(work_id) is None
            or not isinstance(data, dict) or set(data) != {'request_id', 'expected', 'change'}
            or not isinstance(data['request_id'], str) or _WORK_REF.fullmatch(data['request_id']) is None
            or not isinstance(data['change'], dict) or not isinstance(data['expected'], dict)):
        raise ValueError('an exact Operations plan edit is required')
    change = data['change']
    touched = {work_id}
    if change.get('kind') == 'window' and set(change) == {'kind', 'starts_at', 'ends_at'}:
        if not all(isinstance(change[key], str) and len(change[key]) <= 40 for key in ('starts_at', 'ends_at')):
            raise ValueError('timezone-qualified window required')
        starts, ends = instant(change['starts_at']), instant(change['ends_at'])
        if starts >= ends:
            raise ValueError('a planned window must finish after its start')
        change = {'kind': 'window', 'starts_at': starts.isoformat(), 'ends_at': ends.isoformat()}
    elif change.get('kind') == 'finish-to-start' and set(change) == {'kind', 'predecessor', 'enabled', 'prior_successor'}:
        pred, old = change['predecessor'], change['prior_successor']
        if (not isinstance(pred, str) or _CHAT_WORK.fullmatch(pred) is None or pred == work_id
                or type(change['enabled']) is not bool or (old is not None and
                    (not change['enabled'] or not isinstance(old, str) or _CHAT_WORK.fullmatch(old) is None
                     or old in (pred, work_id)))):
            raise ValueError('select distinct scheduled Work for the temporal relationship')
        touched.add(pred)
        if old is not None:
            touched.add(old)
    else:
        raise ValueError('unsupported Operations plan edit')
    if set(data['expected']) != touched:
        raise ValueError('each affected Work and schedule revision must be explicit')
    versions = {}
    for ident, basis in data['expected'].items():
        if (not isinstance(basis, dict) or set(basis) != {'work_revision', 'schedule_version'}
                or type(basis['work_revision']) is not int or basis['work_revision'] < 0
                or type(basis['schedule_version']) is not int or basis['schedule_version'] < 1):
            raise ValueError('invalid Work or schedule revision')
        versions[ident] = (basis['work_revision'], basis['schedule_version'])
    return OperationsPlanEdit(data['request_id'], versions, change)
