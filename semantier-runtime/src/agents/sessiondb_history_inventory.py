"""Conservative, read-only attribution of legacy SessionDB session rows.

Inputs must be a complete snapshot and independently verified historical
workspace bindings. This function does not establish the bindings' authority,
copy data, or certify message/branch-table continuity.
"""
import math


def _time(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def inventory_history(rows, bindings, *, branch_records, messages,
                      retained_session_keys=(), retained_message_keys=(),
                      remap_branch_records=False):
    """Return deterministic attributed/quarantine decisions; never infer owners.

    Each binding names one source snapshot and a half-open epoch interval. Overlap, even if the
    apparent owner matches, is ambiguous until the caller resolves evidence.
    Parent references are confined to the same snapshot and destination scope.
    The caller must supply the complete native branch table for each snapshot;
    branch records are quarantined unless the caller opts into remapping
    their row references. A remap requires a matching active assistant boundary.
    The caller must also supply every native message row for those snapshots.
    For a nonempty destination, pass its retained (scope, session ID) and
    (scope, message UID) keys from the destination snapshot.
    Attributed results name the historical user from that binding. A source
    session with no recorded user can therefore retain its proven attribution
    when the caller constructs a recovery payload.
    """
    for binding in bindings:
        scope = binding.get('scope')
        if (not isinstance(scope, tuple) or len(scope) != 3
                or any(not isinstance(v, str) or not v for v in scope)
                or not isinstance(binding.get('snapshot'), str) or not binding['snapshot']
                or scope[1] != binding.get('workspace_id')
                or not isinstance(binding.get('user_id'), str) or not binding['user_id']
                or not isinstance(binding.get('evidence_id'), str) or not binding['evidence_id']
                or not _time(binding.get('valid_from')) or not _time(binding.get('valid_until'))
                or binding['valid_from'] >= binding['valid_until']):
            raise ValueError('invalid historical workspace evidence')
    by_key = {}
    for row in rows:
        if not {'snapshot', 'id', 'user_id', 'started_at', 'parent_session_id', 'origin_json'} <= row.keys():
            raise ValueError('complete session ownership fields required')
        snapshot, session_id = row.get('snapshot'), row.get('id')
        if not all(isinstance(v, str) and v for v in (snapshot, session_id)):
            raise ValueError('snapshot and session identity required')
        key = (snapshot, session_id)
        if key in by_key:
            raise ValueError('duplicate snapshot session identity')
        by_key[key] = row

    decisions = {}
    for key, row in by_key.items():
        session_id = key[1]
        workspace, separator, remainder = session_id.partition(':')
        started = row.get('started_at')
        matches = [b for b in bindings if separator and remainder and _time(started)
                   and b['snapshot'] == key[0] and b['workspace_id'] == workspace and b['valid_from'] <= started < b['valid_until']]
        decision = {'snapshot': key[0], 'id': session_id, 'status': 'quarantine', 'reason': 'owner_unresolved'}
        if row.get('origin_json') is not None:
            # Native origin payloads have multiple producer contracts. Until a
            # source-pinned adapter reconciles them, none can be ignored safely.
            decision['reason'] = 'origin_provenance_unresolved'
        elif len(matches) == 1:
            owner = matches[0]
            user = row.get('user_id')
            if user is None or user == owner['user_id']:
                decision.update(status='attributed', reason='unique_historical_binding',
                                scope=owner['scope'], evidence_id=owner['evidence_id'],
                                historical_user_id=owner['user_id'])
            else:
                decision['reason'] = 'owner_conflict'
        decisions[key] = decision

    candidate_scopes = {key: decision['scope'] for key, decision in decisions.items()
                        if decision['status'] == 'attributed'}
    targets = {}
    for key, decision in decisions.items():
        if decision['status'] == 'attributed':
            targets.setdefault((decision['scope'], key[1]), []).append(key)
    retained_sessions = set(retained_session_keys)
    for target, keys in targets.items():
        if len(keys) > 1 or target in retained_sessions:
            for key in keys:
                decisions[key] = {'snapshot': key[0], 'id': key[1], 'status': 'quarantine', 'reason': 'destination_collision'}

    message_keys, target_uids, active_messages = set(), {}, {}
    for message in messages:
        if not {'snapshot', 'session_id', 'id', 'message_uid'} <= message.keys():
            raise ValueError('complete message identity fields required')
        key = (message['snapshot'], message['session_id'])
        if key not in by_key:
            raise ValueError('message snapshot references missing session')
        message_key = (message['snapshot'], message['id'])
        if message['id'] is None or message_key in message_keys:
            raise ValueError('duplicate or missing snapshot message identity')
        message_keys.add(message_key)
        if remap_branch_records and message.get('active') == 1:
            active_messages.setdefault(key, []).append(message)
        uid = message['message_uid']
        if not isinstance(uid, str) or not uid.strip():
            decisions[key] = {'snapshot': key[0], 'id': key[1], 'status': 'quarantine', 'reason': 'message_uid_unresolved'}
        elif key in candidate_scopes:
            target_uids.setdefault((candidate_scopes[key], uid), []).append(key)
    retained_messages = set(retained_message_keys)
    for target, keys in target_uids.items():
        if len(keys) > 1 or target in retained_messages:
            for key in keys:
                decisions[key] = {'snapshot': key[0], 'id': key[1], 'status': 'quarantine', 'reason': 'message_uid_collision'}

    branch_children = set()
    for branch in branch_records:
        key = (branch.get('snapshot'), branch.get('child_session_id'))
        if key not in by_key:
            raise ValueError('branch snapshot references missing child')
        if key in branch_children:
            raise ValueError('duplicate branch snapshot child')
        branch_children.add(key)
        if decisions[key]['status'] != 'attributed':
            continue
        parent = branch.get('source_session_id')
        sequence = branch.get('branch_point_sequence')
        candidates = active_messages.get((key[0], parent), []) if isinstance(parent, str) else []
        ordered = sorted(candidates, key=lambda row: row['id']) if all(
            type(row['id']) is int for row in candidates) else []
        replay_fields = (branch.get(field) for field in ('title', 'idempotency_key', 'request_hash'))
        replayable = all(isinstance(value, str) and value.strip() for value in replay_fields)
        valid = (replayable and bool(parent) and parent == by_key[key]['parent_session_id']
                 and type(sequence) is int and 1 <= sequence <= len(ordered)
                 and ordered[sequence - 1].get('role') == 'assistant'
                 and str(ordered[sequence - 1]['id']) == branch.get('branch_point_message_id'))
        if not remap_branch_records or not valid:
            decisions[key] = {'snapshot': key[0], 'id': key[1], 'status': 'quarantine',
                              'reason': 'branch_metadata_unqualified'}

    # A missing, foreign, quarantined or cyclic ancestor prevents lossless
    # attribution of the whole descendant chain.
    for key in sorted(by_key):
        chain, seen, current = [], set(), key
        while current is not None and current not in seen:
            seen.add(current)
            chain.append(current)
            row, decision = by_key.get(current), decisions.get(current)
            if row is None or decision is None or decision['status'] != 'attributed':
                break
            parent = row.get('parent_session_id')
            if parent is None:
                current = None
                break
            if not isinstance(parent, str) or not parent:
                break
            next_key = (current[0], parent)
            other = decisions.get(next_key)
            if (other is None or other['status'] != 'attributed'
                    or other['scope'] != decision['scope']
                    or other['historical_user_id'] != decision['historical_user_id']):
                break
            current = next_key
        if current is not None:
            for affected in chain:
                if affected in decisions and decisions[affected]['status'] == 'attributed':
                    decisions[affected] = {'snapshot': affected[0], 'id': affected[1], 'status': 'quarantine', 'reason': 'lineage_unresolved'}
    return [decisions[key] for key in sorted(decisions)]
