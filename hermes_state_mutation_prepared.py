"""Optimistic preparation snapshots revalidated inside the receipt transaction."""
import json
from hermes_state_sql import statement as _storage_statement, is_postgres, execute_many
from hermes_state_local import POLICY_PREFIX
from hermes_state_local_lineage import validate_local_lineage
from hermes_state_mutation_guards import require_target_advanceable
from hermes_state_runtime import RuntimeStoreError


def local_snapshot(db, conn, session_id):
    row = conn.execute(_storage_statement(sqlite='SELECT value FROM state_meta WHERE key=?', postgresql='SELECT value FROM state_meta WHERE key=%s', connection=conn), (POLICY_PREFIX + session_id,)).fetchone()
    if row is None:
        raise RuntimeStoreError('runtime_coordination_required')
    saved = json.loads(row[0])
    target = validate_local_lineage(conn, saved)
    require_target_advanceable(db, conn, list({session_id, target}))
    revision = conn.execute(_storage_statement(sqlite='SELECT runtime_revision FROM sessions WHERE id=?', postgresql='SELECT runtime_revision FROM sessions WHERE id=%s', connection=conn), (target,)).fetchone()[0]
    return {'receipt': saved, 'target': target, 'target_revision': revision}


def validate_prepared(db, conn, session_id, prepared):
    if not isinstance(prepared, dict) or 'snapshot' not in prepared:
        raise RuntimeStoreError('runtime_coordination_required')
    current = local_snapshot(db, conn, session_id)
    if current != prepared['snapshot']:
        raise RuntimeStoreError('revision_conflict')
    return current


def _commit_policy(db, conn, session_id, prepared):
    """Write the prepared policy over the snapshot it was derived from and bump the generation."""
    from hermes_state_runtime import _json
    snapshot = validate_prepared(db, conn, session_id, prepared)
    saved = snapshot['receipt']
    saved['policy'] = prepared['policy']
    conn.execute(_storage_statement(sqlite='UPDATE state_meta SET value=? WHERE key=?', postgresql='UPDATE state_meta SET value=%s WHERE key=%s', connection=conn), (_json(saved), POLICY_PREFIX + session_id))
    conn.execute(_storage_statement(sqlite='UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=?', postgresql='UPDATE sessions SET runtime_generation=runtime_generation+1 WHERE id=%s', connection=conn), (session_id,))
    generation = conn.execute(_storage_statement(sqlite='SELECT runtime_generation FROM sessions WHERE id=?', postgresql='SELECT runtime_generation FROM sessions WHERE id=%s', connection=conn), (session_id,)).fetchone()[0]
    return snapshot, generation


def model_in_transaction(db, conn, session_id, payload, prepared):
    from hermes_state_runtime import _json
    snapshot, generation = _commit_policy(db, conn, session_id, prepared)
    model = prepared['policy']['model']
    config = json.loads(prepared['policy']['config_json'])['model']
    target = snapshot['target']
    # Keep the transcript and cached prompt byte-stable; the explicit model switch
    # is a client/provider boundary, not an implicit reload of launch defaults.
    row = conn.execute(_storage_statement(sqlite='SELECT model_config FROM sessions WHERE id=?', postgresql='SELECT model_config FROM sessions WHERE id=%s', connection=conn), (target,)).fetchone()
    model_config = json.loads(row[0] or '{}')
    model_config['provider'] = config['provider']
    conn.execute(_storage_statement(sqlite='UPDATE sessions SET model=?,model_config=? WHERE id=?', postgresql='UPDATE sessions SET model=%s,model_config=%s WHERE id=%s', connection=conn), (model, _json(model_config), target))
    return {session_id, target}, {'model': model, 'provider': config['provider'], 'execution_generation': generation}


def reasoning_in_transaction(db, conn, session_id, payload, prepared):
    snapshot, generation = _commit_policy(db, conn, session_id, prepared)
    return {session_id, snapshot['target']}, {'effort': payload['effort'], 'execution_generation': generation}


def turn_budget_in_transaction(db, conn, session_id, payload, prepared):
    """Return the actual read-back cap and its prior value in the durable CAS receipt."""
    from gateway.session_policy import restore_policy

    current = validate_prepared(db, conn, session_id, prepared)
    previous = restore_policy(current['receipt']['policy']).max_turns
    effective = restore_policy(prepared['policy']).max_turns
    if effective != payload['max_turns']:
        raise RuntimeStoreError('invalid_params')
    snapshot, generation = _commit_policy(db, conn, session_id, prepared)
    from hermes_cli.config import TURN_LIMIT_UNLIMITED
    return {session_id, snapshot['target']}, {
        'previous_max_turns': None if previous == TURN_LIMIT_UNLIMITED else previous,
        'max_turns': effective, 'execution_generation': generation,
    }


def workspace_in_transaction(db, conn, session_id, payload, prepared):
    """The policy (execution cwd + TERMINAL_CWD) and every row of the conversation move together:
    the sidebar groups by the row's cwd/git identity, which a move REPLACES (main's update_session_cwd
    with replace_git_meta), never merges."""
    from hermes_state_local import local_conversation_ids
    snapshot, generation = _commit_policy(db, conn, session_id, prepared)
    cwd, git = prepared['policy']['cwd'], prepared['git']
    rows = list(dict.fromkeys([*local_conversation_ids(conn, session_id), snapshot['target']]))
    execute_many(conn,_storage_statement(sqlite='UPDATE sessions SET cwd=?, git_branch=?, git_repo_root=?, '
                     'git_metadata_generation=COALESCE(git_metadata_generation, 0)+1 WHERE id=?', postgresql='UPDATE sessions SET cwd=%s, git_branch=%s, git_repo_root=%s, git_metadata_generation=COALESCE(git_metadata_generation, 0)+1 WHERE id=%s', connection=conn),
                     [(cwd, git['branch'] or None, git['root'] or None, sid) for sid in rows])
    return {session_id, snapshot['target']}, {'cwd': cwd, 'branch': git['branch'] or None,
                                              'git_repo_root': git['root'] or None, 'execution_generation': generation}


POLICY_HANDLERS = {'model': model_in_transaction, 'reasoning': reasoning_in_transaction,
                   'workspace': workspace_in_transaction, 'turn_budget': turn_budget_in_transaction}
