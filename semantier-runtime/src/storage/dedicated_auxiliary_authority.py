"""Exact dedicated Workspace Tender/graph storage owner authority.

A path locates a protected operator mapping; the current Identity registry,
not the path or secret name, establishes the active owner and native scope.
The five native session/execution principals must remain separate.
"""
from pathlib import Path
import json
import re

# These storage owners share the existing ontology/graph database in each
# Workspace. The generic standalone/EOS/learning/session stores do not.
_ASSETS = ('ontology_build_postgres.sql', 'tender_journey_postgres.sql',
           'contextgraph_manifest_postgres.sql', 'tender_gold_postgres.sql',
           'graph_intent_brief_postgres.sql')
_SUFFIXES = (Path('runs/ontology-building/ontology-builds.sqlite'),
             Path('artifacts/graph_intent_publication_manifest.sqlite3'))


def auxiliary_tables():
    """Finite current checked-in owner DDL; no sequences, DDL or deletion grant."""
    text = '\n'.join(Path(__file__).with_name(name).read_text() for name in _ASSETS)
    if re.search(r'\b(?:CREATE\s+SEQUENCE|GENERATED\s+.+?AS\s+IDENTITY|SERIAL)\b', text, re.I):
        raise RuntimeError('Dedicated auxiliary sequence authority requires explicit review')
    tables = set(re.findall(r'CREATE TABLE IF NOT EXISTS\s+(\w+)', text, re.I))
    from agents.workspace_storage_provisioning import pooled_workspace_additional_tables
    if not tables or not tables <= pooled_workspace_additional_tables():
        raise RuntimeError('Dedicated auxiliary inventory conflicts with native storage')
    return {table: {'SELECT', 'INSERT', 'UPDATE'} for table in sorted(tables)}


def auxiliary_role(scope):
    if scope.pooled or not re.fullmatch(r'hermes_[a-f0-9]{32,}', scope.schema):
        raise PermissionError('Dedicated auxiliary Workspace required')
    return 'semantier_ws_' + scope.schema[7:39] + '_auxiliary'


def auxiliary_ref(scope):
    auxiliary_role(scope)
    return 'SEMANTIER_SESSIONDB_DEV_EXECUTION_DSN_AUXILIARY_' + scope.schema.upper()


def auxiliary_mappings(scope, home, owner):
    home = Path(home)
    if (not isinstance(owner, dict) or set(owner) != {'user_id', 'organization_id', 'workspace_id'}
            or not all(isinstance(v, str) and v for v in owner.values())
            or owner['workspace_id'] != scope.workspace_id
            or scope.tenant_id not in ('personal-' + owner['user_id'], 'user:' + owner['user_id'])
            or scope.source_store_id != 'workspace-native-' + owner['workspace_id']
            or not home.is_absolute() or home.name != scope.workspace_id or '..' in home.parts):
        raise PermissionError('Exact dedicated auxiliary owner required')
    return {str(home / suffix): {'owner': 'standalone', 'schema': scope.schema,
             'auxiliary': {'role': auxiliary_role(scope), 'dsn_env': auxiliary_ref(scope),
                           'scope': list(scope.identity), 'owner': dict(owner)}} for suffix in _SUFFIXES}


def resolve_auxiliary_binding(path, mapping):
    """Revalidate exact active owner from existing role-readable registry.

    The base Identity login does not need provisioning-contract access and may
    not acquire any auxiliary schema or table privilege.
    """
    from agents import auth_db_postgres
    from agents.sessiondb_dev_selector import _validate_active_workspace_binding
    path = Path(path).resolve()
    try:
        suffix = next(s for s in _SUFFIXES if path.parts[-len(s.parts):] == s.parts)
        home = path.parents[len(suffix.parts)-1]
        owner = mapping['auxiliary']['owner']
        with auth_db_postgres.connection() as db:
            rows = db.execute('''SELECT b.user_id,b.workspace_id,b.tenant_id,b.source_store_id,b.schema_name,b.hermes_home,u.payload_json
                FROM semantier_identity.workspace_runtime_bindings b JOIN semantier_identity.users u USING(user_id)
                WHERE b.user_id=%s AND b.workspace_id=%s AND b.hermes_home=%s''',
                (owner['user_id'], owner['workspace_id'], str(home))).fetchall()
            if len(rows) != 1:
                raise PermissionError('Unique active auxiliary Workspace required')
            row, = rows
            payload = json.loads(row['payload_json'])
            organization_row = db.execute('SELECT payload_json FROM semantier_identity.organizations WHERE organization_id=%s',
                                          (owner['organization_id'],)).fetchone()
            organization = json.loads(organization_row['payload_json']) if organization_row else {}
            memberships = payload.get('organization_memberships', [])
            if (row['user_id'] != owner['user_id'] or row['workspace_id'] != owner['workspace_id']
                    or payload.get('disabled') or payload.get('status', 'active') != 'active'
                    or payload.get('member_role') != 'owner' or not any(
                        isinstance(m,dict) and m.get('organization_id')==owner['organization_id']
                        and m.get('member_role')=='owner' and m.get('membership_status')=='active'
                        for m in memberships)
                    or organization.get('kind')!='personal' or organization.get('created_by')!=owner['user_id']
                    or organization.get('dataset_type')!='DEVELOPMENT'):
                raise PermissionError('Current auxiliary DEVELOPMENT Workspace owner required')
            scope = _validate_active_workspace_binding(row, home=home, organization_id=owner['organization_id'])
            if auxiliary_mappings(scope, home, owner).get(str(path)) != mapping:
                raise PermissionError('Dedicated auxiliary mapping mismatch')
            target = (db.info.host, db.info.port, db.info.dbname)
    except (StopIteration, AttributeError, TypeError, KeyError, ValueError) as error:
        raise PermissionError('Current dedicated auxiliary scope required') from None
    return scope, target


def verify_auxiliary_principal(conn, scope, *, expected_role):
    """Reuse the exact non-owning, non-delegating scoped grants verifier."""
    from agents.sessiondb_dev_execution import _verify_execution_grants
    if expected_role != auxiliary_role(scope):
        raise PermissionError('Canonical dedicated auxiliary login required')
    return _verify_execution_grants(conn, scope.schema, auxiliary_tables(), expected_role,
                                   strict_delegation=True)
