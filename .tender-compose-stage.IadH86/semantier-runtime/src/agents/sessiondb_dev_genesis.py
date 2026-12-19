"""Owner-only DEVELOPMENT attestation for a newly empty native scope.

Never use this to attest imported or preexisting history. This operation is
explicit; runtime requests do not create or repair the receipt.
"""
import json
import os
from datetime import datetime, timedelta

import psycopg
from psycopg import sql

GENESIS_KEY = 'd8-development-empty-genesis-v1'


def genesis_payload(scope):
    return json.dumps({'contract': GENESIS_KEY, 'scope': list(scope.identity)},
                      sort_keys=True, separators=(',', ':'))


def install_empty_development_genesis(dsn, scope):
    """Atomically attest an empty scope under its actual PostgreSQL owner."""
    if os.environ.get('SEMANTIER_ENVIRONMENT') != 'development':
        raise PermissionError('development scope required')
    with psycopg.connect(dsn) as conn:
        install_empty_development_genesis_on_connection(conn, scope)


def install_empty_development_genesis_on_connection(conn, scope):
    """Attest under the caller's owner transaction."""
    if os.environ.get('SEMANTIER_ENVIRONMENT') != 'development':
        raise PermissionError('development scope required')
    from hermes_state_postgresql import require_scope_ready

    owner = conn.execute("SELECT current_user,session_user,pg_get_userbyid(nspowner) FROM pg_namespace WHERE nspname=%s",
                         (scope.schema,)).fetchone()
    if owner is None or owner[0] != owner[1] or owner[0] != owner[2]:
        raise PermissionError('scope owner login required')
    tables = [row[0] for row in conn.execute("""SELECT c.relname FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname=%s AND c.relkind IN ('r','p') ORDER BY c.relname""", (scope.schema,)).fetchall()]
    for table in tables:
        conn.execute(sql.SQL('LOCK TABLE {} IN ACCESS EXCLUSIVE MODE').format(sql.Identifier(scope.schema, table)))
    require_scope_ready(conn, scope)
    for table in tables:
        if table in {'scope_binding', 'schema_version'}:
            continue
        if table == 'benchmark_read_model_schema_metadata':
            columns = conn.execute("""SELECT a.attname FROM pg_catalog.pg_attribute a
                JOIN pg_catalog.pg_class c ON c.oid=a.attrelid
                JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname=%s AND c.relname=%s AND a.attnum>0 AND NOT a.attisdropped
                ORDER BY a.attnum""", (scope.schema, table)).fetchall()
            rows = conn.execute(sql.SQL('SELECT schema_version,initialized_at FROM {}')
                                .format(sql.Identifier(scope.schema, table))).fetchall()
            try:
                timestamp = datetime.fromisoformat(rows[0][1].replace('Z', '+00:00'))
                valid = (columns == [('schema_version',), ('initialized_at',)]
                         and len(rows) == 1 and rows[0][0] == 'benchmark_read_model_schema.v1'
                         and timestamp.utcoffset() == timedelta(0))
            except (IndexError, TypeError, ValueError, AttributeError):
                valid = False
            if not valid:
                raise ValueError('invalid bootstrap metadata')
            continue
        if conn.execute(sql.SQL('SELECT EXISTS (SELECT 1 FROM {})').format(sql.Identifier(scope.schema, table))).fetchone()[0]:
            raise ValueError(f'fresh development scope must be empty: {table}')
    conn.execute(sql.SQL('INSERT INTO {} (source_digest,receipt_json) VALUES (%s,%s)')
                 .format(sql.Identifier(scope.schema, 'migration_receipts')),
                 (GENESIS_KEY, genesis_payload(scope)))
