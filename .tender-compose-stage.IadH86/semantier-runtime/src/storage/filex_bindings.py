"""Semantier-owned FileX bindings; migrations never run in application startup."""
from pathlib import Path
from contextlib import contextmanager
import json
import re

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from fastapi import HTTPException

VERSION = 3


def migrate(dsn, *, app_role='semantier_app'):
    with psycopg.connect(dsn) as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext('semantier-filex-migrate'))")
        c.execute(Path(__file__).with_suffix('.sql').read_text())
        role = sql.Identifier(app_role)
        c.execute('REVOKE ALL ON SCHEMA semantier_filex FROM PUBLIC')
        c.execute(sql.SQL('GRANT USAGE ON SCHEMA semantier_filex TO {}').format(role))
        c.execute(sql.SQL('REVOKE ALL ON semantier_filex.schema_version FROM {}').format(role))
        c.execute(sql.SQL('GRANT SELECT ON semantier_filex.schema_version TO {}').format(role))
        c.execute(sql.SQL('GRANT SELECT,INSERT,UPDATE,DELETE ON semantier_filex.bindings TO {}').format(role))
        c.execute(sql.SQL('REVOKE ALL ON semantier_filex.installation FROM {}').format(role))
        c.execute(sql.SQL('GRANT SELECT ON semantier_filex.installation TO {}').format(role))
    return {'owner': 'filex_bindings', 'version': VERSION}


def require_ready(dsn):
    try:
        with psycopg.connect(dsn) as c:
            c.execute('SET TRANSACTION READ ONLY')
            version = c.execute('SELECT max(version) FROM semantier_filex.schema_version').fetchone()[0]
            c.execute('SELECT user_id,workspace_id,workspace_root,filex_user_id,remote_root,token,token_id,status,revision,created_at,updated_at FROM semantier_filex.bindings LIMIT 0')
            if version != VERSION:
                raise RuntimeError('Explicit FileX binding migration required')
            if not c.execute("""SELECT 1 FROM pg_catalog.pg_trigger
                         WHERE tgrelid='semantier_identity.users'::regclass
                           AND tgname='filex_binding_identity_fence' AND tgenabled IN ('O','A')
                           AND tgfoid='semantier_filex.fence_identity_user_change()'::regprocedure""").fetchone():
                raise RuntimeError('Explicit FileX binding owner fence required')
            if not c.execute('SELECT source_sha256 FROM semantier_filex.installation WHERE singleton=1').fetchone():
                raise RuntimeError('Explicit FileX binding installation required')
            parents = c.execute("""SELECT confrelid::regclass::text FROM pg_constraint
                WHERE conrelid='semantier_filex.bindings'::regclass AND contype='f' AND convalidated
                ORDER BY confrelid::regclass::text""").fetchall()
            if parents != [('semantier_identity.users',), ('semantier_identity.workspace_runtime_bindings',)]:
                raise RuntimeError('Explicit FileX binding authority migration required')
            if c.execute("SELECT has_schema_privilege(current_user,'semantier_filex','CREATE')").fetchone()[0]:
                raise RuntimeError('FileX binding application role must not have migration privileges')
            for table in ('semantier_filex.installation', 'semantier_filex.schema_version'):
                if c.execute('SELECT has_table_privilege(current_user,%s,%s)', (table,'INSERT,UPDATE,DELETE,TRUNCATE')).fetchone()[0]:
                    raise RuntimeError('FileX binding application role can mutate protected installation metadata')
    except psycopg.Error:
        raise RuntimeError('Explicit FileX binding migration required') from None
    return VERSION


def initialize_fresh(dsn, *, source_store_id, source_sha256):
    """Fresh-only allocator proof. Retained identities require the offline importer."""
    if not source_store_id or not re.fullmatch('[a-f0-9]{64}', source_sha256):
        raise ValueError('Pinned fresh installation source required')
    with psycopg.connect(dsn) as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext('semantier-filex-migrate'))")
        prior = c.execute('SELECT provenance,source_store_id,source_sha256 FROM semantier_filex.installation WHERE singleton=1').fetchone()
        if prior:
            if prior != ('fresh', source_store_id, source_sha256):
                raise ValueError('FileX installation source conflict')
            return
        if c.execute('SELECT 1 FROM semantier_identity.users LIMIT 1').fetchone() or c.execute('SELECT 1 FROM semantier_filex.bindings LIMIT 1').fetchone():
            raise ValueError('Fresh FileX installation requires empty canonical identities and bindings')
        c.execute("INSERT INTO semantier_filex.installation(singleton,provenance,source_store_id,source_sha256,expected_rows) VALUES(1,'fresh',%s,%s,%s)",
                  (source_store_id, source_sha256, Jsonb({})))


class BindingStore:
    """Current binding authority, with one cross-process fence per canonical user."""
    def __init__(self, dsn):
        require_ready(dsn)
        self.dsn = dsn
        with self.connection(read_only=True) as c:
            permitted = c.execute("""
                SELECT has_column_privilege(current_user,'semantier_identity.users','user_id','SELECT')
                    AND has_column_privilege(current_user,'semantier_identity.users','payload_json','SELECT')
                    AND has_table_privilege(current_user,'semantier_identity.workspace_runtime_bindings','SELECT')
                    AS permitted
            """).fetchone()
            if not permitted['permitted']:
                raise RuntimeError('Canonical FileX binding owner privileges required')

    @contextmanager
    def connection(self, *, read_only=False):
        try:
            with psycopg.connect(self.dsn, row_factory=dict_row, connect_timeout=5) as c:
                if read_only:
                    c.execute('SET TRANSACTION READ ONLY')
                c.execute("SET LOCAL timezone='UTC'")
                yield c
        except psycopg.IntegrityError:
            raise HTTPException(409, 'File sync binding conflict') from None
        except psycopg.Error:
            raise HTTPException(503, 'File sync authority unavailable') from None

    @contextmanager
    def transaction(self, ctx):
        with self.connection() as c:
            c.execute("SET LOCAL lock_timeout='30s'")
            c.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ('filex-binding:'+ctx.user_id,))
            owner = c.execute('''SELECT b.hermes_home,u.payload_json FROM semantier_identity.workspace_runtime_bindings b
                JOIN semantier_identity.users u ON u.user_id=b.user_id
                AND u.payload_json::jsonb->>'user_id'=b.user_id
                AND u.payload_json::jsonb->>'workspace_id'=b.workspace_id
                WHERE b.user_id=%s AND b.workspace_id=%s''', (ctx.user_id, ctx.workspace_id)).fetchone()
            if not owner or owner['hermes_home'] != str(ctx.workspace_root.resolve()):
                raise HTTPException(403, 'Current personal Workspace owner required')
            user = json.loads(owner['payload_json'])
            if user.get('disabled') or user.get('status', 'active') != 'active':
                raise HTTPException(403, 'Current active personal owner required')
            yield c

    def get(self, ctx, c=None, *, missing_ok=False, include_revoked=False):
        if c is None:
            with self.transaction(ctx) as connection:
                return self.get(ctx, connection, missing_ok=missing_ok, include_revoked=include_revoked)
        installation = c.execute('SELECT expected_rows FROM semantier_filex.installation WHERE singleton=1').fetchone()
        if not installation:
            raise HTTPException(503, 'File sync installation unavailable')
        row = c.execute('SELECT * FROM semantier_filex.bindings WHERE user_id=%s FOR UPDATE', (ctx.user_id,)).fetchone()
        if row is None:
            if ctx.user_id in installation['expected_rows']:
                raise HTTPException(503, 'Retained file sync binding requires recovery')
            if missing_ok:
                return None
            raise HTTPException(409, 'Enable File Sync to create your personal binding')
        if row['workspace_id'] != ctx.workspace_id or row['workspace_root'] != str(ctx.workspace_root.resolve()):
            raise HTTPException(403, 'Personal Workspace binding changed')
        if row['status'] != 'ACTIVE' and not include_revoked:
            raise HTTPException(409, 'File sync binding revoked')
        return row

    def put(self, ctx, row, c):
        if (row['user_id'],row['workspace_id'],row['workspace_root']) != (ctx.user_id,ctx.workspace_id,str(ctx.workspace_root.resolve())):
            raise HTTPException(403, 'Personal Workspace binding changed')
        cursor = c.execute('''INSERT INTO semantier_filex.bindings(user_id,workspace_id,workspace_root,filex_user_id,remote_root,token,token_id)
            VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(user_id) DO UPDATE
            SET token=excluded.token,token_id=excluded.token_id,status='ACTIVE',revision=bindings.revision+1,updated_at=now()
            WHERE (bindings.workspace_id,bindings.workspace_root,bindings.filex_user_id,bindings.remote_root)
                =(excluded.workspace_id,excluded.workspace_root,excluded.filex_user_id,excluded.remote_root)''',
            tuple(row[key] for key in ('user_id','workspace_id','workspace_root','filex_user_id','remote_root','token','token_id')))
        if cursor.rowcount != 1:
            raise HTTPException(409, 'File sync provider identity changed')

    def revoke(self, ctx):
        with self.transaction(ctx) as c:
            row = self.get(ctx, c, missing_ok=True, include_revoked=True)
            if row and row['status'] == 'ACTIVE':
                c.execute("UPDATE semantier_filex.bindings SET status='REVOKED',revision=revision+1,updated_at=now() WHERE user_id=%s", (ctx.user_id,))
            return row

    def token_owner(self, token):
        with self.connection(read_only=True) as c:
            if not c.execute('SELECT 1 FROM semantier_filex.installation WHERE singleton=1').fetchone():
                raise HTTPException(503, 'File sync installation unavailable')
            row = c.execute('''SELECT x.user_id,x.workspace_id,u.payload_json FROM semantier_filex.bindings x
                JOIN semantier_identity.workspace_runtime_bindings b ON b.user_id=x.user_id AND b.workspace_id=x.workspace_id AND b.hermes_home=x.workspace_root
                JOIN semantier_identity.users u ON u.user_id=b.user_id
                  AND u.payload_json::jsonb->>'user_id'=x.user_id AND u.payload_json::jsonb->>'workspace_id'=x.workspace_id
                WHERE x.token=%s AND x.status='ACTIVE' ''', (token,)).fetchone()
            if not row:
                return None
            user = json.loads(row['payload_json'])
            if user.get('disabled') or user.get('status', 'active') != 'active':
                return None
            return {key: row[key] for key in ('user_id', 'workspace_id')}
