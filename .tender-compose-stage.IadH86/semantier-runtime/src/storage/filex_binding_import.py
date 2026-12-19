"""Offline, snapshot-pinned binding import. Never imported by application startup.

FileX2964aba stores APIToken hashes in api_tokens and local storage config in
storages.config_json. This adapter reads that owner; it never writes its tables.
Caller owns writer quiescence, consistent backups and final deployment admission.
"""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from uuid import NAMESPACE_URL, uuid5

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

FIELDS = ('user_id','workspace_id','workspace_root','filex_user_id','remote_root','token','token_id')
IMMUTABLE = ('user_id','workspace_id','workspace_root','filex_user_id','remote_root')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _snapshot(path, expected):
    path = Path(path)
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or path.stat().st_mode & 0o077 or any(Path(str(path)+suffix).exists() for suffix in ('-wal','-shm','-journal'))):
        raise ValueError('Private frozen FileX source hash/path differs')
    encoded=path.read_bytes()
    if hashlib.sha256(encoded).hexdigest()!=expected or encoded[18:20]!=b'\x01\x01':
        raise ValueError('Private frozen FileX source hash/rollback snapshot differs')
    with sqlite3.connect(':memory:') as source:
        source.deserialize(encoded)
        source.row_factory = sqlite3.Row
        source.execute('BEGIN')
        if source.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('FileX source integrity check failed')
        tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        columns = tuple(row[1] for row in source.execute('PRAGMA table_info(bindings)'))
        if tables != {'bindings'} or columns != FIELDS:
            raise ValueError('Unsupported FileX source schema; explicit owner required')
        rows = [dict(row) for row in source.execute('SELECT * FROM bindings ORDER BY user_id')]
    for row in rows:
        if any(not isinstance(row[k],str) or not row[k] for k in ('user_id','workspace_id','workspace_root','remote_root','token')):
            raise ValueError('Invalid FileX source identity')
        if any(type(row[k]) is not int or row[k] <= 0 for k in ('filex_user_id','token_id')):
            raise ValueError('Invalid FileX source provider identifier')
        if not Path(row['workspace_root']).is_absolute() or str(Path(row['workspace_root'])) != row['workspace_root'] or '..' in Path(row['workspace_root']).parts:
            raise ValueError('Invalid FileX source Workspace root')
    return rows


def import_snapshot(source, dsn, *, source_store_id, source_sha256, provider_dsn):
    if not source_store_id or not re.fullmatch('[a-f0-9]{64}',source_sha256):
        raise ValueError('Pinned FileX source identity required')
    rows = _snapshot(source, source_sha256)
    expected = {r['user_id']:{'row_sha256':digest(r),'identity_sha256':digest({k:r[k] for k in IMMUTABLE}),
                            'token_sha256':hashlib.sha256(r['token'].encode()).hexdigest(),'token_id':r['token_id']}
                for r in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate FileX source owner')
    with psycopg.connect(dsn,row_factory=dict_row) as c:
        c.execute("SELECT pg_advisory_xact_lock(hashtext('semantier-filex-migrate'))")
        c.execute('LOCK TABLE semantier_filex.bindings IN ACCESS EXCLUSIVE MODE')
        prior = c.execute('SELECT * FROM semantier_filex.installation WHERE singleton=1 FOR UPDATE').fetchone()
        if prior:
            if (prior['provenance'],prior['source_store_id'],prior['source_sha256'],prior['expected_rows']) != ('migrated',source_store_id,source_sha256,expected):
                raise ValueError('FileX installation source conflict')
            for row in rows:
                actual = c.execute('SELECT * FROM semantier_filex.bindings WHERE user_id=%s',(row['user_id'],)).fetchone()
                if not actual:
                    raise ValueError('Imported FileX binding missing; explicit recovery required')
                if digest({k:actual[k] for k in IMMUTABLE}) != expected[row['user_id']]['identity_sha256']:
                    raise ValueError('Imported FileX binding identity conflict')
                if actual['revision'] == 1 and digest({k:actual[k] for k in FIELDS}) != expected[row['user_id']]['row_sha256']:
                    raise ValueError('Imported FileX binding payload conflict')
            return {'source_store_id':source_store_id,'source_sha256':source_sha256,'rows':len(rows),'rows_sha256':digest(expected),'idempotent':True}
        if c.execute('SELECT 1 FROM semantier_filex.bindings LIMIT 1').fetchone():
            raise ValueError('FileX target is occupied without the exact import receipt')
        with psycopg.connect(provider_dsn,row_factory=dict_row) as p:
            p.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            server_sql = 'SELECT inet_server_addr()::text AS host,inet_server_port() AS port,pg_postmaster_start_time() AS started'
            if c.execute(server_sql).fetchone() != p.execute(server_sql).fetchone():
                raise ValueError('FileX metadata must share the designated PostgreSQL server')
            if c.execute('SELECT current_database() AS name').fetchone() == p.execute('SELECT current_database() AS name').fetchone():
                raise ValueError('FileX metadata must retain its separate logical database owner')
            for row in rows:
                owner = c.execute('''SELECT u.payload_json,b.hermes_home FROM semantier_identity.users u
                    JOIN semantier_identity.workspace_runtime_bindings b ON b.user_id=u.user_id
                    WHERE u.user_id=%s AND b.workspace_id=%s FOR SHARE OF u,b''',(row['user_id'],row['workspace_id'])).fetchone()
                payload = json.loads(owner['payload_json']) if owner else {}
                if (not owner or owner['hermes_home'] != row['workspace_root'] or
                        (payload.get('user_id'),payload.get('workspace_id')) != (row['user_id'],row['workspace_id'])):
                    raise ValueError('FileX source differs from canonical personal owner')
                key = uuid5(NAMESPACE_URL,'semantier-filex:'+row['user_id']).hex
                remote = 'ws-'+key+'://'
                user = p.execute('SELECT email,role FROM public.users WHERE id=%s',(row['filex_user_id'],)).fetchone()
                storage = p.execute('SELECT driver,config_json,rbac_enabled FROM public.storages WHERE name=%s',('ws-'+key,)).fetchone()
                token = p.execute('SELECT user_id,token_hash,scopes,expires_at FROM public.api_tokens WHERE id=%s',(row['token_id'],)).fetchone()
                config = json.loads(storage['config_json']) if storage and isinstance(storage['config_json'],str) else storage['config_json'] if storage else {}
                if (row['remote_root'] != remote or not user or user != {'email':key+'@semantier.invalid','role':'user'}
                        or not storage or storage['driver'] != 'local' or not storage['rbac_enabled']
                        or config.get('path') != row['workspace_root']+'/synced-files' or config.get('follow_symlinks') is not False
                        or not token or token['user_id'] != row['filex_user_id']
                        or token['token_hash'] != hashlib.sha256(row['token'].encode()).hexdigest()
                        or set(token['scopes'].split(',')) != {'read','write','delete','root:'+remote}):
                    raise ValueError('FileX provider mapping/token/root differs from frozen source')
                c.execute('''INSERT INTO semantier_filex.bindings(user_id,workspace_id,workspace_root,filex_user_id,remote_root,token,token_id)
                    VALUES(%s,%s,%s,%s,%s,%s,%s)''',tuple(row[k] for k in FIELDS))
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != source_sha256:
            raise ValueError('Frozen FileX source changed during import')
        c.execute("INSERT INTO semantier_filex.installation(singleton,provenance,source_store_id,source_sha256,expected_rows) VALUES(1,'migrated',%s,%s,%s)",
                  (source_store_id,source_sha256,Jsonb(expected)))
    return {'source_store_id':source_store_id,'source_sha256':source_sha256,'rows':len(rows),'rows_sha256':digest(expected),'idempotent':False}
