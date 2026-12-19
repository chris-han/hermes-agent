"""Explicit standalone FileX binding owner. Never selected as a hosted fallback."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from fastapi import HTTPException


class StandaloneBindingStore:
    def __init__(self, state):
        state.mkdir(mode=0o700, parents=True, exist_ok=True)
        state.chmod(0o700)
        self.db = state/'bindings.sqlite3'
        with self.connection() as c:
            c.execute('CREATE TABLE IF NOT EXISTS bindings(user_id TEXT PRIMARY KEY,workspace_id TEXT UNIQUE NOT NULL,workspace_root TEXT NOT NULL,filex_user_id INTEGER NOT NULL,remote_root TEXT UNIQUE NOT NULL,token TEXT NOT NULL,token_id INTEGER NOT NULL)')
        self.db.chmod(0o600)

    def connection(self):
        c = sqlite3.connect(self.db, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    @contextmanager
    def transaction(self, ctx):
        c = self.connection()
        try:
            with c:
                c.execute('BEGIN IMMEDIATE')
                yield c
        finally:
            c.close()

    def get(self, ctx, c=None, *, missing_ok=False, include_revoked=False):
        if c is None:
            with self.transaction(ctx) as connection:
                return self.get(ctx, connection, missing_ok=missing_ok)
        row = c.execute('SELECT * FROM bindings WHERE user_id=?', (ctx.user_id,)).fetchone()
        if row is None:
            if missing_ok:
                return None
            raise HTTPException(409, 'Enable File Sync to create your personal binding')
        row = dict(row)
        if row['workspace_id'] != ctx.workspace_id or Path(row['workspace_root']) != ctx.workspace_root.resolve():
            raise HTTPException(403, 'Personal Workspace binding changed')
        return row

    def put(self, ctx, row, c):
        prior = self.get(ctx, c, missing_ok=True)
        if prior and any(prior[key] != row[key] for key in ('workspace_id','workspace_root','filex_user_id','remote_root')):
            raise HTTPException(409, 'File sync provider identity changed')
        c.execute('INSERT OR REPLACE INTO bindings VALUES(?,?,?,?,?,?,?)',
                  tuple(row[key] for key in ('user_id','workspace_id','workspace_root','filex_user_id','remote_root','token','token_id')))

    def revoke(self, ctx):
        with self.transaction(ctx) as c:
            row = self.get(ctx, c, missing_ok=True)
            c.execute('DELETE FROM bindings WHERE user_id=?', (ctx.user_id,))
            return row

    def token_owner(self, token):
        c = self.connection()
        try:
            row = c.execute('SELECT user_id,workspace_id FROM bindings WHERE token=?', (token,)).fetchone()
            return dict(row) if row else None
        finally:
            c.close()
