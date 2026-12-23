"""Per-profile first-class Project store.

The schema is small and additive: column additions go through ``add_column_if_missing`` so
opening an old DB is always safe.
"""

from __future__ import annotations

import contextlib
import json
import hashlib
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional
from urllib.parse import urlsplit

from hermes_cli.sqlite_util import add_column_if_missing as _add_column_if_missing, open_db, write_txn as _sqlite_write_txn
from hermes_constants import get_hermes_home
from hermes_state_backend import postgres_enabled
from hermes_state_sql import statement as _storage_statement, execute_many as _execute_many, is_postgres, native_write_transaction


def projects_db_path() -> Path:
    """The per-profile projects DB path (``$HERMES_HOME/projects.db``)."""
    return get_hermes_home() / "projects.db"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id            TEXT PRIMARY KEY,
    slug          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    description   TEXT,
    icon          TEXT,
    color         TEXT,
    board_slug    TEXT,
    primary_path  TEXT,
    created_at    INTEGER NOT NULL,
    archived      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS project_folders (
    project_id  TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    label       TEXT,
    is_primary  INTEGER NOT NULL DEFAULT 0,
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (project_id, path)
);

CREATE INDEX IF NOT EXISTS idx_project_folders_path
    ON project_folders(path);

CREATE TABLE IF NOT EXISTS project_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT
);

-- Git repos found by scanning the filesystem (desktop "repo-first" discovery).
-- Cached here so the overview is instant after the first scan instead of
-- re-walking the disk every time the Projects view opens.
CREATE TABLE IF NOT EXISTS discovered_repos (
    root          TEXT PRIMARY KEY,
    label         TEXT,
    last_seen     INTEGER NOT NULL
);
"""

# Lowercase alphanumerics, hyphens, underscores; 1-64 chars; no leading separator. Strict enough to
# stop traversal/path separators, loose enough for kebab-case. Display formatting lives in ``name``.
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9\-_]{0,63}$")
# Deterministic branch slug: lowercase, separators collapsed, capped.
_BRANCH_SAFE_RE = re.compile(r"[^a-z0-9._-]+")
_INITIALIZED_PATHS: set[str] = set()
# TEXT columns added to `projects` after v1; re-applied idempotently on every open so a legacy DB
# upgrades in place.
_OPTIONAL_PROJECT_COLUMNS = ("board_slug", "primary_path", "icon", "color")
# Nullable TEXT columns that may be absent from a legacy row.
_OPTIONAL_ROW_FIELDS = ("description", "icon", "color", "board_slug", "primary_path")
_ACTIVE_META_KEY = "active_id"
_DISCOVERY_POLICY_META_KEY = "repo_discovery_policy"
_HOST_LINK_PREFIX = "host_link:"
_PROJECT_ROOT_PREFIX = "hosted_root:"
_HOSTED_OWNER_PREFIX = "hosted_owner:"
_HOSTED_TASK_PREFIX = "hosted_task:"
_HOST_LINK_FIELDS = frozenset(("issuer", "organization_id", "workspace_id", "actor_id", "remote_project_id", "remote_binding_revision"))


def _slugify(name: str) -> str:
    """Derive a slug candidate from a human name (best-effort)."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "").strip().lower()).strip("-_")
    return s[:64].strip("-_") or "project"


def normalize_slug(slug: Optional[str]) -> Optional[str]:
    """Lowercase + strip a slug; validate; return ``None`` for empty."""
    s = str(slug).strip().lower() if slug is not None else ""
    if not s:
        return None
    if not _SLUG_RE.match(s):
        raise ValueError(
            f"invalid project slug {slug!r}: must be 1-64 chars, lowercase "
            f"alphanumerics / hyphens / underscores, not starting with "
            f"'-' or '_'"
        )
    return s


def _now() -> int:
    return int(time.time())


def _normalize_path(path: str) -> str:
    """Absolute, user-expanded, separator-normalized path (no trailing sep)."""
    p = os.path.abspath(os.path.expanduser(str(path).strip()))
    return p.rstrip("/\\") or p


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Open (and initialize if needed) the per-profile projects DB.

    WAL with DELETE fallback for network filesystems (``hermes_state`` helper). Schema init is
    idempotent (``CREATE TABLE IF NOT EXISTS`` + additive migrations) and cached per-path per-process.
    """
    path = db_path if db_path is not None else projects_db_path()
    if postgres_enabled():
        from hermes_state_sql import connect_postgres
        if Path(path).name != "projects.db":
            raise ValueError("Projects must resolve its governed profile home")
        conn = connect_postgres(Path(path).parent)
        try:
            conn.execute("SELECT id,slug,name,description,icon,color,board_slug,primary_path,created_at,archived FROM projects LIMIT 0")
            conn.execute("SELECT project_id,path,label,is_primary,added_at FROM project_folders LIMIT 0")
            conn.execute("SELECT key,value FROM project_meta LIMIT 0")
            conn.execute("SELECT root,label,last_seen FROM discovered_repos LIMIT 0")
            return conn
        except BaseException:
            conn.close()
            raise

    resolved = str(path.resolve())

    def _initialize(conn: sqlite3.Connection) -> None:
        if resolved in _INITIALIZED_PATHS:
            return
        conn.executescript(SCHEMA_SQL)
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
        for col in _OPTIONAL_PROJECT_COLUMNS:
            if col not in cols:
                _add_column_if_missing(conn, "projects", col, f"{col} TEXT")
        _INITIALIZED_PATHS.add(resolved)

    return open_db(path, db_label="projects.db", foreign_keys=True, initialize=_initialize)


@contextlib.contextmanager
def write_txn(conn):
    """Use the native scoped writer fence; standalone retains its SQLite owner."""
    if is_postgres(conn) and getattr(conn,"hermes_projects_composed",False):
        # The verified Workspace owner already holds its scoped transaction
        # and writer fence. Compose a savepoint, not a second connection.
        with native_write_transaction(conn, allow_nested=True):
            yield conn
    else:
        transaction = native_write_transaction if is_postgres(conn) else _sqlite_write_txn
        with transaction(conn):
            yield conn


@contextlib.contextmanager
def scoped_connection(verified_store, *, read_only=False):
    """Compose with an existing independently verified native Workspace store."""
    from hermes_state_sql import _row_factory
    with verified_store._transaction(read_only=read_only,row_factory=_row_factory) as conn:
        conn.hermes_projects_composed=True
        try:
            yield conn
        finally:
            conn.hermes_projects_composed=False


@contextlib.contextmanager
def connect_closing(db_path: Optional[Path] = None):
    """Open a projects DB connection and close it on exit (sqlite3's own context manager only
    commits/rollbacks, so long-lived gateway/dashboard processes would leak fds otherwise)."""
    conn = connect(db_path=db_path)
    try:
        yield conn
    finally:
        with contextlib.suppress(Exception):
            conn.close()


@dataclass
class ProjectFolder:
    path: str
    label: Optional[str] = None
    is_primary: bool = False
    added_at: int = 0

    def to_dict(self) -> dict:
        return {"path": self.path, "label": self.label, "is_primary": bool(self.is_primary), "added_at": self.added_at}


@dataclass
class Project:
    id: str
    slug: str
    name: str
    created_at: int
    description: Optional[str] = None
    icon: Optional[str] = None
    color: Optional[str] = None
    board_slug: Optional[str] = None
    primary_path: Optional[str] = None
    archived: bool = False
    folders: list[ProjectFolder] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "slug", "name", *_OPTIONAL_ROW_FIELDS)}
        return {**d, "archived": bool(self.archived), "created_at": self.created_at, "folders": [f.to_dict() for f in self.folders]}


def _load_project(conn: sqlite3.Connection, row: sqlite3.Row) -> Project:
    """Materialize a ``projects`` row together with its folders."""
    keys = row.keys()
    folders = conn.execute(
        _storage_statement(sqlite="SELECT path, label, is_primary, added_at FROM project_folders WHERE project_id = ? ORDER BY is_primary DESC, added_at ASC", postgresql="SELECT path, label, is_primary, added_at FROM project_folders WHERE project_id = %s ORDER BY is_primary DESC, added_at ASC"),
        (row["id"],),
    ).fetchall()
    return Project(
        id=row["id"], slug=row["slug"], name=row["name"], created_at=row["created_at"],
        archived=bool(row["archived"]) if "archived" in keys else False,
        folders=[ProjectFolder(r["path"], r["label"], bool(r["is_primary"]), r["added_at"]) for r in folders],
        **{f: row[f] for f in _OPTIONAL_ROW_FIELDS if f in keys},
    )


def _unique_slug(conn: sqlite3.Connection, candidate: str) -> str:
    """Return ``candidate`` or ``candidate-2``, ``-3`` ... if taken."""
    n, slug = 1, candidate
    while conn.execute(_storage_statement(sqlite="SELECT 1 FROM projects WHERE slug = ?", postgresql="SELECT 1 FROM projects WHERE slug = %s"), (slug,)).fetchone() is not None:
        n += 1
        slug = candidate[: 64 - len(f"-{n}")].rstrip("-_") + f"-{n}"
    return slug


def _primary_path_key(path: str) -> str:
    """Comparison key for primary-path dedup (absolute + case/sep-normalized)."""
    return os.path.normcase(_normalize_path(path))


def find_by_primary_path(conn: sqlite3.Connection, path: str, *, include_archived: bool = False) -> Optional[Project]:
    """The first (oldest) project whose primary path matches ``path`` (separator/case normalized so
    equivalent Windows spellings don't slip past the dedup check), else None."""
    key = _primary_path_key(path)
    for proj in list_projects(conn, include_archived=include_archived) if key else ():
        primary = proj.primary_path or next(
            (f.path for f in proj.folders if f.is_primary), proj.folders[0].path if proj.folders else None
        )
        if primary and _primary_path_key(primary) == key:
            return proj
    return None


def create_project(
    conn: sqlite3.Connection, *, name: str, slug: Optional[str] = None, folders: Optional[Iterable[str]] = None,
    primary_path: Optional[str] = None, description: Optional[str] = None, icon: Optional[str] = None,
    color: Optional[str] = None, board_slug: Optional[str] = None, allow_duplicate_path: bool = False,
    hosted_owner: dict | None = None,
) -> str:
    """Create a project and return its id. ``folders`` are normalized to absolute paths; ``primary_path``
    is added to the folder set (if absent) and marked primary, else the first folder becomes primary."""
    name = str(name or "").strip()
    if not name:
        raise ValueError("project name must not be empty")
    if hosted_owner is not None:
        hosted_owner = _validate_hosted_owner(hosted_owner)
        if folders or primary_path:
            raise ValueError("PROJECT_EXPLICIT_ROOT_BINDING_REQUIRED")
    slug_candidate = normalize_slug(slug) if slug else _slugify(name)
    pid = "p_" + secrets.token_hex(4)
    now = _now()
    folder_paths = list(dict.fromkeys(p for p in map(_normalize_path, folders or []) if p))
    primary = _normalize_path(primary_path) if primary_path else None
    if primary and primary not in folder_paths:
        folder_paths.insert(0, primary)
    if primary is None and folder_paths:
        primary = folder_paths[0]
    existing = find_by_primary_path(conn, primary) if primary and not allow_duplicate_path else None
    if existing is not None:
        raise ValueError(
            f"folder already belongs to project '{existing.slug}' ({existing.id}); "
            "switch to it instead of creating a duplicate"
        )
    with write_txn(conn):
        conn.execute(
            _storage_statement(sqlite="INSERT INTO projects (id, slug, name, description, icon, color, board_slug,  primary_path, created_at, archived) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)", postgresql="INSERT INTO projects (id, slug, name, description, icon, color, board_slug,  primary_path, created_at, archived) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 0)"),
            (pid, _unique_slug(conn, slug_candidate), name, description, icon, color,
             normalize_slug(board_slug) if board_slug else None, primary, now),
        )
        _execute_many(conn,
            _storage_statement(sqlite="INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, ?, ?)", postgresql="INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (%s, %s, %s, %s, %s)"),
            [(pid, path, None, 1 if path == primary else 0, now) for path in folder_paths],
        )
        if hosted_owner is not None:
            _upsert_meta_locked(conn, _HOSTED_OWNER_PREFIX + pid, json.dumps(hosted_owner, sort_keys=True))
    return pid


def list_projects(conn: sqlite3.Connection, *, include_archived: bool = False) -> list[Project]:
    sql = "SELECT * FROM projects" + ("" if include_archived else " WHERE archived = 0") + " ORDER BY created_at ASC"
    return [_load_project(conn, r) for r in conn.execute(sql).fetchall()]


def get_project(conn: sqlite3.Connection, id_or_slug: str) -> Optional[Project]:
    """Look up a project by id first, then by slug."""
    row = (
        conn.execute(_storage_statement(sqlite="SELECT * FROM projects WHERE id = ?", postgresql="SELECT * FROM projects WHERE id = %s"), (id_or_slug,)).fetchone()
        or conn.execute(_storage_statement(sqlite="SELECT * FROM projects WHERE slug = ?", postgresql="SELECT * FROM projects WHERE slug = %s"), (str(id_or_slug).lower(),)).fetchone()
    )
    return None if row is None else _load_project(conn, row)


def update_project(
    conn: sqlite3.Connection, project_id: str, *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, board_slug: Optional[str] = None,
) -> bool:
    """Patch top-level project fields; only provided (non-None) fields change. ``icon``, ``color`` and
    ``board_slug`` take ``""`` to clear (store NULL) — ``None`` leaves the field untouched."""
    if name is not None:
        name = str(name).strip()
        if not name:
            raise ValueError("project name must not be empty")
    if board_slug is not None:
        board_slug = normalize_slug(board_slug) if board_slug.strip() else ""
    # (column, provided value, stored value) — "" clears icon/color/board_slug to NULL.
    fields = [
        (col, given, stored) for col, given, stored in (
            ("name", name, name), ("description", description, description), ("icon", icon, icon or None),
            ("color", color, color or None), ("board_slug", board_slug, board_slug or None),
        ) if given is not None
    ]
    if not fields:
        return False
    sets = ", ".join(_storage_statement(sqlite=f"{col} = ?", postgresql=f"{col} = %s") for col, _, _ in fields)
    return _execute_rowcount(conn, _storage_statement(sqlite=f"UPDATE projects SET {sets} WHERE id = ?", postgresql=f"UPDATE projects SET {sets} WHERE id = %s"), [f[2] for f in fields] + [project_id]) > 0


def _execute_rowcount(conn: sqlite3.Connection, sql: str, params) -> int:
    """Run one write statement in its own txn and return the affected row count."""
    with write_txn(conn):
        cur = conn.execute(sql, params)
    return cur.rowcount


def add_folder(conn: sqlite3.Connection, project_id: str, path: str, *, label: Optional[str] = None, is_primary: bool = False) -> str:
    """Add a folder to a project. Returns the normalized path."""
    norm = _normalize_path(path)
    if not norm:
        raise ValueError("folder path must not be empty")
    if get_project(conn, project_id) is None:
        raise ValueError(f"no such project: {project_id}")
    with write_txn(conn):
        conn.execute(
            _storage_statement(sqlite="INSERT OR IGNORE INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, 0, ?)", postgresql="INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (%s, %s, %s, 0, %s) ON CONFLICT DO NOTHING"),
            (project_id, norm, label, _now()),
        )
        if label is not None:
            conn.execute(_storage_statement(sqlite="UPDATE project_folders SET label = ? WHERE project_id = ? AND path = ?", postgresql="UPDATE project_folders SET label = %s WHERE project_id = %s AND path = %s"), (label, project_id, norm))
        # An explicit primary, or the first folder of an empty project, becomes primary.
        if is_primary or conn.execute(
            _storage_statement(sqlite="SELECT 1 FROM project_folders WHERE project_id = ? AND is_primary = 1", postgresql="SELECT 1 FROM project_folders WHERE project_id = %s AND is_primary = 1"), (project_id,)
        ).fetchone() is None:
            _set_primary_locked(conn, project_id, norm)
    return norm


def remove_folder(conn: sqlite3.Connection, project_id: str, path: str) -> bool:
    """Remove a folder from a project. Repoints primary if it was primary."""
    norm = _normalize_path(path)
    with write_txn(conn):
        was_primary = conn.execute(
            _storage_statement(sqlite="SELECT is_primary FROM project_folders WHERE project_id = ? AND path = ?", postgresql="SELECT is_primary FROM project_folders WHERE project_id = %s AND path = %s"), (project_id, norm)
        ).fetchone()
        cur = conn.execute(_storage_statement(sqlite="DELETE FROM project_folders WHERE project_id = ? AND path = ?", postgresql="DELETE FROM project_folders WHERE project_id = %s AND path = %s"), (project_id, norm))
        if was_primary is not None and was_primary["is_primary"]:
            nxt = conn.execute(
                _storage_statement(sqlite="SELECT path FROM project_folders WHERE project_id = ? ORDER BY added_at ASC LIMIT 1", postgresql="SELECT path FROM project_folders WHERE project_id = %s ORDER BY added_at ASC LIMIT 1"), (project_id,)
            ).fetchone()
            if nxt and nxt["path"]:
                _set_primary_locked(conn, project_id, nxt["path"])
            else:
                conn.execute(_storage_statement(sqlite="UPDATE projects SET primary_path = NULL WHERE id = ?", postgresql="UPDATE projects SET primary_path = NULL WHERE id = %s"), (project_id,))
    return cur.rowcount > 0


def _set_primary_locked(conn: sqlite3.Connection, project_id: str, path: str) -> None:
    """Set the primary folder (caller already holds a write txn)."""
    conn.execute(_storage_statement(sqlite="UPDATE project_folders SET is_primary = 0 WHERE project_id = ?", postgresql="UPDATE project_folders SET is_primary = 0 WHERE project_id = %s"), (project_id,))
    conn.execute(_storage_statement(sqlite="UPDATE project_folders SET is_primary = 1 WHERE project_id = ? AND path = ?", postgresql="UPDATE project_folders SET is_primary = 1 WHERE project_id = %s AND path = %s"), (project_id, path))
    conn.execute(_storage_statement(sqlite="UPDATE projects SET primary_path = ? WHERE id = ?", postgresql="UPDATE projects SET primary_path = %s WHERE id = %s"), (path, project_id))


def set_primary(conn: sqlite3.Connection, project_id: str, path: str) -> bool:
    norm = _normalize_path(path)
    with write_txn(conn):
        if conn.execute(_storage_statement(sqlite="SELECT 1 FROM project_folders WHERE project_id = ? AND path = ?", postgresql="SELECT 1 FROM project_folders WHERE project_id = %s AND path = %s"), (project_id, norm)).fetchone() is None:
            return False
        _set_primary_locked(conn, project_id, norm)
    return True


def archive_project(conn: sqlite3.Connection, project_id: str) -> bool:
    return _execute_rowcount(conn, _storage_statement(sqlite="UPDATE projects SET archived = 1 WHERE id = ?", postgresql="UPDATE projects SET archived = 1 WHERE id = %s"), (project_id,)) > 0


def restore_project(conn: sqlite3.Connection, project_id: str) -> bool:
    return _execute_rowcount(conn, _storage_statement(sqlite="UPDATE projects SET archived = 0 WHERE id = ?", postgresql="UPDATE projects SET archived = 0 WHERE id = %s"), (project_id,)) > 0


def delete_project(conn: sqlite3.Connection, project_id: str) -> bool:
    """Hard-delete a project and its folders (cascade), plus its local correlation."""
    with write_txn(conn):
        sql = _storage_statement(sqlite="DELETE FROM project_meta WHERE key = ?", postgresql="DELETE FROM project_meta WHERE key = %s")
        for prefix in (_HOST_LINK_PREFIX, _PROJECT_ROOT_PREFIX, _HOSTED_OWNER_PREFIX):
            conn.execute(sql, (prefix + project_id,))
        return conn.execute(_storage_statement(sqlite="DELETE FROM projects WHERE id = ?", postgresql="DELETE FROM projects WHERE id = %s"), (project_id,)).rowcount > 0


# --- Active-project pointer + discovery policy (project_meta KV) --------------

def _upsert_meta_locked(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Upsert a project_meta row (caller already holds a write txn)."""
    # Pooled native metadata has a composite scope/key primary key. The
    # already-held canonical writer fence serializes UPDATE then INSERT
    # under RLS for both dedicated and pooled stores.
    updated=conn.execute(_storage_statement(sqlite="UPDATE project_meta SET value=? WHERE key=?", postgresql="UPDATE project_meta SET value=%s WHERE key=%s"),(value,key))
    if not updated.rowcount:
        conn.execute(_storage_statement(sqlite="INSERT INTO project_meta (key,value) VALUES (?,?)", postgresql="INSERT INTO project_meta (key,value) VALUES (%s,%s)"),(key,value))


def _get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute(_storage_statement(sqlite="SELECT value FROM project_meta WHERE key = ?", postgresql="SELECT value FROM project_meta WHERE key = %s"), (key,)).fetchone()
    return row["value"] if row else None


def _active_exact_project(conn, project_id: str) -> Project:
    project = get_project(conn, project_id)
    if project is None or project.archived or project.id != project_id:
        raise ValueError("PROJECT_UNAVAILABLE")
    return project


def _validate_host_link(link: dict) -> dict:
    if not isinstance(link, dict) or set(link) != _HOST_LINK_FIELDS:
        raise ValueError("PROJECT_HOST_LINK_INVALID")
    if any(not isinstance(value, str) or not value or len(value) > 512 or value != value.strip()
           or any(ord(char) < 32 for char in value) for value in link.values()):
        raise ValueError("PROJECT_HOST_LINK_INVALID")
    try:
        origin = urlsplit(link["issuer"])
        # Only an origin, not a credential-bearing URL, request path, or file path.
        if (not origin.hostname or origin.username or origin.password or origin.path or
                origin.query or origin.fragment or origin.scheme not in {"https", "http"} or
                link["issuer"] != f"{origin.scheme}://{origin.netloc}" or
                (origin.scheme == "http" and origin.hostname not in {"localhost", "127.0.0.1", "::1"})):
            raise ValueError
        _ = origin.port
    except ValueError:
        raise ValueError("PROJECT_HOST_LINK_INVALID") from None
    return dict(link)


def _read_host_link(conn, project_id: str) -> dict:
    raw = _get_meta(conn, _HOST_LINK_PREFIX + project_id)
    if raw is None:
        return {"revision": 0, "link": None}
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {"revision", "link"} or
                type(value["revision"]) is not int or value["revision"] < 1):
            raise ValueError
        if value["link"] is not None:
            value["link"] = _validate_host_link(value["link"])
        return value
    except (TypeError, ValueError):
        raise ValueError("PROJECT_HOST_LINK_INVALID") from None


def get_host_link(conn, project_id: str) -> dict:
    """Host-local correlation metadata only; never a remote authorization grant."""
    _active_exact_project(conn, project_id)
    return _read_host_link(conn, project_id)


def set_host_link(conn, project_id: str, *, expected_revision: int, link: dict | None) -> dict:
    """Explicit local association, fenced against stale writes and duplicate mappings."""
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("PROJECT_HOST_LINK_REVISION_INVALID")
    if link is not None:
        link = _validate_host_link(link)
    with write_txn(conn):
        project = _active_exact_project(conn, project_id)
        current = _read_host_link(conn, project_id)
        if current["revision"] != expected_revision:
            raise ValueError("PROJECT_HOST_LINK_STALE")
        if link is not None:
            primary = project.primary_path
            if not primary or not any(folder.path == primary for folder in project.folders) or not Path(primary).is_dir():
                raise ValueError("PROJECT_HOST_ROOT_UNAVAILABLE")
            identity = lambda row: tuple(row[field] for field in sorted(_HOST_LINK_FIELDS - {"remote_binding_revision"}))
            rows = conn.execute(_storage_statement(sqlite="SELECT key FROM project_meta WHERE key LIKE ?", postgresql="SELECT key FROM project_meta WHERE key LIKE %s"), (_HOST_LINK_PREFIX + "%",)).fetchall()
            for row in rows:
                other_id = row["key"][len(_HOST_LINK_PREFIX):]
                if other_id == project_id:
                    continue
                other = _read_host_link(conn, other_id)["link"]
                if other is not None and identity(other) == identity(link):
                    raise ValueError("PROJECT_HOST_LINK_CONFLICT")
        if current["link"] == link:
            return current
        updated = {"revision": expected_revision + 1, "link": link}
        _upsert_meta_locked(conn, _HOST_LINK_PREFIX + project_id, json.dumps(updated, sort_keys=True))
        return updated


def _read_project_root_binding(conn, project_id: str) -> dict:
    raw = _get_meta(conn, _PROJECT_ROOT_PREFIX + project_id)
    if raw is None:
        return {"revision": 0, "root": None}
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {"revision", "root"} or
                type(value["revision"]) is not int or value["revision"] < 1 or
                (value["root"] is not None and not isinstance(value["root"], str))):
            raise ValueError
        return value
    except (TypeError, ValueError):
        raise ValueError("PROJECT_ROOT_BINDING_INVALID") from None


def get_project_root_binding(conn, project_id: str, *, require_current: bool = True) -> dict:
    """Explicit hosted root only; never infer a binding from an existing primary folder."""
    project = _active_exact_project(conn, project_id)
    binding = _read_project_root_binding(conn, project_id)
    root = binding["root"]
    if root is not None and require_current:
        if (root != project.primary_path or not any(f.path == root for f in project.folders)
                or not Path(root).is_dir() or Path(root).resolve() != Path(root)):
            raise ValueError("PROJECT_ROOT_CHANGED")
    return binding


def set_project_root_binding(conn, project_id: str, *, expected_revision: int, root: str | None) -> dict:
    """Bind an already-authorized host-local root; caller must enforce filesystem authority."""
    if type(expected_revision) is not int or expected_revision < 0:
        raise ValueError("PROJECT_ROOT_REVISION_INVALID")
    if root is not None:
        if not isinstance(root, str) or not Path(root).is_absolute():
            raise ValueError("PROJECT_ROOT_UNAVAILABLE")
        path = Path(root)
        try:
            if not path.is_dir() or path.resolve(strict=True) != path:
                raise ValueError
        except (ValueError, OSError):
            raise ValueError("PROJECT_ROOT_UNAVAILABLE") from None
        root = str(path)
    with write_txn(conn):
        project = _active_exact_project(conn, project_id)
        current = _read_project_root_binding(conn, project_id)
        if current["revision"] != expected_revision:
            raise ValueError("PROJECT_ROOT_STALE")
        if root is not None:
            incumbent = find_by_primary_path(conn, root, include_archived=True)
            if incumbent is not None and incumbent.id != project_id:
                raise ValueError("PROJECT_ROOT_CONFLICT")
            rows = conn.execute(_storage_statement(sqlite="SELECT key FROM project_meta WHERE key LIKE ?", postgresql="SELECT key FROM project_meta WHERE key LIKE %s"), (_PROJECT_ROOT_PREFIX + "%",)).fetchall()
            for row in rows:
                other_id = row["key"][len(_PROJECT_ROOT_PREFIX):]
                if other_id == project_id:
                    continue
                other = _read_project_root_binding(conn, other_id)["root"]
                if other is not None and os.path.commonpath([other, root]) in {other, root}:
                    raise ValueError("PROJECT_ROOT_CONFLICT")
            conn.execute(_storage_statement(sqlite="INSERT OR IGNORE INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (?, ?, ?, 0, ?)", postgresql="INSERT INTO project_folders (project_id, path, label, is_primary, added_at) VALUES (%s, %s, %s, 0, %s) ON CONFLICT DO NOTHING"), (project_id, root, None, _now()))
            _set_primary_locked(conn, project_id, root)
        if current["root"] == root and (root is None or project.primary_path == root):
            return current
        updated = {"revision": expected_revision + 1, "root": root}
        _upsert_meta_locked(conn, _PROJECT_ROOT_PREFIX + project_id, json.dumps(updated, sort_keys=True))
        return updated


def _validate_hosted_owner(owner: dict) -> dict:
    if not isinstance(owner, dict) or set(owner) != {"organization_id","workspace_id","actor_id"}:
        raise ValueError("PROJECT_UNAVAILABLE")
    if any(not isinstance(value,str) or not value or len(value)>512 or value!=value.strip()
           or any(ord(c)<32 for c in value) for value in owner.values()):
        raise ValueError("PROJECT_UNAVAILABLE")
    return dict(owner)


def get_hosted_project(conn, project_id: str, *, owner: dict) -> Project:
    """Exact signed logical project owner claim, independent of native folder paths."""
    project = _active_exact_project(conn, project_id)
    expected = json.dumps(_validate_hosted_owner(owner), sort_keys=True)
    if _get_meta(conn, _HOSTED_OWNER_PREFIX + project_id) != expected:
        raise ValueError("PROJECT_UNAVAILABLE")
    return project


def list_hosted_projects(conn, *, owner: dict) -> list[Project]:
    expected=json.dumps(_validate_hosted_owner(owner), sort_keys=True)
    sql=_storage_statement(sqlite="SELECT p.* FROM projects p JOIN project_meta m ON m.key = ? || p.id WHERE p.archived=0 AND m.value=? ORDER BY p.created_at,p.id", postgresql="SELECT p.* FROM projects p JOIN project_meta m ON m.key = %s || p.id WHERE p.archived=0 AND m.value=%s ORDER BY p.created_at,p.id")
    return [_load_project(conn,row) for row in conn.execute(sql,(_HOSTED_OWNER_PREFIX,expected)).fetchall()]


def _hosted_task_key(session_id: str) -> str:
    if not isinstance(session_id,str) or not session_id or len(session_id)>1024:
        raise ValueError("PROJECT_TASK_UNAVAILABLE")
    return _HOSTED_TASK_PREFIX+hashlib.sha256(session_id.encode()).hexdigest()


def _read_hosted_task(conn,session_id):
    raw=_get_meta(conn,_hosted_task_key(session_id))
    if raw is None:
        return None
    try:
        row=json.loads(raw)
        if not isinstance(row,dict) or set(row)!={"project_id","owner","revision","project_binding_revision"}:
            raise ValueError
        if type(row["revision"]) is not int or row["revision"]<1 or type(row["project_binding_revision"]) is not int:
            raise ValueError
        return row
    except (TypeError,ValueError):
        raise ValueError("PROJECT_TASK_UNAVAILABLE") from None


def get_hosted_project_task(conn,project_id:str,session_id:str,*,owner:dict)->dict:
    get_hosted_project(conn,project_id,owner=owner)
    project=get_project_root_binding(conn,project_id)
    current=_read_hosted_task(conn,session_id)
    if (current is None or current["owner"]!=owner or current["project_id"]!=project_id
            or current["project_binding_revision"]!=project["revision"] or project["root"] is None):
        raise ValueError("PROJECT_TASK_UNAVAILABLE")
    return {"revision":current["revision"],"project_binding_revision":current["project_binding_revision"]}


def get_hosted_session_project(conn,session_id:str,*,owner:dict)->dict:
    """Reverse resolve one exact task under its current scoped root, no caller project claim."""
    owner=_validate_hosted_owner(owner)
    current=_read_hosted_task(conn,session_id)
    if current is None or current["owner"]!=owner:
        raise ValueError("PROJECT_TASK_UNAVAILABLE")
    result=get_hosted_project_task(conn,current["project_id"],session_id,owner=owner)
    return {"logical_project_id":current["project_id"],**result}


def set_hosted_project_task(conn,project_id:str,session_id:str,*,owner:dict,expected_revision:int,project_binding_revision:int)->dict:
    """Attach an existing authorized session explicitly; never re-home another project."""
    owner=_validate_hosted_owner(owner)
    if type(expected_revision) is not int or expected_revision<0 or type(project_binding_revision) is not int:
        raise ValueError("PROJECT_TASK_STALE")
    with write_txn(conn):
        get_hosted_project(conn,project_id,owner=owner)
        root=get_project_root_binding(conn,project_id)
        if root["root"] is None or root["revision"]!=project_binding_revision:
            raise ValueError("PROJECT_ROOT_STALE")
        current=_read_hosted_task(conn,session_id)
        if current is not None and (current["owner"]!=owner or current["project_id"]!=project_id):
            raise ValueError("PROJECT_TASK_UNAVAILABLE")
        revision=current["revision"] if current else 0
        if revision!=expected_revision:
            raise ValueError("PROJECT_TASK_STALE")
        if current is None or current["project_binding_revision"]!=project_binding_revision:
            revision+=1
            _upsert_meta_locked(conn,_hosted_task_key(session_id),json.dumps(
                {"project_id":project_id,"owner":owner,"revision":revision,"project_binding_revision":project_binding_revision},sort_keys=True))
        return {"revision":revision,"project_binding_revision":project_binding_revision}


def set_active(conn: sqlite3.Connection, project_id: Optional[str]) -> None:
    """Set (or clear, when ``None``) the active project pointer."""
    with write_txn(conn):
        if project_id is None:
            conn.execute(_storage_statement(sqlite="DELETE FROM project_meta WHERE key = ?", postgresql="DELETE FROM project_meta WHERE key = %s"), (_ACTIVE_META_KEY,))
        else:
            _upsert_meta_locked(conn, _ACTIVE_META_KEY, project_id)


def get_active_id(conn: sqlite3.Connection) -> Optional[str]:
    return _get_meta(conn, _ACTIVE_META_KEY)


def get_discovery_policy_key(conn: sqlite3.Connection) -> Optional[str]:
    return _get_meta(conn, _DISCOVERY_POLICY_META_KEY)


def _clear_repos_locked(conn: sqlite3.Connection, clear: bool, policy_key: Optional[str]) -> None:
    """Optionally wipe the scan cache, then record the policy key when given (caller holds a write txn)."""
    if clear:
        conn.execute("DELETE FROM discovered_repos")
    if policy_key is not None:
        _upsert_meta_locked(conn, _DISCOVERY_POLICY_META_KEY, policy_key)


def reconcile_discovered_repos_policy(conn: sqlite3.Connection, policy_key: str, *, preserve_unversioned: bool = False) -> bool:
    """Clear cached scan rows when their discovery policy changes; pre-policy rows are retained only
    for the backward-compatible default policy. Returns whether rows were cleared."""
    current = get_discovery_policy_key(conn)
    if current == policy_key:
        return False
    cleared = current is not None or not preserve_unversioned
    with write_txn(conn):
        _clear_repos_locked(conn, cleared, policy_key)
    return cleared


def clear_discovered_repos(conn: sqlite3.Connection, *, policy_key: Optional[str] = None) -> None:
    with write_txn(conn):
        _clear_repos_locked(conn, True, policy_key)


def record_discovered_repos(
    conn: sqlite3.Connection, repos: Iterable[tuple[str, Optional[str]]], *, replace: bool = False,
    policy_key: Optional[str] = None,
) -> int:
    """Persist scanned ``(root, label)`` repo roots (normalized; label falls back to basename) and
    return the row count. ``replace`` = authoritative fresh scan: stale rows are deleted first so old
    eval/worktree noise doesn't live forever."""
    now = _now()
    rows = [
        (norm, label or os.path.basename(norm) or norm, now)
        for norm, label in ((_normalize_path(root), label) for root, label in repos) if norm
    ]
    with write_txn(conn):
        if replace:
            conn.execute("DELETE FROM discovered_repos")
        if rows:
            _execute_many(conn,
                _storage_statement(sqlite="INSERT INTO discovered_repos (root, label, last_seen) VALUES (?, ?, ?) "
                "ON CONFLICT(root) DO UPDATE SET label = excluded.label, last_seen = excluded.last_seen", postgresql="INSERT INTO discovered_repos (root, label, last_seen) VALUES (%s, %s, %s) "
                "ON CONFLICT(root) DO UPDATE SET label = excluded.label, last_seen = excluded.last_seen"),
                rows,
            )
        _clear_repos_locked(conn, False, policy_key)
    return len(rows)


def list_discovered_repos(conn: sqlite3.Connection) -> list[dict]:
    """All cached discovered repo roots, most-recently-seen first."""
    return [dict(r) for r in conn.execute("SELECT root, label, last_seen FROM discovered_repos ORDER BY last_seen DESC").fetchall()]


def project_for_path(conn: sqlite3.Connection, path: str, *, include_archived: bool = False) -> Optional[Project]:
    """Return the project owning ``path``: a folder owns it when equal or an ancestor, and the longest
    folder wins so nested projects resolve to the innermost one."""
    if not str(path or "").strip():
        return None
    target = _normalize_path(path)
    sql = "SELECT pf.project_id AS pid, pf.path AS folder FROM project_folders pf JOIN projects p ON p.id = pf.project_id"
    if not include_archived:
        sql += " WHERE p.archived = 0"

    def owns(folder: str) -> bool:
        stem = folder.rstrip("/\\")
        return target == folder or target.startswith(stem + os.sep) or target.startswith(stem + "/")

    owners = [row for row in conn.execute(sql).fetchall() if owns(row["folder"])]
    return get_project(conn, max(owners, key=lambda r: len(r["folder"]))["pid"]) if owners else None


def branch_name_for(project: Project, task_id: str, *, title: str = "") -> str:
    """Deterministic ``<project-slug>/<task-id>[-<title-slug>]`` branch name for a project-linked kanban
    task (stable and human-meaningful, replacing the random ``wt/<task-id>`` fallback)."""
    base = f"{project.slug or _slugify(project.name)}/{task_id}"
    tslug = _BRANCH_SAFE_RE.sub("-", str(title).strip().lower()).strip("-")[:40].strip("-") if title else ""
    return f"{base}-{tslug}" if tslug else base
