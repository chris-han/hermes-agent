"""Descriptor-anchored DEVELOPMENT session projection; not an HTTP entry point."""
from contextlib import ExitStack, contextmanager
import ctypes
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import stat

from agents.workspace_session_logs import (
    WorkspaceSessionResolutionError, _build_or_refresh_index_entry_for_session,
    _now_iso, _session_file_key, _session_lineage_record,
)

_MISSING = object()


def _runtime_uid():
    raw = os.environ.get('SEMANTIER_WORKSPACE_RUNTIME_UID')
    if not raw:
        return None
    try:
        uid = int(raw)
    except ValueError:
        raise WorkspaceSessionResolutionError('invalid workspace runtime UID') from None
    if uid < 0 or uid >= 0xffffffff:
        raise WorkspaceSessionResolutionError('invalid workspace runtime UID')
    return uid


def _projection_acl_uid(exclusive_writer):
    uid = _runtime_uid()
    if not exclusive_writer:
        return uid
    if uid is not None and uid != os.geteuid():
        raise WorkspaceSessionResolutionError('exclusive projection writer required')
    # Owner access suffices in exclusive mode. Named ACLs would change the
    # group mask and violate the exclusive-writer directory permissions.
    return None


def _grant_directory(fd, uid):
    if uid is not None:
        from agents.workspace_permissions import grant_runtime_directory_fd
        grant_runtime_directory_fd(fd, uid)


def _grant_file(fd, uid):
    if uid is not None:
        from agents.workspace_permissions import grant_runtime_file_fd
        grant_runtime_file_fd(fd, uid)


def _grant_existing_file(parent_fd, name, uid, *, expected):
    if uid is None:
        return
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WorkspaceSessionResolutionError('unsafe session file')
        try:
            with os.fdopen(os.dup(fd), 'r', encoding='utf-8') as stream:
                if json.load(stream) != expected:
                    raise WorkspaceSessionResolutionError('session file changed')
        except (ValueError, UnicodeDecodeError):
            raise WorkspaceSessionResolutionError('invalid session file') from None
        _grant_file(fd, uid)
    finally:
        os.close(fd)


def _open_child_directory(parent_fd, name):
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
        os.fsync(parent_fd)
    except FileExistsError:
        pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)


@contextmanager
def _open_platform_path(path):
    if not path.is_absolute() or '..' in path.parts:
        raise WorkspaceSessionResolutionError('absolute projection root required')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        fd = os.open(path.anchor, flags)
        stack.callback(os.close, fd)
        for component in (*path.parts[1:], None):
            info = os.fstat(fd)
            # A root-owned sticky directory such as /tmp protects trusted
            # children against rename by other users.
            writable = info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            sticky_root = info.st_uid == 0 and info.st_mode & stat.S_ISVTX
            if info.st_uid not in (0, os.geteuid()) or (writable and not sticky_root):
                raise WorkspaceSessionResolutionError('workspace projection ancestor is not platform controlled')
            if component is not None:
                fd = os.open(component, flags, dir_fd=fd)
                stack.callback(os.close, fd)
        yield fd


def _projection_root(home, exclusive_writer):
    # The operator may isolate the scoped SessionDB projection from shared
    # workspace files. The authenticated home still supplies its workspace ID.
    configured = os.environ.get('SEMANTIER_SESSIONDB_DEV_PROJECTION_ROOT')
    if not exclusive_writer or not configured:
        return home
    return Path(configured) / home.name


def _verify_platform_path(path, expected_fd):
    with _open_platform_path(path) as current_fd:
        current, expected = os.fstat(current_fd), os.fstat(expected_fd)
        if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
            raise WorkspaceSessionResolutionError('workspace projection root changed')


def _require_platform_directory(fd):
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise WorkspaceSessionResolutionError('workspace projection directory is not platform controlled')


def _same_child(parent_fd, name, child_fd):
    current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    opened = os.fstat(child_fd)
    if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
        raise WorkspaceSessionResolutionError('session directory changed')


def _require_platform_file(parent_fd, name):
    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_nlink != 1 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
        raise WorkspaceSessionResolutionError('workspace projection file is not platform controlled')


def _verify_index_lock(sessions_fd, lock_fd):
    current = os.stat('sessions.json.lock', dir_fd=sessions_fd, follow_symlinks=False)
    opened = os.fstat(lock_fd)
    if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1
            or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)):
        raise WorkspaceSessionResolutionError('session index lock changed')


def _read_json_at(parent_fd, name):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    except FileNotFoundError:
        return _MISSING
    with os.fdopen(fd, 'r', encoding='utf-8') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise WorkspaceSessionResolutionError('unsafe session file')
        try:
            return json.load(stream)
        except (ValueError, UnicodeDecodeError):
            raise WorkspaceSessionResolutionError('invalid session file') from None


def _rename_without_replace(parent_fd, source, target):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is None:
        raise OSError(errno.ENOTSUP, 'atomic no-replace session publication unavailable')
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(parent_fd, os.fsencode(source), parent_fd, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def _write_json_at(parent_fd, name, payload, *, replace, jsonl=False, uid=None):
    temporary = '.session-create-' + secrets.token_hex(16)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent_fd)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            _grant_file(stream.fileno(), uid)
            json.dump(payload, stream, ensure_ascii=False, indent=None if jsonl else 2, sort_keys=True)
            if jsonl:
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        else:
            _rename_without_replace(parent_fd, temporary, name)
        os.fsync(parent_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=parent_fd)
        except FileNotFoundError:
            pass


def _projection_names(session_id, workspace_id, branch):
    prefix = workspace_id + ':'
    segment = session_id.removeprefix(prefix)
    pattern = r'session_[0-9a-f]{12}' if branch is None else r'branch_[0-9a-f]{24}'
    if not session_id.startswith(prefix) or not re.fullmatch(pattern, segment):
        raise WorkspaceSessionResolutionError('scoped projection authority unavailable')
    basename = segment if branch is None else 'session_' + segment
    if branch is None:
        return segment, basename, None
    source_id, root_id, message_id, sequence = branch
    if (not all(value.startswith(prefix) and re.fullmatch(r'(session_[0-9a-f]{12}|branch_[0-9a-f]{24})',
                value.removeprefix(prefix)) for value in (source_id, root_id))
            or source_id == session_id or not message_id or type(sequence) is not int or sequence < 1):
        raise WorkspaceSessionResolutionError('invalid scoped branch trajectory')
    parent = source_id.removeprefix(prefix)
    parent_basename = parent if parent.startswith('session_') else 'session_' + parent
    return segment, basename, _session_lineage_record(
        source_id, session_id, root_id, message_id, sequence,
        f'sessions/{parent}/logs/{parent_basename}.trajectory.jsonl',
    )


@contextmanager
def locked_development_projection(home: Path, *, session_id: str, workspace_id: str, exclusive_writer=False, branch=None):
    """Read an existing projection under descriptor-anchored index ownership."""
    root = Path(home)
    if root.name != workspace_id or (branch is not None and not exclusive_writer):
        raise PermissionError('scoped projection authority unavailable')
    root = _projection_root(root, exclusive_writer)
    segment, basename, trajectory = _projection_names(session_id, workspace_id, branch)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        uid = _projection_acl_uid(exclusive_writer)
        with ExitStack() as stack:
            parent = stack.enter_context(_open_platform_path(root.parent))
            workspace = os.open(root.name, flags, dir_fd=parent)
            stack.callback(os.close, workspace)
            _require_platform_directory(parent)
            _require_platform_directory(workspace)
            _same_child(parent, root.name, workspace)
            sessions = os.open('sessions', flags, dir_fd=workspace)
            stack.callback(os.close, sessions)
            _same_child(workspace, 'sessions', sessions)
            if exclusive_writer:
                _require_platform_directory(sessions)
            _grant_directory(sessions, uid)
            lock_fd = os.open('sessions.json.lock', os.O_RDWR | os.O_NOFOLLOW, dir_fd=sessions)
            stack.callback(os.close, lock_fd)
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode) or os.fstat(lock_fd).st_nlink != 1:
                raise PermissionError('unsafe session lock')
            _grant_file(lock_fd, uid)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
            _verify_index_lock(sessions, lock_fd)
            if exclusive_writer:
                _require_platform_file(sessions, 'sessions.json.lock')
                _require_platform_file(sessions, 'sessions.json')
            index = _read_json_at(sessions, 'sessions.json')
            session = os.open(segment, flags, dir_fd=sessions)
            stack.callback(os.close, session)
            _same_child(sessions, segment, session)
            if exclusive_writer:
                _require_platform_directory(session)
            _grant_directory(session, uid)
            logs = os.open('logs', flags, dir_fd=session)
            stack.callback(os.close, logs)
            _same_child(session, 'logs', logs)
            if exclusive_writer:
                _require_platform_directory(logs)
            _grant_directory(logs, uid)
            if exclusive_writer:
                _require_platform_file(logs, basename + '.json')
            payload = _read_json_at(logs, basename + '.json')
            def verify_chain():
                if trajectory is not None:
                    name = basename + '.trajectory.jsonl'
                    _require_platform_file(logs, name)
                    if _read_json_at(logs, name) != trajectory:
                        raise WorkspaceSessionResolutionError('scoped branch trajectory mismatch')
                if exclusive_writer:
                    for directory in (sessions, session, logs):
                        _require_platform_directory(directory)
                _verify_index_lock(sessions, lock_fd)
                _verify_platform_path(root.parent, parent)
                _require_platform_directory(parent)
                _require_platform_directory(workspace)
                _same_child(parent, root.name, workspace)
                _same_child(workspace, 'sessions', sessions)
                _same_child(sessions, segment, session)
                _same_child(session, 'logs', logs)
            verify_chain()
            if not isinstance(index, dict) or not isinstance(payload, dict):
                raise PermissionError('scoped projection unavailable')
            yield payload, index
            verify_chain()
            if (_read_json_at(sessions, 'sessions.json') != index
                    or _read_json_at(logs, basename + '.json') != payload):
                raise PermissionError('scoped projection changed')
            verify_chain()
            _grant_existing_file(sessions, 'sessions.json', uid, expected=index)
            _grant_existing_file(logs, basename + '.json', uid, expected=payload)
            verify_chain()
    except (OSError, WorkspaceSessionResolutionError):
        raise PermissionError('scoped projection filesystem unavailable') from None


def create_development_projection(home: Path, *, session_id: str, user_id: str,
                                  workspace_id: str, nonce: str, title: str | None,
                                  sandbox_key: str, exclusive_writer=False, branch=None) -> dict:
    """Install or retry a receipted projection without following directory links.

    The caller must hold current scope authority. Untrusted workspace-root
    parent ownership requires separate qualification.
    """
    root = Path(home)
    if (root.name != workspace_id or (branch is not None and not exclusive_writer)
            or not re.fullmatch(r'[0-9a-f]{64}', nonce) or not user_id or not sandbox_key):
        raise WorkspaceSessionResolutionError('scoped projection authority unavailable')
    root = _projection_root(root, exclusive_writer)
    segment, basename, trajectory = _projection_names(session_id, workspace_id, branch)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        uid = _projection_acl_uid(exclusive_writer)
        with ExitStack() as stack:
            parent = stack.enter_context(_open_platform_path(root.parent))
            _require_platform_directory(parent)
            if root != Path(home):
                workspace = _open_child_directory(parent, root.name)
            else:
                workspace = os.open(root.name, flags, dir_fd=parent)
            stack.callback(os.close, workspace)
            _require_platform_directory(workspace)
            _same_child(parent, root.name, workspace)
            sessions = _open_child_directory(workspace, 'sessions')
            stack.callback(os.close, sessions)
            _same_child(workspace, 'sessions', sessions)
            if exclusive_writer:
                _require_platform_directory(sessions)
            _grant_directory(sessions, uid)
            lock_fd = os.open('sessions.json.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=sessions)
            stack.callback(os.close, lock_fd)
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode) or os.fstat(lock_fd).st_nlink != 1:
                raise WorkspaceSessionResolutionError('unsafe session lock')
            _grant_file(lock_fd, uid)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
            _verify_index_lock(sessions, lock_fd)
            if exclusive_writer:
                _require_platform_file(sessions, 'sessions.json.lock')
                _require_platform_file(sessions, 'sessions.json')
            index = _read_json_at(sessions, 'sessions.json')
            if index is _MISSING:
                index = {}
            if not isinstance(index, dict):
                raise WorkspaceSessionResolutionError('invalid session index')
            session = _open_child_directory(sessions, segment)
            stack.callback(os.close, session)
            _same_child(sessions, segment, session)
            if exclusive_writer:
                _require_platform_directory(session)
            _grant_directory(session, uid)
            logs = _open_child_directory(session, 'logs')
            stack.callback(os.close, logs)
            _same_child(session, 'logs', logs)
            if exclusive_writer:
                _require_platform_directory(logs)
            _grant_directory(logs, uid)
            name = basename + '.json'
            if exclusive_writer:
                _require_platform_file(logs, name)
            payload = _read_json_at(logs, name)
            if payload is _MISSING:
                if session_id in index:
                    raise WorkspaceSessionResolutionError('unattributed index collision')
                candidate_names = {'session_' + session_id + '.json', 'session_' + _session_file_key(session_id) + '.json'}
                for legacy in os.listdir(sessions):
                    if legacy in candidate_names:
                        raise WorkspaceSessionResolutionError('unattributed legacy collision')
                    if legacy.startswith('session_') and legacy.endswith('.json'):
                        value = _read_json_at(sessions, legacy)
                        if isinstance(value, dict) and value.get('session_id') == session_id:
                            raise WorkspaceSessionResolutionError('unattributed legacy collision')
                now = _now_iso()
                payload = {'session_id': session_id, 'canonical_session_id': session_id,
                    'session_key': session_id, 'platform_session_key': session_id, 'title': title,
                    'display_name': title, 'source': 'api_server', 'platform': 'webchat',
                    'chat_id': session_id, 'thread_id': None, 'origin_user_id': user_id,
                    'workspace_id': workspace_id, 'workspace_owner_id': workspace_id,
                    'sandbox_key': sandbox_key, 'model': None, 'base_url': None,
                    'adapter_key': None, 'delivery_adapter_key': None, 'session_start': now,
                    'last_updated': now, 'updated_at': now, 'system_prompt': '', 'tools': [],
                    'message_count': 0, 'messages': [], 'development_projection_nonce': nonce}
                _same_child(sessions, segment, session)
                _same_child(session, 'logs', logs)
                _verify_index_lock(sessions, lock_fd)
                _write_json_at(logs, name, payload, replace=False, uid=uid)
            elif (not isinstance(payload, dict) or payload.get('session_id') != session_id
                  or payload.get('workspace_id') != workspace_id or payload.get('workspace_owner_id') != workspace_id
                  or payload.get('origin_user_id') != user_id or payload.get('development_projection_nonce') != nonce
                  or payload.get('sandbox_key') != sandbox_key or payload.get('title') != title):
                raise WorkspaceSessionResolutionError('scoped projection conflict')
            _grant_existing_file(logs, name, uid, expected=payload)
            if trajectory is not None:
                name = basename + '.trajectory.jsonl'
                _require_platform_file(logs, name)
                stored = _read_json_at(logs, name)
                if stored is _MISSING:
                    _verify_index_lock(sessions, lock_fd)
                    _write_json_at(logs, name, trajectory, replace=False, jsonl=True, uid=uid)
                elif stored != trajectory:
                    raise WorkspaceSessionResolutionError('scoped branch trajectory mismatch')
            entry = index.get(session_id)
            index[session_id] = _build_or_refresh_index_entry_for_session(
                session_id, payload, entry if isinstance(entry, dict) else {}, session_key=session_id)
            _same_child(workspace, 'sessions', sessions)
            _same_child(sessions, segment, session)
            _same_child(session, 'logs', logs)
            _verify_index_lock(sessions, lock_fd)
            _write_json_at(sessions, 'sessions.json', index, replace=True, uid=uid)
            _verify_index_lock(sessions, lock_fd)
            if exclusive_writer:
                for directory in (sessions, session, logs):
                    _require_platform_directory(directory)
            _verify_platform_path(root.parent, parent)
            _require_platform_directory(parent)
            _require_platform_directory(workspace)
            _same_child(parent, root.name, workspace)
            _same_child(workspace, 'sessions', sessions)
            _same_child(sessions, segment, session)
            _same_child(session, 'logs', logs)
            return payload
    except OSError:
        raise WorkspaceSessionResolutionError('scoped projection filesystem unavailable') from None
