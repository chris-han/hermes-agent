"""Bounded project-relative reads in the Runtime filesystem owner.

Workspace BFF cannot traverse a private Runtime owner directory. Never grant it
filesystem permissions; this adapter is invoked only after native project authorization.
"""
import errno
import os
import re
import stat
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

# Match the Workspace material guard, including its runtime-private files.
_PRIVATE_DIRS = frozenset(''' .git .ssh .aws .azure .config .gnupg .semantier .hermes-workspace
 .semantier-retirement mcp-tokens pairing backups home cache cron hooks audio_cache image_cache
 state swarm platforms sandboxes workspaces '''.split())
_PRIVATE_FILES = frozenset('''auth.json auth.lock credentials credentials.json config.yaml
 .anthropic_oauth.json .git-credentials .npmrc .pypirc google_token.json google_oauth_pending.json
 google_oauth.json webhook_subscriptions.json bws_cache.json bws_cache.enc.json gateway_state.json
 .skills_prompt_snapshot.json feishu_bot_config.json id_rsa id_ed25519 id_ecdsa'''.split())
_DB = re.compile(r'^(?:(?:eos|kanban|state|hermes|auth|sessions|projects|memory_store|ontology_build)\.db|ontology-builds\.sqlite)(?:[.-].*)?$', re.I)
_IGNORED = frozenset('node_modules .git .next .turbo .cache __pycache__ .venv dist .DS_Store'.split())
MAX_BYTES = 12 * 1024 * 1024


def _deny():
    raise HTTPException(403, 'PROJECT_FILE_UNAVAILABLE')


def _parts(locator, *, allow_root=False):
    if locator == '' and allow_root:
        return []
    parts = locator.split('/')
    for part in parts:
        name = part.lower()
        if (not part or (os.name == "nt" and os.path.isreserved(part)) or part in {'.','..'} or '\\' in part or ':' in part or '*' in part
            or any(ord(c) < 32 for c in part) or name in _PRIVATE_DIRS or name in _PRIVATE_FILES
            or name in {'.env','.envrc'} or name.startswith('.env.') or name.endswith('.lock') or _DB.fullmatch(name)):
            _deny()
    return parts


def _fingerprint(info):
    return (info.st_dev,info.st_ino,info.st_mode,info.st_nlink,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


@contextmanager
def _windows_descriptor(workspace, parts, *, directory):
    from storage.governed_file_io import open_windows_entry, pinned_windows_directory

    parents = parts if directory else parts[:-1]
    with pinned_windows_directory(Path(workspace), parents) as (parent, path):
        if directory:
            yield parent
            return
        fd = open_windows_entry(path / parts[-1], directory=False)
        try:
            if os.fstat(fd).st_nlink != 1:
                _deny()
            yield fd
        finally:
            os.close(fd)


@contextmanager
def _descriptor(workspace, parts, *, directory=False):
    if not os.path.isabs(workspace) or os.path.realpath(workspace) != str(workspace) or str(workspace)=='/':
        _deny()
    fd=None
    try:
        if os.name == "nt":
            with _windows_descriptor(workspace, parts, directory=directory) as current:
                yield current
            return
        flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC
        fd=os.open(workspace,flags|os.O_DIRECTORY)
        for index,part in enumerate(parts):
            is_dir=directory or index < len(parts)-1
            prior=os.stat(part,dir_fd=fd,follow_symlinks=False)
            if is_dir and not stat.S_ISDIR(prior.st_mode): _deny()
            if not is_dir and (not stat.S_ISREG(prior.st_mode) or prior.st_nlink!=1): _deny()
            child=os.open(part,flags|(os.O_DIRECTORY if is_dir else os.O_NONBLOCK),dir_fd=fd)
            os.close(fd); fd=child
            if _fingerprint(os.fstat(fd)) != _fingerprint(prior):
                raise HTTPException(409,'PROJECT_FILE_CHANGED')
        info=os.fstat(fd)
        if directory:
            if not stat.S_ISDIR(info.st_mode): _deny()
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            _deny()
        yield fd
    except FileNotFoundError:
        raise HTTPException(404,'PROJECT_FILE_UNAVAILABLE') from None
    except OSError:
        _deny()
    finally:
        if fd is not None: os.close(fd)


def _verify_path(workspace,parts,fd,initial,*,directory=False):
    if _fingerprint(os.fstat(fd)) != _fingerprint(initial):
        raise HTTPException(409,'PROJECT_FILE_CHANGED')
    with _descriptor(workspace,parts,directory=directory) as current:
        if _fingerprint(os.fstat(current)) != _fingerprint(initial):
            raise HTTPException(409,'PROJECT_FILE_CHANGED')


def read_file(workspace,relative_root,locator):
    parts=_parts(relative_root)+_parts(locator)
    with _descriptor(workspace,parts) as fd:
        initial=os.fstat(fd)
        if initial.st_size > MAX_BYTES: raise HTTPException(413,'PROJECT_FILE_TOO_LARGE')
        chunks=[]; count=0
        while count <= initial.st_size:
            block=os.read(fd,min(65536,initial.st_size+1-count))
            if not block: break
            chunks.append(block); count+=len(block)
        if count != initial.st_size: raise HTTPException(409,'PROJECT_FILE_CHANGED')
        _verify_path(workspace,parts,fd,initial)
        return b''.join(chunks)


def list_files(workspace,relative_root,locator,depth,limit):
    return _list_directory(workspace,_parts(relative_root),_parts(locator,allow_root=True),depth,limit)


def list_workspace_entries(workspace,locator,depth,limit):
    # Only metadata for the already-authorized active workspace. Existing glob
    # listing is one directory pattern, never a recursive arbitrary traversal.
    if '*' in locator:
        if locator.startswith('/'):
            _deny()
        directory,sep,pattern=locator.rpartition('/')
        if not sep: pattern=locator
        selected=_parts(directory,allow_root=True)
        if (not pattern or '\\' in pattern or ':' in pattern or any(ord(c)<32 for c in pattern)):
            _deny()
        expression=re.compile('^'+re.escape(pattern).replace(r'\*','.*')+'$')
        entries=_list_directory(workspace,[],selected,0,limit)
        return directory,[{k:v for k,v in entry.items() if k!='children'} for entry in entries if expression.fullmatch(entry['name'])]
    selected=_parts(locator,allow_root=True)
    return locator,_list_directory(workspace,[],selected,depth,limit)


def _list_directory(workspace,root_parts,selected,depth,limit):
    remaining=limit
    visited=0
    def scan(parts, visible, level):
        nonlocal remaining,visited
        with _descriptor(workspace,parts,directory=True) as fd:
            initial=os.fstat(fd); out=[]
            # Windows scandir accepts a path only. The whole chain stays
            # pinned while enumerating. Fetch link counts from the file itself.
            location = os.path.join(workspace, *parts) if os.name == "nt" else fd
            with os.scandir(location) as entries:
                for entry in entries:
                    if remaining <= 0 or visited >= 20_000: break
                    visited+=1
                    if entry.name in _IGNORED: continue
                    try:
                        _parts(entry.name)
                        if os.name == "nt":
                            info = os.stat(entry.path, follow_symlinks=False)
                            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                                continue
                        else:
                            info=entry.stat(follow_symlinks=False)
                    except (HTTPException,OSError): continue
                    is_dir=stat.S_ISDIR(info.st_mode)
                    if not is_dir and (not stat.S_ISREG(info.st_mode) or info.st_nlink!=1): continue
                    relative=visible+[entry.name]
                    result={'name':entry.name,'path':'/'.join(relative),'type':'folder' if is_dir else 'file',
                            'size':info.st_size,'modifiedAt':datetime.fromtimestamp(info.st_mtime,tz=timezone.utc).isoformat()}
                    remaining-=1
                    if is_dir:
                        try:
                            result['children']=scan(parts+[entry.name],relative,level+1) if level < depth else []
                        except HTTPException as error:
                            if error.status_code in {403,404}: continue
                            raise
                    out.append(result)
            _verify_path(workspace,parts,fd,initial,directory=True)
            return sorted(out,key=lambda e:(e['type']!='folder',e['name']))
    return scan(root_parts+selected,selected,0)


def _directory_identity(fd):
    info=os.fstat(fd)
    return info.st_dev,info.st_ino


def mutate_empty_folder(workspace,locator,action):
    """One directory entry under the current authorized owner, never recursive.

    The caller holds the existing native scoped writer lease and checks all
    associated project roots. The parent stays open for the entire operation.
    """
    parts=_parts(locator)
    if action not in {'mkdir','rmdir'}: _deny()
    parent_parts,name=parts[:-1],parts[-1]
    with _descriptor(workspace,parent_parts,directory=True) as parent:
        initial=os.fstat(parent)
        _verify_path(workspace,parent_parts,parent,initial,directory=True)
        # Win32 does not expose dir_fd. The pinned parent chain
        # above keeps this path fixed for one ordinary directory operation.
        target = os.path.join(workspace, *parts) if os.name == "nt" else name
        parent_fd = None if os.name == "nt" else parent
        created=False
        try:
            if action=='mkdir':
                try:
                    os.mkdir(target,mode=0o700,dir_fd=parent_fd)
                    created=True
                except FileExistsError:
                    # Retain idempotent mkdir semantics for an existing ordinary directory.
                    pass
            info=os.stat(target,dir_fd=parent_fd,follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode): _deny()
            with _descriptor(workspace,parts,directory=True) as child:
                if _directory_identity(child)!=(info.st_dev,info.st_ino):
                    raise HTTPException(409,'WORKSPACE_FOLDER_CHANGED')
            if action == "rmdir":
                # The kernel atomically refuses a nonempty directory; no recursive deletion.
                os.rmdir(target,dir_fd=parent_fd)
            with _descriptor(workspace,parent_parts,directory=True) as current:
                if _directory_identity(parent)!=_directory_identity(current):
                    raise HTTPException(409,'WORKSPACE_FOLDER_CHANGED')
            return created
        except OSError as error:
            if error.errno in {errno.ENOTEMPTY,errno.EEXIST,errno.EBUSY}:
                raise HTTPException(409,'WORKSPACE_FOLDER_NOT_EMPTY_OR_CHANGED') from None
            raise
