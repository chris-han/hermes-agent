"""Personal mutable-file owner over the pinned FileX engine and canonical bindings."""
from __future__ import annotations

import asyncio
from hashlib import sha256
from hmac import compare_digest
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
import secrets
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

from fastapi import HTTPException
from services.filex_client import FilexClient, TOKEN_LABEL

_logger = logging.getLogger(__name__)

FILEX_VERSION = "0.61.1"
FILEX_COMMIT = "2964aba36586b32d142d8fa9edba37d9088541d0"
HOSTED_BACKING_ROOT = Path('/var/lib/filex/workspace-files')
BINDING_FIELDS = ('user_id','workspace_id','workspace_root','filex_user_id','remote_root','token','token_id')


@dataclass(frozen=True)
class FilexStorageConfig:
    backend: str = 'local'
    bucket: str = ''
    region: str = ''
    endpoint: str = ''
    prefix_root: str = 'ws'
    hosted_vfs: bool = False

    @classmethod
    def from_env(cls, env):
        backend = env.get('SEMANTIER_FILEX_STORAGE_BACKEND', 'local')
        hosted_vfs = env.get('SEMANTIER_FILEX_HOSTED_VFS') == '1'
        if backend == 'local':
            return cls(hosted_vfs=hosted_vfs)
        if backend != 'oss':
            raise ValueError('SEMANTIER_FILEX_STORAGE_BACKEND must be local or oss')
        bucket = env.get('SEMANTIER_FILEX_OSS_BUCKET', '')
        region = env.get('SEMANTIER_FILEX_OSS_REGION', '')
        endpoint = env.get('SEMANTIER_FILEX_OSS_ENDPOINT', '')
        prefix = env.get('SEMANTIER_FILEX_OSS_PREFIX_ROOT', 'ws')
        if (not re.fullmatch(r'[a-z0-9][a-z0-9-]{1,61}[a-z0-9]', bucket)
                or bucket == 'semantier-releases-cn'):
            raise ValueError('Dedicated private FileX OSS Workspace bucket required')
        if not re.fullmatch(r'cn-[a-z]+(?:-[a-z]+)*', region):
            raise ValueError('Explicit Alibaba OSS region required')
        if endpoint not in {f'https://s3.oss-{region}.aliyuncs.com',
                            f'https://s3.oss-{region}-internal.aliyuncs.com'}:
            raise ValueError('Matching HTTPS Alibaba OSS S3 endpoint required')
        if not re.fullmatch(r'[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*', prefix):
            raise ValueError('Non-root server-owned OSS prefix required')
        return cls(backend, bucket, region, endpoint, prefix, hosted_vfs=hosted_vfs)

    @classmethod
    def for_diagnostics(cls, env):
        diagnostic_env=dict(env)
        diagnostic_env['SEMANTIER_FILEX_STORAGE_BACKEND']=env.get(
            'SEMANTIER_FILEX_DIAGNOSTIC_STORAGE_BACKEND', 'local')
        diagnostic_env['SEMANTIER_FILEX_OSS_PREFIX_ROOT']=env.get(
            'SEMANTIER_FILEX_DIAGNOSTIC_OSS_PREFIX_ROOT', 'diagnostics')
        return cls.from_env(diagnostic_env)

    @staticmethod
    def hosted_backing_path(ctx):
        key = uuid5(NAMESPACE_URL, 'semantier-filex-workspace:'+ctx.workspace_id).hex
        return HOSTED_BACKING_ROOT / key

    @staticmethod
    def local_definition(ctx, *, hosted=False):
        folder = (FilexStorageConfig.hosted_backing_path(ctx) if hosted
                  else ctx.workspace_root.resolve()/'synced-files')
        if not hosted and folder.is_symlink():
            raise HTTPException(403, 'Sync root must not be a symbolic link')
        return {'driver':'local','config':{'path':str(folder),'follow_symlinks':False},
                'rbac_enabled':True,'sync_mode':'ondemand'}

    def definition(self, ctx):
        if self.backend == 'local':
            return self.local_definition(ctx, hosted=self.hosted_vfs)
        key = self.hosted_backing_path(ctx).name
        return {'driver':'s3','config':{'bucket':self.bucket,'region':self.region,
                    'endpoint':self.endpoint,'prefix':self.prefix_root+'/'+key,
                    'path_style':False,'disable_presign':True},
                'rbac_enabled':True,'sync_mode':'ondemand'}

    def validate_existing(self, storage, ctx):
        # A changed default never rewrites a retained storage. For S3, absent or
        # changed provider configuration refuses reconnect rather than remapping.
        if storage.driver == 'local':
            hosted = self.hosted_vfs and storage.config.get('path') == str(self.hosted_backing_path(ctx))
            expected = self.local_definition(ctx, hosted=hosted)
            if not hosted and not Path(expected['config']['path']).is_dir():
                raise HTTPException(409, 'Retained file sync root unavailable')
        else:
            expected = self.definition(ctx)
        if (storage.driver not in {'local','s3'} or storage.driver != expected['driver']
                or not storage.rbac_enabled or storage.sync_mode != 'ondemand'
                or any(storage.config.get(k) != v for k,v in expected['config'].items())
                or storage.config.get('skip_tls_verify', False)):
            raise HTTPException(409, 'File sync storage configuration changed')


class FilexDiagnosticDocuments:
    """Exact-byte private diagnostics through one dedicated FileX token/root."""
    def __init__(self,origin,token,root,admin):self.origin,self.token,self.root,self.admin=origin,token,root,admin

    def _transfer(self,client):
        from services.filex_binary_transfer import FilexBinaryTransfer
        return FilexBinaryTransfer(client,self.origin,self.token,self.root,native_engine=True)

    def write(self,path,content):
        import httpx
        with httpx.Client(timeout=25,trust_env=False) as client:self._transfer(client).import_bytes(path,content)

    def read(self,path):
        import httpx
        with httpx.Client(timeout=25,trust_env=False) as client:return self._transfer(client).read_bytes(path)

    def delete(self,path):
        import httpx
        with httpx.Client(timeout=25,trust_env=False) as client:
            existed=self._transfer(client).delete(path)
            listing=client.get(self.origin+'/api/files/manager/trash',headers={'Authorization':'Bearer '+self.token},params={'storage':'ws-diagnostics','limit':500})
            listing.raise_for_status()
            matches=[item for item in listing.json().get('items',[]) if item.get('path')==path]
            for item in matches:
                purge=client.delete(self.origin+'/api/admin/trash/'+str(item['id']),headers={'Authorization':'Bearer '+self.admin})
                if purge.status_code!=404:purge.raise_for_status()
            verify=client.get(self.origin+'/api/files/manager/trash',headers={'Authorization':'Bearer '+self.token},params={'storage':'ws-diagnostics','limit':500})
            verify.raise_for_status()
            if any(item.get('path')==path for item in verify.json().get('items',[])):
                raise RuntimeError('FileX recoverable diagnostic remains in trash')
            return existed


class FilexService:
    def __init__(self, *, origin, admin_email, admin_password, state=None, dsn=None, backend=None):
        url = urlsplit(origin)
        if (url.scheme != 'http' or url.hostname not in {'127.0.0.1','localhost','::1'}
                or url.path not in {'','/'} or url.username or url.password or url.query or url.fragment):
            raise ValueError('FileX control service must use a private loopback origin')
        self.storage_config = FilexStorageConfig.from_env(os.environ)
        self.diagnostic_storage_config = FilexStorageConfig.for_diagnostics(os.environ)
        backend = backend or os.environ.get('SEMANTIER_STORAGE_BACKEND')
        if backend is None:
            if os.environ.get('SEMANTIER_RUNTIME') == '1':
                raise ValueError('Explicit PostgreSQL backend required for managed FileX')
            backend = 'sqlite'
        if backend == 'postgresql':
            from storage.filex_bindings import BindingStore
            if not dsn:
                raise ValueError('Explicit canonical PostgreSQL connection required for hosted FileX')
            self.store = BindingStore(dsn)
        elif backend == 'sqlite':
            from storage.filex_bindings_sqlite import StandaloneBindingStore
            if state is None:
                raise ValueError('Explicit standalone FileX state required')
            self.store = StandaloneBindingStore(Path(state))
        else:
            raise ValueError('Unsupported FileX binding backend')
        self.origin = origin.rstrip('/')
        self.admin_email, self.admin_password = admin_email, admin_password
        self.client = FilexClient(self.origin)

    def call(self, *args, **kwargs):
        return self.client.call(*args, **kwargs)

    def admin(self):
        return self.client.login(self.admin_email, self.admin_password).get_secret_value()

    @staticmethod
    def _public(row):
        return {key:row[key] for key in BINDING_FIELDS}

    def binding(self, ctx):
        return self._public(self.store.get(ctx))

    def token_owner(self, token):
        return self.store.token_owner(token)

    def commit_generated_file(self, ctx, relative, content):
        """Publish exact generated bytes under the current canonical FileX owner."""
        import httpx
        from services.filex_binary_transfer import FilexBinaryTransfer

        with self.store.transaction(ctx) as connection:
            binding = self.store.get(ctx, connection)
            with httpx.Client(timeout=25, trust_env=False) as client:
                transfer = FilexBinaryTransfer(
                    client, self.origin, binding['token'], binding['remote_root'],
                    native_engine=True,
                )
                transfer.import_bytes(relative, content)
            return {'path': relative, 'sha256': sha256(content).hexdigest(), 'size': len(content)}

    def read_generated_file(self, ctx, relative):
        """Read an exact published path through the current canonical FileX binding."""
        import httpx
        from services.filex_binary_transfer import FilexBinaryTransfer

        with self.store.transaction(ctx) as connection:
            binding = self.store.get(ctx, connection)
            with httpx.Client(timeout=25, trust_env=False) as client:
                transfer = FilexBinaryTransfer(
                    client, self.origin, binding['token'], binding['remote_root'],
                    native_engine=True,
                )
                return transfer.read_bytes(relative)

    def diagnostic_documents(self):
        """Provision one service-owned namespace, separate from personal bindings."""
        name='ws-diagnostics';root=name+'://';admin=self.admin()
        existing=next((s for s in self.client.storages(admin) if s.name==name),None)
        config=self.diagnostic_storage_config
        if config.backend=='local':
            path=Path(os.environ.get('SEMANTIER_FILEX_DIAGNOSTIC_LOCAL_PATH','/app/workspaces/.semantier-diagnostics'))
            path.mkdir(mode=0o700,parents=True,exist_ok=True);path.chmod(0o700)
            if os.geteuid()==0:os.chown(path,int(os.environ.get('SEMANTIER_FILEX_UID','24002')),-1)
            definition={'driver':'local','config':{'path':str(path),'follow_symlinks':False},'rbac_enabled':True,'sync_mode':'ondemand'}
        else:
            definition={'driver':'s3','config':{'bucket':config.bucket,'region':config.region,
                'endpoint':config.endpoint,'prefix':config.prefix_root,
                'path_style':False,'disable_presign':True},'rbac_enabled':True,'sync_mode':'ondemand'}
        if existing is None:
            self.call('POST','/api/admin/storages/',token=admin,json={'name':name,**definition})
            existing=next((s for s in self.client.storages(admin) if s.name==name),None)
        if (existing is None or existing.driver!=definition['driver'] or not existing.rbac_enabled
                or existing.sync_mode!='ondemand' or any(existing.config.get(k)!=v for k,v in definition['config'].items())):
            raise HTTPException(409,'Diagnostic FileX storage configuration changed')
        email='diagnostics@semantier.invalid';password=secrets.token_urlsafe(32)
        user=next((u for u in self.client.users(admin) if u.email==email),None)
        if user is None:user=self.client.create_user(admin,email=email,password=password,display_name='diagnostics')
        else:self.call('PATCH','/api/admin/users/'+str(user.id),token=admin,json={'password':password})
        grants=self.client.permissions(admin,root)
        if not grants.direct:self.call('POST','/api/files/permissions',token=admin,json={'path':root,'user_id':user.id,'level':'editor'})
        session=self.client.login(email,password).get_secret_value()
        for old in self.client.tokens(session):
            if old.label==TOKEN_LABEL:self.call('DELETE','/api/tokens/'+str(old.id),token=session)
        token=self.client.mint_token(session,root).token.get_secret_value()
        return FilexDiagnosticDocuments(self.origin,token,root,admin)

    def provision(self, ctx):
        with self.store.transaction(ctx) as c:
            return self._provision(ctx, c)

    def renew_active_binding(self, ctx, incumbent_token):
        """Rotate one current root credential through the existing private FileX issuer."""
        with self.store.transaction(ctx) as connection:
            prior = self.store.get(ctx, connection)
            if (not isinstance(incumbent_token, str) or not incumbent_token.isascii()
                    or not compare_digest(prior['token'], incumbent_token)):
                raise HTTPException(403, 'Current File sync credential required')
            self._revoke_mount(ctx, prior)
            replacement = self._provision(ctx, connection, rotate_active=True)
        try:
            self._revoke_native(prior['token_id'])
        except HTTPException as error:
            # The canonical binding already blocks the old token at the public facade.
            _logger.warning('FileX predecessor cleanup deferred status=%s', error.status_code)
        return replacement

    def _revoke_native(self, token_id):
        try:
            self.call('DELETE', '/api/admin/ai-tokens/'+str(token_id), token=self.admin())
        except HTTPException as exc:
            if exc.status_code != 404:
                raise

    def _provision(self, ctx, c, *, rotate_active=False):
        prior = self.store.get(ctx, c, missing_ok=True, include_revoked=True)
        key = uuid5(NAMESPACE_URL, 'semantier-filex:'+ctx.user_id).hex
        storage = 'ws-'+key
        admin = self.admin()
        existing = next((s for s in self.client.storages(admin) if s.name == storage), None)
        user = next((u for u in self.client.users(admin) if u.email == key+'@semantier.invalid'), None)
        if user is not None and user.role != 'user':
            raise HTTPException(409, 'File sync provider role changed')
        if prior and (prior['remote_root'] != storage+'://' or existing is None
                      or user is None or prior['filex_user_id'] != user.id):
            raise HTTPException(409, 'File sync provider identity changed')
        if existing is not None:
            self.storage_config.validate_existing(existing, ctx)
        if existing is not None and user is None:
            raise HTTPException(409, 'File sync storage owner missing')
        if existing is not None:
            grants = self.client.permissions(admin, storage+'://')
            if (grants.path != storage+'://' or not grants.storage_rbac or grants.inherited
                    or len(grants.direct) != 1
                    or (grants.direct[0].storage_id, grants.direct[0].user_id,
                        grants.direct[0].group_id, grants.direct[0].path_prefix,
                        grants.direct[0].level, grants.direct[0].is_dir)
                        != (existing.id, user.id, 0, '', 'editor', True)):
                raise HTTPException(409, 'File sync storage permissions changed')
        if prior:
            if prior.get('status','ACTIVE') == 'ACTIVE':
                try:
                    self.client.index(prior['token'], prior['remote_root'])
                except HTTPException as exc:
                    if rotate_active or exc.status_code != 401:
                        raise
                else:
                    if not rotate_active:
                        return self._public(prior)
            if not rotate_active:
                # Explicit reconnect retires this generation before minting another.
                self._revoke_native(prior['token_id'])
        definition = self.storage_config.definition(ctx) if existing is None else None
        if definition and definition['driver'] == 'local' and not self.storage_config.hosted_vfs:
            folder = Path(definition['config']['path'])
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            folder.chmod(0o700)
        email, password = key+'@semantier.invalid', secrets.token_urlsafe(32)
        if user is None:
            user = self.client.create_user(admin, email=email, password=password, display_name=key)
        else:
            self.call('PATCH', '/api/admin/users/'+str(user.id), token=admin, json={'password':password})
        if existing is None:
            self.call('POST', '/api/admin/storages/', token=admin, json={'name':storage, **definition})
            created = next((s for s in self.client.storages(admin) if s.name == storage), None)
            if created is None:
                raise HTTPException(503, 'File sync storage unavailable')
            self.storage_config.validate_existing(created, ctx)
        remote = storage+'://'
        self.call('POST', '/api/files/permissions', token=admin, json={'path':remote,'user_id':user.id,'level':'editor'})
        session = self.client.login(email, password).get_secret_value()
        # This provider user is exclusively allocated to the canonical owner.
        # With no valid current binding, exact matching keys left by an earlier
        # lost mint/commit ACK are retired through FileX's own-user lifecycle.
        for old in self.client.tokens(session):
            if old.user_id != user.id:
                raise HTTPException(503, 'File sync token ownership inconsistent')
            if rotate_active and old.id == prior['token_id']:
                continue
            if old.label == TOKEN_LABEL and set(old.scopes.split(',')) == {'read','write','delete','root:'+remote}:
                try:
                    self.call('DELETE', '/api/tokens/'+str(old.id), token=session)
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
        issued = self.client.mint_token(session, remote)
        row = dict(user_id=ctx.user_id,workspace_id=ctx.workspace_id,workspace_root=str(ctx.workspace_root.resolve()),
                   filex_user_id=user.id,remote_root=remote,token=issued.token.get_secret_value(),token_id=issued.row.id)
        if rotate_active:
            self.client.index(row['token'], remote)
        self.store.put(ctx, row, c)
        return self._public(row)

    def revoke(self, ctx):
        # Commit ordinary-access revocation first. A lost provider ACK cannot
        # reopen the public transport; the retained row permits an exact retry.
        row = self.store.revoke(ctx)
        if row:
            try:
                self._revoke_native(row['token_id'])
            finally:
                self._revoke_mount(ctx, row)

    def _revoke_mount(self, ctx, row):
        if self.storage_config.hosted_vfs:
            from services.filex_mount_control import revoke_workspace_mount
            try:
                revoke_workspace_mount(ctx.user_id, row['token'])
            except (OSError, RuntimeError):
                raise HTTPException(503, 'File sync mount revocation unavailable') from None

    def remote_path(self, binding, relative):
        if (not isinstance(relative,str) or relative.startswith('/')
                or any(x in relative for x in ('\\','\x00',':'))
                or any(p in {'.','..'} for p in relative.split('/'))):
            raise HTTPException(422, 'Use a relative synced-file path')
        return binding['remote_root']+relative

    async def aclose(self):
        await self.client.aclose()


def configured_service(request):
    service = getattr(request.app.state, 'filex', None)
    if service is None:
        raise HTTPException(503, 'File Sync is unavailable')
    return service


async def start_filex(app):
    app.state.filex = None
    app.state.filex_mount_listener = None
    origin = os.environ.get('SEMANTIER_FILEX_ORIGIN')
    if not origin:
        return
    backend = os.environ.get('SEMANTIER_STORAGE_BACKEND')
    if backend != 'postgresql':
        raise ValueError('Managed File Sync requires explicit PostgreSQL authority')
    from storage.hosted_postgres import database_url

    service = await asyncio.to_thread(FilexService, origin=origin,
        admin_email=os.environ['SEMANTIER_FILEX_ADMIN_EMAIL'], admin_password=os.environ['SEMANTIER_FILEX_ADMIN_PASSWORD'],
        backend=backend, dsn=database_url())
    if service.storage_config.hosted_vfs:
        from services.filex_mount_control import listen
        try:
            app.state.filex_mount_listener = await listen(service)
        except BaseException:
            await service.aclose()
            raise
    app.state.filex = service


async def stop_filex(app):
    listener = getattr(app.state, 'filex_mount_listener', None)
    if listener is not None:
        listener.close()
        await listener.wait_closed()
    service = getattr(app.state, 'filex', None)
    app.state.filex = None
    if service is not None:
        await service.aclose()
