"""Typed, worker-owned transport for FileX2964aba / v0.61.1.

Listing fields follow backend/internal/api/openapi.json (FileNode/Listing).
Admin projections follow internal/model/{user,storage}.go; token shape follows
internal/api/handlers/tokens_self.go. Only fields this adapter uses are retained.
"""
import asyncio
from dataclasses import dataclass
import os
import re
from typing import Literal
from urllib.parse import urlsplit

import anyio
import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, SecretStr, TypeAdapter, ValidationError

MAX_CONTROL = 32 * 1024 * 1024
TOKEN_LABEL = 'Semantier personal mutable sync'


class FilexDTO(BaseModel):
    model_config = ConfigDict(strict=True)


class Login(FilexDTO):
    token: SecretStr = Field(min_length=1)


class User(FilexDTO):
    id: PositiveInt
    email: str
    role: str


class Storage(FilexDTO):
    id: PositiveInt
    name: str
    driver: str
    sync_mode: str
    config: dict = Field(repr=False)
    rbac_enabled: bool


class Grant(FilexDTO):
    storage_id: PositiveInt
    user_id: int = 0
    group_id: int = 0
    path_prefix: str
    level: str
    is_dir: bool


class Permissions(FilexDTO):
    path: str
    storage_rbac: bool
    direct: list[Grant]
    inherited: list[Grant]


class TokenRow(FilexDTO):
    id: PositiveInt


class Token(FilexDTO):
    token: SecretStr = Field(min_length=1)
    row: TokenRow


class OwnedToken(TokenRow):
    user_id: PositiveInt
    label: str
    scopes: str


class Tokens(FilexDTO):
    tokens: list[OwnedToken]


class FileNode(FilexDTO):
    path: str
    basename: str
    type: Literal['file', 'dir']
    size: int = Field(default=0, ge=0)
    last_modified: int = 0


class Listing(FilexDTO):
    files: list[FileNode]


@dataclass(eq=False)
class Download:
    response: httpx.Response
    length: int | None


class FilexClient:
    def __init__(self, origin, *, sync_transport=None, async_transport=None):
        url = urlsplit(origin)
        if (url.scheme != 'http' or url.hostname not in {'127.0.0.1', 'localhost', '::1'}
                or url.path not in {'', '/'} or url.username or url.password or url.query or url.fragment):
            raise ValueError('FileX must use its private loopback origin')
        self.origin, self.pid, self.closed = origin.rstrip('/'), os.getpid(), False
        options = dict(base_url=self.origin, timeout=httpx.Timeout(30, connect=5, pool=5),
                       follow_redirects=False, trust_env=False, headers={'Accept-Encoding':'identity'},
                       limits=httpx.Limits(max_connections=8, max_keepalive_connections=8, keepalive_expiry=30))
        self._sync = httpx.Client(**options, transport=sync_transport)
        self._async = httpx.AsyncClient(**options, transport=async_transport)
        self._downloads = set()

    def _request(self, client, method, endpoint, *, token=None, transport_headers=None, **kwargs):
        if self.closed or self.pid != os.getpid():
            raise HTTPException(503, 'File sync worker transport unavailable')
        if not re.fullmatch(r'/api/[A-Za-z0-9/_-]+', endpoint):
            raise ValueError('Private FileX API path required')
        headers = {k:v for k,v in (transport_headers or {}).items()
                   if k.lower() in {'range','content-type','content-range','x-filex-upload-offset'}}
        if token:
            headers['Authorization'] = 'Bearer '+token
        request = client.build_request(method, endpoint, headers=headers, **kwargs)
        # HTTPX retains response cookies in a pool. FileX authority is always
        # the request's explicit bearer, including after an admin/user login.
        request.headers.pop('cookie', None)
        return request

    @staticmethod
    def _status(response):
        if response.status_code >= 400:
            raise HTTPException(response.status_code if response.status_code in {401,403,404,409,413,422} else 503,
                                'File sync request failed')

    def call(self, method, endpoint, *, token=None, transport_headers=None, **kwargs):
        request = self._request(self._sync, method, endpoint, token=token, transport_headers=transport_headers, **kwargs)
        try:
            response = self._sync.send(request, stream=True)
            try:
                self._status(response)
                body = bytearray()
                for chunk in response.iter_bytes():
                    if len(body)+len(chunk) > MAX_CONTROL:
                        raise HTTPException(413, 'File sync control response exceeds 32 MiB')
                    body.extend(chunk)
                headers = {k:v for k,v in response.headers.items()
                           if k.lower() not in {'content-encoding','content-length','transfer-encoding'}}
                return httpx.Response(response.status_code, headers=headers, content=bytes(body), request=request)
            finally:
                response.close()
        except httpx.HTTPError:
            raise HTTPException(503, 'File sync service unavailable') from None

    def _json(self, shape, method, endpoint, **kwargs):
        response = self.call(method, endpoint, **kwargs)
        try:
            return TypeAdapter(shape).validate_python(response.json())
        except (ValueError, ValidationError):
            raise HTTPException(503, 'Invalid file sync service response') from None

    def login(self, email, password):
        return self._json(Login, 'POST', '/api/auth/login', json={'email':email,'password':password}).token

    def users(self, admin):
        return self._json(list[User], 'GET', '/api/admin/users', token=admin)

    def create_user(self, admin, *, email, password, display_name):
        return self._json(User, 'POST', '/api/admin/users', token=admin,
                          json={'email':email,'password':password,'display_name':display_name,'role':'user'})

    def storages(self, admin):
        return self._json(list[Storage], 'GET', '/api/admin/storages/', token=admin)

    def permissions(self, admin, remote):
        return self._json(Permissions, 'GET', '/api/files/permissions', token=admin, params={'path':remote})

    def mint_token(self, session, remote):
        return self._json(Token, 'POST', '/api/tokens', token=session,
                          json={'label':TOKEN_LABEL,'scopes':'read,write,delete,root:'+remote,'expires_in_days':30})

    def tokens(self, session):
        return self._json(Tokens, 'GET', '/api/tokens', token=session).tokens

    def index(self, token, path):
        return self._json(Listing, 'GET', '/api/files/manager', token=token, params={'action':'index','path':path})

    async def open_download(self, token, params, headers):
        value = headers.get('Range', headers.get('range'))
        if value and not re.fullmatch(r'bytes=(?:[0-9]+-[0-9]*|-[1-9][0-9]*)', value):
            raise HTTPException(416, 'One byte range required')
        request = self._request(self._async, 'GET', '/api/files/manager', token=token,
                                transport_headers=headers, params=params)
        try:
            response = await self._async.send(request, stream=True)
        except httpx.HTTPError:
            raise HTTPException(503, 'File sync service unavailable') from None
        handle = Download(response, None)
        self._downloads.add(handle)
        try:
            if response.status_code not in {200,206}:
                raise HTTPException(response.status_code if response.status_code in {401,403,404,416} else 503,
                                    'File sync download unavailable')
            if response.headers.get('content-encoding', 'identity') != 'identity':
                raise HTTPException(503, 'Encoded file sync range refused')
            length = response.headers.get('content-length')
            if length is not None:
                if not length.isdecimal():
                    raise HTTPException(503, 'Invalid file sync download bounds')
                handle.length = int(length)
            if response.status_code == 206:
                match = re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)', response.headers.get('content-range', ''))
                if not match:
                    raise HTTPException(503, 'Invalid file sync range')
                start, end, total = map(int, match.groups())
                if not 0 <= start <= end < total or (handle.length is not None and handle.length != end-start+1):
                    raise HTTPException(503, 'Invalid file sync range')
                if not value and (start != 0 or end != total-1):
                    raise HTTPException(503, 'Incomplete file sync response without a requested range')
                if value:
                    bounds = value.removeprefix('bytes=')
                    if bounds.startswith('-'):
                        expected_start, expected_end = max(0,total-int(bounds[1:])), total-1
                    else:
                        first, last = bounds.split('-',1)
                        expected_start = int(first)
                        expected_end = min(int(last),total-1) if last else total-1
                    if (start,end) != (expected_start,expected_end):
                        raise HTTPException(503, 'File sync response differs from requested range')
                handle.length = end-start+1
            return handle
        except BaseException:
            await self.close_download(handle)
            raise

    async def close_download(self, handle):
        with anyio.CancelScope(shield=True):
            try:
                await handle.response.aclose()
            finally:
                self._downloads.discard(handle)

    async def aclose(self):
        if self.closed:
            return
        self.closed = True
        for handle in tuple(self._downloads):
            await self.close_download(handle)
        await self._async.aclose()
        await asyncio.to_thread(self._sync.close)
