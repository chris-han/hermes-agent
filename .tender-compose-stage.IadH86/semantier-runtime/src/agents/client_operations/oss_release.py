"""Opt-in private Windows staging; no active-channel or filesystem authority fallback.

OSS V4 follows the provider's URL signing contract. Tokens/URLs never enter logs.
The publisher owns candidate admission; Runtime only signs admitted exact objects.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import base64
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from urllib.parse import quote, urlsplit

BUCKET = 'semantier-releases-cn'
HOST = 'assets.semantier.cn'
PREFIX = 'staging/windows-msix/'
ACCOUNT = '1775489628552482'
ROLES = {'upload': 'semantier-oss-staging-uploader', 'download': 'semantier-oss-staging-signer',
         'publish': 'semantier-oss-release-publisher'}


def now():
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Credentials:
    access_key_id: str = field(repr=False)
    secret: str = field(repr=False)
    token: str = field(repr=False)
    expiration: datetime

    def __post_init__(self):
        if (not self.access_key_id or not self.secret or not self.token or
                self.expiration.tzinfo is None or self.expiration <= now()+timedelta(seconds=30)):
            raise ValueError('Unexpired temporary STS credentials required')


def assume_role(kind):
    """Existing CLI federation/instance identity only; never creates AccessKeys."""
    role = ROLES[kind]
    result = subprocess.run(['aliyun', 'sts', 'AssumeRole', '--RoleArn',
        f'acs:ram::{ACCOUNT}:role/{role}', '--RoleSessionName', 'semantier-msix-staging',
        '--DurationSeconds', '3600', '--profile', ROLES['upload'] if kind == 'publish' else role], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('Scoped STS role unavailable')
    try:
        c = json.loads(result.stdout)['Credentials']
        return Credentials(c['AccessKeyId'], c['AccessKeySecret'], c['SecurityToken'],
                           datetime.fromisoformat(c['Expiration'].replace('Z', '+00:00')))
    except (KeyError, TypeError, ValueError):
        raise ValueError('Invalid STS credential response') from None


def validate_candidate(c):
    if (not isinstance(c, dict) or set(c) != {'schema','state','buildId','version','sha256','size','identity','publisher','key'} or c.get('schema') != 1 or c.get('state') != 'STAGING_VERIFIED' or
            not re.fullmatch(r'[a-f0-9]{32}', str(c.get('buildId', ''))) or
            not re.fullmatch(r'[a-f0-9]{64}', str(c.get('sha256', ''))) or
            not re.fullmatch(r'\d+\.\d+\.\d+\.\d+', str(c.get('version', ''))) or
            type(c.get('size')) is not int or not 0 < c['size'] <= 5*1024**3 or
            c.get('identity') != 'Semantier.Agent.Acceptance' or
            c.get('publisher') != 'CN=Semantier Technology, O=Semantier Technology' or
            c.get('key') != PREFIX+c['buildId']+'/SemantierAgent-'+c['sha256']+'.msix'):
        raise ValueError('Invalid immutable staging candidate')
    return c


def sign(credentials, method, key, headers, ttl=300):
    if not re.fullmatch(r'staging/windows-msix/[a-f0-9]{32}/SemantierAgent-[a-f0-9]{64}\.msix', key):
        raise ValueError('Staging object scope required')
    return _sign_object(credentials, method, key, headers, ttl)


def sign_release(credentials, method, key, headers, ttl=300):
    if not (re.fullmatch(r'releases/channel-builds/(?:[a-f0-9]{32}|(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3})/SemantierAgent\.msix', key)
            or key == 'releases/installers/semantier-setup-ch1.exe'):
        raise ValueError('Exact published release object scope required')
    return _sign_object(credentials, method, key, headers, ttl)


def _sign_object(credentials, method, key, headers, ttl):
    if method not in {'GET', 'PUT', 'HEAD'} or not 1 <= ttl <= 300:
        raise ValueError('Unsupported authorization')
    instant = now()
    if credentials.expiration <= instant+timedelta(seconds=ttl+30):
        raise ValueError('STS credentials expire before URL')
    stamp = instant.strftime('%Y%m%dT%H%M%SZ'); day = stamp[:8]
    scope = day+'/cn-beijing/oss/aliyun_v4_request'
    q = {'x-oss-signature-version':'OSS4-HMAC-SHA256',
         'x-oss-credential':credentials.access_key_id+'/'+scope, 'x-oss-date':stamp,
         'x-oss-expires':str(ttl), 'x-oss-additional-headers':'host',
         'x-oss-security-token':credentials.token}
    enc = lambda x: quote(x, safe='-_.~')
    query = '&'.join(enc(k)+'='+enc(v) for k,v in sorted(q.items()))
    canonical_headers = {'host':HOST, **{k.lower():v.strip() for k,v in headers.items()
                                       if k.lower().startswith('x-oss-') or k.lower() in {'content-type','content-md5'}}}
    canonical = method+'\n/'+BUCKET+'/'+key+'\n'+query+'\n'+''.join(
        k+':'+v+'\n' for k,v in sorted(canonical_headers.items()))+'\nhost\nUNSIGNED-PAYLOAD'
    to_sign = 'OSS4-HMAC-SHA256\n'+stamp+'\n'+scope+'\n'+hashlib.sha256(canonical.encode()).hexdigest()
    signing_key = ('aliyun_v4'+credentials.secret).encode()
    for part in (day, 'cn-beijing', 'oss', 'aliyun_v4_request'):
        signing_key = hmac.new(signing_key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(signing_key, to_sign.encode(), hashlib.sha256).hexdigest()
    return 'https://'+HOST+'/'+key+'?'+query+'&x-oss-signature='+signature


def issue_download(candidate, credentials):
    c = validate_candidate(candidate)
    headers = {'x-oss-range-behavior':'standard'}
    return {**c, 'url':sign(credentials, 'GET', c['key'], headers), 'headers':headers,
            'expiresAt':(now()+timedelta(seconds=300)).isoformat()}


class Objects:
    def __init__(self, credentials):
        self.credentials = credentials

    def signed_url(self, method, key, headers):
        return sign(self.credentials, method, key, headers)

    def request(self, method, key, headers, body=None):
        url = urlsplit(self.signed_url(method, key, headers))
        conn = http.client.HTTPSConnection(HOST, timeout=60, blocksize=1024*1024)
        try:
            conn.request(method, url.path+'?'+url.query, body=body, headers=headers)
            return conn, conn.getresponse()
        except Exception:
            conn.close()
            raise ValueError('OSS transport failed') from None

    def put_once(self, key, path, digest, content_type='application/msix', *, expected_previous_sha256=None):
        # Stable Setup is replaced only by the serialized publisher, never MSIX.
        if expected_previous_sha256 is not None and (key != 'releases/installers/semantier-setup-ch1.exe'
                or not re.fullmatch(r'[a-f0-9]{64}', expected_previous_sha256)):
            raise ValueError('Exact previous Setup hash required')
        replacement = False
        if key == 'releases/installers/semantier-setup-ch1.exe' and not 0 < path.stat().st_size <= 2097152:
            raise ValueError('Public Setup must fit the small EXE limit')
        conn, response = self.request('HEAD', key, {})
        try:
            if response.status == 200:
                if response.getheader('Content-Length') == str(path.stat().st_size) and response.getheader('x-oss-meta-sha256') == digest:
                    return
                if expected_previous_sha256 is None or response.getheader('x-oss-meta-sha256') != expected_previous_sha256:
                    raise ValueError('Existing object identity collision')
                replacement = True
            elif expected_previous_sha256 is not None:
                raise ValueError('Expected previous Setup is missing')
            if not replacement and response.status != 404:
                raise ValueError('OSS staging object preflight refused')
        finally:
            response.close(); conn.close()
        headers = {'x-oss-forbid-overwrite':'false' if replacement else 'true',
                   'x-oss-meta-sha256':digest, 'Content-Type':content_type,
                   'Content-Length':str(path.stat().st_size)}
        if key == 'releases/installers/semantier-setup-ch1.exe':
            headers['Content-Type'] = 'application/octet-stream'
            headers['Content-Disposition'] = 'attachment; filename="semantier-setup-ch1.exe"'
            headers['Cache-Control'] = 'no-cache'
        with path.open('rb') as stream:
            # MD5 is the provider's transfer checksum; SHA256 remains artifact authority.
            md5 = hashlib.md5(usedforsecurity=False); sha256 = hashlib.sha256()
            while data := stream.read(1024*1024):
                md5.update(data); sha256.update(data)
            if sha256.hexdigest() != digest:
                raise ValueError('Upload source SHA256 changed')
            headers['Content-MD5'] = base64.b64encode(md5.digest()).decode()
            stream.seek(0)
            conn, response = self.request('PUT', key, headers, stream)
            try:
                # 409 is only idempotent after complete byte readback below.
                if response.status not in {200, 409}:
                    raise ValueError('OSS immutable upload refused')
            finally:
                response.close(); conn.close()

    def head_identity(self, key, digest, size):
        conn, response = self.request('HEAD', key, {})
        try:
            if (response.status != 200 or response.getheader('Content-Length') != str(size)
                    or response.getheader('x-oss-meta-sha256') != digest
                    or response.getheader('Content-Encoding')):
                raise ValueError('OSS staged object identity mismatch')
        finally:
            response.close(); conn.close()

    def verify(self, key, digest, size):
        conn, response = self.request('GET', key, {'x-oss-range-behavior':'standard', 'Accept-Encoding':'identity'})
        try:
            if response.status != 200 or response.getheader('Content-Length') != str(size) or response.getheader('Content-Encoding'):
                raise ValueError('OSS readback shape mismatch')
            h = hashlib.sha256(); count = 0
            while data := response.read(1024*1024):
                count += len(data); h.update(data)
            if count != size or h.hexdigest() != digest:
                raise ValueError('OSS readback integrity mismatch')
        finally:
            response.close(); conn.close()


class ReleaseObjects(Objects):
    # Only the publisher operator constructs this adapter; Runtime grants stay private.
    def signed_url(self, method, key, headers):
        return sign_release(self.credentials, method, key, headers)

    def copy_once(self, source, key, digest, size):
        build = re.fullmatch(r'releases/channel-builds/([a-f0-9]{32})/SemantierAgent\.msix', key)
        if (not build or type(size) is not int or not 0 < size <= 5*1024**3
                or not re.fullmatch(r'[a-f0-9]{64}', digest)
                or source != PREFIX+build[1]+'/SemantierAgent-'+digest+'.msix'):
            raise ValueError('Copy source must be the exact digest-bound private package')
        conn, response = self.request('HEAD', key, {})
        try:
            if response.status == 200:
                if response.getheader('Content-Length') != str(size) or response.getheader('x-oss-meta-sha256') != digest:
                    raise ValueError('Published object identity collision')
                return
            if response.status != 404:
                raise ValueError('Published object preflight refused')
        finally:
            response.close(); conn.close()
        headers = {'x-oss-copy-source': '/'+BUCKET+'/'+source,
                   'x-oss-forbid-overwrite': 'true', 'x-oss-metadata-directive': 'COPY',
                   'Content-Length': '0'}
        conn, response = self.request('PUT', key, headers)
        try:
            if response.status not in {200, 409}:
                raise ValueError('OSS immutable server-side promotion refused')
            if response.status == 200:
                receipt = response.read(65537)
                if len(receipt) > 65536 or ET.fromstring(receipt).tag.rsplit('}', 1)[-1] != 'CopyObjectResult':
                    raise ValueError('OSS copy completion receipt invalid')
        finally:
            response.close(); conn.close()


def stage_release_bytes(package, artifact, staging, published):
    # A staged byte object is neither an admitted Runtime release nor an active head.
    package = Path(package)
    if (set(artifact) != {'buildId', 'key', 'sha256', 'size'}
            or not re.fullmatch(r'(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}', str(artifact.get('buildId', '')))
            or not re.fullmatch(r'[a-f0-9]{64}', str(artifact.get('sha256', '')))
            or type(artifact.get('size')) is not int or not 0 < artifact['size'] <= 5*1024**3
            or artifact['key'] != 'releases/channel-builds/'+artifact['buildId']+'/SemantierAgent.msix'):
        raise ValueError('Invalid release byte descriptor')
    if any(int(part) > 65535 for part in artifact['buildId'].split('.')):
        raise ValueError('Release version exceeds Windows range')
    if package.is_symlink() or not package.is_file() or package.stat().st_size != artifact['size']:
        raise ValueError('Signed source file changed')
    with package.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != artifact['sha256']:
            raise ValueError('Signed source SHA256 changed')
    # The publisher writes the immutable final key directly. The retained
    # adapter argument keeps existing callers compatible; no private object IO.
    published.put_once(artifact['key'], package, artifact['sha256'])
    published.head_identity(artifact['key'], artifact['sha256'], artifact['size'])
    return {**artifact, 'storagePolicy': 'DIRECT_PUBLISH', 'state': 'OSS_BYTES_STAGED_NOT_ACTIVE',
            'fullDownloadVerification': 'PENDING'}


def stage(package, candidate, output, objects):
    """Commit-last local operator output; candidate is not runtime authority."""
    c = validate_candidate(candidate); package = Path(package); output = Path(output)
    with package.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if package.is_symlink() or digest != c['sha256'] or package.stat().st_size != c['size']:
        raise ValueError('Signed package changed')
    encoded = (json.dumps(c, sort_keys=True, separators=(',', ':'))+'\n').encode()
    if output.exists() and output.read_bytes() != encoded:
        raise ValueError('Candidate metadata collision')
    objects.put_once(c['key'], package, digest)
    objects.verify(c['key'], digest, c['size'])
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.oss-candidate-', dir=output.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(temporary, output)  # Atomic commit, with no replacement of another writer.
        except FileExistsError:
            if output.read_bytes() != encoded:
                raise ValueError('Candidate metadata collision') from None
    finally:
        os.unlink(temporary)
    return c


def candidate_from_manifest(manifest):
    request = manifest['request']
    rows = [p for p in manifest['packages'] if p['platform']=='win32' and p['arch']=='x64' and p['variant']=='bundled']
    if len(rows) != 1:
        raise ValueError('One Windows package required')
    row = rows[0]; artifact = row['artifact']
    return validate_candidate({'schema':1, 'state':'STAGING_VERIFIED', 'buildId':request['buildId'],
        'version':row['version'], 'identity':row['identity'], 'publisher':row['publisher'],
        'sha256':artifact['sha256'], 'size':artifact['size'],
        'key':PREFIX+request['buildId']+'/SemantierAgent-'+artifact['sha256']+'.msix'})


class StagingDownloads:
    """Existing admitted releases + append-only audit own staging admission.

    No host JSON, caller URL, active channel write, or implicit grant is accepted.
    """
    def __init__(self, store, channel, credentials=assume_role):
        self.store, self.channel, self.credentials = store, channel, credentials

    def candidate(self, connection, release_id):
        from client_operations.artifact_io import OperationError
        row = connection.execute('SELECT body,qualification FROM releases WHERE release_id=%s', (release_id,)).fetchone()
        if not row or row['qualification'] != 'verified':
            raise OperationError(404, 'release_unavailable')
        manifest = row['body']['manifest']
        if manifest['request']['channel'] != self.channel:
            raise OperationError(403, 'channel_scope_denied')
        return candidate_from_manifest(manifest)

    def admit(self, release_id, actor, staging_candidate=None):
        # Explicit operator nomination is PRIVATE_STAGING_ONLY, never a qualified
        # production release. Reuse the existing audit owner instead of inventing
        # a channel or falsely admitting a staged artifact as release VERIFIED.
        if staging_candidate is None:
            with self.store.connection() as connection:
                candidate = self.candidate(connection, release_id)
        else:
            candidate = validate_candidate(staging_candidate)
            if candidate['buildId'] != release_id:
                raise ValueError('Staging build identity mismatch')
        from client_operations.artifact_io import OperationError
        with self.store.connection() as connection:
            old = connection.execute("SELECT body FROM audit WHERE action='oss_staging_verified' AND object_id=%s ORDER BY created_at DESC LIMIT 1", (release_id,)).fetchone()
            if old and old['body'] != {'candidate':candidate, 'channel':self.channel, 'scope':'PRIVATE_STAGING_ONLY'}:
                raise OperationError(409, 'oss_staging_identity_collision')
        Objects(self.credentials('download')).verify(candidate['key'], candidate['sha256'], candidate['size'])
        with self.store.connection() as connection:
            connection.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (self.store.schema+':oss-staging:'+release_id,))
            previous = connection.execute("SELECT body FROM audit WHERE action='oss_staging_verified' AND object_id=%s ORDER BY created_at DESC LIMIT 1", (release_id,)).fetchone()
            record = {'candidate':candidate, 'channel':self.channel, 'scope':'PRIVATE_STAGING_ONLY'}
            if previous:
                if previous['body'] != record:
                    raise OperationError(409, 'oss_staging_identity_collision')
                return candidate
            self.store.audit(connection, actor, 'oss_staging_verified', release_id, record)
        return candidate

    def issue(self, release_id):
        from client_operations.artifact_io import OperationError
        with self.store.connection() as connection:
            row = connection.execute("SELECT body FROM audit WHERE action='oss_staging_verified' AND object_id=%s ORDER BY created_at DESC LIMIT 1", (release_id,)).fetchone()
            if not row:
                raise OperationError(409, 'oss_staging_not_verified')
            record = row['body']
            if record['channel'] != self.channel or record['scope'] != 'PRIVATE_STAGING_ONLY':
                raise OperationError(403, 'channel_scope_denied')
            candidate = validate_candidate(record['candidate'])
            if candidate['buildId'] != release_id:
                raise OperationError(409, 'staging_identity_mismatch')
        return issue_download(candidate, self.credentials('download'))
