"""Native HTTP receipt capture, loaded only by the private source Proxy service."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import os
import zlib
from urllib.parse import urlsplit

import httpx
from agents.model_gateway.physical_binding import OPENAI_RESPONSES
from agents.model_gateway.tool_stream_diagnostics import trace_for


@dataclass
class AttemptCapture:
    attempt_id: str
    sends: int = 0
    invocation_id: str | None = None
    provider: str | None = None
    physical_binding: dict | None = None
    diagnostic_output_limit: int | None = None
    structured_wire: dict | None = None
    transformation_identity: dict | None = None


_attempt: ContextVar[AttemptCapture | None] = ContextVar('semantier_proxy_attempt', default=None)
MAX_WIRE_BYTES = 8 * 1024 * 1024
# Persist only established machine vocabulary, never arbitrary supplier strings.
PROVIDER_ERROR_CODES = frozenset({
    'Model.AccessDenied', 'AccessDenied', 'Forbidden', 'InvalidApiKey',
    'InvalidParameter', 'InvalidParameterValue', 'ModelNotFound',
    'InvalidParameter.ModelNotFound', 'Arrearage', 'Throttling',
    'Throttling.RateQuota', 'Throttling.AllocationQuota', 'QuotaExceeded',
    'DataInspectionFailed', 'InternalError', 'ServiceUnavailable',
    'PermissionDenied', 'UnsupportedOperation', 'InvalidRequest',
})
CHAT_PATHS = {'/v1/chat/completions', '/chat/completions'}
RESPONSES_PATHS = {'/v1/responses', '/responses', '/openai/v1/responses'}
MESSAGES_PATHS = {'/v1/messages'}


class ProtocolBoundaryMiddleware:
    """Reject unmetered inference before LiteLLM selects any outbound client.

    Administrative routes keep their native owners. HTTP inference transports
    still enforce admission; WebSocket inference has no admitted transport yet.
    """
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind, path = scope['type'], scope.get('path', '')
        if kind not in {'http', 'websocket'}:
            return await self.app(scope, receive, send)
        if kind == 'http' and scope.get('method') == 'OPTIONS':
            return await self.app(scope, receive, send)
        supported = path in CHAT_PATHS | RESPONSES_PATHS | MESSAGES_PATHS
        if kind == 'http' and supported and scope.get('method') == 'POST':
            return await self.app(scope, receive, send)
        canonical = path.rstrip('/')
        for prefix in ('/openai/v1', '/v1beta', '/v1', '/v2'):
            if canonical.startswith(prefix + '/'):
                canonical = canonical[len(prefix):]
                break
        roots = ('/chat/completions', '/completions', '/responses', '/messages',
                 '/embeddings', '/images', '/audio', '/videos', '/moderations',
                 '/rerank', '/realtime', '/live', '/interactions', '/batches')
        inference = kind == 'websocket' or supported or any(canonical == root or canonical.startswith(root + '/') for root in roots)
        # These are alternate supplier/legacy inference paths, not model CRUD.
        inference = inference or path.startswith(('/openai/deployments/', '/engines/',
            '/providers/', '/anthropic/', '/bedrock/', '/gemini/', '/openai/',
            '/openai_passthrough/', '/vertex_ai/', '/deepgram/'))
        inference = inference or canonical.endswith((':generateContent', ':streamGenerateContent'))
        if not inference:
            return await self.app(scope, receive, send)
        from starlette.responses import JSONResponse
        response = JSONResponse({'error': {
            'code': 'unsupported_model_protocol',
            'message': 'This protocol or operation is not admitted by this Semantier listener. '
                       'Use POST /v1/chat/completions, /v1/responses or /v1/messages '
                       'with a configured model; HTTP streaming is supported. '
                       'Realtime/WebSocket and other supplier operations require metering support.'}}, 422)
        if kind == 'websocket':
            from starlette.websockets import WebSocket
            websocket = WebSocket(scope, receive, send)
            if 'websocket.http.response' in scope.get('extensions', {}):
                # The WebSocket server computes its own denial body length;
                # forwarding JSONResponse's header duplicates Content-Length.
                del response.headers['content-length']
                return await websocket.send_denial_response(response)
            return await websocket.close(code=1008, reason='unsupported_model_protocol')
        return await response(scope, receive, send)


def native_usage(wire: bytes, content_type: str):
    """Read native counters; never substitute normalized SDK or estimated usage."""
    if 'amazon.eventstream' in content_type:
        from botocore.eventstream import EventStreamBuffer
        buffer = EventStreamBuffer()
        buffer.add_data(wire)
        usage, stopped = None, False
        for event in buffer:
            kind = event.headers.get(':event-type')
            body = json.loads(event.payload)
            if kind == 'messageStop':
                stopped = True
            if kind == 'metadata':
                usage = body.get('usage')
        return usage, stopped and bool(usage)
    if 'text/event-stream' in content_type:
        usage, done = None, False
        for line in wire.decode('utf-8').splitlines():
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                done = True
            elif payload:
                value = json.loads(payload)
                if value.get('usage'):
                    usage = value['usage']
        return usage, done and bool(usage)
    value = json.loads(wire)
    usage = value.get('usage')
    return usage, bool(usage)


def _responses_receipt(wire, content_type):
    """Read provider usage only from the native Responses terminal object."""
    if 'text/event-stream' in content_type:
        frames = wire.decode('utf-8').replace('\r\n', '\n').split('\n\n')
        response = None
        for frame in frames[:-1]:
            data = '\n'.join(line[5:].lstrip() for line in frame.splitlines() if line.startswith('data:'))
            if not data or data == '[DONE]':
                continue
            event = json.loads(data)
            tag = event.get('type')
            if tag not in ('response.completed', 'response.incomplete', 'response.failed'):
                continue
            body = event.get('response')
            if response is not None or not isinstance(body, dict) or tag != f"response.{body.get('status')}":
                raise ValueError('ambiguous Responses terminal event')
            response = body
    else:
        response = json.loads(wire)
    if not isinstance(response, dict) or response.get('object') != 'response':
        return None, False, None
    usage = response.get('usage')
    usage = usage if isinstance(usage, dict) else None
    complete = bool(usage) and response.get('status') in ('completed', 'incomplete')
    return usage, complete, response.get('model')


class ReceiptStream(httpx.AsyncByteStream):
    def __init__(self, original, *, store, attempt, provider, content_type, status, request_id, content_encoding=''):
        self.original = original
        self.store, self.attempt, self.provider = store, attempt, provider
        self.content_type, self.status, self.request_id = content_type, status, request_id
        self.content_encoding = content_encoding.strip().lower()
        self.blocks, self.size, self.overflow, self.recorded = [], 0, False, False
        self.digest = hashlib.sha256()
        self.tool_trace = trace_for(attempt.attempt_id, 'provider', content_encoding=self.content_encoding)

    async def _record(self, exhausted):
        if self.recorded:
            return
        self.tool_trace.finish('exhausted' if exhausted else 'closed_or_cancelled',
                               status=self.status, request_id=self.request_id)
        usage, complete = None, False
        response_model = None
        provider_error_code = None
        decoded_digest = None
        failure = 'wire_limit' if self.overflow else None
        if not self.overflow:
            try:
                wire = b''.join(self.blocks)
                # Transport streams precede httpx content decoding. Preserve
                # original wire bytes/hash; parse only a bounded decoded copy.
                if self.content_encoding not in ('', 'identity'):
                    if self.content_encoding not in ('gzip', 'deflate'):
                        failure = 'unsupported_encoding'
                        raise ValueError('unsupported native content encoding')
                    decoder = zlib.decompressobj(31 if self.content_encoding == 'gzip' else 15)
                    failure = 'invalid_encoding'
                    try:
                        decoded = decoder.decompress(wire, MAX_WIRE_BYTES + 1)
                    except zlib.error:
                        if self.content_encoding != 'deflate':
                            raise
                        # HTTPX also accepts raw RFC1951 deflate. This is a
                        # local bounded decode, never another transport send.
                        decoder = zlib.decompressobj(-15)
                        decoded = decoder.decompress(wire, MAX_WIRE_BYTES + 1)
                    wire = decoded
                    if len(wire) > MAX_WIRE_BYTES or decoder.unconsumed_tail:
                        self.overflow = True
                        failure = 'decoded_limit'
                        raise ValueError('decoded native body exceeds bound')
                    if not decoder.eof or decoder.unused_data:
                        raise ValueError('incomplete or multiple encoded native bodies')
                decoded_digest = hashlib.sha256(wire).hexdigest()
                failure = 'invalid_native_payload'
                binding = self.attempt.physical_binding or {}
                responses = self.provider == 'openai' and binding.get('native_protocol') == OPENAI_RESPONSES
                if responses:
                    usage, complete, response_model = _responses_receipt(wire, self.content_type)
                    complete = complete and binding['provider_model_id'] == f'openai/{response_model}'
                else:
                    usage, complete = native_usage(wire, self.content_type)
                if not responses and 'text/event-stream' in self.content_type:
                    models = [json.loads(line[5:].strip()).get('model')
                              for line in wire.decode('utf-8').splitlines()
                              if line.startswith('data:') and line[5:].strip() not in ('', '[DONE]')]
                    response_model = next((m for m in reversed(models) if isinstance(m,str)), None)
                elif ('amazon.eventstream' not in self.content_type
                      and 'text/event-stream' not in self.content_type
                      and (not responses or self.status >= 400)):
                    payload = json.loads(wire)
                    response_model = payload.get('model')
                    error = payload.get('error', payload)
                    code = error.get('code') if isinstance(error, dict) else None
                    if self.status >= 400 and isinstance(code, str) and code in PROVIDER_ERROR_CODES:
                        provider_error_code = code
                if not isinstance(response_model,str) or len(response_model)>200:
                    response_model = None
                failure = None if usage else 'missing_usage'
            except Exception:
                pass
        native_terminal = ('text/event-stream' in self.content_type or
                           'amazon.eventstream' in self.content_type)
        final = complete and self.status < 400 and (exhausted or native_terminal)
        state = 'FINAL' if final else 'PARTIAL' if usage else 'MISSING'
        digest = self.digest.hexdigest()
        structured = None
        if self.attempt.structured_wire is not None and not failure and final:
            structured = {**self.attempt.structured_wire, 'response_body': wire.decode('utf-8'),
                          'response_sha256': hashlib.sha256(wire).hexdigest()}

        await self.store.append_raw_observation(
            self.attempt.attempt_id, f'native:{self.attempt.sends}:{digest}', self.provider,
            usage, {'transport': 'httpx-native-wire-v2', 'wire_sha256': digest,
                    'content_encoding': self.content_encoding, 'decoded_sha256': decoded_digest,
                    'content_type': self.content_type, 'http_status': self.status,
                    'response_model': response_model, 'response_model_basis': 'provider_reported' if response_model else 'UNRESOLVED',
                    'provider_request_id': self.request_id, 'provider_error_code': provider_error_code,
                    'body_limit_exceeded': self.overflow,
                    'capture_failure': failure or (None if final else 'incomplete_response'),
                    **({'structured_wire': structured} if structured is not None else {})},
            self.attempt.sends, state)
        self.recorded = True

    async def __aiter__(self):
        exhausted = False
        try:
            async for block in self.original:
                self.tool_trace.feed(block)
                self.digest.update(block)
                self.size += len(block)
                if self.size <= MAX_WIRE_BYTES:
                    self.blocks.append(block)
                else:
                    self.overflow = True
                    self.blocks.clear()
                yield block
            exhausted = True
        except BaseException as exc:
            self.tool_trace.finish('exception', status=self.status, request_id=self.request_id,
                                   error_type=type(exc).__name__)
            raise
        finally:
            await self._record(exhausted)

    async def aclose(self):
        try:
            await self.original.aclose()
        finally:
            await self._record(False)


def _internal_read_origin(value):
    if value is None or value == '':
        return None
    if not isinstance(value, str) or value != value.strip():
        raise ValueError('literal loopback HTTP origin required')
    try:
        parsed = urlsplit(value)
        valid = (parsed.scheme == 'http' and parsed.hostname is not None
            and ipaddress.ip_address(parsed.hostname).is_loopback and parsed.port is not None
            and parsed.username is None and parsed.password is None
            and parsed.path in ('', '/') and not parsed.query and not parsed.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('literal loopback HTTP origin required')
    return str(httpx.URL(value).copy_with(path='/', query=None, fragment=None)).rstrip('/')


class CaptureTransport(httpx.AsyncBaseTransport):
    def __init__(self, store, origins, *, control_origin=None, transport=None, rehearsal=None):
        self.rehearsal = rehearsal
        from agents.model_gateway.tls_failure_capture import TlsFailureTransport
        self.store = store
        self.origins = dict(origins)
        self.control_origin = _internal_read_origin(control_origin)
        if self.control_origin in self.origins:
            raise ValueError('internal read and model origins must be distinct')
        self.native = transport or TlsFailureTransport(correlation=_attempt.get)

    async def handle_async_request(self, request):
        origin = str(request.url.copy_with(path='/', query=None, fragment=None)).rstrip('/')
        provider = self.origins.get(origin)
        attempt = _attempt.get()
        if attempt is None and self.control_origin == origin and request.method == 'GET' and not request.url.query:
            return await self.native.handle_async_request(request)
        if not provider or attempt is None or attempt.provider != provider:
            raise RuntimeError('model egress requires admitted attempt and matching allowed origin')
        if attempt.sends:
            raise RuntimeError('a physical send is already claimed for this attempt')
        from agents.model_gateway.physical_binding import verify_native_request
        verify_native_request(attempt.physical_binding,provider,request)
        if attempt.diagnostic_output_limit is not None:
            body = json.loads(request.content)
            cap = body.get('max_completion_tokens', body.get('max_tokens'))
            if (len(request.content) > MAX_WIRE_BYTES or isinstance(cap, bool) or
                    not isinstance(cap, int) or not 1 <= cap <= attempt.diagnostic_output_limit):
                raise ValueError('diagnostic native request exceeds its admitted limits')
        # Capture final bytes after LiteLLM transformation, never reconstructed caller JSON.
        # Bodies remain protected by the existing tenant-scoped Billing evidence owner.
        try:
            body = json.loads(request.content)
        except (ValueError, UnicodeError):
            body = {}
        output_format=body.get('response_format')
        if isinstance(output_format,dict) and output_format.get('type') in {'json_schema', 'json_object'}:
            if len(request.content) > MAX_WIRE_BYTES:
                raise ValueError('structured native request exceeds capture limit')
            attempt.structured_wire = {'protocol': 'openai_chat_completions',
                'request_body': request.content.decode('utf-8'),
                'request_method': request.method, 'request_url': str(request.url),
                'request_sha256': hashlib.sha256(request.content).hexdigest(),
                'transformation_identity': attempt.transformation_identity or {'engine': 'UNRESOLVED'}}
        if self.rehearsal is not None:
            admission = await self.store.capture_admission(attempt.attempt_id, attempt.invocation_id)
            # A caller-owned stream can differ from .content, or change while Billing
            # claims the send. Give native HTTP its own snapshot of the checked bytes.
            snapshot = httpx.Request(request.method, request.url, headers=request.headers,
                                     content=bytes(request.content), extensions=dict(request.extensions))
            if self.rehearsal(admission, attempt, snapshot) is not True:
                raise ValueError('rehearsal verification unavailable')
            request = snapshot
        await self.store.claim_native_send(attempt.attempt_id,attempt.invocation_id,provider)
        attempt.sends = 1
        response = await self.native.handle_async_request(request)
        response.stream = ReceiptStream(response.stream, store=self.store, attempt=attempt,
            provider=provider, content_type=response.headers.get('content-type', ''),
            content_encoding=response.headers.get('content-encoding', ''),
            status=response.status_code, request_id=response.headers.get('apim-request-id') or
            response.headers.get('x-amzn-requestid') or response.headers.get('x-request-id'))
        return response

    async def aclose(self):
        await self.native.aclose()


class AdmittedAttemptMiddleware:
    """The private listener receives only the facade's server-generated metadata."""
    def __init__(self, app, store):
        self.app, self.store = app, store

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope.get('path') not in CHAT_PATHS:
            return await self.app(scope, receive, send)
        # Only the authenticated outer operator command can establish this
        # context without facade metadata; HTTP clients cannot set ContextVars.
        if _attempt.get() is not None:
            return await self.app(scope, receive, send)
        messages, size = [], 0
        while True:
            message = await receive()
            messages.append(message)
            size += len(message.get('body', b''))
            if size > MAX_WIRE_BYTES or message['type'] != 'http.request':
                raise ValueError('invalid private invocation body')
            if not message.get('more_body'):
                break
        body = json.loads(b''.join(m.get('body', b'') for m in messages))
        metadata = body.get('metadata') if isinstance(body, dict) else None
        metadata = metadata if isinstance(metadata, dict) else {}
        attempt_id = metadata.get('semantier_attempt_id')
        invocation_id = metadata.get('semantier_invocation_id')
        if (not isinstance(attempt_id, str) or not attempt_id or len(attempt_id) > 200
                or not isinstance(invocation_id, str) or not invocation_id):
            from starlette.responses import JSONResponse
            response = JSONResponse({'error': {'code': 'admitted_attempt_required',
                'message': 'An admitted invocation and attempt are required.'}}, status_code=403)
            return await response(scope, receive, send)
        admission = await self.store.capture_admission(attempt_id,invocation_id)
        token = _attempt.set(AttemptCapture(attempt_id,invocation_id=invocation_id,provider=admission['provider'],physical_binding=admission['attribution'].get('physical_binding')))
        iterator = iter(messages)
        trace = trace_for(attempt_id, 'forwarded')
        status = None
        async def traced_send(message):
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message.get('status')
            await send(message)
            if message['type'] == 'http.response.body':
                trace.feed(message.get('body', b''))
                if not message.get('more_body', False):
                    trace.finish('exhausted', status=status)
        async def replay():
            return next(iterator, None) or await receive()
        try:
            await self.app(scope, replay, traced_send)
        except BaseException as exc:
            trace.finish('exception', status=status, error_type=type(exc).__name__)
            raise
        finally:
            trace.finish('closed_or_cancelled', status=status)
            _attempt.reset(token)


def install_native_capture(store, origins):
    """Call in the running Proxy event loop before native inference is accepted."""
    import litellm
    from litellm.llms.custom_httpx.http_handler import configure_semantier_async_transport, AsyncHTTPHandler
    for origin in origins:
        parsed = urlsplit(origin)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.path not in ('', '/'):
            raise ValueError('exact model origin required')
    control_origin = _internal_read_origin(os.environ.get('SEMANTIER_INTERNAL_READ_ORIGIN'))
    litellm.aclient_session = httpx.AsyncClient(transport=CaptureTransport(store, origins, control_origin=control_origin),
                                               trust_env=False, timeout=10.0)
    configure_semantier_async_transport(lambda: CaptureTransport(store, origins, control_origin=control_origin))
    handler = AsyncHTTPHandler(timeout=httpx.Timeout(10.0))
    for key in ('async_httpx_clienttimeout_' + str(httpx.Timeout(10.0)) + 'bedrock',
                'async_httpx_clientbedrock'):
        litellm.in_memory_llm_clients_cache.set_cache(key=key,value=handler,ttl=3600)
