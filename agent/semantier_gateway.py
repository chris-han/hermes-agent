"""Opt-in, profile-owned Semantier endpoint and read-only billing bridge.

The token supplies identity. These headers carry correlation only. Existing custom-provider
configuration owns model selection; this extension never substitutes routes or credentials.
"""
import json
import logging
import os
from dataclasses import dataclass
from urllib.parse import urlencode, urlsplit
from uuid import uuid4, uuid5, NAMESPACE_URL

SCHEMA_VERSION = 'semantier.billing.v1'


@dataclass(frozen=True, repr=False)
class GatewaySettings:
    base_url: str
    api_key: str


def billing_backend() -> str:
    from hermes_cli.config import load_config_readonly
    config = load_config_readonly().get('billing') or {}
    return str(config.get('backend') or 'nous') if isinstance(config, dict) else 'unsupported'


def cloud_connection_config(*, allow_unselected=False):
    from hermes_cli.runtime_provider import load_config
    cfg = load_config()
    legacy = cfg.get('semantier_gateway') or {}
    providers = cfg.get('providers') or {}
    named = providers.get('semantier-cloud') if isinstance(providers,dict) else None
    model = cfg.get('model') or {}
    current = model if isinstance(model,dict) else {}
    prefer_named_credential = allow_unselected or current.get('provider') == 'semantier-cloud' or not any(current.get(key) for key in ('api_key','key_env','key_cmd'))
    protected = isinstance(named,dict) and named.get('credential_ref') and prefer_named_credential and (allow_unselected or current.get('provider') == 'semantier-cloud' or current.get('base_url') == named.get('base_url'))
    if isinstance(legacy,dict) and legacy.get('enabled') is True and not protected:
        return legacy
    if not isinstance(named,dict):
        return None
    base = str(named.get('base_url') or '')
    if not allow_unselected and current.get('provider') != 'semantier-cloud' and not (base and current.get('base_url') == base):
        return None
    return {'enabled':True,'base_url':base,'api_key_env':named.get('key_env') or (current.get('key_env') if current.get('provider') == 'semantier-cloud' or current.get('base_url') == base else None),
            'api_key':named.get('api_key') or (current.get('api_key') if current.get('provider') == 'semantier-cloud' or current.get('base_url') == base else None), 'credential_ref':named.get('credential_ref') if prefer_named_credential else None}


def gateway_settings(*, allow_unselected=False) -> GatewaySettings | None:
    from hermes_cli.config import get_env_value
    config = cloud_connection_config(allow_unselected=allow_unselected)
    if config is None:
        return None
    base = str(config.get('base_url') or '').rstrip('/')
    if not base:
        return None
    parsed = urlsplit(base)
    if (parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != '/v1' or not parsed.hostname
            or (parsed.scheme != 'https' and not (
                parsed.scheme == 'http' and parsed.hostname in {'127.0.0.1', 'localhost', '::1'}))):
        raise ValueError('Semantier Model Provider requires a configured public HTTPS /v1 endpoint (HTTP loopback is allowed).')
    if config.get('credential_ref'):
        from hermes_cli.cloud_device_client import credential
        return GatewaySettings(base, credential(config['credential_ref'], base_url=base))
    key_name = str(config.get('api_key_env') or '')
    key = get_env_value(key_name) if key_name else config.get('api_key')
    if isinstance(key,str) and key.startswith('${') and key.endswith('}'):
        key = get_env_value(key[2:-1])
    if not key:
        return None
    return GatewaySettings(base, key)


def is_gateway_route(base_url: str) -> bool:
    config = cloud_connection_config()
    if config is None:
        from hermes_cli.config import load_config_readonly
        named = (load_config_readonly().get('providers') or {}).get('semantier-cloud')
        config = named if isinstance(named,dict) else None
    return bool(config and config.get('base_url') and str(base_url).rstrip('/') == str(config['base_url']).rstrip('/'))


def capture_agent_route(agent):
    """Retain the native task's credential/account route across later profile edits."""
    agent._semantier_cloud_settings = None
    from gateway.session_host_runtime import host_cloud_route
    if host_cloud_route(agent.base_url, agent.api_key) or is_gateway_route(str(agent.base_url or '')):
        if not isinstance(agent.api_key,str) or not agent.api_key:
            raise ValueError('Cloud scoped credential required.')
        agent._semantier_cloud_settings = GatewaySettings(str(agent.base_url).rstrip('/'),agent.api_key)
        from gateway.session_host_runtime import host_cloud_metadata
        metadata = host_cloud_metadata(agent.base_url, agent.api_key)
        if metadata is not None:
            agent._semantier_cloud_revision = metadata['revision']
            agent._semantier_parent_task_context = metadata['task_context']


def agent_cloud_settings(agent):
    settings = getattr(agent,'_semantier_cloud_settings',None)
    if (isinstance(settings,GatewaySettings) and str(agent.base_url or '').rstrip('/') == settings.base_url
            and agent.api_key == settings.api_key):
        return settings
    return None


def require_managed_auxiliary_purpose(task, base_url):
    if task not in {'compression','title_generation','vision'} and is_gateway_route(str(base_url or '')):
        raise ValueError('This auxiliary purpose is unavailable through managed Cloud; configure an explicit custom provider.')


def snapshot_auxiliary_assignments(config):
    from copy import deepcopy
    from hermes_cli.web_server_config import _aux_task_slots
    from agent.auxiliary_task_config import _get_auxiliary_task_config
    return {task:deepcopy(_get_auxiliary_task_config(task,_config=config)) for task in _aux_task_slots()}


def bind_task_context(agent, task_id, run_id):
    """Freeze runtime correlation; server still owns namespace and financial authority."""
    parent = getattr(agent, '_semantier_parent_task_context', None) or {}
    context = {'task_id':parent.get('task_id') or task_id,
               'root_run_id':parent.get('root_run_id') or task_id, 'run_id':run_id}
    if parent.get('run_id'):
        context['parent_run_id'] = parent['run_id']
    if parent.get('business_object_ref'):
        context['business_object_ref'] = parent['business_object_ref']
    agent._semantier_task_context = context
    if not hasattr(agent,'_semantier_auxiliary_snapshot'):
        from hermes_cli.config import load_config_readonly
        agent._semantier_auxiliary_snapshot = snapshot_auxiliary_assignments(load_config_readonly())
    compressor = getattr(agent,'context_compressor',None)
    if compressor is not None:
        compressor._semantier_main_runtime = {**{key:getattr(agent,key,None) for key in
            ('model','provider','base_url','api_key','api_mode','session_id')}, **context,
            'cloud_route':getattr(getattr(agent,'_semantier_cloud_settings',None),'base_url',''),
            'auxiliary_snapshot':agent._semantier_auxiliary_snapshot,
            'capability_revision':getattr(agent,'_semantier_cloud_revision','')}
    return dict(context)


def attribute_request(kwargs: dict, *, base_url: str, purpose: str,
                      session_id: str = '', run_id: str = '', task_id: str = '', root_run_id: str = '',
                      parent_run_id: str = '', business_object_ref: str = '', request_id: str | None = None,
                      settings: GatewaySettings | None = None) -> dict:
    if not (str(base_url).rstrip('/') == settings.base_url if settings else is_gateway_route(base_url)):
        return kwargs
    if settings is None:
        gateway_settings()  # Invalid configured endpoint/credential fails closed only on this route.
    purpose = {'title_generation':'title'}.get(purpose,purpose)
    # Caller support under a hard cap is server-owned admission policy. Keep
    # authorized uncapped purposes usable; never discard their original root.
    headers = {key:value for key,value in (kwargs.get('extra_headers') or {}).items()
               if not key.lower().startswith('x-semantier-')}
    headers['Idempotency-Key'] = (str(uuid5(NAMESPACE_URL, f'hermes:{session_id}:{request_id}'))
                                  if request_id else headers.get('Idempotency-Key') or str(uuid4()))
    import re
    for name, value in {'Session-Id': session_id, 'Run-Id': run_id, 'Purpose': purpose,
            'Task-Id':task_id,'Root-Run-Id':root_run_id,'Parent-Run-Id':parent_run_id,
            'Business-Object-Ref':business_object_ref}.items():
        value = str(value or '')
        if value and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,199}',value):
            raise ValueError('Invalid Semantier correlation value.')
        if value:
            headers[f'X-Semantier-{name}'] = value
    return {**kwargs, 'extra_headers': headers}


def refusal(code: str, message: str, *, request_id: str | None = None) -> dict:
    return {'ok': False, 'backend': 'semantier', 'schema_version': SCHEMA_VERSION,
            'error': code, 'message': message, 'request_id': request_id}


def billing_request(resource: str, *, schema_version: str | None = None) -> dict:
    """Only two read operations are allowed; redirects cannot forward profile tokens."""
    if schema_version not in {SCHEMA_VERSION, 'semantier.billing.v2'}:
        return refusal('unsupported_version', 'This client does not support Semantier billing v1.')
    if resource not in {'state', 'subscription'}:
        return refusal('unsupported_capability', 'Commercial billing actions are unavailable.')
    from hermes_cli.cloud_device_client import CloudCredentialError
    try:
        settings = gateway_settings(allow_unselected=True)
        if not settings:
            return refusal('provider_not_configured', 'Semantier Model Provider is disabled for this profile.')
    except CloudCredentialError:
        return refusal('unauthenticated', 'The profile credential expired or was revoked. Sign in again; local data and paid rights are preserved.')
    except ValueError:
        return refusal('billing_unavailable', 'The configured Semantier endpoint or protected credential binding is invalid. Check this connection.')
    import requests
    from pydantic import ValidationError
    from tui_gateway.contracts.semantier_billing import (
        SemantierBillingState, SemantierSubscriptionState, SemantierBillingV2)
    account_id = None
    path = '/api/billing/' + resource
    model = SemantierBillingState if resource == 'state' else SemantierSubscriptionState
    if resource == 'state' and schema_version == 'semantier.billing.v2':
        from hermes_cli.config import load_config_readonly
        billing = load_config_readonly().get('billing') or {}
        account_id = billing.get('account_id') if isinstance(billing, dict) else None
        path = '/api/billing/commerce/state'
        if account_id:
            path += '?' + urlencode({'account_id': str(account_id)})
        model = SemantierBillingV2
    try:
        from hermes_cli.cloud_device_client import _cloud_http
        requests, options = _cloud_http(settings.base_url[:-3])
        args = dict(headers={'Authorization': 'Bearer ' + settings.api_key}, timeout=15, allow_redirects=False)
        if options:
            with requests.Session(**options) as client:
                response = client.get(settings.base_url[:-3] + path, **args)
        else:
            response = requests.get(settings.base_url[:-3] + path, **args)
        request_id = response.headers.get('x-request-id')
        if response.status_code != 200:
            codes = {401: 'unauthenticated', 403: 'insufficient_scope', 429: 'rate_limited'}
            # Backend error codes are data; upstream messages/URLs can contain secrets and never cross.
            code = codes.get(response.status_code, 'billing_unavailable')
            try:
                error = response.json().get('error', {})
                candidate = error.get('code') if isinstance(error, dict) else error
                if candidate in {'membership_revoked', 'insufficient_scope', 'billing_unavailable',
                                  'unauthenticated', 'unsupported_capability'}:
                    code = candidate
            except (ValueError, AttributeError):
                pass
            return refusal(code, 'Semantier billing is unavailable. Check the active connection and access.',
                           request_id=request_id)
        payload = model.model_validate(response.json()).model_dump(mode='json', exclude_none=model is not SemantierBillingV2, exclude_unset=model is SemantierBillingV2)
        if account_id and payload['billing_account_id'] != str(account_id):
            return refusal('billing_unavailable', 'The billing response does not match this profile account.')
        return {'ok': True, **payload}
    except requests.exceptions.SSLError:
        return refusal('tls_error', 'TLS certificate verification failed. Check this connection; do not disable certificate verification.')
    except requests.exceptions.Timeout:
        return refusal('timeout', 'Semantier billing timed out. Retry this connection.')
    except requests.exceptions.ConnectionError:
        return refusal('network_unavailable', 'Semantier Cloud is unreachable. Check the network and retry.')
    except (requests.exceptions.RequestException, ValueError, ValidationError):
        return refusal('billing_unavailable', 'Semantier billing could not be loaded. Retry this connection.')


def read_billing(resource: str, *, schema_version: str | None = None) -> dict:
    """Shared transport adapter, preserving the existing Nous wire without legacy dispatch."""
    backend = billing_backend()
    if backend == 'semantier':
        return billing_request(resource, schema_version=schema_version)
    if backend != 'nous':
        return refusal('provider_not_configured', 'The selected billing backend is unsupported.')
    try:
        from tui_gateway.billing_view import _serialize_billing_state, _serialize_subscription_state
        if resource == 'state':
            from agent.billing_view import BillingState, build_billing_state
            from hermes_cli.anon_auth import has_free_tier_account
            if has_free_tier_account():
                return _serialize_billing_state(BillingState(logged_in=False), free_tier_account=True)
            return _serialize_billing_state(build_billing_state())
        from agent.subscription_view import build_subscription_state
        return _serialize_subscription_state(build_subscription_state())
    except Exception:
        logging.getLogger(__name__).exception('Could not load legacy Nous billing view')
        return {'ok': True, 'logged_in': False, 'error': f'could not load {resource} state'}


# Memory-only advisory cache. A rotated token or another profile/origin never reuses entries.
# Dispatch authority remains remote; no credential material or catalog is persisted here.
from threading import RLock
from time import monotonic
from hashlib import sha256
from copy import deepcopy
CLOUD_CATALOG_TTL_SECONDS = 30
_catalog_lock = RLock()
_catalog_cache = {}
_catalog_pending = {}
_catalog_generation = 0


def clear_cloud_catalog():
    global _catalog_generation
    with _catalog_lock:
        _catalog_generation += 1
        _catalog_cache.clear()
        _catalog_pending.clear()
    from hermes_cli.desktop_model_discovery import clear_cloud_snapshots
    clear_cloud_snapshots()


def cloud_catalog(*, refresh=False, settings=None):
    from hermes_constants import get_hermes_home
    from concurrent.futures import Future, TimeoutError
    import requests
    from hermes_cli.cloud_device_client import CloudConnectionError, CloudDeviceError, _transport_error
    try:
        settings = settings or gateway_settings(allow_unselected=True)
    except ValueError:
        clear_cloud_catalog()
        raise
    if settings is None:
        clear_cloud_catalog()
        raise ValueError('Semantier Model Provider is not configured for this profile.')
    key = (str(get_hermes_home()), settings.base_url, sha256(settings.api_key.encode()).hexdigest())
    with _catalog_lock:
        generation = _catalog_generation
        cached = _catalog_cache.get(key)
        if not refresh and cached and monotonic()-cached[0] < CLOUD_CATALOG_TTL_SECONDS:
            return deepcopy(cached[1])
        pending = _catalog_pending.get(key)
        leader = pending is None
        if leader:
            pending = Future()
            _catalog_pending[key] = pending
    if not leader:
        try:
            return deepcopy(pending.result(timeout=5))
        except TimeoutError:
            raise CloudConnectionError('cloud_catalog_timeout', 'Model discovery timed out. Retry discovery; device authorization is retained.', 503, retryable=True) from None
    try:
        from hermes_cli.cloud_device_client import _cloud_http
        requests, options = _cloud_http(settings.base_url[:-3])
        endpoint = urlsplit(settings.base_url)
        private_hosted = (endpoint.scheme == 'http'
                          and endpoint.hostname not in {'localhost', '127.0.0.1', '::1'})
        with requests.Session(**options) as client:
            client.trust_env = False
            # Desktop passes the trusted CA file without inheriting proxy settings.
            if not options and (ca_file := os.environ.get('SSL_CERT_FILE')):
                client.verify = ca_file
            response = client.get(settings.base_url[:-3]+'/api/cloud-provider/catalog',
                headers={'Authorization':'Bearer '+settings.api_key},
                timeout=12 if private_hosted else 5, allow_redirects=False)
        if response.status_code != 200:
            logging.getLogger(__name__).warning('Cloud catalog rejected status=%s',response.status_code)
            failure = CloudDeviceError(response.status_code)
            try:
                detail = response.json().get('detail', {})
                code = detail.get('code') if isinstance(detail, dict) else None
                if code in {'cloud_metadata_timeout', 'cloud_metadata_unavailable', 'cloud_capability_mismatch'}:
                    failure.code = code
            except (ValueError, AttributeError):
                pass
            raise failure
        payload = response.json()
        if payload.get('object') != 'list' or not isinstance(payload.get('data'),list):
            raise CloudConnectionError('cloud_response_invalid', 'Model catalog has an unsupported response. Refresh models.', 502)
        with _catalog_lock:
            if len(_catalog_cache) >= 16:
                _catalog_cache.clear()
            if generation == _catalog_generation:
                _catalog_cache[key] = (monotonic(),payload)
        pending.set_result(payload)
        return deepcopy(payload)
    except (requests.exceptions.RequestException,ValueError,TypeError,AttributeError) as cause:
        with _catalog_lock:
            _catalog_cache.pop(key,None)
        if isinstance(cause, CloudConnectionError):
            error = cause
        elif isinstance(cause, requests.exceptions.RequestException):
            error = _transport_error(cause, transport='http3' if options.get('http_version') == 'v3only' else 'http')
        else:
            error = CloudConnectionError('cloud_response_invalid', 'Model catalog has an unsupported response. Refresh models.', 502)
        error.diagnostics.update(operation='catalog', cause=type(cause).__name__)
        pending.set_exception(error)
        raise error from None
    finally:
        with _catalog_lock:
            if _catalog_pending.get(key) is pending:
                _catalog_pending.pop(key,None)


def _bundled_cloud_limits(profile):
    """Reuse offline catalog evidence only for an exact provider/model identity."""
    from agent.models_dev import get_model_info
    provider = str(profile.get('provider_id') or '').lower()
    model = profile.get('source_model_id') or profile.get('id')
    if not provider or not isinstance(model, str):
        return {}
    info = get_model_info(provider, model, allow_network=False, config={})
    if info is None or info.id != model or info.provider_id != provider:
        return {}
    return {key: value for key, value in (
        ('context_window', info.context_window), ('max_output_tokens', info.max_output))
        if type(value) is int and value > 0}


def resolve_cloud_profile(profile):
    """Apply field-wise precedence without inventing limits for unknown aliases."""
    result = deepcopy(profile)
    model = result.get('id', 'unknown')
    if (result.get('configured') is False or
            ('access' in result and result['access'] != 'authorized') or
            ('offer_state' in result and result['offer_state'] != 'PUBLISHED')):
        raise ValueError(f'{model}: model is unavailable; refresh model configuration.')
    if 'protocol' in result and result['protocol'] not in {'chat', 'chat_completions', 'openai_chat_completions'}:
        raise ValueError(f'{model}: protocol unsupported; configure this offer or update the client.')
    fields = ('context_window', 'max_output_tokens')
    defaults = _bundled_cloud_limits(result) if any(key not in result for key in fields) else {}
    sources = dict(result.get('sources') or {})
    for key in fields:
        if key not in result and key in defaults:
            result[key] = defaults[key]
            sources[key] = 'exact_local_catalog'
        if type(result.get(key)) is not int or result[key] <= 0:
            raise ValueError(f'{model}: {key} unknown or invalid; refresh models or configure this offer in Admin.')
    if result['max_output_tokens'] > result['context_window']:
        raise ValueError(f'{model}: context/output limits conflict; configure this offer in Admin.')
    caps = result.get('capabilities', {})
    if not isinstance(caps, dict) or any(value is not None and type(value) is not bool for value in caps.values()):
        raise ValueError(f'{model}: invalid capabilities; refresh model configuration.')
    result['capabilities'] = {key: caps.get(key) for key in ('tools', 'vision', 'stream', 'reasoning', 'structured_output')}
    result['sources'] = sources
    return result


def cloud_model_profile(model, *, refresh=False, settings=None):
    from hermes_cli.desktop_model_discovery import read_cloud_snapshot
    settings = settings or gateway_settings(allow_unselected=True)
    if settings is None:
        raise ValueError('Semantier Model Provider connection required.')
    snapshot = read_cloud_snapshot(settings, refresh=refresh)
    row = (snapshot.model_profiles or {}).get(model)
    rows = [deepcopy(row)] if isinstance(row, dict) else []
    if len(rows) != 1:
        if snapshot.state == 'error' and snapshot.status in {
            'cloud_catalog_timeout', 'cloud_metadata_timeout', 'cloud_metadata_unavailable',
            'cloud_request_timeout', 'cloud_dns_failed', 'cloud_network_unavailable', 'cloud_server_error',
        }:
            from hermes_cli.cloud_device_client import CloudConnectionError
            failure = CloudConnectionError(
                snapshot.status, 'Semantier Cloud model metadata is temporarily unavailable.',
                503, retryable=True,
            )
            if snapshot.diagnostics:
                failure.diagnostics.update(snapshot.diagnostics)
            raise failure
        raise ValueError('Selected Semantier Model Provider model is unavailable; refresh models.')
    return resolve_cloud_profile(rows[0])


def _cloud_prompt_bound(prompt: dict) -> int:
    """Mirror the Cloud gateway bound after capability filtering, including JSON spacing."""
    return len(json.dumps(prompt, ensure_ascii=False).encode("utf-8")) + 64 * len(prompt.get("messages", []))


def _project_consumed_tool_results(
    messages: list[dict], *, bytes_needed: int,
) -> list[dict]:
    """Shrink a single over-budget turn on the wire, never in the saved transcript.

    The model has already read the results preceding its latest tool request.
    Preserve the whole unread batch, the assistant's reasoning and call IDs, and
    every instruction. Older turns belong to ordinary history compaction.
    """
    from agent.context_compressor import (
        ContextCompressor, _PRUNE_MIN_CHARS, _last_index_with_role, _pending_tool_round, _tool_calls_by_id,
    )

    pending = _pending_tool_round(messages)
    start = _last_index_with_role(messages, "user")
    if not pending or start < 0 or pending.start <= start + 1:
        return messages
    latest = _tool_calls_by_id([messages[pending.start - 1]])
    if not latest or "" in latest or set(latest) != {messages[i].get("tool_call_id") for i in pending}:
        return messages

    calls = _tool_calls_by_id(messages[start + 1:pending.start - 1])
    # Keep as many complete results as possible. Only the JSON string changes
    # in the byte bound, including escapes and multibyte characters.
    candidates = {}
    for i in range(start + 1, pending.start - 1):
        row = messages[i]
        key = row.get("tool_call_id")
        if (row.get("role") == "tool" and key and key in calls and key not in latest
                and calls[key][0] != "skill_view" and isinstance(row.get("content"), str)
                and len(row["content"]) > _PRUNE_MIN_CHARS):
            candidates[i] = len(json.dumps(row["content"], ensure_ascii=False).encode())

    projected = list(messages)
    for i in sorted(candidates, key=candidates.get, reverse=True):
        if ContextCompressor._demote_tool_result_at(projected, i, calls, _PRUNE_MIN_CHARS):
            bytes_needed -= candidates[i] - len(json.dumps(projected[i]["content"], ensure_ascii=False).encode())
            if bytes_needed <= 0:
                break
    return projected if projected != messages else messages


class CloudPromptTooLarge(ValueError):
    """The final serialized prompt exceeds a managed profile bound before dispatch."""

    def __init__(self, budget: str, reserve: int, limit: int, can_compact: bool, bytes_needed: int):
        super().__init__(f"Semantier Model Provider {budget} budget exceeded. Compact or start a new session.")
        self.budget = budget
        self.reserve = reserve
        self.limit = limit
        self.can_compact = can_compact
        self.bytes_needed = bytes_needed


def configure_cloud_request(kwargs, *, base_url, settings=None, expected_revision=None, allow_tool_compaction=False):
    """Compile protocol fields for the chosen alias; never substitute supplier transport."""
    if not (str(base_url).rstrip('/') == settings.base_url if settings else is_gateway_route(base_url)):
        return kwargs
    options = {'settings':settings} if settings is not None else {}
    profile = cloud_model_profile(kwargs.get('model'),**options)
    try:
        request = configure_cloud_model_request(kwargs, profile=profile, expected_revision=expected_revision)
    except CloudPromptTooLarge as exc:
        # Dropping history cannot fit a long first turn. Recompile once against
        # the very same profile, before any middleware, model or tool dispatch.
        if not allow_tool_compaction or exc.can_compact:
            raise
        messages = kwargs.get("messages", [])
        projected = _project_consumed_tool_results(messages, bytes_needed=exc.bytes_needed)
        if projected is messages:
            raise
        request = configure_cloud_model_request(
            {**kwargs, "messages": projected}, profile=profile, expected_revision=expected_revision,
        )
    # The Chat Completions SDK only accepts supplier extensions via extra_body.
    if "enable_thinking" in request:
        request["extra_body"] = {"enable_thinking": request.pop("enable_thinking")}
    return request


def _configure_cloud_reasoning(result, profile):
    reasoning_controls = set(profile['request_parameters']['reasoning_controls']) \
        if profile['capabilities'].get('reasoning') is True else set()
    # The generic OpenAI-compatible route expresses a user's choice as effort.
    # A boolean-only deployment needs that choice translated before filtering.
    if reasoning_controls == {"enable_thinking"} and result.get("reasoning_effort"):
        result.setdefault("enable_thinking", result["reasoning_effort"] != "none")
    if ("reasoning_effort" in reasoning_controls and result.get("reasoning_effort")
            and profile.get("native_protocol") == "openai_responses"):
        from agent.reasoning_effort import clamp_effort
        result["reasoning_effort"] = clamp_effort(result["reasoning_effort"], ("low", "medium", "high", "xhigh"))
    for field in ('reasoning_effort','enable_thinking'):
        if field not in reasoning_controls:
            result.pop(field,None)


def configure_cloud_model_request(kwargs, *, profile, expected_revision=None):
    """Compile the wire request against a model profile resolved by the caller's owner."""
    if expected_revision and profile['revision'] != expected_revision:
        raise ValueError('Cloud selection changed; refresh and start a new chat.')
    context, output = profile.get('context_window'), profile.get('max_output_tokens')
    if type(context) is not int or context <= 0 or type(output) is not int or output <= 0:
        raise ValueError('Semantier Model Provider context/output limits unknown; deployment configuration required.')
    result = dict(kwargs)
    extra = result.pop('extra_body',{}) or {}
    if not isinstance(extra,dict) or set(extra)-{'enable_thinking','response_format'}:
        raise ValueError('Unsupported Semantier Model Provider request overrides.')
    result.update(extra)
    caps = profile['capabilities']
    for capability, fields in {'tools':('tools','tool_choice','parallel_tool_calls'),
        'structured_output':('response_format',)}.items():
        if caps.get(capability) is not True:
            for field in fields:
                result.pop(field,None)
    _configure_cloud_reasoning(result, profile)
    messages = result.get('messages', [])
    if caps.get('reasoning') is not True and 'messages' in result:
        # Stored assistant reasoning is durable history, but it is not input
        # for a deployment that does not support reasoning.
        reasoning_fields = {'reasoning', 'reasoning_content', 'reasoning_details'}
        messages = [
            {key: value for key, value in message.items() if key not in reasoning_fields}
            if message.get('role') == 'assistant' else message
            for message in messages
        ]
        result['messages'] = messages
    if caps.get('vision') is not True and any(isinstance(m.get('content'),list) and any(
            isinstance(c,dict) and c.get('type') in {'image_url','input_image'} for c in m['content']) for m in messages):
        raise ValueError('Selected Semantier Model Provider model has no approved vision capability.')
    prompt = {k: result[k] for k in ("messages", "tools", "response_format") if k in result}
    reserve = _cloud_prompt_bound(prompt)
    input_limit = profile.get('max_input_tokens')
    if input_limit is not None and (type(input_limit) is not int or input_limit <= 0):
        raise ValueError('Semantier Model Provider input limit invalid; refresh model configuration.')
    cap = result.pop('max_completion_tokens',result.pop('max_tokens',None))
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError('Invalid Semantier Model Provider output cap.')
    over_input = input_limit is not None and reserve > input_limit
    room = min(output, context - reserve)
    if over_input or room < 1:
        # Even dropping ALL older exchanges cannot help when the fixed fields and
        # current turn alone exceed the limit. Leave the live transcript untouched.
        start = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), 0)
        fixed = [m for m in messages[:start] if m.get("role") in ("system", "developer")]
        minimum = _cloud_prompt_bound({**prompt, "messages": fixed + messages[start:]})
        can_compact = minimum < context and (input_limit is None or minimum <= input_limit)
        target = min(input_limit or context, context - min(cap or output, output))
        if over_input:
            raise CloudPromptTooLarge("input", reserve, input_limit, can_compact, reserve - target)
        raise CloudPromptTooLarge("context", reserve, context, can_compact, reserve - target)
    result[profile['request_parameters']['output']] = min(cap or room,room)
    if caps.get('stream') is not True:
        result['stream'] = False
        result.pop('stream_options',None)
    headers = dict(result.get('extra_headers') or {})
    headers['X-Semantier-Capability-Revision'] = profile['revision']
    if profile.get('account_id'):
        headers['X-Semantier-Account-Id'] = profile['account_id']
    result['extra_headers'] = headers
    return result


def cloud_switch_result(model, current_provider, *, is_global=False):
    from hermes_cli.model_switch import ModelSwitchResult
    try:
        settings = gateway_settings()
        if settings is None:
            raise ValueError('Semantier Model Provider connection required.')
        profile = cloud_model_profile(model)
        if profile['protocol'] not in {'chat','chat_completions','openai_chat_completions'}:
            raise ValueError('Unsupported Semantier Model Provider protocol.')
        target = 'semantier-cloud' if (cloud_connection_config() or {}).get('credential_ref') else 'custom'
        return ModelSwitchResult(success=True,new_model=model,target_provider=target,
            provider_changed=current_provider!=target,api_key=settings.api_key,base_url=settings.base_url,
            api_mode='chat_completions',provider_label='Semantier Model Provider',is_global=is_global,
            runtime_capabilities={'supports_'+k:v is True for k,v in profile['capabilities'].items()})
    except ValueError as error:
        return ModelSwitchResult(success=False,error_message=str(error))


def session_cloud_route(model_options, model):
    """Resolve a persisted Cloud connection pointer in the active session's home."""
    binding = (model_options or {}).get('semantier_cloud')
    if not isinstance(binding,dict):
        return None
    from hermes_cli.config import get_env_value
    key_env = binding.get('key_env')
    base = str(binding.get('base_url') or '').rstrip('/')
    if not isinstance(key_env,str) or not key_env.startswith('HERMES_CUSTOM_SEMANTIER_CLOUD_') or not is_gateway_route(base):
        raise ValueError('Conversation Cloud connection is unavailable; choose a model for a new chat.')
    key = get_env_value(key_env)
    if not key:
        raise ValueError('Conversation Cloud credential is unavailable; reconnect.')
    settings = GatewaySettings(base,key)
    profile = cloud_model_profile(model,settings=settings)
    if profile['account_id'] != binding.get('account_id') or profile['revision'] != binding.get('capability_revision'):
        raise ValueError('Conversation Cloud selection changed; choose a model for a new chat.')
    return {'provider':'custom','base_url':base,'api_key':key,'model':model,'_semantier_cloud_bound':True,'_semantier_cloud_revision':profile['revision']}
