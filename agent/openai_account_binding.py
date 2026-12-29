"""Bind scoped OpenAI profile identity to catalog caches and primary SDK clients.

Keep the identity used to read a catalog consistent with the headers checked
at dispatch. SDK and profile dependencies are loaded only when needed.
"""
import contextlib
import hashlib
import json
from urllib.parse import urlparse


def _official_openai_origin(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return (
            parsed.scheme == "https" and parsed.hostname == "api.openai.com"
            and parsed.port in (None, 443) and parsed.username is None
            and parsed.password is None
        )
    except (ValueError, TypeError):
        return False


def _official_openai_models_url(url: str) -> bool:
    return _official_openai_origin(url) and urlparse(url).path in ("/models", "/v1/models")


def official_catalog_response(response) -> bool:
    """Never accept a foreign hop, including a redirect that returned to the official origin."""
    return _official_openai_models_url(str(response.url)) and all(
        _official_openai_models_url(str(hop.url)) for hop in response.history
    )


def headers_for_token(token: str, base_url: str) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    # The official OpenAI metadata probe needs the same account tuple as the
    # native Responses client. Never attach profile headers to an unrelated
    # route or to another credential, even at the official OpenAI origin.
    if not token or not base_url:
        return headers
    try:
        parsed = urlparse(base_url)
        if (
            not _official_openai_origin(base_url)
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip("/") not in ("", "/v1")
        ):
            return headers
        from agent.secret_scope import current_secret_scope, is_multiplex_active
        from hermes_cli.model_switch import _scoped_key_env

        scope = current_secret_scope()
        if scope is not None:
            # A bound profile is authoritative; no borrowing a missing
            # organization/project or key from a sibling process profile.
            def read(name):
                return (scope.get(name) or "").strip()
        elif is_multiplex_active():
            return headers
        else:
            read = _scoped_key_env
        if token != read("OPENAI_API_KEY"):
            return headers
        for header, name in (
            ("OpenAI-Organization", "OPENAI_ORG_ID"),
            ("OpenAI-Project", "OPENAI_PROJECT_ID"),
        ):
            value = read(name)
            if value:
                headers[header] = value
    except (ValueError, TypeError):
        # A malformed route cannot acquire extra credential headers.
        pass
    return headers


def _endpoint_memo_key(normalized: str, api_key: object) -> tuple[str, str]:
    from agent.credential_persistence import fingerprint_secret_value
    # Callable (minted) keys are not fingerprinted here: doing so would mint on every cache hit.
    return normalized, (fingerprint_secret_value(api_key) or "") if isinstance(api_key, str) else ""


def catalog_identity(normalized: str, api_key: object):
    """Return the host category, eager headers, cache identity and replay permission."""
    from agent.model_metadata import _auth_headers

    # Official metadata is account/project-scoped, not just URL-scoped.
    # Never read a prior URL-only disk entry or cache an unbound account.
    try:
        official_openai = urlparse(normalized).hostname == "api.openai.com"
    except ValueError:
        official_openai = False
    headers = _auth_headers(api_key, base_url=normalized) if official_openai else None
    memo_key = _endpoint_memo_key(normalized, api_key)
    memo_allowed = True
    if official_openai:
        from agent.secret_scope import current_secret_scope, current_secret_scope_home, is_multiplex_active
        from hermes_constants import get_hermes_home, hermes_home_key
        account = [headers.get(name) for name in ("Authorization", "OpenAI-Organization", "OpenAI-Project")]
        home = current_secret_scope_home()
        # An unstamped routed scope is not a known profile identity. Do not share its catalog.
        if home is None and current_secret_scope() is None and not is_multiplex_active():
            home = str(get_hermes_home())
        memo_allowed = bool(all(account) and home)
        if memo_allowed:
            identity = ["official-openai-model-metadata-v1", hermes_home_key(home), *account]
            memo_key = (normalized, hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest())
    return official_openai, headers, memo_key, memo_allowed


class OpenAIAccountBindingError(ValueError):
    """Local account authority refusal; never a provider transport failure."""


def _openai_account_binding_refused(agent, error: Exception) -> bool:
    # The pinned SDK wraps a request-hook exception in APIConnectionError.
    # Only typed local causes (not error strings from a provider) can trigger this exit.
    pending = [error]
    seen = set()
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, OpenAIAccountBindingError):
            return True
        pending.extend((item.__cause__, item.__context__))
    # A transport error can precede a profile switch. Never rebuild a previously
    # scoped client from its stale primary snapshot after that switch.
    validate = getattr(getattr(agent, "client", None), "_hermes_openai_account_validate_scope", None)
    if callable(validate):
        try:
            validate()
        except OpenAIAccountBindingError:
            return True
    return False


def _bind_sdk_headers(client_kwargs: dict, scoped: dict, official: bool):
    """Canonicalize account defaults before the SDK merges case-sensitive overrides."""
    from openai import omit

    headers = dict(client_kwargs.get("default_headers") or {})
    accounts = ("OpenAI-Organization", "OpenAI-Project")
    inferred = any(scoped.get(name) for name in accounts)
    if official and inferred:
        if any(name.lower() == "authorization" and value != scoped.get("Authorization")
               for name, value in headers.items()):
            raise OpenAIAccountBindingError("OpenAI account binding mismatch")
        # Redundant equal defaults still risk multiple case-variant bearer values.
        headers = {name: value for name, value in headers.items() if name.lower() != "authorization"}
    for option, header in zip(("organization", "project"), accounts):
        matches = [name for name in headers if name.lower() == header.lower()]
        expected = scoped.get(header)
        if official:
            if any(headers[name] != expected for name in matches) or client_kwargs.get(option) not in (None, "", expected):
                raise OpenAIAccountBindingError("OpenAI account binding mismatch")
            for name in matches:
                headers.pop(name)
            client_kwargs[option] = expected or ""
            if not expected:
                headers[header] = omit
        else:
            # SDK default/header merge is case-sensitive before HTTPX construction.
            # Preserve explicit foreign values (including Omit), but canonicalize a
            # case-variant override into exactly one header.
            if matches:
                value = headers[matches[0]]
                if any(headers[name] != value for name in matches):
                    raise ValueError("Conflicting provider account headers")
                for name in matches:
                    headers.pop(name)
                headers[header] = value
            if client_kwargs.get(option) is None:
                client_kwargs[option] = ""
                if not matches:
                    headers[header] = omit
    if headers:
        client_kwargs["default_headers"] = headers
    else:
        client_kwargs.pop("default_headers", None)
    return accounts, inferred


def _scope_openai_sdk_account(agent, client_kwargs: dict, *, verify=True, owns_http_client=False):
    """Bind official native account headers to the actual request, not just SDK options."""
    from agent.model_metadata import _auth_headers, _normalize_base_url

    base = _normalize_base_url(str(client_kwargs.get("base_url", "") or ""))
    try:
        route = urlparse(base)
        official = (
            getattr(agent, "provider", "") == "openai-api"
            and _official_openai_origin(base)
            and not route.query and not route.fragment and route.path.rstrip("/") in ("", "/v1")
        )
    except (TypeError, ValueError):
        official = False
    key = client_kwargs.get("api_key")
    scoped = _auth_headers(key, base_url=base) if official and isinstance(key, str) else {}
    accounts, inferred = _bind_sdk_headers(client_kwargs, scoped, official)

    if not official:
        return

    # The official native service is canonical /v1 even if configured with its root.
    if route.path.rstrip("/") == "":
        client_kwargs["base_url"] = base + "/v1"
    client_kwargs["max_retries"] = 0  # a local authority refusal may not be retried inside SDK

    # Use only an exclusive HTTPX wrapper made by this constructor. Arbitrary
    # supplied clients may be shared with another SDK/profile; refuse without
    # mutating their hooks or closing them.
    from openai import DefaultHttpxClient
    http_client = client_kwargs.get("http_client")
    if http_client is not None and not owns_http_client:
        raise OpenAIAccountBindingError("OpenAI account transport ownership not verified")
    if http_client is None:
        http_client = DefaultHttpxClient(verify=verify)
        client_kwargs["http_client"] = http_client

    def validate_scope():
        if inferred and _auth_headers(key, base_url=base) != scoped:
            raise OpenAIAccountBindingError("OpenAI account binding mismatch")

    def guard(request):
        # HTTPX request hooks run per redirect hop, before dispatch. Allow only
        # the native primary model catalog or supported Chat/Responses endpoints.
        allowed = {
            ("GET", b"/v1/models"),
            ("POST", b"/v1/chat/completions"),
            ("POST", b"/v1/responses"),
        }
        if (not _official_openai_origin(str(request.url))
                or (request.method, request.url.raw_path.split(b"?", 1)[0]) not in allowed):
            raise OpenAIAccountBindingError("OpenAI account route mismatch")
        for header in accounts:
            expected = scoped.get(header)
            if request.headers.get_list(header) != ([expected] if expected else []):
                raise OpenAIAccountBindingError("OpenAI account binding mismatch")
        if inferred and request.headers.get_list("Authorization") != [scoped["Authorization"]]:
            raise OpenAIAccountBindingError("OpenAI account binding mismatch")
        validate_scope()

    try:
        hooks = http_client.event_hooks["request"]
        if any(getattr(hook, "_hermes_openai_account_guard", False) for hook in hooks):
            raise OpenAIAccountBindingError("OpenAI account transport already bound")
        guard._hermes_openai_account_guard = True
        hooks.append(guard)
    except Exception:
        # The owned wrapper is per-client; closing it does not close the shared
        # pool beneath the normal keepalive wrapper.
        with contextlib.suppress(Exception):
            http_client.close()
        raise
    return http_client, validate_scope


def build_primary_sdk_client(agent, client_kwargs: dict, httpx_verify):
    """Create the per-client transport and dispose it if construction fails."""
    from agent.agent_runtime_helpers import _ensure_copilot_headers

    owns_http_client = False
    if "http_client" not in client_kwargs:
        keepalive_http = agent._build_keepalive_http_client(client_kwargs.get("base_url", ""), verify=httpx_verify)
        if keepalive_http is not None:
            client_kwargs["http_client"] = keepalive_http
            owns_http_client = True
    # Retries belong to the outer conversation loop (honors Retry-After); SDK retries would
    # double-retry inside it. auxiliary_client keeps SDK retries as it isn't wrapped.
    # Delegate all rate-limit / 5xx retry to hermes's outer conversation loop, which honors Retry-After and
    # applies adaptive/jittered backoff. The OpenAI SDK default (max_retries=2) uses its own 1-2s backoff
    # that ignores Retry-After and double-retries inside our loop — the same deadlock the Anthropic clients
    # hit (#26293). This is the single chokepoint every primary OpenAI/aggregator client passes through
    # (init, switch_model, recovery, restore, request-scoped); auxiliary_client builds its own clients and
    # keeps SDK retries because it is NOT wrapped by the conversation loop.
    client_kwargs.setdefault("max_retries", 0)
    _ensure_copilot_headers(client_kwargs)
    # All primary construction and recovery paths must identify Hermes to the official Codex
    # endpoint, including snapshots with custom header overrides.
    from agent.codex_headers import apply_required_codex_headers
    apply_required_codex_headers(
        client_kwargs, access_token=client_kwargs.get("api_key", ""),
        base_url=str(client_kwargs.get("base_url", "")),
    )
    # ``process_bootstrap.OpenAI`` is a lazy SDK proxy; resolved at call time so tests can patch it.
    from agent import process_bootstrap
    scoped_transport = None
    try:
        scoped_transport = _scope_openai_sdk_account(
            agent, client_kwargs, verify=httpx_verify, owns_http_client=owns_http_client,
        )
        client = process_bootstrap.OpenAI(**client_kwargs)
        if scoped_transport is not None:
            client._hermes_openai_account_validate_scope = scoped_transport[1]
    except Exception:
        if scoped_transport is not None or owns_http_client:
            with contextlib.suppress(Exception):
                client_kwargs["http_client"].close()
        raise
    return client
