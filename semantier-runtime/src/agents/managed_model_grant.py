"""Resolve the confirmed model for hosted managed execution."""

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import re
from uuid import NAMESPACE_URL, uuid5

import httpx


# A signed Main lookup includes SessionDB and Billing authority checks. Keep its
# read allowance inside the existing 90-second private Core Chat operation.
_SIGNED_MAIN_GRANT_TIMEOUT = 70

# The protected catalog performs Identity and Billing checks before returning metadata.
_MODEL_METADATA_TIMEOUT = httpx.Timeout(25, connect=4)


class ModelMetadataUnavailable(RuntimeError):
    """Safe diagnostic for a temporary failure at the protected catalog."""

    code = "cloud_metadata_unavailable"

    def __init__(self, cause: str):
        super().__init__("Protected model metadata is temporarily unavailable.")
        self.diagnostics = {
            "error_source": "client", "http_status": None,
            "operation": "GET /api/cloud-provider/model-info", "cause": cause,
        }


@dataclass(frozen=True)
class ManagedModelGrant:
    model: str
    account_id: str
    revision: str
    gateway: str
    token: str = field(repr=False)

    @property
    def binding(self):
        return {"model": self.model, "account_id": self.account_id, "capability_revision": self.revision}

    @property
    def route(self):
        return {"provider": "custom", "model": self.model, "base_url": "http://127.0.0.1:6170/v1"}

    def _read_model_profile(self):
        try:
            with httpx.Client(timeout=_MODEL_METADATA_TIMEOUT, trust_env=False, follow_redirects=False) as client:
                response = client.get(
                    self.gateway.removesuffix("/v1") + "/api/cloud-provider/model-info",
                    params={"model": self.model, "account_id": self.account_id},
                    headers={"Authorization": "Bearer " + self.token},
                )
        except httpx.RequestError as error:
            raise ModelMetadataUnavailable(type(error).__name__) from None
        if response.status_code >= 500:
            raise ModelMetadataUnavailable(f"HTTP_{response.status_code}")
        response.raise_for_status()
        return response.json()

    def prepare_completion(self, payload, *, run_id, work_id):
        from agents.model_gateway.capabilities import managed_chat_request

        if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,199}", value)
               for value in (run_id, work_id)):
            raise ValueError("Invalid managed model correlation")
        if payload.get("model") != self.model:
            raise PermissionError("Managed model identity changed")
        profile = self._read_model_profile()
        if not isinstance(profile, dict) or profile.get("id") != self.model:
            raise PermissionError("Managed model identity changed")
        if not self.account_id or profile.get("account_id") != self.account_id:
            raise PermissionError("Managed model payer changed")
        body = {key: value for key, value in payload.items() if key not in {"extra_headers", "extra_body"}}
        wire = managed_chat_request(body, profile, revision=self.revision)
        # Preserve existing idempotency keys across host upgrades and lost acknowledgements.
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        return wire, {
            "Idempotency-Key": str(uuid5(NAMESPACE_URL, f"hermes:{work_id}:{run_id}:{digest}")),
            "X-Semantier-Session-Id": work_id,
            "X-Semantier-Task-Id": work_id,
            "X-Semantier-Run-Id": run_id,
            "X-Semantier-Root-Run-Id": run_id,
            "X-Semantier-Purpose": "chat",
            "X-Semantier-Account-Id": self.account_id,
            "X-Semantier-Capability-Revision": self.revision,
            "Authorization": "Bearer " + self.token,
        }


def resolve_managed_model_grant(context):
    from agent.secret_scope import build_profile_secret_scope
    from agents.model_gateway.selection import protected_workspace_inference_url
    from hermes_cli.config import read_user_config_raw
    from runtime_paths import bind_workspace_env

    with bind_workspace_env(context.hermes_home):
        model = read_user_config_raw().get("model")
        if (not isinstance(model, dict) or model.get("provider") != "semantier-cloud"
                or model.get("organization_id") != context.organization_id):
            raise PermissionError("Confirmed Workspace Cloud model required")
        selected, payer, revision, key_env = (model.get(key) for key in (
            "default", "account_id", "capability_revision", "key_env",
        ))
        if (not all(isinstance(value, str) and value for value in (selected, payer, revision, key_env))
                or not key_env.startswith("HERMES_CUSTOM_SEMANTIER_CLOUD_")):
            raise PermissionError("Confirmed Workspace model payer and grant required")
        token = build_profile_secret_scope(context.hermes_home).get(key_env)
        if not isinstance(token, str) or not token.startswith("smg_"):
            raise PermissionError("Scoped Workspace model credential unavailable")
    return ManagedModelGrant(selected, payer, revision, protected_workspace_inference_url() + "/v1", token)


def request_managed_model_grant(context, work_id):
    """Fetch the current assignment over the private Application socket."""
    import socket
    from services.filex_mount_control import APPLICATION_UID, _peer_uid

    scope = {key: getattr(context, key) for key in _SCOPE_FIELDS}
    session_hash = getattr(context, "session_token_hash", None)
    if session_hash is not None:
        scope["session"] = [session_hash, context.session_issued_at]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(10)
            client.connect(str(_grant_socket()))
            if _peer_uid(client) != APPLICATION_UID:
                raise PermissionError("Unexpected managed model grant peer")
            client.sendall(json.dumps({**scope, "work_id": work_id}).encode() + b"\n")
            if session_hash is not None:
                client.settimeout(_SIGNED_MAIN_GRANT_TIMEOUT + 2)
            with client.makefile("rb") as response:
                packet = response.readline(8193)
        if len(packet) > 8192:
            raise ValueError
        data = json.loads(packet)
        if (not isinstance(data, dict) or set(data) != {"model", "account_id", "revision", "token"}
                or any(not isinstance(value, str) or not value for value in data.values())
                or not data["token"].startswith("smg_")):
            raise ValueError
    except (OSError, ValueError, TypeError):
        raise PermissionError("Current managed model grant unavailable") from None
    from agents.model_gateway.selection import protected_workspace_inference_url

    return ManagedModelGrant(gateway=protected_workspace_inference_url() + "/v1", **data)


_SCOPE_FIELDS = ("user_id", "workspace_id", "workspace_slug", "organization_id")


def _grant_socket() -> Path:
    from services.filex_mount_control import APPLICATION_SOCKET

    configured = os.environ.get("SEMANTIER_MANAGED_MODEL_GRANT_SOCKET")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError("Managed model grant socket requires an absolute path")
        return path
    return APPLICATION_SOCKET.with_name("managed-model.sock")


def ordinary_core_chat_work(work):
    return set(work) == {"instruction", "conversation_id", "turn_id"} and all(
        isinstance(value, str) and value for value in work.values()
    )


def _core_chat_grant(context, work_id, work, session):
    from agents.auth_db import is_session_revoked
    from agents.auth_db_postgres import connection
    from agents.auth_session import session_cookie_max_age, session_issue_time
    from agents.model_gateway.task_authority import split_inference, task_invocation_scope
    from services.core_conversation_service import CoreConversationService

    if (not split_inference() or session is None
            or not 0 <= session_issue_time() - session[1] < session_cookie_max_age()
            or is_session_revoked(session[0])):
        raise PermissionError("Current signed Core Chat session required")
    conversation = CoreConversationService()._load(context, work["conversation_id"])
    if not any(
        turn["id"] == work["turn_id"] and turn["work_id"] == work_id
        and turn["instruction"] == work["instruction"] and turn["state"] in {"accepted", "running"}
        and not any(turn.get(key) for key in ("connector", "native_origin", "release_run_id"))
        for turn in conversation["turns"]
    ):
        raise PermissionError("Managed model grant requires the retained Core Chat turn")
    grant = resolve_managed_model_grant(context)
    with connection() as db:
        if not task_invocation_scope(db, context, account_id=grant.account_id):
            raise PermissionError("Current canonical Core Chat payer required")
    return grant


def _current_grant(scope, work_id, session=None, *, require_native=False, core_chat_only=False):
    from agents.corework_execution import scheduler_storage
    from agents.wingman_delegation import (
        require_wingman_enabled, resolve_delegation_runtime,
    )
    from services.core_conversation_service import CoreConversationService
    from services.core_scheduled_work_service import live_context
    from services.core_work_service import CoreWorkService

    context = live_context(scope, hosted=True)
    if any(getattr(context, key) != value for key, value in scope.items()):
        raise PermissionError("Managed model Workspace changed")
    with scheduler_storage(context, workspace=True):
        work = CoreWorkService()._load(context, work_id)["input"]
        if ordinary_core_chat_work(work):
            grant = _core_chat_grant(context, work_id, work, session)
            return {key: getattr(grant, key) for key in ("model", "account_id", "revision", "token")}
        if core_chat_only:
            raise PermissionError("Managed model grant requires ordinary Core Chat work")
        require_wingman_enabled(context)
        if work.get("connector") != "weixin_pc":
            raise PermissionError("Managed model grant requires current WeChat work")
        binding = work.get("native_origin")
        if binding is not None:
            conversation = CoreConversationService()._load(context, work["conversation_id"])
            if not any(
                turn["id"] == work["turn_id"] and turn.get("work_id") == work_id
                and turn.get("native_origin") == binding
                for turn in conversation["turns"]
            ):
                raise PermissionError("Managed model grant requires the retained Wingman turn")
    if binding is None:
        if require_native:
            raise PermissionError("Retained signed Wingman work required")
        grant = resolve_managed_model_grant(context)
    else:
        if session is None:
            raise PermissionError("Current signed Core Chat session required for the retained Main assignment")
        # The trusted Worker resolved this metadata from the verified Core Chat
        # token. The Main reader still checks revocation, expiry and membership.
        context = replace(context, session_token_hash=session[0], session_issued_at=session[1])
        origin = binding["original_conversation"]
        model, route = resolve_delegation_runtime(context, origin)
        grant = ManagedModelGrant(model, route["account_id"], route["capability_revision"],
                                  route["base_url"], route["api_key"])
    return {key: getattr(grant, key) for key in ("model", "account_id", "revision", "token")}


def configured_managed_model_owner():
    import os

    owner = json.loads(os.environ["SEMANTIER_MANAGED_MODEL_OWNER"])
    if (not isinstance(owner, dict) or set(owner) != set(_SCOPE_FIELDS) - {"workspace_slug"}
            or any(not isinstance(value, str) or not 0 < len(value) <= 256 for value in owner.values())):
        raise ValueError("Exact managed model owner required")
    return owner


async def listen_managed_model_grants(*, core_chat_only=False):
    """Serve grants to the independent trusted worker, outside its task sandbox."""
    import asyncio
    import os
    import stat

    from fastapi import HTTPException
    from psycopg.errors import ConnectionTimeout
    from services.filex_mount_control import AGENT_UID, _peer_uid

    owner = None if core_chat_only else configured_managed_model_owner()

    async def serve(reader, writer):
        try:
            if _peer_uid(writer.get_extra_info("socket")) != AGENT_UID:
                return
            async with asyncio.timeout(10):
                scope = json.loads(await reader.readline())
            if not isinstance(scope, dict):
                return
            session = scope.pop("session", None)
            if session is not None:
                if (not isinstance(session, list) or len(session) != 2
                        or not isinstance(session[0], str) or not re.fullmatch(r"[0-9a-f]{64}", session[0])
                        or type(session[1]) is not int):
                    return
                session = tuple(session)
            if (set(scope) != {*_SCOPE_FIELDS, "work_id"}
                    or any(not isinstance(value, str) or not 0 < len(value) <= 256
                           for value in scope.values())):
                return
            require_native = owner is None or any(scope[key] != value for key, value in owner.items())
            # Keep the incumbent owner for detached work that has no signed Main session.
            if require_native and session is None:
                return
            work_id = scope.pop("work_id")
            async with asyncio.timeout(_SIGNED_MAIN_GRANT_TIMEOUT if session is not None else 10):
                try:
                    grant = await asyncio.to_thread(
                        _current_grant, scope, work_id, session, require_native=require_native,
                        core_chat_only=core_chat_only,
                    )
                except ConnectionTimeout:
                    if session is None:
                        raise
                    # Retry the read within the original deadline and revalidate the full scope.
                    grant = await asyncio.to_thread(
                        _current_grant, scope, work_id, session, require_native=require_native,
                        core_chat_only=core_chat_only,
                    )
                writer.write(json.dumps(grant).encode() + b"\n")
                await writer.drain()
        except (ConnectionTimeout, HTTPException, KeyError, OSError, RuntimeError, ValueError):
            return
        finally:
            writer.close()
            await writer.wait_closed()

    path = _grant_socket()
    if path.exists() or path.is_symlink():
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
            raise PermissionError("Unexpected managed model grant socket owner")
        path.unlink()
    listener = await asyncio.start_unix_server(serve, path=path, limit=4096)
    path.chmod(0o666)  # Linux peer credentials enforce the worker UID.
    return listener
