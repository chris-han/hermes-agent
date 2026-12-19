"""Dedicated platform model administrator identity and request-time role authority."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, Request

from agents import auth_db

MODEL_ADMIN_LOGIN = "semantier-model-admin"
MODEL_ADMIN_USER_ID = "semantier-platform-model-admin"
MODEL_ADMIN_BOOTSTRAP = "model-admin.v1"
MODEL_ADMIN_ROLE = "model_admin"
PLATFORM_ADMIN_ROLE = "platform_admin"
PLATFORM_ADMIN_USER_ID = "semantier-platform-admin"
PLATFORM_ADMIN_BOOTSTRAP = "platform-admin.v1"


def is_platform_admin(user: dict[str, Any] | None) -> bool:
    """The designated platform role must be persisted, active and rechecked."""
    return bool(
        user and not user.get("disabled")
        and user.get("status", "active") == "active"
        and (
            user.get("platform_role") == PLATFORM_ADMIN_ROLE
            or (isinstance(user.get("platform_roles"), list)
                and PLATFORM_ADMIN_ROLE in user["platform_roles"])
        )
    )


def bind_designated_platform_admin(username: str | None, password: str | None, *, expected_user_id: str | None = None) -> dict[str, str | None]:
    """Idempotently bind an EXISTING password-verified server-designated account.

    No account creation, password reset, organization membership or financial grant.
    The protected server environment is bootstrap input, not request-time authority.
    """
    if not username or not password:
        return {"status": "not_configured", "user_id": None}
    from agents.gateway_identity import authenticate_password_user
    with auth_db.identity_write_transaction():
        verified = authenticate_password_user(login_name=username, password=password)
        if not verified:
            return {"status": "credential_mismatch", "user_id": None}
        if expected_user_id is not None and verified.get("user_id") != expected_user_id:
            return {"status": "identity_mismatch", "user_id": None}
        users = auth_db.load_users()
        matches = [
            u for u in users.values()
            if isinstance(u, dict)
            and str(u.get("password_login_name", "")).casefold() == username.casefold()
        ]
        if len(matches) != 1 or matches[0].get("user_id") != verified.get("user_id"):
            return {"status": "identity_mismatch", "user_id": None}
        user = matches[0]
        if user.get("disabled") or user.get("status", "active") != "active":
            return {"status": "identity_inactive", "user_id": None}
        roles = user.get("platform_roles", [])
        if not isinstance(roles, list) or any(not isinstance(role, str) for role in roles):
            return {"status": "role_record_invalid", "user_id": None}
        if PLATFORM_ADMIN_ROLE not in roles:
            user["platform_roles"] = sorted(set((*roles, PLATFORM_ADMIN_ROLE)))
            auth_db.save_users(users)
            return {"status": "bound", "user_id": user["user_id"]}
        return {"status": "preserved", "user_id": user["user_id"]}


def is_model_admin(user: dict[str, Any] | None) -> bool:
    return bool(
        user
        and (user.get("platform_role") == MODEL_ADMIN_ROLE or is_platform_admin(user))
        and not user.get("disabled")
        and user.get("status", "active") == "active"
    )


def is_org_admin(user: dict[str, Any] | None, organization_id: str | None) -> bool:
    """Current active owner/admin within exactly one governed organization."""
    if (not isinstance(user, dict) or not organization_id or user.get("disabled")
            or user.get("status", "active") != "active"):
        return False
    from agents.model_gateway.account_sync_store import _member
    if not _member(user, organization_id):
        return False
    memberships = user.get("organization_memberships")
    if isinstance(memberships, list):
        exact = [m for m in memberships if isinstance(m, dict)
                 and m.get("organization_id") == organization_id]
        if exact:
            return len(exact) == 1 and exact[0].get("member_role") in {"owner", "admin"}
    return user.get("organization_id") == organization_id and user.get("member_role") in {"owner", "admin"}


def require_org_admin(request: Request):
    from agents.webapi.deps import require_authenticated_context
    from agents.gateway_identity import get_user_record
    context = require_authenticated_context(request)
    if not is_org_admin(get_user_record(context.user_id), context.organization_id):
        raise HTTPException(403, "Current organization administrator required")
    return context


def require_model_admin(request: Request):
    """Recheck current governed identity on every platform administration request."""
    from agents.webapi.deps import require_authenticated_context
    from agents.gateway_identity import get_user_record

    context = require_authenticated_context(request)
    user = get_user_record(context.user_id)
    if not is_model_admin(user):
        raise HTTPException(403, "Platform model administrator required")
    return context


def bootstrap_model_admin(*, password: str) -> dict[str, str]:
    """Create the dedicated model-only administrator through the Identity owner."""
    return _bootstrap_admin(
        login=MODEL_ADMIN_LOGIN, password=password, user_id=MODEL_ADMIN_USER_ID,
        marker_key="model_admin_bootstrap", marker=MODEL_ADMIN_BOOTSTRAP,
        role=MODEL_ADMIN_ROLE,
    )


def bootstrap_configured_platform_admin(env) -> dict[str, str]:
    """Create the server-designated platform administrator once."""
    import re

    from agents.offer_admin import DESIGNATION
    from agents.tenant_secret_policy import resolve_secret

    login = (env.get("SEMANTIER_ADMIN_USERNAME") or "").strip().lower()
    if not 3 <= len(login) <= 32 or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", login):
        raise ValueError("Configure a canonical password login in SEMANTIER_ADMIN_USERNAME")
    secret = resolve_secret("SEMANTIER_ADMIN_PASSWORD", workspace_env=None,
                            platform_env=env, auth_cache=None)
    if not secret:
        raise ValueError("Configure the platform administrator password")
    return _bootstrap_admin(
        login=login, password=secret.value, user_id=PLATFORM_ADMIN_USER_ID,
        marker_key="platform_admin_bootstrap", marker=PLATFORM_ADMIN_BOOTSTRAP,
        role=PLATFORM_ADMIN_ROLE, offer_designation=DESIGNATION,
    )


def _bootstrap_admin(*, login, password, user_id, marker_key, marker, role,
                     offer_designation=None) -> dict[str, str]:
    if not 12 <= len(password) <= 256 or password != password.strip():
        raise ValueError("Initial password must contain 12–256 characters without outer whitespace")
    from agents.gateway_identity import (
        ensure_workspace_paths, hash_local_password, verify_local_password_hash,
    )

    auth_db.ensure_auth_db()
    with auth_db.identity_write_transaction():
        users = auth_db.load_users()
        matches = [
            user for user in users.values()
            if user.get("user_id") == user_id
            or str(user.get("password_login_name") or "").casefold() == login
        ]
        if matches:
            user = matches[0]
            if (len(matches) != 1 or user.get("user_id") != user_id
                    or user.get(marker_key) != marker
                    or user.get("password_login_name") != login):
                raise ValueError("Administrator identity collision; no elevation performed")
            if role == PLATFORM_ADMIN_ROLE:
                if not is_platform_admin(user) or user.get("offer_admin_designation") != offer_designation:
                    raise ValueError("Platform administrator authority was changed; bootstrap will not restore it")
                if not verify_local_password_hash(user.get("password_hash") or "", password):
                    raise ValueError("Configured password does not match the existing administrator")
            status = "preserved"
        else:
            now = datetime.now(timezone.utc).isoformat()
            user = {
                "user_id": user_id,
                "workspace_id": user_id,
                "workspace_slug": "user-" + user_id,
                "name": login,
                "password_login_name": login,
                "password_hash": hash_local_password(password),
                "auth_provider": "password",
                "platform_role": role,
                marker_key: marker,
                "profile_completed_at": now,
                "created_at": now,
                "updated_at": now,
            }
            if offer_designation:
                user["offer_admin_designation"] = offer_designation
            if auth_db.is_postgresql():
                from agents.auth_db_postgres import provision_personal_signup
                provision_personal_signup(user)
            else:
                auth_db.insert_password_user(user)
            status = "created"
    ensure_workspace_paths(user["workspace_id"])
    return {"status": status, "login": login, "user_id": user["user_id"]}


def bind_configured_platform_admin(env, *, expected_user_id: str):
    """Protected host operation; secrets come only from server configuration."""
    from agents.tenant_secret_policy import resolve_secret
    if not expected_user_id:
        raise ValueError('Expected existing user ID required')
    secret = resolve_secret('SEMANTIER_ADMIN_PASSWORD', workspace_env=None,
                            platform_env=env, auth_cache=None)
    return bind_designated_platform_admin(env.get('SEMANTIER_ADMIN_USERNAME'),
        secret.value if secret else None, expected_user_id=expected_user_id)


def main():
    import argparse
    import json
    import os
    parser = argparse.ArgumentParser(description='Bind the existing password-verified designated platform administrator; no user creation or financial changes.')
    parser.add_argument('--bind-designated-admin', action='store_true', required=True)
    parser.add_argument('--expected-user-id', required=True)
    args = parser.parse_args()
    if not auth_db.is_postgresql():
        parser.error('Host binding requires the explicitly configured PostgreSQL identity owner')
    result = bind_configured_platform_admin(os.environ, expected_user_id=args.expected_user_id)
    print(json.dumps(result))
    return 0 if result['status'] in {'bound', 'preserved'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
