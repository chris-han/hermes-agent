"""One protected, isolated ECS DEVELOPMENT owner. Never exposed as an HTTP route."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

DEVELOPMENT_OWNER_LOGIN = "ecs-development-owner"
_REQUEST_FIELDS = {"login", "password", "expected_database", "expected_role"}
_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_MAX_REQUEST_BYTES = 4096


def validate_request(request: object) -> dict:
    if not isinstance(request, dict) or set(request) != _REQUEST_FIELDS:
        raise ValueError("Exact private DEVELOPMENT owner request required")
    if request["login"] != DEVELOPMENT_OWNER_LOGIN:
        raise ValueError("Reserved ECS DEVELOPMENT owner login required")
    password = request["password"]
    if not isinstance(password, str) or not 16 <= len(password) <= 256 or password.strip() != password:
        raise ValueError("Private DEVELOPMENT password length invalid")
    for key in ("expected_database", "expected_role"):
        value = request[key]
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value) or value in {"root", "postgres"}:
            raise ValueError("Exact nonprivileged canonical database and Identity role required")
    return request


def _verify_database_owner(request: dict) -> None:
    from agents.auth_db import is_postgresql
    from agents.auth_db_postgres import connection

    if not is_postgresql():
        raise PermissionError("Protected PostgreSQL Identity owner required")
    with connection() as conn:
        facts = conn.execute(
            """SELECT current_database() AS database,current_user AS role,session_user AS login,
                      rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls AS privileged,
                      has_table_privilege(current_user,'semantier_identity.users','INSERT')
                      AND has_table_privilege(current_user,'semantier_identity.organizations','INSERT')
                      AND has_function_privilege(current_user,
                          'semantier_identity.provision_workspace_storage(text,text)','EXECUTE') AS signup_owner
                 FROM pg_roles WHERE rolname=current_user"""
        ).fetchone()
    if (not facts or facts["database"] != request["expected_database"]
            or facts["role"] != request["expected_role"] or facts["login"] != facts["role"]
            or facts["privileged"] or not facts["signup_owner"]):
        raise PermissionError("Connected owner differs from the protected signup writer")


def _validate_owner(user: dict, disposition: str) -> dict:
    from agents.auth_db import load_organizations
    from agents.auth_db_postgres import connection
    from agents.gateway_identity import _organization_memberships, list_organization_members
    from agents.operations_admin import is_operations_admin

    user_id = user.get("user_id")
    workspace_id = user.get("workspace_id")
    organization_id = "personal-" + str(user_id)
    organization = load_organizations().get(organization_id)
    memberships = _organization_memberships(user)
    if (
        not user_id or workspace_id != user_id or user.get("password_login_name") != DEVELOPMENT_OWNER_LOGIN
        or user.get("organization_id") != organization_id
        or not organization or organization.get("created_by") != user_id
        or organization.get("kind") != "personal" or organization.get("dataset_type") != "DEVELOPMENT"
        or organization.get("allow_self_join") is not False or len(memberships) != 1
        or memberships[0].get("organization_id") != organization_id
        or memberships[0].get("membership_status") != "active"
        or memberships[0].get("member_role") != "owner"
        or memberships[0].get("sharing_enabled") is not False or is_operations_admin(user)
    ):
        raise PermissionError("Existing login is not the isolated DEVELOPMENT owner; no reclassification")
    if [member["user_id"] for member in list_organization_members(organization_id)
            if member["membership_status"] == "active"] != [user_id]:
        raise PermissionError("DEVELOPMENT owner organization is not isolated")
    root = os.environ.get("SEMANTIER_WORKSPACES_ROOT")
    if not root or not Path(root).is_absolute():
        raise PermissionError("Canonical hosted workspace root required")
    with connection() as conn:
        payer = conn.execute(
            """SELECT organization_id,account_id FROM semantier_identity.gateway_projection_intents
                 WHERE user_id=%s""", (user_id,)
        ).fetchone()
        if not payer or payer["organization_id"] != organization_id:
            raise PermissionError("Canonical DEVELOPMENT payer binding unavailable")
        access = conn.execute(
            """SELECT user_id,account_id,role,status FROM semantier_gateway.account_access
                 WHERE organization_id=%s AND status='ACTIVE'""",
            (organization_id,)
        ).fetchall()
        binding = conn.execute(
            """SELECT 1 FROM semantier_identity.workspace_runtime_bindings b
                 WHERE b.user_id=%s AND b.workspace_id=%s
                 AND b.hermes_home=%s AND b.tenant_id=%s
                 AND b.source_store_id='workspace-native-'||b.workspace_id""",
            (user_id, workspace_id, str(Path(root) / workspace_id), organization_id)
        ).fetchone()
        if (len(access) != 1 or access[0]["user_id"] != user_id
                or access[0]["account_id"] != payer["account_id"]
                or access[0]["role"] != "owner" or not binding):
            raise PermissionError("Canonical DEVELOPMENT owner access or Workspace binding unavailable")
    return {"result": "DEVELOPMENT_OWNER_READY", "disposition": disposition,
            "user_id": user_id, "workspace_id": workspace_id, "organization_id": organization_id,
            "payer_id": payer["account_id"], "dataset_type": "DEVELOPMENT", "member_role": "owner"}


def bootstrap_development_owner(request: object) -> dict:
    """Verify the private owner before mutation; reuse only the exact valid account."""
    from agents.auth_db_postgres import load_password_users
    from agents.gateway_identity import authenticate_password_user, _register_password_user

    request = validate_request(request)
    _verify_database_owner(request)
    existing = [u for u in load_password_users()
                if str(u.get("password_login_name") or "") == DEVELOPMENT_OWNER_LOGIN]
    if existing:
        if len(existing) != 1:
            raise PermissionError("Ambiguous reserved login; no mutation")
        user = authenticate_password_user(login_name=request["login"], password=request["password"])
        if not user:
            raise PermissionError("Existing reserved login credential refused; no reset")
        return _validate_owner(user, "reused")
    # The canonical registration transaction owns creation of Identity, personal
    # organization, payer and Workspace; the DEV flag is never accepted by HTTP.
    user = _register_password_user(login_name=request["login"], password=request["password"],
                                   development_owner=True)
    return _validate_owner(user, "created")


def main() -> int:
    try:
        data = sys.stdin.buffer.read(_MAX_REQUEST_BYTES + 1)
        if len(data) > _MAX_REQUEST_BYTES:
            raise ValueError("Private request too large")
        result = bootstrap_development_owner(json.loads(data))
    except (ValueError, PermissionError, OSError, RuntimeError):
        print("DEVELOPMENT owner bootstrap refused; no credential details emitted", file=sys.stderr)
        return 1
    except Exception:
        # Database/operational exceptions may contain private data or DSNs.
        print("DEVELOPMENT owner bootstrap failed; verify retained owner state before retry", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
