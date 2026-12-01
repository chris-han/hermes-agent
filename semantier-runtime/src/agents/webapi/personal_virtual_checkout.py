"""Serve the selected DEVELOPMENT virtual checkout from the existing Identity host."""

import json
import os
from types import SimpleNamespace

from fastapi import HTTPException, Request

from agents.model_gateway.store import GatewayStore
from agents.webapi import billing_commerce_routes as routes
from billing.commerce import CommerceService
from billing.store import BillingStore


_FIELDS = ("user_id", "workspace_id", "organization_id", "account_id")
_PREFIX = "/api/billing/commerce/"


async def personal_catalog(request: Request):
    try:
        _, checkout, _, _ = await routes.actor_accounts(request, purchase=True)
    except HTTPException as error:
        if error.status_code not in {401, 403}:
            raise
        return CommerceService(None).catalog()
    return checkout.catalog()


def install_personal_virtual_checkout(app):
    raw = os.environ.get("SEMANTIER_CN_VIRTUAL_CHECKOUT_SCOPE")
    dsn = os.environ.get("SEMANTIER_BILLING_COMMERCE_DATABASE_URL")
    if not raw and not dsn:
        return
    if (
        not raw or not dsn or os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
        or os.environ.get("SEMANTIER_MODEL_GATEWAY_EXECUTION_BACKEND") != "embedded_sdk"
        or any(os.environ.get(name, "").lower() in {"production", "prod"} for name in ("NODE_ENV", "ENVIRONMENT"))
    ):
        raise RuntimeError("Scoped virtual checkout requires its DEVELOPMENT scope and Billing credential")
    if dsn == os.environ.get("SEMANTIER_DATABASE_URL"):
        raise RuntimeError("Identity and virtual checkout require separate database credentials")
    scope = json.loads(raw)
    if not isinstance(scope, dict) or set(scope) != set(_FIELDS) or any(
        not isinstance(scope[key], str) or not 0 < len(scope[key]) <= 200 for key in _FIELDS
    ):
        raise ValueError("Invalid personal virtual checkout scope")
    billing = BillingStore(dsn, os.environ.get("SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA", "semantier_billing"))
    app.state.personal_virtual_checkout = SimpleNamespace(
        enabled=True, store=GatewayStore(dsn), billing=billing,
        commerce=CommerceService(billing, development=True, personal_virtual_checkout=True),
        checkout_scope=tuple(scope[key] for key in _FIELDS),
    )
    app.add_api_route(_PREFIX + "catalog", personal_catalog, methods=["GET"])
    for route, handler in (
        ("quotes", routes.quotes),
        ("orders", routes.create_order),
        ("orders/{order_id}/payment-attempts", routes.start_payment),
        ("orders/{order_id}/payment-attempts/{attempt_id}/simulate", routes.simulate_payment),
    ):
        app.add_api_route(_PREFIX + route, handler, methods=["POST"])


async def require_personal_virtual_checkout_role(app):
    checkout = getattr(app.state, "personal_virtual_checkout", None)
    if checkout is None:
        return
    import psycopg

    from agents.auth_db_postgres import _dsn

    endpoint_sql = "SELECT current_database(), inet_server_addr(), inet_server_port(), session_user"
    async with await psycopg.AsyncConnection.connect(_dsn(), connect_timeout=5) as identity:
        identity_endpoint = await (await identity.execute(endpoint_sql)).fetchone()
    async with await psycopg.AsyncConnection.connect(checkout.billing.dsn, connect_timeout=5) as billing:
        billing_endpoint = await (await billing.execute(endpoint_sql)).fetchone()
        required = await (await billing.execute("""
            SELECT current_user=session_user
              AND NOT (r.rolsuper OR r.rolcreaterole OR r.rolcreatedb OR r.rolreplication OR r.rolbypassrls)
              AND NOT has_database_privilege(current_user,current_database(),'CREATE')
              AND NOT has_table_privilege(current_user,'semantier_identity.users','INSERT,UPDATE,DELETE')
              AND NOT has_table_privilege(current_user,%s,'INSERT,UPDATE,DELETE')
              AND has_table_privilege(current_user,%s,'INSERT')
              AND has_table_privilege(current_user,%s,'INSERT')
            FROM pg_roles r WHERE r.rolname=current_user
        """, tuple(f"{checkout.billing.schema}.{table}" for table in (
            "invocations", "commerce_orders", "ledger_entries",
        )))).fetchone()
    if (
        identity_endpoint is None or billing_endpoint is None or not required or not required[0]
        or identity_endpoint[:3] != billing_endpoint[:3] or identity_endpoint[3] == billing_endpoint[3]
    ):
        raise RuntimeError("Personal virtual checkout requires a restricted separate Billing role")
