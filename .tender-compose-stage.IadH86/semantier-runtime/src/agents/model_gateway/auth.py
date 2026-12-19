"""Resolve SDK credentials against current governed identity and explicit grants."""
from dataclasses import dataclass
from urllib.parse import urlsplit
from fastapi import HTTPException, Request
from agents.webapi.deps import require_route_authorization
from agents.route_policy import RouteAuthorizationClass


@dataclass(frozen=True)
class GatewayActor:
    user_id: str
    organization_id: str
    workspace_id: str
    permissions: frozenset[str]
    token_id: str | None = None
    account_id: str | None = None
    currency: str | None = None
    client_namespace: str | None = None
    model_scope: tuple[str,...] | None = None


def current_membership(user_id, organization_id, workspace_id):
    from agents.gateway_identity import get_user_record, get_user_membership_for_organization
    user = get_user_record(user_id)
    membership = get_user_membership_for_organization(user_id=user_id, organization_id=organization_id)
    return bool(
        user and not user.get('disabled') and user.get('status', 'active') == 'active'
        and user.get('workspace_id') == workspace_id
        and membership and membership.get('membership_status') == 'active'
    )


def csrf(request: Request):
    origin = request.headers.get('origin')
    expected = urlsplit(str(request.base_url))
    if not origin or (urlsplit(origin).scheme,urlsplit(origin).netloc) != (expected.scheme,expected.netloc):
        raise HTTPException(403, 'same-origin mutation required')
    if request.headers.get('x-semantier-csrf') != '1':
        raise HTTPException(403, 'CSRF header required')


async def actor_for(request: Request, service, permission: str, *, browser_only=False, self_billing=False):
    if not service or not service.enabled:
        raise HTTPException(503, 'model gateway disabled')
    header = request.headers.get('authorization', '')
    if header.startswith('Bearer ') and not browser_only:
        token = await service.store.token(header[7:])
        if not token:
            raise HTTPException(401, 'invalid gateway credential')
        uid, org, ws = token['user_id'],token['organization_id'],token['workspace_id']
        permissions = set(token['permissions']) & await service.store.permissions(org,uid)
        tid = token['token_id']
        model_scope=tuple(token['model_scope']) if token.get('model_scope') is not None else None
        aid, currency = token.get('account_id'), token.get('currency')
        client_namespace = None
        if aid is not None:
            async with await service.store._connection() as connection:
                access = await (await connection.execute("SELECT 1 FROM semantier_gateway.account_access WHERE organization_id=%s AND account_id=%s AND currency=%s AND user_id=%s AND status='ACTIVE'", (org, aid, currency, uid))).fetchone()
                device = await (await connection.execute('SELECT context FROM semantier_gateway.device_connections WHERE token_id=%s', (tid,))).fetchone()
                if device:
                    from contracts.model_gateway import canonical_hash
                    client_namespace=canonical_hash([device['context']['runtime_ref'],device['context']['profile_ref']])
            if not access:
                raise HTTPException(403, 'current account access required')
    else:
        if getattr(request.app.state, 'model_gateway_native_only', False):
            from agents.auth_session import SESSION_VERIFY_KEY_ENV
            import os
            if not os.environ.get(SESSION_VERIFY_KEY_ENV):
                raise HTTPException(401, 'Protected session verification required')
        ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.TENANT_MEMBER,
                                          route_hint=f'{request.method} {request.url.path}')
        uid, org, ws = ctx.user_id,ctx.organization_id,ctx.workspace_id
        if request.method not in {'GET','HEAD'}:
            csrf(request)
        if self_billing is True:
            # Work organization is not a payer selector. Derive the financial
            # context only from this user's unique current governed binding.
            if not current_membership(uid, org, ws):
                raise HTTPException(403, 'current active membership required')
            from agents.model_gateway.account_sync_store import resolve_self_account
            rows = await service.store.self_account_rows(
                GatewayActor(uid, org, ws, frozenset()), service.billing.schema)
            account = resolve_self_account(rows,
                organization_id=rows[0]['organization_id'] if rows else org)
            org = account['organization_id']
        # Catalog requests assert work context; Billing/selection assert the
        # financial context returned by the authoritative customer catalog.
        asserted_context = ctx.organization_id if self_billing == 'workspace' else org
        asserted_org=request.headers.get('x-semantier-organization-id')
        if asserted_org is not None and asserted_org!=asserted_context:
            raise HTTPException(409,'organization context changed; refresh before continuing')
        permissions = await service.store.permissions(org,uid)
        tid = None
        aid, currency, client_namespace = None, None, None
        model_scope=None
    if not org or not current_membership(uid,org,ws):
        raise HTTPException(403, 'current active membership required')
    if tid is None:
        # Authenticated customers can inspect their own Billing by default.
        # Account resolution remains scoped separately; bearer credentials never
        # inherit browser defaults or expand their current explicit grants.
        permissions |= {'billing:read', 'usage:read_self'}
    required={permission} if isinstance(permission,str) else set(permission)
    if not required & permissions:
        raise HTTPException(403, 'explicit '+ ' or '.join(sorted(required))+' permission required')
    return GatewayActor(uid,org,ws,frozenset(permissions),tid,aid,currency,client_namespace,model_scope)
