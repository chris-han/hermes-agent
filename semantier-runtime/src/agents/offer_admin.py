"""Designated Offer Admin binding in the existing governed identity owner."""
from fastapi import HTTPException, Request

DESIGNATION='semantier.offer-admin.v1'


def _designated_user(users, username):
    found = [
        user for user in users.values()
        if str(user.get('password_login_name', '')).casefold() == username.strip().casefold()
    ]
    if len(found) != 1:
        return None, 'identity_mapping_unavailable'
    user = found[0]
    if user.get('disabled') or user.get('status', 'active') != 'active':
        return None, 'identity_unavailable'
    return user, 'bound'


def bind_designated_admin(username):
    """Explicit server bootstrap; resolve an existing identity, never create/reset users."""
    if not isinstance(username, str) or not username.strip():
        return {'status': 'not_configured', 'user_id': None}
    from agents import auth_db

    with auth_db.identity_write_transaction():
        users = auth_db.load_users()
        user, status = _designated_user(users, username)
        if user is None:
            return {'status': status, 'user_id': None}
        if user.get('offer_admin_designation') != DESIGNATION:
            user['offer_admin_designation'] = DESIGNATION
            auth_db.save_users(users)
        return {'status': status, 'user_id': user['user_id']}


def offer_admin_identity(service):
    if service is None:
        return {}
    if not getattr(service, 'offer_admin_verifier_only', False):
        return getattr(service, 'offer_admin_identity', {})
    username = service.offer_admin_username
    if not username or not username.strip():
        return {'status': 'not_configured', 'user_id': None}
    from agents.auth_db import load_users

    user, status = _designated_user(load_users(), username)
    if user is None:
        return {'status': status, 'user_id': None}
    if user.get('offer_admin_designation') != DESIGNATION:
        return {'status': 'designation_required', 'user_id': None}
    return {'status': status, 'user_id': user['user_id']}


def require_offer_admin(request: Request):
    from agents.webapi.deps import require_authenticated_context
    from agents.gateway_identity import get_user_record
    from agents.model_gateway.auth import csrf
    ctx=require_authenticated_context(request)
    service=getattr(request.app.state,'model_gateway',None)
    designated = offer_admin_identity(service)
    user=get_user_record(ctx.user_id)
    if (request.headers.get('authorization') or designated.get('user_id')!=ctx.user_id
            or not user or user.get('offer_admin_designation')!=DESIGNATION
            or user.get('disabled') or user.get('status','active')!='active'):
        raise HTTPException(403,'Designated Offer Admin required')
    if request.method not in {'GET','HEAD'}:csrf(request)
    return ctx
