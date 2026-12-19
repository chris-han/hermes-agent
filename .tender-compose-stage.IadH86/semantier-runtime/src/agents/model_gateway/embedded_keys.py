"""Operator facade over Semantier client tokens, never supplier/native keys."""
from datetime import datetime,timedelta,timezone
from fastapi import HTTPException


async def create(service,actor,body):
    if not isinstance(body,dict) or set(body)-{'key_alias','models','user_id','account_id','currency','expires_in_seconds'}:
        raise HTTPException(422,'bounded client key fields required')
    from agents.gateway_identity import get_user_record
    from agents.model_gateway.auth import current_membership,GatewayActor
    user=body.get('user_id');account=body.get('account_id');currency=body.get('currency')
    if any(not isinstance(x,str) or not 1<=len(x)<=200 for x in (user,account,currency)):
        raise HTTPException(422,'explicit owner and account required')
    record=get_user_record(user)
    if not record or not current_membership(user,actor.organization_id,record['workspace_id']):
        raise HTTPException(403,'current key owner membership required')
    permissions=await service.store.permissions(actor.organization_id,user)
    if 'model:invoke' not in permissions:raise HTTPException(403,'key owner cannot invoke models')
    target=GatewayActor(user,actor.organization_id,record['workspace_id'],frozenset(permissions),account_id=account,currency=currency)
    if not await service.store.account_rows(target,service.billing.schema):raise HTTPException(403,'key owner account unavailable')
    models=body.get('models')
    allowed={d.deployment_id for d in await service.authorized_deployments(target)}
    if not isinstance(models,list) or not 1<=len(models)<=100 or not all(isinstance(m,str) for m in models):
        raise HTTPException(422,'explicit model scope required')
    if not set(models)<=allowed:raise HTTPException(403,'foreign model scope')
    seconds=body.get('expires_in_seconds',3600)
    if type(seconds) is not int or not 60<=seconds<=2592000:raise HTTPException(422,'expiry must be 60..2592000 seconds')
    label=body.get('key_alias')
    if not isinstance(label,str) or not 1<=len(label.strip())<=120:raise HTTPException(422,'bounded key alias required')
    issued=await service.store.issue(organization_id=actor.organization_id,user_id=user,
        workspace_id=record['workspace_id'],permissions=sorted(permissions&{'model:invoke','usage:read_self','billing:read'}),
        expires_at=datetime.now(timezone.utc)+timedelta(seconds=seconds),account_id=account,currency=currency,
        model_scope=models,label=label.strip())
    await service.store.audit(actor.organization_id,actor.user_id,'client_key.create',issued['token_id'])
    return issued  # Reveal this new client secret once; never return a supplier credential.


async def revoke(service,actor,token_id):
    async with await service.store._connection() as c:
        selected=await (await c.execute('SELECT user_id FROM semantier_gateway.tokens WHERE organization_id=%s AND token_id=%s AND model_scope IS NOT NULL',(actor.organization_id,token_id))).fetchone()
    if not selected or not await service.store.revoke(actor.organization_id,selected['user_id'],token_id):
        raise HTTPException(404,'client key not found')
    await service.store.audit(actor.organization_id,actor.user_id,'client_key.revoke',token_id)
    return {'revoked':True}
