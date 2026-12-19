"""Browser-only commerce commands, separately authorized native read projection."""
import asyncio
import os
from urllib.parse import urlsplit
from fastapi import APIRouter, HTTPException, Request
from agents.model_gateway.auth import actor_for
from agents.webapi.model_gateway_routes import gateway
from billing.commerce import configured
from contracts.billing import BillingError

router=APIRouter(prefix='/api/billing/commerce',tags=['billing-commerce'])

def commerce(request):
    owner = getattr(request.app.state, 'personal_virtual_checkout', None)
    if owner is not None:
        return owner, owner.commerce
    service=gateway(request)
    if not service or not service.billing: raise HTTPException(503,'billing unavailable')
    return service,configured(service.billing)

async def permitted_account_rows(service,actor,*,manage=False):
    return await service.store.account_rows(actor,service.billing.schema,manage=manage)


async def select_account_row(service,actor,aid=None,currency=None,*,manage=False):
    from agents.model_gateway.account_sync_store import resolve_self_account
    rows=await service.store.self_account_rows(actor,service.billing.schema)
    row=resolve_self_account(rows,organization_id=actor.organization_id,account_id=aid,currency=currency)
    # Credential binding is another validation, never a cardinality filter.
    resolve_self_account([row],organization_id=actor.organization_id,
        account_id=getattr(actor,'account_id',None),currency=getattr(actor,'currency',None))
    if manage and row.get('role') not in {'owner','billing_admin'}:raise HTTPException(403,'billing_management_required')
    return row


async def actor_accounts(request,*,manage=False,purchase=False):
    service,c=commerce(request)
    actor=await actor_for(request,service,'billing:manage' if manage else {'billing:read','billing:manage'},browser_only=manage or purchase,self_billing=not manage)
    expected = getattr(service, 'checkout_scope', None)
    if expected is not None:
        if not purchase or (actor.user_id, actor.workspace_id, actor.organization_id) != expected[:3]:
            raise HTTPException(403, 'personal virtual checkout is not authorized')

    rows=[await select_account_row(service,actor,request.query_params.get('account_id'),request.query_params.get('currency'),manage=manage)]
    if expected is not None and (rows[0]['account_id'], rows[0]['currency']) != (expected[3], 'CNY'):
        raise HTTPException(403, 'personal virtual checkout payer changed')
    return service,c,actor,[{**{k:v for k,v in row.items() if k not in {'role','binding_valid'}},'can_purchase':actor.token_id is None and row['funding']=='SEMANTIER_CREDITS' and row['currency']=='CNY'} for row in rows]

async def scoped(request,aid=None,*,manage=False,purchase=False):
    service,c,actor,rows=await actor_accounts(request,manage=manage,purchase=purchase)
    row=await select_account_row(service,actor,aid,request.query_params.get('currency'),manage=manage)
    expected = getattr(service, 'checkout_scope', None)
    if expected is not None and (row['account_id'], row['currency']) != (expected[3], 'CNY'):
        raise HTTPException(403, 'personal virtual checkout payer changed')
    if purchase and (row['funding']!='SEMANTIER_CREDITS' or row['currency']!='CNY'):
        raise HTTPException(409,'account_ineligible_for_purchase')
    return c,actor,row['account_id']

async def body(request,fields,optional=()):
    try: value=await request.json()
    except ValueError as exc: raise HTTPException(422,'JSON object required') from exc
    if not isinstance(value,dict) or not set(fields)<=set(value) or set(value)-set(fields)-set(optional): raise HTTPException(422,'explicit supported fields required')
    if any(not isinstance(value[f],str) or not 0<len(value[f])<=512 for f in value if f!='confirmed'):
        raise HTTPException(422,'bounded string fields required')
    return value

async def run(awaitable):
    try:return await awaitable
    except BillingError as exc: raise HTTPException(404,'billing object unavailable') from exc
    except ValueError as exc: raise HTTPException(409,str(exc)) from exc

@router.get('/catalog')
async def catalog(request:Request):
    # Public pricing remains available without gateway, session or onboarding.
    return configured(None).catalog()

@router.get('/model-rates')
async def published_model_rates(request:Request):
    service, _ = commerce(request)
    return await service.billing.published_model_prices()


@router.get('/accounts')
async def accounts(request:Request):
    _,_,_,rows=await actor_accounts(request)
    return {'data':rows}

@router.get('/self-account')
async def self_account(request:Request):
    _,_,_,rows=await actor_accounts(request)
    return {'data':rows[0]}

async def preference_account(request, service=None):
    if service is None:
        service, _ = commerce(request)
    actor = await actor_for(request, service, 'billing:read', browser_only=True, self_billing=True)
    row = await select_account_row(service, actor)
    return service, actor, row


@router.get('/model-preference')
async def model_preference(request: Request):
    from agents.gateway_identity import get_user_record
    _, actor, row = await preference_account(request)
    user = await asyncio.to_thread(get_user_record, actor.user_id)
    return {'account_id': row['account_id'], 'model': (user or {}).get('model_preference')}


@router.post('/model-preference')
async def save_model_preference(request: Request):
    return await _save_model_preference(request)


async def save_protected_model_preference(request: Request):
    from types import SimpleNamespace
    from agents.auth_db_postgres import _dsn
    from agents.model_gateway.store import GatewayStore
    from billing.store import BillingStore

    dsn = _dsn()
    schema = os.environ.get("SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA", "semantier_billing")
    service = SimpleNamespace(
        enabled=True, store=GatewayStore(dsn),
        billing=BillingStore(dsn, schema, restricted_publication_reads=True),
    )
    return await _save_model_preference(request, service)


async def _save_model_preference(request, service=None):
    from agents.gateway_identity import set_user_model_preference

    service, actor, row = await preference_account(request, service)
    value = await body(request, {'model', 'customer_price_version', 'expected_account_id', 'expected_user_id'})
    if value['expected_account_id'] != row['account_id'] or value['expected_user_id'] != actor.user_id:
        raise HTTPException(409, 'Billing identity changed; refresh before choosing')
    published = await service.billing.published_model_prices()
    matches = [p for p in published['data'] if p['model_id'] == value['model']
               and p.get('offer_state') == 'PUBLISHED' and p.get('modality') == 'chat'
               and p['currency'] == row['currency']
               and p['customer_price_version'] == value['customer_price_version']]
    if len(matches) != 1:
        raise HTTPException(409, 'Published model price changed or unavailable; refresh before choosing')
    try:
        await asyncio.to_thread(set_user_model_preference, actor.user_id, value['model'])
    except ValueError as exc:
        raise HTTPException(409, 'Model preference unavailable') from exc
    return {'account_id': row['account_id'], 'model': value['model']}


@router.post('/quotes')
async def quotes(request:Request):
    b=await body(request,{'account_id','product_id'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    # The default is this browser checkout. A Windows origin requires the
    # server's current, account-bound device intent; a surface header is ignored.
    surface='workspace'
    intent=request.query_params.get('intent_ref')
    if intent:
        service=gateway(request)
        from agents.model_gateway.device_connections import DeviceConnections
        ring=getattr(getattr(service,'account_sync_store',None),'keyring',None)
        device=await DeviceConnections(service.store,ring,billing_schema=service.billing.schema).browser(intent,a)
        if device['data'].get('account_id')!=aid or device['status'] not in {'pending','approved','claimed','installed'}:
            raise HTTPException(403,'Current account-bound device intent required')
        surface='windows'
    from agents.operations_commerce import commerce_actor
    with commerce_actor(a.user_id,surface):
        return await run(c.quote(a.organization_id,aid,b['product_id']))

@router.post('/orders')
async def create_order(request:Request):
    b=await body(request,{'account_id','quote_id','idempotency_key','confirmed'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.order(a.organization_id,aid,b['quote_id'],b['idempotency_key'],b['confirmed']))

@router.get('/orders')
async def list_orders(request:Request,account_id:str|None=None):
    c,a,aid=await scoped(request,account_id)
    return {'data':await run(c.orders(a.organization_id,aid))}

async def _account_readiness(request, actor, account_id):
    from agents.gateway_identity import account_provisioning_for_user

    app_state = getattr(request.scope.get("app"), "state", None)
    return await asyncio.to_thread(
        account_provisioning_for_user, user_id=actor.user_id,
        organization_id=actor.organization_id, workspace_id=actor.workspace_id,
        account_id=account_id,
        workspace_files_owned=not getattr(app_state, "separate_workspace_filesystem", False),
    )


@router.get('/orders/{order_id}')
async def get_order(request: Request, order_id: str, account_id: str | None = None):
    return await _order_detail(request, order_id, account_id, read_only=False)


async def read_order(request: Request, order_id: str, account_id: str | None = None):
    return await _order_detail(request, order_id, account_id, read_only=True)


async def _order_detail(request, order_id, account_id, *, read_only):
    commerce_service, actor, selected_account = await scoped(request, account_id)
    load = commerce_service.read_order if read_only else commerce_service.get_order
    order = await run(load(actor.organization_id, selected_account, order_id))
    readiness = await _account_readiness(request, actor, selected_account)
    if readiness is not None:
        order["account_provisioning"] = readiness
    return order


@router.post('/orders/{order_id}/test-payment')
async def test_payment(request:Request,order_id:str):
    b=await body(request,{'account_id','method'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.test_payment(a.organization_id,aid,order_id,b['method']))

@router.post('/orders/{order_id}/payment-attempts')
async def start_payment(request:Request,order_id:str):
    b=await body(request,{'account_id','method'},optional={'language'})
    if b.get('language','en') not in {'en','zh'}:raise HTTPException(422,'unsupported language')
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.start_payment(a.organization_id,aid,order_id,b['method'],language=b.get('language','en')))

@router.post('/orders/{order_id}/payment-attempts/{attempt_id}/simulate')
async def simulate_payment(request:Request,order_id:str,attempt_id:str):
    b=await body(request,{'account_id','outcome'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.resolve_payment(a.organization_id,aid,order_id,attempt_id,b['outcome']))

@router.get('/state')
async def state(request:Request,account_id:str|None=None):
    return await _state(request, account_id, read_only=False)


async def read_state(request:Request,account_id:str|None=None):
    return await _state(request, account_id, read_only=True)


async def _state(request, account_id, *, read_only):
    c,a,aid=await scoped(request,account_id)
    result=await run(c.state(a.organization_id,aid,read_only=read_only))
    readiness = await _account_readiness(request, a, aid)
    if readiness is not None:result['account_provisioning']=readiness
    portal=os.getenv('SEMANTIER_BILLING_PORTAL_URL','')
    p=urlsplit(portal)
    valid=(p.scheme=='https' or (p.scheme=='http' and p.hostname in {'localhost','127.0.0.1'})) and bool(p.netloc) and not p.username and not p.password and p.path in {'','/'} and not p.query and not p.fragment
    result['portal']={'url':portal.rstrip('/') if valid else None}
    selected = await select_account_row(gateway(request), a, aid)
    if selected['funding'] == 'CUSTOMER_CLOUD' and 'billing:manage' not in a.permissions:
        result['usage']['known_cost'] = None
    can_manage = selected['can_manage']
    result['capabilities']={'can_read_usage':bool({'usage:read_self','usage:read_org'}&a.permissions),'can_manage_billing':can_manage,'can_open_portal':bool(valid),'can_charge':False,'can_change_plan':False,'can_auto_top_up':False}
    return result


@router.post('/notifications/{method}')
async def channel_notification(request:Request,method:str):
    # Channel signatures authenticate this public edge; no browser return path.
    _,c=commerce(request)
    payload=bytearray()
    async for part in request.stream():
        payload.extend(part)
        if len(payload)>65536:raise HTTPException(413,'notification too large')
    await run(c.notify(method,dict(request.headers),bytes(payload)))
    from fastapi.responses import PlainTextResponse, JSONResponse
    return PlainTextResponse('success') if method=='alipay' else JSONResponse({'code':'SUCCESS','message':'成功'})

@router.post('/orders/{order_id}/payment-attempts/{attempt_id}/query')
async def query_channel(request:Request,order_id:str,attempt_id:str):
    b=await body(request,{'account_id'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.query_channel_payment(a.organization_id,aid,order_id,attempt_id))

@router.post('/orders/{order_id}/payment-attempts/{attempt_id}/close')
async def close_channel(request:Request,order_id:str,attempt_id:str):
    b=await body(request,{'account_id'})
    c,a,aid=await scoped(request,b['account_id'],purchase=True)
    return await run(c.query_channel_payment(a.organization_id,aid,order_id,attempt_id,close=True))
