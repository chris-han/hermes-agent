from fastapi import APIRouter,Request,Depends
from agents.model_platform_admin import require_model_admin
from agents.model_gateway.auth import actor_for as _tenant_actor_for, GatewayActor


async def actor_for(request, service, permission, *, browser_only=False):
    """Resolve platform-admin target organization without impersonating its members.

    Legacy model administrators retain their old, organization-scoped grants.
    A platform_admin may explicitly administer an existing foreign organization,
    but never gains its customer token or payer identity.
    """
    from agents.model_platform_admin import is_platform_admin, is_org_admin
    from agents.gateway_identity import get_user_record, _load_organizations
    from agents.webapi.deps import require_authenticated_context
    from agents.model_gateway.auth import csrf
    if not service or not service.enabled:
        raise HTTPException(503, 'model gateway disabled')
    ctx = require_authenticated_context(request)
    user = get_user_record(ctx.user_id)
    # Model administration never grants a customer's inference credential.
    if request.url.path == '/api/admin/model-gateway/keys' or request.url.path.startswith('/api/admin/model-gateway/keys/'):
        if request.query_params.getlist('organization_id') not in ([], [ctx.organization_id]):
            raise HTTPException(403, 'Foreign organization is unavailable')
        return await _tenant_actor_for(request, service, permission, browser_only=browser_only)
    if not is_platform_admin(user):
        if not request.url.path.startswith('/api/organization/model-gateway/'):
            return await _tenant_actor_for(request, service, permission, browser_only=browser_only)
        if not is_org_admin(user, ctx.organization_id):
            raise HTTPException(403, 'Current organization administrator required')
        if request.query_params.getlist('organization_id') not in ([], [ctx.organization_id]):
            raise HTTPException(403, 'Foreign organization is unavailable')
        if request.method not in {'GET', 'HEAD'}:
            csrf(request)
        return GatewayActor(ctx.user_id, ctx.organization_id, ctx.workspace_id,
                            frozenset({'provider_credentials:manage', 'billing:manage'}))
    if request.method not in {'GET', 'HEAD'}:
        csrf(request)
    targets = request.query_params.getlist('organization_id')
    if len(targets) > 1:
        raise HTTPException(400, 'one target organization required')
    organization_id = targets[0] if targets else ctx.organization_id
    if (not isinstance(organization_id, str) or not organization_id
            or organization_id not in _load_organizations()):
        raise HTTPException(404, 'target organization unavailable')
    return GatewayActor(
        user_id=ctx.user_id,
        organization_id=organization_id,
        workspace_id=ctx.workspace_id,
        permissions=frozenset({'provider_credentials:manage', 'billing:manage'}),
    )
from agents.model_gateway.admin import AdminFacade,provider_credential_prefix
from agents.webapi.model_gateway_routes import gateway

router=APIRouter(prefix='/api/admin/model-gateway',tags=['model-gateway-admin'],
    dependencies=[Depends(require_model_admin)])


@router.get('/models')
async def model_gateway_admin_models(request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    return await AdminFacade(service).models(actor)


@router.post('/models')
async def model_gateway_admin_model_create(request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    return await AdminFacade(service).mutate_model(actor,await request.json())


@router.delete('/models/{model_id}')
async def model_gateway_admin_model_delete(model_id: str,request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    return await AdminFacade(service).mutate_model(actor,{'id':model_id,**({'revision':request.query_params['revision']} if 'revision' in request.query_params else {})},delete=True)


@router.get('/keys')
async def model_gateway_admin_keys(request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    return await AdminFacade(service).keys(actor)


@router.post('/keys')
async def model_gateway_admin_key_create(request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    return await AdminFacade(service).create_key(actor,await request.json())


@router.delete('/keys/{token_id}')
async def model_gateway_admin_key_revoke(token_id: str,request: Request):
    service=gateway(request);actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    if getattr(service.proxy,'execution_backend',None)!='embedded_sdk':
        raise HTTPException(503,'Semantier client key management unavailable')
    from agents.model_gateway.embedded_keys import revoke
    return await revoke(service,actor,token_id)


@router.get('/usage')
async def model_gateway_admin_usage(request: Request):
    service=gateway(request)
    query=dict(request.query_params)
    try:
        limit=int(query.pop('limit','50')); offset=int(query.pop('offset','0'))
        if not 1 <= limit <= 100 or not 0 <= offset <= 1000000:
            raise ValueError('invalid platform usage pagination')
        rows=await service.billing.platform_usage(limit=limit+1,offset=offset,filters=query)
    except (ValueError,TypeError):
        raise HTTPException(422,'invalid platform usage query') from None
    return {'data':rows[:limit], 'scope':'PLATFORM',
            'page':{'limit':limit,'offset':offset,'has_more':len(rows)>limit},
            'native_spend_basis':'operational_estimate','financial_authority':'semantier'}


@router.get('/context')
async def model_gateway_admin_context(request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    from agents.gateway_identity import get_user_organization_context
    current=get_user_organization_context(actor.user_id) or {}
    deployments=[d for d in await service.store.deployments(actor.organization_id) if d.enabled]
    async with await service.store._connection() as c:
        key_owners=await (await c.execute('''SELECT x.user_id,x.account_id,x.currency,
            COALESCE(u.payload_json::jsonb->>'name',u.payload_json::jsonb->>'password_login_name',x.user_id) AS label
            FROM semantier_gateway.account_access x JOIN semantier_identity.users u USING(user_id)
            WHERE x.organization_id=%s AND x.status='ACTIVE' ORDER BY x.user_id,x.account_id,x.currency LIMIT 100''',(actor.organization_id,))).fetchall()
    from agents.model_gateway.service import response_cache_policy
    import os
    cache_policy=response_cache_policy(getattr(service.proxy,'execution_backend',None), os.environ.get('SEMANTIER_RESPONSE_CACHE_POLICY_VERSION',''))
    return {'response_cache_policy':cache_policy,'user_id':actor.user_id,'organization_id':actor.organization_id,
            'organization':{'id':actor.organization_id,'display_name':current.get('organization_name')},
            'permissions':sorted(actor.permissions),
            'provider_credential_prefix':'os.environ/'+provider_credential_prefix(actor.organization_id),
            'allowed_key_models':[d.proxy_model for d in deployments],
            'key_model_options':[{'id':d.deployment_id,'label':d.alias,'account_id':d.account_id,'currency':d.currency} for d in deployments],
            'key_owners':key_owners}


@router.post('/models/{model_id}/update')
async def model_gateway_admin_model_update(model_id: str,request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    body=await request.json()
    from fastapi import HTTPException
    if not isinstance(body,dict) or not isinstance(body.get('model_info',{}),dict) or body.get('model_info',{}).get('id',model_id)!=model_id:
        raise HTTPException(422,'model identity mismatch')
    body['model_info']={**body.get('model_info',{}),'id':model_id}
    return await AdminFacade(service).mutate_model(actor,body)


@router.post('/models/{model_id}/block')
async def model_gateway_admin_model_block(model_id: str,request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    body=await request.json() if await request.body() else {}
    if not isinstance(body,dict) or set(body)-{'revision'}:raise HTTPException(422,'expected revision required')
    return await AdminFacade(service).set_model_blocked(actor,model_id,True,expected_revision=body.get('revision'))


@router.post('/models/{model_id}/unblock')
async def model_gateway_admin_model_unblock(model_id: str,request: Request):
    service=gateway(request); actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    body=await request.json() if await request.body() else {}
    if not isinstance(body,dict) or set(body)-{'revision'}:raise HTTPException(422,'expected revision required')
    return await AdminFacade(service).set_model_blocked(actor,model_id,False,expected_revision=body.get('revision'))


async def _route_restore_scope(request: Request,model_id: str):
    service=gateway(request)
    actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    if 'billing:manage' not in actor.permissions:
        raise HTTPException(403,'explicit billing management grant required')
    if getattr(service.proxy,'execution_backend',None)!='embedded_sdk':
        raise HTTPException(503,'embedded route restoration unavailable')
    if not await service.store.owns(actor.organization_id,'model',model_id):
        raise HTTPException(404,'model unavailable')
    managed={(r['account_id'],r['currency']) for r in await service.store.account_rows(actor,service.billing.schema,manage=True) if r['can_manage']}
    routes=[d for d in await service.store.deployments(actor.organization_id)
            if d.native_model_id==model_id and not d.enabled and (d.account_id,d.currency) in managed]
    return service,actor,routes


@router.get('/models/{model_id}/routes')
async def model_gateway_admin_restore_routes(model_id: str,request: Request):
    _,_,routes=await _route_restore_scope(request,model_id)
    return {'data':[{'deployment_id':d.deployment_id,'alias':d.alias,'revision':d.revision,
                     'account_id':d.account_id,'currency':d.currency,'region':d.region,'max_cost':str(d.max_cost),
                     'customer_price_version':d.customer_price_version,'supplier_price_version':d.supplier_price_version,
                     'fx_version':d.fx_version,'capabilities':list(d.capabilities),
                     'model_version':d.model_version,'version_status':d.version_status,
                     'capability_profile':d.capability_profile} for d in routes]}


@router.get('/models/{model_id}/route-options')
async def model_gateway_admin_route_options(model_id: str,request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    if 'billing:manage' not in actor.permissions:raise HTTPException(403,'explicit billing management grant required')
    if getattr(service.proxy,'execution_backend',None)!='embedded_sdk':raise HTTPException(503,'embedded route creation unavailable')
    if not await service.store.owns(actor.organization_id,'model',model_id):raise HTTPException(404,'model unavailable')
    model=await service.proxy.registry.get(actor.organization_id,model_id)
    accounts=[r for r in await service.store.account_rows(actor,service.billing.schema,manage=True) if r['can_manage']]
    prices=await service.store.route_price_options(actor.organization_id,service.billing.schema,model)
    if request.url.path.startswith('/api/organization/model-gateway/'):
        prices={**prices,'supplier':[]}
    return {'accounts':accounts,'prices':prices}


async def _write_managed_route(model_id: str,request: Request,*,rebind_id=None):
    """Create or explicitly rebind an account-scoped route."""
    from dataclasses import replace
    from decimal import Decimal,InvalidOperation
    import hashlib
    from uuid import uuid4
    from contracts.model_gateway import Deployment,native_fingerprint
    service=gateway(request)
    actor=await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    if 'billing:manage' not in actor.permissions:raise HTTPException(403,'explicit billing management grant required')
    if getattr(service.proxy,'execution_backend',None)!='embedded_sdk':raise HTTPException(503,'embedded route creation unavailable')
    if not await service.store.owns(actor.organization_id,'model',model_id):raise HTTPException(404,'model unavailable')
    try:body=await request.json()
    except ValueError:raise HTTPException(422,'bounded route fields required') from None
    fields={'alias','account_id','currency','region','max_cost','customer_price_version','supplier_price_version','expected_model_revision','capabilities'}
    if rebind_id is not None:fields.add('expected_route_revision')
    if not isinstance(body,dict) or not fields<=set(body) or set(body)-fields-{'fx_version','model_version','version_status','capability_profile'}:raise HTTPException(422,'bounded route fields required')
    if 'model_version' in body and (not isinstance(body['model_version'],str) or not 1<=len(body['model_version'])<=128
            or not body['model_version'].isascii() or any(c.isspace() for c in body['model_version'])):
        raise HTTPException(422,'bounded ASCII model version required')
    if 'version_status' in body and (not isinstance(body['version_status'],str) or body['version_status'] not in {'PINNED','UNRESOLVED'}):
        raise HTTPException(422,'explicit model version status required')
    if 'capability_profile' in body:
        from agents.model_gateway.capabilities import validate_overrides
        if not isinstance(body['capability_profile'],dict):raise HTTPException(422,'explicit capability profile object required')
        try:validate_overrides(body['capability_profile'])
        except ValueError as error:raise HTTPException(422,str(error)) from None
    for key in ('alias','account_id','currency','region','expected_model_revision',*(['expected_route_revision'] if rebind_id is not None else [])):
        value=body[key]
        if not isinstance(value,str) or not 1<=len(value)<=128 or not value.isascii() or any(c.isspace() for c in value):
            raise HTTPException(422,'bounded ASCII route identifiers required')
    for key in ('customer_price_version','supplier_price_version','fx_version'):
        value=body.get(key)
        if value is not None and (not isinstance(value,str) or not 1<=len(value)<=128 or not value.isascii() or any(c.isspace() for c in value)):
            raise HTTPException(422,'bounded price version required')
    caps=body['capabilities']
    if not isinstance(caps,list) or not caps or not all(isinstance(c,str) and c in {'chat','stream','tools','vision','reasoning','structured_output'} for c in caps) or len(caps)!=len(set(caps)):
        raise HTTPException(422,'bounded model capabilities required')
    try:
        if not isinstance(body['max_cost'],str) or len(body['max_cost'])>32:raise ValueError()
        maximum=Decimal(body['max_cost'])
        if not maximum.is_finite() or maximum<=0:raise ValueError()
    except (ValueError,InvalidOperation):raise HTTPException(422,'positive decimal cost bound required') from None
    accounts=await service.store.account_rows(actor,service.billing.schema,manage=True)
    account=next((row for row in accounts if row['can_manage'] and (row['account_id'],row['currency'])==(body['account_id'],body['currency'])),None)
    if not account:raise HTTPException(404,'account unavailable')
    existing=None
    if rebind_id is not None:
        existing=next((row for row in await service.store.deployments(actor.organization_id) if row.deployment_id==rebind_id
            and row.native_model_id==model_id and not row.enabled and (row.account_id,row.currency,row.alias)==(body['account_id'],body['currency'],body['alias'])),None)
        if not existing:raise HTTPException(404,'route unavailable')
        if existing.revision!=body['expected_route_revision']:raise HTTPException(409,'route changed; refresh')
    model=await service.proxy.registry.get(actor.organization_id,model_id)
    info=model.get('model_info') or {};params=model.get('litellm_params') or {}
    if info.get('blocked') is not False or info.get('revision')!=body['expected_model_revision']:
        raise HTTPException(409,'physical model changed or blocked')
    native=params.get('model','')
    if not isinstance(native,str):raise HTTPException(409,'physical provider unavailable')
    credential=params.get('api_key')
    if not isinstance(credential,str) or not credential.startswith('os.environ/'+provider_credential_prefix(actor.organization_id)):
        raise HTTPException(409,'server credential reference unavailable')
    provider=next((name for name,prefix in [('dashscope','dashscope/'),('ark','volcengine/'),('azure','azure/'),('bedrock','bedrock/')] if native.startswith(prefix)),None)
    if provider is None:raise HTTPException(409,'physical provider unavailable')
    version_status=body.get('version_status',existing.version_status if existing else 'UNRESOLVED')
    model_version=body.get('model_version',existing.model_version if existing else None)
    if existing and existing.version_status=='PINNED' and version_status!='PINNED':
        raise HTTPException(409,'pinned route requires an explicit replacement model version')
    if version_status=='PINNED' and (not model_version or model_version!=(info.get('model_version') or params.get('model_version'))):
        raise HTTPException(409,'declare the current physical model version before rebinding')
    if existing and existing.capability_profile and existing.provider_model_id!=native and 'capability_profile' not in body:
        raise HTTPException(409,'changed physical model requires an explicit replacement capability profile')
    profile=body.get('capability_profile',existing.capability_profile if existing else None)
    try:
        route=Deployment(deployment_id=rebind_id or 'route-'+uuid4().hex,organization_id=actor.organization_id,alias=body['alias'],
            proxy_model=model['model_name'],revision='route-'+uuid4().hex,config_fingerprint=native_fingerprint(model),
            account_id=body['account_id'],funding=account['funding'],currency=body['currency'],max_cost=maximum,
            provider=provider,region=body['region'],protocol='openai_chat_completions',credential_binding_id='server-ref-'+hashlib.sha256(credential.encode()).hexdigest(),
            native_model_id=model_id,provider_model_id=native,customer_price_version=body['customer_price_version'],
            supplier_price_version=body['supplier_price_version'],fx_version=body.get('fx_version'),capabilities=tuple(caps),
            model_version=model_version,version_status=version_status,capability_profile=profile)
        if existing is not None:
            route=replace(existing,proxy_model=route.proxy_model,revision=route.revision,config_fingerprint=route.config_fingerprint,
                max_cost=route.max_cost,provider=route.provider,region=route.region,credential_binding_id=route.credential_binding_id,
                provider_model_id=route.provider_model_id,customer_price_version=route.customer_price_version,
                supplier_price_version=route.supplier_price_version,fx_version=route.fx_version,capabilities=route.capabilities,
                model_version=route.model_version,version_status=route.version_status,capability_profile=route.capability_profile,enabled=True)
            await service.store.rebind_for_account_manager(route,billing_schema=service.billing.schema,actor_user_id=actor.user_id,
                actor_workspace_id=actor.workspace_id,expected_route_revision=body['expected_route_revision'])
        else:
            await service.store.bind_for_account_manager(route,billing_schema=service.billing.schema,actor_user_id=actor.user_id,actor_workspace_id=actor.workspace_id)
    except PermissionError:raise HTTPException(403,'route or tariff authorization changed') from None
    except ValueError:raise HTTPException(409,'route cannot be created; refresh and retry') from None
    return {'deployment_id':route.deployment_id,'alias':route.alias,'revision':route.revision,'account_id':route.account_id,'currency':route.currency}


@router.post('/models/{model_id}/routes')
async def model_gateway_admin_create_route(model_id: str,request: Request):
    return await _write_managed_route(model_id,request)


@router.post('/models/{model_id}/routes/{deployment_id}/rebind')
async def model_gateway_admin_rebind_route(model_id: str,deployment_id: str,request: Request):
    return await _write_managed_route(model_id,request,rebind_id=deployment_id)


@router.post('/models/{model_id}/routes/{deployment_id}/restore')
async def model_gateway_admin_restore_route(model_id: str,deployment_id: str,request: Request):
    service,actor,routes=await _route_restore_scope(request,model_id)
    if not any(d.deployment_id==deployment_id for d in routes):raise HTTPException(404,'route unavailable')
    try:body=await request.json()
    except ValueError:raise HTTPException(422,'expected route and model revisions required') from None
    if (not isinstance(body,dict) or set(body)!={'expected_route_revision','expected_model_revision'}
            or any(not isinstance(v,str) or not 1<=len(v)<=128 or not v.isascii() or any(c.isspace() for c in v) for v in body.values())):
        raise HTTPException(422,'expected route and model revisions required')
    try:
        return await service.store.restore_unchanged_route_for_account_manager(
            organization_id=actor.organization_id,deployment_id=deployment_id,actor_user_id=actor.user_id,
            expected_route_revision=body['expected_route_revision'],expected_model_revision=body['expected_model_revision'],
            billing_schema=service.billing.schema,actor_workspace_id=actor.workspace_id)
    except PermissionError:raise HTTPException(403,'account manager authorization changed') from None
    except ValueError:raise HTTPException(409,'route cannot be restored; refresh or use server provisioning') from None


@router.get('/provider-fields')
async def model_gateway_admin_provider_fields(request: Request):
    service=gateway(request); await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    data=await service.proxy.operation('GET','/public/providers/fields')
    return [row for row in data if row.get('litellm_provider') in {'azure','bedrock','volcengine','dashscope'}]


@router.get('/model-cost-map')
async def model_gateway_admin_model_cost_map(request: Request):
    service=gateway(request); await actor_for(request,service,'provider_credentials:manage',browser_only=True)
    data=await service.proxy.operation('GET','/public/litellm_model_cost_map',params={'catalog_only':'true'})
    return {name:row for name,row in data.items() if isinstance(row,dict) and row.get('litellm_provider') in {'azure','bedrock','volcengine','dashscope'}}


# Price source custody and native consumption are separate from customer tariffs.
import httpx
import re
from functools import wraps
from contracts.billing import BillingError
from fastapi import HTTPException


def pricing_errors(handler):
    @wraps(handler)
    async def invoke(*args, **kwargs):
        try:
            return await handler(*args, **kwargs)
        except BillingError as exc:
            raise HTTPException(404 if exc.code=='not_found' else 409, exc.code) from None
        except (ValueError, TypeError) as exc:
            reason=str(exc) if re.fullmatch('[A-Z_]{1,80}',str(exc)) else 'price source or projection validation failed'
            raise HTTPException(422, reason) from None
        except httpx.HTTPError:
            raise HTTPException(503, 'native pricing service unavailable') from None
    return invoke
async def pricing_actor(request, *, operator=False, allow_embedded=False):
    from agents.model_gateway.pricing import PricingAdmin
    service=gateway(request)
    actor=await actor_for(request,service,'billing:manage',browser_only=True)
    admin=PricingAdmin(service)
    if operator:
        if allow_embedded:await admin.require_operator(actor,allow_embedded=True)
        else:await admin.require_operator(actor)
    return admin,actor


@router.get('/pricing/providers')
@pricing_errors
async def pricing_providers(request: Request):
    admin,actor=await pricing_actor(request)
    return await admin.providers(actor)


@router.post('/pricing/collections')
@pricing_errors
async def pricing_collect(request: Request):
    admin,actor=await pricing_actor(request)
    return await admin.collect(actor,await request.json())


@router.get('/pricing/collections')
@pricing_errors
async def pricing_collections(request: Request):
    admin,actor=await pricing_actor(request)
    limit=int(request.query_params.get('limit','50')); offset=int(request.query_params.get('offset','0'))
    provider=request.query_params.get('provider_id'); source=request.query_params.get('source_ref')
    return {'data':await admin.store.runs(actor.organization_id,limit=limit,offset=offset,provider_id=provider,source_ref=source),'capabilities':await admin.capabilities(actor),'limit':limit,'offset':offset}


@router.get('/pricing/collections/{run_id}')
@pricing_errors
async def pricing_collection(run_id: str,request: Request):
    admin,actor=await pricing_actor(request)
    return await admin.store.run(actor.organization_id,run_id)


@router.get('/pricing/catalogs/{version_id}')
@pricing_errors
async def pricing_catalog(version_id: str,request: Request):
    admin,actor=await pricing_actor(request)
    return await admin.store.snapshot(actor.organization_id,version_id)


@router.post('/pricing/sync')
@pricing_errors
async def pricing_sync(request: Request):
    admin,actor=await pricing_actor(request,operator=True,allow_embedded=True)
    return await admin.sync(actor,await request.json())


@router.get('/pricing/source')
@pricing_errors
async def pricing_source(request: Request):
    admin,actor=await pricing_actor(request)
    return await admin.source(actor,provider_id=request.query_params.get('provider_id'),source_ref=request.query_params.get('source_ref'))


@router.get('/pricing/reload-status')
@pricing_errors
async def pricing_reload_status(request: Request):
    admin,actor=await pricing_actor(request,operator=True)
    return await admin.service.proxy.operation('GET','/schedule/model_cost_map_reload/status')


@router.post('/pricing/reload')
@pricing_errors
async def pricing_reload(request: Request):
    admin,actor=await pricing_actor(request,operator=True)
    return await admin.reload(actor)


@router.post('/pricing/reload-schedule')
@pricing_errors
async def pricing_schedule(request: Request):
    from fastapi import HTTPException
    admin,actor=await pricing_actor(request,operator=True)
    body=await request.json()
    if not isinstance(body,dict) or set(body)!={'hours'} or type(body['hours']) is not int or not 1<=body['hours']<=168:
        raise HTTPException(422,'hours must be an integer in1..168')
    return await admin.service.proxy.operation('POST','/schedule/model_cost_map_reload',params={'hours':body['hours']})


@router.delete('/pricing/reload-schedule')
@pricing_errors
async def pricing_cancel_schedule(request: Request):
    admin,actor=await pricing_actor(request,operator=True)
    return await admin.service.proxy.operation('DELETE','/schedule/model_cost_map_reload')

# Scoped organization administration reuses the exact model/route owners.
# It does not expose platform-wide usage, supplier pricing or cross-org selectors.
from agents.model_platform_admin import require_org_admin
org_router = APIRouter(
    prefix='/api/organization/model-gateway',
    tags=['organization-model-gateway'],
    dependencies=[Depends(require_org_admin)],
)
org_router.add_api_route('/models', model_gateway_admin_models, methods=['GET'])
org_router.add_api_route('/models', model_gateway_admin_model_create, methods=['POST'])
org_router.add_api_route('/models/{model_id}', model_gateway_admin_model_delete, methods=['DELETE'])
org_router.add_api_route('/models/{model_id}/update', model_gateway_admin_model_update, methods=['POST'])
org_router.add_api_route('/models/{model_id}/block', model_gateway_admin_model_block, methods=['POST'])
org_router.add_api_route('/models/{model_id}/unblock', model_gateway_admin_model_unblock, methods=['POST'])
org_router.add_api_route('/models/{model_id}/routes', model_gateway_admin_restore_routes, methods=['GET'])
org_router.add_api_route('/models/{model_id}/route-options', model_gateway_admin_route_options, methods=['GET'])
org_router.add_api_route('/models/{model_id}/routes', model_gateway_admin_create_route, methods=['POST'])
org_router.add_api_route('/models/{model_id}/routes/{deployment_id}/rebind', model_gateway_admin_rebind_route, methods=['POST'])
org_router.add_api_route('/models/{model_id}/routes/{deployment_id}/restore', model_gateway_admin_restore_route, methods=['POST'])
