from __future__ import annotations
import json
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from agents.model_gateway.auth import actor_for

router=APIRouter(tags=['model-gateway'])


def gateway(request):
    service=getattr(request.app.state,'model_gateway',None)
    if not service or not service.enabled:
        raise HTTPException(503,'model gateway disabled')
    return service


async def legacy_when_disabled(request,upstream_path):
    service=getattr(request.app.state,'model_gateway',None)
    if service and service.enabled:
        return None
    if getattr(request.app.state, 'model_gateway_native_only', False) or request.headers.get('authorization','').startswith('Bearer smg_'):
        raise HTTPException(503,'model gateway disabled')
    from agents.webapi.embedded_proxy_routes import proxy_v1
    return await proxy_v1(request,upstream_path)


@router.get('/v1/models')
async def model_gateway_models(request: Request):
    legacy=await legacy_when_disabled(request,'models')
    if legacy is not None:
        return legacy
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',self_billing='workspace')
    if getattr(service,'offer_catalog_enabled',False):
        payload=await service.catalog(actor,account_id=request.query_params.get('account_id'))
        return {**payload,'data':[{'object':'model','owned_by':'semantier',**p} for p in payload['data']]}
    return {'object':'list','data':[{'id':d.alias,'object':'model','owned_by':'semantier'}
        for d in await service.authorized_deployments(actor)]}


@router.get('/api/cloud-provider/catalog')
async def cloud_provider_catalog(request: Request):
    import os
    app = request.scope.get('app')
    service = getattr(getattr(app, 'state', None), 'model_gateway', None)
    if (app is not None and not (service and service.enabled)
            and os.environ.get('SEMANTIER_STORAGE_BACKEND', 'sqlite') == 'sqlite'):
        from agents.webapi.deps import require_route_authorization
        from agents.route_policy import RouteAuthorizationClass
        from agents.model_gateway.selection import standalone_cloud_catalog
        ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.TENANT_MEMBER,
                                          route_hint='GET /api/cloud-provider/catalog')
        asserted = request.headers.get('x-semantier-organization-id')
        if asserted is not None and asserted != ctx.organization_id:
            raise HTTPException(409, 'organization context changed; refresh before continuing')
        return await standalone_cloud_catalog(ctx)
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',self_billing='workspace')
    from agents.auth_db import get_workspace_config
    from agents.gateway_identity import get_user_record
    from agents.model_gateway.default_models import resolved_model
    from agents.model_gateway.selection import assignment_projection,supported_tasks
    from starlette.concurrency import run_in_threadpool
    payload=await service.catalog(actor,account_id=request.query_params.get('account_id'))
    config=await run_in_threadpool(get_workspace_config,actor.workspace_id)
    user=await run_in_threadpool(get_user_record,actor.user_id)
    preferred=resolved_model((user or {}).get('model_preference'))
    if getattr(service,'offer_catalog_enabled',False) and (user or {}).get('model_preference') in (None,'','platform_recommended'):
        from billing.offer_catalog import read_configuration
        published=await read_configuration(service.billing,published=True)
        preferred=published['recommended_model'] if published else None
    # A platform recommendation is never evidence of account entitlement.
    if preferred not in {row['id'] for row in payload.get('data', [])}:
        preferred = None
    return {**payload,'organization_id':actor.organization_id,
        'recommended_default_model':preferred,
        'assignments':assignment_projection(config,actor.organization_id),
        'supported_purposes':supported_tasks()}


@router.get('/api/cloud-provider/model-info')
async def cloud_provider_model_info(request: Request, model: str):
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',self_billing='workspace')
    return await service.catalog(actor,model,account_id=request.query_params.get('account_id'))


@router.get('/api/available-models')
async def hosted_available_models(request: Request, provider: str, refresh: bool = False):
    from agents.webapi.deps import require_route_authorization
    from agents.route_policy import RouteAuthorizationClass
    from agents.model_gateway.selection import available_byok_models
    ctx = require_route_authorization(request, authorization_class=RouteAuthorizationClass.TENANT_MEMBER,
                                      route_hint='GET /api/available-models')
    if provider == 'configured':
        from agents.model_gateway.selection import configured_byok_model_options
        return await configured_byok_model_options(ctx, refresh=refresh)
    return await available_byok_models(ctx, provider)


@router.patch('/api/config')
async def hosted_configuration_patch(request: Request):
    from agents.webapi.deps import require_route_authorization
    from agents.route_policy import RouteAuthorizationClass
    from agents.model_gateway.auth import csrf
    from agents.model_gateway.selection import patch_configuration
    ctx=require_route_authorization(request,authorization_class=RouteAuthorizationClass.TENANT_MEMBER,route_hint='PATCH /api/config')
    csrf(request)
    return await patch_configuration(ctx,await request.json())


@router.post('/api/model/set')
async def cloud_model_set(request: Request):
    from agents.webapi.deps import require_authenticated_context

    if getattr(request.app.state, 'model_gateway_native_only', False):
        from agents.model_gateway.selection import set_split_assignment

        ctx = require_authenticated_context(request)
        return await set_split_assignment(request, ctx, await request.json())
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',browser_only=True,self_billing=True)
    from agents.model_gateway.selection import set_assignment
    return await set_assignment(service,actor,require_authenticated_context(request),await request.json())


class WorkspaceModelAssignmentRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    selection: dict
    existing_secret: str | None = Field(default=None, max_length=256)


async def prepare_workspace_model_assignment(request: Request):
    """Validate selection and prepare custody on the private Application link."""
    import os
    from fastapi.encoders import jsonable_encoder
    from agents.model_gateway.device_connections import origin
    from agents.model_gateway.selection import (
        _expected_workspace, prepare_assignment_credential, supported_tasks, validate_assignment,
    )
    from agents.webapi.cloud_device_routes import body
    from agents.webapi.deps import require_authenticated_context

    service = gateway(request)
    actor = await actor_for(request, service, 'model:invoke', browser_only=True, self_billing=True)
    command = await body(request, WorkspaceModelAssignmentRequest)
    selection = _expected_workspace(require_authenticated_context(request), command.selection)
    model = selection.get('model')
    if not isinstance(model, str) or not model:
        raise HTTPException(422, 'Cloud model required')
    base_url = origin(os.environ.get('SEMANTIER_CLOUD_PUBLIC_ORIGIN', '')) + '/v1'
    profile = await service.catalog(actor, model, account_id=selection.get('account_id'))
    validate_assignment(selection, profile, supported_tasks())
    issued = await prepare_assignment_credential(service, actor, profile, command.existing_secret)
    try:
        profile = await service.catalog(actor, model, account_id=profile['account_id'])
        validate_assignment(selection, profile, supported_tasks())
        return JSONResponse(jsonable_encoder({
            'profile': profile, 'organization_id': actor.organization_id, 'base_url': base_url,
            'issued': None if issued is None else {'token_id': issued['token_id'], 'secret': issued['secret']},
        }), headers={'Cache-Control': 'no-store'})
    except Exception:
        if issued is not None:
            await service.store.revoke(actor.organization_id, actor.user_id, issued['token_id'])
        raise


async def revoke_workspace_model_assignment(token_id: str, request: Request):
    service = gateway(request)
    actor = await actor_for(request, service, 'model:invoke', browser_only=True, self_billing=True)
    if not await service.store.revoke(actor.organization_id, actor.user_id, token_id):
        raise HTTPException(404, 'credential not found')
    return {'revoked': True}


@router.post('/v1/chat/completions')
async def model_gateway_chat(request: Request):
    legacy=await legacy_when_disabled(request,'chat/completions')
    if legacy is not None:
        return legacy
    return await _gateway_chat(request)


async def scheduled_winman_chat(request: Request):
    return await _gateway_chat(request, scheduled=True)


async def _gateway_chat(request: Request, *, scheduled=False):
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke')
    wire=bytearray()
    async for chunk in request.stream():
        wire.extend(chunk)
        if len(wire)>1048576:
            raise HTTPException(413,'chat request exceeds 1 MiB')
    try:
        body=json.loads(wire)
    except ValueError as exc:
        raise HTTPException(400,'JSON required') from exc
    from contracts.model_gateway import TASK_HEADERS
    correlation={key:request.headers[header] for key,header in TASK_HEADERS.items() if request.headers.get(header)}
    return await service.chat(actor,body,request.headers.get('idempotency-key'),correlation,
        account_id=request.headers.get('x-semantier-account-id'),
        expected_profile_revision=request.headers.get('x-semantier-capability-revision'),
        **({'scheduled_route': True} if scheduled else {}))



@router.post('/api/model-gateway/credentials')
async def model_gateway_issue_credential(request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',browser_only=True)
    body=await request.json()
    if not isinstance(body,dict) or set(body)-{'permissions','expires_in_seconds'}:
        raise HTTPException(422,'unsupported credential fields')
    seconds=body.get('expires_in_seconds',3600)
    permissions=body.get('permissions',['model:invoke'])
    if isinstance(seconds,bool) or not isinstance(seconds,int) or not 60<=seconds<=86400*30:
        raise HTTPException(422,'expiry must be 60..2592000 seconds')
    if not isinstance(permissions,list) or not all(isinstance(p,str) for p in permissions) or not set(permissions)<={'model:invoke','usage:read_self','billing:read'}:
        raise HTTPException(403,'unsupported SDK scope')
    try:
        result=await service.store.issue(organization_id=actor.organization_id,user_id=actor.user_id,
            workspace_id=actor.workspace_id,permissions=permissions,expires_at=datetime.now(timezone.utc)+timedelta(seconds=seconds))
    except (ValueError,PermissionError) as exc:
        raise HTTPException(403,str(exc)) from exc
    await service.store.audit(actor.organization_id,actor.user_id,'credential.issue',result['token_id'])
    return JSONResponse(result, headers={'Cache-Control': 'no-store'})


@router.delete('/api/model-gateway/credentials/{token_id}')
async def model_gateway_revoke_credential(token_id: str,request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke',browser_only=True)
    if not await service.store.revoke(actor.organization_id,actor.user_id,token_id):
        raise HTTPException(404,'credential not found')
    await service.store.audit(actor.organization_id,actor.user_id,'credential.revoke',token_id)
    return {'revoked':True}


@router.get('/api/model-gateway/invocations/{invocation_id}')
async def model_gateway_invocation(invocation_id: str,request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,{'usage:read_self','usage:read_org'})
    try:
        result=await service.billing.get_invocation(actor.organization_id,invocation_id)
    except ValueError as exc:
        raise HTTPException(404,'invocation not found') from exc
    if result and actor.account_id is not None and (result['account_id'],result['currency']) != (actor.account_id,actor.currency):
        raise HTTPException(404,'invocation not found')
    scopes={(r['account_id'],r['currency']) for r in await service.store.account_rows(actor,service.billing.schema)}
    if result and (result['account_id'],result['currency']) not in scopes:raise HTTPException(404,'invocation not found')
    if not result or result.get('attribution',{}).get('actor_user_id') != actor.user_id:
        raise HTTPException(404,'invocation not found')
    lineage=await service.billing.reexecution_lineage(actor.organization_id,invocation_id)
    result = {**result,'reexecution':lineage} if lineage else result
    if 'billing:manage' not in actor.permissions:
        from billing.visibility import customer_projection
        result = customer_projection(result)
    return result


@router.get('/api/model-gateway/invocations/{invocation_id}/evidence')
async def model_gateway_invocation_evidence(invocation_id: str,request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,{'usage:read_self','usage:read_org'})
    try:
        invocation=await service.billing.get_invocation(actor.organization_id,invocation_id)
    except ValueError as exc:
        raise HTTPException(404,'invocation not found') from exc
    if actor.account_id is not None and (invocation['account_id'],invocation['currency']) != (actor.account_id,actor.currency):
        raise HTTPException(404,'invocation not found')
    if invocation.get('attribution',{}).get('actor_user_id')!=actor.user_id:
        raise HTTPException(404,'invocation not found')
    scopes={(r['account_id'],r['currency']) for r in await service.store.account_rows(actor,service.billing.schema)}
    if (invocation['account_id'],invocation['currency']) not in scopes:raise HTTPException(404,'invocation not found')
    bundle=await service.billing.export_invocation(actor.organization_id,invocation_id)
    if 'billing:manage' not in actor.permissions:
        from billing.visibility import customer_projection
        bundle = customer_projection(bundle)
    lineage=await service.billing.reexecution_lineage(actor.organization_id,invocation_id)
    quality = {'status': 'UNAVAILABLE', 'reason': 'qualified_quality_reference_unavailable', 'observations': []}
    attribution = invocation.get('attribution', {})
    session_id = attribution.get('session_id', '')
    if (not getattr(request.app.state, 'model_gateway_native_only', False)
            and actor.workspace_id and attribution.get('workspace_id') == actor.workspace_id
            and attribution.get('actor_user_id') == actor.user_id
            and session_id.startswith(actor.workspace_id + ':')):
        import asyncio
        from agents.auth_session import RequestContext
        from runtime_paths import workspace_root_path, workspace_hermes_home_path
        from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path
        from services.learning_trace_evidence_service import LearningTraceEvidenceService
        def read_feedback():
            context = RequestContext(True, actor.user_id, actor.workspace_id, actor.workspace_id,
                workspace_root_path(actor.workspace_id), workspace_hermes_home_path(actor.workspace_id),
                organization_id=actor.organization_id, membership_status='active')
            store = OntologyBuildStore(ontology_build_store_path(context.workspace_root))
            try:
                return [row.model_dump(mode='json') for row in
                    LearningTraceEvidenceService(store=store).routing_feedback(context=context, session_id=session_id)
                    if row.invocation_id == invocation_id]
            finally:
                store.close()
        quality['observations'] = await asyncio.to_thread(read_feedback)
        # Observations, including synthetic protocol labels, are never a quality qualification.
    return {'quality_evidence': quality, **({'reexecution':lineage} if lineage else {}),'schema_version':'semantier.invocation-evidence.v1','invocation_id':invocation_id,
            'bundle':bundle,'hold_reference':{'invocation_id':invocation_id,'active':invocation.get('hold_active'),
                'amount':{'amount':invocation['max_cost'],'currency':invocation['currency']},
                'settlement_state':invocation['settlement_state']},
            'links':{'invocation':'/api/model-gateway/invocations/'+invocation_id,
                     'usage':'/api/billing/usage','admin_usage':'/api/admin/model-gateway/usage'}}


@router.post('/api/model-gateway/invocations/{invocation_id}/reexecutions')
async def model_gateway_reexecute(invocation_id: str, request: Request):
    service=gateway(request)
    actor=await actor_for(request,service,'model:invoke')
    wire=bytearray()
    async for chunk in request.stream():
        wire.extend(chunk)
        if len(wire)>1050624: raise HTTPException(413,'reexecution command exceeds bound')
    try: command=json.loads(wire)
    except ValueError as exc: raise HTTPException(400,'JSON required') from exc
    return await service.reexecute(actor,invocation_id,command,request.headers.get('idempotency-key'))


@router.get('/api/internal/model-gateway/pricing/cost-map',include_in_schema=False)
async def pricing_internal_cost_map(request: Request):
    import hmac
    from fastapi.responses import Response
    from billing.supplier_pricing_store import SupplierPricingStore
    from billing.supplier_pricing_projection import canonical
    service=gateway(request)
    expected=getattr(service,'pricing_service_token','')
    supplied=request.headers.get('authorization','')
    if not expected or not hmac.compare_digest(supplied,'Bearer '+expected):
        raise HTTPException(401,'private pricing service identity required')
    active=await SupplierPricingStore(service.billing).active()
    if not active:raise HTTPException(503,'no selected price projection')
    projection=active['payload']
    return Response(canonical(projection['map']),media_type='application/json',
        headers={'ETag':'"'+projection['sha256']+'"','Cache-Control':'no-store'})
