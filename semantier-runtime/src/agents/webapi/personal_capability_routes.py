"""Managed logical source transfer. No native runtime files or Skill activation writes."""
import asyncio
import json
import os

from fastapi import APIRouter,HTTPException,Request
from pydantic import BaseModel,ConfigDict,Field

from agents.auth_session import RequestContext
from agents.webapi.managed_device_routes import scoped,signature_bytes
from contracts.ontology_building import ArtifactPinV1
from contracts.personal_capability_sync import PersonalCapabilityTransferV1
from eos.artifact_hashing import content_hash
from storage.hosted_postgres import HostedStorageUnavailable

router=APIRouter(prefix='/api/personal-capabilities',tags=['personal-capabilities'])


class InventoryCommand(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class ReadCommand(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    receipt: ArtifactPinV1


class ProposalCommand(ReadCommand):
    request_id: str=Field(min_length=1,max_length=128)


class PackageCommand(ReadCommand):
    candidate: ArtifactPinV1


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError('duplicate JSON field')
        result[key]=value
    return result


def _nonfinite(value):
    raise ValueError('nonfinite JSON')


async def _command(request,model):
    wire=bytearray()
    async for chunk in request.stream():
        wire.extend(chunk)
        if len(wire)>3145728:
            raise HTTPException(413,'personal_transfer_too_large')
    try:
        raw=json.loads(wire,object_pairs_hook=_unique,parse_constant=_nonfinite)
        return model.model_validate(raw),content_hash(raw)
    except (ValueError,TypeError):
        raise HTTPException(422,'invalid_personal_transfer') from None


def _effect(actor,operation,*,with_publication=False):
    from agents.gateway_identity import resolve_workspace_paths
    from services.personal_capability_sync_service import PersonalCapabilitySyncService
    from storage.ontology_build_store import OntologyBuildStore,ontology_build_store_path
    from storage.hosted_postgres import enabled
    if not enabled():
        raise HTTPException(503,'managed_personal_sync_requires_postgresql')
    root,home=resolve_workspace_paths(actor.workspace_id)
    context=RequestContext(authenticated=True,user_id=actor.user_id,organization_id=actor.organization_id,
        workspace_id=actor.workspace_id,workspace_slug=actor.workspace_id,workspace_root=root,hermes_home=home,membership_status='active')
    store=OntologyBuildStore(ontology_build_store_path(root))
    governance=None
    try:
        publication=None
        if with_publication:
            from storage.governance_store import GovernanceStore
            from services.learned_skill_publication_service import LearnedSkillPublicationService
            governance=GovernanceStore()
            publication=LearnedSkillPublicationService(store=store,governance=governance)
        result=operation(PersonalCapabilitySyncService(store=store),context,publication)
        return result.model_dump(mode='json') if isinstance(result,BaseModel) else result
    finally:
        if governance is not None:
            governance.close()
        store.close()


async def _managed(request,model,operation,*,with_publication=False):
    from agents.webapi.model_gateway_routes import gateway
    from agents.model_gateway.managed_device_registry import ManagedDevicePolicy
    if os.environ.get('SEMANTIER_TRUSTED_INFERENCE_SPLIT') == '1':
        # Application owns signed personal sources. Inference keeps its own
        # gateway and supplier credentials in the split deployment.
        policy = ManagedDevicePolicy.from_environment(os.environ)
    else:
        policy = getattr(gateway(request), 'managed_device_policy', None)
    if isinstance(policy,ManagedDevicePolicy) and policy.account_first:
        # DEV account-owned personal assets reuse the learning owner's self scope.
        # Inference bearer credentials never inherit interactive personal sync rights.
        from agents.webapi.deps import require_hosted_csrf, require_route_authorization
        from agents.route_policy import RouteAuthorizationClass
        from agents.model_gateway.auth import current_membership
        from agents.webapi.cloud_device_routes import result
        from fastapi.encoders import jsonable_encoder
        if request.headers.get('authorization') or request.query_params:
            raise HTTPException(403,'interactive_personal_sync_required')
        actor=require_route_authorization(request,authorization_class=RouteAuthorizationClass.SELF_ONLY,
                                          route_hint=f'{request.method} {request.url.path}')
        require_hosted_csrf(request)
        if not current_membership(actor.user_id,actor.organization_id,actor.workspace_id):
            raise HTTPException(403,'current active membership required')
        command,_=await _command(request,model)
        try:
            value=await asyncio.to_thread(_effect,actor,
                lambda service,context,publication:operation(service,context,command,{'device_id':''},publication),
                with_publication=with_publication)
            return result(jsonable_encoder(value))
        except HostedStorageUnavailable:
            raise HTTPException(503,'personal_source_authority_unavailable') from None
        except PermissionError:
            raise HTTPException(403,'personal_source_scope_denied') from None
        except LookupError:
            raise HTTPException(404,'personal_source_unavailable') from None
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc
    owner,actor,_,response=await scoped(request)
    command,digest=await _command(request,model)
    refs=request.headers.getlist('x-semantier-device-request')
    signatures=request.headers.getlist('x-semantier-device-signature')
    if len(refs)!=1 or len(signatures)!=1 or len(refs[0])>128 or len(signatures[0])>112:
        raise HTTPException(401,'current_device_request_proof_required')
    try:
        async with owner.operation(actor,refs[0],signature_bytes(signatures[0]),permission='skills:sync',
                                   method=request.method,path=request.url.path,payload_hash=digest) as (_,binding):
            result=await asyncio.to_thread(_effect,actor,lambda service,context,publication:operation(service,context,command,binding,publication),with_publication=with_publication)
        return response(result)
    except HostedStorageUnavailable:
        raise HTTPException(503,'personal_source_authority_unavailable') from None
    except PermissionError:
        raise HTTPException(403,'personal_source_scope_denied') from None
    except LookupError:
        raise HTTPException(404,'personal_source_unavailable') from None
    except ValueError as exc:
        raise HTTPException(409,str(exc)) from None


@router.post('/skills')
async def import_skill(request:Request):
    return await _managed(request,PersonalCapabilityTransferV1,
        lambda service,context,command,binding,publication:service.admit_source(context,command,source_device_id=binding['device_id']))


@router.post('/skills/read')
async def read_skill(request:Request):
    return await _managed(request,ReadCommand,lambda service,context,command,binding,publication:service.read(context,command.receipt))


@router.post('/skills/propose')
async def propose_skill(request:Request):
    return await _managed(request,ProposalCommand,lambda service,context,command,binding,publication:
        service.propose_for_use(context,command.receipt,publication=publication,request_id=command.request_id),with_publication=True)


@router.post('/skills/package')
async def approved_package(request:Request):
    return await _managed(request,PackageCommand,lambda service,context,command,binding,publication:
        service.approved_package(context,command.receipt,command.candidate,publication=publication),with_publication=True)


@router.post('/skills/list')
async def list_skills(request:Request):
    return await _managed(request,InventoryCommand,
        lambda service,context,command,binding,publication:service.inventory(context))
