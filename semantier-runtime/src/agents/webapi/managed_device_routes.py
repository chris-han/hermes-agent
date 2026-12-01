"""Authenticated personal registry; inference credentials do not confer sync consent."""
import base64
import binascii

from fastapi import APIRouter, HTTPException, Request
from fastapi.encoders import jsonable_encoder

from agents.model_gateway.auth import actor_for
from agents.model_gateway.managed_device_registry import ManagedDeviceRegistry
from agents.webapi.billing_commerce_routes import select_account_row
from agents.webapi.model_gateway_routes import gateway
from contracts.managed_device import EnrollmentChallenge, EnrollmentProof, DeviceCommand, DeviceConsent, OperationChallenge

router=APIRouter(prefix='/managed',tags=['managed-device'])


def signature_bytes(value):
    try:
        result=base64.b64decode(value,validate=True)
        if base64.b64encode(result).decode('ascii') != value:
            raise ValueError
        return result
    except (ValueError,binascii.Error):
        raise HTTPException(422,'invalid_device_signature') from None


async def scoped(request, *, browser=False):
    from agents.webapi.cloud_device_routes import result
    service=gateway(request)
    if not getattr(service,'billing',None):
        raise HTTPException(503,'billing_unavailable')
    actor=await actor_for(request,service,'model:invoke',browser_only=browser,self_billing=True)
    account=await select_account_row(service,actor)
    if request.query_params:
        raise HTTPException(400,'server_resolved_personal_account_required')
    # Trusted composition dependency only; never selected by request data.
    owner=ManagedDeviceRegistry(service.store,billing_schema=service.billing.schema,
                               attestation_verifier=getattr(service,'managed_attestation_verifier',None),
                               capacity=getattr(service,'managed_windows_capacity',None),
                               policy=getattr(service,'managed_device_policy',None))
    def response(value):
        return result(jsonable_encoder(value))
    return owner,actor,account,response


@router.get('')
async def devices(request:Request):
    owner,actor,account,response=await scoped(request,browser=True)
    if request.query_params:
        raise HTTPException(400,'server_resolved_personal_account_required')
    return response(await owner.inventory(actor,account_id=account['account_id'],currency=account['currency']))


@router.post('/challenge')
async def challenge(request:Request):
    from agents.webapi.cloud_device_routes import body
    owner,actor,account,response=await scoped(request)
    command=await body(request,EnrollmentChallenge)
    return response(await owner.challenge(actor,account_id=account['account_id'],currency=account['currency'],**command.model_dump()))


@router.post('/enroll')
async def enroll(request:Request):
    from agents.webapi.cloud_device_routes import body
    owner,actor,_,response=await scoped(request)
    command=await body(request,EnrollmentProof,max_bytes=65536)
    return response(await owner.enroll(actor,command.challenge_id,signature_bytes(command.signature),attestation=command.attestation))


@router.post('/revoke')
async def revoke(request:Request):
    from agents.webapi.cloud_device_routes import body
    owner,actor,account,response=await scoped(request,browser=True)
    command=await body(request,DeviceCommand)
    return response(await owner.revoke(actor,command.device_id,account_id=account['account_id'],currency=account['currency']))


@router.post('/consent')
async def consent(request:Request):
    from agents.webapi.cloud_device_routes import body
    owner,actor,account,response=await scoped(request,browser=True)
    command=await body(request,DeviceConsent)
    return response(await owner.set_permissions(actor,command.device_id,account_id=account['account_id'],currency=account['currency'],permissions=command.permissions))


@router.post('/operation-challenge')
async def operation_challenge(request:Request):
    from agents.webapi.cloud_device_routes import body
    owner,actor,account,response=await scoped(request)
    command=await body(request,OperationChallenge)
    return response({'context':await owner.operation_challenge(actor,account_id=account['account_id'],currency=account['currency'],**command.model_dump())})
