"""Commercial configuration uses designated identity; no procurement secret payloads."""
from fastapi import APIRouter,Request,Depends,HTTPException
from agents.offer_admin import offer_admin_identity, require_offer_admin
from agents.webapi.model_gateway_routes import gateway
from billing import offer_catalog

router=APIRouter(prefix='/api/offer-admin',tags=['offer-admin'])


def enabled(request):
    service=gateway(request)
    if not getattr(service,'offer_catalog_enabled',False):raise HTTPException(503,'Offer catalog unavailable')
    return service


def error(exc):
    return HTTPException(409 if str(exc)=='offer_revision_conflict' else 422,str(exc))


@router.get('/context')
async def context(request:Request):
    from agents.webapi.deps import require_authenticated_context
    ctx=require_authenticated_context(request)
    service=enabled(request)
    try:require_offer_admin(request);allowed=True
    except HTTPException as exc:
        if exc.status_code!=403:raise
        allowed=False
    return {'can_manage_offers':allowed,'identity_status':offer_admin_identity(service).get('status','unavailable'),'user_id':ctx.user_id}


@router.get('/configuration')
async def configuration(request:Request,ctx=Depends(require_offer_admin)):
    billing = enabled(request).billing
    async with billing.connection() as connection:
        configuration = await offer_catalog.read_configuration(billing,connection=connection)
        prices = {}
        if configuration:
            from billing.store import BillingError
            for version in {offer['supplier_price_version'] for offer in configuration['offers'] if offer['supplier_price_version']}:
                try:
                    prices[version] = (await billing.get_price(version, kind='supplier',connection=connection)).to_dict()
                except BillingError:
                    continue  # The draft retains its explicit missing-price reason.
    return {**(configuration or {}), 'supplier_prices':prices}


@router.put('/configuration')
async def save_configuration(request:Request,ctx=Depends(require_offer_admin)):
    service=enabled(request);body=await request.json()
    if not isinstance(body,dict) or set(body)!={'expected_revision','configuration'}:raise HTTPException(422,'revision and configuration required')
    try:return await offer_catalog.save_draft(service.billing,body['configuration'],expected_revision=body['expected_revision'],actor=ctx.user_id)
    except ValueError as exc:raise error(exc) from None


@router.post('/preview')
async def preview(request:Request,ctx=Depends(require_offer_admin)):
    service=enabled(request);body=await request.json()
    if not isinstance(body,dict) or set(body)!={'expected_revision'} or type(body['expected_revision']) is not int:raise HTTPException(422,'expected revision required')
    try:return await offer_catalog.preview(service.billing,expected_revision=body['expected_revision'])
    except ValueError as exc:raise error(exc) from None


@router.post('/provisional-prices')
async def provisional_prices(request:Request,ctx=Depends(require_offer_admin)):
    service=enabled(request);body=await request.json()
    if (not isinstance(body,dict) or set(body)!={'expected_revision','basis_price_version'}
            or not isinstance(body['basis_price_version'],str)):
        raise HTTPException(422,'revision and published baseline price required')
    try:return await offer_catalog.record_provisional_prices(service.billing,
        expected_revision=body['expected_revision'],basis_price_version=body['basis_price_version'],actor=ctx.user_id)
    except ValueError as exc:raise error(exc) from None


@router.post('/publish')
async def publish(request:Request,ctx=Depends(require_offer_admin)):
    service=enabled(request);body=await request.json()
    if not isinstance(body,dict) or set(body)!={'expected_revision'}:raise HTTPException(422,'expected revision required')
    try:return await offer_catalog.publish(service.billing,expected_revision=body['expected_revision'],actor=ctx.user_id)
    except ValueError as exc:raise error(exc) from None
