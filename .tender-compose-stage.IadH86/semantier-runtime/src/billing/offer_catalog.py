"""Versioned commercial offer configuration; Billing prices own every monetary rate.

Inventory is not supplier qualification, entitlement, or an invocation route.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import json

from psycopg.types.json import Jsonb
from billing.rating import PriceVersion, FxQuote
from billing.platform_pricing import REQUIRED_RATES, qualify_publication

PROVIDERS = {
    'AZURE_OPENAI': {'id':'AZURE_OPENAI','name':'Azure OpenAI','aliases':['azure','az','azure_openai','openai'],'adapter':'azure','credential_reference':'AZURE_OPENAI_API_KEY'},
    'DASHSCOPE': {'id':'DASHSCOPE','name':'Alibaba DashScope','aliases':['dashscope','alibaba','aliyun','bailian','通义'],'adapter':'dashscope','credential_reference':'DASHSCOPE_API_KEY'},
    'OPENAI': {'id':'OPENAI','name':'OpenAI-compatible service','aliases':['openai'],'adapter':'openai','credential_reference':'OPENAI_API_KEY'},
}
CANDIDATES = (
    ('AZURE_OPENAI','gpt-4o','gpt-4o','chat'),
    ('DASHSCOPE','qwen3.5-plus','qwen3.5-plus','chat'),
    ('DASHSCOPE','qwen3.8-max','qwen3.8-max','chat'),
    ('DASHSCOPE','deepseek-v4.1-flash-1017','DeepSeek-V4.1-Flash-1017','chat'),
    ('DASHSCOPE','deepseek-v4-flash-0731','DeepSeek-V4-Flash-0731','chat'),
    ('OPENAI','gpt-image-2.6-sunburst','gpt-image-2.6-sunburst','image'),
    ('OPENAI','gpt-image-2.6-flare','gpt-image-2.6-flare','image'),
    ('OPENAI','gpt-5.4','gpt-5.4','chat'),
    ('OPENAI','gpt-6-luna','gpt-6-luna','chat'),
    ('OPENAI','gpt-6.1-terra','gpt-6.1-terra','chat'),
    ('OPENAI','gpt-4.1-mini','gpt-4.1-mini','chat'),
    ('OPENAI','gpt-4.1-mini-2025-04-14','gpt-4.1-mini-2025-04-14','chat'),
)
# Only this OpenAI chat protocol/usage composition has genuine qualification.
# Policy, prices and account eligibility still independently govern enrollment.
OPENAI_CHAT_MODEL = 'gpt-4.1-mini-2025-04-14'


def candidate_inventory(env):
    providers=deepcopy(PROVIDERS)
    for p in providers.values():
        p['credential_configured']=bool(env.get(p['credential_reference']))
    offers=[]
    for provider, public, source, modality in CANDIDATES:
        offers.append({'id':public,'name':source,'source_model_id':source,'provider_id':provider,
            'modality':modality,'state':'DRAFT','markup_override':None,
            'supplier_price_version':None,'customer_price_version':None,'fx_version':None,
            'publication_revision':None,
            'readiness_reasons':['image_protocol_usage_pricing_unqualified'] if modality=='image' else ['route_and_supplier_price_unqualified']})
    return providers,offers


def matches_search(offer, provider, query='', provider_filter=None):
    if provider_filter and offer['provider_id']!=provider_filter:
        return False
    haystack=' '.join(str(v) for v in (offer.get('id',''),offer.get('name',''),offer.get('source_model_id',''),provider.get('id',''),provider.get('name',''),*provider.get('aliases',[]))).casefold()
    return all(term in haystack for term in query.strip().casefold().split())


def markup_percent(value):
    try:
        if isinstance(value,bool) or not isinstance(value,(str,int,Decimal)):
            raise ValueError('explicit decimal markup required')
        result=Decimal(value)
        if not result.is_finite() or not 0<=result<=1000:
            raise ValueError('markup must be between 0 and 1000 percent')
        return result
    except (InvalidOperation,TypeError):
        raise ValueError('explicit decimal markup required') from None


def retail_preview(supplier, markup, *, version_id, fx=None):
    percent=markup_percent(markup)
    if (not REQUIRED_RATES.issubset(supplier.rates) or not supplier.region
            or supplier.provenance in {'','authored-fixture'} or supplier.unit!=1_000_000):
        raise ValueError('complete sourced per-million supplier price required')
    moment=datetime.now(timezone.utc)
    start=datetime.fromisoformat(supplier.effective_from.replace('Z','+00:00'))
    end=datetime.fromisoformat(supplier.effective_to.replace('Z','+00:00')) if supplier.effective_to else None
    if start>moment or (end is not None and moment>=end):
        raise ValueError('currently effective supplier price required')
    if supplier.currency!='CNY' and (fx is None or fx.purpose!='settlement'):
        raise ValueError('pinned settlement FX required')
    def convert(value):
        with localcontext() as context:
            context.prec=50
            amount=Decimal(value)
            if not amount.is_finite() or amount<0:
                raise ValueError('non-negative supplier rate required')
            if supplier.currency!='CNY':
                amount=fx.convert(amount,supplier.currency,'CNY')
            return format((amount*(1+percent/100)).quantize(Decimal('.000000000001')),'f')
    provenance='offer-markup:'+json.dumps({'supplier_price_version':supplier.version_id,'markup_percent':str(percent),'fx_version':fx.quote_id if supplier.currency!='CNY' else None},sort_keys=True,separators=(',',':'))
    return replace(supplier,version_id=version_id,currency='CNY',rates={k:convert(v) for k,v in supplier.rates.items()},fixed_fee=convert(supplier.fixed_fee),provenance=provenance)


async def read_configuration(store, *, published=False, connection=None):
    if connection is None:
        async with store.connection() as c:
            return await read_configuration(store,published=published,connection=c)
    row=await (await connection.execute('SELECT revision,payload FROM platform_offer_configurations '+('WHERE published ' if published else '')+'ORDER BY revision DESC LIMIT 1')).fetchone()
    return None if row is None else {'revision':row['revision'],**row['payload']}


def provisional_customer_price(basis, provider_id, model_id, *, version_id, markup='0'):
    """Explicit local operator estimate; never supplier evidence or publication."""
    if ((provider_id, model_id) not in {(p,m) for p,m,_,kind in CANDIDATES
                                      if p in {'AZURE_OPENAI','OPENAI'} and kind=='chat'}
            or basis.currency!='CNY' or basis.provider!='dashscope'
            or basis.model not in {'qwen3.5-plus','dashscope/qwen3.5-plus'}
            or not REQUIRED_RATES.issubset(basis.rates) or basis.unit!=1_000_000):
        raise ValueError('published qwen3.5-plus customer tariff and known chat candidate required')
    qualify_publication('qwen3.5-plus',basis)
    percent=markup_percent(markup)
    def triple(value):
        with localcontext() as context:
            context.prec=50
            amount=Decimal(value)*3
            if percent:amount=(amount*(1+percent/100)).quantize(Decimal('.000000000001'))
            return format(amount,'f')
    source={'basis_customer_price_version':basis.version_id,'multiplier':'3','supplier_cost_verified':False}
    if percent:source['markup_percent']=str(percent)
    return replace(basis,version_id=version_id,provider=PROVIDERS[provider_id]['adapter'],
        model=model_id,region='provisional',min_input=0,max_input=None,tier='',
        rates={k:triple(v) for k,v in basis.rates.items()},fixed_fee=triple(basis.fixed_fee),
        provenance='provisional-customer:'+json.dumps(source,sort_keys=True,separators=(',',':')))


async def record_provisional_prices(store, *, expected_revision, basis_price_version, actor):
    """Append estimates to draft pointers atomically; retain all live tariffs/routes."""
    if type(expected_revision) is not int or not isinstance(actor,str) or not actor:
        raise ValueError('explicit revision and operator required')
    from billing.platform_pricing import latest_published_price
    async with store.connection() as c:
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-offer-config',))
        current=await read_configuration(store,connection=c)
        if current is None or current['revision']!=expected_revision:
            raise ValueError('offer_revision_conflict')
        basis=await latest_published_price(c,'qwen3.5-plus')
        if basis is None or basis['customer_price_version']!=basis_price_version:
            raise ValueError('current published qwen3.5-plus customer tariff required')
        payload={k:deepcopy(v) for k,v in current.items() if k!='revision'}
        revision=expected_revision+1
        for offer in payload['offers']:
            if offer['provider_id'] not in {'AZURE_OPENAI','OPENAI'} or offer['modality']!='chat':
                continue
            if offer['state']!='DRAFT':
                raise ValueError('provisional estimate requires draft offer')
            price=provisional_customer_price(basis['price'],offer['provider_id'],offer['id'],
                version_id=f"provisional-{offer['id']}-r{revision}")
            await c.execute("INSERT INTO prices(version_id,kind,payload) VALUES(%s,'customer',%s)",
                (price.version_id,Jsonb(price.to_dict())))
            offer['customer_price_version']=price.version_id
        await c.execute('INSERT INTO platform_offer_configurations(revision,payload,published,actor_user_id) VALUES(%s,%s,false,%s)',
            (revision,Jsonb(payload),actor))
        return {'revision':revision,**payload}


async def seed_inventory(store, env):
    """Create once; existing operator drafts and disabled models are never overwritten."""
    async with store.connection() as c:
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-offer-config',))
        current=await read_configuration(store,connection=c)
        if current is not None:return current
        providers,offers=candidate_inventory(env)
        from billing.platform_pricing import list_published_prices
        published={p['model_id']:p for p in await list_published_prices(c)}
        suppliers=await (await c.execute("SELECT payload FROM prices WHERE kind='supplier'")).fetchall()
        for offer in offers:
            old=published.get(offer['id'])
            if old and offer['provider_id']=='DASHSCOPE':
                matching=[p['payload'] for p in suppliers if p['payload'].get('provider')=='dashscope' and p['payload'].get('model') in {offer['id'],'dashscope/'+offer['id']} and p['payload'].get('region')==old['region']]
                offer.update(state='PUBLISHED',customer_price_version=old['customer_price_version'],publication_revision=old['publication_revision'],readiness_reasons=[])
                if len(matching)==1:offer['supplier_price_version']=matching[0]['version_id']
        from agents.model_gateway.default_models import RECOMMENDED
        recommendation = RECOMMENDED if any(o['id']==RECOMMENDED and o['state']=='PUBLISHED' for o in offers) else None
        payload={'providers':providers,'offers':offers,'default_markup':None,'recommended_model':recommendation}
        await c.execute('INSERT INTO platform_offer_configurations(revision,payload,published,actor_user_id) VALUES(1,%s,true,%s)',(Jsonb(payload),'server-inventory-bootstrap'))
        return {'revision':1,**payload}


def validate_draft(payload):
    if not isinstance(payload,dict) or set(payload)!={'providers','offers','default_markup','recommended_model'}:
        raise ValueError('bounded offer configuration required')
    providers=payload['providers']
    if not isinstance(providers,dict) or set(providers)!=set(PROVIDERS):
        raise ValueError('three configured providers required')
    for key,provider in providers.items():
        if not isinstance(provider,dict) or {k:v for k,v in provider.items() if k!='credential_configured'}!=PROVIDERS[key]:
            raise ValueError('provider identity and secret references are server-owned')
        if 'credential_configured' in provider and type(provider['credential_configured']) is not bool:
            raise ValueError('credential readiness must be boolean')
    if payload['default_markup'] is not None:markup_percent(payload['default_markup'])
    expected={row[1]:row for row in CANDIDATES}
    if not isinstance(payload['offers'],list) or len(payload['offers'])!=len(expected):raise ValueError('complete candidate inventory required')
    seen=set()
    fields={'id','name','source_model_id','provider_id','modality','state','markup_override','supplier_price_version','customer_price_version','fx_version','publication_revision','readiness_reasons'}
    for offer in payload['offers']:
        if not isinstance(offer,dict) or set(offer)!=fields or not isinstance(offer['id'],str) or offer['id'] not in expected or offer['id'] in seen:raise ValueError('unique known offer required')
        seen.add(offer['id']); basis=expected[offer['id']]
        if (offer['provider_id'],offer['modality'])!=(basis[0],basis[3]) or not isinstance(offer['state'],str) or offer['state'] not in {'DRAFT','PUBLISHED','WITHDRAWN'}:raise ValueError('invalid offer state or capability')
        if offer['source_model_id']!=basis[2] or offer['name']!=basis[2]:raise ValueError('verified source mapping required')
        if offer['markup_override'] is not None:markup_percent(offer['markup_override'])
        for key in ('supplier_price_version','fx_version'):
            value=offer[key]
            if value is not None and (not isinstance(value,str) or not 1<=len(value)<=200 or not value.isascii() or any(c.isspace() for c in value)):raise ValueError('bounded price reference required')
    if payload['recommended_model'] is not None and not any(o['id']==payload['recommended_model'] and o['modality']=='chat' and o['state']=='PUBLISHED' for o in payload['offers']):raise ValueError('published chat recommendation required')
    return deepcopy(payload)


async def save_draft(store, payload, *, expected_revision, actor):
    payload=validate_draft(payload)
    if type(expected_revision) is not int:raise ValueError('expected revision required')
    async with store.connection() as c:
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-offer-config',))
        current=await read_configuration(store,connection=c)
        if current is None or current['revision']!=expected_revision:raise ValueError('offer_revision_conflict')
        if payload['providers']!=current['providers']:raise ValueError('provider configuration is server-owned')
        # Publication pointers/reasons are derived, never supplied by the renderer.
        by_id={o['id']:o for o in candidate_inventory({})[1]}
        by_id.update({o['id']:o for o in current['offers']})
        for o in payload['offers']:
            for key in ('customer_price_version','publication_revision','readiness_reasons'):
                if o[key]!=by_id[o['id']][key]:raise ValueError('publication metadata is server-owned')
        revision=expected_revision+1
        await c.execute('INSERT INTO platform_offer_configurations(revision,payload,published,actor_user_id) VALUES(%s,%s,false,%s)',(revision,Jsonb(payload),actor))
        return {'revision':revision,**payload}


async def preview_offer(store, config, offer, *, connection, version_id='offer-preview'):
    if offer['provider_id']=='OPENAI' and offer['id']==OPENAI_CHAT_MODEL and offer['modality']=='chat':
        from agents.model_gateway.platform_bootstrap import load_policy,CONFIG_ENV
        import os
        policy=load_policy(os.environ)
        if not policy or offer['id'] not in policy['models']:
            raise ValueError('route_platform_profile_unqualified')
        row=await (await connection.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='customer'",
            (offer['customer_price_version'],))).fetchone()
        if row is None:raise ValueError('customer_reference_price_unavailable')
        provenance=row['payload'].get('provenance','')
        if not provenance.startswith('provisional-customer:'):raise ValueError('explicit_customer_reference_required')
        source=json.loads(provenance.split(':',1)[1])
        if (not isinstance(source,dict) or not isinstance(source.get('basis_customer_price_version'),str)
                or source.get('multiplier')!='3' or source.get('supplier_cost_verified') is not False):
            raise ValueError('explicit_customer_reference_required')
        row=await (await connection.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='customer'",
            (source.get('basis_customer_price_version'),))).fetchone()
        if row is None:raise ValueError('customer_reference_price_unavailable')
        percent=offer['markup_override'] if offer['markup_override'] is not None else config['default_markup']
        result=provisional_customer_price(PriceVersion(**row['payload']),'OPENAI',offer['id'],
            version_id=version_id,markup=percent if percent is not None else '0')
        qualify_publication(offer['id'],result)
        return result
    if offer['provider_id']!='DASHSCOPE' or offer['modality']!='chat':
        raise ValueError('route_protocol_usage_and_pricing_unqualified')
    percent=offer['markup_override'] if offer['markup_override'] is not None else config['default_markup']
    if percent is None and offer['customer_price_version']:
        row=await (await connection.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='customer'",
            (offer['customer_price_version'],))).fetchone()
        if row is None:raise ValueError('customer_price_unavailable')
        retained=PriceVersion(**row['payload'])
        qualify_publication(offer['id'],retained)
        return retained
    row=await (await connection.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='supplier'",(offer['supplier_price_version'],))).fetchone()
    if row is None:raise ValueError('supplier_price_unavailable')
    supplier=PriceVersion(**row['payload'])
    if supplier.provider!='dashscope' or supplier.model not in {offer['id'],'dashscope/'+offer['id']}:raise ValueError('supplier_price_identity_mismatch')
    fx=None
    if supplier.currency!='CNY':
        row=await (await connection.execute('SELECT payload FROM fx_quotes WHERE quote_id=%s',(offer['fx_version'],))).fetchone()
        if row is not None:fx=FxQuote(**row['payload'])
    result=retail_preview(supplier,percent,version_id=version_id,fx=fx)
    qualify_publication(offer['id'],result)
    return result


async def preview(store, *, expected_revision):
    async with store.connection() as c:
        current=await read_configuration(store,connection=c)
        if not current or current['revision']!=expected_revision:raise ValueError('offer_revision_conflict')
        result=[]
        for offer in current['offers']:
            try:
                price=await preview_offer(store,current,offer,connection=c)
                item={'id':offer['id'],'price':price.to_dict(),'ready':True}
                if price.provenance.startswith('provisional-customer:'):
                    source=json.loads(price.provenance.split(':',1)[1])
                    row=await (await c.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='customer'",
                        (source['basis_customer_price_version'],))).fetchone()
                    item.update(provisional=True,basis_price=provisional_customer_price(
                        PriceVersion(**row['payload']),offer['provider_id'],offer['id'],version_id='estimate-basis').to_dict())
                result.append(item)
            except ValueError as error:
                item={'id':offer['id'],'ready':False,'reason':str(error)}
                if offer['state']=='DRAFT' and offer['customer_price_version']:
                    row=await (await c.execute("SELECT payload FROM prices WHERE version_id=%s AND kind='customer'",
                        (offer['customer_price_version'],))).fetchone()
                    if row and row['payload'].get('provenance','').startswith('provisional-customer:'):
                        item.update(price=row['payload'],provisional=True)
                result.append(item)
        return {'revision':expected_revision,'data':result}


async def publish(store, *, expected_revision, actor):
    if type(expected_revision) is not int:raise ValueError('expected revision required')
    async with store.connection() as c:
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-offer-config',))
        current=await read_configuration(store,connection=c)
        if current is None or current['revision']!=expected_revision:raise ValueError('offer_revision_conflict')
        payload={k:deepcopy(v) for k,v in current.items() if k!='revision'}
        revision=expected_revision+1
        for offer in sorted(payload['offers'],key=lambda o:o['id']):
            if offer['state']!='PUBLISHED':continue
            # Imported legacy prices retain their exact rates until explicitly marked up.
            percent=offer['markup_override'] if offer['markup_override'] is not None else payload['default_markup']
            if percent is None and offer['customer_price_version'] and offer['provider_id']=='DASHSCOPE':
                row=await (await c.execute("SELECT payload FROM prices WHERE kind='customer' AND version_id=%s",(offer['customer_price_version'],))).fetchone()
                if row is None:raise ValueError('customer_price_unavailable')
                qualify_publication(offer['id'],PriceVersion(**row['payload']))
                continue
            price=await preview_offer(store,payload,offer,connection=c,version_id=f"offer-{offer['id']}-r{revision}")
            await c.execute("INSERT INTO prices(version_id,kind,payload) VALUES(%s,'customer',%s)",(price.version_id,Jsonb(price.to_dict())))
            published=await store._publish_platform_model_price(c,offer['id'],price.version_id,actor)
            offer.update(customer_price_version=price.version_id,publication_revision=published['publication_revision'],readiness_reasons=[])
        await c.execute('INSERT INTO platform_offer_configurations(revision,payload,published,actor_user_id) VALUES(%s,%s,true,%s)',(revision,Jsonb(payload),actor))
        return {'revision':revision,**payload}


def customer_metadata(config, model_id):
    offer=next((o for o in config['offers'] if o['id']==model_id),None) if config else None
    if offer is None:return None
    p=config['providers'][offer['provider_id']]
    return {'offer_id':offer['id'],'offer_state':offer['state'],'provider_id':p['id'],
        'provider_display':p['name'],'provider_aliases':list(p['aliases']),
        'label':offer['name'],'source_model_id':offer['source_model_id'],'modality':offer['modality'],
        'offer_revision':config['revision'],'publication_revision':offer['publication_revision'],
        'customer_price_version':offer['customer_price_version']}


def managed_route(deployment):
    return (getattr(deployment,'credential_binding_id',None) in {'platform-dashscope','platform-openai'}
        and getattr(deployment,'deployment_id','').startswith('platform-default-'))


WINGMAN_DOCUMENT_ALIAS = 'deepseek-v4.1-flash-1017-wingman-document'


def managed_offer_id(deployment):
    if not managed_route(deployment):
        return None
    if deployment.alias == WINGMAN_DOCUMENT_ALIAS:
        if (deployment.credential_binding_id == 'platform-dashscope'
                and deployment.provider_model_id == 'dashscope/deepseek-v4.1-flash-1017'):
            return 'deepseek-v4.1-flash-1017'
        return None
    return deployment.alias


def route_matches_offer(config, deployment):
    if not managed_route(deployment):return True
    item=customer_metadata(config,managed_offer_id(deployment))
    if deployment.alias == WINGMAN_DOCUMENT_ALIAS and item is None:
        return False
    return item is None or (item['offer_state']=='PUBLISHED' and item['modality']=='chat'
        and item['customer_price_version']==deployment.customer_price_version and deployment.currency=='CNY')


async def check_admission(store, connection, attribution, currency):
    """Serialize new admission with withdrawal/publication; retained requests keep their pins."""
    alias=attribution.get('platform_offer_id')
    if alias not in {r[1] for r in CANDIDATES}:return
    await connection.execute('SELECT pg_advisory_xact_lock_shared(hashtext(%s))',('platform-offer-config',))
    config=await read_configuration(store,published=True,connection=connection)
    item=customer_metadata(config,alias)
    if item is not None and (item['offer_state']!='PUBLISHED' or currency!='CNY'
            or item['customer_price_version']!=attribution.get('customer_price_version')):
        from contracts.billing import BillingError
        raise BillingError('offer_or_price_revision_unavailable')
    if attribution.get('requested_alias') == WINGMAN_DOCUMENT_ALIAS:
        from billing.platform_pricing import latest_published_price
        from contracts.billing import BillingError

        await connection.execute('SELECT pg_advisory_xact_lock_shared(hashtext(%s))', ('platform-price:'+alias,))
        published = await latest_published_price(connection, alias)
        if currency != 'CNY' or not published or published['customer_price_version'] != attribution.get('customer_price_version'):
            raise BillingError('offer_or_price_revision_unavailable')
