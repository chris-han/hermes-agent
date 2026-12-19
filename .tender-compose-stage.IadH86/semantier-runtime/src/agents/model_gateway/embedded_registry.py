"""Versioned physical configuration inside the existing gateway PostgreSQL owner."""
import hashlib
import re
from uuid import uuid4
from urllib.parse import urlsplit

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from contracts.model_gateway import canonical_hash
from agents.model_gateway.admin import provider_credential_prefix
from agents.model_gateway.physical_binding import extract_physical_binding


PLATFORM_OWNER = "semantier.platform-bootstrap.v1"


def validate_definition(org, name, params, origins, *, platform_owned=False):
    if not isinstance(name,str) or not 1<=len(name)<=200 or not name.isascii() or any(c.isspace() for c in name):
        raise HTTPException(422,'bounded ASCII model name required')
    if not isinstance(params,dict) or set(params)-{'model','api_base','api_key','api_version','aws_region_name','timeout','num_retries','max_retries','fallbacks'}:
        raise HTTPException(422,'unsupported embedded provider configuration')
    model=params.get('model')
    provider='dashscope' if isinstance(model,str) and model.startswith('dashscope/') else 'ark' if isinstance(model,str) and model.startswith('volcengine/') else 'azure' if isinstance(model,str) and model.startswith('azure/') else 'bedrock' if isinstance(model,str) and model.startswith('bedrock/converse/') else None
    if isinstance(model,str) and model.startswith('openai/'):provider='openai'
    if provider is None:
        raise HTTPException(422,'embedded provider adapter unavailable')
    if provider != 'azure' and 'api_version' in params:
        raise HTTPException(422,'api_version is supported only for Azure')
    if provider != 'bedrock' and 'aws_region_name' in params:
        raise HTTPException(422,'aws_region_name is supported only for Bedrock')
    try:
        binding=extract_physical_binding(params,provider)
        endpoint=urlsplit(params.get('api_base',''))
        origin=f'{endpoint.scheme}://{endpoint.netloc}'
        if endpoint.query or endpoint.fragment or origins.get(origin)!=provider:
            raise ValueError('untrusted provider endpoint')
    except (ValueError,TypeError):
        raise HTTPException(422,'explicit allowed provider endpoint required') from None
    reference=params.get('api_key','')
    prefix='os.environ/'+provider_credential_prefix(org)
    platform_reference = (platform_owned and provider == 'dashscope'
        and model in {'dashscope/qwen3.5-plus', 'dashscope/qwen3.8-max', 'dashscope/deepseek-v4-flash-0731', 'dashscope/deepseek-v4.1-flash-1017'}
        and reference == 'os.environ/DASHSCOPE_API_KEY'
        and name in {'platform-' + model.split('/', 1)[1],
                     EmbeddedRegistry._namespace(org) + 'platform-' + model.split('/', 1)[1]})
    if platform_owned and provider=='openai':
        from billing.offer_catalog import OPENAI_CHAT_MODEL
        platform_reference=(model=='openai/'+OPENAI_CHAT_MODEL and reference=='os.environ/OPENAI_API_KEY'
            and name in {'platform-'+OPENAI_CHAT_MODEL,EmbeddedRegistry._namespace(org)+'platform-'+OPENAI_CHAT_MODEL})
    if platform_owned and not platform_reference:
        raise HTTPException(422,'finite platform supplier binding required')
    if not platform_reference and (not isinstance(reference,str) or not reference.startswith(prefix) or not re.fullmatch('[A-Z][A-Z0-9_]*',reference[len(prefix):])):
        raise HTTPException(422,'organization-scoped server credential reference required')
    timeout=params.get('timeout',10)
    if type(timeout) not in (int,float) or not 1<=timeout<=(300 if platform_owned else 120):
        raise HTTPException(422,'bounded provider timeout required')
    controlled={'num_retries':0,'max_retries':0,'fallbacks':[]}
    if any(k in params and params[k]!=v for k,v in controlled.items()):
        raise HTTPException(422,'provider retries and fallbacks are disabled')
    return {**params,**controlled,'timeout':timeout},binding

class EmbeddedRegistry:
    def __init__(self, store, origins):
        self.store,self.origins=store,dict(origins)

    @staticmethod
    def _namespace(org):
        return 'smg_'+hashlib.sha256(org.encode()).hexdigest()[:12]+'/'

    def validate(self, org, name, params, *, platform_owned=False):
        return validate_definition(org,name,params,self.origins,platform_owned=platform_owned)

    async def list(self, org=None):
        async with await self.store._connection() as c:
            rows=await (await c.execute('''SELECT v.body FROM semantier_gateway.physical_models m
                JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
                WHERE (%s::text IS NULL OR m.organization_id=%s) ORDER BY m.organization_id,m.model_id''',(org,org))).fetchall()
        return [r['body'] for r in rows]

    async def get(self, org, model_id):
        rows=await self.list(org)
        row=next((r for r in rows if r['model_info']['id']==model_id),None)
        if row is None:raise HTTPException(404,'physical model not found')
        return row

    async def put(self, org, actor, body, *, blocked=None, platform_owned=False):
        if not isinstance(body,dict) or set(body)-{'model_name','litellm_params','model_info'}:
            raise HTTPException(422,'LiteLLM-compatible model definition required')
        info=body.get('model_info',{})
        if not isinstance(info,dict) or set(info)-{'id','revision','model_version'}:
            raise HTTPException(422,'bounded model identity and expected revision required')
        version=info.get('model_version')
        if version is not None and (not isinstance(version,str) or not 1<=len(version)<=128 or not version.isascii() or any(c.isspace() for c in version)):
            raise HTTPException(422,'bounded ASCII model version required')
        if not isinstance(body.get('litellm_params',{}),dict):
            raise HTTPException(422,'provider configuration must be an object')
        model_id=info.get('id')
        if model_id is not None and (not isinstance(model_id,str) or not 1<=len(model_id)<=200 or not model_id.isascii() or any(c.isspace() for c in model_id)):
            raise HTTPException(422,'invalid physical model identifier')
        async with await self.store._connection() as c:
            await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('physical-model:'+org,))
            old=None
            if model_id:
                old=await (await c.execute('''SELECT v.body FROM semantier_gateway.physical_models m
                    JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
                    WHERE m.organization_id=%s AND m.model_id=%s FOR UPDATE OF m''',(org,model_id))).fetchone()
                if old is None:raise HTTPException(404,'physical model not found')
                old=old['body']
                if info.get('revision')!=old['model_info']['revision']:
                    raise HTTPException(409,'physical model revision changed; refresh')
            model_id=model_id or uuid4().hex
            name=body.get('model_name',old['model_name'] if old else None)
            params={**(old['litellm_params'] if old else {}),**body.get('litellm_params',{})}
            owned = platform_owned or bool(old and old["model_info"].get("platform_owner") == PLATFORM_OWNER and blocked is not None)
            params,_=self.validate(org,name,params,platform_owned=owned)
            namespace=self._namespace(org)
            name=name if name.startswith(namespace) else namespace+name
            collision=await (await c.execute('SELECT model_id FROM semantier_gateway.physical_models WHERE organization_id=%s AND model_name=%s',(org,name))).fetchone()
            if collision and collision['model_id']!=model_id:raise HTTPException(409,'physical model name already exists')
            row={'model_name':name,'litellm_params':params,'model_info':{'id':model_id,
                'blocked':bool(blocked) if blocked is not None else bool(old and old['model_info'].get('blocked')),
                'previous_revision':old['model_info']['revision'] if old else None}}
            if owned:row['model_info']['platform_owner']=PLATFORM_OWNER
            version=info.get('model_version',(old or {}).get('model_info',{}).get('model_version'))
            if version is not None:row['model_info']['model_version']=version
            revision=canonical_hash(row)
            row['model_info']['revision']=revision
            await c.execute('''INSERT INTO semantier_gateway.physical_model_versions(organization_id,model_id,revision,body,actor_user_id)
                VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING''',(org,model_id,revision,Jsonb(row),actor))
            await c.execute('''INSERT INTO semantier_gateway.physical_models VALUES(%s,%s,%s,%s)
                ON CONFLICT(organization_id,model_id) DO UPDATE SET model_name=excluded.model_name,revision=excluded.revision''',(org,model_id,name,revision))
            await c.execute('INSERT INTO semantier_gateway.objects VALUES(%s,%s,%s) ON CONFLICT DO NOTHING',(org,'model',model_id))
        return row
