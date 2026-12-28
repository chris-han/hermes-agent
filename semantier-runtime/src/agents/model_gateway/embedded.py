"""In-process SDK execution; admission, raw capture and finance retain their owners."""
from dataclasses import dataclass
import asyncio
import anyio
import os
import json
import re
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from contracts.model_gateway import (
    OPENAI_RESPONSES, OPENAI_RESPONSES_SOL_MODEL, OPENAI_RESPONSES_ASTRA_MODEL, OPENAI_RESPONSES_ASTRA_USAGE_PINS,
    OPENAI_RESPONSES_MODEL_BY_PINS, canonical_hash, native_fingerprint,
)
from agents.model_gateway.account_sync_store import AccountSyncStore
from agents.model_gateway.embedded_registry import EmbeddedRegistry,PLATFORM_OWNER
from agents.model_gateway.proxy_capture import AttemptCapture, CaptureTransport, _attempt
from agents.tenant_secret_policy import resolve_secret


@dataclass(frozen=True)
class EmbeddedAccess:
    user_id: str
    organization_id: str
    workspace_id: str
    account_id: str
    currency: str
    desired_revision: str
    access_revision: int

    @property
    def attribution(self):
        return {'execution_backend':'embedded_sdk','account_policy_revision':self.desired_revision,
                'account_access_revision':self.access_revision}


class EmbeddedAccountAccess(AccountSyncStore):
    """Reuse governed account policy without requiring a mirrored native Team/Key."""
    async def selected_credential(self, actor, deployment, current_revision=None):
        async with await self.connection() as c:
            policy=await self._policy(c,actor.organization_id,deployment.account_id,deployment.currency,self.billing_schema)
        member=next((m for m in policy['members'] if m['user_id']==actor.user_id),None)
        if (actor.organization_id!=deployment.organization_id or 'model:invoke' not in actor.permissions
                or not member or not member['active'] or not member['invoke_permitted']):
            raise HTTPException(403,'current account model access required')
        route={'deployment_id':deployment.deployment_id,'revision':deployment.revision,'config_fingerprint':deployment.config_fingerprint}
        if route not in policy['routes']:raise HTTPException(409,'deployment changed; refresh')
        if not policy['account_eligible']:
            reason = policy['eligibility_reason']
            codes = {'NO_FUNDING':('cloud_credit_insufficient','top_up'),
                     'BUDGET_UNAVAILABLE':('cloud_budget_exceeded','review_budget'),
                     'SUSPENDED':('cloud_billing_reconciliation_required','review_billing')}
            code, recovery = codes.get(reason, ('cloud_model_access_missing','review_access'))
            raise HTTPException(402 if reason in {'NO_FUNDING','BUDGET_UNAVAILABLE'} else 403,
                                {'code':code,'recovery':recovery})
        revision=canonical_hash(policy)
        if current_revision is not None and revision!=current_revision:
            raise HTTPException(409,'account policy changed; retry admission')
        return EmbeddedAccess(actor.user_id,actor.organization_id,actor.workspace_id,
            deployment.account_id,deployment.currency,revision,member['access_revision'])


class SDKStream(httpx.AsyncByteStream):
    def __init__(self, stream, client, attempt):
        self.stream,self.client,self.attempt=stream,client,attempt
        self.closed=False

    async def __aiter__(self):
        token=_attempt.set(self.attempt)
        try:
            async for item in self.stream:
                yield ('data: '+item.model_dump_json(exclude_none=True)+'\n\n').encode()
            yield b'data: [DONE]\n\n'
        finally:
            try:await self.aclose()
            finally:_attempt.reset(token)

    async def aclose(self):
        if not self.closed:
            with anyio.CancelScope(shield=True):
                try:await self.stream.aclose()
                finally:await self.client.close()
                self.closed=True


class EmbeddedClient:
    execution_backend='embedded_sdk'

    def __init__(self, store, billing, origins, *, env=None):
        self.store,self.billing=store,billing
        self.registry=EmbeddedRegistry(store,origins)
        self.origins=dict(origins)
        self.env=os.environ if env is None else env
        try:
            self.egress_proxies=json.loads(self.env.get('SEMANTIER_MODEL_EGRESS_PROXIES','{}'))
            if not isinstance(self.egress_proxies,dict) or set(self.egress_proxies)-set(self.origins):
                raise ValueError()
            for value in self.egress_proxies.values():
                target=urlsplit(value)
                target.port
                if (target.scheme not in {'http','https'} or not target.hostname or target.username or target.password
                        or target.path not in {'','/'} or target.query or target.fragment):
                    raise ValueError()
        except (ValueError,TypeError,AttributeError):
            raise ValueError('explicit proxy for an admitted model origin required') from None

    async def close(self):
        # Each admitted request owns its SDK/HTTPX client through response close.
        pass

    def adopt_pricing_projection(self, projection):
        """Adopt one validated operational SDK map; never activate Billing prices."""
        import hashlib
        import json
        from billing.supplier_pricing_projection import canonical
        if not isinstance(projection,dict) or projection.get('account_effective') is not False:
            raise ValueError('operational projection required')
        price_map=projection.get('map')
        if (not isinstance(price_map,dict) or not price_map
            or any(not isinstance(key,str) or not key or not isinstance(value,dict) for key,value in price_map.items())):
            raise ValueError('nonempty pricing map of model objects required')
        raw=canonical(price_map)
        if hashlib.sha256(raw).hexdigest()!=projection.get('sha256'):
            raise ValueError('pricing projection hash mismatch')
        native=hashlib.sha1(b'blob %d\0'%len(raw)+raw,usedforsecurity=False).hexdigest()
        if native!=projection.get('native_revision'):
            raise ValueError('pricing projection revision mismatch')
        import litellm
        from copy import deepcopy
        from litellm.litellm_core_utils.get_model_cost_map import adopt_model_cost_map
        # The SDK may reapply runtime registrations and mutate its input. Keep
        # the immutable projection detached from that process-local state.
        previous=deepcopy(litellm.model_cost)
        try:
            count=adopt_model_cost_map(json.loads(raw))
        except Exception:
            litellm.model_cost=previous
            litellm.utils._invalidate_model_cost_lowercase_map()
            raise
        try:
            observed=hashlib.sha256(canonical(litellm.model_cost)).hexdigest()
        except (TypeError,ValueError):
            observed=None
        return {'projection_sha256':projection['sha256'],'native_revision':native,'model_count':count,
                'observed_sha256':observed,'worker_convergence':'UNKNOWN','account_effective':False}

    def observe_pricing_projection(self, projection):
        """Observe this process only; never claim cross-worker convergence."""
        import litellm
        from billing.supplier_pricing_projection import digest
        observed=digest(litellm.model_cost)
        matches=observed==projection.get('sha256')
        revision=projection.get('native_revision') if matches else None
        return {'observed_map_sha256':observed,'matches_projection':matches,
                'source_revision':revision,'etag':revision,'source':'embedded-sdk-process',
                'is_env_forced':False,'worker_convergence':'UNKNOWN'}

    async def recover_selected_pricing(self):
        """Restore an effective embedded selection once under the pointer owner's lock."""
        async with self.billing.connection() as connection:
            await connection.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('supplier-pricing-global-pointer',))
            selected=await (await connection.execute('''SELECT a.projection_version,a.effective_revision,a.state,p.payload
                FROM supplier_pricing_active a LEFT JOIN supplier_pricing_projections p
                ON p.organization_id=a.organization_id AND p.version_id=a.projection_version
                WHERE a.singleton''')).fetchone()
            if selected is None:return {'status':'NOT_SELECTED','worker_convergence':'UNKNOWN'}
            if not isinstance(selected.get('payload'),dict):
                raise ValueError('selected pricing projection missing')
            if selected['payload'].get('activation_backend')!='embedded_sdk':
                return {'status':'LEGACY_UNAVAILABLE','worker_convergence':'UNKNOWN'}
            if selected.get('state')!='EFFECTIVE_ONE_WORKER':
                return {'status':'NOT_EFFECTIVE','worker_convergence':'UNKNOWN'}
            adopted=self.adopt_selected_pricing_projection(selected)
            return {**adopted,'status':'ADOPTED_ONE_PROCESS'}

    def adopt_selected_pricing_projection(self, selected):
        """Validate a durable embedded-owned effective selection before adoption."""
        from billing.supplier_pricing_projection import digest
        if not isinstance(selected,dict) or not isinstance(selected.get('payload'),dict):
            raise ValueError('selected pricing projection required')
        payload=selected['payload']
        if payload.get('activation_backend')!='embedded_sdk':
            raise ValueError('selected pricing projection is not embedded-owned')
        if selected.get('projection_version')!='sha256:'+digest(payload):
            raise ValueError('selected pricing projection identity mismatch')
        if (selected.get('state')!='EFFECTIVE_ONE_WORKER'
            or selected.get('effective_revision')!=payload.get('native_revision')):
            raise ValueError('selected pricing projection is not durably effective')
        result=self.adopt_pricing_projection(payload)
        return {**result,'projection_version':selected['projection_version']}

    def supplier_secret(self, deployment, row):
        from agents.model_gateway.embedded_registry import PLATFORM_OWNER
        self.registry.validate(deployment.organization_id,row['model_name'],row['litellm_params'],
            platform_owned=row['model_info'].get('platform_owner') == PLATFORM_OWNER)
        reference=row['litellm_params']['api_key'].removeprefix('os.environ/')
        secret=resolve_secret(reference,workspace_env=None,platform_env=self.env,auth_cache=None)
        if not secret:raise HTTPException(503,'supplier credential unavailable')
        return secret.value

    def _openai_account_headers(self, row):
        if row['model_info'].get('platform_owner') == PLATFORM_OWNER:
            return {'organization': self.env.get('OPENAI_ORGANIZATION') or None,
                    'project': self.env.get('OPENAI_PROJECT') or None}
        # Organization-owned routes use only metadata attached to their existing
        # validated supplier credential reference, never the platform account.
        reference = row['litellm_params']['api_key'].removeprefix('os.environ/')
        organization = self.env.get(reference + '_OPENAI_ORGANIZATION')
        project = self.env.get(reference + '_OPENAI_PROJECT')
        if organization is None and project is None:
            return {}
        if any(not value or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value)
               for value in (organization, project)):
            raise HTTPException(503, 'incomplete or invalid scoped OpenAI account identity')
        return {'organization': organization, 'project': project}

    async def verify_binding(self, deployment, *, snapshot=None):
        from agents.model_gateway.physical_binding import extract_physical_binding
        row=await self.registry.get(deployment.organization_id,deployment.native_model_id)
        if (row['model_name']!=deployment.proxy_model or native_fingerprint(row)!=deployment.config_fingerprint):
            raise HTTPException(409,'physical model changed; rebind required')
        if row['model_info'].get('blocked'):raise HTTPException(403,'physical model is blocked')
        self.supplier_secret(deployment,row)
        expected_model = OPENAI_RESPONSES_MODEL_BY_PINS.get((deployment.normalizer_version, deployment.inclusion_rules_version))
        responses = expected_model is not None
        if responses and (self.env.get('SEMANTIER_ENVIRONMENT') != 'development'
                          or row['litellm_params'].get('model') != expected_model
                          or row['model_info'].get('model_version') != deployment.model_version
                          or expected_model == OPENAI_RESPONSES_ASTRA_MODEL
                             and row['litellm_params'].get('api_base') != 'https://api.openai.com/v1'):
            label = 'Astra' if expected_model == OPENAI_RESPONSES_ASTRA_MODEL else 'Sol'
            raise HTTPException(409, 'exact DEVELOPMENT '+label+' Responses binding required')
        return {**row, 'physical_binding': extract_physical_binding(
            row['litellm_params'], deployment.provider, native_protocol=OPENAI_RESPONSES if responses else None,
        )}

    async def operation(self, method, path, body=None, params=None, *, organization_id=None, actor_user_id=None):
        if (method,path)==('GET','/public/providers/fields'):
            import json
            from importlib.resources import files
            resource=files('litellm').joinpath('proxy/public_endpoints/provider_create_fields.json')
            return json.loads(resource.read_text(encoding='utf-8'))
        if (method,path)==('GET','/public/litellm_model_cost_map'):
            import litellm
            if (params or {}).get('catalog_only') in (True,'true'):
                from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
                from collections.abc import Mapping
                def mutable(value):
                    if isinstance(value,Mapping):return {key:mutable(item) for key,item in value.items()}
                    if isinstance(value,(list,tuple)):return [mutable(item) for item in value]
                    return value
                return mutable(GetModelCostMap.loaded_model_cost_map())
            return dict(litellm.model_cost)
        if (method,path)==('GET','/model/info'):
            rows=await self.registry.list(organization_id)
            model_id=(params or {}).get('litellm_model_id')
            if model_id is not None:
                rows=[row for row in rows if row.get('model_info',{}).get('id')==model_id]
            return {'data':rows}
        if not organization_id or not actor_user_id:
            raise HTTPException(403,'scoped physical configuration operator required')
        if method=='POST' and path=='/model/new':
            return await self.registry.put(organization_id,actor_user_id,body)
        if method=='PATCH' and path.startswith('/model/') and path.endswith('/update'):
            return await self.registry.put(organization_id,actor_user_id,body)
        if method=='POST' and path in {'/model/block','/model/unblock','/model/delete'}:
            model_id=body.get('model_id') or body.get('id')
            return await self.registry.put(organization_id,actor_user_id,
                {'model_info':{'id':model_id,'revision':body.get('revision')}},blocked=path!='/model/unblock')
        raise HTTPException(503,'embedded management operation unavailable')

    async def chat(self, body, invocation_id, attempt_id, *, credential=None, actor=None, deployment=None):
        if not isinstance(credential,EmbeddedAccess) or actor is None or deployment is None:
            raise HTTPException(503,'current embedded access required')
        if (credential.user_id,credential.organization_id,credential.workspace_id,credential.account_id,credential.currency)!=(
                actor.user_id,actor.organization_id,actor.workspace_id,deployment.account_id,deployment.currency):
            raise HTTPException(403,'embedded execution scope mismatch')
        if body.get('model')!=deployment.proxy_model:
            raise HTTPException(409,'embedded model binding mismatch')
        row=await self.verify_binding(deployment)
        physical_binding=row['physical_binding']
        astra=(deployment.normalizer_version,deployment.inclusion_rules_version)==OPENAI_RESPONSES_ASTRA_USAGE_PINS
        if astra or body.get('reasoning_effort') == 'max':
            if (not astra or physical_binding.get('provider_model_id') != OPENAI_RESPONSES_ASTRA_MODEL
                    or physical_binding.get('native_protocol') != OPENAI_RESPONSES):
                raise HTTPException(422,'exact Astra Responses max physical binding required')
            from agents.model_gateway.capabilities import validate_astra_responses_request
            validate_astra_responses_request({k:v for k,v in body.items() if k != 'semantier_task_context'},
                structured_output=(deployment.capability_profile or {}).get('structured_output'))
            physical_binding={**physical_binding,'expected_reasoning_effort':'max',
                              'expected_max_output_tokens':body['max_completion_tokens']}
        secret=self.supplier_secret(deployment,row)
        params=row['litellm_params']
        context = self._openai_account_headers(row) if deployment.provider == 'openai' else {}
        from openai import AsyncOpenAI, AsyncAzureOpenAI
        import litellm
        origin=str(httpx.URL(params['api_base']).copy_with(path='/',query=None,fragment=None)).rstrip('/')
        proxy_url=self.egress_proxies.get(origin)
        native_transport=None
        if proxy_url:
            from agents.model_gateway.tls_failure_capture import TlsFailureTransport
            native_transport=TlsFailureTransport(correlation=_attempt.get,proxy=proxy_url)
        capture=CaptureTransport(self.billing,self.origins,transport=native_transport)
        if deployment.provider=='bedrock':
            from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
            client=AsyncHTTPHandler(transport=capture,timeout=params['timeout'],follow_redirects=False)
        else:
            http_client=httpx.AsyncClient(transport=capture,
                timeout=params['timeout'],follow_redirects=False,trust_env=False)
        if deployment.provider=='azure':
            client=AsyncAzureOpenAI(api_key=secret,azure_endpoint=params['api_base'],api_version=params['api_version'],max_retries=0,http_client=http_client)
        elif deployment.provider!='bedrock':
            client=AsyncOpenAI(api_key=secret,base_url=params['api_base'],max_retries=0,http_client=http_client,**context)
        from pathlib import Path
        from hashlib import sha256
        from importlib.metadata import version, PackageNotFoundError
        try:
            sdk_version=version('litellm')
        except PackageNotFoundError:
            sdk_version=None
            project=Path(litellm.__file__).resolve().parents[1]/'pyproject.toml'
            if project.is_file():
                import tomllib
                sdk_version=tomllib.loads(project.read_text()).get('project',{}).get('version')
        identity={'engine':'litellm','version':sdk_version,
                  'module_sha256':sha256(Path(litellm.__file__).read_bytes()).hexdigest()}
        attempt=AttemptCapture(attempt_id,invocation_id=invocation_id,provider=deployment.provider,
            transformation_identity=identity,
            physical_binding=physical_binding)
        request={k:v for k,v in body.items() if k not in {'model','semantier_task_context'}}
        # OpenAI-compatible streaming APIs omit final usage unless requested.
        # Keep an explicit caller option intact; Bedrock reports native usage.
        if request.get('stream') and deployment.provider in {'dashscope','ark','azure','openai'}:
            request.setdefault('stream_options',{'include_usage':True})
        token=_attempt.set(attempt)
        try:
            provider_args={'api_version':params['api_version']} if deployment.provider=='azure' else {'aws_region_name':params['aws_region_name']} if deployment.provider=='bedrock' else {}
            if row['physical_binding'].get('native_protocol') == OPENAI_RESPONSES:
                from agents.model_gateway.capabilities import project_profile
                approval = project_profile(deployment, row).get('capabilities', {}).get('structured_output')
                if astra:
                    result = await _native_responses(client, request, attempt_id,
                        model=OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/'), structured_output=approval)
                else:
                    result = await _sol_responses(client, request, attempt_id, structured_output=approval)
            else:
                result=await litellm.acompletion(**request,model=params['model'],api_base=params['api_base'],
                    api_key=secret,num_retries=0,timeout=params['timeout'],client=client,caching=False,**provider_args)
            if body.get('stream'):
                return httpx.Response(200,stream=SDKStream(result,client,attempt),headers={'content-type':'text/event-stream'})
            wire=result.model_dump_json(exclude_none=True).encode()
            await client.close()
            return httpx.Response(200,content=wire,headers={'content-type':'application/json'})
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):await client.close()
            raise
        except Exception:
            with anyio.CancelScope(shield=True):await client.close()
            # No SDK exception text, headers, request or credential leaves this owner.
            raise HTTPException(502,{'code':'cloud_supplier_execution_unavailable','recovery':'review_provider'}) from None
        finally:
            _attempt.reset(token)


async def _sol_responses(client, request, attempt_id, *, structured_output=False):
    return await _native_responses(client,request,attempt_id,
        model=OPENAI_RESPONSES_SOL_MODEL.removeprefix('openai/'),structured_output=structured_output)


async def _native_responses(client, request, attempt_id, *, model, structured_output=False):
    """Use the SDK converter and the existing capture-bound OpenAI client."""
    from datetime import datetime, timezone
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse
    from agents.model_gateway.capabilities import validate_astra_responses_request, validate_sol_responses_request

    if model == OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/'):
        validate_astra_responses_request(request, structured_output=structured_output)
    elif model == OPENAI_RESPONSES_SOL_MODEL.removeprefix('openai/'):
        validate_sol_responses_request(request, structured_output=structured_output)
    else:
        raise ValueError('unsupported exact native Responses model')
    messages = request['messages']
    optional = {key: value for key, value in request.items()
                if key not in ('messages', 'stream', 'temperature') and value is not None}
    optional.setdefault('reasoning_effort', 'medium')
    logging = Logging(model=model, messages=messages, stream=False, call_type='responses',
                      start_time=datetime.now(timezone.utc), litellm_call_id=attempt_id, function_id=attempt_id)
    conversion = LiteLLMResponsesTransformationHandler()
    wire = conversion.transform_request(model, messages, optional, {}, {}, logging)
    del wire['litellm_logging_obj'], wire['client']
    if model == OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/'):
        wire['service_tier'] = 'default'  # Pin Standard tariff, not auto/Fast; reasoning remains max.
    native = await client.responses.create(**wire, store=False, include=['reasoning.encrypted_content'])
    if native.model != model or native.status not in ('completed', 'incomplete'):
        raise ValueError('exact terminal '+model+' response required')
    return conversion.transform_response(
        model, ResponsesAPIResponse.model_validate(native.model_dump()), ModelResponse(), logging,
        wire, messages, optional, {}, None,
    )


def account_readiness(connection, *, user_id, organization_id, row, billing_schema):
    """Synchronous identity-owner read; no supplier calls or mirrored key state."""
    from agents.model_gateway.account_sync_policy import policy_sync
    from agents.model_gateway.embedded_registry import PLATFORM_OWNER, validate_definition
    from contracts.model_gateway import native_fingerprint
    import json
    policy=policy_sync(connection,organization_id,row['account_id'],row['currency'],billing_schema)
    member=next((m for m in policy['members'] if m['user_id']==user_id),None)
    ready=False
    if member and member['eligible']:
        origins=json.loads(os.environ.get('SEMANTIER_MODEL_EGRESS_ORIGINS','{}'))
        deployments=connection.execute("SELECT body FROM semantier_gateway.deployments WHERE organization_id=%s AND body->>'account_id'=%s AND body->>'currency'=%s AND (body->>'enabled')::boolean=true",(organization_id,row['account_id'],row['currency'])).fetchall()
        for item in deployments:
            d=item['body']
            physical=connection.execute('''SELECT v.body FROM semantier_gateway.physical_models m JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision) WHERE m.organization_id=%s AND m.model_id=%s''',(organization_id,d['native_model_id'])).fetchone()
            if not physical:continue
            model=physical['body']
            if model['model_info'].get('blocked') or native_fingerprint(model)!=d['config_fingerprint']:continue
            try:validate_definition(organization_id,model['model_name'],model['litellm_params'],origins,
                platform_owned=model['model_info'].get('platform_owner')==PLATFORM_OWNER)
            except (ValueError,TypeError,HTTPException):continue
            reference=model['litellm_params']['api_key'].removeprefix('os.environ/')
            ready=bool(resolve_secret(reference,workspace_env=None,platform_env=os.environ,auth_cache=None))
            if ready:break
    return {'local_status':'READY','organization_id':organization_id,'billing_account_id':row['account_id'],
        'currency':row['currency'],'gateway_sync_status':'NOT_REQUIRED','inference_ready':ready,
        'reason':None if ready else policy['eligibility_reason'] or 'ROUTE_UNAVAILABLE','execution_backend':'embedded_sdk'}
