"""One source-complete Native provider request, with a durable pre-send claim."""
import json
from datetime import datetime
from urllib.parse import urlsplit
from agents.hermes_profile_binding import bind_workspace_profile
from agents.compatible_model_transport import bind_openai_structured_request, CompatibilityFailure


def read_tender_profile(ctx) -> dict:
    """Read the same scoped profile for qualification and live dispatch."""
    from agents.launcher import _workspace_bootstrap_lock
    from hermes_cli.config import read_user_config_raw, _CONFIG_LOCK

    with _workspace_bootstrap_lock(ctx.hermes_home), bind_workspace_profile(ctx.hermes_home), _CONFIG_LOCK:
        return read_user_config_raw()


def profile_qualification_matches(ctx, *, budget_ref, source_hashes, config, base_url, now):
    """Read-only test for the exact bounded profile record; generate still checks live credential/catalog."""
    from services.tender_professional_review import SCOPED_RECHECK_BUDGET_REF

    model=config.get('model') or {};qualification=config.get('tender_professional_review') or {}
    allowed_qualification={'budget_ref','provider','model','base_url','checked_at','expires_at',
        'worst_input_cny_per_million','worst_output_cny_per_million','conservative_cny_per_usd',
        'price_source','fx_source','scope','authorized_source_hashes'}
    try:
        expiry=datetime.fromisoformat(qualification['expires_at'].replace('Z','+00:00'))
        checked=datetime.fromisoformat(qualification['checked_at'].replace('Z','+00:00'))
        endpoint=urlsplit(base_url)
        allowed_hashes = set(qualification['authorized_source_hashes'])
        match_sources = (
            source_hashes == allowed_hashes if budget_ref == SCOPED_RECHECK_BUDGET_REF
            else source_hashes <= allowed_hashes
        )
        return (set(qualification)==allowed_qualification
            and qualification['scope']==[ctx.organization_id,ctx.workspace_id,ctx.user_id]
            and match_sources
            and expiry.utcoffset().total_seconds()==0 and checked.utcoffset().total_seconds()==0
            and checked <= now < expiry and (expiry-checked).total_seconds() <= 86400
            and qualification['budget_ref']==budget_ref
            and qualification['provider']=='alibaba' and qualification['model']=='qwen3.5-plus'
            and qualification['base_url'].rstrip('/')==base_url.rstrip('/')
            and qualification['worst_input_cny_per_million']==4
            and qualification['worst_output_cny_per_million']==24
            and qualification['conservative_cny_per_usd']==5
            and qualification['price_source']=='https://help.aliyun.com/zh/model-studio/qwen3-5-plus'
            and qualification['fx_source']=='https://www.safe.gov.cn/AppStructured/hlw/RMBQuery.do'
            and model.get('provider')=='alibaba' and model.get('default')=='qwen3.5-plus'
            and (model.get('base_url') or '').rstrip('/')==base_url.rstrip('/')
            and type(model.get('context_length')) is int and 4096<model['context_length']<=1000000
            and endpoint.scheme=='https' and endpoint.hostname.endswith('.cn-beijing.maas.aliyuncs.com')
            and endpoint.path.rstrip('/')=='/compatible-mode/v1')
    except (KeyError,TypeError,ValueError,AttributeError):
        return False


def validate_wire(raw, url, *, expected_url, instructions, input_text, json_schema):
    if url != expected_url or len(raw) > 200000:
        raise ValueError('UNQUALIFIED_PROFESSIONAL_ROUTE_OR_INPUT_SIZE')
    body=json.loads(raw)
    if (set(body)-{'model','messages','response_format','temperature','max_tokens','enable_thinking','stream'}
        or body.get('model') != 'qwen3.5-plus' or body.get('max_tokens') != 4096
        or body.get('enable_thinking') is not False or body.get('stream') is not False
        or body.get('temperature') != 0 or len(body.get('messages',[])) != 2
        or [m.get('role') for m in body['messages']] != ['system','user']):
        raise ValueError('UNQUALIFIED_PROFESSIONAL_REQUEST')
    try:
        return bind_openai_structured_request(body,instructions=instructions,input_text=input_text,json_schema=json_schema)
    except CompatibilityFailure as exc:
        raise ValueError(exc.reason) from exc


def generate(ctx, *, instructions, input_text, json_schema, before_send, capture, budget_ref=None):
    """Reuse Native credentials/SDK and PluginLlm, never its retry/fallback ladder.

    Called inside the route's owned worker; the injected async caller invokes
    its synchronous SDK once on that worker, not FastAPI's shared event loop.
    """
    import asyncio
    from datetime import datetime, timezone
    from hashlib import sha256
    from urllib.parse import urlsplit
    import httpx
    from openai import OpenAI
    from agent.auxiliary_client import resolve_provider_client
    from agent.plugin_llm import PluginLlm
    from agents.hermes_current_agent_llm import HermesCurrentAgentStructuredLlm
    from agents.model_gateway.selection import _byok_discovery_connection, _query_byok_models
    from services.tender_professional_review import BUDGET_REF

    budget_ref = BUDGET_REF if budget_ref is None else budget_ref
    key,base,_connection=_byok_discovery_connection(ctx,'alibaba')
    config = read_tender_profile(ctx)
    now=datetime.now(timezone.utc)
    packet=json.loads(input_text)
    if packet.get('mode') == 'SOURCE_ADVISORY':
        source_hashes = {packet['source_hash']}
        source_hashes.update(citation['source_hash'] for citation in packet['references'])
        source_hashes.update(document['source_hash'] for document in packet.get('design_source_documents', ()))
    else:
        source_hashes = {packet['tender']['identity']['sourceHash'], packet['screening']['identity']['sourceHash']}
    if not profile_qualification_matches(ctx, budget_ref=budget_ref, source_hashes=source_hashes,
            config=config, base_url=base, now=now):
        raise ValueError('PROFESSIONAL_PROVIDER_PRICE_OR_BUDGET_NOT_QUALIFIED')
    model=config.get('model') or {}
    qualification=config.get('tender_professional_review') or {}
    expiry=datetime.fromisoformat(qualification['expires_at'].replace('Z','+00:00'))
    catalog=_query_byok_models('alibaba',key,base)
    if 'qwen3.5-plus' not in {row['id'] for row in catalog['models']}:
        raise ValueError('PROFESSIONAL_MODEL_ENTITLEMENT_NOT_ESTABLISHED')
    expected_url=base.rstrip('/')+'/chat/completions'
    attempts=0
    def guard(request):
        nonlocal attempts
        if attempts or request.method!='POST' or request.headers.get('authorization')!='Bearer '+key:
            raise ValueError('PROFESSIONAL_REDISPATCH_FORBIDDEN')
        if datetime.now(timezone.utc)>=expiry:
            raise ValueError('PROFESSIONAL_QUALIFICATION_EXPIRED')
        raw=request.read()
        binding=validate_wire(raw,str(request.url),expected_url=expected_url,
            instructions=instructions,input_text=input_text,json_schema=json_schema)
        token_upper=4*len(raw)+1024
        cost_upper=(token_upper*4+4096*24)/1000000/5
        if token_upper+4096>model['context_length'] or token_upper>991808 or cost_upper>1:
            raise ValueError('PROFESSIONAL_RESERVATION_INSUFFICIENT')
        wire=dict(request_url=str(request.url),request_body=raw.decode('utf-8'),request_sha256='sha256:'+sha256(raw).hexdigest(),
            provider='alibaba',model='qwen3.5-plus',material_binding=binding,
            effective_context_limit=model['context_length'],token_upper_bound=token_upper,token_bound_basis='CONSERVATIVE_4X_SERIALIZED_BYTES_PLUS_1024_NOT_EXACT_TOKENIZER',
            max_output_tokens=4096,cost_upper_usd=cost_upper,reservation_usd=1,
            qualification=qualification,credential_source='workspace provider owner: DASHSCOPE_API_KEY',
            credential_fingerprint='sha256:'+sha256(key.encode()).hexdigest())
        claim=before_send(wire)
        if claim is None:
            raise ValueError('PROFESSIONAL_ATTEMPT_ALREADY_RETAINED_NO_RETRY')
        capture['request']=claim
        attempts+=1
    def received(response):
        raw=response.read()
        capture['provider_request_id']=response.headers.get('x-request-id') or response.headers.get('request-id')
        capture['raw_response']=dict(http_status=response.status_code,body=raw.decode('utf-8',errors='replace'),sha256='sha256:'+sha256(raw).hexdigest())
    owned=httpx.Client(transport=httpx.HTTPTransport(retries=0),trust_env=False,timeout=120,follow_redirects=False,
        event_hooks={'request':[guard],'response':[received]})
    from contextlib import ExitStack
    from agent.secret_scope import build_profile_secret_scope,set_secret_scope,reset_secret_scope,set_multiplex_context,reset_multiplex_context
    with bind_workspace_profile(ctx.hermes_home),ExitStack() as scopes:
        token=set_secret_scope(build_profile_secret_scope(ctx.hermes_home),profile_home=str(ctx.hermes_home))
        scopes.callback(reset_secret_scope,token)
        token=set_multiplex_context(True);scopes.callback(reset_multiplex_context,token)
        client,resolved_model=resolve_provider_client('alibaba','qwen3.5-plus',explicit_base_url=base,explicit_api_key=key,api_mode='chat_completions')
    if not isinstance(client,OpenAI) or resolved_model!='qwen3.5-plus':
        owned.close();raise ValueError('NATIVE_PROFESSIONAL_ADAPTER_NOT_QUALIFIED')
    guarded=client.with_options(max_retries=0,http_client=owned)
    async def invoke(**kwargs):
        response=guarded.chat.completions.create(model=resolved_model,messages=kwargs['messages'],temperature=0,
            max_tokens=4096,stream=False,extra_body={'response_format':{'type':'json_object'},'enable_thinking':False})
        capture['provider_request_id']=capture.get('provider_request_id') or getattr(response,'_request_id',None) or response.id
        capture['usage']=response.usage.model_dump(mode='json') if response.usage else {}
        if len(response.choices)!=1 or response.choices[0].finish_reason!='stop':
            raise ValueError('PROFESSIONAL_OUTPUT_INCOMPLETE')
        return 'alibaba',resolved_model,response
    adapter=HermesCurrentAgentStructuredLlm(plugin_llm=PluginLlm(plugin_id='tender_contextgraph_builder',async_caller=invoke))
    try:
        return asyncio.run(adapter.generate_structured(instructions=instructions,input_text=input_text,
            json_schema=json_schema,schema_name='tender_professional_assessment_v1',purpose='tender_professional_review'))
    except Exception as exc:
        if 'request' not in capture:
            cause=exc
            while cause is not None:
                if isinstance(cause,ValueError):
                    if cause is exc:
                        raise
                    raise cause from exc
                cause=cause.__cause__
        raise
    finally:
        guarded.close()
