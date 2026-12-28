"""Policy admission and one physical-send lifecycle, independent of settlement state."""
from __future__ import annotations
import json
import asyncio
from contextlib import aclosing
import logging
import os
import re
import anyio
from dataclasses import replace
from decimal import Decimal
import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from contracts.model_gateway import (OPENAI_RESPONSES, OPENAI_RESPONSES_USAGE_PINS,
    OPENAI_RESPONSES_ASTRA_MODEL, OPENAI_RESPONSES_ASTRA_USAGE_PINS, canonical_hash, validate_chat, task_context)
from billing.native_evidence import final_native_observation
from billing.visibility import customer_projection


logger = logging.getLogger(__name__)


async def _stream_chunks(stream, *, idle=60, total=180):
    """Limit supplier silence separately from the whole Workspace turn."""
    iterator = aiter(stream)
    async with asyncio.timeout(total):
        while True:
            async with asyncio.timeout(idle):
                chunk = await anext(iterator, None)
            if chunk is None:
                return
            yield chunk


def _invocation_response(actor, invocation, **fields):
    payload = {'object': 'semantier.invocation', 'invocation': invocation, **fields}
    if 'billing:manage' not in actor.permissions:
        payload = customer_projection(payload)
    return JSONResponse(payload)


def response_cache_policy(backend, version):
    """Project the same bounded server policy used by request admission."""
    if backend != 'embedded_sdk' or not version:
        return {'status': 'disabled', 'version': None}
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', version):
        return {'status': 'invalid', 'version': None}
    return {'status': 'enabled', 'version': version}


class GatewayService:
    def __init__(self, *, store, billing, proxy, enabled=False, account_sync_store=None):
        self.store,self.billing,self.proxy=store,billing,proxy
        self.enabled=enabled
        self.account_sync_store=account_sync_store

    async def authorized_deployments(self,actor):
        from billing.offer_catalog import WINGMAN_DOCUMENT_ALIAS, managed_offer_id

        scopes={(r['account_id'],r['currency'],r['funding']) for r in await self.store.account_rows(actor,self.billing.schema)}
        routes=[d for d in await self.store.deployments(actor.organization_id) if d.enabled and (d.account_id,d.currency,d.funding) in scopes
            and (getattr(actor,'model_scope',None) is None or d.deployment_id in actor.model_scope)]
        if any(d.alias == WINGMAN_DOCUMENT_ALIAS for d in routes):
            published = await self.billing.published_model_prices()
            current = {(row['model_id'], row['customer_price_version']) for row in published['data']}
            routes = [d for d in routes if d.alias != WINGMAN_DOCUMENT_ALIAS or (
                d.currency == 'CNY' and (managed_offer_id(d), d.customer_price_version) in current)]
        if getattr(self,'offer_catalog_enabled',False):
            from billing.offer_catalog import read_configuration,route_matches_offer
            config=await read_configuration(self.billing,published=True)
            if config is None:raise HTTPException(503,'Offer catalog unavailable')
            routes=[d for d in routes if route_matches_offer(config,d)]
        return routes

    async def catalog(self, actor, model=None, *, account_id=None):
        from agents.model_gateway.capabilities import project_profile
        allowed=await self.authorized_deployments(actor)
        if account_id is not None and not any(d.account_id==account_id for d in allowed):
            raise HTTPException(403,'account catalog unavailable')
        routes = [d for d in allowed if (model is None or d.alias == model) and (account_id is None or d.account_id==account_id)]
        if model is not None and len(routes) != 1:
            raise HTTPException(404 if not routes else 409, 'no unique allowed deployment')
        if not routes:
            return {'object':'list', 'data':[]}
        if self.proxy is None:raise HTTPException(503,{'code':'cloud_metadata_unavailable','retryable':True,'recovery':'retry_models'})
        try:
            async with asyncio.timeout(5):
                snapshot = await self.proxy.operation('GET','/model/info')
                profiles = [project_profile(d, await self.proxy.verify_binding(d,snapshot=snapshot)) for d in routes]
        except (TimeoutError, httpx.TimeoutException):
            raise HTTPException(503,{'code':'cloud_metadata_timeout','retryable':True,'recovery':'retry_models'}) from None
        except httpx.RequestError:
            raise HTTPException(503,{'code':'cloud_metadata_unavailable','retryable':True,'recovery':'retry_models'}) from None
        catalog_revision=None
        if getattr(self,'offer_catalog_enabled',False):
            from billing.offer_catalog import read_configuration,customer_metadata,managed_offer_id
            config=await read_configuration(self.billing,published=True)
            if config is None:raise HTTPException(503,'Offer catalog unavailable')
            catalog_revision=config['revision']
            enriched=[]
            for profile,route in zip(profiles,routes):
                metadata=customer_metadata(config,managed_offer_id(route))
                if metadata is not None and (metadata['offer_state']!='PUBLISHED' or metadata['customer_price_version']!=route.customer_price_version):
                    raise HTTPException(409,'offer_revision_changed; refresh catalog')
                enriched.append({**profile,**(metadata or {}),'customer_price_version':route.customer_price_version})
            profiles=enriched
        return profiles[0] if model is not None else {'object':'list','data':profiles,'catalog_revision':catalog_revision}

    async def credential_for(self, actor, deployment, *, current_revision=None):
        if self.account_sync_store is None or self.proxy is None:
            raise HTTPException(503,'inference access preparation unavailable')
        return await self.account_sync_store.selected_credential(actor,deployment,current_revision=current_revision)

    async def _actor_for_context(self, ctx):
        """Internal producer entry; identity comes from the authenticated request owner.

        Recheck current membership and grants exactly as the HTTP facade does.
        Neither prompt data nor platform provider credentials establish an actor.
        """
        from agents.auth_session import RequestContext
        from agents.model_gateway.auth import GatewayActor, current_membership

        if not self.enabled:
            raise HTTPException(503, 'model gateway disabled')
        if not isinstance(ctx, RequestContext) or not ctx.authenticated:
            raise HTTPException(401, 'authenticated structured context required')
        if not ctx.organization_id or not current_membership(ctx.user_id, ctx.organization_id, ctx.workspace_id):
            raise HTTPException(403, 'current active membership required')
        permissions = await self.store.permissions(ctx.organization_id, ctx.user_id)
        if 'model:invoke' not in permissions:
            raise HTTPException(403, 'explicit model:invoke permission required')
        return GatewayActor(ctx.user_id, ctx.organization_id, ctx.workspace_id, frozenset(permissions))

    async def chat_for_context(self, ctx, body, idempotency_key, correlation=None, *, account_id=None, expected_profile_revision=None):
        actor = await self._actor_for_context(ctx)
        if len(json.dumps(body, ensure_ascii=False, allow_nan=False).encode()) > 1048576:
            raise HTTPException(413, 'chat request exceeds 1 MiB')
        if body.get('stream'):
            raise HTTPException(422, 'structured completion must be non-streaming')
        return await self.chat(actor, body, idempotency_key, correlation, account_id=account_id, expected_profile_revision=expected_profile_revision)

    async def routed_chat_for_context(self, ctx, body, idempotency_key, correlation=None, **policy):
        """Explicit private producer seam; no browser policy or customer activation."""
        from agents.model_gateway.routing import choose_only
        actor = await self._actor_for_context(ctx)
        chosen, decision = await choose_only(self, actor, body, **policy)
        return await self.chat(actor, {**body, 'model': chosen.alias}, idempotency_key,
            correlation, account_id=chosen.account_id, _routing_decision=decision)

    async def reexecute_for_context(self, ctx, predecessor_id, command, idempotency_key):
        actor = await self._actor_for_context(ctx)
        return await self.reexecute(actor, predecessor_id, command, idempotency_key)

    @staticmethod
    def _admission_error(exc):
        code=getattr(exc,'code','admission_rejected')
        status=404 if code=='not_found' else 409 if code in {'idempotency_conflict','predecessor_active','predecessor_hash_mismatch','request_relation_mismatch','task_policy_missing'} else 402
        recovery={'credits_exhausted':('cloud_credit_insufficient','top_up'),'budget_exceeded':('cloud_budget_exceeded','review_budget'),'reconciliation_pending':('cloud_billing_reconciliation_required','review_billing')}
        if code in recovery:
            name, action = recovery[code]
            return HTTPException(403 if code=='reconciliation_pending' else 402, {'code':name,'recovery':action})
        return HTTPException(status,code)

    async def reexecute(self, actor, predecessor_id, command, idempotency_key):
        from contracts.model_gateway import ModelReexecutionCommandV1
        from agents.model_gateway.auth import current_membership
        if not self.enabled: raise HTTPException(503,'model gateway disabled')
        if not current_membership(actor.user_id,actor.organization_id,actor.workspace_id) or 'model:invoke' not in actor.permissions or 'model:invoke' not in await self.store.permissions(actor.organization_id,actor.user_id):
            raise HTTPException(403,'current model:invoke authority required')
        try:
            command=ModelReexecutionCommandV1.model_validate(command.model_dump() if isinstance(command,ModelReexecutionCommandV1) else command)
            if not isinstance(idempotency_key,str) or not 1<=len(idempotency_key)<=200 or not idempotency_key.isascii() or any(not 33<=ord(c)<=126 for c in idempotency_key):
                raise ValueError('bounded ASCII Idempotency-Key required')
        except ValueError as exc:
            raise HTTPException(422,'invalid reexecution command') from exc
        try:
            parent=await self.billing.reexecution_predecessor(actor.organization_id,predecessor_id,actor.user_id,actor.workspace_id)
            if parent['idempotency_key'].startswith('winman-scheduled:'):
                raise HTTPException(409,'scheduled Wingman attempt cannot be re-executed')
            if getattr(actor,'account_id',None) is not None and (parent['account_id'],parent['currency']) != (actor.account_id,actor.currency):
                raise HTTPException(403,'credential account mismatch')
            if self.account_sync_store is None: raise HTTPException(503,'account authority unavailable')
            await self.account_sync_store.require_reexecution_access(actor,parent['account_id'],parent['currency'])
            recovered=await self.billing.recover_reexecution(actor.organization_id,parent['account_id'],actor.user_id,actor.workspace_id,idempotency_key,command.command_hash(predecessor_id,actor.user_id,actor.workspace_id))
        except ValueError as exc: raise self._admission_error(exc) from exc
        if recovered:
            return await self._reexecution_status(actor,recovered)
        return await self.chat(actor,command.request,idempotency_key,account_id=parent['account_id'],_reexecution=(predecessor_id,command,parent),
            expected_profile_revision=command.expected_profile_revision)

    async def _reexecution_status(self, actor, invocation):
        lineage=await self.billing.reexecution_lineage(actor.organization_id,invocation['invocation_id'])
        return _invocation_response(
            actor, invocation, reexecution=lineage, result_availability='NOT_RETAINED_BY_GATEWAY',
        )

    async def resolve(self, actor, alias, *, with_profile=False, account_id=None):
        if self.proxy is None:
            raise HTTPException(503,'inference access preparation unavailable')
        routes=[d for d in await self.authorized_deployments(actor) if d.alias==alias and (account_id is None or d.account_id==account_id)]
        if not routes:raise HTTPException(404,'no allowed deployment')
        if len(routes)!=1:raise HTTPException(409,'account_selection_required')
        try:
            native=await self.proxy.verify_binding(routes[0])
        except httpx.RequestError:
            raise HTTPException(503,'inference metadata unavailable; refresh before a new request') from None
        resolved = replace(routes[0],provider_model_id=native['litellm_params']['model'])
        if with_profile:
            from agents.model_gateway.capabilities import project_profile
            return resolved, native['physical_binding'], project_profile(resolved,native)
        return resolved,native['physical_binding']

    async def finish(self, actor, deployment, admitted):
        try:
            observations=await self.billing.read_raw_observations(actor.organization_id,admitted['attempt_id'])
            receipt=final_native_observation(observations,deployment.provider)
            if not receipt or not receipt.get('raw_usage'):
                await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])
                return
            if receipt.get('provider') != deployment.provider:
                raise ValueError('capture provider mismatch')
            if receipt.get('attempt_id',admitted['attempt_id']) != admitted['attempt_id']:
                raise ValueError('capture attempt mismatch')
            await self.billing.meter(organization_id=actor.organization_id,attempt_id=admitted['attempt_id'],
                event_id=receipt.get('event_id',admitted['attempt_id']),provider=receipt['provider'],
                raw_usage=receipt['raw_usage'],customer_price_version=deployment.customer_price_version,
                supplier_price_version=deployment.supplier_price_version,fx_version=deployment.fx_version)
            await self.billing.settle(actor.organization_id,admitted['invocation_id'])
        except Exception:
            logger.warning('gateway_finalization_failed category=FINALIZATION_ERROR invocation_id=%s attempt_id=%s',
                           admitted['invocation_id'],admitted['attempt_id'])
            await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])

    async def request_reservation(self, deployment, body, profile, *, basis=None, require_supplier_price=False):
        """Reserve bounded priced exposure before either admission path."""
        from billing.offer_catalog import WINGMAN_DOCUMENT_ALIAS, managed_route
        require_supplier_price = (require_supplier_price or getattr(deployment, 'alias', None) == WINGMAN_DOCUMENT_ALIAS
                                  or getattr(deployment, 'normalizer_version', None) in {OPENAI_RESPONSES_USAGE_PINS[0], OPENAI_RESPONSES_ASTRA_USAGE_PINS[0]})
        if not (require_supplier_price or deployment.funding == 'CUSTOMER_CLOUD' or
                getattr(self, 'offer_catalog_enabled', False) and managed_route(deployment)
                and deployment.funding == 'SEMANTIER_CREDITS'):
            return deployment.max_cost
        from agents.model_gateway.capabilities import messages_have_bounded_text_content
        from billing.rating import conservative_reservation, resolve_price
        from datetime import datetime, timezone
        from decimal import ROUND_CEILING, localcontext
        context = profile.get('context_window')
        cap = body.get('max_completion_tokens', body.get('max_tokens'))
        if type(context) is not int or type(cap) is not int or not 0 < cap <= context:
            raise HTTPException(422, 'request_reservation_unavailable')
        input_bound = len(json.dumps(body, ensure_ascii=False).encode()) + 64 * len(body['messages'])
        astra = getattr(deployment, 'normalizer_version', None) == OPENAI_RESPONSES_ASTRA_USAGE_PINS[0]
        if astra:
            from agents.model_gateway.capabilities import astra_responses_input_bound
            input_bound = astra_responses_input_bound(body)
        media = (any(isinstance(m.get('content'), list) for m in body['messages'])
                 and not messages_have_bounded_text_content(body['messages']))
        if media:
            # Unknown/media tokenization is provider-owned: retain the declared
            # input-context reservation unless every content shape is bounded text.
            input_bound = context
        # validate_profile_request already gates the token-bearing prompt and output.
        # Keep the larger full-wire bound for cost reservation without treating
        # generation controls as another context-window limit.
        amounts = []
        calculations = []
        try:
            async with self.billing.connection() as connection:
                prices = []
                if deployment.customer_price_version:
                    prices.append(('customer', await self.billing.get_price(deployment.customer_price_version, connection=connection)))
                if not deployment.supplier_price_version and (
                        require_supplier_price or deployment.funding == 'CUSTOMER_CLOUD'):
                    raise ValueError('supplier reservation price required')
                if deployment.supplier_price_version:
                    prices.append(('supplier', await self.billing.get_price(deployment.supplier_price_version, 'supplier', connection=connection)))
            if not prices:
                raise ValueError('reservation price required')
            fx = None
            for kind, price in prices:
                if astra and (price.provider != 'openai' or price.model != OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/')):
                    raise ValueError('exact Astra tariff binding required')
                resolve_price([price], input_bound, at=datetime.now(timezone.utc).isoformat())
                amount = conservative_reservation(input_bound, cap, price)
                if price.currency != deployment.currency:
                    if not deployment.fx_version:
                        raise ValueError('reservation FX unavailable')
                    fx = fx or await self.billing.get_fx(deployment.fx_version)
                    with localcontext() as money_context:
                        money_context.prec = 50
                        amount = fx.convert(amount, price.currency, deployment.currency)
                amounts.append(amount.quantize(Decimal('.000000000001'), rounding=ROUND_CEILING))
                if require_supplier_price and kind == 'supplier' and basis is not None:
                    basis['supplier_bound'] = str(amounts[-1])
                calculations.append({'price_version': price.version_id, 'price_currency': price.currency,
                    'amount': str(amounts[-1]), 'currency': deployment.currency})
        except ValueError:
            raise HTTPException(503, 'request_reservation_pricing_unavailable') from None
        reservation = max(deployment.max_cost, *amounts)
        if getattr(deployment, 'alias', None) == WINGMAN_DOCUMENT_ALIAS and reservation > deployment.max_cost:
            raise HTTPException(422, 'Wingman document reservation exceeds its route ceiling')
        if basis is not None:
            basis.update({'version':'priced-request-bound-v1', 'input_bound':input_bound,
                'output_bound':cap, 'input_basis':'declared-media-context' if media else 'serialized-utf8-plus-framing',
                'capability_revision':profile.get('revision'), 'customer_price_version':deployment.customer_price_version,
                'supplier_price_version':deployment.supplier_price_version, 'fx_version':deployment.fx_version,
                'currency':deployment.currency, 'route_floor':str(deployment.max_cost),
                'calculations':calculations, 'reservation':str(reservation)})
        return reservation

    async def chat(self, actor, body, idempotency_key, correlation=None, *, _reexecution=None, expected_profile_revision=None, account_id=None, _routing_decision=None, scheduled_route=False):
        try:
            body=validate_chat(body)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        if not idempotency_key or len(idempotency_key)>200:
            raise HTTPException(400,'Idempotency-Key required (max 200 characters)')
        if account_id is not None:
            d,physical_binding,profile=await self.resolve(actor,body['model'],with_profile=True,account_id=account_id)
        else:
            d,physical_binding,profile=await self.resolve(actor,body['model'],with_profile=True)
        astra = (getattr(d,'normalizer_version',None), getattr(d,'inclusion_rules_version',None)) == OPENAI_RESPONSES_ASTRA_USAGE_PINS
        if astra or body.get('reasoning_effort') == 'max':
            if (not astra or d.provider_model_id != OPENAI_RESPONSES_ASTRA_MODEL
                    or body.get('model') != OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/')
                    or not expected_profile_revision or expected_profile_revision != profile.get('revision')
                    or getattr(self.proxy,'execution_backend',None) != 'embedded_sdk'
                    or not physical_binding or physical_binding.get('native_protocol') != OPENAI_RESPONSES
                    or physical_binding.get('provider_model_id') != OPENAI_RESPONSES_ASTRA_MODEL
                    or physical_binding.get('api_base') != 'https://api.openai.com/v1'):
                raise HTTPException(422, 'exact signed current Astra Responses max route required')
            from agents.model_gateway.capabilities import validate_astra_responses_request, task_token_reservation_bound
            validate_astra_responses_request(body, structured_output=profile.get('capabilities', {}).get('structured_output'))
            if task_token_reservation_bound(body, profile) is None:
                raise HTTPException(422, 'bounded Astra reasoning and visible-output reservation required')
            physical_binding={**physical_binding, 'expected_reasoning_effort':'max',
                              'expected_max_output_tokens':body['max_completion_tokens']}
        elif physical_binding and physical_binding.get('native_protocol') == OPENAI_RESPONSES:
            from agents.model_gateway.capabilities import validate_sol_responses_request
            validate_sol_responses_request(body, structured_output=profile.get('capabilities', {}).get('structured_output'))
        if _routing_decision is not None:
            from agents.model_gateway.routing import validate_choice
            await validate_choice(self, actor, d, _routing_decision, body)
        try: context=task_context(actor,d.account_id,d.currency,correlation or {})
        except ValueError as exc:raise HTTPException(422,str(exc)) from exc
        from agents.scheduled_wingman_dispatch import BUSINESS_PREFIX, MAX_OUTPUT_TOKENS

        business_ref = (context or {}).get("business_object_ref", "")
        scheduled = idempotency_key.startswith(BUSINESS_PREFIX) or business_ref.startswith(BUSINESS_PREFIX)
        if scheduled != scheduled_route:
            raise HTTPException(422, "scheduled Wingman requires its private Billing admission route")
        if scheduled:
            from agents.wingman_continuation import TOOL

            task_id = (context or {}).get("task_id", "")
            output_cap = body.get("max_completion_tokens", body.get("max_tokens"))
            if (not re.fullmatch(r"[0-9a-f]{32}", task_id)
                    or context.get("run_id") != task_id
                    or idempotency_key != business_ref
                    or not re.fullmatch(BUSINESS_PREFIX + r"winman-collection-[0-9a-f]{64}", business_ref)
                    or d.currency != "CNY" or d.provider != "dashscope" or body.get("stream")
                    or not d.provider_model_id.rsplit("/", 1)[-1].startswith("qwen")
                    or output_cap > MAX_OUTPUT_TOKENS
                    or body.get("enable_thinking", False) or "reasoning_effort" in body
                    or body.get("tools") != [TOOL] or body.get("tool_choice") != "auto"
                    or any(not isinstance(message, dict) or not isinstance(message.get("content"), str)
                           or message.get("role") not in {"system", "user", "assistant"} for message in body["messages"])
                    or not expected_profile_revision or _reexecution is not None):
                raise HTTPException(422, "exact scheduled Wingman Billing admission required")
        release_smoke = context.get('purpose') == 'ecs-release-smoke'
        if release_smoke:
            from contracts.release_smoke import release_capability_revision

            try:
                revision = release_capability_revision(context.get('run_id'))
            except ValueError as exc:
                raise HTTPException(422, 'pinned release run required') from exc
            message = body['messages'][0]
            if (scheduled or _reexecution is not None or expected_profile_revision != revision
                    or body['model'] != 'qwen3.5-plus' or d.currency != 'CNY' or d.provider != 'dashscope'
                    or body.keys() != {'model', 'messages', 'max_tokens', 'enable_thinking'}
                    or body['max_tokens'] != 16 or body['enable_thinking'] is not False
                    or len(body['messages']) != 1 or not isinstance(message, dict)
                    or message.keys() != {'role', 'content'} or message['role'] != 'user'
                    or not isinstance(message['content'], str) or not 0 < len(message['content'].encode()) <= 128):
                raise HTTPException(422, 'exact bounded release smoke admission required')
        from agents.model_gateway.capabilities import validate_profile_request
        validate_profile_request(body,profile,expected_profile_revision)
        if 'enable_thinking' in body and d.provider != 'dashscope':
            raise HTTPException(422, 'enable_thinking is unsupported by this deployment')
        for capability in ('tools','stream'):
            if body.get(capability) and capability not in d.capabilities:
                raise HTTPException(422,'unsupported capability: '+capability)
        from agents.model_gateway.capabilities import task_token_reservation_bound
        token_bound=None
        if expected_profile_revision is not None or 'enable_thinking' not in body:
            token_bound=task_token_reservation_bound(body,profile)
        reservation_basis={}
        if scheduled or release_smoke:
            reservation = await self.request_reservation(d, body, profile, basis=reservation_basis,
                                                         require_supplier_price=True)
            if Decimal(reservation_basis["supplier_bound"]) > Decimal("0.01"):
                detail = "release smoke supplier ceiling exceeded" if release_smoke else "scheduled Wingman supplier ceiling exceeded"
                raise HTTPException(422, detail)
        else:
            reservation=await self.request_reservation(d,body,profile,basis=reservation_basis)
        credential=await self.credential_for(actor,d)
        # Response caching is explicitly enabled by a server-owned versioned policy.
        # Dynamic task contexts, tools, streams and re-executions remain uncached.
        policy=response_cache_policy(getattr(self.proxy,'execution_backend',None),
            os.environ.get('SEMANTIER_RESPONSE_CACHE_POLICY_VERSION',''))
        cache_candidate=not body.get('stream') and not body.get('tools') and not context and _reexecution is None
        if cache_candidate and policy['status']=='invalid':
            raise HTTPException(503,'invalid response cache policy')
        cache_allowed=cache_candidate and policy['status']=='enabled'
        cache_policy=policy['version']
        # The account and funding are server-bound and included in the immutable request receipt.
        from billing.offer_catalog import WINGMAN_DOCUMENT_ALIAS, managed_offer_id
        published_offer = managed_offer_id(d) if (getattr(self,'offer_catalog_enabled',False)
                                                or d.alias == WINGMAN_DOCUMENT_ALIAS) else None
        try:
            admission=dict(organization_id=actor.organization_id,account_id=d.account_id,
                deployment_id=d.deployment_id,funding=d.funding,
                currency=d.currency,max_cost=reservation,attribution={'actor_user_id':actor.user_id,
                **({'client_key_id':actor.token_id} if getattr(actor,'token_id',None) else {}),
                **({'routing_decision': _routing_decision} if _routing_decision is not None else {}),
                **(credential.attribution if hasattr(credential,'attribution') else {
                    'native_credential_generation':credential.generation,
                    'native_desired_revision':credential.desired_revision,
                    'native_target_instance_id':credential.target_instance_id}),
                'requested_alias':d.alias,'reservation_basis':reservation_basis.get('version','deployment-fixed'),
                **({'reservation_calculation':reservation_basis} if reservation_basis else {}),**({'platform_offer_id':published_offer} if published_offer else {}),'workspace_id':actor.workspace_id,**{k:v for k,v in (correlation or {}).items() if k in {'session_id','run_id','purpose'}},
                **({'task_context':context} if context else {}),
                'task_root_explicit':bool((correlation or {}).get('root_run_id')),
                **({'token_reservation_bound':token_bound} if token_bound is not None else {}),'deployment_revision':d.revision,'capability_revision':profile['revision'],
                'config_fingerprint':d.config_fingerprint,'region':d.region,'protocol':d.protocol,
                'provider':d.provider,'customer_price_version':d.customer_price_version,
                'supplier_price_version':d.supplier_price_version,'fx_version':d.fx_version,
                **({'normalizer_version':d.normalizer_version,'inclusion_rules_version':d.inclusion_rules_version}
                   if d.normalizer_version is not None else {}),
                'physical_binding':physical_binding,'provider_model_id':d.provider_model_id,'model_version':d.model_version,'version_status':d.version_status})
            if _reexecution is None:
                admitted=await self.billing.admit(**admission,operation='chat.completions',idempotency_key=idempotency_key,request_hash=canonical_hash({'request':body,'task_context':context}) if context and set(correlation or {})-{'session_id','run_id','purpose'} else canonical_hash(body))
            else:
                predecessor,command,parent=_reexecution
                admitted=await self.billing.admit_reexecution(**admission,actor_user_id=actor.user_id,workspace_id=actor.workspace_id,predecessor_id=predecessor,command_id=idempotency_key,command=command)
        except ValueError as exc:
            raise self._admission_error(exc) from exc
        if not admitted['created']:
            if admitted.get('attribution',{}).get('actor_user_id') != actor.user_id:
                raise HTTPException(409,'idempotency key already used')
            if _reexecution is not None: return await self._reexecution_status(actor,admitted)
            return _invocation_response(actor, admitted)
        if cache_allowed:
            try:
                await self.credential_for(actor,d,current_revision=credential.desired_revision)
                hit=await self.billing.complete_from_response_cache(actor.organization_id,admitted['invocation_id'],policy_version=cache_policy)
                if hit:
                    return JSONResponse(json.loads(hit['response']),headers={'x-semantier-invocation-id':admitted['invocation_id'],'x-semantier-attempt-id':admitted['attempt_id'],'x-semantier-cache':'HIT'})
            except BaseException:
                await self.billing.fail_before_send(actor.organization_id,admitted['invocation_id'])
                raise
        # A revoke/policy change after admission must release a definitely unsent
        # hold. A management credential is never an alternative data-plane key.
        try:
            await self.billing.mark_dispatching(actor.organization_id,admitted['invocation_id'])
            credential=await self.credential_for(actor,d,current_revision=credential.desired_revision)
        except BaseException:
            await self.billing.fail_before_send(actor.organization_id,admitted['invocation_id'])
            raise
        try:
            response=await self.proxy.chat({**body,'model':d.proxy_model,'semantier_task_context':admitted['attribution'].get('task_context',{})},admitted['invocation_id'],admitted['attempt_id'],
                credential=credential,actor=actor,deployment=d)
        except (httpx.ConnectError,httpx.ConnectTimeout,httpx.PoolTimeout) as exc:
            await self.billing.fail_before_send(actor.organization_id,admitted['invocation_id'])
            raise HTTPException(502,'private Proxy connection unavailable before send') from exc
        except BaseException:
            if getattr(self.proxy,'execution_backend',None)=='embedded_sdk':
                with anyio.CancelScope(shield=True):
                    try:
                        await self.billing.fail_before_send(actor.organization_id,admitted['invocation_id'])
                    except Exception:
                        await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])
            else:
                await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])
            raise
        headers={'x-semantier-invocation-id':admitted['invocation_id'],'x-semantier-attempt-id':admitted['attempt_id']}
        if _reexecution is not None:
            headers['x-semantier-predecessor-id']=_reexecution[0]
        if response.status_code >= 400:
            # Server-owned correlation only: Proxy bodies/headers may contain secrets.
            logger.warning('private Proxy invocation rejected: status=%d invocation_id=%s attempt_id=%s',
                           response.status_code, admitted['invocation_id'], admitted['attempt_id'])
            await response.aclose()
            await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])
            raise HTTPException(502,'private Proxy invocation rejected')
        if body.get('stream'):
            async def chunks():
                try:
                    async with aclosing(_stream_chunks(response.aiter_bytes())) as stream:
                        async for chunk in stream:
                            yield chunk
                finally:
                    # SDKs normally close after [DONE]. ASGI disconnect cancellation
                    # must not interrupt native-receipt-based financial finalization.
                    # finish keeps incomplete/conflicting native evidence held.
                    with anyio.CancelScope(shield=True):
                        try:
                            await response.aclose()
                        finally:
                            await self.finish(actor,d,admitted)
            return StreamingResponse(chunks(),media_type='text/event-stream',headers=headers)
        try:
            raw=await response.aread()
            result=json.loads(raw)
        except BaseException:
            await self.billing.mark_uncertain(actor.organization_id,admitted['invocation_id'])
            raise
        finally:
            await response.aclose()
        await self.finish(actor,d,admitted)
        if scheduled:
            evidence = await self.billing.export_invocation(actor.organization_id, admitted['invocation_id'])
            settled = evidence['invocation']
            usage = evidence['usage_observations']
            if (settled['execution_state'] != 'FINISHED'
                    or settled['settlement_state'] not in {'SETTLED', 'NOT_APPLICABLE'}
                    or not settled['settlement_id'] or settled['hold_active']
                    or not usage or any(u['supplier_cost'] is None or Decimal(u['supplier_cost']) > Decimal("0.01")
                                        for u in usage)):
                raise HTTPException(409, "scheduled Wingman Billing settlement requires reconciliation")
        if cache_allowed:
            try:
                await self.billing.retain_cache_candidate(actor.organization_id,admitted['invocation_id'],raw,policy_version=cache_policy,ttl_seconds=300)
            except Exception:
                # A cache write is optional and never changes a completed response.
                logger.warning('response_cache_candidate_not_retained invocation_id=%s',admitted['invocation_id'])
        return JSONResponse(result,headers=headers)
