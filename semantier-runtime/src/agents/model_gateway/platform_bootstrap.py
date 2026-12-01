"""Finite, opt-in platform enrollment inside the existing embedded backend.

Policy supplies qualified capability/reserve metadata; published PG prices remain
independent authority. This owner never issues credit, grants access, or infers
membership. It does not perform supplier requests or change saved selections.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import json
from decimal import Decimal
import logging
from urllib.parse import urlsplit

from contracts.model_gateway import Deployment, canonical_hash, native_fingerprint
from agents.model_gateway.default_models import PLATFORM_RECOMMENDATION_VERSION
from agents.model_gateway.default_activation import configured_blueprints
from agents.model_gateway.embedded_registry import PLATFORM_OWNER
from billing.offer_catalog import OPENAI_CHAT_MODEL

CONFIG_ENV = 'SEMANTIER_PLATFORM_MODEL_BOOTSTRAP_JSON'
MODEL_IDS = ('qwen3.5-plus', 'qwen3.8-max', 'deepseek-v4.1-flash-1017')
log = logging.getLogger(__name__)


def blueprint(model, profile, row, revision):
    provider='openai' if model==OPENAI_CHAT_MODEL else 'dashscope'
    return {**{k:v for k,v in profile.items() if k!='api_base'}, 'proxy_model': row['model_name'],
            'native_model_id': row['model_info']['id'],
            'config_fingerprint': native_fingerprint(row),
            'provider_model_id': provider+'/' + model, 'provider': provider,
            'protocol': 'openai_chat_completions',
            'credential_binding_id': 'platform-'+provider, 'revision': revision}


def load_policy(env):
    raw = env.get(CONFIG_ENV)
    if not raw:
        return None
    policy = json.loads(raw)
    if (not isinstance(policy, dict) or set(policy) != {'version', 'api_base', 'models'}
            or policy['version'] != PLATFORM_OWNER or not isinstance(policy['models'], dict)
            or not policy['models']
            or not set(policy['models']) <= (set(MODEL_IDS) | {OPENAI_CHAT_MODEL})):
        raise ValueError('Explicit supported platform bootstrap policy required')
    if not isinstance(policy['api_base'], str):
        raise ValueError('Explicit HTTPS DashScope API base required')
    base = urlsplit(policy['api_base'])
    base.port  # Validate explicit ports before any registry write.
    if (base.scheme != 'https' or not base.hostname or base.username or base.password
            or base.query or base.fragment or not base.path.rstrip('/').endswith('/v1')):
        raise ValueError('Explicit HTTPS DashScope API base required')
    prepared = {}
    for model, profile in policy['models'].items():
        allowed = {'region','max_cost','capabilities','capability_profile',
                   'supplier_price_version','fx_version','model_version','version_status',
                   'normalizer_version','inclusion_rules_version','tokens_per_minute'}
        if model==OPENAI_CHAT_MODEL:allowed.add('api_base')
        if (not isinstance(profile, dict) or not {'region','max_cost','capabilities','capability_profile'} <= set(profile)
                or set(profile) - allowed):
            raise ValueError('Qualified model profile and reserve required')
        if model==OPENAI_CHAT_MODEL:
            if not isinstance(profile.get('api_base'),str):
                raise ValueError('Explicit qualified OpenAI endpoint required')
            target=urlsplit(profile.get('api_base',''))
            target.port
            if (target.scheme!='https' or not target.hostname or target.username or target.password
                    or target.query or target.fragment or target.path.rstrip('/')!='/v1'
                    or set(profile['capabilities'])-{'chat','stream'}
                    or profile.get('model_version')!=model or profile.get('version_status')!='PINNED'):
                raise ValueError('Explicit qualified OpenAI chat endpoint/version/capabilities required')
        provider='openai' if model==OPENAI_CHAT_MODEL else 'dashscope'
        row = {'model_name': 'platform-' + model,
               'litellm_params': {'model': provider+'/' + model}, 'model_info': {'id': 'validation'}}
        prepared[model] = blueprint(model, profile, row, 'validation')
    # Reuse the existing finite capability/reserve schema; no invented defaults.
    configured_blueprints({'SEMANTIER_PLATFORM_DEFAULT_MODELS_JSON': json.dumps({
        'version': PLATFORM_RECOMMENDATION_VERSION, 'models': prepared})})
    for model, binding in prepared.items():
        Deployment(**{**binding, 'organization_id':'validation', 'deployment_id':'validation',
                      'account_id':'validation', 'alias':model, 'currency':'CNY',
                      'funding':'CUSTOMER_CLOUD', 'max_cost':Decimal(binding['max_cost']),
                      'capabilities':tuple(binding['capabilities'])})
    return policy


class PlatformModelBootstrap:
    def __init__(self, store, billing, proxy, access, env, *, interval=10, personal_virtual_only=False):
        if not 1 <= interval <= 60:
            raise ValueError('Bounded bootstrap reconciliation interval required')
        self.store, self.billing, self.proxy, self.access = store, billing, proxy, access
        self.env, self.policy, self.interval = env, load_policy(env), interval
        self.personal_virtual_only = personal_virtual_only
        self._task = None
        self.last_result = None

    async def accounts(self):
        from billing.commerce import PERSONAL_VIRTUAL_KEY
        from psycopg import sql

        query = sql.SQL("""SELECT s.organization_id,s.account_id,s.currency
            FROM semantier_gateway.account_scopes s WHERE s.billing_schema=%s""")
        args = (self.access.billing_schema,)
        if self.personal_virtual_only:
            query += sql.SQL(""" AND s.currency='CNY' AND s.funding='SEMANTIER_CREDITS' AND EXISTS (
                SELECT 1 FROM {billing}.commerce_orders o
                JOIN {billing}.commerce_fulfillment f USING(order_id)
                WHERE o.organization_id=s.organization_id AND o.account_id=s.account_id
                  AND o.idempotency_key=%s AND o.status='ACTIVE' AND f.fulfilled_at IS NOT NULL
                  AND o.product->>'product_id'='credits_100'
                  AND o.product->>'environment'='DEVELOPMENT'
                  AND o.product->>'merchant_id'='local-development'
            )""").format(billing=sql.Identifier(self.access.billing_schema))
            args += (PERSONAL_VIRTUAL_KEY,)
        query += sql.SQL(' ORDER BY s.organization_id,s.account_id,s.currency')
        async with await self.store._connection() as c:
            return await (await c.execute(query, args)).fetchall()

    async def models(self, org, *, preview=False, model_ids=None):
        from fastapi import HTTPException
        registry = self.proxy.registry
        rows = await registry.list(org)
        result = {}
        revision = canonical_hash(self.policy)
        for model in self.policy['models'] if model_ids is None else model_ids:
            name = registry._namespace(org) + 'platform-' + model
            provider='openai' if model==OPENAI_CHAT_MODEL else 'dashscope'
            params = {'model': provider+'/' + model, 'api_base': self.policy['models'][model]['api_base'] if provider=='openai' else self.policy['api_base'],
                      'api_key': 'os.environ/'+('OPENAI_API_KEY' if provider=='openai' else 'DASHSCOPE_API_KEY'), 'timeout': 15,
                      'num_retries': 0, 'max_retries': 0, 'fallbacks': []}
            registry.validate(org, name, params, platform_owned=True)
            version = self.policy['models'][model].get('model_version')
            found = next((r for r in rows if r['model_name'] == name), None)
            if found and (found['model_info'].get('platform_owner') != PLATFORM_OWNER
                    or found['litellm_params'] != params or found['model_info'].get('blocked')
                    or found['model_info'].get('model_version') != version):
                raise ValueError('physical_conflict')
            if found is None:
                if preview:
                    continue
                try:
                    found = await registry.put(org, 'server-provisioning',
                        {'model_name': name, 'litellm_params': params,
                         'model_info': {'model_version': version} if version else {}}, platform_owned=True)
                except HTTPException as error:
                    if error.status_code != 409:
                        raise
                    # A concurrent backend may have installed this exact definition.
                    fresh = await registry.list(org)
                    found = next((r for r in fresh if r['model_name'] == name), None)
                    if (not found or found['model_info'].get('platform_owner') != PLATFORM_OWNER
                            or found['litellm_params'] != params or found['model_info'].get('blocked')
                            or found['model_info'].get('model_version') != version):
                        raise ValueError('physical_conflict') from None
            result[model] = blueprint(model, self.policy['models'][model], found, revision)
        return result

    async def reconcile_once(self, *, preview=False):
        from agents.model_gateway.default_activation import maybe_activate_funded_default
        if self.policy is None:
            return {'status': 'disabled', 'accounts': 0}
        from agents.tenant_secret_policy import resolve_secret
        available={model:bool(resolve_secret('OPENAI_API_KEY' if model==OPENAI_CHAT_MODEL else 'DASHSCOPE_API_KEY',
            workspace_env=None,platform_env=self.env,auth_cache=None)) for model in self.policy['models']}
        if not preview and not any(available.values()):
            return {'status': 'credential_unavailable', 'accounts': 0}
        counts = Counter()
        accounts = await self.accounts()
        for account in accounts:
            for model in self.policy['models']:
                try:
                    if not preview and not available[model]:
                        counts['credential_unavailable']+=1
                        continue
                    profiles = await self.models(account['organization_id'], preview=preview,
                                                 model_ids=(model,))
                    if preview:
                        counts['preview_models'] += 1
                        continue
                    outcome = {}
                    added = await maybe_activate_funded_default(self.access, self.proxy, account,
                        model_id=model, blueprints=profiles, outcome=outcome)
                    if not added and outcome.get('reason')=='route_retained':
                        from agents.model_gateway.default_activation import reconcile_platform_offer_price
                        if await reconcile_platform_offer_price(self.access,account,model_id=model,blueprint=profiles[model]):
                            outcome['reason']='offer_price_advanced'
                    counts['routes_added' if added else outcome.get('reason', 'unavailable')] += 1
                except asyncio.CancelledError:
                    raise
                except ValueError as error:
                    counts['physical_conflict' if str(error) == 'physical_conflict' else 'configuration_invalid'] += 1
                except Exception:
                    # No upstream messages, account IDs or credentials in logs/results.
                    counts['unavailable'] += 1
                    log.warning('platform_bootstrap_model_unavailable')
        self.last_result = {'status': 'preview' if preview else 'reconciled',
                            'accounts': len(accounts), 'outcomes': dict(counts)}
        return self.last_result

    async def enroll_wingman_document(self, claim, *, preview=False):
        """Enroll one authorized document route through the existing platform owner."""
        from agents.model_gateway.default_activation import maybe_activate_funded_default, price_qualified
        from billing.rating import conservative_reservation
        from datetime import datetime, timezone

        fields = {"user_id", "workspace_id", "organization_id", "account_id", "currency"}
        if (not isinstance(claim, dict) or set(claim) != fields
                or any(not isinstance(value, str) or not 0 < len(value) <= 256 for value in claim.values())
                or claim["currency"] != "CNY"):
            raise ValueError("Exact Wingman owner and payer required")
        model = "deepseek-v4.1-flash-1017"
        profiles = await self.models(claim["organization_id"], preview=True, model_ids=(model,))
        retained = profiles.get(model)
        if (not retained or retained.get("provider_model_id") != "dashscope/" + model
                or retained.get("region") != "cn-beijing"
                or retained.get("version_status") != "PINNED" or retained.get("model_version") != model
                or not retained.get("supplier_price_version")):
            raise ValueError("Retained pinned DeepSeek supplier binding required")
        supplier = await self.billing.get_price(retained["supplier_price_version"], "supplier")
        blueprint = {
            **retained, "max_cost": "0.25", "capabilities": ["chat", "tools", "stream", "reasoning", "structured_output"],
            "capability_profile": {
                "context_window": 65536, "max_output_tokens": 8192, "tools": True,
                "stream": True, "reasoning": True, "reasoning_controls": ["enable_thinking"],
                "structured_output": True,
            },
        }
        if (supplier is None or not price_qualified(supplier, blueprint, datetime.now(timezone.utc))
                or conservative_reservation(65536, 8192, supplier) > Decimal(blueprint["max_cost"])):
            raise ValueError("Wingman supplier tariff exceeds the document allowance")
        blueprint["revision"] = canonical_hash(blueprint)
        if preview:
            return {"status": "wingman_document_profile_checked", "revision": blueprint["revision"]}
        outcome = {}
        added = await maybe_activate_funded_default(
            self.access, self.proxy, claim, model_id=model, blueprints={model: blueprint},
            outcome=outcome, wingman_document=True,
        )
        return {"status": "wingman_document_enrollment", "added": added,
                "reason": outcome.get("reason"), "revision": blueprint["revision"]}

    def start(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name='platform-model-bootstrap')
        return self._task

    async def _run(self):
        while True:
            try:
                await self.reconcile_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning('platform_bootstrap_unavailable')
            await asyncio.sleep(self.interval)

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
