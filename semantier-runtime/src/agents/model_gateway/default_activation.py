"""Idempotent platform-default activation for one already-funded personal account.

The payment transaction already writes credit, budget and the account-sync intent.
This worker never issues credit or moves money. Platform models are shared native
provider registrations, while LiteLLM Team/Key scopes remain strictly per account.
Only operator-pinned, tariff-qualified bindings may be materialized.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from typing import Mapping

from agents.model_gateway.default_models import (
    PLATFORM_RECOMMENDATION_VERSION,
    resolved_model,
)
from billing.rating import PriceVersion
from billing.platform_pricing import latest_published_price
from contracts.model_gateway import Deployment

CONFIG_ENV = "SEMANTIER_PLATFORM_DEFAULT_MODELS_JSON"
REQUIRED = {
    "proxy_model", "native_model_id", "config_fingerprint",
    "provider_model_id", "provider",
    "region", "protocol", "max_cost", "capabilities",
    "credential_binding_id", "revision", "capability_profile",
}
OPTIONAL = {"supplier_price_version", "fx_version", "model_version", "version_status",
            "normalizer_version", "inclusion_rules_version", "tokens_per_minute"}


def configured_blueprints(env: Mapping[str, str] | None = None) -> dict:
    """Parse only an explicit operator-controlled, versioned service configuration."""
    raw = (os.environ if env is None else env).get(CONFIG_ENV, "")
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {"version", "models"}:
        raise ValueError("Invalid platform default model configuration")
    if data["version"] not in {PLATFORM_RECOMMENDATION_VERSION, "2026-11-13.v2", "2026-11-04.v1"} or not isinstance(data["models"], dict):
        raise ValueError("Unrecognized platform model policy revision")
    from agents.model_gateway.default_models import MODELS
    from billing.offer_catalog import OPENAI_CHAT_MODEL
    allowed = {row[0] for row in MODELS} | {"deepseek-v4-flash-0731",OPENAI_CHAT_MODEL}
    if data["version"] == "2026-11-04.v1":
        allowed.discard("deepseek-v4-flash-0731")
    for key, profile in data["models"].items():
        if key not in allowed or not isinstance(profile, dict) or not REQUIRED <= set(profile) or set(profile) - REQUIRED - OPTIONAL:
            raise ValueError("Unsupported platform default model specification")
        if any(not isinstance(profile[k], str) or not profile[k] for k in REQUIRED - {"capabilities", "capability_profile"}):
            raise ValueError("Incomplete platform default model binding")
        caps = profile["capability_profile"]
        if (not isinstance(profile["capabilities"], list)
                or not profile["capabilities"]
                or not set(profile["capabilities"]) <= {"chat", "stream", "tools", "vision", "reasoning", "structured_output"}
                or len(profile["capabilities"]) != len(set(profile["capabilities"]))
                or not isinstance(caps, dict)
                or type(caps.get("context_window")) is not int
                or type(caps.get("max_output_tokens")) is not int
                or not 1 <= caps["context_window"] <= 10_000_000
                or not 1 <= caps["max_output_tokens"] <= min(caps["context_window"], 10_000_000)):
            raise ValueError("Qualified model capabilities required")
        try:
            cost = Decimal(profile["max_cost"])
        except InvalidOperation:
            raise ValueError("Invalid default model reserve") from None
        if not cost.is_finite() or not Decimal("0") < cost <= Decimal("5"):
            raise ValueError("Default model per-call reserve exceeds bounded policy")
    return data["models"]


def price_qualified(price: PriceVersion, blueprint: dict, now: datetime, *, currency="CNY") -> bool:
    """Reject missing, stale, wrong-provider or incompatible customer tariffs."""
    native_name = blueprint["provider_model_id"].split("/", 1)[-1]
    effective_from = datetime.fromisoformat(price.effective_from.replace("Z", "+00:00"))
    effective_to = datetime.fromisoformat(price.effective_to.replace("Z", "+00:00")) if price.effective_to else None
    return (
        price.currency == currency
        and price.provider == blueprint["provider"]
        and price.model in (native_name, blueprint["provider_model_id"])
        and price.region == blueprint["region"]
        and effective_from <= now
        and (effective_to is None or now < effective_to)
        and {"uncached_input", "output_total"} <= set(price.rates)
        and price.provenance not in {"authored-fixture", ""}
        and (price.max_input is None or blueprint["capability_profile"]["context_window"] <= price.max_input)
    )


async def _platform_account(c, sync_store, claim, *, catalog_only_personal=False):
    """Recheck current canonical account and a real permitted member; never infer an owner."""
    from psycopg import sql
    from agents.model_gateway.account_sync_store import _member
    org, aid, currency = (claim[k] for k in ('organization_id', 'account_id', 'currency'))
    row = await (await c.execute(sql.SQL("""
        SELECT a.wallet,a.held,a.budget_spent,a.budget_limit,a.blocked,a.funding
        FROM {}.accounts a JOIN semantier_gateway.account_scopes s
          USING(organization_id,account_id,currency)
        WHERE a.organization_id=%s AND a.account_id=%s AND a.currency=%s
          AND s.billing_schema=%s AND s.funding=a.funding FOR UPDATE OF a
    """).format(sql.Identifier(sync_store.billing_schema)),
        (org, aid, currency, sync_store.billing_schema))).fetchone()
    if not row or row['blocked'] or row['funding'] not in {'CUSTOMER_CLOUD', 'SEMANTIER_CREDITS'}:
        return None
    if catalog_only_personal:
        if (not org.startswith('personal-') or currency != 'CNY'
                or row['funding'] != 'SEMANTIER_CREDITS'):
            return None
    elif row['budget_limit'] <= row['budget_spent'] + row['held']:
        return None
    can_lock_identity = await (await c.execute(
        "SELECT has_any_column_privilege(current_user,'semantier_identity.users','UPDATE') AS allowed"
    )).fetchone()
    scope = (org, aid, currency)
    access = """FROM semantier_gateway.account_access x
        JOIN semantier_gateway.grants g ON g.organization_id=x.organization_id AND g.user_id=x.user_id"""
    eligible = """WHERE x.organization_id=%s AND x.account_id=%s AND x.currency=%s
          AND x.status='ACTIVE' AND g.permissions @> '["model:invoke"]'::jsonb"""
    if can_lock_identity['allowed']:
        members = await (await c.execute(
            f"SELECT u.payload_json {access} JOIN semantier_identity.users u ON u.user_id=x.user_id {eligible} FOR SHARE OF x,u,g",
            scope,
        )).fetchall()
    else:
        from agents.auth_db_postgres import lock_scoped_identity_users_async

        users = await (await c.execute(
            f"SELECT x.user_id {access} {eligible} FOR SHARE OF x,g", scope,
        )).fetchall()
        if not users:
            return None
        user_ids = [row['user_id'] for row in users]
        await lock_scoped_identity_users_async(c, user_ids)
        members = await (await c.execute(
            'SELECT payload_json FROM semantier_identity.users WHERE user_id=ANY(%s)', (user_ids,),
        )).fetchall()
    users = (json.loads(m['payload_json']) for m in members)
    if not any(_member(user, org) and (
        'user_id' not in claim or (user.get('user_id') == claim['user_id']
                                 and user.get('workspace_id') == claim['workspace_id'])
    ) for user in users):
        return None
    if row['funding'] == 'SEMANTIER_CREDITS' and not catalog_only_personal:
        if row['wallet'] <= row['held']:
            return None
        credit = await (await c.execute(sql.SQL("""
            SELECT 1 FROM {}.credit_grants
            WHERE organization_id=%s AND account_id=%s AND currency=%s
              AND NOT expired AND starts_at<=now()
              AND (expires_at IS NULL OR expires_at>now()) AND remaining>held LIMIT 1
        """).format(sql.Identifier(sync_store.billing_schema)), (org, aid, currency))).fetchone()
        if not credit:
            return None
    # Only the protected personal-catalog path may enroll an unfunded account.
    # AccountSync/Billing continues to gate every paid invocation.
    return row


async def maybe_activate_funded_default(sync_store, proxy, claim, *, env=None, model_id=None, blueprints=None,
                                        outcome=None, wingman_document=False,
                                        catalog_only_personal=False):
    """Materialize at most one existing platform-pinned route; never mint money.

    The account-sync claim is the durable work intent. Binding its current route
    enqueues a successor sync revision in the same PG transaction; the old claim
    safely supersedes itself before LiteLLM Team/Key reconciliation.
    """
    def skipped(reason):
        if outcome is not None:
            outcome['reason'] = reason
        return False

    platform = blueprints is not None
    if wingman_document and (
        not platform or model_id != "deepseek-v4.1-flash-1017" or claim.get("currency") != "CNY"
    ):
        return skipped("account_unavailable")
    if proxy is None or (not platform and claim.get("currency") != "CNY"):
        return skipped("account_unavailable")
    org, aid = claim["organization_id"], claim["account_id"]
    currency = claim["currency"]
    if not platform and not org.startswith("personal-"):
        return skipped("account_unavailable")
    blueprints = blueprints if platform else configured_blueprints(env)
    if not blueprints:
        return skipped("account_unavailable")
    user_id = org[len("personal-"):]
    from agents.model_gateway.store import GatewayStore
    from psycopg import sql
    store = GatewayStore(sync_store.dsn)
    async with await store._connection() as c:
        if platform:
            account = await _platform_account(
                c, sync_store, claim, catalog_only_personal=catalog_only_personal)
            if account is None:
                return skipped("account_unavailable")
            customer = {"payload_json": "{}"}
        else:
            account = await (await c.execute(sql.SQL("""
                SELECT a.wallet,a.held,a.budget_spent,a.budget_limit,a.blocked,a.funding
                FROM {}.accounts a JOIN semantier_gateway.account_scopes s
                  USING(organization_id,account_id,currency)
                JOIN semantier_gateway.account_access x USING(organization_id,account_id,currency)
                JOIN semantier_gateway.grants g ON g.organization_id=x.organization_id AND g.user_id=x.user_id
                JOIN semantier_identity.users u ON u.user_id=x.user_id
                WHERE a.organization_id=%s AND a.account_id=%s AND a.currency='CNY'
                  AND s.billing_schema=%s AND s.funding=a.funding
                  AND x.user_id=%s AND x.status='ACTIVE'
                  AND g.permissions @> '["model:invoke"]'::jsonb
                  AND u.payload_json::jsonb->>'organization_id'=%s
                  AND u.payload_json::jsonb->>'membership_status'='active'
            """).format(sql.Identifier(sync_store.billing_schema)), (org, aid, sync_store.billing_schema, user_id, org))).fetchone()
            if not account or account["blocked"] or account["funding"] != "SEMANTIER_CREDITS":
                return skipped("account_unavailable")
            if (account["wallet"] <= account["held"]
                    or account["budget_limit"] <= account["budget_spent"] + account["held"]):
                return skipped("account_unavailable")
            unexpired = await (await c.execute(sql.SQL("""
                SELECT 1 FROM {}.credit_grants
                WHERE organization_id=%s AND account_id=%s AND currency='CNY'
                  AND NOT expired AND starts_at<=now()
                  AND (expires_at IS NULL OR expires_at>now())
                  AND remaining>held LIMIT 1
            """).format(sql.Identifier(sync_store.billing_schema)), (org, aid))).fetchone()
            if not unexpired:
                return skipped("account_unavailable")
            customer = await (await c.execute(
                "SELECT payload_json FROM semantier_identity.users WHERE user_id=%s", (user_id,)
            )).fetchone()
            if not customer:
                return skipped("account_unavailable")
        # Signup preference chooses the default, not the set of authorized
        # models. A funded account may use every separately qualified platform
        # model; no additional credit or model setting is required.
        selected = model_id or resolved_model(json.loads(customer["payload_json"]).get("model_preference"))
        if selected not in blueprints:
            return skipped("model_unconfigured")
        blueprint = blueprints[selected]
        alias = selected
        if wingman_document:
            from billing.offer_catalog import WINGMAN_DOCUMENT_ALIAS
            alias = WINGMAN_DOCUMENT_ALIAS
        # Existing explicit/disabled routes are never overwritten or revived.
        prior = await (await c.execute("""
            SELECT 1 FROM semantier_gateway.deployments
            WHERE organization_id=%s AND body->>'account_id'=%s
              AND body->>'alias'=%s LIMIT 1
        """, (org, aid, alias))).fetchone()
        if prior:
            return skipped("route_retained")
        # The published Pricing pointer is the ONLY tariff selector.
        # No customer rate or version number is supplied by the model blueprint.
        await c.execute(sql.SQL('SET LOCAL search_path TO {}, pg_catalog').format(
            sql.Identifier(sync_store.billing_schema)))
        published = await latest_published_price(c, selected)
        if published is None:
            return skipped("tariff_unavailable")
        price = published["price"]
        if not price_qualified(price, blueprint, datetime.now(timezone.utc), currency=currency):
            return skipped("tariff_unqualified")
        price_version = published["customer_price_version"]
        price_revision = published["publication_revision"]

    # Remote readback and immutable binding are intentionally outside the
    # account/billing transaction; no network request runs while PG is locked.
    deployment = Deployment(
        organization_id=org,
        account_id=aid,
        currency=currency,
        funding=account["funding"],
        deployment_id="platform-default-" + (
            hashlib.sha256((aid+":"+currency).encode()).hexdigest()[:12] + "-" if platform else "") + alias,
        alias=alias,
        proxy_model=blueprint["proxy_model"],
        native_model_id=blueprint["native_model_id"],
        config_fingerprint=blueprint["config_fingerprint"],
        provider_model_id=blueprint["provider_model_id"],
        customer_price_version=price_version,
        supplier_price_version=blueprint.get("supplier_price_version"),
        fx_version=blueprint.get("fx_version"),
        provider=blueprint["provider"],
        region=blueprint["region"],
        protocol=blueprint["protocol"],
        credential_binding_id=blueprint["credential_binding_id"],
        revision=blueprint["revision"],
        max_cost=Decimal(blueprint["max_cost"]),
        capabilities=tuple(blueprint["capabilities"]),
        capability_profile=blueprint["capability_profile"],
        model_version=blueprint.get("model_version"),
        version_status=blueprint.get("version_status", "UNRESOLVED"),
        tokens_per_minute=blueprint.get("tokens_per_minute"),
        normalizer_version=blueprint.get("normalizer_version"),
        inclusion_rules_version=blueprint.get("inclusion_rules_version"),
    )
    snapshot = await proxy.operation("GET", "/model/info")
    await proxy.verify_binding(deployment, snapshot=snapshot)

    # Final custody check inside the binding owner serializes two worker
    # claims and account-manager bindings before alias uniqueness is checked.
    async with await store._connection() as c:
        await c.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("platform-default:" + org + ":" + aid,))
        fresh = await (await c.execute(sql.SQL("""
            SELECT wallet,held,budget_spent,budget_limit,blocked,funding
            FROM {}.accounts WHERE organization_id=%s AND account_id=%s
              AND currency=%s FOR UPDATE
        """).format(sql.Identifier(sync_store.billing_schema)), (org, aid, currency))).fetchone()
        if platform:
            fresh = await _platform_account(
                c, sync_store, claim, catalog_only_personal=catalog_only_personal)
            if fresh is None:
                return skipped("account_unavailable")
            from contracts.model_gateway import native_fingerprint
            physical = await (await c.execute("""SELECT v.body FROM semantier_gateway.physical_models m
                JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
                WHERE m.organization_id=%s AND m.model_id=%s FOR SHARE OF m""",
                (org, deployment.native_model_id))).fetchone()
            if (not physical or physical["body"]["model_info"].get("blocked")
                    or native_fingerprint(physical["body"]) != deployment.config_fingerprint):
                return skipped("physical_changed")
        if (not platform and (not fresh or fresh["blocked"] or fresh["funding"] != "SEMANTIER_CREDITS"
                or fresh["wallet"] <= fresh["held"]
                or fresh["budget_limit"] <= fresh["budget_spent"] + fresh["held"])):
            return skipped("account_unavailable")
        await c.execute(sql.SQL('SET LOCAL search_path TO {}, pg_catalog').format(
            sql.Identifier(sync_store.billing_schema)))
        # Share the publication owner's lock through this route commit. A
        # read alone cannot exclude a concurrently superseding publication.
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('platform-price:' + selected,))
        current_publication = await latest_published_price(c, selected)
        if (current_publication is None
                or current_publication["customer_price_version"] != price_version
                or current_publication["publication_revision"] != price_revision):
            return skipped("tariff_changed")
        prior = await (await c.execute(
            "SELECT 1 FROM semantier_gateway.deployments WHERE organization_id=%s AND body->>'account_id'=%s AND body->>'alias'=%s LIMIT 1",
            (org, aid, alias),
        )).fetchone()
        if prior:
            return skipped("route_retained")
        # This is a platform-owned shared native registration, NOT a tenant-
        # managed model object. Tenant authority comes only from this route
        # and subsequent own-team/own-key verification.
        # Match GatewayStore.bind's canonical serialization. In particular,
        # NULL tokens_per_minute is not an override: it must be absent, since
        # the policy composer treats a present value as an explicit limit.
        payload = asdict(deployment)
        if payload["tokens_per_minute"] is None:
            del payload["tokens_per_minute"]
        payload["max_cost"] = str(deployment.max_cost)
        snapshot = {key: value for key, value in payload.items() if key != "enabled"}
        await c.execute("""
            INSERT INTO semantier_gateway.deployment_versions
              (organization_id,deployment_id,revision,body)
            VALUES (%s,%s,%s,%s::jsonb)
            ON CONFLICT DO NOTHING
        """, (org, deployment.deployment_id, deployment.revision, json.dumps(snapshot)))
        existing = await (await c.execute("""
            SELECT body FROM semantier_gateway.deployment_versions
            WHERE organization_id=%s AND deployment_id=%s AND revision=%s
        """, (org,deployment.deployment_id,deployment.revision))).fetchone()
        if not existing or existing["body"] != json.loads(json.dumps(snapshot)):
            raise ValueError("Immutable default deployment revision conflict")
        await c.execute("""
            INSERT INTO semantier_gateway.deployments(organization_id,deployment_id,body)
            VALUES (%s,%s,%s::jsonb)
        """, (org, deployment.deployment_id, json.dumps(payload)))
        from uuid import uuid4
        await c.execute("""
            INSERT INTO semantier_gateway.audit
              (event_id,produced_at,organization_id,actor_user_id,operation,target,revision)
            VALUES (%s,now(),%s,'server-provisioning','platform_default.bind',%s,%s)
        """, (uuid4().hex,org,deployment.deployment_id,deployment.revision))
        from agents.model_gateway.account_sync_store import enqueue_current
        await enqueue_current(c,org,aid,currency,"platform_default_route",
                              billing_schema=sync_store.billing_schema)
    return True


async def reconcile_platform_offer_price(sync_store, claim, *, model_id, blueprint, restore_normalization=False):
    """Advance qualified server-owned price/usage bindings; retain explicit/manual edits."""
    from agents.model_gateway.store import GatewayStore
    from agents.model_gateway.embedded_registry import PLATFORM_OWNER
    from billing.store import BillingStore
    from billing.offer_catalog import read_configuration
    from contracts.model_gateway import canonical_hash,native_fingerprint
    from psycopg import sql
    org,aid,currency=(claim[k] for k in ('organization_id','account_id','currency'))
    expected_id='platform-default-'+hashlib.sha256((aid+':'+currency).encode()).hexdigest()[:12]+'-'+model_id
    store=GatewayStore(sync_store.dsn);billing=BillingStore(sync_store.dsn,schema=sync_store.billing_schema)
    async with await store._connection() as c:
        await c.execute(sql.SQL('SET LOCAL search_path TO {},pg_catalog').format(sql.Identifier(sync_store.billing_schema)))
        await c.execute('SELECT pg_advisory_xact_lock_shared(hashtext(%s))',('platform-offer-config',))
        config=await read_configuration(billing,published=True,connection=c)
        offer=next((o for o in config['offers'] if o['id']==model_id),None) if config else None
        if offer is None or offer['state']!='PUBLISHED':return False
        if await _platform_account(c,sync_store,claim) is None:return False
        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-price:'+model_id,))
        publication=await latest_published_price(c,model_id)
        if publication is None or publication['customer_price_version']!=offer['customer_price_version']:return False
        if not price_qualified(publication['price'],blueprint,datetime.now(timezone.utc),currency=currency):return False
        row=await (await c.execute('SELECT body FROM semantier_gateway.deployments WHERE organization_id=%s AND deployment_id=%s FOR UPDATE',(org,expected_id))).fetchone()
        if not row:return False
        old=row['body']
        if (not old.get('enabled',True) or old.get('alias')!=model_id or old.get('credential_binding_id') not in {'platform-dashscope','platform-openai'}
                or old.get('credential_binding_id')!=blueprint.get('credential_binding_id')
                or old.get('account_id')!=aid or old.get('currency')!=currency):return False
        prior_normalization=(old.get('normalizer_version'),old.get('inclusion_rules_version'))
        requested=(blueprint.get('normalizer_version'),blueprint.get('inclusion_rules_version'))
        # This repair only advances the explicitly qualified reporting contract;
        # an older/omitted policy must never downgrade an already pinned route.
        if restore_normalization is True and requested not in ((None,None),('native-usage.v2','provider-inclusion.v2')):
            raise ValueError('explicit qualified baseline normalization required')
        normalization=requested if restore_normalization is True or requested==('native-usage.v4','provider-inclusion.v4') else prior_normalization
        if restore_normalization is True and any(old.get(field)!=offer.get(field) for field in ('customer_price_version','supplier_price_version','fx_version')):
            return False
        if old.get('customer_price_version')==offer['customer_price_version'] and normalization==prior_normalization:return False
        for field in ('proxy_model','native_model_id','config_fingerprint','provider_model_id','provider','region','protocol','capabilities','capability_profile','max_cost'):
            if old.get(field)!=blueprint.get(field):return False
        event=await (await c.execute('SELECT actor_user_id,operation FROM semantier_gateway.audit WHERE organization_id=%s AND target=%s ORDER BY produced_at DESC,event_id DESC LIMIT 1',(org,expected_id))).fetchone()
        if not event or event['actor_user_id']!='server-provisioning' or event['operation'] not in {'platform_default.bind','platform_offer.reprice','platform_offer.normalize'}:return False
        physical=await (await c.execute('''SELECT v.body FROM semantier_gateway.physical_models m
            JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
            WHERE m.organization_id=%s AND m.model_id=%s FOR SHARE OF m''',(org,old['native_model_id']))).fetchone()
        if (not physical or physical['body']['model_info'].get('platform_owner')!=PLATFORM_OWNER
                or physical['body']['model_info'].get('blocked') or native_fingerprint(physical['body'])!=old['config_fingerprint']):return False
        updated={**old,'customer_price_version':offer['customer_price_version'],
            'supplier_price_version':offer['supplier_price_version'],'fx_version':offer['fx_version'],
            'normalizer_version':normalization[0],'inclusion_rules_version':normalization[1]}
        Deployment(**{**updated,'max_cost':Decimal(updated['max_cost']),'capabilities':tuple(updated['capabilities'])})
        updated['revision']=canonical_hash({'prior':old['revision'],'offer_revision':config['revision'],
            'customer_price_version':updated['customer_price_version'],'supplier_price_version':updated['supplier_price_version'],'fx_version':updated['fx_version'],'normalizer_version':normalization[0],'inclusion_rules_version':normalization[1]})
        snapshot={key:value for key,value in updated.items() if key!='enabled'}
        await c.execute('INSERT INTO semantier_gateway.deployment_versions VALUES(%s,%s,%s,%s::jsonb)',(org,expected_id,updated['revision'],json.dumps(snapshot)))
        await c.execute('UPDATE semantier_gateway.deployments SET body=%s::jsonb WHERE organization_id=%s AND deployment_id=%s AND body->>\'revision\'=%s',(json.dumps(updated),org,expected_id,old['revision']))
        from uuid import uuid4
        operation='platform_offer.normalize' if normalization!=prior_normalization else 'platform_offer.reprice'
        await c.execute('INSERT INTO semantier_gateway.audit(event_id,produced_at,organization_id,actor_user_id,operation,target,revision) VALUES(%s,now(),%s,%s,%s,%s,%s)',(uuid4().hex,org,'server-provisioning',operation,expected_id,updated['revision']))
        from agents.model_gateway.account_sync_store import enqueue_current
        await enqueue_current(c,org,aid,currency,'platform_offer_reprice',billing_schema=sync_store.billing_schema)
        return True
