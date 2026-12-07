"""Explicit optional service startup; schema changes require the separate CLI.

Service credentials resolve through the existing secret policy from server environment
references. Authenticated clients never select secret names or database/Proxy URLs.
"""
from __future__ import annotations
import argparse
import asyncio
from dataclasses import dataclass
import hmac
import json
import os
import re
from typing import Mapping
from agents.tenant_secret_policy import resolve_secret


def resolve_pricing_service_identity(env: Mapping[str, str], native_key: str) -> str | None:
    reference = env.get('SEMANTIER_PRICING_SERVICE_SECRET_REF', 'SEMANTIER_PRICING_SERVICE_TOKEN')
    secret = resolve_secret(reference, workspace_env=None, platform_env=env, auth_cache=None)
    value = secret.value if secret else None
    if value and native_key and hmac.compare_digest(value, native_key):
        raise ValueError('private delivery identity must be distinct from native management identity')
    return value


@dataclass(frozen=True)
class GatewayConfiguration:
    dsn: str
    proxy_url: str
    proxy_key: str
    billing_schema: str = 'semantier_billing'
    native_target_instance_id: str = ''
    native_environment_namespace: str = ''
    credential_key_value: str = ''
    credential_key_ref: str = ''
    proxy_http_version: str | None = None
    proxy_ca_cert: str | None = None
    execution_backend: str = 'proxy'
    managed_device_policy: object = None

    @classmethod
    def from_environment(cls, env: Mapping[str,str]):
        if env.get('SEMANTIER_MODEL_GATEWAY_ENABLED','').lower() not in {'1','true','yes','on'}:
            return None
        backend=env.get('SEMANTIER_MODEL_GATEWAY_EXECUTION_BACKEND','proxy')
        if backend not in {'proxy','embedded_sdk'}:raise ValueError('unsupported model gateway execution backend')
        hosted=env.get('SEMANTIER_STORAGE_BACKEND')=='postgresql'
        target=env.get('SEMANTIER_NATIVE_TARGET_INSTANCE_ID','').strip()
        namespace=env.get('SEMANTIER_NATIVE_ENVIRONMENT_NAMESPACE','').strip()
        if hosted and not target:
            raise ValueError('explicit native target instance required')
        if hosted and not namespace:
            raise ValueError('explicit native environment namespace required')
        for value in (target,namespace):
            if value and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}',value):
                raise ValueError('invalid native target identity')
        def secret(config_key,default,*,required=True):
            reference=env.get(config_key,default)
            if not re.fullmatch('[A-Z][A-Z0-9_]*',reference):
                raise ValueError('invalid model gateway server secret reference')
            resolved=resolve_secret(reference,workspace_env=None,platform_env=env,auth_cache=None)
            if not resolved and required:
                raise ValueError('required model gateway server secret unavailable: '+reference)
            return resolved.value if resolved else ''
        url=env.get('SEMANTIER_MODEL_GATEWAY_PROXY_URL','').strip()
        if backend=='embedded_sdk' and (url or env.get('SEMANTIER_MODEL_GATEWAY_PROXY_KEY')):
            raise ValueError('embedded SDK cannot configure a Proxy')
        if backend=='proxy' and not url and not hosted:
            raise ValueError('explicit private Proxy URL required')
        http_version = env.get('SEMANTIER_MODEL_GATEWAY_PROXY_HTTP_VERSION') or None
        ca_cert = env.get('SEMANTIER_MODEL_GATEWAY_PROXY_CA_CERT') or None
        if http_version not in (None, '3'):
            raise ValueError('unsupported private Proxy HTTP version')
        if http_version == '3' and not url.startswith('https://'):
            raise ValueError('private Proxy HTTP/3 requires HTTPS')
        proxy_key=secret('SEMANTIER_MODEL_GATEWAY_PROXY_SECRET_REF','SEMANTIER_MODEL_GATEWAY_PROXY_KEY',required=not hosted) if backend=='proxy' else ''
        credential_ref=env.get('SEMANTIER_NATIVE_CREDENTIAL_KEY_REF','SEMANTIER_NATIVE_CREDENTIAL_KEY')
        if 'SESSION' in credential_ref.upper() or credential_ref in {
            env.get('SEMANTIER_MODEL_GATEWAY_PROXY_SECRET_REF','SEMANTIER_MODEL_GATEWAY_PROXY_KEY'),
            env.get('SEMANTIER_MODEL_GATEWAY_DATABASE_SECRET_REF','SEMANTIER_MODEL_GATEWAY_DATABASE_URL'),
        }:
            raise ValueError('credential encryption requires a separate server secret')
        credential_key=secret('SEMANTIER_NATIVE_CREDENTIAL_KEY_REF','SEMANTIER_NATIVE_CREDENTIAL_KEY',required=False)
        if credential_key and credential_key in {(env.get('SEMANTIER_SESSION_SECRET') or '').strip(),proxy_key}:
            raise ValueError('credential encryption requires a separate server secret')
        from agents.model_gateway.managed_device_registry import ManagedDevicePolicy
        return cls(secret('SEMANTIER_MODEL_GATEWAY_DATABASE_SECRET_REF','SEMANTIER_MODEL_GATEWAY_DATABASE_URL'),
                   url,proxy_key,
                   env.get('SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA','semantier_billing'),
                   target,namespace,credential_key,credential_ref,http_version,ca_cert,backend,ManagedDevicePolicy.from_environment(env))

    def __repr__(self):
        return 'GatewayConfiguration(<server secrets redacted>)'


def proxy_client(config, *, store=None, billing=None, env=None):
    if config.execution_backend=='embedded_sdk':
        from agents.model_gateway.embedded import EmbeddedClient
        from urllib.parse import urlsplit
        platform_env=os.environ if env is None else env
        try:
            origins=json.loads(platform_env.get('SEMANTIER_MODEL_EGRESS_ORIGINS','{}'))
            if not isinstance(origins,dict) or not origins:raise ValueError()
            for origin,provider in origins.items():
                parsed=urlsplit(origin)
                if (provider not in {'dashscope','ark','azure','bedrock','openai'} or parsed.scheme not in {'http','https'} or not parsed.hostname
                    or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):raise ValueError()
        except (ValueError,TypeError):raise ValueError('explicit supported SDK provider origins required') from None
        if store is None or billing is None:store,billing=stores(config)
        return EmbeddedClient(store,billing,origins,env=platform_env)
    from agents.model_gateway.proxy import ProxyClient
    return ProxyClient(config.proxy_url, config.proxy_key,
        http_version=config.proxy_http_version, ca_cert=config.proxy_ca_cert)


def stores(config):
    from agents.model_gateway.store import GatewayStore
    from billing.store import BillingStore
    from storage.async_postgres_pool import AsyncPostgresPool
    pool = AsyncPostgresPool(config.dsn)
    return (GatewayStore(config.dsn, pool=pool),
            BillingStore(config.dsn, schema=config.billing_schema, pool=pool))


def credential_keyring(value,*,key_id=None):
    """Resolve only the operator-held AEAD key ring; never a signing-key fallback."""
    if not value:
        return None
    from agents.model_gateway.credential_store import credential_keyring as parse,CredentialDependencyError
    try:
        return parse(value,key_id=key_id)
    except CredentialDependencyError:
        return None


def validate_split_application(env):
    from agents.auth_session import SESSION_SIGNING_KEY_ENV, SESSION_VERIFY_KEY_ENV

    try:
        valid_verifier = len(bytes.fromhex(env.get(SESSION_VERIFY_KEY_ENV, ''))) == 32
    except ValueError:
        valid_verifier = False
    if env.get('SEMANTIER_STORAGE_BACKEND') != 'postgresql' or not valid_verifier:
        raise RuntimeError('Split Application requires PostgreSQL and a public session verification key')
    if env.get('SEMANTIER_MODEL_GATEWAY_ENABLED', '').strip().lower() not in {'0', 'false', 'off', 'no'}:
        raise RuntimeError('Split Application requires its local Model Gateway disabled')
    secret_names = {
        SESSION_SIGNING_KEY_ENV,
        'SEMANTIER_MODEL_GATEWAY_DATABASE_URL',
        'SEMANTIER_MODEL_GATEWAY_PROXY_KEY',
        'SEMANTIER_NATIVE_CREDENTIAL_KEY',
        'SEMANTIER_PRICING_SERVICE_TOKEN',
        'DASHSCOPE_API_KEY',
    }
    secret_names.update(env.get(reference, '') for reference in (
        'SEMANTIER_MODEL_GATEWAY_DATABASE_SECRET_REF',
        'SEMANTIER_MODEL_GATEWAY_PROXY_SECRET_REF',
        'SEMANTIER_NATIVE_CREDENTIAL_KEY_REF',
    ))
    if any(value and (name in secret_names or re.fullmatch('SEMANTIER_PROVIDER_[A-F0-9]{12}_.+', name))
           for name, value in env.items()):
        raise RuntimeError('Split Application cannot hold trusted Identity or Inference credentials')


async def start_gateway(app, *, env=None, start_worker=True, protect_hermes_child_env=True, offer_admin_verifier_only=False,
                        start_personal_virtual_enrollment=False):
    platform_env=os.environ if env is None else env
    config=GatewayConfiguration.from_environment(platform_env)
    if config is None:
        app.state.model_gateway=None
        return None
    if protect_hermes_child_env:
        from tools.environments.local_env_policy import protect_platform_secret_names
        protect_platform_secret_names(platform_env)
    store,billing=stores(config)
    # Fail clearly when the operator has not applied the separate explicit migration.
    async with await store._connection() as connection:
        version=await (await connection.execute('SELECT max(version) AS version FROM semantier_gateway.schema_version')).fetchone()
        from agents.model_gateway.store import GATEWAY_SCHEMA_VERSION
        if version['version'] != GATEWAY_SCHEMA_VERSION:
            raise ValueError('unsupported model gateway schema version')
        from agents.model_gateway.store import MANAGED_DEVICE_SCHEMA_VERSION
        device_version=await (await connection.execute('SELECT max(version) AS version FROM semantier_gateway.managed_device_schema_version')).fetchone()
        if device_version['version'] != MANAGED_DEVICE_SCHEMA_VERSION:
            raise ValueError('unsupported managed device schema version; explicit migration required')
        await connection.execute('SELECT token_id,account_id,currency FROM semantier_gateway.tokens LIMIT 0')
        await connection.execute('SELECT intent_ref,credential_expires_at FROM semantier_gateway.device_connections LIMIT 0')
        await connection.execute('SELECT device_id,key_fingerprint,assurance,status FROM semantier_gateway.managed_devices LIMIT 0')
        await connection.execute('SELECT challenge_id,consumed_at FROM semantier_gateway.managed_device_challenges LIMIT 0')
        await connection.execute('SELECT request_ref,consumed_at FROM semantier_gateway.managed_device_requests LIMIT 0')
        await connection.execute('SELECT permissions FROM semantier_gateway.grants LIMIT 0')
        await connection.execute('SELECT body FROM semantier_gateway.deployments LIMIT 0')
        await connection.execute('SELECT revision FROM semantier_gateway.deployment_versions LIMIT 0')
    async with billing.connection() as connection:
        financial_version=await (await connection.execute('SELECT max(version) AS version FROM schema_version')).fetchone()
        from billing.store import BILLING_SCHEMA_VERSION
        if financial_version['version'] != BILLING_SCHEMA_VERSION:
            raise ValueError('unsupported financial schema version; explicit migration required')
        await connection.execute('SELECT invocation_id FROM invocations LIMIT 0')
        await connection.execute('SELECT attempt_id FROM raw_observations LIMIT 0')
        await connection.execute('SELECT scope_id,policy_event_id,token_limit,token_used,token_held FROM task_finops_scopes LIMIT 0')
        await connection.execute('SELECT invocation_id,scope_id,policy_event_id,reserved_tokens,used_tokens,state FROM task_token_reservations LIMIT 0')
    from agents.model_gateway.service import GatewayService
    sync_store=None
    if config.native_target_instance_id and config.native_environment_namespace:
        from agents.model_gateway.account_sync_store import AccountSyncStore
        if config.execution_backend=='embedded_sdk':
            from agents.model_gateway.embedded import EmbeddedAccountAccess
            access_type=EmbeddedAccountAccess
        else:access_type=AccountSyncStore
        sync_store=access_type(config.dsn,billing_schema=config.billing_schema,
            target_instance_id=config.native_target_instance_id,
            environment_namespace=config.native_environment_namespace,
            keyring=credential_keyring(config.credential_key_value,key_id=config.credential_key_ref))
        await sync_store.require_ready()
    proxy=proxy_client(config,store=store,billing=billing,env=platform_env) if config.execution_backend=='embedded_sdk' or config.proxy_url and config.proxy_key else None
    service=GatewayService(store=store,billing=billing,proxy=proxy,enabled=True,account_sync_store=sync_store)
    service.managed_device_policy=config.managed_device_policy
    if config.execution_backend=='embedded_sdk' and start_worker:
        service.pricing_recovery=await proxy.recover_selected_pricing()
    # Pricing metadata is not inference. Explicit server source configuration
    # and the existing service secret never become browser-controlled values.
    service.pricing_api_base=platform_env.get('SEMANTIER_ALIBABA_PRICING_API_BASE')
    pricing_key_ref=platform_env.get('SEMANTIER_ALIBABA_PRICING_SECRET_REF','DASHSCOPE_API_KEY')
    if not re.fullmatch('[A-Z][A-Z0-9_]*',pricing_key_ref):
        raise ValueError('invalid pricing source secret reference')
    pricing_secret=resolve_secret(pricing_key_ref,workspace_env=None,platform_env=platform_env,auth_cache=None)
    service.pricing_api_key=pricing_secret.value if pricing_secret else None
    service.pricing_reference_fx_enabled=platform_env.get('SEMANTIER_PRICING_REFERENCE_FX_ENABLED','1')=='1'
    service.pricing_require_reference_fx=platform_env.get('SEMANTIER_PRICING_REQUIRE_REFERENCE_FX')=='1'
    service.pricing_cost_map_url=platform_env.get('SEMANTIER_PRICING_COST_MAP_URL')
    service.pricing_runtime_identity_enabled=True
    service.pricing_service_token=resolve_pricing_service_identity(platform_env,config.proxy_key)
    service.offer_catalog_enabled=platform_env.get('SEMANTIER_OFFER_CATALOG_ENABLED')=='1'
    if service.offer_catalog_enabled:
        from billing.offer_catalog import seed_inventory
        from agents.offer_admin import bind_designated_admin
        from starlette.concurrency import run_in_threadpool
        await seed_inventory(billing,platform_env)
        if offer_admin_verifier_only:
            service.offer_admin_verifier_only = True
            service.offer_admin_username = platform_env.get('SEMANTIER_ADMIN_USERNAME')
        else:
            service.offer_admin_identity = await run_in_threadpool(
                bind_designated_admin, platform_env.get('SEMANTIER_ADMIN_USERNAME'),
            )
    app.state.model_gateway=service
    if config.execution_backend=='embedded_sdk' and sync_store is not None and (start_worker or start_personal_virtual_enrollment):
        from agents.model_gateway.platform_bootstrap import CONFIG_ENV, PlatformModelBootstrap
        if platform_env.get(CONFIG_ENV):
            try:
                bootstrap = PlatformModelBootstrap(
                    store, billing, proxy, sync_store, platform_env,
                    personal_virtual_only=start_personal_virtual_enrollment and not start_worker,
                )
            except (ValueError, TypeError, KeyError):
                # A bad enrollment policy must not take existing accounts offline.
                service.platform_bootstrap_result = {'status': 'configuration_invalid'}
            else:
                service.platform_model_bootstrap = bootstrap
                bootstrap.start()
    if config.execution_backend=='proxy' and sync_store is not None and start_worker:
        from agents.model_gateway.account_sync import AccountSyncWorker
        service.account_sync_worker=AccountSyncWorker(sync_store,proxy=proxy,keyring=sync_store.keyring)
        service.account_sync_worker.start()
    return service


async def stop_gateway(app):
    service=getattr(app.state,'model_gateway',None)
    if service:
        service.enabled=False
        bootstrap=getattr(service,'platform_model_bootstrap',None)
        if bootstrap:
            await bootstrap.stop()
        worker=getattr(service,'account_sync_worker',None)
        if worker:
            await worker.stop()
        tasks=list(getattr(service,"_identity_projection_tasks",()))
        for task in tasks: task.cancel()
        if tasks: await asyncio.gather(*tasks,return_exceptions=True)
        if service.proxy:
            await service.proxy.close()
        pool = getattr(getattr(service, "store", None), "pool", None)
        if pool is not None:
            await pool.close()
        app.state.model_gateway=None


async def _protected_structured_chat(ctx, request, body, idempotency_key, correlation, account_id, expected_profile_revision):
    from hashlib import sha256

    import httpx
    from fastapi import HTTPException, Response

    from agents.auth_session import VT_SESSION_COOKIE
    from agents.model_gateway.selection import protected_workspace_inference_url
    from contracts.model_gateway import TASK_HEADERS

    token = request.cookies.get(VT_SESSION_COOKIE, '').strip()
    if (not ctx.authenticated or not ctx.organization_id or not token or not ctx.session_token_hash
            or not hmac.compare_digest(sha256(token.encode()).hexdigest(), ctx.session_token_hash)):
        raise HTTPException(401, 'Current signed structured request required')
    if correlation.keys() - TASK_HEADERS.keys():
        raise HTTPException(422, 'unsupported task correlation fields')
    origin = protected_workspace_inference_url()
    headers = {
        'Origin': origin, 'X-Semantier-CSRF': '1', 'Idempotency-Key': idempotency_key,
        'X-Semantier-Organization-Id': ctx.organization_id,
        **{TASK_HEADERS[key]: value for key, value in correlation.items()},
    }
    if account_id is not None:
        headers['X-Semantier-Account-Id'] = account_id
        if expected_profile_revision is not None:
            headers['X-Semantier-Capability-Revision'] = expected_profile_revision
    async with httpx.AsyncClient(base_url=origin, cookies={VT_SESSION_COOKIE: token}, trust_env=False,
                                 follow_redirects=False, timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        try:
            upstream = await client.post('/v1/chat/completions', json=body, headers=headers)
        except httpx.RequestError:
            raise HTTPException(503, 'Protected Inference request unavailable') from None
    if not upstream.is_success:
        raise HTTPException(upstream.status_code, 'Protected Inference rejected structured request')
    receipt = {key: upstream.headers[key] for key in ('x-semantier-invocation-id', 'x-semantier-attempt-id')
               if key in upstream.headers}
    return Response(content=upstream.content, status_code=upstream.status_code, headers=receipt)


def protected_structured_inference_enabled():
    return (bool(os.environ.get('SEMANTIER_WORKSPACE_INFERENCE_URL'))
            and os.environ.get('SEMANTIER_MODEL_GATEWAY_ENABLED', '').lower()
            not in {'1', 'true', 'yes', 'on'})


async def structured_chat(ctx, body, idempotency_key, correlation=None, *, account_id=None,
                          expected_profile_revision=None, request=None):
    """Use the existing gateway owner for a bounded structured producer call."""
    from hashlib import sha256
    from types import SimpleNamespace
    from fastapi import HTTPException

    correlation = dict(correlation or {})
    if not any(correlation.get(field) for field in ('root_run_id', 'task_id', 'run_id', 'parent_run_id', 'session_id')):
        root = 'structured-' + sha256((ctx.user_id + ':' + ctx.workspace_id + ':' + idempotency_key).encode()).hexdigest()
        correlation.update(task_id=root, root_run_id=root, run_id=root)
    if request is not None and protected_structured_inference_enabled():
        return await _protected_structured_chat(ctx, request, body, idempotency_key, correlation,
                                                account_id, expected_profile_revision)
    owner = SimpleNamespace(state=SimpleNamespace(model_gateway=None))
    try:
        # Startup and provider configuration remain owned by the operator.
        service = await start_gateway(owner, start_worker=False)
        if service is None:
            raise HTTPException(503, 'model gateway disabled')
        return await service.chat_for_context(ctx, body, idempotency_key, correlation,
            **({"account_id": account_id, "expected_profile_revision": expected_profile_revision} if account_id is not None else {}))
    finally:
        await stop_gateway(owner)


async def grant_gateway_runtime(config, role_name, *, read_only_commerce=False):
    """Grant the native Gateway and Billing runtime access after migrations."""
    store, _ = stores(config)
    from psycopg import sql
    async with await store._connection() as connection:
        # GRANT updates shared catalogs too. Coordinate with both owners,
        # in migration order, including other explicit concurrent runners.
        await connection.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',
                                 ('billing-migrate:'+config.billing_schema,))
        await connection.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',
                                 ('semantier-gateway-migrate',))
        for schema in (config.billing_schema,'semantier_gateway'):
            ns=sql.Identifier(schema);role=sql.Identifier(role_name)
            await connection.execute(sql.SQL('GRANT USAGE ON SCHEMA {} TO {}').format(ns,role))
            await connection.execute(sql.SQL('GRANT SELECT,INSERT,UPDATE,DELETE ON ALL TABLES IN SCHEMA {} TO {}').format(ns,role))
            await connection.execute(sql.SQL('GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA {} TO {}').format(ns,role))
            await connection.execute(sql.SQL('REVOKE INSERT,UPDATE,DELETE,TRUNCATE ON {}.schema_version FROM {}').format(ns,role))
        if read_only_commerce:
            commerce_tables = sql.SQL(", ").join(
                sql.Identifier(config.billing_schema, table)
                for table in (
                    "commerce_account_bindings", "commerce_enterprise_offers", "commerce_fulfillment",
                    "commerce_orders", "commerce_payment_attempts", "commerce_payment_events",
                    "commerce_quotes", "commerce_subscriptions",
                )
            )
            await connection.execute(sql.SQL(
                "REVOKE INSERT, UPDATE, DELETE, TRUNCATE ON {} FROM {}"
            ).format(commerce_tables, role))
        await connection.execute(sql.SQL('REVOKE UPDATE,DELETE,TRUNCATE ON semantier_gateway.account_sync_audit,semantier_gateway.physical_model_versions FROM {}').format(role))
        await connection.execute(sql.SQL('REVOKE INSERT,UPDATE,DELETE,TRUNCATE ON semantier_gateway.managed_device_schema_version FROM {}').format(role))


async def grant_personal_virtual_checkout(config, role_name):
    """Grant the existing Billing owner only virtual checkout ledger operations."""
    from psycopg import sql

    reads = {
        config.billing_schema: (
            'accounts', 'commerce_account_bindings', 'commerce_quotes', 'commerce_orders',
            'commerce_payment_attempts', 'commerce_payment_events', 'commerce_fulfillment',
            'commerce_subscriptions', 'credit_grants', 'financial_policy_events',
            'ledger_transactions', 'ledger_entries',
        ),
        'semantier_gateway': ('grants', 'account_access', 'account_scopes', 'deployments'),
        'semantier_operations': ('events', 'receipt_counts'),
    }
    mutations = {
        config.billing_schema: {
            'accounts': 'UPDATE(wallet,budget_limit)',
            'commerce_quotes': 'INSERT', 'commerce_orders': 'INSERT,UPDATE(status)',
            'commerce_payment_attempts': 'INSERT,UPDATE(status)', 'commerce_payment_events': 'INSERT',
            'commerce_fulfillment': 'INSERT,UPDATE(fulfilled_at,reconciliation_reason)',
            'credit_grants': 'INSERT', 'financial_policy_events': 'INSERT',
            'ledger_transactions': 'INSERT', 'ledger_entries': 'INSERT',
        },
        'semantier_operations': {'events': 'INSERT', 'receipt_counts': 'INSERT,UPDATE(count,last_at)'},
    }
    store, _ = stores(config)
    role = sql.Identifier(role_name)
    async with await store._connection() as connection:
        await connection.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',
                                 ('billing-migrate:' + config.billing_schema,))
        ready = await (await connection.execute("""
            SELECT rolcanlogin AND NOT (rolsuper OR rolcreaterole OR rolcreatedb OR rolreplication OR rolbypassrls)
              AND NOT has_database_privilege(rolname,current_database(),'CREATE') AS restricted
            FROM pg_roles WHERE rolname=%s
        """, (role_name,))).fetchone()
        if not ready or not ready['restricted']:
            raise ValueError('a dedicated restricted Billing login is required')
        for schema, tables in reads.items():
            await connection.execute(sql.SQL('GRANT USAGE ON SCHEMA {} TO {}').format(sql.Identifier(schema), role))
            await connection.execute(sql.SQL('GRANT SELECT ON {} TO {}').format(
                sql.SQL(',').join(sql.Identifier(schema, table) for table in tables), role))
            for table, privileges in mutations.get(schema, {}).items():
                await connection.execute(sql.SQL('GRANT {} ON {} TO {}').format(
                    sql.SQL(privileges), sql.Identifier(schema, table), role))
        await connection.execute(sql.SQL('GRANT USAGE ON SEQUENCE {} TO {}').format(
            sql.Identifier(config.billing_schema, 'ledger_entries_id_seq'), role))
        await connection.execute(sql.SQL('GRANT USAGE ON SCHEMA semantier_identity TO {}').format(role))
        await connection.execute(sql.SQL(
            'GRANT SELECT(user_id,payload_json) ON semantier_identity.users TO {}'
        ).format(role))


async def migrate(config, *, app_role=None, read_only_commerce=False):
    store,billing=stores(config)
    financial=await billing.migrate()
    await store.migrate()
    await store.migrate_account_sync(config.billing_schema)
    async with await store._connection() as connection:
        await connection.execute('SELECT token_id,account_id,currency FROM semantier_gateway.tokens LIMIT 0')
        await connection.execute('SELECT intent_ref,credential_expires_at FROM semantier_gateway.device_connections LIMIT 0')
    if app_role is not None:
        await grant_gateway_runtime(config, app_role, read_only_commerce=read_only_commerce)
    from agents.model_gateway.store import GATEWAY_SCHEMA_VERSION, MANAGED_DEVICE_SCHEMA_VERSION
    return {'managed_device_schema_version':MANAGED_DEVICE_SCHEMA_VERSION,'gateway_schema':'semantier_gateway','gateway_schema_version':GATEWAY_SCHEMA_VERSION,'billing':financial,'status':'ready'}


def main():
    parser=argparse.ArgumentParser(description='Explicit model-gateway schema administration')
    parser.add_argument('operation',choices=['migrate','install-task-authority','account-create','account-access','sync-retry','grant','bind','restore-unchanged','grant-personal-virtual-checkout'])
    parser.add_argument('--app-role',help='Explicit runtime role receiving owner-managed access')
    args=parser.parse_args()
    config=GatewayConfiguration.from_environment(os.environ)
    if config is None:
        raise SystemExit('set SEMANTIER_MODEL_GATEWAY_ENABLED=1 with explicit server configuration')
    if args.operation=='migrate':
        result=asyncio.run(migrate(config,app_role=args.app_role or 'semantier_app'))
    elif args.operation=='grant-personal-virtual-checkout':
        if not args.app_role or os.environ.get('SEMANTIER_ENVIRONMENT')!='development':
            parser.error('a dedicated DEVELOPMENT Billing --app-role is required')
        asyncio.run(grant_personal_virtual_checkout(config,args.app_role))
        result={'personal_virtual_checkout_role':'ready'}
    elif args.operation=='install-task-authority':
        import psycopg
        from agents.model_gateway.task_authority import install_task_authority

        if not args.app_role:
            parser.error('install-task-authority requires the protected Application --app-role')
        with psycopg.connect(config.dsn) as connection:
            install_task_authority(connection, application_role=args.app_role, billing_schema=config.billing_schema)
        result={'task_authority': 'ready'}
    else:
        import sys
        import json
        from agents.model_gateway.provision import provision
        wire=sys.stdin.buffer.read(65537)
        if len(wire)>65536:
            raise SystemExit('provisioning JSON exceeds 64 KiB')
        result=asyncio.run(provision(config,args.operation,json.loads(wire)))
    import json
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':
    main()


async def structured_reexecute(ctx, predecessor_id, command, idempotency_key):
    """Same authenticated owner and bounded lifetime as ordinary structured calls."""
    from types import SimpleNamespace
    from fastapi import HTTPException
    owner=SimpleNamespace(state=SimpleNamespace(model_gateway=None))
    try:
        service=await start_gateway(owner,start_worker=False)
        if service is None: raise HTTPException(503,'model gateway disabled')
        response=await service.reexecute_for_context(ctx,predecessor_id,command,idempotency_key)
        import json
        iid=response.headers.get('x-semantier-invocation-id')
        if iid is None: iid=json.loads(response.body)['invocation']['invocation_id']
        response.reexecution_lineage=await service.billing.reexecution_lineage(ctx.organization_id,iid)
        return response
    finally:
        await stop_gateway(owner)
