"""Durable gateway credentials, explicit grants, route references and actor audit.

Trusted server provisioning owns grants; account-manager binding rechecks existing
identity, grants and financial scope and does not create authority.
"""
from __future__ import annotations
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import secrets
import uuid

from contracts.model_gateway import Deployment, PERMISSIONS


GATEWAY_SCHEMA_VERSION = 5
MANAGED_DEVICE_SCHEMA_VERSION = 2


class GatewayStore:
    def __init__(self, dsn: str, *, pool=None):
        self.dsn = dsn
        self.pool = pool

    async def _connection(self):
        if self.pool is not None:
            return await self.pool.raw_connection()
        import psycopg
        from psycopg.rows import dict_row
        connection=await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row)
        await connection.execute("SET TIME ZONE 'UTC'")
        return connection

    async def migrate(self):
        async with await self._connection() as c:
            await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('semantier-gateway-migrate',))
            await c.execute('CREATE SCHEMA IF NOT EXISTS semantier_gateway')
            await c.execute('CREATE TABLE IF NOT EXISTS semantier_gateway.schema_version (version integer PRIMARY KEY,applied_at timestamptz NOT NULL DEFAULT now())')
            await c.execute('INSERT INTO semantier_gateway.schema_version(version) VALUES(1) ON CONFLICT DO NOTHING')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.grants (
              organization_id text NOT NULL,user_id text NOT NULL,permissions jsonb NOT NULL,
              PRIMARY KEY(organization_id,user_id))''')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.tokens (
              token_id text PRIMARY KEY,token_hash text UNIQUE NOT NULL,user_id text NOT NULL,
              organization_id text NOT NULL,workspace_id text NOT NULL,permissions jsonb NOT NULL,
              expires_at timestamptz NOT NULL,revoked_at timestamptz)''')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.deployments (
              organization_id text NOT NULL,deployment_id text NOT NULL,body jsonb NOT NULL,
              PRIMARY KEY(organization_id,deployment_id))''')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.deployment_versions (
              organization_id text NOT NULL,deployment_id text NOT NULL,revision text NOT NULL,body jsonb NOT NULL,
              PRIMARY KEY(organization_id,deployment_id,revision))''')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.audit (
              event_id text PRIMARY KEY,produced_at timestamptz NOT NULL,organization_id text NOT NULL,
              actor_user_id text NOT NULL,operation text NOT NULL,target text NOT NULL,revision text)''')
            await c.execute('''CREATE TABLE IF NOT EXISTS semantier_gateway.objects (
              organization_id text NOT NULL,kind text NOT NULL,object_id text NOT NULL,
              PRIMARY KEY(kind,object_id))''')
            from pathlib import Path
            await c.execute(Path(__file__).with_name('account_sync.sql').read_text())
            await c.execute(Path(__file__).with_name('device_connections.sql').read_text())
            await c.execute(Path(__file__).with_name('embedded_registry.sql').read_text())
            await c.execute('''ALTER TABLE semantier_gateway.tokens ADD COLUMN IF NOT EXISTS model_scope jsonb
                CHECK(model_scope IS NULL OR jsonb_typeof(model_scope)='array')''')
            await c.execute('ALTER TABLE semantier_gateway.tokens ADD COLUMN IF NOT EXISTS label text')
            await c.execute('INSERT INTO semantier_gateway.schema_version(version) VALUES(5) ON CONFLICT DO NOTHING')

    async def migrate_account_sync(self, billing_schema):
        """Explicit cross-owner links, after identity and billing migrations."""
        from agents.model_gateway.account_sync_store import install_account_relations
        async with await self._connection() as c:
            await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('semantier-gateway-migrate',))
            await install_account_relations(c,billing_schema)
        return {'gateway_schema_version':GATEWAY_SCHEMA_VERSION,'account_sync_links':'ready'}

    async def grant(self, organization_id, user_id, permissions):
        if not set(permissions) <= PERMISSIONS:
            raise ValueError('unknown permission')
        async with await self._connection() as c:
            await c.execute('''INSERT INTO semantier_gateway.grants VALUES(%s,%s,%s::jsonb)
              ON CONFLICT(organization_id,user_id) DO UPDATE SET permissions=excluded.permissions''',
              (organization_id,user_id,json.dumps(sorted(permissions))))
            from agents.model_gateway.account_sync_store import enqueue_current
            scopes=await (await c.execute('SELECT account_id,currency FROM semantier_gateway.account_access WHERE organization_id=%s AND user_id=%s ORDER BY account_id,currency',(organization_id,user_id))).fetchall()
            for scope in scopes:
                await enqueue_current(c,organization_id,scope['account_id'],scope['currency'],'coarse_grant')

    async def permissions(self, organization_id, user_id):
        async with await self._connection() as c:
            r = await (await c.execute('SELECT permissions FROM semantier_gateway.grants WHERE organization_id=%s AND user_id=%s', (organization_id,user_id))).fetchone()
            return set(r['permissions']) if r else set()

    async def issue(self, *, organization_id, user_id, workspace_id, permissions, expires_at, account_id=None, currency=None, model_scope=None, label=None):
        if expires_at.tzinfo is None or expires_at <= datetime.now(timezone.utc):
            raise ValueError('future aware expiry required')
        expires_at=expires_at.astimezone(timezone.utc)
        if model_scope is not None and (not account_id or not currency or not isinstance(model_scope,list) or not 1<=len(model_scope)<=100 or any(not isinstance(m,str) or not m or not m.isascii() or len(m)>200 for m in model_scope)):
            raise ValueError('bounded account and model scope required')
        if label is not None and (not isinstance(label,str) or not 1<=len(label.strip())<=120):
            raise ValueError('bounded client key label required')
        if not set(permissions) <= await self.permissions(organization_id,user_id):
            raise PermissionError('credential cannot expand current grant')
        secret = 'smg_' + secrets.token_urlsafe(32)
        token_id = str(uuid.uuid4())
        async with await self._connection() as c:
            await c.execute('INSERT INTO semantier_gateway.tokens(token_id,token_hash,user_id,organization_id,workspace_id,permissions,expires_at,account_id,currency,model_scope,label) VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s::jsonb,%s)',
              (token_id,hashlib.sha256(secret.encode()).hexdigest(),user_id,organization_id,workspace_id,json.dumps(sorted(permissions)),expires_at,account_id,currency,json.dumps(sorted(set(model_scope))) if model_scope is not None else None,label))
        return {'token_id': token_id, 'secret': secret, 'expires_at': expires_at.isoformat()}

    async def token(self, secret):
        async with await self._connection() as c:
            return await (await c.execute('''SELECT token_id,user_id,organization_id,workspace_id,permissions,expires_at,account_id,currency,model_scope,label
              FROM semantier_gateway.tokens WHERE token_hash=%s AND revoked_at IS NULL AND expires_at>now()''',
              (hashlib.sha256(secret.encode()).hexdigest(),))).fetchone()

    async def client_keys(self, organization_id):
        """Bounded metadata only. Secret values/hashes never enter management lists."""
        async with await self._connection() as c:
            rows=await (await c.execute('''SELECT token_id,user_id,account_id,currency,permissions,
                model_scope,label,expires_at,revoked_at FROM semantier_gateway.tokens
                WHERE organization_id=%s AND model_scope IS NOT NULL ORDER BY expires_at DESC,token_id LIMIT 100''',(organization_id,))).fetchall()
        return [{k:v.isoformat() if isinstance(v,datetime) else v for k,v in row.items()} for row in rows]

    async def revoke(self, organization_id, user_id, token_id):
        async with await self._connection() as c:
            cursor = await c.execute('UPDATE semantier_gateway.tokens SET revoked_at=now() WHERE token_id=%s AND organization_id=%s AND user_id=%s', (token_id,organization_id,user_id))
            revoked = cursor.rowcount == 1
            if revoked:
                await c.execute("UPDATE semantier_gateway.device_connections SET status='revoked',ciphertext=NULL,nonce=NULL,encryption_key_id=NULL WHERE token_id=%s", (token_id,))
            return revoked

    async def bind_for_account_manager(self, deployment: Deployment, *, billing_schema, actor_user_id, actor_workspace_id):
        """Create a new route only under current model and account authority."""
        return await self.bind(deployment,billing_schema=billing_schema,verify_physical=True,
            _manager=(actor_user_id,actor_workspace_id))

    async def rebind_for_account_manager(self, deployment: Deployment, *, billing_schema, actor_user_id, actor_workspace_id, expected_route_revision):
        """Explicitly replace one disabled route without changing its account identity."""
        if not isinstance(expected_route_revision,str) or not expected_route_revision:
            raise ValueError('expected route revision required')
        return await self.bind(deployment,billing_schema=billing_schema,verify_physical=True,
            _manager=(actor_user_id,actor_workspace_id),_expected_previous_revision=expected_route_revision)

    async def bind(self, deployment: Deployment, *, billing_schema=None, verify_physical=False, _manager=None, _expected_previous_revision=None):
        body = asdict(deployment)
        if body['tokens_per_minute'] is None:
            del body['tokens_per_minute']
        body['max_cost'] = str(deployment.max_cost)
        async with await self._connection() as c:
            # The platform reconciler and explicit bindings serialize before
            # either checks an account alias. Physical rows alone are not shared
            # when two operators choose different native registrations.
            await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',
                            ('platform-default:'+deployment.organization_id+':'+deployment.account_id,))
            if verify_physical:
                from contracts.model_gateway import native_fingerprint
                await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('physical-model:'+deployment.organization_id,))
                physical=await (await c.execute('''SELECT v.body FROM semantier_gateway.physical_models m
                    JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
                    WHERE m.organization_id=%s AND m.model_id=%s FOR UPDATE OF m''',
                    (deployment.organization_id,deployment.native_model_id))).fetchone()
                if (not physical or (physical['body'].get('model_info') or {}).get('blocked') is not False
                        or physical['body'].get('model_name')!=deployment.proxy_model
                        or native_fingerprint(physical['body'])!=deployment.config_fingerprint):
                    raise ValueError('physical model changed or blocked')
                if _manager is not None:
                    native=(physical['body'].get('litellm_params') or {}).get('model')
                    prefix={'azure':'azure/','bedrock':'bedrock/','ark':'volcengine/','dashscope':'dashscope/'}.get(deployment.provider)
                    if not prefix or not isinstance(native,str) or not native.startswith(prefix) or native!=deployment.provider_model_id:
                        raise ValueError('physical provider does not match route')
            previous=await (await c.execute('SELECT body FROM semantier_gateway.deployments WHERE organization_id=%s AND deployment_id=%s FOR UPDATE',(deployment.organization_id,deployment.deployment_id))).fetchone()
            if _manager is not None:
                if _expected_previous_revision is None:
                    if previous:raise ValueError('route already exists')
                    duplicate=await (await c.execute('''SELECT 1 FROM semantier_gateway.deployments WHERE organization_id=%s
                        AND body->>'account_id'=%s AND body->>'currency'=%s AND body->>'alias'=%s LIMIT 1''',
                        (deployment.organization_id,deployment.account_id,deployment.currency,deployment.alias))).fetchone()
                    if duplicate:raise ValueError('route alias already exists for account')
                else:
                    old=previous['body'] if previous else None
                    if (not old or old.get('enabled') is not False or old.get('revision')!=_expected_previous_revision
                            or not deployment.enabled or deployment.revision==_expected_previous_revision
                            or any(old.get(key)!=body.get(key) for key in ('account_id','currency','funding','alias','native_model_id'))):
                        raise ValueError('disabled route revision or account identity changed')
                from agents.model_gateway.account_sync_store import _member
                from agents.model_platform_admin import is_model_admin, is_platform_admin, is_org_admin
                uid,workspace=_manager
                identity=await (await c.execute('SELECT payload_json FROM semantier_identity.users WHERE user_id=%s FOR SHARE',(uid,))).fetchone()
                try:user=json.loads(identity['payload_json']) if identity else None
                except (TypeError,ValueError):user=None
                platform=is_platform_admin(user)
                scoped=is_org_admin(user,deployment.organization_id)
                if (not isinstance(user,dict) or not workspace or user.get('workspace_id')!=workspace
                        or not (platform or scoped or (is_model_admin(user) and _member(user,deployment.organization_id)))):
                    raise PermissionError('current platform or scoped model administrator required')
                if platform:
                    scope=await (await c.execute('''SELECT billing_schema,funding FROM semantier_gateway.account_scopes
                        WHERE organization_id=%s AND account_id=%s AND currency=%s FOR SHARE''',
                        (deployment.organization_id,deployment.account_id,deployment.currency))).fetchone()
                    if not scope or scope['billing_schema']!=billing_schema or scope['funding']!=deployment.funding:
                        raise PermissionError('current governed account scope required')
                if not platform:
                    access=await (await c.execute('''SELECT x.role,x.status,s.billing_schema,s.funding FROM semantier_gateway.account_access x
                        JOIN semantier_gateway.account_scopes s USING(organization_id,account_id,currency)
                        WHERE x.organization_id=%s AND x.account_id=%s AND x.currency=%s AND x.user_id=%s FOR SHARE OF x,s''',
                        (deployment.organization_id,deployment.account_id,deployment.currency,uid))).fetchone()
                    grants=await (await c.execute('SELECT permissions FROM semantier_gateway.grants WHERE organization_id=%s AND user_id=%s FOR SHARE',
                        (deployment.organization_id,uid))).fetchone()
                    if (not access or access['status']!='ACTIVE'
                            or access['role'] not in ({'owner'} if scoped else {'owner','billing_admin'})
                            or access['billing_schema']!=billing_schema or access['funding']!=deployment.funding
                            or (not scoped and (not grants or not {'provider_credentials:manage','billing:manage'} <= set(grants['permissions'])))):
                        raise PermissionError('active account manager and explicit model/billing grants required')
            if billing_schema is not None:
                from psycopg import sql
                from agents.model_gateway.account_sync_store import _schema
                account=await (await c.execute(sql.SQL('SELECT blocked,funding FROM {}.accounts WHERE organization_id=%s AND account_id=%s AND currency=%s FOR UPDATE').format(sql.Identifier(_schema(billing_schema))),
                    (deployment.organization_id,deployment.account_id,deployment.currency))).fetchone()
                if not account:raise ValueError('account unavailable')
                if account['blocked']:raise ValueError('account is blocked')
                if account['funding']!=deployment.funding:raise ValueError('account funding mismatch')
                if _manager is not None and deployment.customer_price_version:
                    owned=await (await c.execute(sql.SQL('''SELECT 1 FROM {}.organization_customer_prices
                        WHERE organization_id=%s AND version_id=%s AND kind='customer' FOR SHARE''').format(sql.Identifier(_schema(billing_schema))),
                        (deployment.organization_id,deployment.customer_price_version))).fetchone()
                    published=await (await c.execute(sql.SQL('''SELECT p.model_id FROM {}.platform_model_price_publications p
                        WHERE p.customer_price_version=%s AND p.publication_revision=(SELECT max(q.publication_revision)
                        FROM {}.platform_model_price_publications q WHERE q.model_id=p.model_id) ORDER BY p.model_id LIMIT 1''').format(sql.Identifier(_schema(billing_schema)),sql.Identifier(_schema(billing_schema))),
                        (deployment.customer_price_version,))).fetchone()
                    if published and not owned:
                        await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('platform-price:'+published['model_id'],))
                        published=await (await c.execute(sql.SQL('''SELECT 1 FROM {}.platform_model_price_publications p
                            WHERE p.model_id=%s AND p.customer_price_version=%s AND p.publication_revision=(SELECT max(q.publication_revision)
                            FROM {}.platform_model_price_publications q WHERE q.model_id=p.model_id) FOR SHARE OF p''').format(sql.Identifier(_schema(billing_schema)),sql.Identifier(_schema(billing_schema))),
                            (published['model_id'],deployment.customer_price_version))).fetchone()
                    if not owned and not published:raise PermissionError('customer tariff is not authorized for this organization')
                if verify_physical:
                    now=datetime.now(timezone.utc)
                    for version,kind in ((deployment.customer_price_version,'customer'),(deployment.supplier_price_version,'supplier')):
                        if not version:continue
                        price=await (await c.execute(sql.SQL('SELECT payload FROM {}.prices WHERE version_id=%s AND kind=%s FOR SHARE').format(sql.Identifier(_schema(billing_schema))),(version,kind))).fetchone()
                        if not price:raise ValueError('pinned price unavailable')
                        payload=price['payload']
                        if _manager is not None:
                            native=deployment.provider_model_id or ''
                            if ((payload.get('provider') and payload['provider']!=deployment.provider)
                                    or (payload.get('model') and payload['model'] not in {native,native.split('/',1)[-1]})
                                    or (payload.get('region') and payload['region']!=deployment.region)):
                                raise ValueError('pinned price does not match route')
                            if kind=='supplier' and payload.get('currency')!=deployment.currency:
                                if not deployment.fx_version:raise ValueError('supplier currency requires a pinned FX quote')
                                from billing.rating import FxQuote
                                quote=await (await c.execute(sql.SQL('SELECT payload FROM {}.fx_quotes WHERE quote_id=%s FOR SHARE').format(sql.Identifier(_schema(billing_schema))),(deployment.fx_version,))).fetchone()
                                try:
                                    if not quote:raise ValueError()
                                    FxQuote(**quote['payload']).convert('1',payload['currency'],deployment.currency)
                                except (KeyError,TypeError,ValueError):raise ValueError('compatible FX quote required') from None
                        try:
                            start=datetime.fromisoformat(payload['effective_from'].replace('Z','+00:00'))
                            end=datetime.fromisoformat(payload['effective_to'].replace('Z','+00:00')) if payload.get('effective_to') else None
                            if start.utcoffset() is None or (end is not None and end.utcoffset() is None):raise ValueError()
                        except (KeyError,TypeError,ValueError):raise ValueError('invalid pinned price interval') from None
                        if start>now or (end is not None and now>=end) or (kind=='customer' and payload.get('currency')!=deployment.currency):
                            raise ValueError('pinned price is not currently effective')
            snapshot={key:value for key,value in body.items() if key!='enabled'}
            await c.execute('''INSERT INTO semantier_gateway.deployment_versions VALUES(%s,%s,%s,%s::jsonb)
              ON CONFLICT DO NOTHING''',(deployment.organization_id,deployment.deployment_id,deployment.revision,json.dumps(snapshot)))
            retained=await (await c.execute('''SELECT body FROM semantier_gateway.deployment_versions
              WHERE organization_id=%s AND deployment_id=%s AND revision=%s''',(deployment.organization_id,deployment.deployment_id,deployment.revision))).fetchone()
            if retained['body'] != json.loads(json.dumps(snapshot)):
                raise ValueError('deployment revision is immutable; bind a new revision')
            await c.execute('''INSERT INTO semantier_gateway.deployments VALUES(%s,%s,%s::jsonb)
              ON CONFLICT(organization_id,deployment_id) DO UPDATE SET body=excluded.body''',
              (deployment.organization_id,deployment.deployment_id,json.dumps(body)))
            if _manager is not None:
                await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)',
                    (str(uuid.uuid4()),deployment.organization_id,_manager[0],
                     'route.rebind' if _expected_previous_revision is not None else 'route.create',deployment.deployment_id,deployment.revision))
            from agents.model_gateway.account_sync_store import enqueue_current
            scopes={(deployment.account_id,deployment.currency)}
            if previous:scopes.add((previous['body']['account_id'],previous['body']['currency']))
            for account_id,currency in sorted(scopes):
                await enqueue_current(c,deployment.organization_id,account_id,currency,'route_policy')

    async def deployments(self, organization_id):
        async with await self._connection() as c:
            rows = await (await c.execute('SELECT body FROM semantier_gateway.deployments WHERE organization_id=%s ORDER BY deployment_id', (organization_id,))).fetchall()
        out = []
        for row in rows:
            body = row['body']; body['max_cost'] = Decimal(body['max_cost']); body['capabilities'] = tuple(body['capabilities'])
            out.append(Deployment(**body))
        return out

    async def invalidate(self, organization_id, native_model):
        for d in await self.deployments(organization_id):
            if d.native_model_id == native_model or d.proxy_model == native_model or d.deployment_id == native_model:
                body=asdict(d); body['enabled']=False
                await self.bind(Deployment(**body))

    async def restore_unchanged_route(self, *, organization_id, deployment_id, actor_user_id,
                                      expected_route_revision, expected_model_revision):
        return await self._restore_unchanged_route(organization_id=organization_id,deployment_id=deployment_id,
            actor_user_id=actor_user_id,expected_route_revision=expected_route_revision,
            expected_model_revision=expected_model_revision,require_account_manager=False,billing_schema=None,actor_workspace_id=None)

    async def restore_unchanged_route_for_account_manager(self, *, organization_id, deployment_id, actor_user_id,
                                                          expected_route_revision, expected_model_revision, billing_schema, actor_workspace_id):
        return await self._restore_unchanged_route(organization_id=organization_id,deployment_id=deployment_id,
            actor_user_id=actor_user_id,expected_route_revision=expected_route_revision,
            expected_model_revision=expected_model_revision,require_account_manager=True,billing_schema=billing_schema,actor_workspace_id=actor_workspace_id)

    async def _restore_unchanged_route(self, *, organization_id, deployment_id, actor_user_id,
                                       expected_route_revision, expected_model_revision, require_account_manager, billing_schema, actor_workspace_id):
        """Trusted server operation: restore one disabled route without changing its terms.

        A model block/unblock creates new physical revisions. Only permit restoration
        when the current unblocked physical definition is identical to the one
        pinned by the disabled route. Model edits require explicit provisioning.
        """
        from contracts.model_gateway import canonical_hash, native_fingerprint
        if not all(isinstance(x,str) and x and x.isascii() and not any(c.isspace() for c in x)
                   for x in (organization_id,deployment_id,actor_user_id,expected_route_revision,expected_model_revision)):
            raise ValueError('explicit scoped route and revision identifiers required')
        async with await self._connection() as c:
            await c.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('physical-model:'+organization_id,))
            selected=await (await c.execute('SELECT body FROM semantier_gateway.deployments WHERE organization_id=%s AND deployment_id=%s FOR UPDATE',(organization_id,deployment_id))).fetchone()
            if not selected:raise ValueError('route unavailable')
            body=selected['body']
            if require_account_manager:
                from agents.model_gateway.account_sync_store import _member
                from agents.model_platform_admin import is_model_admin, is_platform_admin, is_org_admin
                identity=await (await c.execute('SELECT payload_json FROM semantier_identity.users WHERE user_id=%s FOR SHARE',(actor_user_id,))).fetchone()
                try:
                    user=json.loads(identity['payload_json']) if identity else None
                except (TypeError,ValueError):
                    user=None
                platform=is_platform_admin(user)
                scoped=is_org_admin(user,organization_id)
                if (not isinstance(user,dict)
                        or not (platform or scoped or (is_model_admin(user) and _member(user,organization_id)))
                        or not actor_workspace_id or user.get('workspace_id')!=actor_workspace_id):
                    raise PermissionError('current platform or scoped model administrator required')
                if not isinstance(billing_schema,str):
                    raise PermissionError('explicit billing schema required')
                if platform:
                    scope=await (await c.execute('''SELECT billing_schema,funding FROM semantier_gateway.account_scopes
                        WHERE organization_id=%s AND account_id=%s AND currency=%s FOR SHARE''',
                        (organization_id,body['account_id'],body['currency']))).fetchone()
                    if not scope or scope['billing_schema']!=billing_schema or scope['funding']!=body['funding']:
                        raise PermissionError('current governed account scope required')
                if not platform:
                    access=await (await c.execute('''SELECT x.role,x.status,s.billing_schema,s.funding FROM semantier_gateway.account_access x
                        JOIN semantier_gateway.account_scopes s USING(organization_id,account_id,currency)
                        WHERE x.organization_id=%s AND x.account_id=%s AND x.currency=%s AND x.user_id=%s FOR SHARE OF x,s''',
                        (organization_id,body['account_id'],body['currency'],actor_user_id))).fetchone()
                    grants=await (await c.execute('SELECT permissions FROM semantier_gateway.grants WHERE organization_id=%s AND user_id=%s FOR SHARE',
                        (organization_id,actor_user_id))).fetchone()
                    if (not access or access['status']!='ACTIVE'
                            or access['role'] not in ({'owner'} if scoped else {'owner','billing_admin'})
                            or access['billing_schema']!=billing_schema
                            or (not scoped and (not grants or not {'provider_credentials:manage','billing:manage'} <= set(grants['permissions'])))):
                        raise PermissionError('active account manager and explicit model/billing grants required')
                from psycopg import sql
                account=await (await c.execute(sql.SQL('SELECT blocked,funding FROM {}.accounts WHERE organization_id=%s AND account_id=%s AND currency=%s FOR SHARE').format(sql.Identifier(billing_schema)),
                    (organization_id,body['account_id'],body['currency']))).fetchone()
                if (not account or account['blocked'] or account['funding']!=body['funding']
                        or (not platform and access['funding']!=body['funding'])):
                    raise ValueError('current account is unavailable or funding changed')
                now=datetime.now(timezone.utc)
                for version,kind in ((body.get('customer_price_version'),'customer'),(body.get('supplier_price_version'),'supplier')):
                    if version:
                        price=await (await c.execute(sql.SQL('SELECT payload FROM {}.prices WHERE version_id=%s AND kind=%s FOR SHARE').format(sql.Identifier(billing_schema)),(version,kind))).fetchone()
                        if not price:raise ValueError('pinned price unavailable')
                        payload=price['payload']
                        try:
                            start=datetime.fromisoformat(payload['effective_from'].replace('Z','+00:00'))
                            end=datetime.fromisoformat(payload['effective_to'].replace('Z','+00:00')) if payload.get('effective_to') else None
                            if start.utcoffset() is None or (end is not None and end.utcoffset() is None):raise ValueError()
                        except (KeyError,TypeError,ValueError):raise ValueError('invalid pinned price interval') from None
                        if start>now or (end is not None and now>=end) or (kind=='customer' and payload.get('currency')!=body['currency']):
                            raise ValueError('pinned price is not currently effective')
            if body.get('enabled') is not False or body.get('revision')!=expected_route_revision:
                raise ValueError('disabled route revision changed')
            physical=await (await c.execute('''SELECT v.body FROM semantier_gateway.physical_models m
                JOIN semantier_gateway.physical_model_versions v USING(organization_id,model_id,revision)
                WHERE m.organization_id=%s AND m.model_id=%s FOR UPDATE OF m''',(organization_id,body['native_model_id']))).fetchone()
            if not physical:raise ValueError('physical model unavailable')
            current=physical['body'];info=current.get('model_info') or {}
            if info.get('revision')!=expected_model_revision or info.get('blocked') is not False:
                raise ValueError('unblocked physical model revision required')
            history=await (await c.execute('SELECT body FROM semantier_gateway.physical_model_versions WHERE organization_id=%s AND model_id=%s',(organization_id,body['native_model_id']))).fetchall()
            pinned=[row['body'] for row in history if native_fingerprint(row['body'])==body['config_fingerprint']]
            if len(pinned)!=1 or (pinned[0].get('model_info') or {}).get('blocked') is not False:
                raise ValueError('original physical binding unavailable')
            if any(current.get(k)!=pinned[0].get(k) for k in ('model_name','litellm_params')) or current.get('model_name')!=body['proxy_model']:
                raise ValueError('physical configuration changed; explicit provisioning required')
            blocked=[row['body'] for row in history if (row['body'].get('model_info') or {}).get('revision')==info.get('previous_revision')]
            if (len(blocked)!=1 or (blocked[0].get('model_info') or {}).get('blocked') is not True
                    or blocked[0]['model_info'].get('previous_revision')!=pinned[0]['model_info']['revision']
                    or any(blocked[0].get(k)!=pinned[0].get(k) for k in ('model_name','litellm_params'))):
                raise ValueError('direct unchanged block/unblock history required')
            revised={**body,'enabled':True,'config_fingerprint':native_fingerprint(current)}
            revised['revision']='rebind-'+canonical_hash([organization_id,deployment_id,expected_route_revision,expected_model_revision])
            validated={**revised,'max_cost':Decimal(revised['max_cost']),'capabilities':tuple(revised['capabilities'])}
            Deployment(**validated)
            snapshot={key:value for key,value in revised.items() if key!='enabled'}
            await c.execute('''INSERT INTO semantier_gateway.deployment_versions VALUES(%s,%s,%s,%s::jsonb)
                ON CONFLICT DO NOTHING''',(organization_id,deployment_id,revised['revision'],json.dumps(snapshot)))
            retained=await (await c.execute('''SELECT body FROM semantier_gateway.deployment_versions
                WHERE organization_id=%s AND deployment_id=%s AND revision=%s''',(organization_id,deployment_id,revised['revision']))).fetchone()
            if retained['body']!=snapshot:raise ValueError('deployment revision is immutable')
            await c.execute('UPDATE semantier_gateway.deployments SET body=%s::jsonb WHERE organization_id=%s AND deployment_id=%s',(json.dumps(revised),organization_id,deployment_id))
            await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)',(str(uuid.uuid4()),organization_id,actor_user_id,'route.restore_unchanged',deployment_id,revised['revision']))
            from agents.model_gateway.account_sync_store import enqueue_current
            await enqueue_current(c,organization_id,revised['account_id'],revised['currency'],'route_policy')
        return {'deployment_id':deployment_id,'revision':revised['revision'],'native_model_id':body['native_model_id']}

    async def register_object(self, organization_id, kind, object_id):
        async with await self._connection() as c:
            await c.execute('INSERT INTO semantier_gateway.objects VALUES(%s,%s,%s) ON CONFLICT DO NOTHING', (organization_id,kind,object_id))

    async def owns(self, organization_id, kind, object_id):
        async with await self._connection() as c:
            return bool(await (await c.execute('SELECT 1 FROM semantier_gateway.objects WHERE organization_id=%s AND kind=%s AND object_id=%s', (organization_id,kind,object_id))).fetchone())

    async def audit(self, organization_id, user_id, operation, target, revision=None):
        async with await self._connection() as c:
            await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)', (str(uuid.uuid4()),organization_id,user_id,operation,target,revision))

    async def route_price_options(self,organization_id,billing_schema,native_model):
        """Bounded current tariff options for an authorized model operator."""
        from psycopg import sql
        from agents.model_gateway.account_sync_store import _schema
        from billing.rating import FxQuote,PriceVersion
        schema=sql.Identifier(_schema(billing_schema))
        async with await self._connection() as c:
            rows=await (await c.execute(sql.SQL('''SELECT p.version_id,p.kind,p.payload FROM {}.prices p
                WHERE (p.kind='customer' AND (EXISTS (SELECT 1 FROM {}.organization_customer_prices o
                  WHERE o.organization_id=%s AND o.version_id=p.version_id AND o.kind=p.kind)
                  OR EXISTS (SELECT 1 FROM {}.platform_model_price_publications m
                    WHERE m.customer_price_version=p.version_id AND m.publication_revision=(SELECT max(q.publication_revision)
                      FROM {}.platform_model_price_publications q WHERE q.model_id=m.model_id))))
                OR p.kind='supplier' ORDER BY p.version_id LIMIT 1000''').format(schema,schema,schema,schema),(organization_id,))).fetchall()
            quotes=await (await c.execute(sql.SQL('SELECT payload FROM {}.fx_quotes ORDER BY created_at DESC,quote_id LIMIT 1000').format(schema))).fetchall()
        native=(native_model.get('litellm_params') or {}).get('model','')
        if not isinstance(native,str):return {'customer':[],'supplier':[],'fx':[]}
        provider=next((name for name,prefix in [('dashscope','dashscope/'),('ark','volcengine/'),('azure','azure/'),('bedrock','bedrock/')] if native.startswith(prefix)),None)
        now=datetime.now(timezone.utc);out={'customer':[],'supplier':[],'fx':[]}
        for row in rows:
            try:
                price=PriceVersion(**row['payload'])
                start=datetime.fromisoformat(price.effective_from.replace('Z','+00:00'))
                end=datetime.fromisoformat(price.effective_to.replace('Z','+00:00')) if price.effective_to else None
                if start>now or (end is not None and now>=end):continue
                if price.provider and price.provider!=provider:continue
                if price.model and price.model not in {native,native.split('/',1)[-1]}:continue
                out[row['kind']].append({'version_id':price.version_id,'currency':price.currency,'provider':price.provider,
                    'model':price.model,'region':price.region,'rates':dict(price.rates),'unit':price.unit})
            except (TypeError,ValueError,KeyError,AttributeError):continue
        for row in quotes:
            try:
                quote=FxQuote(**row['payload'])
                out['fx'].append({'quote_id':quote.quote_id,'base':quote.base,'quote':quote.quote,'rate':quote.rate,'source':quote.source,'observed_at':quote.observed_at})
            except (TypeError,ValueError,KeyError):continue
        return out

    async def self_account_rows(self,actor,billing_schema):
        from agents.model_gateway.account_sync_store import self_account_query
        async with await self._connection() as c:
            rows=await (await c.execute(self_account_query(billing_schema),(billing_schema,actor.user_id))).fetchall()
        return [{**r,'can_manage':r['role'] in {'owner','billing_admin'} and
                 getattr(actor,'token_id',None) is None and 'billing:manage' in actor.permissions}
                for r in rows]

    async def account_rows(self,actor,billing_schema,*,manage=False):
        """Scoped account inventory; platform role does not impersonate a tenant."""
        from psycopg import sql
        from agents.model_platform_admin import is_platform_admin
        from agents.gateway_identity import get_user_record
        platform=bool(manage and getattr(actor,'token_id',None) is None
                      and is_platform_admin(get_user_record(actor.user_id)))
        async with await self._connection() as c:
            if platform:
                query=sql.SQL("""SELECT s.organization_id,s.account_id,s.currency,a.funding
                    FROM semantier_gateway.account_scopes s
                    JOIN {}.accounts a USING(organization_id,account_id,currency)
                    WHERE s.organization_id=%s AND s.billing_schema=%s
                      AND s.funding=a.funding ORDER BY s.account_id,s.currency""").format(sql.Identifier(billing_schema))
                rows=await (await c.execute(query,(actor.organization_id,billing_schema))).fetchall()
            else:
                query=sql.SQL("""SELECT s.organization_id,s.account_id,s.currency,a.funding,x.role FROM semantier_gateway.account_scopes s
                    JOIN semantier_gateway.account_access x USING(organization_id,account_id,currency)
                    JOIN {}.accounts a USING(organization_id,account_id,currency)
                    WHERE s.organization_id=%s AND x.user_id=%s AND x.status='ACTIVE' AND s.billing_schema=%s
                      AND s.funding=a.funding ORDER BY s.account_id,s.currency""").format(sql.Identifier(billing_schema))
                rows=await (await c.execute(query,(actor.organization_id,actor.user_id,billing_schema))).fetchall()
        out=[]
        for r in rows:
            if getattr(actor,'account_id',None) is not None and (r['account_id'],r['currency'])!=(actor.account_id,actor.currency):continue
            owner=platform or r.pop('role') in {'owner','billing_admin'}
            if manage and not owner:continue
            out.append({**r,'can_manage':owner and getattr(actor,'token_id',None) is None and 'billing:manage' in actor.permissions})
        return out
