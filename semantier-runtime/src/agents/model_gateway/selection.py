"""Hosted Cloud assignments at the existing profile/configuration and token owners."""
from __future__ import annotations
from fastapi import HTTPException
from agents.session_mode import SessionMode, workspace_session_mode
from contracts.model_gateway import CONTEXTGRAPH_AUXILIARY_TASK


def _snapshot_auxiliary_assignments(config: dict) -> dict:
    """Resolve native task slots against the supplied profile only."""
    from copy import deepcopy
    import agent.auxiliary_task_config as tasks
    from hermes_cli.web_server_config import _aux_task_slots

    resolve = tasks._get_auxiliary_task_config
    scope = getattr(tasks, "session_auxiliary_scope", None)
    if scope is None:
        # The serving host takes the explicit snapshot as a resolver argument.
        return deepcopy({task: resolve(task, _config=config) for task in _aux_task_slots()})
    with scope(config.get("auxiliary", {})):
        return deepcopy({task: resolve(task) for task in _aux_task_slots()})


def session_model_lock(config: dict, organization_id: str) -> dict | None:
    """Snapshot the configured assignment without consulting ambient credentials."""
    model = config.get('model') or {}
    model = model if isinstance(model, dict) else {}
    provider = model.get('provider')
    if provider == 'semantier-cloud':
        if model.get('organization_id') != organization_id or not model.get('account_id') or not model.get('default'):
            raise PermissionError('workspace model account mismatch')
        binding = {k: model.get(k) for k in ('key_env', 'base_url', 'account_id', 'organization_id', 'capability_revision')}
        return {'provider': provider, 'model': model.get('default') or '',
                'model_options': {'semantier_cloud': binding, 'semantier_auxiliary': _snapshot_auxiliary_assignments(config)},
                'route_source': 'raw_request', 'confirmed': True}
    if provider not in (None, '', 'auto') and model.get('default'):
        return {'provider': provider, 'model': model['default'], 'model_options': {},
                'route_source': 'raw_request', 'confirmed': True}
    return None


def validate_assignment(body, profile, tasks):
    if (not isinstance(body, dict) or set(body)-{'scope','provider','model','task','account_id','revision','only_if_unconfigured'}
            or body.get('scope') not in {'main','auxiliary'} or body.get('provider')!='semantier-cloud'
            or body.get('model')!=profile['id'] or body.get('account_id')!=profile['account_id']):
        raise HTTPException(422,'scoped Cloud assignment required')
    if ('only_if_unconfigured' in body and type(body['only_if_unconfigured']) is not bool
            or body.get('only_if_unconfigured') and body['scope'] != 'main'):
        raise HTTPException(422,'automatic default precondition requires a main-model boolean')
    if body.get('revision')!=profile['revision']:
        raise HTTPException(409,'cloud_profile_revision_changed; refresh before saving')
    task=body.get('task','')
    if body['scope']=='main' and task or body['scope']=='auxiliary' and task not in tasks:
        raise HTTPException(422,'supported auxiliary purpose required')
    required={'vision':'vision',CONTEXTGRAPH_AUXILIARY_TASK:'structured_output'}.get(task)
    if required and profile['capabilities'].get(required) is not True:
        raise HTTPException(422,'unsupported or unknown capability: '+required)
    if profile['protocol'] not in {'chat','chat_completions','openai_chat_completions'}:
        raise HTTPException(422,'unsupported Cloud protocol')
    if not profile.get('context_window') or not profile.get('max_output_tokens'):
        raise HTTPException(422,'Cloud context/output limits unknown')
    return body['scope'],task


def apply_assignment(profile, *, scope, task, base_url, key_env, organization_id=''):
    from hermes_cli.web_server_config import _apply_model_assignment_sync
    return _apply_model_assignment_sync(scope,'semantier-cloud',profile['id'],task,'',
        cloud_profile=profile, cloud_connection={'base_url':base_url,'key_env':key_env,
            'organization_id':organization_id,'account_id':profile['account_id']})


def supported_tasks():
    # These production seams carry the authenticated task/account binding. Native CLI-only
    # slots remain available to explicit custom providers, but are not Cloud assignments.
    return ('compression','title_generation','vision',CONTEXTGRAPH_AUXILIARY_TASK)


def assignment_projection(config, organization_id):
    def project(value, *, main=False):
        if (not isinstance(value,dict) or value.get('organization_id')!=organization_id
                or (main and value.get('provider')!='semantier-cloud')):
            return None
        return {'model':value.get('default',value.get('model','')), 'account_id':value.get('account_id'),
            'revision':value.get('capability_revision'), 'provider':'semantier-cloud'}
    aux=config.get('auxiliary') or {}
    return {'main':project(config.get('model'),main=True), 'auxiliary':{task:project(value) for task,value in aux.items()}}


def _expected_workspace(ctx, body):
    """A captured-client precondition never replaces authenticated Runtime authority."""
    if not isinstance(body, dict):
        raise HTTPException(422, 'model configuration object required')
    if 'expected_scope' not in body:
        return body
    expected = body['expected_scope']
    actual = {key: getattr(ctx, key, None) for key in ('user_id', 'workspace_id', 'organization_id')}
    if not isinstance(expected, dict) or set(expected) != set(actual) or expected != actual:
        raise HTTPException(409, 'Workspace identity changed; reconnect before selecting a model')
    return {key: value for key, value in body.items() if key != 'expected_scope'}


async def prepare_assignment_credential(service, actor, profile, existing_secret):
    """Reuse or issue a Gateway credential for an entitled profile."""
    from datetime import datetime, timedelta, timezone

    scope = (
        actor.user_id, actor.organization_id, actor.workspace_id,
        profile['account_id'], profile['currency'],
    )
    if existing_secret:
        token = await service.store.token(existing_secret)
        if token and 'model:invoke' in token['permissions'] and (
            token['user_id'], token['organization_id'], token['workspace_id'],
            token.get('account_id'), token.get('currency'),
        ) == scope:
            return None
    user_id, organization_id, workspace_id, account_id, currency = scope
    return await service.store.issue(
        organization_id=organization_id, user_id=user_id, workspace_id=workspace_id,
        permissions=['model:invoke'], account_id=account_id, currency=currency,
        expires_at=datetime.now(timezone.utc) + timedelta(days=30),
    )


async def set_assignment(service, actor, ctx, body):
    body = _expected_workspace(ctx, body)
    import asyncio
    import os
    from agents.model_gateway.device_connections import origin
    from runtime_paths import bind_workspace_env
    if not isinstance(body,dict) or not isinstance(body.get('model'),str) or not body['model']:
        raise HTTPException(422,'Cloud model required')
    profile=await service.catalog(actor,body['model'],account_id=body.get('account_id'))
    session_id = None
    session_body = body.get('scope') == 'session'
    if session_body:
        if (set(body) - {'scope','provider','model','account_id','revision','session_key'}
                or not isinstance(body.get('session_key'),str) or not body['session_key'].strip()):
            raise HTTPException(422,'existing workspace session required')
        validation_body = {key:value for key,value in body.items() if key != 'session_key'}
        validation_body['scope'] = 'main'
        validate_assignment(validation_body,profile,supported_tasks())
        from agents.webapi.session_routes import _resolve_workspace_runtime_session_id
        session_id = await asyncio.to_thread(_resolve_workspace_runtime_session_id,ctx,body['session_key'])
        if not session_id:
            raise HTTPException(404,'Session not found')
        scope,task = 'main',''
    else:
        validation_body = body
        scope,task=validate_assignment(body,profile,supported_tasks())
    # This is the same server-owned origin used by the existing Cloud connection owner.
    try:
        base=origin(os.environ.get('SEMANTIER_CLOUD_PUBLIC_ORIGIN',''))+'/v1'
    except ValueError:
        raise HTTPException(503,'Cloud connection provisioning unavailable') from None
    def existing_secret():
        from hermes_cli.config import read_user_config_raw
        from agent.secret_scope import build_profile_secret_scope
        with bind_workspace_env(ctx.hermes_home):
            cfg=read_user_config_raw()
            record=cfg.get('model') if scope=='main' else (cfg.get('auxiliary') or {}).get(task)
            if not isinstance(record,dict) or record.get('organization_id')!=actor.organization_id or record.get('account_id')!=profile['account_id']:
                return (None,None)
            key=record.get('key_env','')
            return (build_profile_secret_scope(ctx.hermes_home).get(key),key) if key else (None,None)
    secret,existing_key_env=await asyncio.to_thread(existing_secret)
    issued = await prepare_assignment_credential(service, actor, profile, secret)
    async def revalidate():
        current = await service.catalog(actor, body['model'], account_id=profile['account_id'])
        validate_assignment(validation_body, current, supported_tasks())

    async def revoke(token_id):
        await service.store.revoke(actor.organization_id, actor.user_id, token_id)

    return await _commit_workspace_assignment(
        ctx, body, scope, task, session_id, actor.organization_id, profile, base,
        issued, existing_key_env, revoke, revalidate,
    )


def _open_assignment_session_db(ctx):
    from agents.webapi.session_routes import _workspace_session_db

    if workspace_session_mode() is SessionMode.LOCAL:
        return _workspace_session_db(ctx)
    from agents.sessiondb_dev_selector import open_workspace_session_db

    try:
        return open_workspace_session_db(ctx)
    except Exception:
        raise HTTPException(503, 'cloud_sessiondb_isolation_unqualified') from None


def _require_assignment_session(ctx, db, session_id):
    session = db.get_session(session_id)
    if not session or (workspace_session_mode() is not SessionMode.LOCAL and (
        session.get('user_id') != ctx.user_id or db.development_session_creation_pending(session_id)
    )):
        raise HTTPException(404, 'Session not found')


async def _commit_workspace_assignment(
    ctx, body, scope, task, session_id, organization_id, profile, base,
    issued, existing_key_env, revoke, revalidate=None,
):
    import asyncio
    from hashlib import sha256
    from runtime_paths import bind_workspace_env

    if issued is not None:
        secret = issued['secret']
        key_env = 'HERMES_CUSTOM_SEMANTIER_CLOUD_' + sha256(issued['token_id'].encode()).hexdigest()[:16].upper() + '_API_KEY'
    else:
        key_env = existing_key_env
    def persist():
        from agents.launcher import _workspace_bootstrap_lock
        from hermes_cli.config import _CONFIG_LOCK,require_readable_config_before_write,save_config,save_env_value_secure
        from hermes_cli.credential_lifecycle import remove_provider_env_credential
        from agents.webapi.system_skill_service import persist_runtime_config_to_workspace_db
        with _workspace_bootstrap_lock(ctx.hermes_home),bind_workspace_env(ctx.hermes_home),_CONFIG_LOCK:
            before=require_readable_config_before_write()
            if body.get('only_if_unconfigured'):
                model=before.get('model')
                default=model.get('default') if isinstance(model,dict) else model
                current_scope=(not isinstance(model,dict) or model.get('provider')!='semantier-cloud'
                               or model.get('organization_id')==organization_id)
                if isinstance(default,str) and default.strip() and current_scope:
                    return {'ok':True,'skipped':True,'reason':'main_default_already_configured'}
            try:
                if issued:save_env_value_secure(key_env,secret)
                if session_id:
                    db = _open_assignment_session_db(ctx)
                    try:
                        _require_assignment_session(ctx, db, session_id)
                        lock = db.get_session_model_config_value(session_id,'browser_model_lock',{}) or {}
                        options = dict(lock.get('model_options') or {})
                        options['semantier_cloud'] = {'key_env':key_env,'base_url':base,
                            'account_id':profile['account_id'],'organization_id':organization_id,
                            'capability_revision':profile['revision']}
                        options.setdefault('semantier_auxiliary',_snapshot_auxiliary_assignments(before))
                        # Persist protected credentials through their existing workspace owner;
                        # the main/auxiliary assignments are never changed by Composer.
                        persist_runtime_config_to_workspace_db(workspace_id=ctx.workspace_id,target_home=ctx.hermes_home)
                        db.update_session_runtime_lock(session_id,model=profile['id'],provider='semantier-cloud',
                            model_options=options,route_source='raw_request',confirmed=True)
                    finally:
                        db.close()
                    return {'ok':True,'session_key':body['session_key'],'model':profile['id']}
                result=apply_assignment(profile,scope=scope,task=task,base_url=base,key_env=key_env,organization_id=organization_id)
                persist_runtime_config_to_workspace_db(workspace_id=ctx.workspace_id,target_home=ctx.hermes_home)
                return result
            except Exception:
                save_config(before)
                if issued:remove_provider_env_credential(key_env)
                if session_id:
                    persist_runtime_config_to_workspace_db(workspace_id=ctx.workspace_id,target_home=ctx.hermes_home)
                raise
    try:
        if revalidate is not None:
            await revalidate()
        result=await asyncio.to_thread(persist)
    except Exception:
        if issued:
            await revoke(issued['token_id'])
        raise
    if result.get('skipped') and issued:
        await revoke(issued['token_id'])
    return result


def profile_cloud_runtime(context, model: str, cloud: dict) -> tuple[str, dict]:
    """Resolve a confirmed local profile selection after the caller checks admission."""
    from agent.semantier_gateway import session_cloud_route
    from gateway.run import _profile_runtime_scope

    if cloud["organization_id"] != context.organization_id:
        raise PermissionError("cloud assignment organization changed")
    with _profile_runtime_scope(context.hermes_home):
        route = session_cloud_route({"semantier_cloud": cloud}, model)
    if (not isinstance(route, dict) or route.get("_semantier_cloud_bound") is not True
            or route.get("model") != model or route.get("provider") != "custom"
            or route.get("_semantier_cloud_revision") != cloud["capability_revision"]
            or not route.get("api_key") or not route.get("base_url")
            or route["base_url"] != cloud["base_url"].rstrip("/")):
        raise PermissionError("governed cloud runtime unavailable")
    return model, dict(provider="custom", requested_provider="custom",
                       api_key=route["api_key"], base_url=route["base_url"], credential_pool=None,
                       account_id=cloud["account_id"], capability_revision=cloud["capability_revision"],
                       capabilities={})


def protected_workspace_inference_url():
    import os
    from urllib.parse import urlsplit

    base_url = os.environ.get('SEMANTIER_WORKSPACE_INFERENCE_URL', '')
    try:
        target = urlsplit(base_url)
        if (target.scheme != 'http' or not target.hostname or target.port is None
                or target.username or target.password or target.query or target.fragment or target.path):
            raise ValueError
    except ValueError:
        raise HTTPException(503, 'Protected Inference service is unavailable') from None
    return base_url


async def set_split_assignment(request, ctx, body):
    """Keep profile writes local and ask protected Inference for the scoped grant."""
    import asyncio

    import httpx

    from agent.secret_scope import build_profile_secret_scope
    from agents.auth_session import VT_BROWSER_SESSION_COOKIE, VT_SESSION_COOKIE
    from agents.model_gateway.auth import csrf
    from hermes_cli.config import read_user_config_raw
    from runtime_paths import bind_workspace_env

    csrf(request)
    body = _expected_workspace(ctx, body)
    scope, task, session_id = body.get('scope'), body.get('task', ''), None
    selection = dict(body)
    if scope == 'session':
        from agents.webapi.session_routes import _resolve_workspace_runtime_session_id

        if set(body) - {'scope', 'provider', 'model', 'account_id', 'revision', 'session_key'}:
            raise HTTPException(422, 'existing workspace session required')
        session_key = selection.pop('session_key', None)
        if not isinstance(session_key, str) or not session_key.strip():
            raise HTTPException(422, 'existing workspace session required')
        def resolve_session():
            from agents.webapi.session_routes import _scoped_pg_session_id

            if workspace_session_mode() is SessionMode.LOCAL:
                return _resolve_workspace_runtime_session_id(ctx, session_key)
            scoped_id = _scoped_pg_session_id(ctx, session_key)
            db = _open_assignment_session_db(ctx)
            try:
                _require_assignment_session(ctx, db, scoped_id)
                return scoped_id
            finally:
                db.close()

        session_id = await asyncio.to_thread(resolve_session)
        if not session_id:
            raise HTTPException(404, 'Session not found')
        selection['scope'], scope = 'main', 'main'
    if not isinstance(scope, str) or scope not in {'main', 'auxiliary'} or not isinstance(task, str):
        raise HTTPException(422, 'Cloud assignment scope required')

    def existing():
        with bind_workspace_env(ctx.hermes_home):
            config = read_user_config_raw()
            record = config.get('model') if scope == 'main' else (config.get('auxiliary') or {}).get(task)
            if not isinstance(record, dict) or record.get('account_id') != selection.get('account_id'):
                return None, None
            key = record.get('key_env')
            if not isinstance(key, str) or not key.startswith('HERMES_CUSTOM_SEMANTIER_CLOUD_'):
                return None, None
            secret = build_profile_secret_scope(ctx.hermes_home).get(key)
            return (key, secret) if isinstance(secret, str) and secret.startswith('smg_') else (None, None)

    existing_key, existing_secret = await asyncio.to_thread(existing)
    base_url = protected_workspace_inference_url()
    headers = {'Origin': base_url, 'X-Semantier-CSRF': '1'}
    asserted_org = request.headers.get('x-semantier-organization-id')
    if asserted_org is not None:
        headers['X-Semantier-Organization-Id'] = asserted_org
    cookies = {name: request.cookies[name] for name in (VT_SESSION_COOKIE, VT_BROWSER_SESSION_COOKIE)
               if name in request.cookies}
    selection['expected_scope'] = {name: getattr(ctx, name)
                                   for name in ('user_id', 'organization_id', 'workspace_id')}
    path = '/api/internal/model-assignment'

    async with httpx.AsyncClient(base_url=base_url, headers=headers, cookies=cookies,
                                 follow_redirects=False, trust_env=False, timeout=12.0) as client:
        try:
            response = await client.post(path, json={'selection': selection, 'existing_secret': existing_secret})
        except httpx.RequestError:
            raise HTTPException(503, 'Protected assignment service is unavailable') from None
        if response.status_code not in (200, 401, 403, 404, 409, 413, 422, 429, 503):
            raise HTTPException(503, 'Protected assignment service is unavailable')
        try:
            receipt = response.json()
        except ValueError:
            raise HTTPException(503, 'Protected assignment response is invalid') from None
        if not isinstance(receipt, dict):
            raise HTTPException(503, 'Protected assignment response is invalid')
        if response.status_code != 200:
            raise HTTPException(response.status_code, receipt.get('detail', 'Assignment failed'))

        async def revoke(token_id):
            result = await client.delete(f'{path}/{token_id}')
            if result.status_code not in (200, 404):
                raise HTTPException(503, 'Assignment credential cleanup is unavailable')

        return await _commit_workspace_assignment(
            ctx, body, scope, task, session_id, receipt['organization_id'], receipt['profile'],
            receipt['base_url'], receipt['issued'], existing_key, revoke,
        )

def _byok_discovery_connection(ctx, provider):
    """Resolve only native credentials belonging to this authenticated workspace."""
    if provider not in {'alibaba', 'openai', 'custom', 'litellm'}:
        raise HTTPException(422, 'Live discovery is not supported for this provider')
    from contextlib import ExitStack
    from urllib.parse import urlsplit
    from runtime_paths import bind_workspace_env
    from agents.launcher import _workspace_bootstrap_lock
    from hermes_cli.config import _CONFIG_LOCK, read_user_config_raw
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from agent.secret_scope import (build_profile_secret_scope, set_secret_scope,
        reset_secret_scope, set_multiplex_context, reset_multiplex_context, get_secret)
    with _workspace_bootstrap_lock(ctx.hermes_home), bind_workspace_env(ctx.hermes_home), _CONFIG_LOCK:
        with ExitStack() as stack:
            token = set_secret_scope(build_profile_secret_scope(ctx.hermes_home), profile_home=str(ctx.hermes_home))
            stack.callback(reset_secret_scope, token)
            token = set_multiplex_context(True)
            stack.callback(reset_multiplex_context, token)
            config = read_user_config_raw()
            connection = (config.get('providers') or {}).get(provider) or {}
            if not isinstance(connection, dict) or not connection:
                raise HTTPException(422, 'Configure this provider in this workspace before discovering models')
            key_env = connection.get('key_env') or ''
            if not isinstance(key_env, str) or key_env.startswith(('SEMANTIER_', 'LITELLM_', 'HERMES_CUSTOM_SEMANTIER_CLOUD_')):
                raise HTTPException(422, f'{"Qwen" if provider == "alibaba" else "OpenAI"} discovery requires a user-owned provider credential')
            # Native credential resolution now runs under a fail-closed profile scope.
            credentials = resolve_api_key_provider_credentials(provider) if provider == 'alibaba' else {}
            key = get_secret(key_env) if key_env else credentials.get('api_key')
            base = str(connection.get('base_url') or credentials.get('base_url') or '').rstrip('/')
            if not key or str(key).startswith('smg_'):
                raise HTTPException(422, f'Save a {"Qwen" if provider == "alibaba" else "OpenAI"} API key for this workspace before discovering models')
            parsed = urlsplit(base)
            if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise HTTPException(422, 'Save a valid HTTPS provider Base URL before discovering models')
    return key, base, connection


def _query_byok_models(provider, key, base):
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlsplit, urlunsplit
    from time import monotonic
    from hermes_cli.models import _get_json
    parsed = urlsplit(base)
    # No profile mutation or global environment binding across network IO.
    try:
        headers = {'Authorization': 'Bearer ' + key}
        dashscope = provider == 'alibaba' and (parsed.hostname in {'dashscope.aliyuncs.com', 'dashscope-intl.aliyuncs.com', 'dashscope-us.aliyuncs.com'}
                     or parsed.hostname.endswith('.maas.aliyuncs.com'))
        if dashscope and parsed.path.rstrip('/') in {'/compatible-mode/v1', '/api/v1'}:
            # Alibaba's documented native catalog is paginated and uses output.models[].model,
            # not the OpenAI data[].id shape. Keep the configured authority/region unchanged.
            # https://help.aliyun.com/zh/model-studio/list-models
            endpoint = urlunsplit((parsed.scheme, parsed.netloc, '/api/v1/models', '', ''))
            models = []
            total = None
            deadline = monotonic() + 8
            for page in range(1, 11):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                payload = _get_json(f'{endpoint}?page_no={page}&page_size=100',
                                    timeout=min(5, remaining), headers=headers)
                output = payload.get('output') if isinstance(payload, dict) else None
                if (not isinstance(output, dict) or payload.get('success') is not True
                        or type(output.get('total')) is not int or output['total'] < 0
                        or output.get('page_no') != page or not isinstance(output.get('models'), list)
                        or any(not isinstance(row, dict) or not isinstance(row.get('model'), str)
                               or not row['model'].strip() for row in output['models'])):
                    raise ValueError()
                if total is not None and total != output['total']:
                    raise ValueError()
                total = output['total']
                models.extend(row['model'].strip() for row in output['models'])
                if len(models) > total or not output['models'] and len(models) < total:
                    raise ValueError()
                if len(models) == total:
                    return {'models': [{'id': model} for model in dict.fromkeys(models)], 'source': 'provider'}
            raise ValueError()  # Never advertise a truncated inventory as successful discovery.
        payload = _get_json(base + '/models', timeout=5, headers=headers)
    except HTTPError as error:
        if error.code in (401, 403):
            raise HTTPException(422, f'{"Qwen" if provider == "alibaba" else "OpenAI"} rejected the saved credentials; check the API key and Base URL') from None
        raise HTTPException(503, f'{"Qwen" if provider == "alibaba" else "OpenAI"} model discovery is unavailable; saved settings are unchanged') from None
    except (URLError, TimeoutError, OSError):
        raise HTTPException(503, f'{"Qwen" if provider == "alibaba" else "OpenAI"} model discovery is unavailable; saved settings are unchanged') from None
    except ValueError:
        raise HTTPException(502, f'{"Qwen" if provider == "alibaba" else "OpenAI"} returned an invalid model catalog; saved settings are unchanged') from None
    if (not isinstance(payload, dict) or not isinstance(payload.get('data'), list)
            or any(payload.get(k) for k in ('has_more', 'next', 'next_page'))
            or isinstance(payload.get('links'), dict) and payload['links'].get('next')
            or any(not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id'].strip()
                   for row in payload.get('data', []))):
        raise HTTPException(502, f'{"Qwen" if provider == "alibaba" else "OpenAI"} returned an incomplete model catalog; saved settings are unchanged')
    return {'models': [{'id': model} for model in dict.fromkeys(row['id'].strip() for row in payload['data'])], 'source': 'provider'}


async def available_byok_models(ctx, provider):
    """Query a provider with native scoped credentials; never infer entitlement."""
    import asyncio
    def discover():
        key, base, _ = _byok_discovery_connection(ctx, provider)
        return _query_byok_models(provider, key, base)
    return await asyncio.to_thread(discover)


async def configured_byok_model_options(ctx, *, refresh=False):
    """Query-only Desktop projection; reuse native source-bound discovery snapshots."""
    import asyncio
    def discover():
        from concurrent.futures import ThreadPoolExecutor
        from hermes_cli.desktop_model_discovery import read_provider_snapshot
        def provider_row(item):
            provider, name = item
            try:
                key, base, connection = _byok_discovery_connection(ctx, provider)
            except HTTPException as error:
                if error.status_code == 422:
                    return None
                raise
            snapshot = read_provider_snapshot(provider=provider, base_url=base, api_key=key,
                source_scope='workspace:' + str(ctx.workspace_id), refresh=refresh,
                adapter='workspace-byok', cache_path=ctx.hermes_home / 'provider_models_cache.json',
                query=lambda: [r['id'] for r in _query_byok_models(provider, key, base)['models']])
            return {'slug': provider, 'name': name, 'authenticated': snapshot.models is not None,
                'models': snapshot.models or [], 'discovery_state': snapshot.state,
                'discovery_source_id': snapshot.source_id, 'discovery_fetched_at': snapshot.fetched_at,
                'total_models': len(snapshot.models or []),
                'unavailable_models': connection.get('unavailable_models') or []}
        # Each supplier has its own bounded query; don't sum their deadlines across the BFF.
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(provider_row, [('alibaba', 'Qwen Cloud / DashScope'),
                ('openai', 'OpenAI'), ('custom', 'OpenAI-compatible'), ('litellm', 'LiteLLM')]))
        return {'providers': [row for row in rows if row is not None], 'discovery_contract': 'provider-query-v1'}
    return await asyncio.to_thread(discover)



def _main_approval_configuration(ctx, mode):
    from agents.launcher import _workspace_bootstrap_lock
    from agents.webapi.system_skill_service import persist_runtime_config_to_workspace_db
    from hermes_cli.approval_mode import VALID_APPROVAL_MODES, run_approval_mode_command
    from hermes_cli.config import _CONFIG_LOCK, require_readable_config_before_write, save_config
    from runtime_paths import bind_workspace_env

    if mode is not None and mode not in VALID_APPROVAL_MODES:
        raise HTTPException(422, 'Use a native Main approval mode')

    with _workspace_bootstrap_lock(ctx.hermes_home), bind_workspace_env(ctx.hermes_home), _CONFIG_LOCK:
        if mode is None:
            import os

            result = run_approval_mode_command(None)
            payload = {'ok': result.ok, 'mode': result.mode}
            if (os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1"
                    and os.environ.get("SEMANTIER_TRUSTED_INFERENCE_SPLIT") == "1"):
                from hermes_cli.commands import resolve_command

                goal = resolve_command("goal")
                if goal is not None:
                    payload['native_goal'] = {'command': f'/{goal.name}', 'description': goal.description}
            return payload
        before = require_readable_config_before_write()
        result = run_approval_mode_command(mode)
        if not result.ok:
            return {'ok': False, 'mode': result.mode}
        try:
            persist_runtime_config_to_workspace_db(workspace_id=ctx.workspace_id, target_home=ctx.hermes_home)
        except Exception:
            save_config(before)
            raise
        return {'ok': True, 'mode': result.mode}


async def patch_configuration(ctx, body):
    """Serialize hosted non-Cloud configuration with the existing assignment owner."""
    import asyncio
    import copy
    from agents.launcher import _workspace_bootstrap_lock
    from runtime_paths import bind_workspace_env

    body = _expected_workspace(ctx, body)
    if set(body) == {'main_approval_mode'}:
        return await asyncio.to_thread(_main_approval_configuration, ctx, body['main_approval_mode'])
    if not isinstance(body,dict) or set(body)-{'config','env'} or not all(isinstance(body.get(k,{}),dict) for k in ('config','env')):
        raise HTTPException(422,'configuration and environment objects required')
    patch=copy.deepcopy(body.get('config') or {})
    if 'approvals' in patch:
        approvals = patch['approvals']
        if not isinstance(approvals, dict) or 'mode' in approvals:
            raise HTTPException(422, 'Use the native Main approval command')
    environment=body.get('env') or {}
    def forbidden_reference(value):
        if isinstance(value,str):return '${' in value and '}' in value
        if isinstance(value,list):return any(forbidden_reference(v) for v in value)
        if not isinstance(value,dict):return False
        for key,item in value.items():
            if key in {'__proto__','constructor','prototype'}:return True
            if key in {'account_id','organization_id','capability_revision','credential_user_id'}:return True
            if key in {'key_env','api_key_env','credential_ref'} and str(item or '').startswith(('SEMANTIER_','LITELLM_','HERMES_CUSTOM_SEMANTIER_CLOUD_')):return True
            if key in {'api_key','token'} and str(item or '').startswith('smg_'):return True
            if forbidden_reference(item):return True
        return False
    if forbidden_reference(patch) or 'semantier_gateway' in patch or (isinstance(patch.get('providers'),dict) and 'semantier-cloud' in patch['providers']):
        raise HTTPException(422,'use the validated Cloud model selector')
    import re
    if any(not isinstance(key,str) or not re.fullmatch('[A-Z][A-Z0-9_]*',key) or re.match(r'^(SEMANTIER_|LITELLM_|HERMES_CUSTOM_SEMANTIER_CLOUD_|HERMES_INFERENCE_|HERMES_DEFAULT_MODEL$|HERMES_MODEL$|API_AUTH_KEY$|DATABASE_URL$|SESSION_SECRET$)',key) for key in environment):
        raise HTTPException(422,'infrastructure and managed credentials are server-owned')
    if forbidden_reference(environment):
        raise HTTPException(422,'SecretRef templates must use the credential owner')
    if any(value is not None and not isinstance(value,str) for value in environment.values()):
        raise HTTPException(422,'environment values must be strings or null')

    def persist():
        from contextlib import ExitStack
        from hermes_cli.config import (_CONFIG_LOCK,require_readable_config_before_write,save_config,
            save_env_value_secure,load_env,_deep_merge)
        from hermes_cli.credential_lifecycle import remove_provider_env_credential
        from hermes_cli.web_server_config import _apply_model_assignment_sync,_redact_managed_config
        from agents.webapi.system_skill_service import persist_runtime_config_to_workspace_db
        from agent.secret_scope import set_secret_scope,reset_secret_scope,build_profile_secret_scope,set_multiplex_context,reset_multiplex_context
        with _workspace_bootstrap_lock(ctx.hermes_home),bind_workspace_env(ctx.hermes_home),_CONFIG_LOCK,ExitStack() as scopes:
            scope=set_secret_scope(build_profile_secret_scope(ctx.hermes_home),profile_home=str(ctx.hermes_home))
            scopes.callback(reset_secret_scope,scope)
            multiplex=set_multiplex_context(True)
            scopes.callback(reset_multiplex_context,multiplex)
            before=require_readable_config_before_write()
            before_env=load_env()
            if 'model' in patch and not isinstance(patch['model'],dict):
                raise HTTPException(422,'use the validated model selector')
            if 'auxiliary' in patch and not isinstance(patch['auxiliary'],dict):
                raise HTTPException(422,'purpose configuration must be an object')
            model=patch.pop('model',None)
            if model is not None and (not isinstance(model,dict) or model.get('provider') in (None,'','auto','semantier-cloud','semantier_gateway') or not model.get('default')):
                raise HTTPException(422,'use the validated Cloud selector or declare an explicit custom provider/model')
            if 'providers' in patch and not isinstance(patch['providers'],dict):
                raise HTTPException(422,'provider connections must be changed individually')
            routing={'provider','model','base_url','api_key','key_env','api_key_env','execution_transport'}
            for task,slot in (patch.get('auxiliary') or {}).items():
                old=(before.get('auxiliary') or {}).get(task) or {}
                if (old.get('account_id') or str(old.get('key_env') or '').startswith('HERMES_CUSTOM_SEMANTIER_CLOUD_')) and (not isinstance(slot,dict) or routing & set(slot)):
                    raise HTTPException(422,'use the validated Cloud purpose selector')
                if isinstance(slot,dict) and slot.get('provider') in {'semantier-cloud','semantier_gateway'}:
                    raise HTTPException(422,'use the validated Cloud purpose selector')
            try:
                for key,value in environment.items():
                    if value in (None,''):remove_provider_env_credential(key)
                    else:save_env_value_secure(key,value)
                current=copy.deepcopy(require_readable_config_before_write())
                for key,value in list(patch.items()):
                    if value is None:
                        current.pop(key,None);patch.pop(key)
                save_config(_deep_merge(current,patch))
                if model is not None:
                    key=model.get('api_key') or ''
                    if model.get('key_env'):
                        key=load_env().get(model['key_env'],'')
                    if forbidden_reference(key) or str(key).startswith('smg_'):
                        raise HTTPException(422,'Cloud credentials require the validated selector')
                    from agent.semantier_gateway import is_gateway_route
                    if is_gateway_route(str(model.get('base_url') or '')):
                        raise HTTPException(422,'Cloud connections require the validated selector')
                    _apply_model_assignment_sync('main',model['provider'],model['default'],'',model.get('base_url') or '',key)
                    custom_config=require_readable_config_before_write()
                    for field in ('api_mode','context_length','transport'):
                        if field in model:custom_config['model'][field]=model[field]
                    save_config(custom_config)
                persist_runtime_config_to_workspace_db(workspace_id=ctx.workspace_id,target_home=ctx.hermes_home)
                return {'ok':True,'message':'Configuration saved','payload':_redact_managed_config(require_readable_config_before_write())}
            except Exception:
                save_config(before)
                for key in set(load_env())-set(before_env):remove_provider_env_credential(key)
                for key,value in before_env.items():save_env_value_secure(key,value)
                raise
    return await asyncio.to_thread(persist)


def task_provider_configuration(ctx, body=None):
    """Expose only the already-qualified task route; never rewrite general model schemas."""
    import json
    from datetime import datetime,timezone
    from agents.auth_db_postgres import connection, lock_workspace_config
    from agents.task_service import validate_task_model
    from agents import gateway_identity
    current=gateway_identity.get_user_organization_context(ctx.user_id)
    if (not current or (gateway_identity.get_user_record(ctx.user_id) or {}).get('workspace_id')!=ctx.workspace_id or current.get('organization_id')!=ctx.organization_id
            or current.get('membership_status')!='active'):
        raise HTTPException(403,'Current workspace membership required')
    if body is not None:
        if current.get('member_role') not in ('owner','admin'):
            raise HTTPException(403,'Workspace administrator required')
        if (not isinstance(body,dict) or set(body)!={'expected_revision','route'}
                or type(body['expected_revision']) is not int):
            raise ValueError('expected_revision and existing task route required')
        validate_task_model(body['route'])
    with connection() as c:
        if body is not None:
            lock_workspace_config(c, ctx.workspace_id, shared=False)
            c.execute("INSERT INTO semantier_identity.workspace_configs(workspace_id,config_json,updated_at) VALUES(%s,'{}',now()) ON CONFLICT(workspace_id) DO NOTHING",(ctx.workspace_id,))
        # Existing row lock serializes task configuration against concurrent core config writes.
        row=c.execute('SELECT config_json FROM semantier_identity.workspace_configs WHERE workspace_id=%s FOR UPDATE',(ctx.workspace_id,)).fetchone()
        config=json.loads(row['config_json']) if row else {}
        revision=config.get('task_model_revision',0)
        if body is not None:
            if revision!=body['expected_revision']:raise HTTPException(409,'Configuration changed; refresh before saving')
            if not row:raise HTTPException(409,'Workspace configuration unavailable; refresh')
            config['task_model']=body['route'];config['task_model_revision']=revision+1
            c.execute('UPDATE semantier_identity.workspace_configs SET config_json=%s,updated_at=%s WHERE workspace_id=%s',
                (json.dumps(config),datetime.now(timezone.utc),ctx.workspace_id))
            revision+=1
    route=config.get('task_model')
    # Unknown or invalid configuration is not silently adopted or discovered.
    valid=True
    try:validate_task_model(route)
    except ValueError:valid=False
    return {'source':'core_workspace_configuration','revision':revision,
        'route':route if valid else None,'configured':valid,'availability':'UNVERIFIED',
        'verified_execution':False,'discovery':'NOT_REQUESTED',
        'execution_contract':'keyless_loopback_task_route',
        'provider_label':'Custom' if valid else 'Unavailable',
        'cloud_provider_label':'Semantier Model Provider'}


async def standalone_cloud_catalog(ctx):
    """Read the explicitly selected standalone profile's governed Cloud catalog."""
    import asyncio
    from contextlib import ExitStack
    from runtime_paths import bind_workspace_env
    from agents.launcher import _workspace_bootstrap_lock
    from hermes_cli.config import _CONFIG_LOCK, read_user_config_raw
    from agent.secret_scope import (build_profile_secret_scope, set_secret_scope,
        reset_secret_scope, set_multiplex_context, reset_multiplex_context)
    from agent.semantier_gateway import gateway_settings, cloud_catalog
    from hermes_cli.cloud_device_client import CloudConnectionError

    def discover():
        with _workspace_bootstrap_lock(ctx.hermes_home), bind_workspace_env(ctx.hermes_home), _CONFIG_LOCK, ExitStack() as scopes:
            token = set_secret_scope(build_profile_secret_scope(ctx.hermes_home), profile_home=str(ctx.hermes_home))
            scopes.callback(reset_secret_scope, token)
            token = set_multiplex_context(True)
            scopes.callback(reset_multiplex_context, token)
            config = read_user_config_raw()
            model = config.get('model') or {}
            if (not isinstance(model, dict) or model.get('provider') != 'semantier-cloud'
                    or model.get('organization_id') != ctx.organization_id or not model.get('account_id')):
                raise HTTPException(503, 'selected_cloud_connection_unavailable')
            try:
                settings = gateway_settings()
                if settings is None:
                    raise ValueError('missing selected profile credential')
                payload = cloud_catalog(settings=settings)
            except (CloudConnectionError, ValueError):
                raise HTTPException(503, 'cloud_metadata_unavailable') from None
            if (payload.get('organization_id') != ctx.organization_id
                    or any(row.get('account_id') != model['account_id'] for row in payload['data'])):
                raise HTTPException(403, 'cloud_catalog_scope_mismatch')
            return {**payload, 'assignments': assignment_projection(config, ctx.organization_id),
                    'source': 'configured_standalone_cloud', 'supported_purposes': supported_tasks()}
    return await asyncio.to_thread(discover)
