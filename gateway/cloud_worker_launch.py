"""Resolve a Desktop Cloud worker's model policy in its owning profile."""

from dataclasses import asdict, replace
import json
from pathlib import Path


def resolve_cloud_worker_launch(frame):
    from agent.semantier_gateway import cloud_model_profile, gateway_settings
    from gateway.session_policy import build_policy
    from hermes_cli.config import load_config_readonly
    from hermes_constants import get_hermes_home

    selected = frame['policy']
    if Path(frame['home']).resolve() != get_hermes_home().resolve():
        raise PermissionError('cloud_worker_profile_changed')
    config = load_config_readonly()
    connection = (config.get('providers') or {}).get('semantier-cloud') or {}
    base = selected['origin'] + '/v1'
    if not connection.get('credential_ref') or connection.get('base_url', '').rstrip('/') != base:
        raise PermissionError('cloud_worker_device_connection_required')

    settings = gateway_settings(allow_unselected=True)
    if settings is None or settings.base_url != base:
        raise PermissionError('cloud_worker_device_connection_required')
    profile = cloud_model_profile(selected['model'], settings=settings)
    if (profile.get('account_id') != selected['account_id'] or profile.get('revision') != selected['revision']
            or profile.get('protocol') not in {'chat', 'chat_completions', 'openai_chat_completions'}):
        raise PermissionError('cloud_worker_model_selection_changed')

    config = {key: value for key, value in config.items() if key not in {'fallback_model', 'fallback_providers'}}
    policy = build_policy({
        'source': 'gui', 'model': selected['model'], 'provider': 'custom', 'base_url': base,
        'cwd': selected['cwd'], 'safe_mode': frame['safe_mode'], 'ignore_user_config': frame['ignore_user_config'],
    }, config)
    frozen = policy.config(secrets=False)
    frozen['model']['api_mode'] = 'chat_completions'
    return {
        **frame, 'policy': asdict(replace(policy, config_json=json.dumps(frozen))),
        'api_key': settings.api_key, 'cloud_revision': selected['revision'],
    }
