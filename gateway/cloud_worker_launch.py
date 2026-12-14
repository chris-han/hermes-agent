"""Resolve a Desktop Cloud worker's model policy in its owning profile."""

from dataclasses import asdict, replace
import json
from pathlib import Path


_PROFILE_REFUSALS = frozenset({
    'profile_changed', 'device_connection_required', 'model_selection_changed',
    'catalog_unavailable', 'profile_timeout',
})


class CloudWorkerProfileRefusal(PermissionError):
    """A fixed recovery category safe to relay to Desktop."""

    def __init__(self, category):
        self.category = category if isinstance(category, str) and category in _PROFILE_REFUSALS else None
        super().__init__('cloud_worker_profile_unavailable')


def resolve_cloud_worker_launch(frame):
    from agent.semantier_gateway import cloud_model_profile, gateway_settings
    from gateway.session_policy import build_policy
    from hermes_cli.config import load_config_readonly
    from hermes_constants import get_hermes_home

    selected = frame['policy']
    if Path(frame['home']).resolve() != get_hermes_home().resolve():
        raise CloudWorkerProfileRefusal('profile_changed')
    config = load_config_readonly()
    connection = (config.get('providers') or {}).get('semantier-cloud') or {}
    base = selected['origin'] + '/v1'
    if not connection.get('credential_ref') or connection.get('base_url', '').rstrip('/') != base:
        raise CloudWorkerProfileRefusal('device_connection_required')

    settings = gateway_settings(allow_unselected=True)
    if settings is None or settings.base_url != base:
        raise CloudWorkerProfileRefusal('device_connection_required')
    profile = cloud_model_profile(selected['model'], settings=settings)
    if (profile.get('account_id') != selected['account_id'] or profile.get('revision') != selected['revision']
            or profile.get('protocol') not in {'chat', 'chat_completions', 'openai_chat_completions'}):
        raise CloudWorkerProfileRefusal('model_selection_changed')

    config = {key: value for key, value in config.items() if key not in {'fallback_model', 'fallback_providers'}}
    # The worker receives the admitted device key separately from its frozen policy.
    policy = build_policy({
        'source': 'gui', 'model': selected['model'], 'provider': 'custom', 'base_url': base,
        'cwd': selected['cwd'], 'safe_mode': frame['safe_mode'], 'ignore_user_config': frame['ignore_user_config'],
    }, config, private_secrets={})
    frozen = policy.config(secrets=False)
    frozen['model']['api_mode'] = 'chat_completions'
    return {
        **frame, 'policy': asdict(replace(policy, config_json=json.dumps(frozen))),
        'api_key': settings.api_key, 'cloud_revision': selected['revision'],
    }


def prepare_cloud_worker_launch(frame):
    """Resolve profile policy before the fresh worker imports any live config."""
    import subprocess
    import sys

    from agent.managed_worker import encode_frame

    request = {name: frame[name] for name in ("home", "policy", "safe_mode", "ignore_user_config")}
    try:
        result = subprocess.run(
            [sys.executable, "-P", "-u", "-m", "gateway.cloud_worker_launch"],
            input=encode_frame(request), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False,
        )
    except subprocess.TimeoutExpired:
        raise CloudWorkerProfileRefusal('profile_timeout') from None
    if result.returncode:
        raise PermissionError("cloud_worker_profile_unavailable")
    prepared = json.loads(result.stdout)
    if isinstance(prepared, dict) and set(prepared) == {'refusal'}:
        raise CloudWorkerProfileRefusal(prepared['refusal'])
    if not isinstance(prepared, dict) or set(prepared) != {"policy", "api_key", "cloud_revision"}:
        raise ValueError("invalid_cloud_worker_launch")
    return {**frame, **prepared}


def _main():
    from contextlib import redirect_stdout
    import sys

    from agent.managed_worker import encode_frame, read_frame

    request = read_frame(sys.stdin.buffer)
    with redirect_stdout(sys.stderr):
        from hermes_cli.cloud_device_client import CloudConnectionError, CloudCredentialError

        try:
            prepared = resolve_cloud_worker_launch(request)
            reply = {name: prepared[name] for name in ("policy", "api_key", "cloud_revision")}
        except CloudWorkerProfileRefusal as exc:
            reply = {'refusal': exc.category}
        except CloudCredentialError:
            reply = {'refusal': 'device_connection_required'}
        except CloudConnectionError:
            reply = {'refusal': 'catalog_unavailable'}
    sys.stdout.buffer.write(encode_frame(reply))


if __name__ == "__main__":
    _main()
