"""A managed worker's turn carries its author so memory providers attribute it like the owner path."""
import json
import os
from types import SimpleNamespace

import pytest


def _policy(tmp_path):
    from gateway.session_local import _bypass_policy
    return _bypass_policy({'cwd': str(tmp_path), 'model': 'safe-fixture', 'provider': 'custom',
                           'base_url': 'http://127.0.0.1:9/v1', 'ignore_user_config': True}, private_secrets={})


def test_bootstrap_frame_carries_the_admitted_author(tmp_path, monkeypatch):
    from gateway import session_managed_worker as smw
    from agent.managed_worker import validate_bootstrap

    monkeypatch.setattr('gateway.session_policy.launch_key', lambda authority, policy: None)
    live = SimpleNamespace(source=SimpleNamespace(user_id='u', chat_id='c'), route='route')
    authority = SimpleNamespace(sessions={'sid': live}, runner=None, profile_id=str(tmp_path))
    ref = SimpleNamespace(session_id='sid')
    scope = {'profile_id': str(tmp_path), 'session_id': 'sid', 'execution_id': 'x', 'generation': 1,
             'pid': os.getpid(), 'birth': 0, 'secret': 's', 'epoch': 1}
    author = {'id': 'bot-7', 'name': 'Seven', 'is_bot': True}
    row = {'payload': {'text': 'hi', 'local_automation_v1': {'turn_author': author}}}
    frame = smw._bootstrap(authority, ref, row, _policy(tmp_path), scope)
    assert frame['turn_author'] == author
    wire = json.loads(json.dumps(frame))
    assert validate_bootstrap(wire) is wire
    cloud = {**wire, 'sessiondb_transport': 'cloud-owner', 'request_identity': 'test-local-turn', 'policy': {
        'origin': 'https://cloud.example', 'model': 'selected', 'revision': 'revision',
        'account_id': 'payer', 'cwd': str(tmp_path),
    }, 'scope': {
        'session_id': 'workspace:session', 'execution_id': 'cloud:' + 'a' * 32,
        'generation': 0, 'epoch': 1, 'pid': os.getpid(),
    }}
    assert validate_bootstrap(cloud) is cloud
    for origin in ('http://127.0.0.1:8901', 'http://[::1]:8901', 'http://localhost:8901'):
        local_cloud = {**cloud, 'policy': {**cloud['policy'], 'origin': origin}}
        assert validate_bootstrap(local_cloud) is local_cloud
    for origin in ('http://cloud.example', 'http://127.0.0.1.evil.example',
                   'http://localhost:65536', 'http://user@localhost', 'http://localhost/v1'):
        with pytest.raises(ValueError, match='invalid_cloud_worker_policy'):
            validate_bootstrap({**cloud, 'policy': {**cloud['policy'], 'origin': origin}})
    with pytest.raises(ValueError):
        validate_bootstrap({**cloud, 'scope': {**cloud['scope'], 'secret': 'not-for-worker'}})
    plain = smw._bootstrap(authority, ref, {'payload': {'text': 'hi'}}, _policy(tmp_path), scope)
    assert plain['turn_author'] is None
    assert validate_bootstrap(json.loads(json.dumps(plain)))['turn_author'] is None
    for bad in ('bot-7', {}, {'is_bot': True}):
        with pytest.raises(ValueError):
            validate_bootstrap({**wire, 'turn_author': bad})


def test_worker_turn_passes_the_author_to_run_conversation():
    from gateway.session_kanban import run_worker_turns

    seen = []
    agent = SimpleNamespace(run_conversation=lambda text, **kw: seen.append((text, kw)) or {'final_response': 'ok'})
    author = {'id': 'alice', 'name': 'alice', 'is_bot': True}
    run_worker_turns(agent, {'policy': {'kanban_json': None}, 'text': 'hello', 'turn_author': author}, [])
    run_worker_turns(agent, {'policy': {'kanban_json': None}, 'text': 'again', 'turn_author': None}, [])
    assert seen == [('hello', {'conversation_history': [], 'turn_author': author}),
                    ('again', {'conversation_history': []})]


def test_cloud_worker_uses_control_pipe_for_terminal_receipt(monkeypatch):
    from queue import Queue
    from agent import managed_worker

    incoming = Queue()
    sent = []
    monkeypatch.setattr(managed_worker, 'read_frame', lambda stream: incoming.get(timeout=2))

    def send(kind, **frame):
        sent.append((kind, frame))
        incoming.put({'type': 'sessiondb.receipt', 'id': 'stale', 'result': {'status': 'wrong'}})
        incoming.put({'type': 'sessiondb.receipt', 'id': frame['id'], 'result': {'status': 'terminal'}})

    controls = managed_worker.WorkerControls(SimpleNamespace(send=send), 'route', cloud_sessiondb=True)
    incoming.put({'type': 'finish'})
    assert controls.finish.wait(2)
    result = controls.persist('worker.persist', session_id='workspace:session', execution_id='cloud:' + 'a' * 32,
                              epoch=1, generation=0, sequence=3, operation='execution.finish', payload={})
    assert result == {'status': 'terminal'}
    assert sent[0][0] == 'sessiondb.persist'
    assert set(sent[0][1]) == {'id', 'session_id', 'execution_id', 'epoch', 'generation', 'sequence',
                               'operation', 'payload'}
    incoming.put({'type': 'invalid'})
    controls.reader.join(2)
    assert not controls.reader.is_alive()


def test_cloud_worker_resolves_only_the_profile_owned_model(tmp_path, monkeypatch):
    from agent.semantier_gateway import GatewaySettings
    from gateway.cloud_worker_launch import resolve_cloud_worker_launch

    settings = GatewaySettings('https://cloud.example/v1', 'fixture-device-key')
    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    monkeypatch.setattr('hermes_cli.config.load_config_readonly', lambda: {
        'providers': {'semantier-cloud': {'credential_ref': 'device', 'base_url': settings.base_url}},
        'fallback_model': {'provider': 'other', 'model': 'other'},
        'terminal': {'docker_env': {'UNRELATED_SECRET': 'unrelated-profile-secret'}},
    })
    monkeypatch.setattr('agent.semantier_gateway.gateway_settings', lambda **_: settings)
    monkeypatch.setattr('agent.semantier_gateway.cloud_model_profile', lambda model, *, settings: {
        'account_id': 'signed-payer', 'revision': 'pinned-revision', 'protocol': 'chat_completions',
    })
    selected = {'model': 'approved-model', 'origin': 'https://cloud.example', 'cwd': str(tmp_path),
                'account_id': 'signed-payer', 'revision': 'pinned-revision'}
    frame = {'home': str(tmp_path), 'policy': selected, 'safe_mode': False, 'ignore_user_config': False}

    hydrated = resolve_cloud_worker_launch(frame)
    assert hydrated['api_key'] == 'fixture-device-key'
    assert hydrated['cloud_revision'] == 'pinned-revision'
    assert hydrated['policy']['model'] == 'approved-model'
    config = json.loads(hydrated['policy']['config_json'])
    assert config['model']['base_url'] == settings.base_url
    assert config['model']['api_mode'] == 'chat_completions'
    assert 'fallback_model' not in config
    assert 'fixture-device-key' not in hydrated['policy']['config_json']
    assert 'unrelated-profile-secret' not in json.dumps(hydrated['policy'])

    for change in ({'origin': 'https://other.example'}, {'account_id': 'foreign'}, {'revision': 'stale'}):
        with pytest.raises(PermissionError):
            resolve_cloud_worker_launch({**frame, 'policy': {**selected, **change}})


def test_cloud_worker_correlation_marks_only_the_current_user_row():
    from agent.session_persistence import _db_flush_row

    metadata = {'durable_request_id': 'turn', 'durable_request_hash': 'hash'}
    agent = SimpleNamespace(_semantier_cloud_turn_request=metadata)
    user = {'role': 'user', 'content': 'next'}
    assert _db_flush_row(agent, user, True)['display_metadata'] == metadata
    assert _db_flush_row(agent, user, False)['display_metadata'] is None
    assert _db_flush_row(agent, {'role': 'assistant', 'content': 'result'}, True)['display_metadata'] is None


def test_cloud_model_refusal_happens_before_store_open(monkeypatch):
    from agent import managed_worker

    monkeypatch.setattr('agent.runtime_session_store.bind_worker_process', lambda: None)
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore',
                        lambda *args, **kwargs: pytest.fail('opened store before launch'))
    def deny(frame):
        raise PermissionError('profile mismatch')
    monkeypatch.setattr('gateway.cloud_worker_launch.prepare_cloud_worker_launch', deny)

    with pytest.raises(managed_worker.CloudWorkerNotStarted, match="^resolve_profile$"):
        managed_worker.execute({'sessiondb_transport': 'cloud-owner'}, None)


def test_cloud_policy_bind_refusal_happens_before_store_open(monkeypatch):
    from agent import managed_worker

    monkeypatch.setattr('agent.runtime_session_store.bind_worker_process', lambda: None)
    monkeypatch.setattr('agent.runtime_session_store.RuntimeSessionStore',
                        lambda *args, **kwargs: pytest.fail('opened store before policy bind'))
    monkeypatch.setattr('gateway.cloud_worker_launch.prepare_cloud_worker_launch', lambda frame: frame)

    def deny(frame):
        raise RuntimeError('private diagnostic')

    monkeypatch.setattr(managed_worker, 'bind_worker_policy', deny)
    with pytest.raises(managed_worker.CloudWorkerNotStarted, match="^bind_policy$"):
        managed_worker.execute({'sessiondb_transport': 'cloud-owner'}, None)
