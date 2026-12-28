"""Exercise the classic CLI over ticketed WS with a real, disposable gateway."""
import asyncio
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hermes_cli.gateway_chat_view import GatewayChatView
from hermes_cli.gateway_client import GatewayClient
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, websocket
from tests.waiting import async_wait_until


class BudgetPeer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not body.get('messages'):
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{"data":[]}')
            return
        tools = [m for m in body.get('messages', []) if m['role'] == 'tool']
        n = len(tools)
        self.server.rounds.append(n)
        first, second = self.server.outputs
        if n == 11:
            self.server.before_second = first.is_file() and not second.exists()
        if n == 12:
            self.server.results = tools
            self.server.pending.set()
            self.server.release.wait(60)
        message = {'role': 'assistant', 'content': 'finished'}
        if n < 12:
            if n in (0, 11):
                target = first if n == 0 else second
                args = {'path': str(target), 'content': self.server.outputs[target]}
                call = {'name': 'write_file', 'arguments': json.dumps(args)}
            else:
                args = {'path': str(first), 'offset': n, 'limit': 1}
                call = {'name': 'read_file', 'arguments': json.dumps(args)}
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': f'budget-{n}', 'type': 'function', 'function': call}]}
        finish = 'tool_calls' if n < 12 else 'stop'
        frame = {'id': f'fixture-{n}', 'model': body['model'], 'created': 1, 'object': 'chat.completion'}
        kind = 'application/json'
        data = json.dumps(dict(frame, choices=[dict(index=0, message=message, finish_reason=finish)])).encode()
        if body.get('stream'):
            kind = 'text/event-stream'
            frame['object'] = 'chat.completion.chunk'
            if n < 11:
                message['tool_calls'][0]['index'] = 0
            chunks = [dict(frame, choices=[dict(index=0, delta=d, finish_reason=f)])
                      for d, f in [(message, None), ({}, finish)]]
            data = (''.join('data: ' + json.dumps(c) + '\n\n' for c in chunks) + 'data: [DONE]\n\n').encode()
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


async def exercise(home, desc, peer):
    async with websocket(home, desc) as ws, GatewayClient(ws) as client:
        made = await client.rpc('session.create', request_id='budget', source='cli',
                                toolsets=['file'], cwd=str(peer.folder))
        sid = made['session_id']
        peer.outputs = {peer.folder / 'first.txt': ''.join(f'line-{i}-{sid}\n' for i in range(1, 11)),
                        peer.folder / 'second.txt': f'second-{sid}\n'}
        assert not any(path.exists() for path in peer.outputs)
        snapshot = await client.rpc('session.resume', session_id=sid)
        assert snapshot['info']['max_turns'] == 10
        view = GatewayChatView(client, snapshot)
        view.quiet = True
        await view.command('/budget 30')
        assert (await client.rpc('session.info', session_id=sid))['max_turns'] == 30
        async with asyncio.TaskGroup() as tasks:
            renderer = tasks.create_task(view.render())
            await client.rpc('prompt.submit', session_id=sid, text='Write two synthetic files', input_id='read')
            assert await asyncio.to_thread(peer.pending.wait, 90), peer.rounds
            assert peer.rounds == list(range(13))
            assert peer.before_second
            replay = await client.rpc('session.events.since', session_id=sid,
                                      replay_epoch=snapshot['replay_epoch'], last_sequence=snapshot['last_sequence'])
            completed = [e for e in replay['events'] if e['type'] == 'tool.complete']
            assert not replay['snapshot_required'] and len(completed) == 12
            for i in range(1, 11):
                assert f'line-{i}-{sid}' in str(peer.results[i]['content'])
            for i, path in zip((0, 11), peer.outputs, strict=True):
                assert f'budget-{i}' in str(completed[i]['payload'])
                assert 'write_file' in str(completed[i]['payload'])
                assert peer.results[i]['tool_call_id'] == f'budget-{i}'
                receipt = json.loads(peer.results[i]['content'])
                assert receipt['files_modified'] == [str(path)] and not receipt.get('error')
                assert path.read_text(encoding='utf-8-sig') == peer.outputs[path]
            await view.command('/stop')
            renderer.cancel()
        peer.release.set()

        def settled():
            with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                row = db.execute("SELECT status,outcome FROM session_admissions WHERE request_id='read'").fetchone()
                if row and row[0] == 'terminal':
                    assert row[1] in {'interrupted', 'cancelled'}, row
                    return True
                return False

        await async_wait_until(settled, timeout=30, what='interrupted input settled')
        return sid


async def cold(home, desc, sid):
    async with websocket(home, desc) as ws, GatewayClient(ws) as client:
        restored = await client.rpc('session.resume', session_id=sid)
        assert restored['stored_session_id'] == sid
        assert restored['info']['max_turns'] == 30
        assert 'Write two synthetic files' in str(restored['messages'])


def test_budget_survives_stop_and_cold_resume(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    with ThreadingHTTPServer(('127.0.0.1', 0), BudgetPeer) as peer:
        peer.folder, peer.rounds = user, []
        peer.pending, peer.release = threading.Event(), threading.Event()
        url = f'http://127.0.0.1:{peer.server_port}/v1'
        config = {'gateway': {'multiplex_profiles': False}, 'agent': {'max_turns': 10},
                  'model': {'provider': 'custom', 'default': 'gpt-4o', 'base_url': url},
                  'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': ['file']}}
        (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
        env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
                                 PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url)
        threading.Thread(target=peer.serve_forever, daemon=True).start()
        try:
            with daemon(root, home, env, barrier=False) as (_, desc):
                sid = asyncio.run(exercise(home, desc, peer))
            with daemon(root, home, env, barrier=False) as (_, desc):
                asyncio.run(cold(home, desc, sid))
            assert peer.rounds == list(range(13))
        finally:
            peer.release.set()
            peer.shutdown()
