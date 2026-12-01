"""Every owner dial (viewer, worker RPC, A2A forward, bot delivery, Ink bootstrap) builds the same target."""
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_client
from hermes_cli.gateway_client import GATEWAY_WS_PROTOCOL, gateway_ws_target


def test_gateway_ws_target_maps_scheme_and_carries_one_ticket_protocol():
    assert gateway_ws_target(SimpleNamespace(api_origin='http://127.0.0.1:9'), 't1') == (
        'ws://127.0.0.1:9/api/ws', [GATEWAY_WS_PROTOCOL, 'hermes-gateway-ticket.t1'])
    url, protocols = gateway_ws_target(SimpleNamespace(api_origin='https://owner.local'), 't2')
    assert url == 'wss://owner.local/api/ws' and protocols[0] == 'hermes-gateway-v1'


@pytest.mark.asyncio
@pytest.mark.parametrize(('managed', 'remote', 'timeout'), [
    (False, False, 10),
    (True, False, 30),
    (True, True, 10),
])
async def test_gateway_open_budget_is_longer_only_for_managed_local_weixin(
    monkeypatch, managed, remote, timeout,
):
    from websockets.asyncio import client

    monkeypatch.setenv('SEMANTIER_MANAGED_WEIXIN_CONNECT', '1' if managed else '0')
    monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', 'wss://owner.example/api/ws' if remote else '')
    monkeypatch.setattr(gateway_client, '_session_ticket', lambda *_: 'ticket')

    def connect(_url, *, open_timeout, **_options):
        assert open_timeout == timeout
        raise TimeoutError

    monkeypatch.setattr(client, 'connect', connect)
    endpoint = None if remote else SimpleNamespace(api_origin='http://127.0.0.1:9')
    with pytest.raises(gateway_client.GatewayClientError, match='Gateway connection failed'):
        async with gateway_client.connect_gateway(endpoint):
            pytest.fail('The fixture should time out before opening the WebSocket')
