"""Private connector binding for the hosted execution worker."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
import json
import os
import ssl
from pathlib import Path
import stat
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

import httpx

from agents.weixin_pc_daemon import ensure_native_daemon
from agents.weixin_pc_native_login import NativeWeixinLogin
from agents.weixin_peer_native import NativeWeixinPeer
from services.filex_binary_transfer import FilexBinaryTransfer


HOSTED_DAEMON_SOCKET = "/run/semantier-weixin-socket/daemon.sock"
_OWNER_FIELDS = ("user_id", "workspace_id", "organization_id")


@dataclass(frozen=True, repr=False)
class WorkerWeixinConnector:
    login: NativeWeixinLogin
    read_token: str
    ensure_daemon: object
    peer: NativeWeixinPeer | None = None
    read_published: object = None


def configured_weixin_connector():
    filename = os.environ.get("SEMANTIER_WEIXIN_PC_WORKER_BINDING")
    if not filename:
        return None
    path = Path(filename)
    if not path.is_absolute():
        raise RuntimeError("An absolute Weixin worker binding path is required")

    def load_bindings():
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as source:
                info = os.fstat(source.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or info.st_mode & 0o077):
                    raise ValueError("Private worker binding required")
                data = source.read(8193)
            if len(data) > 8192:
                raise ValueError("Worker binding too large")
            bindings = json.loads(data)
            if isinstance(bindings, dict):
                bindings = [bindings]
            if not isinstance(bindings, list) or not all(isinstance(item, dict) for item in bindings):
                raise ValueError("Invalid worker connector inventory")
            owners = set()
            slots = set()
            for item in bindings:
                scope = tuple(item.get(key) for key in _OWNER_FIELDS)
                slot = (item.get("origin"), item.get("account_id"))
                if not all(isinstance(value, str) and value for value in (*scope, *slot)):
                    raise ValueError("Invalid worker connector scope")
                if scope in owners or slot in slots:
                    raise ValueError("Worker connector scope and native slot must be unique")
                owners.add(scope)
                slots.add(slot)
            return bindings
        except (OSError, ValueError):
            raise RuntimeError("Weixin worker binding unavailable") from None

    def load_binding(context):
        matches = [item for item in load_bindings()
                   if all(item[key] == getattr(context, key) for key in _OWNER_FIELDS)]
        if len(matches) != 1:
            raise PermissionError("Current Weixin worker binding required")
        binding = matches[0]
        try:
            fields = {"user_id", "workspace_id", "organization_id", "origin", "account_id", "login_token"}
            fields.add("read_token")
            if isinstance(binding, dict) and "daemon_socket" in binding:
                if binding["daemon_socket"] != HOSTED_DAEMON_SOCKET:
                    raise ValueError("Exact hosted Weixin daemon socket required")
                fields.add("daemon_socket")
            else:
                fields.update({"executable", "executable_sha256", "server_config", "data_dir"})
            if not isinstance(binding, dict) or not fields <= binding.keys():
                raise ValueError("Invalid worker binding")
            # Older worker bindings can still carry unused account metadata.
            extras = set(binding) - fields - {"expected_username", "expected_alias"}
            peer_fields = extras & {"peer_id", "send_token", "new_peer_remark"}
            filex_fields = extras - peer_fields
            if ((peer_fields and "peer_id" not in peer_fields)
                    or filex_fields not in (set(), {"filex_origin", "filex_token"})
                    or any(not isinstance(value, str) or not value for value in binding.values())):
                raise ValueError("Invalid worker binding")
        except ValueError:
            raise RuntimeError("Weixin worker binding unavailable") from None
        return binding

    @contextmanager
    def resolve(context):
        binding = load_binding(context)
        with ExitStack() as resources:
            socket_path = binding.get("daemon_socket")
            file_client = resources.enter_context(
                httpx.Client(timeout=5, verify=ssl.create_default_context(), trust_env=False)
            )
            client = file_client
            if socket_path:
                client = resources.enter_context(httpx.Client(
                    timeout=10, trust_env=False, transport=httpx.HTTPTransport(uds=socket_path),
                ))
            try:
                origin = urlsplit(binding["origin"])
                if origin.port is None:
                    raise ValueError("An explicit Weixin daemon port is required")
                login = NativeWeixinLogin(
                    client, binding["origin"], binding["account_id"], login_token=binding["login_token"],
                )
                peer = None
                if "peer_id" in binding:
                    peer = NativeWeixinPeer(
                        client, binding["origin"], binding["account_id"], binding["peer_id"],
                        read_token=binding["read_token"], send_token=binding.get("send_token"),
                        new_peer_remark=binding.get("new_peer_remark"),
                    )
                read_published = None
                if "filex_origin" in binding:
                    root = "ws-" + uuid5(NAMESPACE_URL, "semantier-filex:" + context.user_id).hex + "://"
                    transfer = FilexBinaryTransfer(file_client, binding["filex_origin"], binding["filex_token"], root)
                    read_published = transfer.read_bytes
            except ValueError:
                raise RuntimeError("Weixin worker binding unavailable") from None
            if socket_path:
                ensure = partial(login.connection_state, read_token=binding["read_token"])
            else:
                ensure = partial(
                    ensure_native_daemon,
                    executable=Path(binding["executable"]),
                    executable_sha256=binding["executable_sha256"],
                    server_config=Path(binding["server_config"]),
                    data_dir=Path(binding["data_dir"]),
                    listen=origin.netloc,
                )
            yield WorkerWeixinConnector(
                peer=peer, read_published=read_published, login=login,
                read_token=binding["read_token"], ensure_daemon=ensure,
            )

    def owner_scopes():
        return [{key: binding[key] for key in _OWNER_FIELDS} for binding in load_bindings()]

    resolve.owner_scopes = owner_scopes
    return resolve
