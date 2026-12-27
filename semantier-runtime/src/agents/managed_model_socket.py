"""Per-run HTTP bridge to the task's already admitted loopback model route."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import json
import logging
import os
from threading import Thread
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

SOCKET_NAME = ".managed-model.sock"
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MANAGED_MODEL_TURN_LIMIT = 2
CORE_CHAT_MODEL_TURN_LIMIT = MANAGED_MODEL_TURN_LIMIT + 1
# Connect, resolve the peer, prepare a proposal, read its status and return.
WEIXIN_MODEL_TURN_LIMIT = 50


@contextmanager
def serve_managed_model_socket(profile, route, *, authorize, storage_context, grant=None,
                               run_id=None, work_id=None, receipts=None, weixin_connect=False, core_chat=False,
                               on_first_model_acceptance=None):
    """Forward fixed model operations without accepting destinations or credentials."""
    endpoint = urlsplit(route["base_url"])
    if (endpoint.scheme, endpoint.hostname, endpoint.path) != ("http", "127.0.0.1", "/v1"):
        raise ValueError("Managed model socket requires an exact loopback /v1 route")
    if endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
        raise ValueError("Invalid managed model socket route")
    # Desktop imports the turn limits on Windows. Only this hosted bridge
    # needs a Unix socket and the descriptor-relative /proc path below.
    if os.name == "nt":
        raise RuntimeError("Managed model sockets require the hosted Unix runtime")
    from socketserver import UnixStreamServer

    allowed = {
        ("GET", "/v1/models"), ("GET", "/models"), ("GET", "/api/tags"),
        ("GET", "/api/v1/models"), ("GET", "/models-dev.json"),
        ("POST", "/api/show"), ("POST", "/v1/chat/completions"),
    }
    origin = f"http://{endpoint.netloc}"
    if grant is not None and (grant.route != route or not run_id or not work_id or receipts is None):
        raise ValueError("Managed model grant differs from the work route")
    if grant is not None:
        from agents.managed_model_grant import ModelMetadataUnavailable

    model_requests = 0
    turn_limit = WEIXIN_MODEL_TURN_LIMIT if weixin_connect else (
        CORE_CHAT_MODEL_TURN_LIMIT if core_chat else MANAGED_MODEL_TURN_LIMIT)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def log_message(self, *args):
            pass

        def refuse(self, status, phase):
            logger.warning("Managed model relay refused request phase=%s status=%d", phase, status)
            self.send_error(status)

        def do_GET(self):
            self.forward()

        def do_POST(self):
            self.forward()

        def forward(self):
            nonlocal model_requests
            if (self.command, self.path) not in allowed or self.headers.get("Transfer-Encoding") is not None:
                self.refuse(403, "request_not_allowed")
                return
            lengths = self.headers.get_all("Content-Length", [])
            length = lengths[0] if len(lengths) == 1 else ("0" if not lengths else "")
            if not length.isascii() or not length.isdecimal() or len(length) > 8 or int(length) > MAX_REQUEST_BYTES:
                self.send_error(413)
                return
            body = self.rfile.read(int(length))
            if len(body) != int(length) or (body and self.command == "GET"):
                self.send_error(400)
                return
            if self.command == "POST":
                try:
                    payload = json.loads(body)
                    key = "name" if self.path == "/api/show" and isinstance(payload, dict) and "model" not in payload else "model"
                    if not isinstance(payload, dict) or payload.get(key) != route["model"]:
                        raise ValueError("Wrong model")
                    body = json.dumps(payload, allow_nan=False).encode()
                except (ValueError, RecursionError):
                    self.refuse(403, "invalid_payload")
                    return
            try:
                authorize()
            except PermissionError:
                self.refuse(403, "authorization_refused")
                return
            completion = (self.command, self.path) == ("POST", "/v1/chat/completions")
            if grant is not None and not completion and self.path != "/v1/models":
                self.send_error(404)
                return
            if completion:
                if model_requests >= turn_limit:
                    self.send_error(429)
                    return
                # Count before I/O, including deliveries with an uncertain result.
                model_requests += 1
                if core_chat and not weixin_connect and model_requests == turn_limit and payload.get("tools"):
                    # Reserve the last admitted request for the assistant response.
                    payload["tool_choice"] = "none"
                    body = json.dumps(payload, allow_nan=False).encode()
            headers = {"Content-Type": "application/json"} if body else {}
            destination = origin + self.path
            if grant is not None:
                destination = grant.gateway + self.path.removeprefix("/v1")
                try:
                    if completion:
                        wire, trusted_headers = grant.prepare_completion(payload, run_id=run_id, work_id=work_id)
                        body = json.dumps(wire, allow_nan=False).encode()
                    else:
                        trusted_headers = {"Authorization": "Bearer " + grant.token}
                    headers.update(trusted_headers)
                except ModelMetadataUnavailable:
                    self.refuse(503, "model_metadata_unavailable")
                    return
                except (PermissionError, ValueError, httpx.HTTPError):
                    self.refuse(403, "wire_refused")
                    return

            with httpx.Client(timeout=90, trust_env=False, follow_redirects=False) as client:
                try:
                    with client.stream(self.command, destination, headers=headers, content=body) as upstream:
                        if 300 <= upstream.status_code < 400:
                            self.send_error(502)
                            return
                        if grant is not None and completion and upstream.is_success:
                            from agents.wingman_continuation import validate_billing_receipt

                            receipt = {key: upstream.headers.get("x-semantier-" + key.replace("_", "-"))
                                       for key in ("invocation_id", "attempt_id")}
                            try:
                                validate_billing_receipt(receipt)
                            except ValueError:
                                self.send_error(502)
                                return
                            first = not receipts
                            receipts.append(receipt)
                            if first and on_first_model_acceptance is not None:
                                # Only trusted upstream acceptance of this grant and
                                # run counts, never a request, discovery, or child output.
                                on_first_model_acceptance()
                        self.send_response(upstream.status_code)
                        self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in upstream.iter_bytes():
                            self.wfile.write(chunk)
                except (OSError, httpx.TransportError):
                    self.close_connection = True

    path = profile / SOCKET_NAME
    # The native client uses the same descriptor path to avoid sockaddr_un limits.
    directory = os.open(profile, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        server = UnixStreamServer(f"/proc/self/fd/{directory}/{SOCKET_NAME}", Handler)
    finally:
        os.close(directory)
    with server:
        try:
            path.chmod(0o600)
            worker = Thread(target=storage_context.run, args=(server.serve_forever,),
                            kwargs={"poll_interval": .1}, daemon=True)
            worker.start()
            try:
                yield
            finally:
                server.shutdown()
                worker.join()
        finally:
            path.unlink(missing_ok=True)
