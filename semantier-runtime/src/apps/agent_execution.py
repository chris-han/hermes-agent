"""Start the canonical agent-execution mode from the shared Runtime image."""

import os
import socket
import struct
import sys


WORKER_UID = 24005
SOCKET_ENV = "SEMANTIER_WINMAN_WORKER_SOCKET"


def require_ready():
    """Require a live listener owned by the agent-execution process."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
        peer.settimeout(2)
        peer.connect(os.environ[SOCKET_ENV])
        pid, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    # Linux reports pid 0 when the peer lives outside the caller's PID
    # namespace. The worker is PID 1 when readiness runs in its own container.
    if pid not in (0, 1) or uid != WORKER_UID:
        raise PermissionError("Agent execution readiness peer mismatch")


def require_process_confinement():
    """Require the kernel controls retained by both supported host compositions."""
    from pathlib import Path

    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if (status["Seccomp"].strip() != "2" or status["NoNewPrivs"].strip() != "1"
            or any(int(status[name], 16) for name in ("CapEff", "CapPrm", "CapBnd", "CapAmb"))):
        raise PermissionError("Agent execution requires seccomp, no-new-privileges and zero capabilities")


def main():
    import asyncio
    import re
    from pathlib import Path

    require_process_confinement()

    from agents.wingman_inference_service import (
        SOCKET_ENV as SERVICE_SOCKET_ENV,
        WORKER_UID as SERVICE_WORKER_UID,
        serve,
    )

    if (SERVICE_SOCKET_ENV, SERVICE_WORKER_UID) != (SOCKET_ENV, WORKER_UID):
        raise RuntimeError("Agent execution socket contract differs from worker implementation")

    if os.getresuid() != (WORKER_UID,) * 3 or os.getresgid() != (WORKER_UID,) * 3:
        raise PermissionError("Agent execution requires its independent Unix identity")
    if any("DSN" in name or "DATABASE_URL" in name for name in os.environ):
        raise PermissionError("Agent execution requires sealed PostgreSQL credentials")

    from agents.cloud_mode import require_managed_runtime

    require_managed_runtime()
    from agents.auth_db_postgres import connection, require_scoped_identity_user_guard
    from agents.hosted_terminal import register_hosted_terminal
    from agents.model_gateway.selection import protected_workspace_inference_url
    from agents.sessiondb_dev_handoff import receive_local_credentials
    from agents.sessiondb_dev_selector import _require_identity_login_without_session_access
    from agents.session_mode import SessionMode, workspace_session_mode
    from storage.hosted_postgres import enabled as hosted_postgres_enabled

    if (os.environ.get("SEMANTIER_ENVIRONMENT") != "development"
            or workspace_session_mode() is SessionMode.LOCAL or not hosted_postgres_enabled()):
        raise RuntimeError("Agent execution requires scoped DEVELOPMENT PostgreSQL")
    if (not re.fullmatch(r"[0-9a-fA-F]{64}", os.environ.get("SEMANTIER_SESSION_VERIFY_KEY", ""))
            or "SEMANTIER_SESSION_SIGNING_KEY" in os.environ or "SEMANTIER_SESSION_SECRET" in os.environ):
        raise PermissionError("Agent execution requires the public session verification key only")
    # Hermes performs process-wide dotenv loading on its first import.
    # Initialize it outside all tenant scopes and before receiving credentials.
    from importlib import import_module

    os.environ["HERMES_HOME"] = "/tmp/semantier-agent/hermes"
    import_module("run_agent")
    from hermes_logging import setup_logging

    setup_logging()
    receive_local_credentials()
    try:
        with connection() as identity:
            identity.execute("SET TRANSACTION READ ONLY")
            _require_identity_login_without_session_access(identity)
            require_scoped_identity_user_guard(identity)
    except Exception:
        raise RuntimeError("Agent execution identity credential failed qualification") from None

    register_hosted_terminal()
    admitted = os.environ["SEMANTIER_CLOUD_PUBLIC_ORIGIN"]
    from services.core_work_execution_service import ManagedWorkExecutionService

    from agents.hermes_public_connector import PublicHermesConnector
    from agents.managed_model_grant import request_managed_model_grant
    from agents.weixin_pc_worker_config import configured_weixin_connector

    weixin_connector = configured_weixin_connector()
    execution = ManagedWorkExecutionService(
        weixin_connector_for_owner=weixin_connector,
        hermes_for_home=PublicHermesConnector.from_hosted_image,
        hosted_model_for_owner=request_managed_model_grant,
    )
    cursors = {}

    def resolve_weixin_owner(scope):
        from agents.auth_session import background_identity_context
        from agents.gateway_identity import get_user_record
        from agents.task_api import validate_task_context
        from agents.wingman_delegation import require_wingman_enabled

        user = get_user_record(scope["user_id"]) or {}
        context = validate_task_context(background_identity_context(
            **scope, workspace_slug=user.get("workspace_slug"),
        ), hosted=True)
        require_wingman_enabled(context)
        return context

    def recover_weixin():
        for scope in weixin_connector.owner_scopes():
            key = (scope["user_id"], scope["workspace_id"], scope["organization_id"])
            try:
                cursors[key] = execution.recover_weixin_waits(
                    resolve_context=lambda scope=scope: resolve_weixin_owner(scope), after=cursors.get(key, ""),
                )
            except PermissionError:
                continue

    try:
        asyncio.run(serve(Path(os.environ[SOCKET_ENV]), admitted + "/v1",
                          protected_workspace_inference_url() + "/v1", core_execution=execution,
                          recover_weixin=recover_weixin if weixin_connector is not None else None,
                          weixin_connector=weixin_connector))
    finally:
        execution.shutdown()


if __name__ == "__main__":
    if sys.argv[1:] == ["--readiness"]:
        require_ready()
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("unknown agent execution option")
