"""Connection flow invoked by the trusted, task-scoped Weixin owner."""


import httpx

from agents.weixin_pc_native_login import WEIXIN_LOGIN_TIMEOUT_SECONDS


# Allow daemon startup, owner scan, and the managed model's normal execution budget.
WEIXIN_LOGIN_PENDING_STATES = frozenset({
    "starting", "resuming", "queued", "running", "awaiting_scan", "awaiting_approval", "authenticating", "succeeded",
})
WEIXIN_RECONNECT_CHECKS = 5
WEIXIN_RUN_TIMEOUT_SECONDS = WEIXIN_LOGIN_TIMEOUT_SECONDS + 40 + 30 + 120
# The claim starts before hosted FileX acquisition and native process setup.
WEIXIN_SETUP_ALLOWANCE_SECONDS = 180
WEIXIN_CLAIM_SECONDS = WEIXIN_SETUP_ALLOWANCE_SECONDS + WEIXIN_RUN_TIMEOUT_SECONDS + 60


def connect_for_task(*, validate_task, ensure_daemon, login, read_token, attempt_key, retain_attempt, wait):
    """Resolve connection state using an attempt key retained by the task owner."""
    validate_task()
    ensure_daemon()
    validate_task()
    state = login.connection_state(read_token=read_token)
    for _ in range(WEIXIN_RECONNECT_CHECKS):
        if state != "reconnecting":
            break
        if wait(1):
            raise PermissionError("Managed execution was cancelled")
        validate_task()
        state = login.connection_state(read_token=read_token)
    validate_task()
    if state in ("online", "reconnecting"):
        return {"state": state}

    attempt = login.begin(attempt_key)
    validate_task()
    retain_attempt(attempt.operation_id)
    return {"state": attempt.state}


class WeixinTaskConnectionDispatcher:
    """Expose connect under an admitted task's current execution claim."""

    def __init__(self, *, validate_claim, ensure_daemon, login, read_token, retained_attempt_key, retain_attempt, wait):
        self._validate_claim = validate_claim
        self._ensure_daemon = ensure_daemon
        self._login = login
        self._read_token = read_token
        self._retained_attempt_key = retained_attempt_key
        self._retain_attempt = retain_attempt
        self._wait = wait

    def __call__(self, operation, args):
        if operation != "connect" or args != {}:
            raise PermissionError("Operation is outside the Weixin connection admission")
        return connect_for_task(
            validate_task=self._validate_claim,
            ensure_daemon=self._ensure_daemon,
            login=self._login,
            read_token=self._read_token,
            attempt_key=self._retained_attempt_key,
            retain_attempt=self._retain_attempt, wait=self._wait,
        )


def await_task_login(*, current_attempt, login, read_token, cancelled):
    """Wait within the live work claim for the retained native operation."""
    operation_id = current_attempt()
    if operation_id is None:
        return None
    while not cancelled.is_set():
        if current_attempt() != operation_id:
            raise PermissionError("Weixin login reservation changed")
        try:
            status = login.status(operation_id).state
            if status in {"failed", "cancelled", "expired", "rejected", "needs_login"}:
                return status
            if status == "succeeded" and login.connection_state(read_token=read_token) == "online":
                if current_attempt() != operation_id:
                    raise PermissionError("Weixin login reservation changed")
                return "online"
            if status not in WEIXIN_LOGIN_PENDING_STATES:
                return "unavailable"
        except httpx.TransportError:
            # Continue observing the same operation through a lost local status response.
            pass
        cancelled.wait(1)
    return "cancelled"
