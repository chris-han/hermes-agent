"""Stable run and turn identities for a bounded Workspace release smoke."""

from hashlib import sha256
import hmac
import json
import re


_RUN = re.compile(r"ecs-release-smoke-([a-f0-9]{64})-[a-f0-9]{32}")


def release_capability_revision(run_id):
    match = _RUN.fullmatch(run_id) if isinstance(run_id, str) else None
    if not match:
        raise ValueError("invalid release smoke run identity")
    return match[1]


def release_turn_id(run_id):
    release_capability_revision(run_id)
    return "release_" + sha256(run_id.encode()).hexdigest()

def release_dispatch_signature(key, run_id, *, user_id, organization_id, workspace_id, payer):
    release_capability_revision(run_id)
    payload = json.dumps([run_id, user_id, organization_id, workspace_id, payer],
                         ensure_ascii=True, separators=(",", ":")).encode()
    return hmac.new(key, b"core-chat-release-v1\0" + payload, sha256).hexdigest()


def release_recovery_signature(key, run_id, *, conversation, user_id, organization_id, workspace_id, payer):
    """Bind the release owner's reconciled continuation to the retained turn."""
    release_capability_revision(run_id)
    if not isinstance(conversation, str) or not re.fullmatch(r'conversation_[a-f0-9]{32}', conversation):
        raise ValueError('invalid release recovery conversation')
    payload = json.dumps([run_id, conversation, user_id, organization_id, workspace_id, payer],
                         ensure_ascii=True, separators=(',', ':')).encode()
    return hmac.new(key, b'core-chat-release-recovery-v1\0' + payload, sha256).hexdigest()
