"""Integrity proof for scoped DEVELOPMENT SessionDB exports."""

import hashlib
import hmac
import json
import os

from agents.auth_session import DEFAULT_DEV_SECRET, SESSION_SECRET_ENV


def backup_proof(payload, *, scope, user_id):
    """Bind canonical exported JSON to its issuing SessionDB scope and user."""
    secret = os.environ.get(SESSION_SECRET_ENV, "").strip()
    if not secret or secret == DEFAULT_DEV_SECRET:
        return None
    content = json.dumps([scope.identity, user_id, payload], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), b"semantier-sessiondb-backup-v1\0" + content,
                    hashlib.sha256).hexdigest()


def verify_backup_proof(payload, proof, *, scope, user_id):
    expected = backup_proof(payload, scope=scope, user_id=user_id)
    return (expected is not None and isinstance(proof, str) and proof.isascii()
            and hmac.compare_digest(expected, proof))
