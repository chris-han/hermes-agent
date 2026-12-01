"""Enrollment key possession only; never evidence of TPM/hardware assurance.

The registry owner supplies and consumes the challenge in its transaction. This
module cannot authorize enrollment, establish identity, or prevent nonce reuse.
"""
from datetime import datetime, timezone
import hashlib
import json

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

_FIELDS = frozenset({'challenge_id', 'nonce', 'user_id', 'organization_id',
                     'workspace_id', 'account_id', 'currency', 'intent',
                     'replaces_device_id', 'expires_at'})


def enrollment_message(context):
    if not isinstance(context, dict) or set(context) != _FIELDS:
        raise ValueError('invalid_enrollment_context')
    for name in _FIELDS - {'replaces_device_id'}:
        if not isinstance(context[name], str) or not 1 <= len(context[name]) <= 256:
            raise ValueError('invalid_enrollment_context')
    replacement = context['replaces_device_id']
    if replacement is not None and (not isinstance(replacement, str) or not 1 <= len(replacement) <= 128):
        raise ValueError('invalid_replacement')
    if context['intent'] not in {'register', 'replace', 'reconnect'}:
        raise ValueError('invalid_enrollment_intent')
    if (context['intent'] == 'replace') != (replacement is not None):
        raise ValueError('invalid_replacement')
    try:
        expiry = datetime.fromisoformat(context['expires_at'])
    except ValueError:
        raise ValueError('invalid_expiry') from None
    if expiry.tzinfo is None or expiry.utcoffset().total_seconds() != 0:
        raise ValueError('utc_expiry_required')
    return b'semantier.managed-device.enrollment.v1\x00' + json.dumps(
        context, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def verify_enrollment(public_key_pem, signature, context, *, now):
    message = enrollment_message(context)
    if now.tzinfo is None or now.utcoffset().total_seconds() != 0:
        raise ValueError('utc_now_required')
    expiry = datetime.fromisoformat(context['expires_at'])
    if expiry <= now.astimezone(timezone.utc):
        raise ValueError('challenge_expired')
    return _verify_message(public_key_pem, signature, message)


def _verify_message(public_key_pem, signature, message):
    if not isinstance(public_key_pem, str) or len(public_key_pem) > 2048:
        raise ValueError('invalid_device_key')
    if not isinstance(signature, bytes) or not 8 <= len(signature) <= 80:
        raise ValueError('invalid_device_signature')
    try:
        public = serialization.load_pem_public_key(public_key_pem.encode('ascii'))
        if not isinstance(public, ec.EllipticCurvePublicKey) or not isinstance(public.curve, ec.SECP256R1):
            raise ValueError('p256_device_key_required')
        public.verify(signature, message, ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, UnicodeError, TypeError) as exc:
        raise ValueError('invalid_device_proof') from exc
    der = public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()


MANAGED_PERMISSIONS = frozenset({'skills:sync','knowledge:sync','plugin:execute'})
_OPERATION_FIELDS = frozenset({'request_ref','nonce','device_id','user_id','organization_id',
    'workspace_id','account_id','currency','permission','method','path','payload_hash','expires_at'})


def operation_message(context):
    if not isinstance(context,dict) or set(context) != _OPERATION_FIELDS:
        raise ValueError('invalid_operation_context')
    if any(not isinstance(value,str) or not 1 <= len(value) <= 512 for value in context.values()):
        raise ValueError('invalid_operation_context')
    if context['permission'] not in MANAGED_PERMISSIONS or context['method'] not in {'GET','POST'}:
        raise ValueError('invalid_operation_scope')
    if not context['path'].startswith('/api/personal-capabilities/') or '?' in context['path'] or '#' in context['path']:
        raise ValueError('invalid_operation_path')
    import re
    if not re.fullmatch('[a-f0-9]{64}',context['payload_hash']):
        raise ValueError('invalid_payload_hash')
    expiry=datetime.fromisoformat(context['expires_at'])
    if expiry.tzinfo is None or expiry.utcoffset().total_seconds() != 0:
        raise ValueError('utc_expiry_required')
    return b'semantier.managed-device.operation.v1\x00'+json.dumps(
        context,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')


def verify_operation(public_key_pem, signature, context, *, now):
    message=operation_message(context)
    if now.tzinfo is None or now.utcoffset().total_seconds() != 0:
        raise ValueError('utc_now_required')
    if datetime.fromisoformat(context['expires_at']) <= now:
        raise ValueError('challenge_expired')
    return _verify_message(public_key_pem,signature,message)
