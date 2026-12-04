"""Semantier release/feedback v1 untrusted boundary. No financial authority."""
from datetime import datetime, timezone, UTC
import hashlib
import json
import re
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = '1.2.0'
Identifier = Annotated[str, Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$')]
Digest = Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
WindowsVersion = Annotated[str, Field(pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$')]
GRANTS = frozenset({'release_read','release_manage','release_ingest','diagnostic_read','diagnostic_triage'})
MAX_DIAGNOSTIC_BYTES = 5 * 1024 * 1024


def utcnow():
    return datetime.now(UTC).isoformat()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class Strict(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)

    @model_validator(mode='before')
    @classmethod
    def text_only(cls,value):
        def inspect(item):
            if isinstance(item,str) and any(ord(c)<32 and c not in '\n\r\t' for c in item):raise ValueError('unsupported control character')
            if isinstance(item,dict):
                for k,v in item.items():inspect(k);inspect(v)
            elif isinstance(item,list):
                for v in item:inspect(v)
        inspect(value)
        return value


class ManualStage(Strict):
    """Stage the owner-pinned local 0.0.64 ZIP; no caller-supplied paths."""


class Manual077Stage(Strict):
    """Idempotency key for the exact reviewed 0.0.77 release."""
    request_id: Identifier


class LegacyRetirement(Strict):
    """Retry key for the exact operator-approved legacy retirement."""
    request_id: Identifier


class UpdateEvent(Strict):
    schema_version: Literal['1.0.0']
    event_id: Identifier
    update_id: Identifier
    installation_ref: Identifier
    release_id: Identifier
    target_sha256: Digest
    from_version: WindowsVersion
    target_version: WindowsVersion
    package_family: Annotated[str,Field(min_length=1,max_length=160)]
    stage: Literal['check','download','verify','handoff','restart_confirmation']
    outcome: Literal['pending','unknown','failed','target_confirmed']
    error_code: Identifier | None = None
    occurred_at: str
    observed_version: WindowsVersion | None = None
    observed_family: str | None = None
    observed_sha256: Digest | None = None

    @field_validator('occurred_at')
    @classmethod
    def aware(cls,value):
        parsed=datetime.fromisoformat(value)
        if parsed.tzinfo is None:raise ValueError('aware UTC timestamp required')
        return parsed.astimezone(UTC).isoformat()

    @model_validator(mode='after')
    def target_binding(self):
        if self.outcome=='target_confirmed' and (self.stage!='restart_confirmation' or
            self.observed_version!=self.target_version or self.observed_family!=self.package_family or
            self.observed_sha256!=self.target_sha256):
            raise ValueError('exact verified target confirmation required')
        return self


class EventBatch(Strict):
    events: Annotated[list[UpdateEvent],Field(min_length=1,max_length=100)]


class Promotion(Strict):
    release_id: Identifier
    expected_revision: Annotated[int,Field(ge=0)]
    idempotency_key: Identifier


class ChannelControl(Strict):
    expected_revision: Annotated[int,Field(ge=0)]
    idempotency_key: Identifier


class Diagnostic(Strict):
    schema_version: Literal['1.0.0']
    submission_key: Identifier
    app_version: WindowsVersion
    release_id: Identifier | None = None
    update_id: Identifier | None = None
    error_code: Identifier | None = None
    platform: Literal['win32']
    note: Annotated[str,Field(max_length=4000)] = ''
    sections: Annotated[dict[str,str],Field(max_length=8)]

    @field_validator('submission_key', 'release_id', 'update_id', 'error_code')
    @classmethod
    def non_secret_identifier(cls, value):
        if value is not None and sanitize(value)[1]:
            raise ValueError('invalid diagnostic identifier')
        return value

    @model_validator(mode='after')
    def safe_relations_and_code(self):
        if self.release_id is not None or self.update_id is not None:raise ValueError('diagnostic relations are not admissible payload data')
        if self.error_code not in {None,'desktop_failed_turn','desktop_error_boundary'}:raise ValueError('unsupported diagnostic error code')
        return self

    @field_validator('note')
    @classmethod
    def no_free_text(cls,value):
        if value:raise ValueError('free text is not admissible diagnostic data')
        return value

    @field_validator('sections')
    @classmethod
    def allowed(cls,value):
        if not set(value)<={'app','runtime','update'}:raise ValueError('unsupported diagnostic section')
        schemas={
            'app':({'os','architecture'},{'os':{'Windows'},'architecture':{'amd64','x86_64','arm64','aarch64','other'}}),
            'runtime':({'gateway_version','runtime_version','component'}, {'component':{'failed_turn','error_boundary'}}),
            'update':({'events'},{}),
        }
        for section,encoded in value.items():
            try:data=json.loads(encoded)
            except (TypeError,ValueError):raise ValueError('diagnostic section must be structured') from None
            keys,enums=schemas[section]
            if not isinstance(data,dict) or not set(data)<=keys:raise ValueError('unsupported diagnostic field')
            for key,allowed in enums.items():
                if key in data and data[key] not in allowed:raise ValueError('unsupported diagnostic value')
            if section=='runtime':
                for key in {'gateway_version','runtime_version'} & set(data):
                    if not isinstance(data[key],str) or not re.fullmatch(r'\d+(?:\.\d+){2,3}(?:[-+][A-Za-z0-9.-]+)?',data[key]):raise ValueError('invalid public version')
            if section=='update' and (not isinstance(data.get('events',[]),list) or any(event not in {'gateway_ready','secondary_window','bootstrap_started','bootstrap_completed'} for event in data.get('events',[]))):raise ValueError('unsupported diagnostic event')
        return value


class Classification(Strict):
    expected_revision: Annotated[int,Field(ge=0)]
    category: Literal['unclassified','startup','update','provider','ui','other']
    severity: Literal['unassessed','low','medium','high']
    status: Literal['new','triaged','resolved']
    fix_release_id: Identifier | None = None
    operator_note: Annotated[str,Field(max_length=4000)] = ''

    @field_validator('operator_note')
    @classmethod
    def no_operator_free_text(cls,value):
        if value:raise ValueError('operator free text is not admissible diagnostic data')
        return value


# Deliberately removes whole sensitive lines/content sections rather than trying
# to infer which fragment of a conversation or tool result might be harmless.
_REDACTIONS = (
    (r'(?im)^.*(?:authorization|cookie|password|api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret)"?\s*[:=].*$', '[redacted credential line]'),
    (r'(?im)^.*(?:prompt|conversation|tool[_ -]?(?:result|input|output)|document[_ -]?content|business[_ -]?data|user[_ ]?(?:id|email))"?\s*[:=].*$', '[excluded content line]'),
    (r'(?is)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)', '[redacted private key]'),
    (r'(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}', '[redacted authorization]'),
    (r'(?i)\b(?:sk-|smg_|sco_|gh[pousr]_|github_pat_|xox[baprs]-)[A-Za-z0-9_-]{8,}', '[redacted credential]'),
    (r'(?m)^.*(?:\b[A-Za-z]:[\\/]|\\\\[A-Za-z0-9_.-]+\\).*$', '[redacted local path line]'),
    (r'(?m)^.*(?<![A-Za-z0-9:/])/(?:home|Users|mnt|tmp|var|private|etc|opt|root|srv)/.*$', '[redacted local path line]'),
    (r'(?i)(https?://[^\s?#]+)\?[^\s]*', r'\1?[redacted]'),
    (r'\b[^\s@]+@[^\s@]+\.[A-Za-z]{2,}\b', '[redacted email]'),
)


def sanitize(value):
    count=0
    for pattern,replacement in _REDACTIONS:
        value,n=re.subn(pattern,replacement,value);count+=n
    return value,count


def summarize_attempts(outcomes):
    values=list(outcomes);success=values.count('target_confirmed');failed=values.count('failed');finalized=success+failed
    return dict(observed=len(values),target_confirmed=success,failed=failed,
                pending_unknown=len(values)-finalized,finalized=finalized,
                success_percent=100*success/finalized if finalized else None)


class ReleaseCandidate(Strict):
    release_id: Identifier
    manifest: dict
    notes: Annotated[dict[str,str],Field(min_length=1,max_length=9)]
    native_receipt: dict
    receipt_hmac: Digest


class FeedbackAuthorization(Strict):
    intent_ref: Identifier
    proof_challenge: Digest
    purpose: Literal['diagnostic','reporting']
    profile_ref: Identifier


class FeedbackProof(Strict):
    proof: Annotated[str,Field(min_length=32,max_length=128,pattern=r'^[A-Za-z0-9_-]+$')]


class FeedbackDecision(Strict):
    decision: Literal['approve','deny']


DeliveryTargetId = Literal['channel1', 'channel2', 'channel3']
DELIVERY_TARGET_IDS = ('channel1', 'channel2', 'channel3')
DELIVERY_ACTIONS = frozenset({'read', 'publish', 'ingest'})


class PublicationIntent(Strict):
    release_id: Identifier
    channel: Identifier
    delivery_target_ids: Annotated[list[DeliveryTargetId], Field(min_length=1, max_length=3)]
    target_bindings: dict[DeliveryTargetId, Digest]
    expected_revisions: dict[DeliveryTargetId, Annotated[int, Field(ge=1)]]
    preview_plan_digests: dict[DeliveryTargetId, Digest]
    idempotency_key: Identifier

    @field_validator('delivery_target_ids')
    @classmethod
    def normalized_targets(cls, value):
        if len(value) != len(set(value)):
            raise ValueError('duplicate delivery target')
        return sorted(value)

    @model_validator(mode='after')
    def captured_maps(self):
        selected = set(self.delivery_target_ids)
        if any(set(value) != selected for value in
               (self.target_bindings, self.expected_revisions, self.preview_plan_digests)):
            raise ValueError('target maps must exactly match captured selection')
        return self


class PublicationRetry(Strict):
    delivery_target_ids: Annotated[list[DeliveryTargetId], Field(min_length=1, max_length=3)]
    expected_batch_revision: Annotated[int, Field(ge=1)]
    expected_revisions: dict[DeliveryTargetId, Annotated[int, Field(ge=1)]]
    preview_plan_digests: dict[DeliveryTargetId, Digest]
    idempotency_key: Identifier

    @model_validator(mode='after')
    def exact_subset(self):
        if len(set(self.delivery_target_ids)) != len(self.delivery_target_ids):
            raise ValueError('duplicate retry target')
        if any(set(value) != set(self.delivery_target_ids) for value in (self.preview_plan_digests, self.expected_revisions)):
            raise ValueError('retry preview must match exact target subset')
        self.delivery_target_ids = sorted(self.delivery_target_ids)
        return self


class TargetBindingAdmission(Strict):
    delivery_target_id: DeliveryTargetId
    candidate: ReleaseCandidate
    descriptor_receipt: dict
    descriptor_receipt_hmac: Digest
