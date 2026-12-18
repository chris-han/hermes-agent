"""Source-scoped eligibility is separate from W1, legal authority and release."""
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import Field, TypeAdapter, model_validator
from contracts.law_provision_witness import _Pinned
from contracts.source_semantic_witness import SHA256_PATTERN


class SourceScopedSchemaEligibilityV1(_Pinned):
    schema_version: Literal['source_scoped_schema_eligibility.v1']
    claim_scope: Literal['exact_model_source_section_relation']
    state: Literal['REVIEW_REQUIRED', 'ELIGIBLE']
    predecessor_hash: str | None = Field(pattern=SHA256_PATTERN)
    review_event_ref: str | None
    review_event_hash: str | None = Field(pattern=SHA256_PATTERN)
    # For the existing independent-review path this is a distinct retained
    # review event. The bounded single-user DEVELOPMENT path may instead bind
    # the replayable dev-source-local-schema assurance artifact in the same
    # review pins; it never grants production or release authority.
    independent_review_required: Literal[True]
    author_ref: str = Field(min_length=1)
    produced_at: datetime
    # Reconstructed by the owner, never accepted as caller-supplied authority.
    pins: dict[str, Any]
    identity_bridge: dict[str, Any]
    coupled_actor_refs: tuple[str, ...] = Field(min_length=1)
    unresolved_states: dict[str, str]
    owner_hash: str = Field(pattern=SHA256_PATTERN)
    contract_hash: str = Field(pattern=SHA256_PATTERN)
    grants_global_vocabulary: Literal[False]
    grants_w1_acceptance: Literal[False]
    establishes_legal_authority: Literal[False]
    grants_release_admission: Literal[False]

    @classmethod
    def create(cls, payload):
        return super().create(TypeAdapter(dict[str, Any]).dump_python(payload, mode='json'))

    @model_validator(mode='after')
    def transition(self):
        if self.produced_at.tzinfo is None or self.produced_at.utcoffset() != timedelta(0):
            raise ValueError('eligibility requires timezone-aware UTC')
        if not self.author_ref.isascii() or not all(a.isascii() for a in self.coupled_actor_refs):
            raise ValueError('eligibility actor refs must be ASCII-stable')
        reviewed = (self.predecessor_hash, self.review_event_ref, self.review_event_hash)
        if self.state == 'REVIEW_REQUIRED' and any(v is not None for v in reviewed):
            raise ValueError('proposal cannot assert qualification review')
        if self.state == 'ELIGIBLE' and not all(reviewed):
            raise ValueError('eligible successor requires predecessor and exact independent review')
        return self
