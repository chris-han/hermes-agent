"""Exact DEVELOPMENT compilation eligibility; no institutional or W1 authority."""
from datetime import datetime, timedelta
from typing import Any, Literal
from pydantic import Field, TypeAdapter, model_validator
from contracts.law_provision_witness import _Pinned
from contracts.source_semantic_witness import SHA256_PATTERN


class DevSourceLocalSchemaEligibilityV1(_Pinned):
    schema_version: Literal['dev_source_local_schema_eligibility.v1']
    state: Literal['DEV_ELIGIBLE']
    development_only: Literal[True]
    independent_legal_review: Literal[False]
    grants_w1_acceptance: Literal[False]
    establishes_legal_authority: Literal[False]
    grants_release_admission: Literal[False]
    author_ref: str = Field(pattern=r'^agent:[A-Za-z0-9._:/@+\-]+$')
    operator_ref: str = Field(pattern=r'^user:.+$')
    reviewer_kind: Literal['delegated_ai']
    rationale: str = Field(min_length=1)
    produced_at: datetime
    pins: dict[str, Any]
    identity_bridge: dict[str, Any]
    coupled_actor_refs: tuple[str, ...]
    unresolved_states: dict[str, str]
    profile_successor: dict[str, Any]
    profile_successor_hash: str = Field(pattern=SHA256_PATTERN)
    dimension_coverage: dict[str, dict[str, str]]
    bridge_owner_hash: str = Field(pattern=SHA256_PATTERN)
    bridge_contract_hash: str = Field(pattern=SHA256_PATTERN)
    owner_hash: str = Field(pattern=SHA256_PATTERN)
    contract_hash: str = Field(pattern=SHA256_PATTERN)

    @classmethod
    def create(cls, payload):
        return super().create(TypeAdapter(dict[str, Any]).dump_python(payload, mode='json'))

    @model_validator(mode='after')
    def utc(self):
        if self.produced_at.tzinfo is None or self.produced_at.utcoffset() != timedelta(0):
            raise ValueError('DEV eligibility requires timezone-aware UTC')
        return self
