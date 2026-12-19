"""Exact personal source transfers; import is neither Skill activation nor execution evidence."""
from datetime import datetime
from pathlib import PurePosixPath
from typing import Literal
from pydantic import Field, model_validator

from contracts.learning_workbench import SkillArtifactVersionV1
from contracts.retained_context_items import RetainedContextItemChangeV1
from contracts.ontology_building import ArtifactPinV1
from contracts.semantic_kernel import _ContentAddressed
from eos.artifact_hashing import content_hash


class PersonalSourceStoreV1(_ContentAddressed):
    ARTIFACT_KIND='personal_source_store'
    schema_version: Literal['personal_source_store.v1']='personal_source_store.v1'
    organization_id: str
    workspace_id: str
    owner_ref: str
    incarnation: str=Field(pattern=r'^[a-f0-9]{32}$')
    recorded_at: datetime


class PersonalCapabilityTransferV1(_ContentAddressed):
    ARTIFACT_KIND='personal_capability_transfer'
    schema_version: Literal['personal_capability_transfer.v1']='personal_capability_transfer.v1'
    organization_id: str
    workspace_id: str
    owner_ref: str
    source_store_incarnation: str=Field(pattern=r'^[a-f0-9]{32}$')
    source_object_id: str
    source_revision: str
    allowed_purpose: Literal['personal_capability_reuse']
    skill: SkillArtifactVersionV1
    decision_context: RetainedContextItemChangeV1
    context_basis: SkillArtifactVersionV1
    predecessor: ArtifactPinV1 | None=None
    recorded_at: datetime

    @model_validator(mode='after')
    def exact_source(self):
        scope=(self.organization_id,self.workspace_id,self.owner_ref)
        if any((obj.organization_id,obj.workspace_id,obj.owner_ref)!=scope for obj in (self.skill,self.decision_context,self.context_basis)):
            raise ValueError('source author/scope mismatch')
        identity=content_hash([self.skill.skill_id,self.decision_context.item_ref])
        if self.source_object_id!=identity or self.source_revision!=f'{self.skill.version}:{self.decision_context.revision}':
            raise ValueError('logical source identity mismatch')
        origin=self.decision_context.origin or {}
        if (origin.get('source_ref'),origin.get('source_hash'))!=(self.context_basis.artifact_ref,self.context_basis.artifact_hash):
            raise ValueError('decision context requires exact original source')
        if not self.decision_context.content:
            raise ValueError('suppressed context cannot be transferred')
        if self.predecessor and self.predecessor.artifact_kind!='personal_capability_import':
            raise ValueError('predecessor must pin a durable import acknowledgement')
        if not self.skill.files or any(len(version.files)>128 for version in (self.skill,self.context_basis)):
            raise ValueError('bounded selected Skill package required')
        total=0
        seen=set()
        for file in (*self.skill.files,*self.context_basis.files):
            path=PurePosixPath(file.relative_path)
            parts=[part.casefold() for part in path.parts]
            if (any(p.startswith('.env') or p in {'.aws','.ssh','credentials','credentials.json','sessions','state.db','auth.db'} for p in parts)
                    or path.suffix.casefold() in {'.db','.sqlite','.sqlite3','.pem','.key','.pfx'}
                    or path.name.casefold().endswith(('-wal','-shm','.wal','.lock'))):
                raise ValueError('credential/database/runtime files cannot be transferred')
            if (file.relative_path,file.content_hash) not in seen:
                total+=len(file.content_bytes())
                seen.add((file.relative_path,file.content_hash))
        if total>1048576 or len(self.decision_context.model_dump_json().encode())>32768:
            raise ValueError('personal transfer exceeds bounded payload')
        return self


class PersonalCapabilityImportV1(_ContentAddressed):
    ARTIFACT_KIND='personal_capability_import'
    schema_version: Literal['personal_capability_import.v1']='personal_capability_import.v1'
    organization_id: str
    workspace_id: str
    owner_ref: str
    transfer: ArtifactPinV1
    source_store_incarnation: str
    source_object_id: str
    source_revision: str
    source_device_id: str
    status: Literal['SOURCE_IMPORTED','CONFLICT']
    conflict_reason: str | None=None
    activation: Literal['not_activated']='not_activated'
    recorded_at: datetime


PERSONAL_CAPABILITY_ARTIFACT_MODELS={
    'personal_source_store.v1':PersonalSourceStoreV1,
    'personal_capability_transfer.v1':PersonalCapabilityTransferV1,
    'personal_capability_import.v1':PersonalCapabilityImportV1,
}
