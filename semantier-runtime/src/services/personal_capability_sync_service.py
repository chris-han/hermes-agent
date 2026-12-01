"""Bounded personal source transfer over existing immutable artifact/operation owners.

The managed ingress holds the current device authorization transaction while this
owner commits. Lost responses recover the durable ACK; imported files remain source
bytes until normal learned-Skill admission and native package checks succeed.
"""
from datetime import datetime,timezone
from uuid import uuid4

from contracts.learning_workbench import SkillArtifactVersionV1
from contracts.retained_context_items import RetainedContextItemChangeV1
from contracts.personal_capability_sync import PersonalSourceStoreV1,PersonalCapabilityTransferV1,PersonalCapabilityImportV1
from eos.artifact_hashing import content_hash


class PersonalCapabilitySyncService:
    def __init__(self,*,store):
        self.store=store

    @staticmethod
    def _scope(context):
        from services.learning_trace_evidence_service import LearningTraceEvidenceService
        return LearningTraceEvidenceService.scope(context)

    def _load(self,context,pin,model):
        value=self.store.get(**self._scope(context),artifact_ref=pin.artifact_ref,contract_type=model)
        if value is None or value.pin()!=pin:
            raise ValueError('EXACT_PERSONAL_SOURCE_REQUIRED')
        if value.owner_ref!=context.user_id:
            raise PermissionError('personal source owner mismatch')
        return value

    def _incarnation(self,context):
        scope=self._scope(context)
        request_hash=content_hash([scope,context.user_id,'personal-source-store.v1'])
        args=dict(**scope,actor_ref=context.user_id,operation='personal_source_store',request_id='incarnation',request_hash=request_hash)
        pin=self.store.get_operation_result(**args,artifact_kind=PersonalSourceStoreV1.ARTIFACT_KIND)
        if pin:
            return self._load(context,pin,PersonalSourceStoreV1)
        value=PersonalSourceStoreV1.create(**scope,owner_ref=context.user_id,incarnation=uuid4().hex,recorded_at=datetime.now(timezone.utc))
        winner=self.store.put_many_with_operation_result(artifacts=(value,),**args,result_pin=value.pin())
        return self._load(context,winner,PersonalSourceStoreV1)

    def export(self,context,*,skill_pin,context_pin,allowed_purpose,predecessor=None):
        skill=self._load(context,skill_pin,SkillArtifactVersionV1)
        note=self._load(context,context_pin,RetainedContextItemChangeV1)
        origin=note.origin or {}
        from contracts.ontology_building import ArtifactPinV1
        basis_pin=ArtifactPinV1(artifact_kind='skill_artifact_version',artifact_ref=origin.get('source_ref',''),artifact_hash=origin.get('source_hash',''))
        basis=self._load(context,basis_pin,SkillArtifactVersionV1)
        source=self._incarnation(context)
        transfer=PersonalCapabilityTransferV1.create(**self._scope(context),owner_ref=context.user_id,
            source_store_incarnation=source.incarnation,source_object_id=content_hash([skill.skill_id,note.item_ref]),
            source_revision=f'{skill.version}:{note.revision}',allowed_purpose=allowed_purpose,skill=skill,decision_context=note,context_basis=basis,
            predecessor=predecessor,recorded_at=max(skill.recorded_at,note.recorded_at))
        self.store.put(transfer)
        return transfer

    def admit_source(self,context,transfer,*,source_device_id):
        transfer=PersonalCapabilityTransferV1.model_validate(transfer.model_dump(mode='json'))
        scope=self._scope(context)
        if (transfer.organization_id,transfer.workspace_id,transfer.owner_ref)!=(context.organization_id,context.workspace_id,context.user_id):
            raise PermissionError('personal transfer author/scope mismatch')
        # Empty association means account-authenticated DEV sync, never a device claim.
        if not isinstance(source_device_id,str) or len(source_device_id)>128:
            raise ValueError('bounded device association required')
        conflict=None
        if transfer.predecessor:
            prior=self.inspect_import(context,transfer.predecessor)
            original=self.read(context,transfer.predecessor)
            if (prior.source_store_incarnation,prior.source_object_id)!=(transfer.source_store_incarnation,transfer.source_object_id):
                raise ValueError('SOURCE_PREDECESSOR_MISMATCH')
            old_skill,old_note=original.skill,original.decision_context
            if transfer.skill.version==old_skill.version and transfer.decision_context.revision==old_note.revision:
                conflict='source revision did not advance'
            elif (transfer.skill.version<old_skill.version or transfer.decision_context.revision<old_note.revision
                    or transfer.skill.version>old_skill.version+1 or transfer.decision_context.revision>old_note.revision+1):
                conflict='source revision sequence diverged'
            elif (transfer.skill.version==old_skill.version and transfer.skill!=old_skill
                    or transfer.skill.version>old_skill.version and transfer.skill.predecessor!=old_skill.pin()
                    or transfer.decision_context.revision==old_note.revision and transfer.decision_context!=old_note
                    or transfer.decision_context.revision>old_note.revision and transfer.decision_context.expected_revision!=old_note.artifact_hash):
                conflict='source predecessor bytes diverged'
        args=dict(**scope,actor_ref=context.user_id,operation='personal_capability_import',
            request_id=content_hash([transfer.source_store_incarnation,transfer.source_object_id,
                transfer.predecessor.artifact_ref if transfer.predecessor else 'root']),request_hash=transfer.artifact_hash)
        try:
            prior=self.store.get_operation_result(**args,artifact_kind=PersonalCapabilityImportV1.ARTIFACT_KIND)
            if prior:
                return self.inspect_import(context,prior)
        except ValueError as exc:
            if str(exc)!='REQUEST_CONFLICT':
                raise
            conflict='divergent bytes or successor for accepted source identity'
        if conflict:
            args.update(operation='personal_capability_conflict',request_id=transfer.artifact_hash)
        ack=PersonalCapabilityImportV1.create(**scope,owner_ref=context.user_id,transfer=transfer.pin(),
            source_store_incarnation=transfer.source_store_incarnation,source_object_id=transfer.source_object_id,
            source_revision=transfer.source_revision,source_device_id=source_device_id,
            status='CONFLICT' if conflict else 'SOURCE_IMPORTED',conflict_reason=conflict,recorded_at=datetime.now(timezone.utc))
        try:
            winner=self.store.put_many_with_operation_result(artifacts=(transfer,ack),**args,result_pin=ack.pin())
        except ValueError as exc:
            if str(exc)!='REQUEST_CONFLICT' or conflict:
                raise
            # A concurrent root/successor winner is now durable. Re-read once
            # through the same idempotency/conflict path; no effect is replayed.
            return self.admit_source(context,transfer,source_device_id=source_device_id)
        return self.inspect_import(context,winner)

    def inventory(self,context):
        """Own retained source ACKs, not a public catalog or executable permission."""
        from contracts.ontology_building import ArtifactPinV1
        values=[]
        for raw in self.store.list_artifact_pins(**self._scope(context),schema_version='personal_capability_import.v1'):
            pin=ArtifactPinV1(artifact_kind=PersonalCapabilityImportV1.ARTIFACT_KIND,
                artifact_ref=raw.artifact_ref,artifact_hash=raw.artifact_hash)
            try:
                ack=self.inspect_import(context,pin)
            except PermissionError:
                continue
            if ack.status!='SOURCE_IMPORTED':
                continue
            source=self.read(context,pin)
            values.append({'receipt':pin.model_dump(mode='json'),'source_transfer':source.pin().model_dump(mode='json'),
                'skill_id':source.skill.skill_id,'source_revision':source.source_revision,
                'source_store_incarnation':source.source_store_incarnation,'owner_ref':source.owner_ref,
                'recorded_at':source.recorded_at.isoformat()})
        return {'sources':values[:100],'has_more':len(values)>100}

    def inspect_import(self,context,pin):
        return self._load(context,pin,PersonalCapabilityImportV1)

    def read(self,context,pin):
        ack=self.inspect_import(context,pin)
        if ack.status!='SOURCE_IMPORTED':
            raise ValueError('SOURCE_CONFLICT_NOT_ADMITTED')
        return self._load(context,ack.transfer,PersonalCapabilityTransferV1)


    def propose_for_use(self,context,import_pin,*,publication,request_id):
        """Explicit proposal only; existing assessment/admission/activation remain required."""
        if publication._store is not self.store:
            raise ValueError('personal publication owner mismatch')
        source=self.read(context,import_pin)
        # Recover the exact proposal before inspecting the possibly advanced runtime.
        args=dict(**self._scope(context),actor_ref=context.user_id,operation='personal_capability_proposal',
                  request_id=request_id,request_hash=content_hash(import_pin.model_dump(mode='json')))
        old=self.store.get_operation_result(**args,artifact_kind='change_candidate')
        if old:
            return publication.inspect(context,old.artifact_ref)
        try:
            baseline=publication.capture_baseline(context,source.skill.skill_id)
        except ValueError as exc:
            if not str(exc).startswith('RUNTIME_SKILL_UNAVAILABLE: '):
                raise
            baseline=publication.capture_absent_baseline(context,source.skill.skill_id)
        content=next(file.content_bytes().decode('utf-8') for file in source.skill.files if file.relative_path=='SKILL.md')
        origin={'operation':'personal_capability_import','evidence_refs':[import_pin.model_dump(mode='json'),source.pin().model_dump(mode='json')]}
        candidate=publication.propose(context,baseline.artifact_ref,baseline.artifact_hash,content,
            'personal-source:'+request_id,origin=origin,package_files=source.skill.files)
        from contracts.ontology_building import ArtifactPinV1
        pin=ArtifactPinV1(artifact_kind='change_candidate',artifact_ref=candidate['candidate_ref'],artifact_hash=candidate['candidate_hash'])
        winner=self.store.put_many_with_operation_result(artifacts=(),**args,result_pin=pin)
        return publication.inspect(context,winner.artifact_ref)

    def approved_package(self,context,import_pin,candidate_pin,*,publication):
        """Read exact active publication paired with the original source transfer."""
        if publication._store is not self.store:
            raise ValueError('personal publication owner mismatch')
        source=self.read(context,import_pin)
        from contracts.learned_skill_publication import LearnedSkillProposalV1
        from contracts.change_candidate_v2 import ChangeCandidateV2
        candidate=publication._load(context,candidate_pin.artifact_ref,ChangeCandidateV2,candidate_pin.artifact_hash)
        proposal=next((value for value in publication._owned(context,LearnedSkillProposalV1,'learned_skill_proposal.v1')
                       if value.candidate==candidate.pin()),None)
        expected=[import_pin.model_dump(mode='json'),source.pin().model_dump(mode='json')]
        if not proposal or not proposal.origin or proposal.origin.get('operation')!='personal_capability_import' or proposal.origin.get('evidence_refs')!=expected:
            raise ValueError('EXACT_SOURCE_PUBLICATION_REQUIRED')
        view=publication.inspect(context,candidate.artifact_ref)
        if view['activation']!='active' or view['publication']!='published' or not view.get('receipt_ref'):
            raise ValueError('ACTIVE_PERSONAL_PUBLICATION_REQUIRED')
        _,version,_=publication._objects(context,candidate.artifact_ref,candidate.artifact_hash)
        if version.files!=source.skill.files or version.skill_id!=source.skill.skill_id:
            raise ValueError('EXACT_SOURCE_PUBLICATION_REQUIRED')
        return {'source_import':import_pin.model_dump(mode='json'),'source_transfer':source.model_dump(mode='json'),
                'candidate':candidate.pin().model_dump(mode='json'),
                'publication':{'artifact_kind':'learned_skill_publication_receipt','artifact_ref':view['receipt_ref'],'artifact_hash':view['receipt_hash']},
                'approved_version':version.model_dump(mode='json')}

    def wingman_context(self,context,import_pin,candidate_pin,*,publication):
        """Freeze selected admitted bytes for an existing authorized Wingman turn.

        This is context data, not delegation authority or premium execution rights.
        Replay consumes the committed snapshot without querying a newer publication.
        """
        import json
        package=self.approved_package(context,import_pin,candidate_pin,publication=publication)
        from contracts.learning_workbench import SkillArtifactVersionV1
        version=SkillArtifactVersionV1.model_validate(package['approved_version'])
        skill_text=next(file.content_bytes().decode('utf-8') for file in version.files if file.relative_path=='SKILL.md')
        data={'package':package,'skill_text':skill_text}
        snapshot={'kind':'personal-capability-context.v1',**data,'context_hash':content_hash(data)}
        if len(json.dumps(snapshot,ensure_ascii=True,separators=(',',':')))>800000:
            raise ValueError('PERSONAL_WINMAN_CONTEXT_TOO_LARGE')
        return snapshot
