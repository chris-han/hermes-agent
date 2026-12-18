"""Bounded managed-review adapter for a native Desktop plugin, not a general proxy."""
import base64
import hashlib
import platform
from urllib.parse import urlsplit, quote
from uuid import uuid4

import httpx

from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from contracts.normative_semantics import NormativeSemanticCandidateSetV1
from contracts.tender_review import (
    TenderDocumentRevisionLinkV1, TenderReviewRecordCommandV1, TenderReviewRecordV1,
)
from contracts.tender_dev_preview import TenderDevPreviewV1
from services.tender_native_dev_execution import open_dev_knowledge_pack, replay_native_preview
from eos.artifact_hashing import canonical_json, content_hash
from contracts.ontology_validation import CompiledRulePlanV1
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator
from services.tender_advisory_execution import verify_tender_advisory_epoch


def _pin(kind, value, prefix):
    return dict(artifact_kind=kind, artifact_ref=value[prefix+'_ref'], artifact_hash=value[prefix+'_hash'])


def _published_observations(package, *, plan, target_evidence_ref, scope):
    """Resolve only a projection receipt bound to this plan and selected source occurrence."""
    from contracts.tender_observed_facts_projection import TenderObservedFactsProjectionReceiptV1
    from services.tender_observed_facts_projection_service import TenderObservedFactsProjectionService

    plan_pin = ArtifactPinV1(artifact_kind='compiled_rule_plan', artifact_ref=plan.plan_ref,
        artifact_hash=plan.plan_hash)
    required = TenderObservedFactsProjectionService.required_fact_refs(plan)
    matches = []
    for entry in package['artifacts']:
        if entry.get('artifact_kind') != 'tender_observed_facts_projection_receipt':
            continue
        try:
            projection = TenderObservedFactsProjectionReceiptV1.model_validate(entry.get('payload'))
        except (TypeError, ValueError) as exc:
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_INVALID') from exc
        projection_pin = projection.pin()
        if (entry.get('artifact_ref'), entry.get('artifact_hash'), entry.get('schema_version')) != (
                projection_pin.artifact_ref, projection_pin.artifact_hash, projection.schema_version):
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_PIN_MISMATCH')
        selected = tuple(pin for pin in projection.target_evidence
            if pin.artifact_kind == 'evidence' and pin.artifact_ref == target_evidence_ref)
        if not selected:
            continue
        if (len(selected) != 1 or (projection.organization_id, projection.workspace_id) !=
                (scope['organization_id'], scope['workspace_id']) or projection.compiled_plan != plan_pin or
                projection.subject_binding is None or projection.subject_binding.occurrence_evidence != selected[0] or
                projection.required_fact_refs != required):
            raise ValueError('NATIVE_TENDER_FACT_PROJECTION_MISMATCH')
        facts_entries = [candidate for candidate in package['artifacts']
            if candidate.get('artifact_kind') == projection.observed_facts.artifact_kind
            and candidate.get('artifact_ref') == projection.observed_facts.artifact_ref
            and candidate.get('artifact_hash') == projection.observed_facts.artifact_hash]
        if len(facts_entries) != 1:
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_ARTIFACT_MISMATCH')
        facts_entry = facts_entries[0]
        try:
            facts = ObservedFactsV1.model_validate(facts_entry.get('payload'))
        except (TypeError, ValueError) as exc:
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_INVALID') from exc
        if (facts_entry.get('schema_version') != facts.schema_version or
                (facts.facts_ref, facts.facts_hash) !=
                (projection.observed_facts.artifact_ref, projection.observed_facts.artifact_hash) or
                (facts.organization_id, facts.workspace_id) !=
                (scope['organization_id'], scope['workspace_id']) or
                set(facts.facts) != set(required) - set(projection.unresolved_fact_refs) or
                tuple(facts.evidence_refs) != tuple(pin.artifact_ref for pin in projection.target_evidence)):
            raise ValueError('NATIVE_TENDER_OBSERVED_FACTS_MISMATCH')
        matches.append((facts, projection_pin))
    if len(matches) > 1:
        raise ValueError('NATIVE_TENDER_FACT_PROJECTION_AMBIGUOUS')
    if not matches:
        return None, None
    facts, projection_pin = matches[0]
    return facts, projection_pin.model_dump(mode='json')


def verify_published_tender_pack(package, release_pin):
    """Validate the downloaded package bytes against the selected release."""
    if not isinstance(package, dict) or set(package) != {'schema_version','release_pin','artifacts','package_hash'}:
        raise ValueError('NATIVE_TENDER_PACK_SCHEMA_INVALID')
    unsigned = {key: package[key] for key in ('schema_version','release_pin','artifacts')}
    if package.get('schema_version') != 'tender_knowledge_pack.v1' or package.get('package_hash') != content_hash(canonical_json(unsigned)):
        raise ValueError('NATIVE_TENDER_PACK_HASH_MISMATCH')
    if package.get('release_pin') != release_pin or release_pin.get('artifact_kind') != 'ontology_release_bundle':
        raise ValueError('NATIVE_TENDER_RELEASE_PIN_MISMATCH')


def evaluate_verified_published_tender_pack(package, *, release_pin, imported, target_evidence_ref, scope):
    """Evaluate the exact admitted plan and selected evidence in the local Runtime."""
    if (not imported.get('verified') or imported.get('release_pin') != release_pin
            or imported.get('runtime') != 'shared-semantier-runtime'):
        raise ValueError('NATIVE_TENDER_PACK_ADMISSION_FAILED')
    plan_entry, = (entry for entry in package['artifacts']
                   if entry.get('artifact_kind') == imported['compiled_plan_pin']['artifact_kind']
                   and entry.get('artifact_ref') == imported['compiled_plan_pin']['artifact_ref']
                   and entry.get('artifact_hash') == imported['compiled_plan_pin']['artifact_hash'])
    plan = CompiledRulePlanV1.model_validate(plan_entry['payload'])
    if (plan.plan_ref, plan.plan_hash) != (imported['compiled_plan_pin']['artifact_ref'],
                                           imported['compiled_plan_pin']['artifact_hash']):
        raise ValueError('NATIVE_TENDER_COMPILED_PLAN_PIN_MISMATCH')
    if (plan.organization_id, plan.workspace_id) != (scope['organization_id'], scope['workspace_id']):
        raise PermissionError('NATIVE_TENDER_COMPILED_PLAN_SCOPE_MISMATCH')
    candidate_entry, = (entry for entry in package['artifacts']
        if entry.get('artifact_kind') == 'normative_semantic_candidate_set'
        and entry.get('artifact_ref') == plan.candidate_set_ref
        and entry.get('artifact_hash') == plan.candidate_set_hash)
    candidate = NormativeSemanticCandidateSetV1.model_validate(candidate_entry['payload'])
    epoch = RuntimeExecutionEpochV1.model_validate(imported.get('execution_epoch'))
    verify_tender_advisory_epoch(
        epoch, plan=plan, release_ref=release_pin['artifact_ref'],
        canonical_source_ir_hash=candidate.canonical_source_ir_hash,
    )
    evaluated_at = epoch.business_effective_at
    evidence_refs = (target_evidence_ref,)
    observed, facts_projection_pin = _published_observations(
        package, plan=plan, target_evidence_ref=target_evidence_ref, scope=scope)
    if observed is None:
        observed = ObservedFactsV1.create(organization_id=plan.organization_id,
            workspace_id=plan.workspace_id, facts={}, evidence_refs=evidence_refs,
            frozen_at=evaluated_at)
    native = DeterministicRuleEvaluator().evaluate_rules(plan=plan,
        execution_epoch=epoch, observed_facts=observed,
        target_evidence_refs=evidence_refs, evaluated_at=evaluated_at)
    return dict(
        runtime='embedded-semantier', implementation='services.deterministic_rule_evaluator.DeterministicRuleEvaluator',
        release_pin=release_pin, compiled_plan_pin=imported['compiled_plan_pin'],
        package_hash=package['package_hash'], target_evidence_ref=target_evidence_ref,
        facts_projection_pin=facts_projection_pin,
        observed_facts_pin=native.observed_facts.model_dump(mode='json') if facts_projection_pin else None,
        evaluated_at=native.evaluated_at, execution_epoch_pin=epoch.pin().model_dump(mode='json'),
        rule_evaluations=[item.model_dump(mode='json') for item in native.rule_evaluations],
        justifications=[item.model_dump(mode='json') for item in native.justifications],
        rule_outcomes=[{'rule_id': item.rule_id, 'outcome': item.outcome}
                       for item in native.rule_evaluations],
    )


class NativeTenderDevSession:
    def __init__(self, origin, *, via_workspace=False, transport=None):
        parsed = urlsplit(origin)
        if (parsed.scheme not in {'https','http'} or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in {'','/'} or parsed.query or parsed.fragment
            or (parsed.scheme == 'http' and parsed.hostname not in {'127.0.0.1','localhost','::1'})):
            raise ValueError('NATIVE_DEV_TRUSTED_RUNTIME_ORIGIN_REQUIRED')
        self.origin = origin.rstrip('/')
        self._via_workspace = via_workspace
        self._client = httpx.Client(base_url=self.origin, transport=transport, timeout=60,
            follow_redirects=False, trust_env=False,
            headers={'Origin':self.origin,'X-Semantier-Csrf':'1','User-Agent':'SemantierTenderDesktop/DEV'})
        self.scope = None
        self.session_ref = None
        self.sessions = []
        self.previews = {}

    def close(self):
        self.scope = None
        self.session_ref = None
        self.previews.clear()
        self._client.cookies.clear()
        self._client.close()

    def _request(self, method, path, **kwargs):
        headers = dict(kwargs.pop('headers', {}))
        if self.session_ref:headers['X-Workbench-Session-Ref'] = self.session_ref
        if self._via_workspace:
            if path == '/sessions':
                path = '/api/semantier-proxy/api/sessions'
            elif path.startswith(('/api/tender-review/', '/api/workbench/')):
                path = '/api/semantier-proxy' + path
        response = self._client.request(method, path, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    @staticmethod
    def _identity(auth):
        if not auth.get('authenticated'):
            raise PermissionError('NATIVE_DEV_MANAGED_SIGN_IN_REQUIRED')
        scope = dict(organization_id=auth.get('organization_id'), workspace_id=auth.get('user',{}).get('workspace_id'),
            user_id=auth.get('user',{}).get('user_id'))
        if not all(scope.values()):raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_REQUIRED')
        return scope

    def _authorize(self):
        if self.scope is None:raise PermissionError('NATIVE_DEV_MANAGED_SIGN_IN_REQUIRED')
        current = self._identity(self._request('GET','/auth/context').json())
        if current != self.scope:
            self.scope = None
            self.previews.clear()
            self._client.cookies.clear()
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_CHANGED')

    def connect(self, login, password):
        self.scope = None
        self.session_ref = None
        self.sessions = []
        self.previews.clear()
        self._client.cookies.clear()
        self._request('POST','/auth/password/login',json=dict(login=login,password=password))
        scope = self._identity(self._request('GET','/auth/context').json())
        sessions = self._request('GET','/sessions',params={'limit':500}).json()
        if self._via_workspace:
            sessions = sessions.get('sessions') if isinstance(sessions, dict) else None
            if not isinstance(sessions, list) or any(
                not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']
                for row in sessions
            ):
                raise ValueError('NATIVE_TENDER_WORKSPACE_SESSION_LIST_INVALID')
            sessions = [dict(row, key=row['id']) for row in sessions]
        self.scope = scope
        self.sessions = sessions
        return dict(scope=self.scope,sessions=self.sessions,authority='DEVELOPMENT / NOT LEGALLY CERTIFIED')

    def select(self, session_ref):
        self._authorize()
        if session_ref not in {row['key'] for row in self.sessions}:
            raise ValueError('NATIVE_DEV_SESSION_NOT_LISTED')
        self.session_ref = session_ref
        self.previews.clear()
        return self.context()

    def context(self):
        self._authorize()
        if not self.session_ref:raise ValueError('NATIVE_DEV_SESSION_REQUIRED')
        context = self._request('GET','/api/tender-review/context').json()
        models, previews = [], []
        if not self._via_workspace:
            models = self._request('GET','/api/tender-review/dev-models').json()
            previews = self._request('GET','/api/tender-review/dev-previews').json()
        self.previews = {p['preview_ref']:p for p in previews}
        return dict(scope=self.scope,session_ref=self.session_ref,context=context,models=models,previews=previews)

    def law_pack_inventory(self, *, included=False):
        self._authorize()
        path = "default-law-pack" if included else "admitted-law-packs"
        value = self._request('GET', '/api/tender-review/' + path).json()
        self._authorize()
        return value

    def catalog_coverage(self):
        self._authorize()
        payload = self._request("GET", "/api/scheduled-work").json()
        latest = {}
        reviews = {}
        for series in payload["items"]:
            for occurrence in (series, *series.get("occurrences", [])):
                result = occurrence.get("result") or {}
                if result.get("schema_version") != "china_law_catalog_result.v1":
                    continue
                for observation in result["catalogs"]:
                    if (observation["organization_id"], observation["workspace_id"]) != (
                        self.scope["organization_id"], self.scope["workspace_id"],
                    ):
                        raise PermissionError("NATIVE_DEV_CATALOG_SCOPE_MISMATCH")
                    key = (observation["source_mode"], observation["catalog_key"])
                    previous = latest.get(key)
                    if previous is None or observation["attempted_at"] > previous["attempted_at"]:
                        latest[key] = observation
                for review in result.get("revision_work", []):
                    if any(review["observation_pin"] == row.get("observation_pin") for row in result["catalogs"]):
                        reviews[review["work_id"]] = review
        return {"catalogs": list(latest.values()), "revision_work": list(reviews.values())}

    def saved_comparisons(self, pin=None):
        self._authorize()
        params = {"comparison_ref": pin["artifact_ref"], "hash": pin["artifact_hash"]} if pin else None
        return self._request('GET', '/api/tender-review/dev-scenario-comparison', params=params).json()

    def save_comparison(self, command):
        self._authorize()
        return self._request('POST', '/api/tender-review/dev-scenario-comparison/save', json=command).json()

    def compare_scenarios(self, command):
        self._authorize()
        return self._request('POST', '/api/tender-review/dev-scenario-comparison', json=command).json()

    def evaluate(self, *, cursor_ref, expected_material_context_revision, target_artifact_pin, preparation_pin,
                 model_pin, binding_hash, subject, observations, observation_kind, observation_note, weighted_scenario=None, decision_intent=()):
        current = self.context()
        context = current['context']
        if (context['cursor_ref'] != cursor_ref or context['material_context_revision'] != expected_material_context_revision
            or context['target_artifact_pin'] != target_artifact_pin or context['preparation_pin'] != preparation_pin):
            raise ValueError('NATIVE_DEV_STALE_CONTEXT')
        model = next((m for m in current['models'] if m['model_pin']==model_pin), None)
        if model is None or model['binding_hash'] != binding_hash:
            raise ValueError('NATIVE_DEV_STALE_MODEL_BINDING')
        execution = self._request('GET','/api/tender-review/dev-model-execution',params={
            'model_ref':model_pin['artifact_ref'],'model_hash':model_pin['artifact_hash'],'binding_hash':binding_hash}).json()
        plan = open_dev_knowledge_pack(execution, expected_binding=model, scope=self.scope)
        body = {k:context[k] for k in ('cursor_ref','target_artifact_pin','preparation_pin')}
        body.update(expected_material_context_revision=context['material_context_revision'],model_pin=model_pin,
            binding_hash=binding_hash,subject=subject,observations=observations,observation_kind=observation_kind,
            observation_note=observation_note,request_id='native-dev:'+uuid4().hex)
        if weighted_scenario is not None:
            body['weighted_scenario'] = weighted_scenario
        if decision_intent:
            body['decision_intent'] = decision_intent
        preview = self._request('POST','/api/tender-review/dev-previews',json=body).json()
        result = replay_native_preview(plan,preview,scope=self.scope,
            model_pin=model_pin,binding_hash=binding_hash)
        self.previews[preview['preview_ref']] = preview
        return dict(preview=preview,native_execution=dict(result,package_hash=execution['package_hash'],host_platform=platform.system(),
            implementation='services.deterministic_rule_evaluator.DeterministicRuleEvaluator'))

    def import_docx(self, *, filename, content_base64, cursor_ref, expected_material_context_revision):
        """Byte ingress via governed upload/preparation/binding; never a host path."""
        import base64
        import hashlib
        import json
        if not filename.lower().endswith('.docx') or '/' in filename or chr(92) in filename:
            raise ValueError('NATIVE_DEV_DOCX_FILENAME_REQUIRED')
        data = base64.b64decode(content_base64, validate=True)
        if not data or len(data) > 20 * 1024 * 1024:
            raise ValueError('NATIVE_DEV_DOCX_SIZE_LIMIT')
        self._authorize()
        context = self._request('GET', '/api/tender-review/context').json()
        if context['cursor_ref'] != cursor_ref or context['material_context_revision'] != expected_material_context_revision:
            raise ValueError('NATIVE_DEV_STALE_CONTEXT')
        def projection():
            return self._request('GET', '/api/workbench/artifacts', params={'cursor_ref': cursor_ref}).json()
        def request_fields():
            ref = 'native-import:' + uuid4().hex
            return dict(request_id=ref, idempotency_key=ref, ingress='DIRECT')
        current = projection()
        mime = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        command = dict(**request_fields(), schema_version='upload_workspace_artifact_command.v1',
            expected_collection_revision=current['collection_revision'], original_name=filename,
            declared_media_type=mime, byte_length=len(data), byte_hash='sha256:' + hashlib.sha256(data).hexdigest())
        uploaded = self._request('POST', '/api/workbench/artifacts', params={'cursor_ref': cursor_ref},
            data={'command': json.dumps(command)}, files={'file': (filename, data, mime)}).json()
        artifact = uploaded['artifact_pin']
        current = projection()
        previous = next((p for p in current['preparations'] if p['artifact_pin'] == artifact and p['purpose'] == 'RUNTIME_TARGET'), None)
        prepared = self._request('POST', '/api/workbench/artifacts/prepare', params={'cursor_ref': cursor_ref},
            json=dict(**request_fields(), schema_version='prepare_workspace_artifact_command.v1',
                artifact_pin=artifact, purpose='RUNTIME_TARGET',
                expected_preparation_pin=None if previous is None else dict(artifact_kind='workspace_artifact_preparation', artifact_ref=previous['preparation_ref'], artifact_hash=previous['preparation_hash']),
                expected_preparation_revision=None if previous is None else previous['revision'])).json()
        if prepared['outcome'] != 'READY':
            raise ValueError('NATIVE_DEV_SOURCE_PREPARATION_UNAVAILABLE')
        current = projection()
        if current['cursor_ref'] != cursor_ref or current['material_context_revision'] != expected_material_context_revision:
            raise ValueError('NATIVE_DEV_STALE_CONTEXT')
        target = current['workspace_runtime_target_head']
        self._request('PUT', '/api/workbench/artifact-bindings/RUNTIME/TARGET', json=dict(
            **request_fields(), schema_version='bind_lifecycle_artifact_command.v1', artifact_pin=artifact,
            preparation_pin=prepared['preparation_pin'], lifecycle='RUNTIME', role='TARGET',
            cursor_ref=cursor_ref, expected_projection_hash=current['material_projection_hash'],
            expected_material_context_revision=current['material_context_revision'], expected_collection_revision=current['collection_revision'],
            expected_binding_set_pin=dict(artifact_kind='lifecycle_artifact_binding_set', artifact_ref=target['binding_set_ref'], artifact_hash=target['binding_set_hash']),
            expected_binding_set_revision=target['revision'], insert_at=None, select_after_bind=False,
            expected_selection_pin=None, expected_selection_revision=None))
        self.previews.clear()
        return self.context()

    def propose_documentary_change(self, command):
        self._authorize()
        if not self.session_ref:
            raise ValueError('NATIVE_DEV_SESSION_REQUIRED')
        if (command.action != 'PROPOSE_CHANGE' or command.status != 'RECORDED'
            or command.subject.kind != 'SOURCE_OCCURRENCE' or not command.proposed_replacement.strip()
            or command.dev_preview_pin is not None or command.professional_assessment_pin is not None
            or command.supporting_citations is not None or command.requested_material):
            raise ValueError('NATIVE_DOCUMENTARY_PROPOSAL_REQUIRED')
        response = self._request('POST', '/api/tender-review/records', json=command.model_dump(mode='json')).json()
        value = TenderReviewRecordV1.model_validate(response)
        if (value.organization_id, value.workspace_id) != (self.scope['organization_id'], self.scope['workspace_id']):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        self._authorize()
        return value.model_dump(mode='json')

    def save_review_record(self, command):
        """Persist one exact, attributed documentary opinion through Core."""
        self._authorize()
        if not self.session_ref:
            raise ValueError('NATIVE_DEV_SESSION_REQUIRED')
        command = TenderReviewRecordCommandV1.model_validate(command)
        if command.status != 'RECORDED' or command.action is None:
            raise ValueError('NATIVE_TENDER_RECORDED_OPINION_REQUIRED')
        current = self._request('GET', '/api/tender-review/context').json()
        if (command.cursor_ref != current.get('cursor_ref')
            or command.expected_material_context_revision != current.get('material_context_revision')
            or command.target_artifact_pin.model_dump(mode='json') != current.get('target_artifact_pin')
            or command.preparation_pin.model_dump(mode='json') != current.get('preparation_pin')):
            raise ValueError('NATIVE_DEV_STALE_CONTEXT')
        response = self._request('POST', '/api/tender-review/records',
            json=command.model_dump(mode='json'))
        value = TenderReviewRecordV1.model_validate(response.json())
        if (value.organization_id, value.workspace_id) != (
            self.scope['organization_id'], self.scope['workspace_id'],
        ):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        if value.session_ref not in (current.get('session_ref'), current.get('requested_session_ref')):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SESSION_MISMATCH')
        if value.target_artifact_pin != command.target_artifact_pin or value.subject != command.subject:
            raise ValueError('NATIVE_DEV_REVIEW_RECORD_MISMATCH')
        self._authorize()
        return value.model_dump(mode='json')

    def save(self, *, preview_pin, user_note, expected_head_pin, action="LEAVE_UNRESOLVED", requested_material=""):
        if action not in {"LEAVE_UNRESOLVED", "REQUEST_MATERIAL"}:
            raise ValueError("NATIVE_DEV_REVIEW_ACTION_REQUIRED")
        self._authorize()
        pin = ArtifactPinV1.model_validate(preview_pin)
        preview = self.previews.get(pin.artifact_ref)
        if pin.artifact_kind != 'tender_dev_preview' or preview is None or preview['preview_hash'] != pin.artifact_hash:
            raise ValueError('NATIVE_DEV_EXACT_PREVIEW_REQUIRED')
        context = self._request('GET','/api/tender-review/context').json()
        body = {k:context[k] for k in ('cursor_ref','target_artifact_pin','preparation_pin')}
        request = 'native-review:'+uuid4().hex
        body.update(request_id=request,idempotency_key=request,expected_material_context_revision=context['material_context_revision'],
            subject=preview['subject'],expected_head_pin=expected_head_pin,dev_preview_pin=preview_pin,status='RECORDED',
            action=action,user_note=user_note,proposed_replacement='',requested_material=requested_material)
        value = self._request('POST','/api/tender-review/records',json=body).json()
        return TenderReviewRecordV1.model_validate(value).model_dump(mode='json')

    def reopen(self, pin):
        self._authorize()
        pin = ArtifactPinV1.model_validate(pin)
        if pin.artifact_kind == 'tender_dev_preview':
            if not self.session_ref:
                raise ValueError('NATIVE_DEV_SESSION_REQUIRED')
            context = self._request('GET', '/api/tender-review/context').json()
            canonical_session = context.get('session_ref')
            if not canonical_session or self.session_ref not in (
                canonical_session, context.get('requested_session_ref'),
            ):
                raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
            value = self._request('GET', '/api/tender-review/dev-previews', params={
                'preview_ref': pin.artifact_ref, 'hash': pin.artifact_hash,
            }).json()
            preview = TenderDevPreviewV1.model_validate(value)
            if (preview.organization_id, preview.workspace_id, preview.session_ref) != (
                self.scope['organization_id'], self.scope['workspace_id'], canonical_session,
            ):
                raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
            if preview.pin() != pin:
                raise ValueError('NATIVE_DEV_EXACT_PREVIEW_REQUIRED')
            return preview.model_dump(mode='json')
        if pin.artifact_kind not in {'tender_review_record','tender_review_report'}:
            raise ValueError('NATIVE_DEV_REVIEW_PIN_REQUIRED')
        kind = 'records' if pin.artifact_kind=='tender_review_record' else 'reports'
        value = self._request('GET','/api/tender-review/'+kind+'/'+quote(pin.artifact_ref,safe=''),
            params={'hash':pin.artifact_hash}).json()
        # The server remains the report/version authority; do not reconstruct it.
        if (value.get('organization_id'),value.get('workspace_id')) != (self.scope['organization_id'],self.scope['workspace_id']):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        return value

    def report(self, record_pin):
        self._authorize()
        record = self.reopen(record_pin)
        context = self._request('GET','/api/tender-review/context').json()
        if (record.get('session_ref') not in (context.get('session_ref'), context.get('requested_session_ref'))
                or record.get('target_artifact_pin') != context.get('target_artifact_pin')
                or record.get('preparation_pin') != context.get('preparation_pin')):
            raise ValueError('NATIVE_DEV_STALE_CONTEXT')
        request = 'native-report:'+uuid4().hex
        body = dict(request_id=request,idempotency_key=request,target_artifact_pin=record['target_artifact_pin'],
            preparation_pin=record['preparation_pin'],review_record_pins=[record_pin],episode_pin=None,
            expected_material_context_revision=context['material_context_revision'],predecessor_report_pin=None)
        report = self._request('POST','/api/tender-review/reports',json=body).json()
        if ((report.get('organization_id'), report.get('workspace_id')) !=
                (self.scope['organization_id'], self.scope['workspace_id'])):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        if (report.get('session_ref') not in (context.get('session_ref'), context.get('requested_session_ref'))
                or report.get('target_artifact_pin') != record.get('target_artifact_pin')
                or report.get('preparation_pin') != record.get('preparation_pin')
                or report.get('review_record_pins') != [record_pin]):
            raise ValueError('NATIVE_DEV_REVIEW_REPORT_MISMATCH')
        self._authorize()
        return report

    def revision_report(self, *, document_revision, legal_verification_status, record_pin=None):
        """Save a professional successor report without invoking legal automation."""
        self._authorize()
        revision = TenderDocumentRevisionLinkV1.model_validate(document_revision)
        if legal_verification_status not in {
                'UNAVAILABLE_NO_ELIGIBLE_LAW_PACK', 'UNSUPPORTED', 'NOT_RUN'}:
            raise ValueError('NATIVE_DEV_NON_EVALUATED_LEGAL_STATUS_REQUIRED')
        context = self._request('GET', '/api/tender-review/context').json()
        canonical_session = context.get('session_ref')
        if not canonical_session or self.session_ref not in (
                canonical_session, context.get('requested_session_ref')):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        if record_pin is None:
            records = []
        else:
            pin = ArtifactPinV1.model_validate(record_pin)
            if pin.artifact_kind != 'tender_review_record':
                raise ValueError('NATIVE_DEV_REVIEW_RECORD_PIN_REQUIRED')
            record = self.reopen(pin.model_dump(mode='json'))
            if (record.get('session_ref') not in (canonical_session, context.get('requested_session_ref'))
                    or record.get('target_artifact_pin') != context.get('target_artifact_pin')
                    or record.get('preparation_pin') != context.get('preparation_pin')):
                raise ValueError('NATIVE_DEV_STALE_CONTEXT')
            records = [pin.model_dump(mode='json')]
        request = 'native-revision-report:' + uuid4().hex
        body = dict(
            request_id=request, idempotency_key=request,
            target_artifact_pin=context['target_artifact_pin'],
            preparation_pin=context['preparation_pin'], review_record_pins=records,
            episode_pin=None,
            expected_material_context_revision=context['material_context_revision'],
            predecessor_report_pin=None, document_revision=revision.model_dump(mode='json'),
            legal_verification_status=legal_verification_status,
        )
        report = self._request('POST', '/api/tender-review/reports', json=body).json()
        if ((report.get('organization_id'), report.get('workspace_id')) !=
                (self.scope['organization_id'], self.scope['workspace_id'])):
            raise PermissionError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
        if (report.get('schema_version') != 'tender_review_report.v3'
                or report.get('session_ref') not in (canonical_session, context.get('requested_session_ref'))
                or report.get('target_artifact_pin') != context.get('target_artifact_pin')
                or report.get('preparation_pin') != context.get('preparation_pin')
                or report.get('review_record_pins') != records
                or report.get('document_revision') != revision.model_dump(mode='json')
                or report.get('legal_verification_status') != legal_verification_status
                or report.get('admitted_advisory') is not None or report.get('episode_pin') is not None):
            raise ValueError('NATIVE_DEV_REVISION_REPORT_MISMATCH')
        self._authorize()
        return report

    def export(self, report_pin):
        self._authorize()
        report = self.reopen(report_pin)
        if report.get('episode_pin') or report.get('native_finding_inventory'):
            raise ValueError('NATIVE_DEV_DOCUMENTARY_REPORT_REQUIRED')
        derivative = self._request('POST','/api/tender-review/docx',json=report_pin).json()
        ref = quote(derivative['derivative_ref'],safe='')
        raw = self._request('GET','/api/tender-review/docx/'+ref+'/download',
            params={'hash':derivative['derivative_hash']}).content
        digest = 'sha256:'+hashlib.sha256(raw).hexdigest()
        if digest != derivative['content_hash']:raise ValueError('NATIVE_DEV_DOCX_HASH_MISMATCH')
        return dict(derivative=derivative,content_hash=digest,filename='tender-development-'+digest[7:23]+'.docx',
            media_type='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            content_base64=base64.b64encode(raw).decode('ascii'))

    def download_published_pack(self, *, release_pin):
        """Fetch one exact published pack through the authenticated Runtime owner."""
        self._authorize()
        pin = ArtifactPinV1.model_validate(release_pin)
        if pin.artifact_kind != 'ontology_release_bundle':
            raise ValueError('NATIVE_TENDER_RELEASE_PIN_REQUIRED')
        value = pin.model_dump(mode='json')
        path = '/api/tender-review/published-packs/' + quote(pin.artifact_ref, safe='') + '/download'
        package = self._request('GET', path, params={'hash': pin.artifact_hash}).json()
        if not isinstance(package, dict) or set(package) != {'schema_version','release_pin','artifacts','package_hash'}:
            raise ValueError('NATIVE_TENDER_PACK_SCHEMA_INVALID')
        unsigned = {key: package[key] for key in ('schema_version','release_pin','artifacts')}
        if (package.get('schema_version') != 'tender_knowledge_pack.v1'
                or package.get('release_pin') != value
                or package.get('package_hash') != content_hash(canonical_json(unsigned))):
            raise ValueError('NATIVE_TENDER_PACK_HASH_MISMATCH')
        return dict(package=package, release_pin=value)

    def execute_published_pack(self, *, package, release_pin, target_evidence_ref, document_revision=None):
        """Verify a downloaded admitted pack, execute its exact compiled plan locally,
        then save the same bounded advisory through the governed report owner.

        The server import revalidates admission and tenant scope before report creation;
        the local Runtime uses facts from the admitted projection pinned to the selected
        occurrence. Without a projection, unresolved requirements remain UNKNOWN.
        """
        self._authorize()
        revision = None if document_revision is None else TenderDocumentRevisionLinkV1.model_validate(document_revision)
        verify_published_tender_pack(package, release_pin)
        imported = self._request('POST', '/api/tender-review/published-packs/import', json=package).json()
        native = evaluate_verified_published_tender_pack(
            package, release_pin=release_pin, imported=imported,
            target_evidence_ref=target_evidence_ref, scope=self.scope,
        )
        selection = dict(release_pin=release_pin, target_evidence_ref=target_evidence_ref,
                         execution_epoch_pin=native['execution_epoch_pin'])
        if native['facts_projection_pin'] is not None:
            selection['facts_projection_pin'] = native['facts_projection_pin']
        context = self._request('GET', '/api/tender-review/context').json()
        request = 'native-published-tender:' + uuid4().hex
        command = dict(
            request_id=request, idempotency_key=request,
            target_artifact_pin=context['target_artifact_pin'], preparation_pin=context['preparation_pin'],
            review_record_pins=[], episode_pin=None,
            expected_material_context_revision=context['material_context_revision'], predecessor_report_pin=None,
            admitted_advisory=selection)
        if revision is not None:
            command['document_revision'] = revision.model_dump(mode='json')
            command['legal_verification_status'] = 'EVALUATED'
        self._authorize()
        report = self._request('POST', '/api/tender-review/reports', json=command).json()
        self._authorize()
        if revision is not None and report.get('document_revision') != revision.model_dump(mode='json'):
            raise ValueError('NATIVE_TENDER_DOCUMENT_REVISION_PARITY_FAILED')
        advisory = report.get('admitted_advisory') or {}
        if (advisory.get('execution_epoch_pin') != native['execution_epoch_pin']
                or canonical_json(native['rule_evaluations']) != canonical_json(advisory.get('rule_evaluations'))
                or canonical_json(native['justifications']) != canonical_json(advisory.get('justifications'))):
            raise ValueError('NATIVE_TENDER_EXECUTION_PARITY_FAILED')
        return dict(report=report, native_execution=dict(native, parity='MATCH'))
