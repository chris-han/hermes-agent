"""Native DEV execution over exact owner payloads; no authoring or authority store."""
from contracts.ontology_validation import CompiledRulePlanV1
from contracts.tender_dev_preview import TenderDevPreviewV1
from contracts.ontology_admission import RuntimeExecutionEpochV1
from contracts.ontology_paired_evaluation import ObservedFactsV1
from eos.artifact_hashing import content_hash
from services.deterministic_rule_evaluator import DeterministicRuleEvaluator


DEV_PACK_SCHEMA = 'tender_development_knowledge_pack.v1'
DEV_AUTHORITY = 'DEVELOPMENT / NOT LEGALLY CERTIFIED'


def build_dev_knowledge_pack(plan, binding):
    payload = dict(schema_version=DEV_PACK_SCHEMA, authority=DEV_AUTHORITY,
                   compiled_plan=plan.model_dump(mode='json'), binding=binding)
    return dict(payload, package_hash='sha256:' + content_hash(payload))


def open_dev_knowledge_pack(package, *, expected_binding, scope):
    if not isinstance(package, dict) or set(package) != {
        'schema_version', 'authority', 'compiled_plan', 'binding', 'package_hash',
    } or (package['schema_version'], package['authority']) != (DEV_PACK_SCHEMA, DEV_AUTHORITY):
        raise ValueError('NATIVE_DEV_PACK_SCHEMA_INVALID')
    payload = {key: value for key, value in package.items() if key != 'package_hash'}
    if package['package_hash'] != 'sha256:' + content_hash(payload):
        raise ValueError('NATIVE_DEV_PACK_HASH_MISMATCH')
    binding = package['binding']
    if binding != expected_binding or binding.get('authority') != DEV_AUTHORITY:
        raise ValueError('NATIVE_DEV_STALE_MODEL_BINDING')
    plan = CompiledRulePlanV1.model_validate(package['compiled_plan'])
    validate_dev_plan_identity(plan)
    expected_scope = (scope['organization_id'], scope['workspace_id'])
    if ((plan.organization_id, plan.workspace_id) != expected_scope
        or (binding.get('organization_id'), binding.get('workspace_id')) != expected_scope):
        raise ValueError('NATIVE_DEV_PACK_SCOPE_MISMATCH')
    if binding.get('model_pin') != dict(artifact_kind='compiled_rule_plan',
                                      artifact_ref=plan.plan_ref, artifact_hash=plan.plan_hash):
        raise ValueError('NATIVE_DEV_MODEL_PIN_MISMATCH')
    return package['compiled_plan']


def validate_dev_plan_identity(plan):
    if (not plan.teaching_candidate or not plan.development_eligibility_hash
        or plan.semantic_profile != 'semantier_deterministic_v2'
        or not plan.plan_ref.startswith('compiled-rule-plan:dev-source-local:')):
        raise ValueError('DEV_PREVIEW_SOURCE_LOCAL_MODEL_REQUIRED')
    basis = plan.model_dump(mode='json', exclude={'schema_version','plan_ref','plan_hash','organization_id','workspace_id','compiled_at'})
    digest = content_hash(dict(basis, compiled_at=plan.compiled_at.isoformat()))
    if (plan.plan_hash, plan.plan_ref) != ('sha256:' + digest, 'compiled-rule-plan:dev-source-local:' + digest):
        raise ValueError('DEV_PREVIEW_MODEL_HASH_MISMATCH')


def replay_native_preview(raw_plan, raw_preview, *, scope, model_pin, binding_hash):
    """Pins/scope come from the authenticated current owner, never native profile names.

    Consume the Python HTTP response directly: browser JSON can normalize integral
    float coordinates and is not a byte-preserving canonical-hash transport.
    This is a DEVELOPMENT replay result, never legal admission or certification.
    """
    plan = CompiledRulePlanV1.model_validate(raw_plan)
    preview = TenderDevPreviewV1.model_validate(raw_preview)
    validate_dev_plan_identity(plan)
    expected_scope = (scope['organization_id'], scope['workspace_id'])
    if (plan.organization_id, plan.workspace_id) != expected_scope or (preview.organization_id, preview.workspace_id) != expected_scope:
        raise ValueError('NATIVE_DEV_AUTHENTICATED_SCOPE_MISMATCH')
    binding = dict(preview.model_binding)
    actual_hash = binding.pop('binding_hash', None)
    if actual_hash != binding_hash or actual_hash != 'sha256:' + content_hash(binding):
        raise ValueError('NATIVE_DEV_BINDING_HASH_MISMATCH')
    if binding['model_pin'] != model_pin or (plan.plan_ref, plan.plan_hash) != (model_pin['artifact_ref'], model_pin['artifact_hash']):
        raise ValueError('NATIVE_DEV_MODEL_PIN_MISMATCH')
    candidate = binding.get('candidate_pin', {})
    if ((candidate.get('artifact_ref'), candidate.get('artifact_hash')) != (plan.candidate_set_ref, plan.candidate_set_hash)
        or binding.get('eligibility_hash') != plan.development_eligibility_hash):
        raise ValueError('NATIVE_DEV_CANDIDATE_MISMATCH')
    sources = binding.get('source_evidence', [])
    if (not sources or any(s.get('status') != 'exact' for s in sources)
        or {s['evidence']['evidenceRef'] for s in sources} != plan.required_source_evidence_refs):
        raise ValueError('NATIVE_DEV_EXACT_SOURCE_REQUIRED')
    projected = binding.get('rules', [])
    if len(projected) != len(plan.rules):
        raise ValueError('NATIVE_DEV_RULE_LINEAGE_MISMATCH')
    for rule, projection in zip(plan.rules, projected, strict=True):
        raw = rule.model_dump(mode='json')
        if (any(projection.get(k) != v for k,v in raw.items())
            or projection.get('rule_hash') != 'sha256:' + content_hash(raw)
            or not projection.get('frame_hash')):
            raise ValueError('NATIVE_DEV_RULE_LINEAGE_MISMATCH')
    result = DeterministicRuleEvaluator().evaluate_rules(plan=plan,
        execution_epoch=preview.execution_epoch, observed_facts=preview.observed_facts,
        target_evidence_refs=preview.target_evidence_refs, evaluated_at=preview.evaluation.evaluated_at)
    if result != preview.evaluation:
        raise ValueError('NATIVE_DEV_REPLAY_MISMATCH')
    return dict(authority=preview.authority, compiled_plan_hash=plan.plan_hash, binding_hash=binding_hash,
        semantic_profile=plan.semantic_profile, preview_ref=preview.preview_ref, preview_hash=preview.preview_hash,
        evaluation=result.model_dump(mode='json'))
